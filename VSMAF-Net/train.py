import warnings

warnings.filterwarnings("ignore")
import numpy as np
import os
import cv2
import yaml
import logging as logger
import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

from losses import MyLoss
from models.vmamba_pixelshuf_modals import Forensic_Vmamba
from get_device import get_device

# ================= 配置与环境 =================
config_path = 'config_imd_casia.yaml'
if not os.path.exists(config_path):
    config_path = 'config_pixelshuf_modals.yaml'

# 提前声明为空字典，防止变成 module 或 None
args = {} 
try:
    with open(config_path, 'r') as f:
        yaml_data = yaml.safe_load(f)
        if isinstance(yaml_data, dict):
            args = yaml_data
except Exception as e:
    print(f"⚠️ 配置文件读取警告: {e}")

# 强制将输入尺寸降为 256（防爆显存核心） 
args["input_size"] = 512

device = get_device(args.get("cuda_idx", 0))
print(f"🔥 Using device: {device}")

# 日志目录
date_now = datetime.datetime.now()
log_folder = 'Log_MultiData_%02d%02d_%02d%02d/' % (date_now.month, date_now.day, date_now.hour, date_now.minute)
if "out_dir" not in args: args["out_dir"] = "weights/"
args["out_dir"] = os.path.join(args["out_dir"], log_folder)
os.makedirs(args["out_dir"], exist_ok=True)

logger.basicConfig(level=logger.INFO, format='%(levelname)s %(asctime)s] %(message)s', datefmt='%m-%d %H:%M:%S')


# ================= 核心工具：智能文件查找 =================
def find_dataset_file(root_dir, prefix):
    if not os.path.exists(root_dir): return None
    files = os.listdir(root_dir)
    candidates = [f for f in files if f.startswith(prefix) and f.endswith('.npy')]
    if not candidates:
        return None
    return os.path.join(root_dir, candidates[0])


# ================= Dataset =================

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        # pred: [B, 2, H, W], target: [B, 1, H, W]
        pred = F.softmax(pred, dim=1)[:, 1, ...]  # 取篡改类的概率
        target = target.squeeze(1).float()

        intersection = (pred * target).sum(dim=(1, 2))
        union = pred.sum(dim=(1, 2)) + target.sum(dim=(1, 2))

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

class SimpleDataset(Dataset):
    def __init__(self, data_list, input_size=512, mode='train'):
        self.data_list = data_list
        self.input_size = input_size
        self.mode = mode

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        try:
            item = self.data_list[index]
            img_path, mask_path = item[0], item[1]

            if img_path.endswith('.npy'):
                image = np.load(img_path)
                if image.shape[0] == 3: image = image.transpose(1, 2, 0)
            else:
                image = cv2.imread(img_path)
                if image is None: raise ValueError(f"Bad Image: {img_path}")
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None: mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

            image = cv2.resize(image, (self.input_size, self.input_size))
            mask = cv2.resize(mask, (self.input_size, self.input_size), interpolation=cv2.INTER_NEAREST)

            if self.mode == 'train':
                if np.random.rand() < 0.5:
                    image = cv2.flip(image, 1);
                    mask = cv2.flip(mask, 1)
                if np.random.rand() < 0.5:
                    image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                    mask = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)
            image = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
            mask = torch.from_numpy((mask.astype(np.float32) / 255.0 > 0.5).astype(np.float32)).long()

            return image, mask

        except Exception as e:
            logger.error(f"Error loading {index}: {e}")
            return torch.zeros((3, self.input_size, self.input_size)), torch.zeros(
                (self.input_size, self.input_size)).long()


def calc_metrics(pred, target):
    pred = pred.view(-1).float()
    target = target.view(-1).float()
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()

    f1 = 2 * tp / (2 * tp + fp + fn + 1e-7)
    iou = tp / (tp + fp + fn + 1e-7)
    return f1.item(), iou.item()


class Trainer:
    def __init__(self):
        self.flist_path = args.get("flist_path", "flist/")

        self.train_data = []
        train_prefixes = ["sp_Train", "bcm_Train", "IMD2020_Train", "CASIA2_Train"]

        for prefix in train_prefixes:
            path = find_dataset_file(self.flist_path, prefix)
            if path:
                d = np.load(path, allow_pickle=True)
                self.train_data.extend(d)
                logger.info(f"📦 载入训练集: {os.path.basename(path)} ({len(d)} 张)")
            else:
                logger.warning(f"⚠️ 未找到训练集: {prefix} (请确保 flist/ 下有对应的 .npy 文件)")

        if not self.train_data:
            logger.error("❌ 未找到任何训练数据！请检查 flist 文件夹。")
            exit()

        logger.info(f"🔥 总训练数据量: {len(self.train_data)} 张")

        self.val_sets = {}
        val_prefixes = {
            'CASIA1': 'CASIAv1',
            'Columbia': 'Columbia',
            'DSO': 'DSO',
            'CoCoGlide': 'CoCoGlide'
        }

        for name, prefix in val_prefixes.items():
            path = find_dataset_file(self.flist_path, prefix)
            if path:
                self.val_sets[name] = np.load(path, allow_pickle=True)
                logger.info(f"🔎 载入测试集: {os.path.basename(path)} ({len(self.val_sets[name])} 张)")
            else:
                logger.warning(f"⚠️ 未找到测试集: {prefix}")

    
        self.model = Forensic_Vmamba().to(device)

        pretrained_path = "weights/ForMa_weights.pth" 
        
        if os.path.exists(pretrained_path):
            logger.info(f"⏳ 正在加载预训练底座: {pretrained_path}")
            ckpt = torch.load(pretrained_path, map_location=device)
            
            state = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
            new_state = {k.replace('module.', ''): v for k, v in state.items()}
            
            missing_keys, unexpected_keys = self.model.load_state_dict(new_state, strict=False)
            
            logger.info("✅ 预训练特征底座加载完毕！")
            
            if missing_keys:
                logger.info(f"💡 以下新增模块将从零开始接受反向传播训练 (共 {len(missing_keys)} 层):")
                for key in missing_keys[:5]:
                    logger.info(f"   - {key}")
                if len(missing_keys) > 5:
                    logger.info("   - ... (详见模型定义)")
        else:
            logger.warning(f"⚠️ 严重警告: 未找到 {pretrained_path}！网络将完全从零开始初始化。请检查路径。")

        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-4)
        self.criterion = MyLoss()
        


        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='max', factor=0.5, patience=3, verbose=True)
        self.train_loader = DataLoader(SimpleDataset(self.train_data, mode='train'),
                               batch_size=2, shuffle=True, num_workers=4, pin_memory=True)
       
        self.log_path = os.path.join(args["out_dir"], "training_log.txt")
        with open(self.log_path, 'w') as f:
            headers = ["Epoch", "Loss"] + [f"{name}_F1" for name in self.val_sets.keys()]
            f.write(" | ".join(headers) + "\n")


def train(self):
        best_f1 = 0.0
        writer = SummaryWriter(os.path.join(args["out_dir"], 'runs'))
        
    
        scaler = torch.cuda.amp.GradScaler()

        for epoch in range(4, 101):  # 继续你之前的第4轮
            self.model.train()
            batch_losses = []

            for i, (img, mask) in enumerate(self.train_loader):
                img, mask = img.to(device), mask.to(device)
                self.optimizer.zero_grad()

               
                with torch.cuda.amp.autocast():
                    outputs = self.model(img)

                   
                    if mask.dim() == 4: mask = mask.squeeze(1)  
                    elif mask.dim() == 2: mask = mask.unsqueeze(0)  
                    mask = mask.long()

                   
                    if isinstance(outputs, (tuple, list)) and len(outputs) == 3:
                        out_main, aux3, aux4 = outputs
                        loss = self.criterion(out_main, mask) + 0.05 * self.criterion(aux3, mask) + 0.05 * self.criterion(aux4, mask)
                    else:
                        out = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
                        loss = self.criterion(out, mask)

                
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()

                batch_losses.append(loss.item())
                if i % 50 == 0:
                    lr = self.optimizer.param_groups[0]['lr']
                    print(f"Ep {epoch} | Step {i} | Loss {loss.item():.4f} | LR {lr:.2e}", end='\r')
            
           
            avg_loss = np.mean(batch_losses)
            logger.info(f"\n✅ Epoch {epoch} Done. Avg Loss: {avg_loss:.4f}")
            writer.add_scalar('Train/Loss', avg_loss, epoch)

            log_msg = f"Epoch {epoch}: Loss={avg_loss:.4f}"
            file_msg = f"{epoch} | {avg_loss:.4f}"

            current_main_f1 = 0

            for name, data in self.val_sets.items():
                f1, iou = self.validate(data, name)
                log_msg += f", {name}_F1={f1:.4f}"
                file_msg += f" | {f1:.4f}"

                writer.add_scalar(f'Val/{name}_F1', f1, epoch)

                if current_main_f1 == 0:
                    current_main_f1 = f1

            logger.info(log_msg)
            with open(self.log_path, 'a') as f:
                f.write(file_msg + "\n")

            self.scheduler.step(current_main_f1)

            if current_main_f1 > best_f1:
                best_f1 = current_main_f1
                save_name = os.path.join(args["out_dir"], f"best_model_F1_{best_f1:.4f}.pth")
                torch.save(self.model.state_dict(), save_name)
                logger.info(f"🏆 新纪录! 模型已保存: {os.path.basename(save_name)}")

            torch.save(self.model.state_dict(), os.path.join(args["out_dir"], "last.pth"))