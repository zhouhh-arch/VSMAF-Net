import warnings
warnings.filterwarnings("ignore")
import os
import numpy as np
import re
from tqdm import tqdm

def save_list_dynamic(data_list, save_dir, base_name):
    if len(data_list) > 0:
        filename = f"{base_name}.npy"
        save_path = os.path.join(save_dir, filename)
        np.save(save_path, np.array(data_list))
        print(f"✅ 已保存: {filename} (包含 {len(data_list)} 对数据)")
    else:
        print(f"⚠️ 跳过: {base_name} (匹配结果为空)")

def smart_find_dirs(root_path):
    """自动探测原图和掩码文件夹"""
    if not os.path.exists(root_path):
        return None, None
    subdirs = [d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))]
    if not subdirs:
        return root_path, root_path
    tp_dir, gt_dir = None, None
    for d in subdirs:
        dl = d.lower()
        if any(key in dl for key in ['image', 'tamper', 'tp', 'img', 'splicing']):
            tp_dir = os.path.join(root_path, d)
        elif any(key in dl for key in ['mask', 'gt', 'groundtruth', 'label']):
            gt_dir = os.path.join(root_path, d)
    return (tp_dir or root_path), (gt_dir or root_path)

def get_all_id_keys(filename):
    """提取所有数字串并去除前导零，同时过滤年份干扰"""
    nums = re.findall(r'\d+', filename)
    keys = [n.lstrip('0') or '0' for n in nums if n not in ['2017', '2016', '2018']]
    return keys

def generate_advanced_match(root_path, save_dir, nickname):
    print(f"\n🔍 正在扫描 {nickname}...")
    path_a, path_b = smart_find_dirs(root_path)
    if not path_a: return

    files_all_a = sorted([f for f in os.listdir(path_a) if f.lower().endswith(('.jpg', '.png', '.tif', '.bmp', '.jpeg'))])
    files_all_b = sorted([f for f in os.listdir(path_b) if f.lower().endswith(('.jpg', '.png', '.tif', '.bmp', '.jpeg'))])
    
    if path_a == path_b:
        tp_dir = gt_dir = path_a
        tp_files = [f for f in files_all_a if not any(k in f.lower() for k in ['mask', 'gt', 'groundtruth'])]
        gt_files = [f for f in files_all_a if any(k in f.lower() for k in ['mask', 'gt', 'groundtruth'])]
    else:
        if any('mask' in f.lower() or 'gt' in f.lower() for f in files_all_a[:30]):
            tp_dir, tp_files = path_b, files_all_b
            gt_dir, gt_files = path_a, files_all_a
        else:
            tp_dir, tp_files = path_a, files_all_a
            gt_dir, gt_files = path_b, files_all_b

    gt_id_map = {}
    gt_name_map = {os.path.splitext(f)[0].lower(): f for f in gt_files}
    for f in gt_files:
        keys = get_all_id_keys(f)
        for k in keys:
            if k not in gt_id_map: gt_id_map[k] = []
            gt_id_map[k].append(f)

    res = []
    unmatched = []
    for tp_name in tqdm(tp_files, desc=nickname):
        matched_gt = None
        tp_base = os.path.splitext(tp_name)[0].lower()
        
        search_candidates = [
            tp_name.lower(), tp_base, 
            tp_name.lower().replace('.png', '.jpg'),
            tp_name.lower().replace('.jpg', '.png'),
            tp_base.replace('.png', '.jpg'),
            tp_base + '_mask', tp_base + '_gt'
        ]
        for cand in search_candidates:
            if cand in gt_name_map:
                matched_gt = gt_name_map[cand]
                break
        
        if not matched_gt:
            tp_keys = get_all_id_keys(tp_name)
            for tk in tp_keys:
                if tk in gt_id_map:
                    matched_gt = gt_id_map[tk][0]
                    break

        if matched_gt:
            res.append((os.path.join(tp_dir, tp_name), os.path.join(gt_dir, matched_gt)))
        else:
            unmatched.append(tp_name)

    if unmatched:
        print(f"⚠️ {nickname} 有 {len(unmatched)} 个样本未配对成功。")
    
    save_list_dynamic(res, save_dir, nickname)

def generate_imd(root_dir, save_dir):
    print(f"\n🔍 扫描 IMD2020...")
    res = []
    if os.path.exists(root_dir):
        for root, _, files in os.walk(root_dir):
            for f in files:
                if '_mask' in f:
                    mask_path = os.path.join(root, f)
                    prefix = f.split('_mask')[0]
                    candidates = [c for c in files if c.startswith(prefix) and '_mask' not in c]
                    if candidates: res.append((os.path.join(root, candidates[0]), mask_path))
    save_list_dynamic(res, save_dir, "IMD2020_Train")

def generate_casia(root_dir, save_dir, nickname):
    print(f"\n🔍 扫描 {nickname}...")
    tp_dir, gt_dir = smart_find_dirs(root_dir)
    if not tp_dir or not os.path.exists(tp_dir): return
    res = []
    gt_index = {os.path.splitext(f)[0].lower(): f for f in os.listdir(gt_dir)}
    for f in tqdm(os.listdir(tp_dir), desc=nickname):
        base = os.path.splitext(f)[0].lower()
        for k in [base, base + '_gt', 'gt_' + base]:
            if k in gt_index:
                res.append((os.path.join(tp_dir, f), os.path.join(gt_dir, gt_index[k])))
                break
    save_list_dynamic(res, save_dir, nickname)

def generate_sp_from_txt(base_data_dir, txt_path, save_name, save_dir):
    print(f"\n🔍 正在通过 TXT 解析 {save_name}...")
    if not os.path.exists(txt_path):
        print(f"⚠️ 跳过 {save_name}: 找不到列表文件 {txt_path}")
        return

    pairs = []
    with open(txt_path, 'r') as f:
        lines = f.readlines()
        
    error_printed = False
    for line in lines:
        line = line.strip()
        if not line: continue
        
        img_rel, mask_rel = line.split(',')
        
        img_name = os.path.basename(img_rel)
        mask_name = os.path.basename(mask_rel)
        
        img_name = img_name.replace('.jpg', '.png')
        mask_name = mask_name.replace('.png', '.jpg')
        
        img_path = os.path.join(base_data_dir, 'sp', 'tamper', img_name)
        mask_path = os.path.join(base_data_dir, 'sp', 'gt', mask_name)
        
        if os.path.exists(img_path) and os.path.exists(mask_path):
            pairs.append((img_path, mask_path))
        elif not error_printed:
            print(f"⚠️ [调试信息] 第一个配对失败的样本：")
            print(f"   👉 程序寻找的原图: {img_path} (存在状态: {os.path.exists(img_path)})")
            print(f"   👉 程序寻找的掩码: {mask_path} (存在状态: {os.path.exists(mask_path)})")
            error_printed = True
            
    if len(pairs) == 0:
        print(f"❌ {save_name} 解析失败！请对比上述路径和你真实的文件夹内容。")
    else:
        save_list_dynamic(pairs, save_dir, save_name)


if __name__ == '__main__':
    project_root = '/root/VSMA'
    base_data = os.path.join(project_root, 'datasets')
    save_dir = os.path.join(project_root, 'flist')
    os.makedirs(save_dir, exist_ok=True)

    generate_sp_from_txt(base_data, os.path.join(project_root, 'sp_COCO_train_list.txt'), "sp_Train", save_dir)
    
    generate_advanced_match(os.path.join(base_data, 'bcm'), save_dir, "bcm_Train")
    generate_imd(os.path.join(base_data, 'IMD2020'), save_dir)
    generate_casia(os.path.join(base_data, 'CASIAv2'), save_dir, "CASIA2_Train")

    generate_sp_from_txt(base_data, os.path.join(project_root, 'sp_COCO_test_list.txt'), "sp_Test", save_dir)
    generate_sp_from_txt(base_data, os.path.join(project_root, 'sp_COCO_valid_list.txt'), "sp_Valid", save_dir)

    generate_casia(os.path.join(base_data, 'CASIAv1'), save_dir, "CASIAv1_Test")
    generate_advanced_match(os.path.join(base_data, 'Columbia'), save_dir, "Columbia_Test")
    generate_advanced_match(os.path.join(base_data, 'DSO'), save_dir, "DSO_Test")
    generate_advanced_match(os.path.join(base_data, 'CocoGlide'), save_dir, "CoCoGlide_Test")

    print("\n🎉 名单生成任务全部完成！请去 flist/ 目录下检查文件。")