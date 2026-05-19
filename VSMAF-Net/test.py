import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
import logging as logger

from models.vmamba_pixelshuf_modals import Forensic_Vmamba

logger.basicConfig(level=logger.INFO, format='%(levelname)s %(asctime)s] %(message)s')

def generate_prediction(img_path, weight_path, output_path):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = Forensic_Vmamba().to(device)
    
    if not os.path.exists(weight_path):
        logger.error(f"❌ 找不到权重文件: {weight_path}")
        return
        
    checkpoint = torch.load(weight_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        weights = checkpoint['model_state_dict']
    elif isinstance(checkpoint, dict) and 'model' in checkpoint:
        weights = checkpoint['model']
    else:
        weights = checkpoint
        
    model_state_dict = model.state_dict()
    new_state_dict = {}
    for name, param in weights.items():
        k_name = name[7:] if name.startswith('module.') else name
        if k_name in model_state_dict and param.shape == model_state_dict[k_name].shape:
            new_state_dict[k_name] = param
    
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    logger.info(f"excess")

    
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])

    
    try:
      
        img = Image.open(img_path).convert('RGB')
        original_size = img.size 

        input_tensor = transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            Mo = model(input_tensor) 
            Mo_softmax = F.softmax(Mo[0], dim=0)
            Mo_argmax = torch.argmax(Mo_softmax, dim=0).cpu().numpy()
            Mo_normalized = (Mo_argmax * 255).astype(np.uint8)
            
            Mo_resized = Image.fromarray(Mo_normalized).resize(original_size, Image.NEAREST)
           
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            Mo_resized.save(output_path)
            
        logger.info(f"{output_path}")

    except Exception as e:
        logger.error(f"{e}")

if __name__ == '__main__':

    WEIGHT_PATH = '/root/VSMA/pixelshuf/Log_MultiData_0223_2010/best_model_F1_0.6141.pth'
    
    INPUT_IMAGE = '/root/VSMA/test_dataset/23.jpg'
    
    OUTPUT_PREDICTION = '/root/VSMA/model_outputs/23_pred.png'
    
    generate_prediction(INPUT_IMAGE, WEIGHT_PATH, OUTPUT_PREDICTION)