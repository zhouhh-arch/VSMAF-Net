import torch
import torch.nn.functional as F

def calc_fixed_f1_iou(pred, target):
    if pred.dim() == 3: pred = pred.unsqueeze(0)
    if target.dim() == 3: target = target.unsqueeze(0)
    
    if pred.shape[2:] != target.shape[2:]:
        pred = F.interpolate(pred, size=target.shape[2:], mode="bilinear", align_corners=True)
        
    pred = torch.softmax(pred, dim=1)
    pred_labels = torch.argmax(pred, dim=1)
    target = target.squeeze().long()
    
    
    if torch.sum(target) == 0:
        if torch.sum(pred_labels) == 0:
            return torch.tensor(1.0), torch.tensor(1.0) # 满分
        else:
            return torch.tensor(0.0), torch.tensor(0.0) # 误报
            
    tp = torch.sum(pred_labels[target == 1] == 1).float()
    fp = torch.sum(pred_labels[target == 0] == 1).float()
    fn = torch.sum(pred_labels[target == 1] == 0).float()

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)

    f1_score = 2 * (precision * recall) / (precision + recall + 1e-6)

    intersection = torch.sum(pred_labels[target == 1] == 1).float()
    union = torch.sum(pred_labels + target >= 1).float()

    iou = intersection / (union + 1e-6)

    return f1_score, iou

def calc_best_f1_auc(y_pred, y_true):
    pass