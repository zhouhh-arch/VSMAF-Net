import warnings
warnings.filterwarnings("ignore", category=UserWarning, message=".*iCCP: known incorrect sRGB profile.*")
import math
from functools import partial
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from tqdm import tqdm

def Softmax_Focal_Loss(pred, target, epoch=None, threshod=0, alpha=0.5, gamma=2):
    """
    pred : [B, 2, H, W]
    target : [B, 1, H, W]
    """

    if pred.shape[2:] != target.shape[2:]:
        pred = F.interpolate(pred, size=target.shape[2:], mode="bilinear", align_corners=True)

    target = target.squeeze(1)
    target = target.long()

    p = F.softmax(pred, dim=1)

    ce_loss = F.cross_entropy(pred, target, reduction="none")

    if epoch is not None and epoch >= threshod:
        prob = p[:, 1:2, :, :].squeeze(1)
        mask = torch.abs(prob - 0.5) > (0.008 * epoch)
        ce_loss = ce_loss * mask

    p_t = p.gather(1, target.unsqueeze(1)).squeeze(1)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * target + (1 - alpha) * (1 - target)
        loss = alpha_t * loss
    loss = loss.mean()
    return loss

def Dice_loss( pred, target, epoch=None, threshod=0):

    smooth = 1e-6

    if pred.shape[2:] != target.shape[2:]:
        pred = F.interpolate(pred, size=target.shape[2:], mode="bilinear", align_corners=True)
    target = target.squeeze(1)
    target = target.long()
    pred = torch.softmax(pred, dim=1)[:, 1]  
    if epoch is not None and epoch >= threshod:
        mask = torch.abs(pred - 0.5) > (0.008 * epoch)
        pred = pred * mask
        target = target * mask

    intersection = torch.sum(pred * target, dim=(1, 2))  
    union = torch.sum(pred, dim=(1, 2)) + torch.sum(target, dim=(1, 2)) 
    dice_coefficient = (2. * intersection + smooth) / (union + smooth)  
    dice_loss = 1 - dice_coefficient.mean() 

    return dice_loss

def MyLoss(pred, target, epoch=None, threshod=8):
    loss1 = Softmax_Focal_Loss(pred=pred, target=target, epoch=epoch, threshod=threshod, alpha=0.5, gamma=2)
    loss2 = Dice_loss(pred=pred, target=target, epoch=epoch, threshod=threshod)
    return loss1 + loss2
