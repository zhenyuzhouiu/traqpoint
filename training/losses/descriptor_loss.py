import torch
import torch.nn.functional as F

from training.utils import *
from torch import nn

class DescriptorLoss(nn.Module):
    def __init__(self, inv_temp = 20, dual_softmax_weight = 5, heatmap_weight = 1):
        super().__init__()
        self.inv_temp = inv_temp
        self.dual_softmax_weight = dual_softmax_weight
        self.heatmap_weight = heatmap_weight
    
    def forward(self, m1, m2, h1, h2, pts1, pts2):
        """_summary_

        Args:
            m1 (_type_): _description_
            m2 (_type_): _description_
            h1 (_type_): _description_
            h2 (_type_): _description_
            pts1 (_type_): _description_
            pts2 (_type_): _description_

        Returns:
            loss_ds(_type_): _description_
            loss_h(_type_): _description_
            acc_kp(_type_): _description_
        """
        loss_ds = dual_softmax_loss(m1, m2, temp=20, normalize=True) * self.dual_softmax_weight
                    
        loss_h1, acc1 = heatmap_loss(h1, pts1)
        loss_h2, acc2 = heatmap_loss(h2, pts2)
        loss_h = (loss_h1 + loss_h2) / 2 * self.heatmap_weight
        
        acc_kp = 0.5 * (acc1 + acc2)
        
        return loss_ds, loss_h, acc_kp

def dual_softmax_loss(X, Y, temp = 1, normalize = False):
    """The dual softmax loss only push the positive descriptor to be 1 by the following equation:
    $L_{focal} = - \alpha ( 1- P(i,i)) ^ {\gamma} log(P(i,i))$

    Args:
        X (_type_): _description_
        Y (_type_): _description_
        temp (int, optional): _description_. Defaults to 1.
        normalize (bool, optional): _description_. Defaults to False.

    Raises:
        RuntimeError: _description_

    Returns:
        _type_: _description_
    """
    if X.size() != Y.size() or X.dim() != 2 or Y.dim() != 2:
        raise RuntimeError('Error: X and Y shapes must match and be 2D matrices')

    if normalize:
        X = X/X.norm(dim=-1,keepdim=True)
        Y = Y/Y.norm(dim=-1,keepdim=True)
    
    dist_mat = (X @ Y.t()) * temp

    P = dist_mat.softmax(dim = -2) * dist_mat.softmax(dim= -1) # the mutually matched probability
    
    conf_gt = torch.eye(len(X), device = X.device)
    pos_mask, neg_mask = conf_gt == 1, conf_gt == 0
    
    conf_gt = torch.clamp(conf_gt, 1e-6, 1-1e-6)
    
    # focal loss
    alpha = 0.25
    gamma = 2
    pos_conf = P[pos_mask]
    # The loss function is a Focal Loss + InfoNCE Loss, becuase the dual softmax process works like the InfoNCE
    loss_pos = - alpha * torch.pow(1 - pos_conf, gamma) * pos_conf.log()

    return loss_pos.mean()
    
def heatmap_loss(mat, pts):
    """The heatmap loss is not the supervised keypoint heatmap loss. Otherwise, the heatmap loss is the matchability loss by following the equation:
    $L_{matchability} = - \alpha ( 1- \lambda) ^{\gamma} L_{BCE}$;
    $L_{BCE} = - (M_{gt} log(M) + (1-M_{gt})(log(1-M))$;
    $\lambda = e^{- L_{BCE}}$

    Args:
        mat (_type_): shape as same as descriptor feature map
        pts (_type_): _description_

    Returns:
        F_loss(_type_): _description_
        precision(_type_): true_positives / (true_positives + false_positives)
    """
    C, H, W = mat.shape

    with torch.no_grad():
        
        labels = torch.zeros((1, H, W), dtype=torch.long, device=mat.device)
        labels[:, (pts[:,1]).long(), (pts[:,0]).long()] = 1
        
    mat = mat.view(-1) # flatten the matchability map
    labels = labels.view(-1)
    
    BCE_loss = F.binary_cross_entropy(mat, labels.float(), reduction='none')
    pt = torch.exp(-BCE_loss)
    F_loss = 0.25 * (1 - pt) ** 2* BCE_loss
    
    with torch.no_grad():
        predictions = (mat > 0.5)
        true_positives = ((predictions == 1) & (labels == 1)).sum().item()
        false_positives = ((predictions == 1) & (labels == 0)).sum().item()

        # Calculate Precision
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    
    return F_loss.mean(), precision
