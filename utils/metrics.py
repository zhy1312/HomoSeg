import torch
import torch.nn.functional as F


class mIoUMask(torch.nn.Module):
    """Confusion matrix based mIoU metric."""

    def __init__(self, num_classes=4, ignore_class=None, eps=1e-7):
        super(mIoUMask, self).__init__()
        self.eps = eps
        self.num_class = num_classes + (1 if ignore_class is not None else 0)
        self.ignore_class = ignore_class
        self.confusion_matrix = torch.zeros((self.num_class, self.num_class)).cuda()

    def _generate_matrix(self, pre_image, gt_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        if self.ignore_class is not None:
            mask = mask & (gt_image != self.ignore_class)

        label = self.num_class * gt_image[mask].int() + pre_image[mask]
        count = torch.bincount(label, minlength=self.num_class**2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def reset(self):
        self.confusion_matrix = torch.zeros((self.num_class, self.num_class))

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(pre_image, gt_image)

    def Tissue_Intersection_over_Union(self):
        MIoU = torch.diag(self.confusion_matrix) / (
            torch.sum(self.confusion_matrix, dim=1)
            + torch.sum(self.confusion_matrix, dim=0)
            - torch.diag(self.confusion_matrix)
            + self.eps
        )
        MIoU = torch.nan_to_num(MIoU, nan=0.0)
        return MIoU

    def Mean_Intersection_over_Union(self):
        MIoU = self.Tissue_Intersection_over_Union()
        MIoU = torch.mean(MIoU)
        return MIoU.item()

    def Frequency_Weighted_Intersection_over_Union(self):
        freq = torch.sum(self.confusion_matrix, dim=1) / (
            torch.sum(self.confusion_matrix) + self.eps
        )
        iu = torch.diag(self.confusion_matrix) / (
            torch.sum(self.confusion_matrix, dim=1)
            + torch.sum(self.confusion_matrix, dim=0)
            - torch.diag(self.confusion_matrix)
            + self.eps
        )

        iu = torch.nan_to_num(iu, nan=0.0)

        valid_mask = freq > 0
        FWIoU = (freq[valid_mask] * iu[valid_mask]).sum()
        return FWIoU.item()

    def forward(self, logits, mask, probs=False):
        if probs:
            pred = torch.argmax(logits, dim=1).byte()
        else:
            pred = F.softmax(logits, dim=1)
            pred = torch.argmax(pred, dim=1).byte()

        mask = mask.byte()
        self.add_batch(mask, pred)

        return (
            self.Mean_Intersection_over_Union(),
            self.Frequency_Weighted_Intersection_over_Union(),
        )


def accuracy(pred, target):
    pred = F.sigmoid(pred)
    pred = (pred >= 0.5).byte()
    target = target.byte()
    correct = (pred == target).sum()
    acc = correct / (target.numel()) + 1e-7
    return acc


def RMSE(pred, target):
    b = pred.shape[0]
    pred = pred.reshape(b, -1)
    target = target.reshape(b, -1)
    mse = torch.mean((pred - target) ** 2)
    rmse = torch.sqrt(mse).item()
    return rmse
