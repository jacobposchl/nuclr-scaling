# Ported from the lab ZEN implementation; see docs/ZEN_DECODING.md.
import torch
from torch import Tensor
import torch.nn.functional as F


def r2_score(preds: Tensor, targets: Tensor) -> Tensor:
    assert preds.ndim == 2
    assert targets.ndim == 2
    sqmean = lambda x: x.square().mean(0)
    ret = sqmean(targets - preds) / sqmean(targets - targets.mean(0).unsqueeze(0))
    return 1 - ret.mean(0)


def affine_match(preds: Tensor, targets: Tensor) -> Tensor:
    preds_mean = preds.mean(0).unsqueeze(0)
    targets_mean = targets.mean(0).unsqueeze(0)
    cov = torch.mean((preds - preds_mean) * (targets - targets_mean), dim=0)

    a = cov / preds.var(0)
    b = targets.mean(0) - a * preds.mean(0)
    pred_scaled = a.unsqueeze(0) * preds + b.unsqueeze(0)
    return pred_scaled


def pearson_sq(preds: Tensor, targets: Tensor) -> Tensor:
    assert preds.ndim == 2
    assert targets.ndim == 2
    preds_matched = affine_match(preds, targets)
    return r2_score(preds_matched, targets)


def pearson(preds: Tensor, targets: Tensor) -> Tensor:
    assert preds.ndim == 2
    assert targets.ndim == 2

    preds_mean = preds.mean(0).unsqueeze(0)
    targets_mean = targets.mean(0).unsqueeze(0)
    cov = torch.mean((preds - preds_mean) * (targets - targets_mean), dim=0)

    ans = cov / (preds.std(0) * targets.std(0))
    return ans.mean(0)


def si_r2_score(preds: Tensor, targets: Tensor) -> Tensor:
    scale = (preds * targets).sum(0) / (targets.square().sum(0))
    return r2_score(preds, scale.unsqueeze(0) * targets)


def binary_classification(preds: Tensor, targets: Tensor) -> Tensor:
    preds = (F.sigmoid(preds) > 0.5).int()
    acc = (preds == targets).float().mean()
    return acc


def auroc(preds: Tensor, targets: Tensor) -> Tensor:
    from torchmetrics.functional.classification import binary_auroc

    preds = preds.squeeze()
    targets = targets.squeeze().long()

    return binary_auroc(F.sigmoid(preds), targets)


def binary_macro_auprc(preds: Tensor, targets: Tensor) -> Tensor:
    from torchmetrics.functional.classification import binary_average_precision

    scores = preds.squeeze()
    targets = targets.squeeze().long()

    # AUPRC treating class 1 as positive
    auprc_1 = binary_average_precision(scores, targets)

    # AUPRC treating class 0 as positive: flip both scores and labels
    auprc_0 = binary_average_precision(-scores, 1 - targets)

    return (auprc_0 + auprc_1) / 2


def binary_macrof1(preds: Tensor, targets: Tensor) -> Tensor:
    from torchmetrics.functional.classification import multiclass_f1_score

    preds = (F.sigmoid(preds.squeeze()) > 0.5).long()
    targets = targets.squeeze().long()

    return multiclass_f1_score(preds, targets, num_classes=2, average="macro")


def binary_bacc(preds: Tensor, targets: Tensor) -> Tensor:
    from torchmetrics.functional.classification import multiclass_accuracy

    preds = (F.sigmoid(preds.squeeze()) > 0.5).long()
    targets = targets.squeeze().long()

    return multiclass_accuracy(preds, targets, num_classes=2, average="macro")


METRIC_DICT = {
    "r2": r2_score,
    "pearson": pearson,
    "pearson_sq": pearson_sq,
    "auroc": auroc,
    "binary_macrof1": binary_macrof1,
    "binary_bacc": binary_bacc,
    "binary_macro_aurpc": binary_macro_auprc,
}


LOSS_DICT = {
    "mse": F.mse_loss,
    "bce": F.binary_cross_entropy_with_logits,
}
