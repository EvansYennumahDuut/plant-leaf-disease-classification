"""The three models compared by Group 22: Capsule Network, MobileNetV2, ResNet50.

Every model is returned together with its loss function and a function that
turns the model's raw output into class probabilities, so the training and
evaluation code can treat all three the same way.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

MODEL_NAMES = ["capsnet", "mobilenetv2", "resnet50"]
# CapsNet routing is expensive, so it uses smaller inputs (as in the original paper).
DEFAULT_IMG_SIZE = {"capsnet": 64, "mobilenetv2": 224, "resnet50": 224}


# --------------------------------------------------------------------------
# Capsule Network (Sabour et al., 2017, "Dynamic Routing Between Capsules")
# --------------------------------------------------------------------------
def squash(s: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Shrink vector length into [0, 1) while keeping its direction."""
    sq_norm = (s ** 2).sum(dim=dim, keepdim=True)
    return (sq_norm / (1.0 + sq_norm)) * s / torch.sqrt(sq_norm + eps)


class PrimaryCaps(nn.Module):
    def __init__(self, in_channels: int, num_caps: int = 32, caps_dim: int = 8):
        super().__init__()
        self.num_caps, self.caps_dim = num_caps, caps_dim
        self.conv = nn.Conv2d(in_channels, num_caps * caps_dim, 3, stride=2, padding=1)

    def forward(self, x):
        out = self.conv(x)
        b, _, h, w = out.shape
        out = out.view(b, self.num_caps, self.caps_dim, h, w)
        out = out.permute(0, 1, 3, 4, 2).reshape(b, -1, self.caps_dim)
        return squash(out)


class ClassCaps(nn.Module):
    """One capsule per class, connected to primary capsules by dynamic routing."""

    def __init__(self, num_in: int, in_dim: int, num_classes: int,
                 out_dim: int = 16, routing_iters: int = 3):
        super().__init__()
        self.routing_iters = routing_iters
        self.W = nn.Parameter(0.01 * torch.randn(1, num_in, num_classes, out_dim, in_dim))

    def forward(self, u):
        # u: (B, num_in, in_dim) -> predictions u_hat: (B, num_in, num_classes, out_dim)
        u_hat = (self.W @ u[:, :, None, :, None]).squeeze(-1)
        u_hat_detached = u_hat.detach()
        b = torch.zeros(u_hat.shape[:3], device=u.device)
        for i in range(self.routing_iters):
            c = F.softmax(b, dim=2)
            if i == self.routing_iters - 1:
                return squash((c.unsqueeze(-1) * u_hat).sum(dim=1))
            v = squash((c.unsqueeze(-1) * u_hat_detached).sum(dim=1))
            b = b + (u_hat_detached * v.unsqueeze(1)).sum(dim=-1)


class CapsNet(nn.Module):
    """Conv feature extractor -> primary capsules -> class capsules.

    The output is the length of each class capsule, which acts as the
    probability that the class is present.
    """

    def __init__(self, num_classes: int = 2, img_size: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.primary = PrimaryCaps(128, num_caps=32, caps_dim=8)
        with torch.no_grad():
            num_primary = self.primary(self.features(torch.zeros(1, 3, img_size, img_size))).shape[1]
        self.class_caps = ClassCaps(num_primary, 8, num_classes, out_dim=16)

    def forward(self, x):
        v = self.class_caps(self.primary(self.features(x)))
        return v.norm(dim=-1)  # (B, num_classes) capsule lengths


class MarginLoss(nn.Module):
    def __init__(self, m_pos: float = 0.9, m_neg: float = 0.1, lam: float = 0.5):
        super().__init__()
        self.m_pos, self.m_neg, self.lam = m_pos, m_neg, lam

    def forward(self, lengths, target):
        t = F.one_hot(target, lengths.size(1)).float()
        loss = t * F.relu(self.m_pos - lengths) ** 2 \
            + self.lam * (1 - t) * F.relu(lengths - self.m_neg) ** 2
        return loss.sum(dim=1).mean()


def capsule_probs(lengths: torch.Tensor) -> torch.Tensor:
    return lengths / lengths.sum(dim=1, keepdim=True).clamp_min(1e-8)


def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    return F.softmax(logits, dim=1)


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------
def build_model(name: str, num_classes: int = 2, pretrained: bool = True,
                freeze_backbone: bool = False, img_size: int | None = None):
    """Return (model, criterion, probs_fn)."""
    name = name.lower()
    img_size = img_size or DEFAULT_IMG_SIZE[name]

    if name == "capsnet":
        return CapsNet(num_classes, img_size), MarginLoss(), capsule_probs

    if name == "mobilenetv2":
        weights = tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.mobilenet_v2(weights=weights)
        if freeze_backbone:
            for p in model.features.parameters():
                p.requires_grad = False
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
        return model, nn.CrossEntropyLoss(), softmax_probs

    if name == "resnet50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = tvm.resnet50(weights=weights)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, nn.CrossEntropyLoss(), softmax_probs

    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}.")
