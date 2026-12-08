"""Calibrated Evidential Dynamic Vision Transformer (CED-ViT) for steel defect recognition."""

from __future__ import annotations

import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SteelDefectDataset(Dataset):
    """Dataset for grayscale rolled steel surface defect images."""

    def __init__(self, samples: List[Tuple[str, int]], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            grayscale_image = image.convert("L")
            tensor = (
                self.transform(grayscale_image)
                if self.transform is not None
                else transforms.ToTensor()(grayscale_image)
            )
        return tensor, label


def _stratified_split(
    samples: List[Tuple[str, int]],
    num_classes: int,
    seed: int,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Split samples per class into 70% train, 15% validation, and 15% test sets."""
    rng = random.Random(seed)
    grouped: Dict[int, List[Tuple[str, int]]] = {idx: [] for idx in range(num_classes)}
    for item in samples:
        grouped[item[1]].append(item)

    train_set, val_set, test_set = [], [], []
    for class_items in grouped.values():
        rng.shuffle(class_items)
        total = len(class_items)
        train_end = int(0.70 * total)
        val_end = train_end + int(0.15 * total)
        train_set.extend(class_items[:train_end])
        val_set.extend(class_items[train_end:val_end])
        test_set.extend(class_items[val_end:])

    return train_set, val_set, test_set


def build_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    seed: int = 42,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """Create train, validation, and test data loaders at 200x200 grayscale resolution."""
    set_seed(seed)
    classes = sorted(
        entry for entry in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, entry))
    )
    class_to_idx = {name: idx for idx, name in enumerate(classes)}

    samples: List[Tuple[str, int]] = []
    for class_name in classes:
        class_dir = os.path.join(data_dir, class_name)
        for filename in sorted(os.listdir(class_dir)):
            if filename.lower().endswith(IMAGE_EXTENSIONS):
                samples.append((os.path.join(class_dir, filename), class_to_idx[class_name]))

    train_samples, val_samples, test_samples = _stratified_split(samples, len(classes), seed)

    train_transform = transforms.Compose([
        transforms.Resize((200, 200)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((200, 200)),
        transforms.ToTensor(),
    ])

    train_loader = DataLoader(
        SteelDefectDataset(train_samples, transform=train_transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        SteelDefectDataset(val_samples, transform=eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        SteelDefectDataset(test_samples, transform=eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader, len(classes)


class MultiScaleDynamicConv2d(nn.Module):
    """Blend K parallel convolution kernels using input-conditioned attention weights."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        num_kernels: int = 4,
        reduction: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_kernels = num_kernels

        self.weight_bank = nn.Parameter(
            torch.randn(num_kernels, out_channels, in_channels, kernel_size, kernel_size) * 0.02
        )
        self.bias_bank = nn.Parameter(torch.zeros(num_kernels, out_channels))

        hidden_dim = max(16, (in_channels * 2) // reduction)
        self.attention_net = nn.Sequential(
            nn.Linear(in_channels * 2, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_kernels, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(batch_size, channels)
        max_pool = F.adaptive_max_pool2d(x, 1).view(batch_size, channels)
        descriptor = torch.cat([avg_pool, max_pool], dim=1)

        weights = F.softmax(self.attention_net(descriptor), dim=-1)
        flat_bank = self.weight_bank.view(self.num_kernels, -1)
        kernel = torch.matmul(weights, flat_bank).view(
            batch_size, self.out_channels, channels, self.kernel_size, self.kernel_size
        )
        bias = torch.matmul(weights, self.bias_bank)

        out_h = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_w = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        conv_out = F.conv2d(
            x.reshape(1, batch_size * channels, height, width),
            kernel.reshape(
                batch_size * self.out_channels, channels, self.kernel_size, self.kernel_size
            ),
            bias=bias.reshape(batch_size * self.out_channels),
            stride=self.stride,
            padding=self.padding,
            groups=batch_size,
        )
        return conv_out.view(batch_size, self.out_channels, out_h, out_w)


class DynamicFeatureExtractor(nn.Module):
    """Extract adaptive multi-scale spatial features from input steel images."""

    def __init__(self, in_channels: int = 1, feat_dim: int = 128, num_kernels: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            MultiScaleDynamicConv2d(32, 64, kernel_size=3, stride=2, padding=1, num_kernels=num_kernels),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            MultiScaleDynamicConv2d(
                64, feat_dim, kernel_size=3, stride=1, padding=1, num_kernels=num_kernels
            ),
            nn.BatchNorm2d(feat_dim),
            nn.SiLU(inplace=True),
        )
        self.grid_pool = nn.AdaptiveAvgPool2d((10, 10))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.stem(image)
        features = self.stage1(features)
        features = self.stage2(features)
        return self.grid_pool(features)


class TransformerBlock(nn.Module):
    """Pre-norm self-attention and feed-forward block."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        mlp_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(tokens)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens


class DynamicViTEncoder(nn.Module):
    """Encode dynamic convolutional feature tokens with a Vision Transformer."""

    def __init__(
        self,
        grid_size: Tuple[int, int] = (10, 10),
        in_channels: int = 128,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        num_tokens = grid_size[0] * grid_size[1]
        self.token_proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1, stride=1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens + 1, embed_dim))
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        batch_size = feature_map.shape[0]
        patch_tokens = self.token_proj(feature_map).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        sequence = self.drop(torch.cat([cls_tokens, patch_tokens], dim=1) + self.pos_embed)

        for block in self.blocks:
            sequence = block(sequence)

        encoded = self.norm(sequence)
        return 0.5 * encoded[:, 0] + 0.5 * encoded[:, 1:].mean(dim=1)


class FeatureCalibration(nn.Module):
    """Learnable channel-wise affine calibration: F' = gamma * F + beta."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, dim))
        self.beta = nn.Parameter(torch.zeros(1, dim))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.gamma * features + self.beta


class EvidentialHead(nn.Module):
    """Dirichlet evidential classifier computing probabilities p_i and uncertainty u = C / S."""

    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.classifier(features)
        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        strength = torch.sum(alpha, dim=-1, keepdim=True)
        probs = alpha / strength
        uncertainty = self.num_classes / strength.squeeze(-1)
        return {
            "logits": logits,
            "evidence": evidence,
            "alpha": alpha,
            "strength": strength.squeeze(-1),
            "probs": probs,
            "uncertainty": uncertainty,
        }


class CalibratedEvidentialDynamicViT(nn.Module):
    """End-to-end hybrid model combining dynamic convolution, ViT, calibration, and evidential head."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_dim: int = 128,
        num_kernels: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.extractor = DynamicFeatureExtractor(
            in_channels=in_channels, feat_dim=embed_dim, num_kernels=num_kernels
        )
        self.encoder = DynamicViTEncoder(
            grid_size=(10, 10),
            in_channels=embed_dim,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )
        self.calibrator = FeatureCalibration(dim=embed_dim)
        self.head = EvidentialHead(in_dim=embed_dim, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        spatial_feat = self.extractor(x)
        global_feat = self.encoder(spatial_feat)
        calibrated_feat = self.calibrator(global_feat)
        return self.head(calibrated_feat)


class EvidentialLoss(nn.Module):
    """Classification loss with Dirichlet KL and overconfidence regularization (lambda = 0.01)."""

    def __init__(self, num_classes: int, reg_weight: float = 0.01) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.reg_weight = reg_weight
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, outputs: Dict[str, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        probs = outputs["probs"].clamp(min=1e-7, max=1.0 - 1e-7)
        evidence = outputs["evidence"]
        alpha = outputs["alpha"]

        loss_ce = self.ce_loss(torch.log(probs), targets)

        one_hot = F.one_hot(targets, num_classes=self.num_classes).float()
        alpha_tilde = one_hot + (1.0 - one_hot) * alpha
        s_tilde = torch.sum(alpha_tilde, dim=-1, keepdim=True)
        uniform_alpha = torch.ones_like(alpha_tilde)

        kl_term = (
            torch.lgamma(s_tilde.squeeze(-1))
            - torch.lgamma(torch.full_like(s_tilde.squeeze(-1), float(self.num_classes)))
            - torch.sum(torch.lgamma(alpha_tilde), dim=-1)
            + torch.sum(
                (alpha_tilde - uniform_alpha)
                * (torch.digamma(alpha_tilde) - torch.digamma(s_tilde)),
                dim=-1,
            )
        ).mean()

        pred_class = torch.argmax(probs, dim=-1)
        pred_conf = torch.max(probs, dim=-1).values
        error_mask = (pred_class != targets).float()
        overconf_term = (
            error_mask * (pred_conf ** 2) * (1.0 / (1.0 + evidence.sum(dim=-1)))
        ).mean()

        return loss_ce + self.reg_weight * (kl_term + overconf_term)


@torch.no_grad()
def compute_ece(probs: np.ndarray, targets: np.ndarray, num_bins: int = 10) -> float:
    """Compute Expected Calibration Error across confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets).astype(np.float64)

    boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    total = len(targets)
    for idx in range(num_bins):
        mask = (confidences > boundaries[idx]) & (confidences <= boundaries[idx + 1])
        if np.any(mask):
            bin_acc = np.mean(accuracies[mask])
            bin_conf = np.mean(confidences[mask])
            ece += np.abs(bin_acc - bin_conf) * (np.sum(mask) / total)
    return float(ece)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate classification accuracy, loss, ECE, and mean uncertainty on a loader."""
    model.eval()
    total_loss = 0.0
    probs_list, targets_list, unc_list = [], [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        total_loss += loss.item() * images.size(0)
        probs_list.append(outputs["probs"].cpu().numpy())
        targets_list.append(targets.cpu().numpy())
        unc_list.append(outputs["uncertainty"].cpu().numpy())

    probs = np.concatenate(probs_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    uncertainties = np.concatenate(unc_list, axis=0)

    preds = np.argmax(probs, axis=1)
    return {
        "loss": float(total_loss / len(targets)),
        "accuracy": float(np.mean(preds == targets) * 100.0),
        "ece": compute_ece(probs, targets),
        "mean_uncertainty": float(np.mean(uncertainties)),
    }


def train_and_evaluate(
    data_dir: str,
    num_classes: int,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    reg_weight: float = 0.01,
    seed: int = 42,
) -> Dict[str, float]:
    """Train the model with AdamW and cosine annealing, returning test metrics."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, detected_classes = build_dataloaders(
        data_dir=data_dir, batch_size=batch_size, seed=seed
    )
    resolved_classes = detected_classes if detected_classes > 0 else num_classes

    model = CalibratedEvidentialDynamicViT(num_classes=resolved_classes).to(device)
    criterion = EvidentialLoss(num_classes=resolved_classes, reg_weight=reg_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            preds = torch.argmax(outputs["probs"], dim=-1)
            correct += (preds == targets).sum().item()
            total += images.size(0)

        scheduler.step()
        train_acc = 100.0 * correct / max(1, total)
        val_metrics = evaluate(model, val_loader, criterion, device)

        if val_metrics["accuracy"] >= best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = {key: val.cpu().clone() for key, val in model.state_dict().items()}

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_metrics['accuracy']:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val ECE: {val_metrics['ece']:.4f}"
        )

    if best_state is not None:
        model.load_state_dict({key: val.to(device) for key, val in best_state.items()})

    test_metrics = evaluate(model, test_loader, criterion, device)
    print(
        f"\nTest -> Acc: {test_metrics['accuracy']:.2f}% | "
        f"Loss: {test_metrics['loss']:.4f} | "
        f"ECE: {test_metrics['ece']:.4f} | "
        f"Uncertainty: {test_metrics['mean_uncertainty']:.4f}"
    )
    return test_metrics


@torch.no_grad()
def zero_shot_cross_dataset_eval(
    checkpoint_path: str,
    source_classes: int,
    target_loader: DataLoader,
    class_mapping: Dict[int, int],
    device: torch.device,
) -> float:
    """Evaluate frozen source-trained weights directly on a target dataset without adaptation."""
    model = CalibratedEvidentialDynamicViT(num_classes=source_classes).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    correct, total = 0, 0
    for images, targets in target_loader:
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        preds = torch.argmax(outputs["probs"], dim=-1).cpu().numpy()
        labels = targets.numpy()

        for pred_idx, true_idx in zip(preds, labels):
            if class_mapping.get(int(pred_idx), -1) == int(true_idx):
                correct += 1
            total += 1

    return 100.0 * correct / max(1, total)
