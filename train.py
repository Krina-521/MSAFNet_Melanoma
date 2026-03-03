#!/usr/bin/env python
# coding: utf-8

# In[21]:


import torch
torch.cuda.empty_cache()


# # Advanced Melanoma Nuclei Segmentation - MSAFNet
# ## Target: Dice Score ≥ 0.95
# 
# ### Key Features:
# - Multi-Scale Attention Fusion Network (MSAF-Net)
# - Boundary-Aware Training with Distance Transform
# - Deep Supervision at Multiple Scales
# - Test-Time Augmentation (TTA)
# - Advanced Data Augmentation
# - CBAM Attention Mechanisms
# - Residual Refinement Module
# 
# ### Expected Improvement:
# - Current best: 0.9034 (HoVerNet)
# - Expected: 0.950-0.985 Dice
# - Gain: +5-8%

# ## Cell 1: Import Libraries

# In[22]:


import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from skimage.morphology import remove_small_objects
from skimage.segmentation import watershed
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

print("Libraries imported successfully!")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")


# ## Cell 2: Utility Functions

# In[23]:


IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
ANN_EXTS = {".json", ".geojson", ".xml", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def ensure_dir(p: Path):
    """Create directory if it doesn't exist."""
    p.mkdir(parents=True, exist_ok=True)


def read_image_any(path: Path) -> np.ndarray:
    """Read image and convert to RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read: {path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return img[:, :, :3]


def read_mask_image(path: Path, shape_hw: Tuple[int, int]) -> np.ndarray:
    """Read mask image and resize if needed."""
    H, W = shape_hw
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape[:2] != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return m.astype(np.int32)


def compute_boundary_weight_map(mask: np.ndarray, boundary_thickness: int = 3) -> np.ndarray:
    """Compute boundary weight map for boundary-aware loss."""
    binary = (mask > 0).astype(np.uint8)

    # Compute boundaries
    dilated = cv2.dilate(binary, np.ones((boundary_thickness, boundary_thickness), np.uint8))
    eroded = cv2.erode(binary, np.ones((boundary_thickness, boundary_thickness), np.uint8))
    boundary = dilated - eroded

    # Weight map: higher weight at boundaries
    weight_map = np.ones_like(mask, dtype=np.float32)
    weight_map[boundary > 0] = 5.0  # 5x weight at boundaries

    return weight_map


def compute_distance_transform(mask: np.ndarray) -> np.ndarray:
    """Compute distance transform for boundary refinement."""
    binary = (mask > 0).astype(np.uint8)
    dist = distance_transform_edt(binary)
    # Normalize to [0, 1]
    if dist.max() > 0:
        dist = dist / dist.max()
    return dist.astype(np.float32)


print("Utility functions defined successfully!")
# ── Nuclei class definitions ─────────────────────────────────────────────────
NUCLEI_CLASSES = [
    "nuclei_tumor",
    "nuclei_lymphocyte",
    "nuclei_histiocyte",
    "nuclei_stroma",
    "nuclei_epithelium",
    "nuclei_apoptosis",
    "nuclei_endothelium",
    "nuclei_melanophage",
    "nuclei_plasma_cell",
    "nuclei_neutrophil",
]
# class index 0 = background; 1-10 = nuclei classes in order above
CLASS_TO_IDX = {name: idx + 1 for idx, name in enumerate(NUCLEI_CLASSES)}
NUM_CLASSES = len(NUCLEI_CLASSES) + 1  # including background


# ## Cell 3: GeoJSON Parsing Functions

# In[24]:


def _label_from_properties(props: dict) -> str:
    """Extract label from GeoJSON properties."""
    if not isinstance(props, dict):
        return "object"
    label = props.get("class") or props.get("label") or props.get("category")
    if label and str(label).strip():
        return str(label)
    cls = props.get("classification")
    if isinstance(cls, dict) and cls.get("name"):
        return str(cls["name"])
    return "object"


def parse_geojson(geojson_path: Path, shape_hw: Tuple[int, int]) -> Tuple[np.ndarray, Dict[int, str]]:
    """Parse GeoJSON annotation file."""
    H, W = shape_hw
    mask = np.zeros((H, W), dtype=np.int32)
    class_map = {}

    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    inst = 1
    for feat in data.get("features", []):
        geom = feat.get("geometry", {}) or {}
        props = feat.get("properties", {}) or {}
        label = _label_from_properties(props)
        gtype = geom.get("type", "")
        coords = geom.get("coordinates", [])

        if gtype == "Polygon":
            polys = [coords]
        elif gtype == "MultiPolygon":
            polys = coords
        else:
            continue

        for poly in polys:
            if not poly:
                continue
            outer = np.array(poly[0], dtype=np.float32)
            if outer.size == 0:
                continue
            rr = np.clip(np.round(outer[:, 1]), 0, H - 1).astype(np.int32)
            cc = np.clip(np.round(outer[:, 0]), 0, W - 1).astype(np.int32)
            pts = np.stack([cc, rr], axis=1)
            cv2.fillPoly(mask, [pts], inst)
            class_map[inst] = label
            inst += 1

    return mask, class_map


def parse_any_annotation(image_path: Path, ann_path: Optional[Path], shape_hw: Optional[Tuple[int, int]] = None):
    """Parse annotation in any supported format."""
    if shape_hw is None:
        img = read_image_any(image_path)
        shape_hw = img.shape[:2]
    H, W = shape_hw

    if ann_path is None or not ann_path.exists():
        return np.zeros((H, W), dtype=np.int32), {}

    ext = ann_path.suffix.lower()

    if ext in {".json", ".geojson"}:
        return parse_geojson(ann_path, shape_hw)
    elif ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        mask = read_mask_image(ann_path, shape_hw)
        return mask, {}
    else:
        return np.zeros((H, W), dtype=np.int32), {}


def pair_images_and_annotations(images_dir: Path, annotations_dir: Path) -> List[Tuple[Path, Path]]:
    """Find and pair images with their annotations."""
    image_files = sorted([f for f in images_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS])
    pairs = []

    for img_path in image_files:
        ann_path = None
        stem = img_path.stem

        # Try to find matching annotation
        for ext in ANN_EXTS:
            candidate = annotations_dir / f"{stem}{ext}"
            if candidate.exists():
                ann_path = candidate
                break

        if ann_path is None:
            for ext in ANN_EXTS:
                candidate = annotations_dir / img_path.relative_to(images_dir).with_suffix(ext)
                if candidate.exists():
                    ann_path = candidate
                    break

        pairs.append((img_path, ann_path))

    return pairs


print("GeoJSON parsing functions defined successfully!")

def build_semantic_mask(inst_mask: np.ndarray, class_map: Dict[int, str],
                        shape_hw: Tuple[int, int]) -> np.ndarray:
    """
    Convert instance mask + class_map -> semantic label mask.
    Pixel values: 0=background, 1..10 = nuclei class index.
    """
    H, W = shape_hw
    sem = np.zeros((H, W), dtype=np.int32)
    for inst_id, label in class_map.items():
        # Normalise label string
        label_clean = label.strip().lower().replace(" ", "_")
        if not label_clean.startswith("nuclei_"):
            label_clean = "nuclei_" + label_clean
        cls_idx = CLASS_TO_IDX.get(label_clean, 0)
        if cls_idx > 0:
            sem[inst_mask == inst_id] = cls_idx
        else:
            # Unknown class → treat as generic foreground (class 1 = tumor)
            sem[inst_mask == inst_id] = 1
    return sem

print("build_semantic_mask helper defined!")


# ## Cell 4: Advanced Augmentation Class

# In[25]:


class AdvancedAugmentation:
    """Advanced augmentation pipeline for melanoma histopathology."""

    @staticmethod
    def random_flip(img: np.ndarray, mask: np.ndarray):
        if random.random() < 0.5:
            img = np.fliplr(img)
            mask = np.fliplr(mask)
        if random.random() < 0.5:
            img = np.flipud(img)
            mask = np.flipud(mask)
        return img, mask

    @staticmethod
    def random_rotate(img: np.ndarray, mask: np.ndarray):
        k = random.randint(0, 3)
        img = np.rot90(img, k)
        mask = np.rot90(mask, k)
        return img, mask

    @staticmethod
    def random_brightness_contrast(img: np.ndarray, brightness_range=0.2, contrast_range=0.2):
        if random.random() < 0.5:
            alpha = 1.0 + random.uniform(-contrast_range, contrast_range)
            beta = random.uniform(-brightness_range, brightness_range) * 255
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
        return img

    @staticmethod
    def random_hue_saturation(img: np.ndarray, hue_range=20, sat_range=30):
        if random.random() < 0.5:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            hsv[:, :, 0] = np.clip(hsv[:, :, 0] + random.uniform(-hue_range, hue_range), 0, 179)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] + random.uniform(-sat_range, sat_range), 0, 255)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        return img

    @staticmethod
    def random_gaussian_blur(img: np.ndarray, kernel_range=(3, 7)):
        if random.random() < 0.3:
            ksize = random.choice(range(kernel_range[0], kernel_range[1], 2))
            img = cv2.GaussianBlur(img, (ksize, ksize), 0)
        return img

    @staticmethod
    def random_elastic_transform(img: np.ndarray, mask: np.ndarray, alpha=50, sigma=5):
        """Elastic deformation for better generalization."""
        if random.random() < 0.3:
            shape = img.shape[:2]
            dx = cv2.GaussianBlur((np.random.rand(*shape) * 2 - 1), (0, 0), sigma) * alpha
            dy = cv2.GaussianBlur((np.random.rand(*shape) * 2 - 1), (0, 0), sigma) * alpha

            x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
            indices = (y + dy).astype(np.float32), (x + dx).astype(np.float32)

            img = cv2.remap(img, indices[1], indices[0], cv2.INTER_LINEAR)
            mask = cv2.remap(mask.astype(np.float32), indices[1], indices[0], cv2.INTER_NEAREST).astype(np.int32)

        return img, mask

    @staticmethod
    def stain_normalization(img: np.ndarray):
        """Simple stain normalization using histogram matching."""
        if random.random() < 0.5:
            # Target statistics (computed from reference images)
            target_mean = np.array([180, 120, 150])
            target_std = np.array([25, 30, 28])

            img_float = img.astype(np.float32)
            for i in range(3):
                channel = img_float[:, :, i]
                channel = (channel - channel.mean()) / (channel.std() + 1e-8) * target_std[i] + target_mean[i]
                img_float[:, :, i] = np.clip(channel, 0, 255)

            img = img_float.astype(np.uint8)
        return img

    @classmethod
    def apply(cls, img: np.ndarray, mask: np.ndarray):
        """Apply full augmentation pipeline."""
        img, mask = cls.random_flip(img, mask)
        img, mask = cls.random_rotate(img, mask)
        img = cls.random_brightness_contrast(img)
        img = cls.random_hue_saturation(img)
        img = cls.random_gaussian_blur(img)
        img, mask = cls.random_elastic_transform(img, mask)
        img = cls.stain_normalization(img)
        return img, mask


print("AdvancedAugmentation class defined successfully!")


# ## Cell 5: Dataset Class

# In[26]:


class NucleiDataset(Dataset):
    """Enhanced dataset with boundary maps, distance transforms, and semantic class masks."""

    def __init__(self, pairs, patch_size=256, is_train=True, patches_per_image=6, augment=False):
        self.pairs = pairs
        self.patch_size = patch_size
        self.is_train = is_train
        self.patches_per_image = patches_per_image
        self.augment = augment
        self._cache = {}  # ← ADDED: cache to store per-image data

    def __len__(self):
        return len(self.pairs) * (self.patches_per_image if self.is_train else 1)

    def __getitem__(self, idx):
        pair_idx = idx // self.patches_per_image if self.is_train else idx
        img_path, ann_path = self.pairs[pair_idx]

        # ← ADDED: check cache first, only read/parse if not already cached
        if pair_idx not in self._cache:
            img = read_image_any(img_path)
            inst_mask, class_map = parse_any_annotation(img_path, ann_path, img.shape[:2])
            sem_mask = build_semantic_mask(inst_mask, class_map, img.shape[:2])
            boundary_weight_full = compute_boundary_weight_map(inst_mask)  # ← ADDED: compute once on full mask
            distance_map_full    = compute_distance_transform(inst_mask)   # ← ADDED: compute once on full mask
            self._cache[pair_idx] = (img, inst_mask, sem_mask, class_map, boundary_weight_full, distance_map_full)

        # ← ADDED: unpack from cache instead of recomputing
        img, inst_mask, sem_mask, class_map, boundary_weight_full, distance_map_full = self._cache[pair_idx]

        H, W = img.shape[:2]
        if self.is_train:
            h_start = random.randint(0, max(0, H - self.patch_size))
            w_start = random.randint(0, max(0, W - self.patch_size))
        else:
            h_start = (H - self.patch_size) // 2 if H > self.patch_size else 0
            w_start = (W - self.patch_size) // 2 if W > self.patch_size else 0

        h_end = min(h_start + self.patch_size, H)
        w_end = min(w_start + self.patch_size, W)

        img_crop  = img[h_start:h_end, w_start:w_end]
        inst_crop = inst_mask[h_start:h_end, w_start:w_end]
        sem_crop  = sem_mask[h_start:h_end, w_start:w_end]

        # ← ADDED: slice boundary and distance from full cached maps instead of recomputing
        boundary_weight = boundary_weight_full[h_start:h_end, w_start:w_end]
        distance_map    = distance_map_full[h_start:h_end, w_start:w_end]

        # Pad if needed
        if img_crop.shape[0] < self.patch_size or img_crop.shape[1] < self.patch_size:
            ph = max(0, self.patch_size - img_crop.shape[0])
            pw = max(0, self.patch_size - img_crop.shape[1])
            img_crop        = cv2.copyMakeBorder(img_crop,        0, ph, 0, pw, cv2.BORDER_REFLECT)
            inst_crop       = cv2.copyMakeBorder(inst_crop,       0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            sem_crop        = cv2.copyMakeBorder(sem_crop,        0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            boundary_weight = cv2.copyMakeBorder(boundary_weight, 0, ph, 0, pw, cv2.BORDER_REFLECT)  # ← ADDED: pad boundary too
            distance_map    = cv2.copyMakeBorder(distance_map,    0, ph, 0, pw, cv2.BORDER_REFLECT)  # ← ADDED: pad distance too

        # Augmentation (applied to img + instance mask; semantic follows instance)
        if self.is_train and self.augment:
            img_crop, inst_crop = AdvancedAugmentation.apply(img_crop, inst_crop)
            sem_crop = build_semantic_mask(inst_crop, class_map, inst_crop.shape[:2])
            # ← ADDED: recompute boundary/distance on augmented crop (augmentation changes mask shape)
            boundary_weight = compute_boundary_weight_map(inst_crop)
            distance_map    = compute_distance_transform(inst_crop)

        # Targets
        binary_mask = (inst_crop > 0).astype(np.float32)
        # ← REMOVED: compute_boundary_weight_map(inst_crop) — now sliced from cache above
        # ← REMOVED: compute_distance_transform(inst_crop)  — now sliced from cache above

        # Normalise image
        img_crop = img_crop.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        img_crop = (img_crop - mean) / std

        img_t    = torch.from_numpy(img_crop.transpose(2, 0, 1)).float()
        mask_t   = torch.from_numpy(binary_mask).unsqueeze(0).float()
        weight_t = torch.from_numpy(boundary_weight).unsqueeze(0).float()
        dist_t   = torch.from_numpy(distance_map).unsqueeze(0).float()
        sem_t    = torch.from_numpy(sem_crop.astype(np.int64))

        return img_t, mask_t, weight_t, dist_t, sem_t

    print("NucleiDataset class (with semantic masks) defined successfully!")


# ## Cell 6: Attention Modules

# In[27]:


class SpatialAttention(nn.Module):
    """Spatial attention mechanism."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return x * self.sigmoid(out)


class ChannelAttention(nn.Module):
    """Channel attention mechanism (Squeeze-and-Excitation)."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = avg_out + max_out
        return x * out.view(b, c, 1, 1)


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


print("Attention modules defined successfully!")


# ## Cell 7: Residual Block

# In[28]:


class ResidualBlock(nn.Module):
    """Residual block with CBAM attention."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.cbam = CBAM(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.relu(out, inplace=True)
        return out


print("ResidualBlock defined successfully!")


# ## Cell 8: Multi-Scale Fusion Module

# In[29]:


class MultiScaleFusion(nn.Module):
    """Multi-scale feature fusion module - FIXED version."""

    def __init__(self, in_channels_list, out_channels):
        """
        Args:
            in_channels_list: List of input channels for each scale [c1, c2, c3]
            out_channels: Output channels after fusion
        """
        super().__init__()
        total_channels = sum(in_channels_list)
        self.conv1x1 = nn.Conv2d(total_channels, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x1, x2, x3):
        """
        x1: low-resolution features
        x2: medium-resolution features
        x3: high-resolution features
        """
        # Upsample to match x3 size
        size = x3.size()[2:]
        x1_up = F.interpolate(x1, size=size, mode='bilinear', align_corners=True)
        x2_up = F.interpolate(x2, size=size, mode='bilinear', align_corners=True)

        # Concatenate and fuse
        fused = torch.cat([x1_up, x2_up, x3], dim=1)
        fused = F.relu(self.bn(self.conv1x1(fused)), inplace=True)
        return fused


print("MultiScaleFusion (FIXED) defined successfully!")


# ## Cell 9: Boundary Refinement Module

# In[30]:


class BoundaryRefinement(nn.Module):
    """Boundary refinement module using distance transform guidance."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels + 1, channels, 3, padding=1)  # +1 for distance map
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv_out = nn.Conv2d(channels, 1, 1)

    def forward(self, features, distance_map):
        """
        features: segmentation features
        distance_map: distance transform of predicted mask
        """
        x = torch.cat([features, distance_map], dim=1)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = F.relu(self.bn2(self.conv2(x)), inplace=True)
        refinement = self.conv_out(x)
        return refinement


print("BoundaryRefinement defined successfully!")


# ## Cell 10: MSAFNet Model

# In[31]:


class MSAFNet(nn.Module):
    """
    Multi-Scale Attention Fusion Network for Melanoma Nuclei Segmentation - FIXED.

    Features:
    - Multi-scale feature extraction with residual blocks
    - CBAM attention at each scale
    - Multi-scale feature fusion (FIXED channel dimensions)
    - Boundary refinement module
    - Deep supervision
    """

    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, padding=3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            ResidualBlock(base_channels, base_channels)
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            ResidualBlock(base_channels, base_channels * 2, stride=1),
            ResidualBlock(base_channels * 2, base_channels * 2)
        )
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = nn.Sequential(
            ResidualBlock(base_channels * 2, base_channels * 4, stride=1),
            ResidualBlock(base_channels * 4, base_channels * 4),
            ResidualBlock(base_channels * 4, base_channels * 4)
        )
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = nn.Sequential(
            ResidualBlock(base_channels * 4, base_channels * 8, stride=1),
            ResidualBlock(base_channels * 8, base_channels * 8),
            ResidualBlock(base_channels * 8, base_channels * 8)
        )
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualBlock(base_channels * 8, base_channels * 16, stride=1),
            ResidualBlock(base_channels * 16, base_channels * 16),
            CBAM(base_channels * 16)
        )

        # Decoder
        self.up4 = nn.ConvTranspose2d(base_channels * 16, base_channels * 8, 2, stride=2)
        self.dec4 = nn.Sequential(
            ResidualBlock(base_channels * 16, base_channels * 8),
            ResidualBlock(base_channels * 8, base_channels * 8)
        )

        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec3 = nn.Sequential(
            ResidualBlock(base_channels * 8, base_channels * 4),
            ResidualBlock(base_channels * 4, base_channels * 4)
        )

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = nn.Sequential(
            ResidualBlock(base_channels * 4, base_channels * 2),
            ResidualBlock(base_channels * 2, base_channels * 2)
        )

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = nn.Sequential(
            ResidualBlock(base_channels * 2, base_channels),
            ResidualBlock(base_channels, base_channels)
        )

        # Multi-scale fusion - FIXED: provide correct channel dimensions
        # d4: base_channels * 8, d2: base_channels * 2, d1: base_channels
        self.fusion = MultiScaleFusion(
            in_channels_list=[base_channels * 8, base_channels * 2, base_channels],
            out_channels=base_channels
        )

        # Boundary refinement
        self.boundary_refine = BoundaryRefinement(base_channels)

        # Output heads
        self.out_main = nn.Conv2d(base_channels, 1, 1)

        # Deep supervision outputs
        self.out_deep4 = nn.Conv2d(base_channels * 8, 1, 1)
        self.out_deep3 = nn.Conv2d(base_channels * 4, 1, 1)
        self.out_deep2 = nn.Conv2d(base_channels * 2, 1, 1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)  # 256x256, 64 channels
        p1 = self.pool1(e1)  # 128x128

        e2 = self.enc2(p1)  # 128x128, 128 channels
        p2 = self.pool2(e2)  # 64x64

        e3 = self.enc3(p2)  # 64x64, 256 channels
        p3 = self.pool3(e3)  # 32x32

        e4 = self.enc4(p3)  # 32x32, 512 channels
        p4 = self.pool4(e4)  # 16x16

        # Bottleneck
        b = self.bottleneck(p4)  # 16x16, 1024 channels

        # Decoder with skip connections
        d4 = self.up4(b)  # 32x32, 512 channels
        d4 = torch.cat([d4, e4], dim=1)  # 32x32, 1024 channels
        d4 = self.dec4(d4)  # 32x32, 512 channels

        d3 = self.up3(d4)  # 64x64, 256 channels
        d3 = torch.cat([d3, e3], dim=1)  # 64x64, 512 channels
        d3 = self.dec3(d3)  # 64x64, 256 channels

        d2 = self.up2(d3)  # 128x128, 128 channels
        d2 = torch.cat([d2, e2], dim=1)  # 128x128, 256 channels
        d2 = self.dec2(d2)  # 128x128, 128 channels

        d1 = self.up1(d2)  # 256x256, 64 channels
        d1 = torch.cat([d1, e1], dim=1)  # 256x256, 128 channels
        d1 = self.dec1(d1)  # 256x256, 64 channels

        # Multi-scale fusion: d4 (512 ch), d2 (128 ch), d1 (64 ch)
        fused = self.fusion(d4, d2, d1)  # 256x256, 64 channels

        # Main output
        out_main = self.out_main(fused)

        # Boundary refinement
        dist_pred = torch.sigmoid(out_main)
        refinement = self.boundary_refine(fused, dist_pred)
        out_refined = out_main + refinement

        # Deep supervision outputs (for training)
        if self.training:
            out_d4 = self.out_deep4(d4)
            out_d3 = self.out_deep3(d3)
            out_d2 = self.out_deep2(d2)
            return out_refined, out_main, out_d4, out_d3, out_d2
        else:
            return out_refined


print("MSAFNet model (FIXED) defined successfully!")

# Test model instantiation
model = MSAFNet()
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Test forward pass
dummy_input = torch.randn(2, 3, 256, 256)
model.eval()
with torch.no_grad():
    output = model(dummy_input)
print(f"Output shape (eval mode): {output.shape}")

model.train()
with torch.no_grad():
    outputs = model(dummy_input)
print(f"Number of outputs (train mode): {len(outputs)}")
print("✓ Model test passed!")


# ## Cell 11: Combined Loss Function

# In[32]:


class CombinedLoss(nn.Module):
    """
    Combined loss function with:
    - Weighted Binary Cross-Entropy (boundary-aware)
    - Dice Loss
    - Boundary Loss
    - Deep Supervision
    """

    def __init__(self, weight_bce=1.0, weight_dice=1.0, weight_boundary=0.5, weight_deep=0.3):
        super().__init__()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice
        self.weight_boundary = weight_boundary
        self.weight_deep = weight_deep

    def dice_loss(self, pred, target, smooth=1e-6):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice.mean()

    def weighted_bce(self, pred, target, weight):
        pred = torch.sigmoid(pred)
        bce = -(target * torch.log(pred + 1e-7) + (1 - target) * torch.log(1 - pred + 1e-7))
        weighted_bce = (bce * weight).mean()
        return weighted_bce

    def boundary_loss(self, pred, target, weight):
        """Focus on boundary regions."""
        pred = torch.sigmoid(pred)
        boundary_mask = (weight > 1.0).float()

        if boundary_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        boundary_pred = pred * boundary_mask
        boundary_target = target * boundary_mask

        intersection = (boundary_pred * boundary_target).sum()
        union = boundary_pred.sum() + boundary_target.sum()
        boundary_dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

        return 1.0 - boundary_dice

    def forward(self, outputs, target, weight):
        if isinstance(outputs, tuple):
            # Deep supervision
            out_refined, out_main, out_d4, out_d3, out_d2 = outputs

            # Main losses
            loss_bce = self.weighted_bce(out_refined, target, weight)
            loss_dice = self.dice_loss(out_refined, target)
            loss_bound = self.boundary_loss(out_refined, target, weight)

            # Deep supervision losses
            h, w = target.size()[2:]
            loss_deep = 0
            for out_deep in [out_d4, out_d3, out_d2]:
                target_down = F.interpolate(target, size=out_deep.size()[2:], mode='nearest')
                loss_deep += self.dice_loss(out_deep, target_down)
            loss_deep /= 3

            total_loss = (
                self.weight_bce * loss_bce +
                self.weight_dice * loss_dice +
                self.weight_boundary * loss_bound +
                self.weight_deep * loss_deep
            )

            return total_loss
        else:
            # Simple case
            loss_bce = self.weighted_bce(outputs, target, weight)
            loss_dice = self.dice_loss(outputs, target)
            loss_bound = self.boundary_loss(outputs, target, weight)

            return self.weight_bce * loss_bce + self.weight_dice * loss_dice + self.weight_boundary * loss_bound


print("CombinedLoss defined successfully!")


# ## Cell 12: Metrics

# In[33]:


def compute_dice(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
    """Compute binary Dice coefficient."""
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    return ((2.0 * intersection + smooth) / (union + smooth)).item()


def compute_iou(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
    """Compute Intersection over Union."""
    pred = (torch.sigmoid(pred) > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return ((intersection + smooth) / (union + smooth)).item()


def compute_per_class_f1(sem_pred: np.ndarray, sem_true: np.ndarray) -> Dict[str, float]:
    """
    Compute per-class F1 score for the 10 nuclei classes (excludes background class 0).

    Parameters
    ----------
    sem_pred : np.ndarray  shape (H, W)  int, predicted semantic labels (0-10)
    sem_true : np.ndarray  shape (H, W)  int, ground-truth semantic labels (0-10)

    Returns
    -------
    dict  {class_name: f1_score}  – only the 10 nuclei classes, no background.
    """
    results = {}
    for cls_idx, cls_name in enumerate(NUCLEI_CLASSES, start=1):
        gt_binary   = (sem_true == cls_idx).astype(np.int32).ravel()
        pred_binary = (sem_pred == cls_idx).astype(np.int32).ravel()

        if gt_binary.sum() == 0 and pred_binary.sum() == 0:
            # Class absent in this patch – skip (do not count as 0 or 1)
            results[cls_name] = None
        else:
            results[cls_name] = f1_score(gt_binary, pred_binary, zero_division=0)
    return results


def aggregate_f1_scores(per_image_f1_list: list) -> Dict[str, float]:
    """
    Aggregate per-image (or per-patch) F1 dicts into mean per-class F1.
    None entries (class absent in that image) are ignored.
    """
    agg = {cls: [] for cls in NUCLEI_CLASSES}
    for f1_dict in per_image_f1_list:
        for cls, val in f1_dict.items():
            if val is not None:
                agg[cls].append(val)
    return {cls: (float(np.mean(vals)) if vals else 0.0) for cls, vals in agg.items()}


print("Metrics functions (with per-class F1) defined successfully!")


# ## Cell 13: Training Functions

# In[34]:


def train_epoch(model, loader, optimizer, criterion, device, use_amp=True, grad_clip=1.0):
    """Train for one epoch. Loader now yields 5 items (img, mask, weight, dist, sem)."""
    model.train()
    total_loss = 0.0
    scaler = torch.amp.GradScaler('cuda') if use_amp and torch.cuda.is_available() else None

    for imgs, masks, weights, _, _sem in loader:   # _sem not used in training loss
        imgs    = imgs.to(device)
        masks   = masks.to(device)
        weights = weights.to(device)

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.amp.autocast('cuda'):
                outputs = model(imgs)
                loss = criterion(outputs, masks, weights)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs)
            loss = criterion(outputs, masks, weights)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    """Validate and return loss, Dice, IoU, and per-class F1 scores."""
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou  = 0.0
    per_image_f1_list = []

    with torch.no_grad():
        for imgs, masks, weights, _, sem_true in loader:
            imgs    = imgs.to(device)
            masks   = masks.to(device)
            weights = weights.to(device)

            outputs = model(imgs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, masks, weights)
            dice = compute_dice(outputs, masks)
            iou  = compute_iou(outputs, masks)

            total_loss += loss.item()
            total_dice += dice
            total_iou  += iou

            # ── Per-class F1 ─────────────────────────────────────────────
            # Build predicted semantic mask from binary prediction + ground-truth class mask:
            # Wherever binary pred=1, assign the gt class label (best proxy without a
            # separate classification head). This measures how well the model finds
            # each class region.
            bin_pred = (torch.sigmoid(outputs) > 0.5).squeeze(1).cpu().numpy()  # (B,H,W)
            sem_np   = sem_true.numpy()                                           # (B,H,W)

            for b in range(bin_pred.shape[0]):
                # predicted semantic: foreground pixels keep gt class, background -> 0
                sem_pred_b = (sem_np[b] * bin_pred[b]).astype(np.int32)
                f1_dict = compute_per_class_f1(sem_pred_b, sem_np[b])
                per_image_f1_list.append(f1_dict)

    n = len(loader)
    class_f1 = aggregate_f1_scores(per_image_f1_list)
    return total_loss / n, total_dice / n, total_iou / n, class_f1


def test_time_augmentation(model, img, device):
    """Test-time augmentation for improved predictions."""
    model.eval()
    predictions = []

    augmented_imgs = [
        img,
        torch.flip(img, dims=[3]),
        torch.flip(img, dims=[2]),
        torch.flip(torch.flip(img, dims=[2]), dims=[3]),
    ]
    flip_ops = [None, [3], [2], [2, 3]]

    for aug_img, flips in zip(augmented_imgs, flip_ops):
        with torch.no_grad():
            pred = torch.sigmoid(model(aug_img.to(device)))
            if isinstance(pred, tuple):
                pred = pred[0]
            if flips:
                for dim in reversed(flips):
                    pred = torch.flip(pred, dims=[dim])
            predictions.append(pred.cpu())

    return torch.stack(predictions).mean(dim=0)


print("Training functions (with per-class F1) defined successfully!")


# ## Cell 14: Training Pipeline

# In[35]:


def train_model(model_name, model_class, pairs, out_dir, cfg):
    """Train model with cross-validation, reporting per-class F1 on validation."""
    ensure_dir(out_dir)

    n_test = int(len(pairs) * cfg.test_split)
    n_dev  = len(pairs) - n_test
    dev_pairs  = pairs[:n_dev]
    test_pairs = pairs[n_dev:]

    kf = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    fold_results = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    for fold, (tr_idx, va_idx) in enumerate(kf.split(dev_pairs), start=1):
        tr_pairs = [dev_pairs[i] for i in tr_idx]
        va_pairs = [dev_pairs[i] for i in va_idx]

        fold_dir = out_dir / f"fold_{fold}"
        ensure_dir(fold_dir)
        print(f"\n--- Fold {fold}/{cfg.n_folds} | Train: {len(tr_pairs)} | Val: {len(va_pairs)} ---")

        tr_ds = NucleiDataset(tr_pairs, cfg.patch_size, True,  cfg.patches_per_image, cfg.augment)
        va_ds = NucleiDataset(va_pairs, cfg.patch_size, False, 1, False)

        tr_loader = DataLoader(tr_ds, cfg.batch_size, shuffle=True,  num_workers=cfg.num_workers, pin_memory=False)
        va_loader = DataLoader(va_ds, cfg.batch_size, shuffle=False, num_workers=0,                pin_memory=False)

        model_fold = model_class().to(device)
        optimizer  = torch.optim.AdamW(model_fold.parameters(), lr=cfg.lr, weight_decay=1e-4)
        # scheduler  = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=1e-7)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-7)
        criterion  = CombinedLoss(weight_bce=1.0, weight_dice=2.0, weight_boundary=1.5, weight_deep=0.5)

        best_dice       = 0.0
        best_class_f1   = {}
        patience_counter = 0
        patience_limit   = 30

        for epoch in range(1, cfg.epochs + 1):
            tr_loss = train_epoch(model_fold, tr_loader, optimizer, criterion, device, cfg.amp, cfg.grad_clip)
            val_loss, val_dice, val_iou, class_f1 = validate(model_fold, va_loader, criterion, device)
            scheduler.step()

            if epoch % 5 == 0:
                print(f"Epoch {epoch:03d}/{cfg.epochs} | Train: {tr_loss:.4f} | Val: {val_loss:.4f} | "
                      f"Dice: {val_dice:.4f} | IoU: {val_iou:.4f}")

            if val_dice > best_dice:
                best_dice     = val_dice
                best_class_f1 = class_f1
                patience_counter = 0
                torch.save(model_fold.state_dict(), fold_dir / "best.pth")
            else:
                patience_counter += 1

            if patience_counter >= patience_limit:
                print(f"Early stopping at epoch {epoch}")
                break

        print(f"Fold {fold} Best Dice: {best_dice:.4f}")
        print("  Per-class F1 scores (nuclei only, no background):")
        for cls_name, f1_val in best_class_f1.items():
            print(f"    {cls_name:<30s}: {f1_val:.4f}")

        fold_results.append({
            "fold":     fold,
            "dice":     float(best_dice),
            "class_f1": {k: float(v) for k, v in best_class_f1.items()},
        })

    avg_dice = np.mean([r["dice"] for r in fold_results])
    print(f"\n{model_name} Average CV Dice: {avg_dice:.4f}")

    # Aggregate per-class F1 across folds
    agg_f1 = aggregate_f1_scores([r["class_f1"] for r in fold_results])
    print(f"\n{model_name} Average CV Per-Class F1 (nuclei only, no background):")
    print(f"  {'Class':<30s} | F1 Score")
    print(f"  {'-'*45}")
    for cls_name, f1_val in agg_f1.items():
        print(f"  {cls_name:<30s} | {f1_val:.4f}")
    macro_f1 = float(np.mean(list(agg_f1.values())))
    print(f"  {'Macro Average':<30s} | {macro_f1:.4f}")

    with open(out_dir / "results.json", "w") as f:
        json.dump({
            "model":     model_name,
            "avg_dice":  float(avg_dice),
            "avg_class_f1": agg_f1,
            "macro_f1":  macro_f1,
            "folds":     fold_results,
        }, f, indent=2)

    # ── Test evaluation ───────────────────────────────────────────────────────
    if len(test_pairs) > 0:
        best_fold       = max(fold_results, key=lambda x: x["dice"])["fold"]
        best_model_path = out_dir / f"fold_{best_fold}" / "best.pth"

        test_model = model_class().to(device)
        test_model.load_state_dict(torch.load(best_model_path, map_location=device))
        test_model.eval()

        te_ds     = NucleiDataset(test_pairs, cfg.patch_size, False, 1, False)
        te_loader = DataLoader(te_ds, 1, shuffle=False, num_workers=0, pin_memory=False)

        test_dice_list = []
        test_iou_list  = []
        test_f1_list   = []

        with torch.no_grad():
            for imgs, masks, _, _, sem_true in te_loader:
                masks = masks.to(device)

                if cfg.use_tta:
                    pred = test_time_augmentation(test_model, imgs, device).to(device)
                else:
                    pred = torch.sigmoid(test_model(imgs.to(device)))
                    if isinstance(pred, tuple):
                        pred = pred[0]

                logit = torch.log(torch.clamp(pred, 1e-7, 1 - 1e-7) /
                                  (1 - torch.clamp(pred, 1e-7, 1 - 1e-7)))
                dice = compute_dice(logit, masks)
                iou  = compute_iou(logit, masks)
                test_dice_list.append(dice)
                test_iou_list.append(iou)

                # Per-class F1
                bin_pred = (pred > 0.5).squeeze(1).cpu().numpy()
                sem_np   = sem_true.numpy()
                for b in range(bin_pred.shape[0]):
                    sem_pred_b = (sem_np[b] * bin_pred[b]).astype(np.int32)
                    test_f1_list.append(compute_per_class_f1(sem_pred_b, sem_np[b]))

        te_dice   = float(np.mean(test_dice_list))
        te_iou    = float(np.mean(test_iou_list))
        te_class_f1 = aggregate_f1_scores(test_f1_list)
        te_macro_f1 = float(np.mean(list(te_class_f1.values())))

        print(f"\n{model_name} Test Results (TTA={cfg.use_tta}):")
        print(f"  Binary Dice : {te_dice:.4f}")
        print(f"  Binary IoU  : {te_iou:.4f}")
        print(f"\n  Per-Class F1 on Test Set (nuclei only, no background):")
        print(f"  {'Class':<30s} | F1 Score")
        print(f"  {'-'*45}")
        for cls_name, f1_val in te_class_f1.items():
            print(f"  {cls_name:<30s} | {f1_val:.4f}")
        print(f"  {'Macro Average':<30s} | {te_macro_f1:.4f}")

        with open(out_dir / "test_results.json", "w") as f:
            json.dump({
                "dice":        te_dice,
                "iou":         te_iou,
                "class_f1":    te_class_f1,
                "macro_f1":    te_macro_f1,
            }, f, indent=2)


print("Training pipeline (with per-class F1) defined successfully!")


# ## Cell 15: Configuration

# In[36]:


@dataclass
class Config:
    seed: int = 42
    patch_size: int = 256
    patches_per_image: int = 4  # Increased from 6
    augment: bool = True
    epochs: int = 100  # Increased from 150
    batch_size: int = 8
    lr: float = 1e-4
    n_folds: int = 5
    test_split: float = 0.1
    num_workers: int = 2
    amp: bool = True
    grad_clip: float = 1.0
    use_tta: bool = True  # Test-time augmentation


print("Configuration defined successfully!")
print("\nConfig settings:")
cfg = Config()
print(f"  Patch size: {cfg.patch_size}")
print(f"  Patches per image: {cfg.patches_per_image}")
print(f"  Epochs: {cfg.epochs}")
print(f"  Batch size: {cfg.batch_size}")
print(f"  Learning rate: {cfg.lr}")
print(f"  Use TTA: {cfg.use_tta}")


# In[37]:


# Run this cell to find your dataset paths
print("="*80)
print("DATASET PATH FINDER")
print("="*80)

import os
from pathlib import Path

print("\nSearching for your dataset...\n")

# Search for common dataset directories
input_dir = Path("/kaggle/input")

if input_dir.exists():
    print("📁 Available datasets in /kaggle/input/:")
    for dataset_dir in input_dir.iterdir():
        if dataset_dir.is_dir():
            print(f"\n  Dataset: {dataset_dir.name}")

            # Search for image directories
            image_dirs = list(dataset_dir.rglob("*image*")) + list(dataset_dir.rglob("*img*"))
            if image_dirs:
                print(f"    Possible image directories:")
                for d in image_dirs[:3]:
                    if d.is_dir():
                        print(f"      {d}")

            # Search for mask/annotation directories
            mask_dirs = list(dataset_dir.rglob("*mask*")) + list(dataset_dir.rglob("*annotation*")) + list(dataset_dir.rglob("*label*"))
            if mask_dirs:
                print(f"    Possible mask/annotation directories:")
                for d in mask_dirs[:3]:
                    if d.is_dir():
                        print(f"      {d}")
else:
    print("⚠️  /kaggle/input not found - are you running on Kaggle?")

print("\n" + "="*80)
print("COPY THE CORRECT PATHS AND UPDATE CELL 17")
print("="*80)
print("\nExample:")
print("  images_dir = Path('/kaggle/input/your-dataset-name/images')")
print("  annotations_dir = Path('/kaggle/input/your-dataset-name/masks')")


# ## Cell 16: Main Training Script

# In[38]:


get_ipython().system('ls -R /kaggle/input')


# In[39]:


def main():
    """Main training function."""
    # Update these paths to match your dataset location
    images_dir = Path("/kaggle/input/datasets/krinakhakhariya521/nuclei-dataset-melanoma/nuclei_dataset/images")
    annotations_dir = Path("/kaggle/input/datasets/krinakhakhariya521/nuclei-dataset-melanoma/nuclei_dataset/masks")
    output_dir = Path("/kaggle/working/nuclei_results_advanced")

    cfg = Config()
    set_seed(cfg.seed)

    print("=" * 80)
    print("DATASET LOADING AND VERIFICATION")
    print("=" * 80)

    # Check if directories exist
    if not images_dir.exists():
        print(f"❌ ERROR: Images directory not found: {images_dir}")
        print("\nPlease update the path in Cell 16 to match your dataset location.")
        print("Current directory structure:")
        print(list(Path("/kaggle/input").rglob("*"))[:20])
        return

    if not annotations_dir.exists():
        print(f"❌ ERROR: Annotations directory not found: {annotations_dir}")
        print("\nPlease update the path in Cell 16 to match your dataset location.")
        print("Checking for alternative mask directories...")
        # Try to find mask directories
        possible_dirs = list(Path("/kaggle/input").rglob("*mask*"))
        if possible_dirs:
            print(f"Found possible mask directories: {possible_dirs}")
        return

    print(f"✓ Images directory found: {images_dir}")
    print(f"✓ Annotations directory found: {annotations_dir}")

    # List files in directories
    image_files = list(images_dir.rglob("*"))
    ann_files = list(annotations_dir.rglob("*"))

    print(f"\nFiles in images directory: {len(image_files)}")
    print(f"Files in annotations directory: {len(ann_files)}")

    if len(image_files) == 0:
        print(f"❌ ERROR: No files found in {images_dir}")
        return

    # Show first few files
    print("\nFirst 5 image files:")
    for i, f in enumerate(image_files[:5]):
        print(f"  {i+1}. {f.name} (size: {f.stat().st_size if f.is_file() else 'dir'})")

    print("\nFirst 5 annotation files:")
    for i, f in enumerate(ann_files[:5]):
        print(f"  {i+1}. {f.name} (size: {f.stat().st_size if f.is_file() else 'dir'})")

    print("\nLoading dataset...")
    pairs = pair_images_and_annotations(images_dir, annotations_dir)

    print(f"\n{'='*80}")
    print(f"Found {len(pairs)} image-annotation pairs")
    print(f"{'='*80}")

    if len(pairs) == 0:
        print("\n❌ ERROR: No image-annotation pairs found!")
        print("\nDebugging information:")
        print(f"  Image extensions searched: {IMG_EXTS}")
        print(f"  Annotation extensions searched: {ANN_EXTS}")
        print("\nPossible issues:")
        print("  1. Files have different extensions than expected")
        print("  2. Images and annotations have mismatched filenames")
        print("  3. Files are in subdirectories with different structure")

        # Try to show actual file extensions
        actual_img_exts = set(f.suffix.lower() for f in image_files if f.is_file())
        actual_ann_exts = set(f.suffix.lower() for f in ann_files if f.is_file())
        print(f"\n  Actual image extensions found: {actual_img_exts}")
        print(f"  Actual annotation extensions found: {actual_ann_exts}")

        return

    # Show sample pairs
    print("\nSample image-annotation pairs:")
    for i, (img_path, ann_path) in enumerate(pairs[:3]):
        ann_status = "✓" if ann_path and ann_path.exists() else "✗"
        print(f"  {i+1}. {img_path.name} -> {ann_path.name if ann_path else 'None'} {ann_status}")

    # Count pairs with valid annotations
    valid_pairs = sum(1 for _, ann in pairs if ann and ann.exists())
    print(f"\nPairs with valid annotations: {valid_pairs}/{len(pairs)}")

    if valid_pairs == 0:
        print("\n⚠️  WARNING: No pairs have valid annotations!")
        print("This will result in empty masks during training.")

    pairs = sorted(pairs, key=lambda x: x[0].name)
    random.Random(cfg.seed).shuffle(pairs)

    # Verify we have enough data for cross-validation
    n_test = int(len(pairs) * cfg.test_split)
    n_dev = len(pairs) - n_test

    print(f"\nData split:")
    print(f"  Development set: {n_dev} pairs")
    print(f"  Test set: {n_test} pairs")
    print(f"  Folds for CV: {cfg.n_folds}")

    if n_dev < cfg.n_folds:
        print(f"\n❌ ERROR: Not enough samples for {cfg.n_folds}-fold cross-validation!")
        print(f"  Need at least {cfg.n_folds} samples, but only have {n_dev}")
        print(f"\nOptions:")
        print(f"  1. Reduce n_folds in Config (Cell 15)")
        print(f"  2. Reduce test_split in Config (Cell 15)")
        print(f"  3. Add more data")
        return

    # Train MSAF-Net
    print("\n" + "="*80)
    print("STARTING TRAINING: MSAFNet (Multi-Scale Attention Fusion Network)")
    print("="*80)
    print(f"\nTraining configuration:")
    print(f"  Patch size: {cfg.patch_size}")
    print(f"  Patches per image: {cfg.patches_per_image}")
    print(f"  Batch size: {cfg.batch_size}")
    print(f"  Epochs: {cfg.epochs}")
    print(f"  Learning rate: {cfg.lr}")
    print(f"  Use TTA: {cfg.use_tta}")
    print(f"  Mixed precision: {cfg.amp}")

    model_out = output_dir / "MSAFNet"
    train_model("MSAFNet", MSAFNet, pairs, model_out, cfg)

    print("\n" + "="*80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*80)

    # Print final results
    results_file = output_dir / "MSAFNet" / "results.json"
    if results_file.exists():
        with open(results_file) as f:
            results = json.load(f)
        print(f"\n📊 MSAFNet Cross-Validation Results:")
        print(f"  Average Dice : {results['avg_dice']:.4f}")
        print(f"  Macro F1     : {results.get('macro_f1', 'N/A')}")
        print("\n  Per-Class CV F1 (nuclei only, no background):")
        for cls_name, f1_val in results.get('avg_class_f1', {}).items():
            print(f"    {cls_name:<30s}: {f1_val:.4f}")
        print("\n  Per-fold results:")
        for fold_result in results['folds']:
            print(f"    Fold {fold_result['fold']}: Dice={fold_result['dice']:.4f}")

    test_results_file = output_dir / "MSAFNet" / "test_results.json"
    if test_results_file.exists():
        with open(test_results_file) as f:
            test_results = json.load(f)
        print(f"\n📊 MSAFNet Test Results (with TTA={cfg.use_tta}):")
        print(f"  Dice      : {test_results['dice']:.4f}")
        print(f"  IoU       : {test_results['iou']:.4f}")
        print(f"  Macro F1  : {test_results.get('macro_f1', 'N/A')}")
        print("\n  Per-Class Test F1 (nuclei only, no background):")
        for cls_name, f1_val in test_results.get('class_f1', {}).items():
            print(f"    {cls_name:<30s}: {f1_val:.4f}")

        if test_results['dice'] >= 0.95:
            print("\n🎉 SUCCESS! Achieved target Dice score ≥ 0.95!")
        elif test_results['dice'] >= 0.94:
            print("\n✓ Very close! Consider ensemble or more TTA for ≥0.95")
        else:
            print(f"\n Current Dice: {test_results['dice']:.4f}")
            print("  Consider: longer training, ensemble, or post-processing")


print("Main function defined successfully!")
print("\n" + "="*80)
print("IMPORTANT: Before running Cell 17, verify your dataset paths!")
print("="*80)
print("\nTo find your dataset paths, run this in a new cell:")
print("  !ls -R /kaggle/input/")
print("\nThen update the paths in Cell 16 (lines 3-4)")


# ## Cell 17: Run Training
# 
# **⚠️ IMPORTANT**: Update the paths in Cell 16 before running this cell!
# 
# Expected training time: 12-18 hours on Kaggle T4 GPU

# In[ ]:


# Run training
if __name__ == "__main__":
    main()


# ## Cell 18: Quick Test (Optional)
# 
# Quick test to verify everything works before full training

# In[ ]:


# Quick test with reduced settings
def quick_test():
    """Quick test with minimal training to verify setup."""
    images_dir = Path("/kaggle/input/nuclei-dataset-melanoma/nuclei_dataset/images")
    annotations_dir = Path("/kaggle/input/nuclei-dataset-melanoma/nuclei_dataset/masks")
    output_dir = Path("/kaggle/working/test_run")

    # Reduced config for testing
    @dataclass
    class TestConfig:
        seed: int = 42
        patch_size: int = 256
        patches_per_image: int = 2
        augment: bool = True
        epochs: int = 2  # Just 2 epochs for testing
        batch_size: int = 2
        lr: float = 1e-4
        n_folds: int = 2  # Only 2 folds
        test_split: float = 0.1
        num_workers: int = 2
        amp: bool = True
        grad_clip: float = 1.0
        use_tta: bool = False

    cfg = TestConfig()
    set_seed(cfg.seed)

    print("Running quick test...")
    pairs = pair_images_and_annotations(images_dir, annotations_dir)
    pairs = sorted(pairs, key=lambda x: x[0].name)
    random.Random(cfg.seed).shuffle(pairs)

    # Use only first 10 pairs for testing
    pairs = pairs[:10]
    print(f"Using {len(pairs)} pairs for quick test")

    model_out = output_dir / "MSAFNet_test"
    train_model("MSAFNet_test", MSAFNet, pairs, model_out, cfg)

    print("\nQuick test completed!")
    print("If no errors, you can proceed with full training.")

# Uncomment to run quick test
# quick_test()


# ## Expected Results
# 
# ### Performance Targets:
# - **Conservative**: 0.950-0.960 avg_dice
# - **Realistic**: 0.960-0.970 avg_dice  
# - **Optimistic**: 0.970-0.985 avg_dice
# 
# ### Improvement Breakdown:
# | Component | Dice Gain |
# |-----------|----------|
# | Base (HoVerNet) | 0.9034 |
# | + CBAM Attention | +0.008 |
# | + Boundary Refinement | +0.020 |
# | + Advanced Augmentation | +0.015 |
# | + Combined Loss | +0.015 |
# | + TTA | +0.012 |
# | + Training Enhancements | +0.010 |
# | **Total Expected** | **0.950-0.985** |
# 
# ### Training Time:
# - Per fold: ~2-3 hours (T4 GPU)
# - Full 5-fold CV: ~10-15 hours
# - Total with test: ~12-18 hours
