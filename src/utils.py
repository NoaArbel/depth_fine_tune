import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


MAX_DEPTH = 125.0  # depth cap of the AirSim dataset, in GT units


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once (safe to call from scripts or notebooks)."""
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

def load_gt_depth(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)

def visualize_depth_predictions(
    model,
    test_ds,
    device: str,
    save_dir: Path,
    prefix: str,
    n: int = 5,
    pred_space: str = "depth",
) -> None:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    n = min(n, len(test_ds))

    model.eval()
    with torch.no_grad():
        for i in range(n):
            sample = test_ds[i]
            pixel_values = sample["pixel_values"].unsqueeze(0).to(device)
            gt = sample["depth"].numpy()
            stem = test_ds.stems[i]

            outputs = model(pixel_values=pixel_values)
            pred_raw = outputs.predicted_depth.cpu()  # (1, H', W')
            pred_np = F.interpolate(
                pred_raw.unsqueeze(1),
                size=gt.shape,
                mode="bilinear",
                align_corners=False,
            ).squeeze().numpy()

            pred_aligned = align_prediction(pred_np, gt, pred_space)

            error = np.zeros_like(gt)
            mask = gt > 0
            error[mask] = np.abs(pred_aligned[mask] - gt[mask])

            vmin, vmax = gt[mask].min(), gt[mask].max()
            rgb = Image.open(test_ds.rgb_dir / f"{stem}.png").convert("RGB")

            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(f"{prefix} — {stem}")
            axes = axes.flatten()

            axes[0].imshow(rgb)
            axes[0].set_title("RGB")
            axes[0].axis("off")

            im1 = axes[1].imshow(pred_aligned, cmap="plasma", vmin=vmin, vmax=vmax)
            axes[1].set_title("Predicted Depth")
            axes[1].axis("off")
            plt.colorbar(im1, ax=axes[1])

            im2 = axes[2].imshow(gt, cmap="plasma", vmin=vmin, vmax=vmax)
            axes[2].set_title("GT Depth")
            axes[2].axis("off")
            plt.colorbar(im2, ax=axes[2])

            im3 = axes[3].imshow(error, cmap="hot")
            axes[3].set_title("Absolute Error")
            axes[3].axis("off")
            plt.colorbar(im3, ax=axes[3])

            plt.tight_layout()
            plt.savefig(save_dir / f"{prefix}_{stem}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)


def align_scale_shift(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    Least-squares scale+shift alignment: fit  pred_aligned = scale * pred + shift
    so that pred_aligned matches gt in a least-squares sense.

    pred and gt must be in the same space (both depth or both inverse depth).
    For a model that outputs inverse depth, use align_disparity_to_depth.
    """
    mask = gt > 0
    p = pred[mask].reshape(-1, 1)
    g = gt[mask].flatten()
    A = np.hstack([p, np.ones_like(p)])
    result, _, _, _ = np.linalg.lstsq(A, g, rcond=None)
    scale, shift = float(result[0]), float(result[1])
    return pred * scale + shift


def align_disparity_to_depth(pred: np.ndarray, gt: np.ndarray, max_depth: float = MAX_DEPTH) -> np.ndarray:
    """
    MiDaS-style alignment for models that output relative inverse depth (disparity),
    such as the pretrained Depth Anything V2: fit  scale * pred + shift  to 1 / gt
    by least squares, then invert the result back to depth.

    Aligned disparity is floored at 1 / max_depth, so zero or negative values
    (typically sky) become max_depth instead of infinity or a negative depth.
    """
    mask = gt > 0
    gt_disparity = np.zeros(gt.shape, dtype=np.float64)
    gt_disparity[mask] = 1.0 / gt[mask]  # invalid pixels stay 0 and are ignored by the fit
    disparity = align_scale_shift(pred.astype(np.float64), gt_disparity)
    return (1.0 / np.maximum(disparity, 1.0 / max_depth)).astype(np.float32)


def align_prediction(pred: np.ndarray, gt: np.ndarray, pred_space: str = "depth") -> np.ndarray:
    """
    Align a raw prediction to metric GT depth, in the space the model predicts in.

    "depth":     models fine-tuned here (the training loss compares pred to depth directly)
    "disparity": the pretrained Depth Anything V2 baseline (relative inverse depth)
    """
    if pred_space == "depth":
        return np.clip(align_scale_shift(pred, gt), 0, None)
    if pred_space == "disparity":
        return align_disparity_to_depth(pred, gt)
    raise ValueError(f"pred_space must be 'depth' or 'disparity', got {pred_space!r}")