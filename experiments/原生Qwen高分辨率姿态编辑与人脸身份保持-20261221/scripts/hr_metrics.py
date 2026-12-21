"""Unenhanced multi-mode face ROI extraction, identity, sharpness, and image-quality metrics."""

import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

# Canonical InsightFace ArcFace 112x112 5-point destination template
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_crop_direct(rgb_np: np.ndarray, lm5: np.ndarray, size: int = 256) -> Image.Image:
    """Warp directly from original full-res RGB to `size x size` via 5-pt similarity transform.
    Never downscales to 112 first!
    """
    src = np.asarray(lm5, dtype=np.float32).reshape(5, 2)
    dst = ARCFACE_DST_112 * (float(size) / 112.0)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
    warped = cv2.warpAffine(
        rgb_np,
        M,
        (size, size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return Image.fromarray(warped)


def raw_box_crop(rgb_np: np.ndarray, box_xyxy, pad_scale: float = 1.45) -> Image.Image:
    """Raw pixel crop around box_xyxy with zero resizing or geometric warping."""
    h, w = rgb_np.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(16.0, max(x2 - x1, y2 - y1) * pad_scale)
    rx1 = max(0, int(math.floor(cx - 0.5 * side)))
    ry1 = max(0, int(math.floor(cy - 0.5 * side)))
    rx2 = min(w, int(math.ceil(cx + 0.5 * side)))
    ry2 = min(h, int(math.ceil(cy + 0.5 * side)))
    if rx2 <= rx1 or ry2 <= ry1:
        rx1, ry1, rx2, ry2 = 0, 0, min(w, 64), min(h, 64)
    return Image.fromarray(rgb_np[ry1:ry2, rx1:rx2].copy())


def sharpness_metrics(pil_im: Image.Image) -> dict:
    """Compute Laplacian variance, Tenengrad, HF FFT energy ratio, and RMS local contrast."""
    gray = cv2.cvtColor(np.asarray(pil_im.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float64)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    h, w = gray.shape
    f = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    mag2 = np.abs(f) ** 2
    yy, xx = np.ogrid[:h, :w]
    r_cut = 0.12 * min(h, w)
    r2 = (yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2
    hf_ratio = float(mag2[r2 >= r_cut ** 2].sum() / max(mag2.sum(), 1e-12))

    # Local contrast: mean local std in 7x7 window
    k = (7, 7)
    mu = cv2.GaussianBlur(gray, k, 1.5)
    mu2 = cv2.GaussianBlur(gray * gray, k, 1.5)
    local_std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
    local_contrast = float(local_std.mean())

    return {
        "laplacian_var": lap_var,
        "tenengrad": tenengrad,
        "hf_energy_ratio": hf_ratio,
        "local_contrast": local_contrast,
    }


def psnr_ssim_pair(img_a: np.ndarray, img_b: np.ndarray) -> tuple[float | None, float]:
    """Compute PSNR (dB) and SSIM on two aligned uint8/float [0,255] RGB images of same shape."""
    a = np.asarray(img_a, dtype=np.float64)
    b = np.asarray(img_b, dtype=np.float64)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
    mse = float(np.mean((a - b) ** 2))
    psnr = None if mse <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))

    # Channel-averaged Gaussian SSIM (Wang et al. 2004, C1=(0.01*255)^2, C2=(0.03*255)^2)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssims = []
    for ch in range(3):
        x = a[:, :, ch]
        y = b[:, :, ch]
        ux = cv2.GaussianBlur(x, (11, 11), 1.5)
        uy = cv2.GaussianBlur(y, (11, 11), 1.5)
        sxx = cv2.GaussianBlur(x * x, (11, 11), 1.5) - ux * ux
        syy = cv2.GaussianBlur(y * y, (11, 11), 1.5) - uy * uy
        sxy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - ux * uy
        num = (2.0 * ux * uy + c1) * (2.0 * sxy + c2)
        den = (ux * ux + uy * uy + c1) * (sxx + syy + c2)
        ssims.append(float(np.mean(num / np.maximum(den, 1e-12))))
    return psnr, float(np.mean(ssims))


class OptionalLPIPS:
    """Loads LPIPS (AlexNet) if installed & cached locally, else returns None cleanly without network download."""

    def __init__(self, device="cuda"):
        self.fn = None
        self.device = device
        try:
            import lpips  # type: ignore
            self.fn = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
            for p in self.fn.parameters():
                p.requires_grad_(False)
        except Exception:
            self.fn = None

    def score(self, img_a: np.ndarray, img_b: np.ndarray) -> float | None:
        if self.fn is None:
            return None
        import torch

        a = np.asarray(img_a, dtype=np.float32)
        b = np.asarray(img_b, dtype=np.float32)
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
        ta = torch.from_numpy(a).permute(2, 0, 1)[None].to(self.device) / 127.5 - 1.0
        tb = torch.from_numpy(b).permute(2, 0, 1)[None].to(self.device) / 127.5 - 1.0
        with torch.no_grad():
            return float(self.fn(ta, tb).item())
