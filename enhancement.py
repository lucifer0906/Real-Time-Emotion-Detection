"""
Enhancement Module
==================
Spatial domain image enhancement techniques:
- Histogram Equalization
- Contrast Stretching (Min-Max Normalization)
- Image Negative
- Gaussian Blur (Low-pass spatial filter)
- Median Filter (Non-linear filter)
- Laplacian Sharpening (High-pass spatial filter)
- Binary Thresholding (Otsu's method)

All functions accept a grayscale (single-channel) NumPy array
and return a processed grayscale array of the same shape.
"""

import cv2
import numpy as np


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """
    Redistributes pixel intensities to span the full 0–255 range,
    improving contrast especially in poorly-lit images.
    Uses the CDF as a transfer function: s = (L-1) × CDF(r).
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(img)


def contrast_stretching(img: np.ndarray) -> np.ndarray:
    """
    Linearly stretches pixel intensities to fill the 0–255 range.
    Formula: output = (pixel - min) / (max - min) × 255
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    min_val = np.min(img)
    max_val = np.max(img)
    if max_val == min_val:
        return img.copy()
    stretched = ((img - min_val) / (max_val - min_val) * 255).astype(np.uint8)
    return stretched


def image_negative(img: np.ndarray) -> np.ndarray:
    """
    Inverts pixel intensities: output = 255 - input.
    Useful for enhancing white/gray detail in dark regions.
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return 255 - img


def gaussian_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """
    Applies a Gaussian kernel (low-pass spatial filter) to smooth
    the image, reducing high-frequency noise.
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def median_filter(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """
    Replaces each pixel with the median of its neighborhood.
    Excellent for salt-and-pepper noise while preserving edges.
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.medianBlur(img, ksize)


def laplacian_sharpening(img: np.ndarray) -> np.ndarray:
    """
    Applies the Laplacian operator (2nd derivative) to detect edges,
    then subtracts them from the original image for sharpening.
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    sharpened = cv2.convertScaleAbs(img.astype(np.float64) - laplacian)
    return sharpened


def thresholding(img: np.ndarray) -> np.ndarray:
    """
    Converts a grayscale image to binary using Otsu's automatic
    threshold selection. Minimizes intra-class variance.
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary
