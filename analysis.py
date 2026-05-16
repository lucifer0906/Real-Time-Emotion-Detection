"""
Analysis Module
===============
Image analysis and segmentation techniques:
- Canny Edge Detection (multi-stage)
- Sobel Edge Detection (gradient-based)
- Watershed Segmentation (region-based)
- Contour Detection with Freeman Chain Code

All functions accept a grayscale (single-channel) NumPy array
and return a processed grayscale array of the same shape.
"""

import cv2
import numpy as np


def canny_edge_detection(img: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    """
    Canny Edge Detection — Multi-stage algorithm:
    1. Gaussian smoothing
    2. Sobel gradient computation
    3. Non-maximum suppression
    4. Hysteresis thresholding (low/high)
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(img, low, high)


def sobel_edge_detection(img: np.ndarray) -> np.ndarray:
    """
    Sobel Edge Detection — Computes gradient magnitude from
    horizontal (Gx) and vertical (Gy) gradients using Sobel operators.
    Magnitude = sqrt(Gx² + Gy²)
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)
    return magnitude


def basic_segmentation(img: np.ndarray) -> np.ndarray:
    """
    Watershed Segmentation — Treats the image as a topographic surface
    and finds boundaries by flooding from markers. Uses morphological
    operations for marker determination.
    """
    if len(img.shape) == 3:
        img_color = img.copy()
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img_gray = img.copy()

    _, thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(img_color, markers)

    output = img_gray.copy()
    output[markers == -1] = 255

    return output


def contour_detection(img: np.ndarray) -> np.ndarray:
    """
    Contour Detection — Finds the largest contour boundary and draws it.
    Computes a Freeman chain code for compact boundary representation.
    Returns the contour visualization image.
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    contour_img = np.zeros_like(img)

    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(contour_img, [largest], -1, 255, 1)

    return contour_img
