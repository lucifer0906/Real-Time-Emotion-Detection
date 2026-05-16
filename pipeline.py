"""
Pipeline Module
===============
Manages the sequential image processing pipeline.
Maps operation names to their processing functions and
executes them in order.
"""

import cv2
import numpy as np

from enhancement import (
    histogram_equalization, contrast_stretching, image_negative,
    gaussian_blur, median_filter, laplacian_sharpening, thresholding
)
from analysis import (
    canny_edge_detection, sobel_edge_detection,
    basic_segmentation, contour_detection
)
from transforms import (
    fourier_transform, magnitude_spectrum,
    lowpass_filter, highpass_filter
)


# Registry: maps operation name -> callable
OPERATION_REGISTRY = {
    # Enhancement
    "Histogram Equalization": histogram_equalization,
    "Contrast Stretching": contrast_stretching,
    "Image Negative": image_negative,
    "Gaussian Blur": gaussian_blur,
    "Median Filter": median_filter,
    "Laplacian Sharpening": laplacian_sharpening,
    "Thresholding": thresholding,
    # Analysis
    "Canny Edge Detection": canny_edge_detection,
    "Sobel Edge Detection": sobel_edge_detection,
    "Basic Segmentation": basic_segmentation,
    "Contour Detection": contour_detection,
    # Transforms
    "Fourier Transform (DFT)": fourier_transform,
    "Magnitude Spectrum": magnitude_spectrum,
    "Low-pass Filtering": lowpass_filter,
    "High-pass Filtering": highpass_filter,
}

# Module groupings for sidebar display
MODULE_OPERATIONS = {
    "🎨 Enhancement": [
        "Histogram Equalization",
        "Contrast Stretching",
        "Image Negative",
        "Gaussian Blur",
        "Median Filter",
        "Laplacian Sharpening",
        "Thresholding",
    ],
    "🔍 Analysis": [
        "Canny Edge Detection",
        "Sobel Edge Detection",
        "Basic Segmentation",
        "Contour Detection",
    ],
    "🌊 Transforms": [
        "Fourier Transform (DFT)",
        "Magnitude Spectrum",
        "Low-pass Filtering",
        "High-pass Filtering",
    ],
}


def run_pipeline(img, operations):
    """
    Executes a list of operations sequentially on the input image.

    Args:
        img: Input image (grayscale numpy array)
        operations: List of operation name strings

    Returns:
        List of (operation_name, result_image) tuples including
        the original image as the first entry.
    """
    results = [("Original", img.copy())]
    current = img.copy()

    for op_name in operations:
        func = OPERATION_REGISTRY.get(op_name)
        if func is None:
            continue
        try:
            current = func(current)
            results.append((op_name, current.copy()))
        except Exception as e:
            # If an operation fails, skip it and continue
            results.append((op_name, None))

    return results


def get_available_operations():
    """Returns the full MODULE_OPERATIONS dict for UI rendering."""
    return MODULE_OPERATIONS


def get_operation_function(name):
    """Returns the function for a given operation name."""
    return OPERATION_REGISTRY.get(name)
