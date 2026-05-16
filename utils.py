"""
Utility Module
==============
Helper functions for compression comparison and histogram plotting.
"""

import cv2
import numpy as np
from collections import Counter
import heapq
import tempfile
import os


def plot_histogram_image(img, width=400, height=250):
    """
    Creates a histogram visualization as a NumPy image array.
    Returns a grayscale histogram plot image.
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist = hist / hist.max() * height

    canvas = np.zeros((height + 30, width, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 30)

    bin_w = width / 256
    for x in range(256):
        bar_h = int(hist[x][0])
        x1 = int(x * bin_w)
        x2 = int((x + 1) * bin_w)
        color = (
            max(0, 255 - x),
            min(x, 255 - x) * 2,
            x
        )
        cv2.rectangle(canvas, (x1, height - bar_h), (x2, height), color, -1)

    cv2.putText(canvas, "0", (5, height + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
    cv2.putText(canvas, "255", (width - 30, height + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)

    return canvas


def get_compression_stats(img):
    """
    Computes JPEG vs PNG compression comparison stats.
    Returns a dict with stats and decoded images.
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    original_size = img.size
    _, png_enc = cv2.imencode('.png', img)
    png_size = len(png_enc)

    results = {}
    stats = []
    stats.append(f"Original: {original_size:,} bytes (uncompressed)")
    stats.append(f"PNG (lossless): {png_size:,} bytes")

    for q in [10, 50, 90]:
        params = [cv2.IMWRITE_JPEG_QUALITY, q]
        _, enc = cv2.imencode('.jpg', img, params)
        size = len(enc)
        decoded = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        label = f"JPEG Q={q}"
        results[label] = decoded
        ratio = original_size / size if size > 0 else 0
        stats.append(f"{label}: {size:,} bytes (ratio: {ratio:.1f}×)")

    # RLE on binary version
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rle_ratio = _rle_ratio(binary)
    stats.append(f"RLE (binary): compression ratio {rle_ratio:.1f}×")

    return results, stats


def _rle_ratio(binary_img):
    flat = binary_img.flatten()
    original_size = len(flat)
    count = 1
    runs = 0
    for i in range(1, len(flat)):
        if flat[i] == flat[i - 1]:
            count += 1
        else:
            runs += 1
            count = 1
    runs += 1
    compressed_size = runs * 2
    return original_size / compressed_size if compressed_size > 0 else 0


def save_image_temp(img, fmt="png"):
    """Saves an image to a temporary file and returns the path."""
    suffix = f".{fmt}"
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    cv2.imwrite(path, img)
    return path
