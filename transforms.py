"""
Transforms Module
=================
Frequency domain transforms and filtering.
"""

import cv2
import numpy as np


def fourier_transform(img):
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = np.float32(img)
    dft = cv2.dft(f, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
    mag_spec = np.log1p(magnitude)
    mag_spec = cv2.normalize(mag_spec, None, 0, 255, cv2.NORM_MINMAX)
    return mag_spec.astype(np.uint8)


def magnitude_spectrum(img):
    return fourier_transform(img)


def lowpass_filter(img, cutoff=30):
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    f = np.float32(img)
    dft = cv2.dft(f, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    u = np.arange(rows).reshape(-1, 1) - crow
    v = np.arange(cols).reshape(1, -1) - ccol
    dist = np.sqrt(u**2 + v**2)
    mask = (dist <= cutoff).astype(np.float32)
    mask = np.stack([mask, mask], axis=-1)
    filtered = dft_shift * mask
    f_ishift = np.fft.ifftshift(filtered)
    result = cv2.idft(f_ishift)
    result = cv2.magnitude(result[:, :, 0], result[:, :, 1])
    result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
    return result.astype(np.uint8)


def highpass_filter(img, cutoff=30):
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    f = np.float32(img)
    dft = cv2.dft(f, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    u = np.arange(rows).reshape(-1, 1) - crow
    v = np.arange(cols).reshape(1, -1) - ccol
    dist = np.sqrt(u**2 + v**2)
    mask = (dist > cutoff).astype(np.float32)
    mask = np.stack([mask, mask], axis=-1)
    filtered = dft_shift * mask
    f_ishift = np.fft.ifftshift(filtered)
    result = cv2.idft(f_ishift)
    result = cv2.magnitude(result[:, :, 0], result[:, :, 1])
    result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
    return result.astype(np.uint8)
