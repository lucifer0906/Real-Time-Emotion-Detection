# 🔬 Interactive Image Processing Pipeline System using OpenCV

A lightweight, modular, OpenCV-based image processing application for educational purposes.  
Build visual processing pipelines by chaining operations from **Enhancement**, **Analysis**, **Transforms**, and **Compression** modules.

---

## Features

- **📁 Image Upload** — Load any image (JPG, PNG, BMP, TIFF)
- **📸 Webcam Capture** — Capture images directly from your camera
- **🔗 Pipeline Builder** — Chain multiple operations in sequence
- **📖 Explainable Interface** — Every operation shows its name, purpose, type, and how it works
- **📊 Histogram Visualization** — View pixel intensity distribution
- **📦 Compression Comparison** — JPEG vs PNG quality and size comparison
- **💾 Save Output** — Download processed images

---

## System Architecture

```mermaid
flowchart TD
    A["📁 Image Upload / 📸 Webcam"] --> B["main.py — Streamlit UI"]
    B --> C["pipeline.py — Pipeline Engine"]

    C --> D["enhancement.py"]
    C --> E["analysis.py"]
    C --> F["transforms.py"]
    C --> G["utils.py — Compression"]

    D --> D1["Histogram Eq · Contrast Stretch\nGaussian Blur · Median Filter\nLaplacian Sharp · Negative · Threshold"]
    E --> E1["Canny Edge · Sobel Edge\nWatershed Segmentation\nContour Detection"]
    F --> F1["Fourier Transform · Magnitude Spectrum\nLow-pass Filter · High-pass Filter"]
    G --> G1["JPEG vs PNG\nCompression Stats"]

    D1 --> H["Processed Image"]
    E1 --> H
    F1 --> H
    G1 --> H

    H --> I["📖 explainability.py\nOperation Explanations"]
    H --> J["📊 Histogram + Results Display"]
    I --> K["💾 Save Output / 🖥️ Display to User"]
    J --> K

    style A fill:#4f46e5,stroke:#6366f1,color:#fff
    style B fill:#7c3aed,stroke:#8b5cf6,color:#fff
    style C fill:#2563eb,stroke:#3b82f6,color:#fff
    style D fill:#059669,stroke:#10b981,color:#fff
    style E fill:#0284c7,stroke:#0ea5e9,color:#fff
    style F fill:#7c3aed,stroke:#a78bfa,color:#fff
    style G fill:#d97706,stroke:#f59e0b,color:#fff
    style H fill:#475569,stroke:#64748b,color:#fff
    style K fill:#16a34a,stroke:#22c55e,color:#fff
```

---

## Processing Modules

### 🎨 Enhancement
| Operation | Type |
|---|---|
| Histogram Equalization | Point-wise Spatial Enhancement |
| Contrast Stretching | Point-wise Spatial Enhancement |
| Image Negative | Point-wise Spatial Transformation |
| Gaussian Blur | Low-pass Spatial Filter |
| Median Filter | Non-linear Spatial Filter |
| Laplacian Sharpening | High-pass Spatial Filter |
| Thresholding (Otsu) | Point-wise Binarization |

### 🔍 Analysis
| Operation | Type |
|---|---|
| Canny Edge Detection | Multi-stage Edge Detector |
| Sobel Edge Detection | First-derivative Edge Detector |
| Basic Segmentation | Region-based (Watershed) |
| Contour Detection | Boundary Extraction |

### 🌊 Transforms
| Operation | Type |
|---|---|
| Fourier Transform (DFT) | Frequency Domain Transform |
| Magnitude Spectrum | Frequency Visualization |
| Low-pass Filtering | Frequency Domain Filter |
| High-pass Filtering | Frequency Domain Filter |

### 📦 Compression (Optional)
| Operation | Type |
|---|---|
| JPEG vs PNG Comparison | Lossy vs Lossless Coding |

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run main.py
```

---

## Project Structure

```
├── main.py              # Streamlit application (entry point)
├── enhancement.py       # Spatial enhancement operations
├── analysis.py          # Edge detection & segmentation
├── transforms.py        # Frequency domain transforms
├── pipeline.py          # Pipeline engine & operation registry
├── explainability.py    # Educational descriptions for each operation
├── utils.py             # Histogram plotting & compression utilities
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## Dependencies

- Python 3.8+
- OpenCV (`opencv-python`)
- NumPy
- Streamlit
- Pillow

**No TensorFlow, Keras, or any ML/DL dependencies required.**

---

## Example Pipeline

```
Input Image
  → Gaussian Blur
  → Histogram Equalization
  → Canny Edge Detection
  → Fourier Transform
  → Output
```

Each step shows the intermediate result so you can observe the effect of every operation.

---

## Academic Alignment

This project demonstrates core **Digital Image Processing** concepts:

| Unit | Topics Covered |
|---|---|
| Image Fundamentals | Color spaces, grayscale conversion, pixel operations |
| Image Enhancement | Spatial filters, histogram operations, sharpening |
| Image Analysis | Edge detection, segmentation, contour extraction |
| Image Compression | JPEG/PNG comparison, RLE, coding redundancy |
| Image Transforms | DFT, frequency domain filtering, LP/HP filters |

---

*Built with OpenCV and Streamlit · IP Course Project*
