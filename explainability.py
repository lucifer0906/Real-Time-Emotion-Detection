"""
Explainability Module
=====================
Provides educational descriptions for every image processing operation
in the pipeline. Each operation has a structured explanation including
name, purpose, type, and a simple description suitable for academic presentation.
"""

OPERATION_INFO = {

    # ── Enhancement Module ──

    "Histogram Equalization": {
        "name": "Histogram Equalization",
        "purpose": "Enhances image contrast by redistributing pixel intensities evenly across the full range (0–255). Particularly effective for poorly-lit or low-contrast images.",
        "type": "Point-wise Spatial Enhancement",
        "explanation": (
            "Computes the cumulative distribution function (CDF) of the image histogram "
            "and uses it as a transfer function to map pixel intensities. This spreads "
            "out the most frequent intensity values, effectively increasing global contrast. "
            "Formula: s = T(r) = (L-1) × CDF(r), where L=256."
        ),
        "module": "Enhancement",
        "icon": "📊"
    },

    "Contrast Stretching": {
        "name": "Contrast Stretching (Min-Max Normalization)",
        "purpose": "Linearly stretches the pixel intensity range to occupy the full 0–255 range, improving visibility of details.",
        "type": "Point-wise Spatial Enhancement",
        "explanation": (
            "Applies the transformation: output = (pixel - min) / (max - min) × 255. "
            "Unlike histogram equalization, this is a linear mapping that preserves "
            "the relative distribution of intensities while expanding their range."
        ),
        "module": "Enhancement",
        "icon": "🔆"
    },

    "Image Negative": {
        "name": "Image Negative (Intensity Inversion)",
        "purpose": "Inverts all pixel intensities, making dark areas bright and vice versa. Useful for enhancing white or gray detail embedded in dark regions.",
        "type": "Point-wise Spatial Transformation",
        "explanation": (
            "Applies the transformation: s = (L-1) - r, where L=256. "
            "This is a simple complement operation. In photography, this produces "
            "a negative image. Useful for revealing details hidden in dark regions."
        ),
        "module": "Enhancement",
        "icon": "🔄"
    },

    "Gaussian Blur": {
        "name": "Gaussian Blur (Low-Pass Spatial Filter)",
        "purpose": "Removes high-frequency noise and smooths the image while preserving edges better than a simple average filter.",
        "type": "Low-pass Spatial Filter (Convolution)",
        "explanation": (
            "Convolves the image with a 2D Gaussian kernel: G(x,y) = (1/2πσ²) × e^(-(x²+y²)/2σ²). "
            "Pixels closer to the center of the kernel have higher weight. "
            "The kernel size controls the extent of smoothing. Larger kernels = more blur."
        ),
        "module": "Enhancement",
        "icon": "🌫️"
    },

    "Median Filter": {
        "name": "Median Filter (Non-Linear Spatial Filter)",
        "purpose": "Removes salt-and-pepper noise while preserving edges. Replaces each pixel with the median value in its neighborhood.",
        "type": "Non-linear Spatial Filter",
        "explanation": (
            "For each pixel, sorts all neighborhood pixel values and replaces the "
            "center pixel with the median (middle) value. Unlike mean filters, the "
            "median filter does not create new pixel values, which helps preserve edges "
            "and is particularly effective against impulsive noise."
        ),
        "module": "Enhancement",
        "icon": "🧹"
    },

    "Laplacian Sharpening": {
        "name": "Laplacian Sharpening (High-Pass Spatial Filter)",
        "purpose": "Enhances fine details and edges by computing the second spatial derivative and adding it back to the original image.",
        "type": "High-pass Spatial Filter (2nd Derivative)",
        "explanation": (
            "The Laplacian operator ∇²f = ∂²f/∂x² + ∂²f/∂y² detects rapid intensity "
            "changes (edges). The sharpened image is: g(x,y) = f(x,y) - c×∇²f(x,y), "
            "where c determines the sign convention. This amplifies edges while "
            "keeping the overall image structure intact."
        ),
        "module": "Enhancement",
        "icon": "🔪"
    },

    "Thresholding": {
        "name": "Binary Thresholding (Otsu's Method)",
        "purpose": "Converts a grayscale image to binary (black and white) using an automatically determined optimal threshold.",
        "type": "Point-wise Segmentation / Binarization",
        "explanation": (
            "Otsu's method finds the threshold that minimizes the intra-class variance "
            "(variance within foreground and background). For each pixel: if intensity > T, "
            "output = 255 (white), else output = 0 (black). This is fundamental for "
            "document scanning, OCR, and object segmentation."
        ),
        "module": "Enhancement",
        "icon": "⬛"
    },

    # ── Analysis Module ──

    "Canny Edge Detection": {
        "name": "Canny Edge Detection",
        "purpose": "Detects edges in the image using a multi-stage algorithm. Considered the gold standard for edge detection.",
        "type": "Multi-stage Edge Detection Algorithm",
        "explanation": (
            "The Canny detector performs four stages: "
            "(1) Gaussian smoothing to reduce noise, "
            "(2) Gradient computation using Sobel operators, "
            "(3) Non-maximum suppression to thin edges to single-pixel width, "
            "(4) Hysteresis thresholding with high/low thresholds to connect strong and weak edges. "
            "Produces clean, well-connected edge maps."
        ),
        "module": "Analysis",
        "icon": "✏️"
    },

    "Sobel Edge Detection": {
        "name": "Sobel Edge Detection (Gradient-based)",
        "purpose": "Computes the gradient magnitude using first-order derivatives to detect edges in horizontal and vertical directions.",
        "type": "First-derivative Edge Detector",
        "explanation": (
            "Uses two 3×3 convolution kernels (Sobel operators) to compute "
            "horizontal (Gx) and vertical (Gy) gradients separately. "
            "Edge magnitude = √(Gx² + Gy²). The Sobel operator includes built-in "
            "smoothing, making it more noise-resistant than simple difference operators."
        ),
        "module": "Analysis",
        "icon": "📐"
    },

    "Basic Segmentation": {
        "name": "Watershed Segmentation",
        "purpose": "Segments the image into distinct regions using a marker-based watershed algorithm, treating the image as a topographic surface.",
        "type": "Region-based Segmentation",
        "explanation": (
            "Treats pixel intensities as elevation. Water 'floods' from markers upward, "
            "and boundaries form where different water basins meet. Uses morphological "
            "operations to determine sure foreground/background regions, then applies "
            "the watershed transform to find precise segment boundaries."
        ),
        "module": "Analysis",
        "icon": "🗺️"
    },

    "Contour Detection": {
        "name": "Contour Detection (Boundary Extraction)",
        "purpose": "Finds and draws the boundaries of objects in the image. Extracts the largest contour and computes a Freeman chain code.",
        "type": "Boundary-based Feature Extraction",
        "explanation": (
            "After binarizing the image, finds external contours using border-following "
            "algorithms. The Freeman chain code encodes the boundary direction as a "
            "sequence of 8-directional codes (0-7), providing a compact boundary "
            "representation invariant to translation."
        ),
        "module": "Analysis",
        "icon": "🔲"
    },

    # ── Transform Module ──

    "Fourier Transform (DFT)": {
        "name": "2D Discrete Fourier Transform",
        "purpose": "Converts the image from the spatial domain to the frequency domain, revealing the frequency content of the image.",
        "type": "Frequency Domain Transform",
        "explanation": (
            "Computes F(u,v) = ΣΣ f(x,y) × e^(-j2π(ux/M + vy/N)). "
            "The magnitude spectrum shows which frequencies are present: "
            "bright center = strong low frequencies (smooth areas), "
            "bright edges = strong high frequencies (edges, textures). "
            "The spectrum is displayed log-scaled: log(1 + |F(u,v)|)."
        ),
        "module": "Transform",
        "icon": "🌊"
    },

    "Magnitude Spectrum": {
        "name": "Magnitude Spectrum Visualization",
        "purpose": "Displays the magnitude of the Fourier Transform, showing the strength of each frequency component in the image.",
        "type": "Frequency Domain Visualization",
        "explanation": (
            "The magnitude spectrum |F(u,v)| shows how much of each spatial frequency "
            "is present in the image. After shifting the zero-frequency to center and "
            "applying log scaling, it becomes visually interpretable. The center represents "
            "DC (average brightness), and distance from center represents spatial frequency."
        ),
        "module": "Transform",
        "icon": "📈"
    },

    "Low-pass Filtering": {
        "name": "Ideal Low-Pass Filter (Frequency Domain)",
        "purpose": "Removes high-frequency components (edges, noise) and keeps only smooth, slowly varying content.",
        "type": "Frequency Domain Filter",
        "explanation": (
            "Creates a circular mask in the frequency domain: H(u,v) = 1 if D(u,v) ≤ D₀, "
            "else 0. All frequencies within the cutoff radius are passed, others are blocked. "
            "The sharp cutoff causes ringing artifacts (Gibbs phenomenon) in the filtered image. "
            "Result: a smoothed/blurred version of the original."
        ),
        "module": "Transform",
        "icon": "🔽"
    },

    "High-pass Filtering": {
        "name": "Ideal High-Pass Filter (Frequency Domain)",
        "purpose": "Removes low-frequency components (smooth areas) and keeps only edges and fine details.",
        "type": "Frequency Domain Filter",
        "explanation": (
            "The complement of a low-pass filter: H(u,v) = 0 if D(u,v) ≤ D₀, else 1. "
            "Blocks low frequencies and passes high frequencies. The result shows only "
            "the edge structure of the image. Useful for edge enhancement and "
            "revealing fine texture details."
        ),
        "module": "Transform",
        "icon": "🔼"
    },

    # ── Compression Module ──

    "JPEG vs PNG Comparison": {
        "name": "JPEG vs PNG Compression Comparison",
        "purpose": "Compares lossy (JPEG) and lossless (PNG) compression by showing quality degradation at different JPEG quality levels.",
        "type": "Image Compression / Coding Redundancy",
        "explanation": (
            "JPEG uses DCT-based lossy compression: lower quality = higher compression = more artifacts. "
            "PNG uses lossless DEFLATE compression: no quality loss but larger file size. "
            "Also demonstrates RLE (Run-Length Encoding) on binary images and "
            "Huffman coding for variable-length prefix coding."
        ),
        "module": "Compression",
        "icon": "📦"
    },
}


def get_operation_info(operation_name: str) -> dict:
    """Returns the full explanation dict for a given operation."""
    return OPERATION_INFO.get(operation_name, {
        "name": operation_name,
        "purpose": "No description available.",
        "type": "Unknown",
        "explanation": "This operation does not have a detailed explanation yet.",
        "module": "Unknown",
        "icon": "❓"
    })


def get_operations_by_module(module_name: str) -> list:
    """Returns all operation names belonging to a given module."""
    return [
        name for name, info in OPERATION_INFO.items()
        if info.get("module", "").lower() == module_name.lower()
    ]


def get_all_operation_names() -> list:
    """Returns a list of all available operation names."""
    return list(OPERATION_INFO.keys())


def get_modules() -> list:
    """Returns a list of all module names."""
    modules = sorted(set(info["module"] for info in OPERATION_INFO.values()))
    return modules
