"""
Interactive Image Processing Pipeline System using OpenCV
=========================================================
A Streamlit-based application for educational image processing.
Supports webcam capture and image upload with a visual pipeline builder.

Run with: streamlit run main.py
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import time

from pipeline import run_pipeline, get_available_operations, OPERATION_REGISTRY
from explainability import get_operation_info, OPERATION_INFO
from utils import plot_histogram_image, get_compression_stats

# ─────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────

st.set_page_config(
    page_title="IP Pipeline System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #fff;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
    }
    .main-header p {
        color: rgba(255,255,255,0.65);
        font-size: 0.95rem;
        margin: 0;
    }

    /* Pipeline step cards */
    .pipeline-step {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(99,102,241,0.25);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.6rem;
        transition: all 0.2s ease;
    }
    .pipeline-step:hover {
        border-color: rgba(99,102,241,0.5);
        box-shadow: 0 4px 20px rgba(99,102,241,0.15);
    }
    .pipeline-step .step-num {
        color: #818cf8;
        font-weight: 700;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .pipeline-step .step-name {
        color: #e2e8f0;
        font-weight: 600;
        font-size: 1rem;
        margin-top: 2px;
    }
    .pipeline-step .step-arrow {
        color: #6366f1;
        text-align: center;
        font-size: 1.2rem;
        padding: 0.2rem 0;
    }

    /* Explanation card */
    .explain-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        border: 1px solid rgba(139,92,246,0.3);
        border-radius: 14px;
        padding: 1.5rem;
        margin: 0.8rem 0;
    }
    .explain-card h3 {
        color: #c4b5fd;
        font-size: 1.1rem;
        font-weight: 600;
        margin: 0 0 0.8rem 0;
    }
    .explain-card .label {
        color: #a78bfa;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.2rem;
    }
    .explain-card .value {
        color: #e2e8f0;
        font-size: 0.9rem;
        line-height: 1.5;
        margin-bottom: 0.8rem;
    }

    /* Module badge */
    .module-badge {
        display: inline-block;
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .module-badge.enhancement { background: rgba(16,185,129,0.15); color: #34d399; border: 1px solid rgba(16,185,129,0.3); }
    .module-badge.analysis { background: rgba(59,130,246,0.15); color: #60a5fa; border: 1px solid rgba(59,130,246,0.3); }
    .module-badge.transform { background: rgba(168,85,247,0.15); color: #c084fc; border: 1px solid rgba(168,85,247,0.3); }
    .module-badge.compression { background: rgba(251,146,60,0.15); color: #fb923c; border: 1px solid rgba(251,146,60,0.3); }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h2 {
        color: #c4b5fd;
        font-size: 1rem;
        font-weight: 600;
        border-bottom: 1px solid rgba(139,92,246,0.2);
        padding-bottom: 0.5rem;
    }

    /* Image containers */
    .image-container {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.1);
    }

    /* Stats card */
    .stat-card {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .stat-card .stat-value {
        color: #818cf8;
        font-size: 1.5rem;
        font-weight: 700;
    }
    .stat-card .stat-label {
        color: rgba(255,255,255,0.5);
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🔬 Interactive Image Processing Pipeline System</h1>
    <p>Build visual processing pipelines using OpenCV · Educational IP Course Project</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────

if "pipeline_ops" not in st.session_state:
    st.session_state.pipeline_ops = []
if "input_image" not in st.session_state:
    st.session_state.input_image = None
if "webcam_captured" not in st.session_state:
    st.session_state.webcam_captured = False

# ─────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📥 Image Input")

    input_mode = st.radio(
        "Select input source:",
        ["📁 Upload Image", "📸 Webcam Capture"],
        horizontal=True,
        label_visibility="collapsed"
    )

    if input_mode == "📁 Upload Image":
        uploaded = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            label_visibility="collapsed"
        )
        if uploaded is not None:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                st.session_state.input_image = img
                st.session_state.webcam_captured = False

    else:
        cam_image = st.camera_input("Capture from webcam", label_visibility="collapsed")
        if cam_image is not None:
            file_bytes = np.asarray(bytearray(cam_image.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                st.session_state.input_image = img
                st.session_state.webcam_captured = True

    st.markdown("---")

    # ── Pipeline Builder ──
    st.markdown("## 🔗 Pipeline Builder")
    st.caption("Select operations to build your pipeline. They will be applied in order.")

    operations = get_available_operations()

    for module_name, ops_list in operations.items():
        with st.expander(module_name, expanded=False):
            for op in ops_list:
                info = get_operation_info(op)
                if st.checkbox(
                    f"{info.get('icon', '•')} {op}",
                    key=f"cb_{op}",
                    value=op in st.session_state.pipeline_ops
                ):
                    if op not in st.session_state.pipeline_ops:
                        st.session_state.pipeline_ops.append(op)
                else:
                    if op in st.session_state.pipeline_ops:
                        st.session_state.pipeline_ops.remove(op)

    st.markdown("---")

    # Pipeline ordering
    if st.session_state.pipeline_ops:
        st.markdown("## 📋 Pipeline Order")
        for i, op in enumerate(st.session_state.pipeline_ops):
            info = get_operation_info(op)
            st.markdown(
                f'<div class="pipeline-step">'
                f'<div class="step-num">Step {i+1}</div>'
                f'<div class="step-name">{info.get("icon", "•")} {op}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
            if i < len(st.session_state.pipeline_ops) - 1:
                st.markdown(
                    '<div style="text-align:center;color:#6366f1;font-size:1.1rem;">↓</div>',
                    unsafe_allow_html=True
                )

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🗑️ Clear All", use_container_width=True):
                st.session_state.pipeline_ops = []
                st.rerun()
        with col_b:
            if st.button("🔄 Reverse", use_container_width=True):
                st.session_state.pipeline_ops.reverse()
                st.rerun()

    st.markdown("---")

    # Compression comparison
    st.markdown("## 📦 Compression")
    show_compression = st.checkbox("Show JPEG vs PNG comparison", value=False)

# ─────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────

if st.session_state.input_image is None:
    # Welcome screen
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-value">15+</div>
            <div class="stat-label">Operations Available</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-value">4</div>
            <div class="stat-label">Processing Modules</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-value">∞</div>
            <div class="stat-label">Pipeline Combinations</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    st.info("👈 **Upload an image** or **capture from webcam** using the sidebar to get started.")

    # Show all available operations as a reference
    st.markdown("### 📚 Available Operations Reference")

    tabs = st.tabs(["🎨 Enhancement", "🔍 Analysis", "🌊 Transforms", "📦 Compression"])

    with tabs[0]:
        for op in operations.get("🎨 Enhancement", []):
            info = get_operation_info(op)
            st.markdown(f"""
            <div class="explain-card">
                <h3>{info['icon']} {info['name']}</h3>
                <div class="label">Purpose</div>
                <div class="value">{info['purpose']}</div>
                <div class="label">Type</div>
                <div class="value"><span class="module-badge enhancement">{info['type']}</span></div>
            </div>
            """, unsafe_allow_html=True)

    with tabs[1]:
        for op in operations.get("🔍 Analysis", []):
            info = get_operation_info(op)
            st.markdown(f"""
            <div class="explain-card">
                <h3>{info['icon']} {info['name']}</h3>
                <div class="label">Purpose</div>
                <div class="value">{info['purpose']}</div>
                <div class="label">Type</div>
                <div class="value"><span class="module-badge analysis">{info['type']}</span></div>
            </div>
            """, unsafe_allow_html=True)

    with tabs[2]:
        for op in operations.get("🌊 Transforms", []):
            info = get_operation_info(op)
            st.markdown(f"""
            <div class="explain-card">
                <h3>{info['icon']} {info['name']}</h3>
                <div class="label">Purpose</div>
                <div class="value">{info['purpose']}</div>
                <div class="label">Type</div>
                <div class="value"><span class="module-badge transform">{info['type']}</span></div>
            </div>
            """, unsafe_allow_html=True)

    with tabs[3]:
        info = get_operation_info("JPEG vs PNG Comparison")
        st.markdown(f"""
        <div class="explain-card">
            <h3>{info['icon']} {info['name']}</h3>
            <div class="label">Purpose</div>
            <div class="value">{info['purpose']}</div>
            <div class="label">Type</div>
            <div class="value"><span class="module-badge compression">{info['type']}</span></div>
        </div>
        """, unsafe_allow_html=True)

else:
    # ── Image loaded — show processing ──
    input_img = st.session_state.input_image

    # Top row: Original + Histogram
    col_orig, col_hist = st.columns([1, 1])

    with col_orig:
        st.markdown("#### 📷 Original Image")
        st.image(input_img, use_container_width=True, clamp=True)
        dims = input_img.shape
        st.caption(f"Size: {dims[1]}×{dims[0]} px · {input_img.dtype} · "
                   f"Mean: {input_img.mean():.1f} · Std: {input_img.std():.1f}")

    with col_hist:
        st.markdown("#### 📊 Histogram")
        hist_img = plot_histogram_image(input_img)
        hist_rgb = cv2.cvtColor(hist_img, cv2.COLOR_BGR2RGB)
        st.image(hist_rgb, use_container_width=True, clamp=True)
        st.caption("Pixel intensity distribution (0=black → 255=white)")

    st.markdown("---")

    # ── Pipeline Execution ──
    if not st.session_state.pipeline_ops:
        st.info("👈 Select operations from the sidebar to build your pipeline.")
    else:
        st.markdown(f"### 🔗 Processing Pipeline ({len(st.session_state.pipeline_ops)} steps)")

        # Show pipeline flow
        flow_items = ["**Input**"] + [f"**{op}**" for op in st.session_state.pipeline_ops] + ["**Output**"]
        st.markdown(" → ".join(flow_items))

        st.markdown("---")

        # Run pipeline
        results = run_pipeline(input_img, st.session_state.pipeline_ops)

        # Display intermediate results
        st.markdown("### 📸 Pipeline Results")

        # Create a grid of results
        n_results = len(results)
        cols_per_row = min(4, n_results)

        for row_start in range(0, n_results, cols_per_row):
            row_items = results[row_start:row_start + cols_per_row]
            cols = st.columns(len(row_items))
            for col, (name, img_result) in zip(cols, row_items):
                with col:
                    if img_result is not None:
                        step_label = "Original" if name == "Original" else f"Step {row_start + row_items.index((name, img_result))}"
                        st.markdown(f"**{step_label}: {name}**")
                        st.image(img_result, use_container_width=True, clamp=True)
                    else:
                        st.markdown(f"**{name}**")
                        st.error("Operation failed")

        st.markdown("---")

        # Final output highlight
        final_name, final_img = results[-1]
        if final_img is not None and len(results) > 1:
            st.markdown("### ✅ Final Output")
            col_final_a, col_final_b = st.columns([1, 1])
            with col_final_a:
                st.image(input_img, caption="Original", use_container_width=True, clamp=True)
            with col_final_b:
                st.image(final_img, caption=f"After {len(st.session_state.pipeline_ops)} operations",
                         use_container_width=True, clamp=True)

            # Save button
            _, enc = cv2.imencode('.png', final_img)
            st.download_button(
                label="💾 Save Output Image",
                data=enc.tobytes(),
                file_name="pipeline_output.png",
                mime="image/png",
                use_container_width=True
            )

        st.markdown("---")

        # ── Explanations Panel ──
        st.markdown("### 📖 Operation Explanations")

        for i, op_name in enumerate(st.session_state.pipeline_ops):
            info = get_operation_info(op_name)
            module_class = info.get('module', 'enhancement').lower()

            st.markdown(f"""
            <div class="explain-card">
                <h3>{info.get('icon', '•')} Step {i+1}: {info['name']}</h3>
                <div class="label">Purpose</div>
                <div class="value">{info['purpose']}</div>
                <div class="label">Type of Operation</div>
                <div class="value"><span class="module-badge {module_class}">{info['type']}</span></div>
                <div class="label">How It Works</div>
                <div class="value">{info['explanation']}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Compression Comparison (Optional) ──
    if show_compression:
        st.markdown("---")
        st.markdown("### 📦 JPEG vs PNG Compression Comparison")

        comp_results, comp_stats = get_compression_stats(input_img)

        # Show JPEG quality comparison
        jpeg_cols = st.columns(len(comp_results))
        for col, (label, comp_img) in zip(jpeg_cols, comp_results.items()):
            with col:
                st.image(comp_img, caption=label, use_container_width=True, clamp=True)

        # Show stats
        st.markdown("#### 📊 Compression Statistics")
        for stat in comp_stats:
            st.text(stat)
