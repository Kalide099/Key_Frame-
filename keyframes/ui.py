from __future__ import annotations

import json
import os
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import streamlit as st

from keyframes.cnn import CnnEmbedder
from keyframes.extract import extract_keyframes


THEME = {
        # Three base colors (derived shades are generated via CSS/alpha).
        "primary": "#1F3A8A",  # deep blue
        "accent": "#10B981",  # emerald
        "bg": "#0B1220",  # near-black navy
}


def _apply_theme() -> None:
        st.markdown(
                f"""
<style>
:root {{
    --kf-primary: {THEME['primary']};
    --kf-accent: {THEME['accent']};
    --kf-bg: {THEME['bg']};

    --kf-surface: rgba(255, 255, 255, 0.06);
    --kf-surface-2: rgba(255, 255, 255, 0.09);
    --kf-border: rgba(255, 255, 255, 0.12);
    --kf-text: rgba(255, 255, 255, 0.92);
    --kf-muted: rgba(255, 255, 255, 0.70);
}}

/* App background */
.stApp {{
    background: radial-gradient(1200px 600px at 10% 0%, rgba(16, 185, 129, 0.15), transparent 60%),
                            radial-gradient(900px 500px at 100% 0%, rgba(31, 58, 138, 0.22), transparent 55%),
                            var(--kf-bg);
    color: var(--kf-text);
}}

/* Typography */
html, body, [class*="css"]  {{
    font-feature-settings: "ss01";
}}

/* Constrain content */
.block-container {{
    padding-top: 2.2rem;
    padding-bottom: 2.5rem;
    max-width: 1200px;
}}

/* Sidebar surface */
section[data-testid="stSidebar"] > div {{
    background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
    border-right: 1px solid var(--kf-border);
}}

/* Inputs */
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div {{
    background-color: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
}}

/* Buttons */
button[kind="primary"] {{
    background: linear-gradient(90deg, var(--kf-primary), var(--kf-accent)) !important;
    border: 0 !important;
}}
button[kind="secondary"] {{
    border: 1px solid rgba(255,255,255,0.18) !important;
}}

/* Compact file uploader */
div[data-testid="stFileUploader"] {{
    border: 1px dashed rgba(255,255,255,0.18);
    border-radius: 14px;
    padding: 0.5rem;
    background: rgba(255,255,255,0.03);
}}

/* Cards */
.kf-card {{
    border: 1px solid var(--kf-border);
    background: linear-gradient(180deg, var(--kf-surface), rgba(255,255,255,0.02));
    border-radius: 18px;
    padding: 1rem 1.1rem;
}}
.kf-hero {{
    border: 1px solid rgba(255,255,255,0.10);
    background: radial-gradient(800px 260px at 10% 10%, rgba(16,185,129,0.20), transparent 60%),
                            radial-gradient(900px 260px at 90% 10%, rgba(31,58,138,0.30), transparent 60%),
                            rgba(255,255,255,0.04);
    border-radius: 22px;
    padding: 1.25rem 1.25rem;
}}
.kf-muted {{ color: var(--kf-muted); }}
</style>
""",
                unsafe_allow_html=True,
        )


@st.cache_resource(show_spinner=False)
def _get_embedder(device: str | None) -> CnnEmbedder:
    # Cache the model between runs to make the UI snappy.
    if device in ("cpu", "cuda"):
        return CnnEmbedder(device=device)
    return CnnEmbedder(device=None)


def _zip_dir(dir_path: Path) -> bytes:
    buf = BytesIO()
    with ZipFile(buf, mode="w", compression=ZIP_DEFLATED) as zf:
        for p in dir_path.rglob("*"):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(dir_path)))
    return buf.getvalue()


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except Exception:
        return None


def _default_output_dir() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(Path("output") / f"ui_run_{ts}")


def main() -> None:
    st.set_page_config(page_title="CNN Keyframe Extraction", layout="wide")

    _apply_theme()

    st.markdown(
        """
<div class="kf-hero">
  <div style="display:flex; align-items:flex-end; justify-content:space-between; gap: 1rem; flex-wrap:wrap;">
    <div>
      <div style="font-size: 2.0rem; font-weight: 800; line-height: 1.15;">CNN-based Keyframe Extraction</div>
      <div class="kf-muted" style="margin-top: 0.35rem;">Upload a video, tune parameters, and extract keyframes + a contact sheet.</div>
    </div>
    <div class="kf-muted" style="font-size: 0.95rem;">ResNet-18 embeddings • KMeans clustering</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if "output_dir" not in st.session_state:
        st.session_state.output_dir = _default_output_dir()
    if "input_path_text" not in st.session_state:
        st.session_state.input_path_text = ""
    if "device" not in st.session_state:
        st.session_state.device = "auto"

    with st.sidebar:
        st.markdown("### Controls")
        st.caption("Pick an input video, adjust parameters, then run extraction.")

        with st.form("kf_controls", clear_on_submit=False):
            st.markdown("#### Input")
            uploaded = st.file_uploader(
                "Video file",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                accept_multiple_files=False,
            )

            st.text_input(
                "Or path to existing video (optional)",
                key="input_path_text",
                placeholder=r"C:\path\to\video.mp4 or output\\synthetic.mp4",
            )

            demo_path = Path("output") / "synthetic.mp4"
            if demo_path.exists():
                st.info("Tip: A demo video already exists at output\\synthetic.mp4")

            st.markdown("#### Parameters")
            sample_fps = st.number_input("Sample FPS", min_value=0.05, max_value=30.0, value=1.0, step=0.25)
            num_keyframes = st.number_input("Number of keyframes", min_value=1, max_value=200, value=12, step=1)
            batch_size = st.number_input("Batch size", min_value=1, max_value=512, value=64, step=1)
            st.selectbox("Device", options=["auto", "cpu", "cuda"], key="device")
            max_samples = st.number_input("Max samples (0 = no limit)", min_value=0, max_value=1_000_000, value=0, step=50)
            min_time_delta = st.number_input(
                "Min time between keyframes (sec)",
                min_value=0.0,
                max_value=3600.0,
                value=0.0,
                step=0.5,
            )

            clip_seconds = st.number_input(
                "Animation clip length (seconds)",
                min_value=0.0,
                max_value=10.0,
                value=2.0,
                step=0.5,
                help="Exports a short MP4 clip around each keyframe timestamp (0 = off).",
            )

            export_gif = st.checkbox(
                "Also export GIF (more compatible)",
                value=True,
                help="If MP4 clips don't play in your browser, GIF will still animate everywhere.",
            )

            st.markdown("#### Output")
            st.text_input("Output folder", key="output_dir")

            run_clicked = st.form_submit_button("Run", type="primary")

    work_dir = Path.cwd()
    uploads_dir = work_dir / "output" / "_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    input_path: Path | None = None
    if uploaded is not None:
        safe_name = Path(uploaded.name).name
        saved_path = uploads_dir / safe_name
        saved_path.write_bytes(uploaded.getbuffer())
        input_path = saved_path
        st.info(f"Using uploaded file: {saved_path}")
    elif st.session_state.input_path_text.strip():
        input_path = Path(os.path.expandvars(st.session_state.input_path_text.strip())).expanduser()
        st.info(f"Using path: {input_path}")

    if run_clicked:
        if input_path is None:
            st.error("Please upload a video or provide a valid path.")
            return

        out_dir = Path(st.session_state.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        chosen_device: str | None
        if st.session_state.device == "auto":
            chosen_device = None
        else:
            chosen_device = st.session_state.device

        embedder = _get_embedder(chosen_device)

        with st.spinner("Extracting keyframes..."):
            try:
                summary = extract_keyframes(
                    input_path=input_path,
                    output_dir=out_dir,
                    sample_fps=float(sample_fps),
                    num_keyframes=int(num_keyframes),
                    batch_size=int(batch_size),
                    device=chosen_device,
                    embedder=embedder,
                    max_samples=(None if int(max_samples) == 0 else int(max_samples)),
                    min_time_delta=float(min_time_delta),
                    clip_seconds=float(clip_seconds),
                    export_gif=bool(export_gif),
                )
            except Exception as e:
                st.exception(e)
                return

        st.success("Done")

        st.markdown("<div style=\"height: 0.75rem;\"></div>", unsafe_allow_html=True)
        col_left, col_right = st.columns([2, 1], gap="large")

        with col_left:
            st.markdown("<div class=\"kf-card\">", unsafe_allow_html=True)
            contact = Path(summary["artifacts"]["contact_sheet"])
            st.subheader("Contact sheet")
            if contact.exists():
                st.image(str(contact), width="stretch")
            else:
                st.warning("Contact sheet not found on disk.")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<div style=\"height: 0.75rem;\"></div>", unsafe_allow_html=True)

            st.markdown("<div class=\"kf-card\">", unsafe_allow_html=True)
            st.subheader("Keyframes")
            kfs = summary.get("keyframes", [])
            if not kfs:
                st.warning("No keyframes produced.")
            else:
                cols = st.columns(4)
                for i, kf in enumerate(kfs):
                    img_path = Path(kf["image_path"])
                    caption = f"t={kf['timestamp_sec']:.2f}s"
                    with cols[i % 4]:
                        if img_path.exists():
                            st.image(str(img_path), caption=caption, width="stretch")
                        else:
                            st.write(caption)
                            st.code(str(img_path))

                        clip_path = Path(kf.get("clip_path", "")) if kf.get("clip_path") else None
                        if clip_path and clip_path.exists():
                            clip_bytes = _read_bytes(clip_path)
                            if clip_bytes is not None:
                                st.video(clip_bytes)
                            else:
                                st.caption("Could not read clip file.")

                        gif_path = Path(kf.get("gif_path", "")) if kf.get("gif_path") else None
                        if gif_path and gif_path.exists():
                            gif_bytes = _read_bytes(gif_path)
                            if gif_bytes is not None:
                                st.image(gif_bytes, caption="GIF preview", width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_right:
            st.markdown("<div class=\"kf-card\">", unsafe_allow_html=True)
            st.subheader("Run summary")
            st.write("")
            st.metric("Sampled frames", int(summary.get("num_sampled", 0)))
            st.metric("Keyframes produced", int(summary.get("num_keyframes", 0)))
            st.caption("Parameters")
            st.json(summary.get("params", {}))
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<div style=\"height: 0.75rem;\"></div>", unsafe_allow_html=True)

            st.markdown("<div class=\"kf-card\">", unsafe_allow_html=True)
            st.subheader("Export")
            zip_bytes = _zip_dir(out_dir)
            st.download_button(
                label="Download output as ZIP",
                data=zip_bytes,
                file_name=f"{out_dir.name}.zip",
                mime="application/zip",
            )
            st.caption(f"Output folder: {out_dir}")
            st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
