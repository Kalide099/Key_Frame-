# CNN-based Keyframe Extraction (Video Summarization)

This project extracts **keyframes** from long videos by:
1) sampling frames over time,
2) embedding each sampled frame using a **pretrained CNN** (ResNet-18),
3) clustering embeddings, and
4) selecting the closest frame to each cluster center as a representative keyframe.

It outputs:
- keyframe images (JPEG)
- `summary.json` with timestamps and paths
- a `contact_sheet.jpg` grid overview

## Setup (Windows / PowerShell)

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `torch` install fails, install PyTorch from the official selector for your CUDA/CPU setup.

## Run

```powershell
python -m keyframes.cli --input "path\to\video.mp4" --output "output" --sample-fps 1 --num-keyframes 12
```

## UI (Streamlit)

Install the optional UI dependency:

```powershell
pip install -r requirements-ui.txt
```

Start the web UI:

```powershell
streamlit run keyframes\ui.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

### Useful options
- `--sample-fps`: how many frames per second to sample (e.g., `0.5` = 1 frame every 2s)
- `--num-keyframes`: number of keyframes to produce
- `--batch-size`: CNN batch size (reduce if you get GPU/CPU memory issues)
- `--device`: `cpu` or `cuda`

## Output layout

```
output/
  _samples/              # sampled frames used for clustering
  keyframes/             # selected keyframes
  contact_sheet.jpg
  summary.json
```

## Notes
- This is an **unsupervised** summarizer (no training needed).
- For very long videos, prefer smaller `--sample-fps` (e.g., `0.2` to `1.0`).
