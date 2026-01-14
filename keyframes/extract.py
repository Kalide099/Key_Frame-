from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from keyframes.cnn import CnnEmbedder
from keyframes.output import write_contact_sheet
from keyframes.select import select_keyframes_kmeans
from keyframes.video import export_clips_around_timestamps, export_gifs_around_timestamps, sample_video_frames


@dataclass(frozen=True)
class SampledFrame:
    index: int
    timestamp_sec: float
    image_path: str


@dataclass(frozen=True)
class Keyframe:
    rank: int
    sampled_index: int
    timestamp_sec: float
    image_path: str
    cluster_id: int
    distance: float


def extract_keyframes(
    input_path: Path,
    output_dir: Path,
    sample_fps: float = 1.0,
    num_keyframes: int = 12,
    batch_size: int = 64,
    device: Literal["cpu", "cuda"] | None = None,
    embedder: CnnEmbedder | None = None,
    max_samples: int | None = None,
    min_time_delta: float = 0.0,
    clip_seconds: float = 0.0,
    export_gif: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    samples_dir = output_dir / "_samples"
    keyframes_dir = output_dir / "keyframes"
    samples_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    sampled = sample_video_frames(
        video_path=input_path,
        out_dir=samples_dir,
        sample_fps=sample_fps,
        max_samples=max_samples,
    )

    if len(sampled) == 0:
        raise RuntimeError("No frames were sampled. Check input file and sampling rate.")

    if embedder is None:
        embedder = CnnEmbedder(device=device)
    embeddings = embedder.embed_images([s.image_path for s in sampled], batch_size=batch_size)

    selections = select_keyframes_kmeans(
        embeddings=embeddings,
        timestamps_sec=[s.timestamp_sec for s in sampled],
        num_keyframes=num_keyframes,
        min_time_delta=min_time_delta,
    )

    keyframes: list[Keyframe] = []
    for rank, sel in enumerate(selections):
        sample = sampled[sel.sampled_index]
        src = Path(sample.image_path)
        dst = keyframes_dir / f"keyframe_{rank:03d}_t{sample.timestamp_sec:0.2f}s.jpg"
        if not dst.exists():
            dst.write_bytes(src.read_bytes())

        keyframes.append(
            Keyframe(
                rank=rank,
                sampled_index=sel.sampled_index,
                timestamp_sec=sample.timestamp_sec,
                image_path=str(dst),
                cluster_id=sel.cluster_id,
                distance=float(sel.distance),
            )
        )

    clip_paths: list[str] = []
    clips_dir = output_dir / "clips"
    if clip_seconds and clip_seconds > 0 and keyframes:
        clip_paths = export_clips_around_timestamps(
            video_path=input_path,
            out_dir=clips_dir,
            timestamps_sec=[kf.timestamp_sec for kf in keyframes],
            clip_seconds=float(clip_seconds),
            prefix="clip",
        )

    gif_paths: list[str] = []
    gifs_dir = output_dir / "gifs"
    if export_gif and clip_seconds and clip_seconds > 0 and keyframes:
        gif_paths = export_gifs_around_timestamps(
            video_path=input_path,
            out_dir=gifs_dir,
            timestamps_sec=[kf.timestamp_sec for kf in keyframes],
            clip_seconds=float(clip_seconds),
            gif_fps=10.0,
            max_width=480,
            prefix="anim",
        )

    contact_sheet_path = output_dir / "contact_sheet.jpg"
    write_contact_sheet([kf.image_path for kf in keyframes], contact_sheet_path)

    summary = {
        "input": str(input_path),
        "output": str(output_dir),
        "params": {
            "sample_fps": sample_fps,
            "num_keyframes": num_keyframes,
            "batch_size": batch_size,
            "device": embedder.device,
            "max_samples": max_samples,
            "min_time_delta": min_time_delta,
            "clip_seconds": float(clip_seconds),
        },
        "num_sampled": len(sampled),
        "num_keyframes": len(keyframes),
        "sampled_frames": [asdict(SampledFrame(s.frame_index, s.timestamp_sec, s.image_path)) for s in sampled],
        "keyframes": [
            {
                **asdict(kf),
                "clip_path": (clip_paths[i] if i < len(clip_paths) else ""),
                "gif_path": (gif_paths[i] if i < len(gif_paths) else ""),
            }
            for i, kf in enumerate(keyframes)
        ],
        "artifacts": {
            "contact_sheet": str(contact_sheet_path),
            "samples_dir": str(samples_dir),
            "keyframes_dir": str(keyframes_dir),
            "clips_dir": str(clips_dir) if (clip_seconds and clip_seconds > 0) else "",
            "gifs_dir": str(gifs_dir) if (export_gif and clip_seconds and clip_seconds > 0) else "",
        },
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
