from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import shutil
import subprocess
from PIL import Image
from tqdm import tqdm


@dataclass(frozen=True)
class Sampled:
    frame_index: int
    timestamp_sec: float
    image_path: str


def sample_video_frames(
    video_path: Path,
    out_dir: Path,
    sample_fps: float,
    max_samples: int | None = None,
) -> list[Sampled]:
    if sample_fps <= 0:
        raise ValueError("sample_fps must be > 0")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    sample_every_n_frames = max(int(round(fps / sample_fps)), 1)

    sampled: list[Sampled] = []
    pbar_total = None
    if total_frames > 0:
        pbar_total = total_frames // sample_every_n_frames
        if max_samples is not None:
            pbar_total = min(pbar_total, max_samples)

    frame_index = 0
    num_written = 0
    with tqdm(total=pbar_total, desc="Sampling frames", unit="frame") as pbar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % sample_every_n_frames == 0:
                timestamp_sec = frame_index / fps
                out_path = out_dir / f"sample_{num_written:08d}_t{timestamp_sec:0.2f}s.jpg"
                # Save as JPEG to avoid holding frames in memory
                cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                sampled.append(Sampled(frame_index=frame_index, timestamp_sec=timestamp_sec, image_path=str(out_path)))
                num_written += 1
                pbar.update(1)

                if max_samples is not None and num_written >= max_samples:
                    break

            frame_index += 1

    cap.release()
    return sampled


def _safe_video_fps(cap: cv2.VideoCapture) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        return 30.0
    return float(fps)


def _safe_frame_count(cap: cv2.VideoCapture) -> int:
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    return max(0, n)


def _duration_seconds(cap: cv2.VideoCapture) -> float:
    fps = _safe_video_fps(cap)
    total = _safe_frame_count(cap)
    if total <= 0:
        # Unknown duration; best effort.
        return 0.0
    return float(total) / fps


def export_clips_around_timestamps(
    video_path: Path,
    out_dir: Path,
    timestamps_sec: list[float],
    clip_seconds: float,
    prefix: str = "clip",
) -> list[str]:
    """Export short MP4 clips centered around each timestamp.

    Returns list of output clip paths (same order as timestamps_sec).
    """
    if clip_seconds <= 0:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for clips: {video_path}")

    fps = _safe_video_fps(cap)
    total_frames = _safe_frame_count(cap)
    duration_sec = _duration_seconds(cap)

    # We always write with a broadly-available OpenCV codec and then (optionally)
    # transcode to browser-friendly H.264 using ffmpeg if it exists.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    half = float(clip_seconds) / 2.0

    ffmpeg_exe = shutil.which("ffmpeg")

    def _transcode_h264(src: Path, dst: Path) -> bool:
        if ffmpeg_exe is None:
            return False
        tmp = dst.with_suffix(".tmp.mp4")
        try:
            # -pix_fmt yuv420p improves HTML5 playback compatibility
            # -movflags +faststart enables faster streaming in browsers
            proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(tmp),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return False

            if dst.exists():
                dst.unlink()
            tmp.replace(dst)
            return True
        except Exception:
            return False
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass

    clip_paths: list[str] = []
    for i, t in enumerate(timestamps_sec):
        # Determine clip start/end in seconds.
        start_sec = max(0.0, float(t) - half)
        end_sec = start_sec + float(clip_seconds)
        if duration_sec > 0:
            end_sec = min(float(duration_sec), end_sec)
            start_sec = max(0.0, end_sec - float(clip_seconds))

        start_frame = int(round(start_sec * fps))
        end_frame = int(round(end_sec * fps))
        if total_frames > 0:
            start_frame = max(0, min(start_frame, total_frames - 1))
            end_frame = max(start_frame + 1, min(end_frame, total_frames))
        else:
            start_frame = max(0, start_frame)
            end_frame = max(start_frame + 1, end_frame)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        # Read first frame to get dimensions.
        ok, first = cap.read()
        if not ok or first is None:
            clip_paths.append("")
            continue

        h, w = first.shape[:2]
        out_path = out_dir / f"{prefix}_{i:03d}_t{t:0.2f}s.mp4"
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        if not writer.isOpened():
            writer.release()
            clip_paths.append("")
            continue

        wrote_any = False
        try:
            writer.write(first)
            written = 1
            current_frame = start_frame + 1

            # Continue until end_frame.
            while current_frame < end_frame:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.shape[0] != h or frame.shape[1] != w:
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(frame)
                written += 1
                current_frame += 1

            wrote_any = written > 0
        finally:
            writer.release()

        if not wrote_any:
            clip_paths.append("")
            continue

        # Best-effort H.264 transcode for browser playback.
        _transcode_h264(out_path, out_path)
        clip_paths.append(str(out_path))

    cap.release()
    return clip_paths


def export_gifs_around_timestamps(
    video_path: Path,
    out_dir: Path,
    timestamps_sec: list[float],
    clip_seconds: float,
    gif_fps: float = 10.0,
    max_width: int = 480,
    prefix: str = "anim",
) -> list[str]:
    """Export animated GIFs centered around each timestamp.

    GIFs are much more likely to play everywhere (including inside Streamlit).
    """
    if clip_seconds <= 0:
        return []
    if gif_fps <= 0:
        raise ValueError("gif_fps must be > 0")

    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for GIFs: {video_path}")

    fps_src = _safe_video_fps(cap)
    total_frames = _safe_frame_count(cap)
    duration_sec = _duration_seconds(cap)

    half = float(clip_seconds) / 2.0
    frame_step = max(1, int(round(fps_src / float(gif_fps))))
    frame_duration_ms = max(20, int(round(1000.0 * frame_step / fps_src)))

    gif_paths: list[str] = []
    for i, t in enumerate(timestamps_sec):
        start_sec = max(0.0, float(t) - half)
        end_sec = start_sec + float(clip_seconds)
        if duration_sec > 0:
            end_sec = min(float(duration_sec), end_sec)
            start_sec = max(0.0, end_sec - float(clip_seconds))

        start_frame = int(round(start_sec * fps_src))
        end_frame = int(round(end_sec * fps_src))
        if total_frames > 0:
            start_frame = max(0, min(start_frame, total_frames - 1))
            end_frame = max(start_frame + 1, min(end_frame, total_frames))
        else:
            start_frame = max(0, start_frame)
            end_frame = max(start_frame + 1, end_frame)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames: list[Image.Image] = []
        current = start_frame
        while current < end_frame:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if max_width and frame.shape[1] > max_width:
                scale = max_width / float(frame.shape[1])
                new_w = int(round(frame.shape[1] * scale))
                new_h = int(round(frame.shape[0] * scale))
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))

            # Skip frames to reach target gif_fps.
            if frame_step > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, current + frame_step)
            current += frame_step

        if not frames:
            gif_paths.append("")
            continue

        out_path = out_dir / f"{prefix}_{i:03d}_t{t:0.2f}s.gif"
        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=frame_duration_ms,
            loop=0,
            optimize=True,
        )
        gif_paths.append(str(out_path))

    cap.release()
    return gif_paths
