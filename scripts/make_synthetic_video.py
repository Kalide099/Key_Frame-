from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_video(out_path: Path, width: int = 640, height: int = 360, fps: int = 30, seconds: int = 4) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create video writer for: {out_path}")

    total = fps * seconds
    for i in range(total):
        t = i / fps
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        x = int((width - 120) * (i / max(total - 1, 1)))
        cv2.rectangle(frame, (x, 120), (x + 120, 240), (0, 255, 0), -1)

        cv2.rectangle(frame, (0, 0), (width, 30), (int(255 * (t / seconds)), 50, 200), -1)
        cv2.putText(
            frame,
            f"t={t:0.2f}s",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )
        writer.write(frame)

    writer.release()
    return out_path


if __name__ == "__main__":
    path = make_video(Path("output") / "synthetic.mp4")
    print(str(path.resolve()))
