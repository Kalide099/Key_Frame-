import argparse
import json
from pathlib import Path

from keyframes.extract import extract_keyframes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract keyframes from a video using CNN embeddings + clustering."
    )
    parser.add_argument("--input", required=True, help="Path to input video file")
    parser.add_argument("--output", required=True, help="Output folder")

    parser.add_argument(
        "--sample-fps",
        type=float,
        default=1.0,
        help="Sampling rate in frames per second (default: 1.0)",
    )
    parser.add_argument(
        "--num-keyframes",
        type=int,
        default=12,
        help="Number of keyframes to select (default: 12)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="CNN inference batch size (default: 64)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Force device (cpu/cuda). Default: auto-detect",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of sampled frames (for extremely long videos)",
    )
    parser.add_argument(
        "--min-time-delta",
        type=float,
        default=0.0,
        help="Optional minimum time (seconds) between selected keyframes (default: 0)",
    )
    parser.add_argument(
        "--clip-seconds",
        type=float,
        default=0.0,
        help="Optional: also export a short MP4 clip around each keyframe (e.g., 1.0 or 2.0)",
    )
    parser.add_argument(
        "--export-gif",
        action="store_true",
        help="Also export an animated GIF around each keyframe (more compatible than MP4)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    output_dir = Path(args.output)
    results = extract_keyframes(
        input_path=Path(args.input),
        output_dir=output_dir,
        sample_fps=args.sample_fps,
        num_keyframes=args.num_keyframes,
        batch_size=args.batch_size,
        device=args.device,
        max_samples=args.max_samples,
        min_time_delta=args.min_time_delta,
        clip_seconds=args.clip_seconds,
        export_gif=bool(args.export_gif),
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
