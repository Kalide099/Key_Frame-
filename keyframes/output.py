from __future__ import annotations

from pathlib import Path

from PIL import Image


def write_contact_sheet(
    image_paths: list[str],
    out_path: Path,
    thumb_size: tuple[int, int] = (320, 180),
    columns: int = 4,
) -> None:
    if not image_paths:
        return

    images = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        img.thumbnail(thumb_size)
        images.append(img)

    cols = max(1, columns)
    rows = (len(images) + cols - 1) // cols
    w, h = thumb_size
    sheet = Image.new("RGB", (cols * w, rows * h), color=(0, 0, 0))

    for i, img in enumerate(images):
        r = i // cols
        c = i % cols
        x = c * w
        y = r * h
        # center on tile
        ox = x + (w - img.size[0]) // 2
        oy = y + (h - img.size[1]) // 2
        sheet.paste(img, (ox, oy))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)
