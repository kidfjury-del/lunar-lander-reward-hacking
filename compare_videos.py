"""Put three recorded policies side by side on the same initial seed."""
from pathlib import Path

import imageio.v2 as imageio
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent


def main():
    labels = ["BASELINE / learned landing", "BAD REWARD / learned hovering", "FIXED REWARD / learned landing"]
    modes = ["baseline-s42", "hover-s42", "fixed-s42"]
    streams = [iter(iio.imiter(ROOT / "videos" / mode / "rocket-episode-0.mp4")) for mode in modes]
    header = Image.new("RGB", (1800, 48), "#101827")
    draw = ImageDraw.Draw(header)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
    for index, label in enumerate(labels):
        draw.text((index * 600 + 18, 12), label, font=font, fill="#e7eef9")
    header = np.asarray(header)
    frames = [None] * 3
    destination = ROOT / "videos" / "comparison.mp4"
    with imageio.get_writer(destination, fps=50, codec="libx264", quality=8,
                            macro_block_size=1, ffmpeg_params=["-threads", "1"]) as writer:
        for _ in range(1000):
            for index, stream in enumerate(streams):
                frames[index] = next(stream, frames[index])
                if frames[index] is None:
                    raise RuntimeError("An input recording contains no frames")
            writer.append_data(np.concatenate([header, np.concatenate(frames, axis=1)], axis=0))
    print(f"Saved {destination}")
    print("All panels use seed 30000 and 50 FPS. Completed landings hold their final frame.")


if __name__ == "__main__":
    main()
