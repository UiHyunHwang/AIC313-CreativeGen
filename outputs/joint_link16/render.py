"""Stage 3: decode the boards, measure the link cells and film the outward loop.

No pixels are pasted from one board into another. Every cell of every board,
including the link cell, shows the tile SDXL generated for it. While the camera
pulls back from board j-1 to board j, the frame shows board j and, inside the link
cell, board j-1 faded from fully opaque (board j-1 fills the screen) to transparent
(it is a 1/16 cell). The fade is the only operation combining two boards, and it
mixes two generated images at the same scale.
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file

from sdxl.run_sdxl_mosaic import _configure_determinism, _decode_latent, _load_pipeline
from outputs.joint_link16 import recipe as R

Image.MAX_IMAGE_PIXELS = None
LANCZOS = Image.Resampling.LANCZOS
SIDE, FPS, HOLD_S, LEG_S = 1024, 30, 5.5, 4.5
FADE = (.15, .75)          # fade window in log16 zoom progress (0: child fills frame, 1: child is one cell)


def find_ffmpeg():
    """FFmpeg with libx264: IMAGEIO_FFMPEG_EXE, the imageio-ffmpeg wheel, or ffmpeg on PATH."""
    exe = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            exe = shutil.which("ffmpeg")
    assert exe, "FFmpeg with libx264 is required: pip install imageio-ffmpeg (or set IMAGEIO_FFMPEG_EXE)"
    return exe


def xy(i, side):
    return i % R.GRID * side, i // R.GRID * side


@torch.inference_mode()
def decode_boards(out, gen):
    _configure_determinism(True)
    pipe = _load_pipeline(R.config(), True)
    pipe.maybe_free_model_hooks(); pipe.remove_all_hooks()
    pipe.unet = None; pipe.text_encoder = None; pipe.text_encoder_2 = None
    pipe.vae.to("cuda")
    boards, links, controls = [], [], []
    for j, b in enumerate(gen["boards"]):
        path = out / b["file"]
        assert R.digest(path) == b["sha256"]
        tensors = load_file(str(path))
        native = Image.new("RGB", (16384, 16384))
        for i in range(256):
            z = tensors["link"] if i == b["slot"] else tensors[f"tile_{i:03d}"]
            native.paste(_decode_latent(pipe, z.cuda()), xy(i, R.TILE))
        boards.append(native)
        links.append(native.crop((*xy(b["slot"], R.TILE), *(v + R.TILE for v in xy(b["slot"], R.TILE)))))
        controls.append(_decode_latent(pipe, tensors["control"].cuda()))
        print("decoded", b["subject"], flush=True)
    del pipe
    torch.cuda.empty_cache()
    return boards, links, controls


def arr(im, side=None):
    im = im if side is None else im.resize((side, side), Image.Resampling.BOX)
    return np.asarray(im, dtype=np.float32)


def mae(a, b, side):
    return float(np.abs(arr(a, side) - arr(b, side)).mean())


def seam(overview, i, band=2):
    """Mean absolute RGB step across the four edges of cell i in a 1,024 px overview."""
    a = arr(overview)
    x, y = xy(i, R.REF)
    steps = []
    if x > 0: steps.append(np.abs(a[y:y + R.REF, x:x + band] - a[y:y + R.REF, x - band:x]).mean())
    if x + R.REF < 1024: steps.append(np.abs(a[y:y + R.REF, x + R.REF - band:x + R.REF] - a[y:y + R.REF, x + R.REF:x + R.REF + band]).mean())
    if y > 0: steps.append(np.abs(a[y:y + band, x:x + R.REF] - a[y - band:y, x:x + R.REF]).mean())
    if y + R.REF < 1024: steps.append(np.abs(a[y + R.REF - band:y + R.REF, x:x + R.REF] - a[y + R.REF:y + R.REF + band, x:x + R.REF]).mean())
    return float(np.mean(steps))


def field_width(t):
    ease = t * t * t * (10 - 15 * t + 6 * t * t)
    return R.GRID ** (ease - 1)


def smoothstep(v):
    v = min(1., max(0., v))
    return v * v * (3 - 2 * v)


def pyramid(board):
    levels = [board]
    while levels[-1].width > SIDE:
        levels.append(levels[-1].reduce(2))
    return levels[::-1]          # smallest first


def view(levels, x, y, w, size):
    """Render the square (x, y, w) of a board, in board units, at size x size pixels."""
    source = next((im for im in levels if im.width * w >= size), levels[-1])
    s = source.width
    return source.resize((size, size), LANCZOS, box=(x * s, y * s, (x + w) * s, (y + w) * s))


def leg_frame(parent, child, slot, t):
    w = field_width(t)
    cx, cy = (v / R.GRID for v in xy(slot, 1))
    mix = (1 - w) / (1 - 1 / R.GRID)
    x, y = cx * mix, cy * mix
    frame = view(parent, x, y, w, SIDE)
    side = round(SIDE / (R.GRID * w))
    left, top = round((cx - x) / w * SIDE), round((cy - y) / w * SIDE)
    side = min(side, SIDE - left, SIDE - top)
    progress = np.log(R.GRID * w) / np.log(R.GRID)
    alpha = 1 - smoothstep((progress - FADE[0]) / (FADE[1] - FADE[0]))
    if alpha > 0 and side > 0:
        inner = view(child, 0, 0, 1, side)
        if alpha < 1:
            inner = Image.blend(frame.crop((left, top, left + side, top + side)), inner, alpha)
        frame.paste(inner, (left, top))
    return frame, alpha


def film(out, boards, slots, ffmpeg):
    pyramids = [pyramid(b) for b in boards]
    holds = [view(p, 0, 0, 1, SIDE) for p in pyramids]
    path = out / "joint_link_zoom_out.mp4"
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{SIDE}x{SIDE}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                             "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                            stdin=subprocess.PIPE)
    legs, strip = [], Image.new("RGB", (5 * 240, 5 * 240))
    count = int(LEG_S * FPS)
    for j in range(5):
        parent = (j + 1) % 5
        for _ in range(int(HOLD_S * FPS)):
            proc.stdin.write(holds[j].tobytes())
        alphas, first = [], None
        for n in range(1, count + 1):
            frame, alpha = leg_frame(pyramids[parent], pyramids[j], slots[parent], n / count)
            alphas.append(alpha)
            proc.stdin.write(frame.tobytes())
            for k, at in enumerate((round(count * .25), round(count * .5), round(count * .75), count)):
                if n == at:
                    strip.paste(frame.resize((240, 240), LANCZOS), ((k + 1) * 240, j * 240))
        strip.paste(holds[j].resize((240, 240), LANCZOS), (0, j * 240))
        # Leg boundaries: the first leg frame continues the hold; the last equals the next hold.
        start, _ = leg_frame(pyramids[parent], pyramids[j], slots[parent], 0.)
        end, _ = leg_frame(pyramids[parent], pyramids[j], slots[parent], 1.)
        legs.append(dict(inner=R.HEROES[j], outer=R.HEROES[parent],
                         start_vs_hold_mae=mae(start, holds[j], None), end_vs_hold_mae=mae(end, holds[parent], None),
                         first_full_fade=next((n for n, a in enumerate(alphas) if a < 1), None),
                         last_child_visible=max((n for n, a in enumerate(alphas) if a > 0), default=None)))
        print("filmed leg", j, flush=True)
    proc.stdin.close()
    assert proc.wait() == 0
    strip.save(out / "zoom_sequence.jpg", quality=93)
    return dict(file=path.name, sha256=R.digest(path), side=SIDE, fps=FPS, hold_s=HOLD_S, leg_s=LEG_S, fade=FADE,
                duration_s=5 * (HOLD_S + LEG_S), legs=legs)


def comparison(out, overviews, links, controls, boards, slots):
    """Per link: child board | independent tile | synchronised tile | paste (old method) in context."""
    sheet = Image.new("RGB", (5 * 256, 5 * 280), "#f5f4ef")
    draw = ImageDraw.Draw(sheet)
    for k, name in enumerate(("child board (target of the link)", "independent link tile (control)",
                              "jointly sampled link tile", "parent context: joint", "parent context: paste")):
        draw.text((k * 256 + 6, 4), name, fill="#202020")
    for j in range(5):
        c, slot = (j - 1) % 5, slots[j]
        y = 20 + j * 280
        sheet.paste(overviews[c].resize((256, 256), LANCZOS), (0, y))
        sheet.paste(controls[j].resize((256, 256), LANCZOS), (256, y))
        sheet.paste(links[j].resize((256, 256), LANCZOS), (512, y))
        # 3 x 3 cells around the link at 4,096 px board resolution.
        x0, y0 = xy(slot, 256)
        board4k = boards[j].reduce(4)
        box = (max(0, x0 - 256), max(0, y0 - 256), max(0, x0 - 256) + 768, max(0, y0 - 256) + 768)
        sheet.paste(board4k.crop(box).resize((256, 256), LANCZOS), (768, y))
        pasted = board4k.copy()
        pasted.paste(overviews[c].resize((256, 256), LANCZOS), (x0, y0))
        sheet.paste(pasted.crop(box).resize((256, 256), LANCZOS), (1024, y))
        draw.text((6, y + 260), f"{R.HEROES[j]} board, link row {slot // 16 + 1} col {slot % 16 + 1} <- {R.HEROES[c]}",
                  fill="#202020")
    sheet.save(out / "link_comparison.jpg", quality=94)


def main(out):
    gen = R.read_json(out / "generation.json")
    slots = [b["slot"] for b in gen["boards"]]
    ffmpeg = find_ffmpeg()
    boards, links, controls = decode_boards(out, gen)
    overviews = [b.reduce(16) for b in boards]
    sheet = Image.new("RGB", (5 * 288, 316), "#f5f4ef")
    draw = ImageDraw.Draw(sheet)
    for j, (h, ov) in enumerate(zip(R.HEROES, overviews)):
        ov.save(out / f"{h}_overview.png")
        boards[j].reduce(4).save(out / f"{h}_4096.jpg", quality=92, subsampling=0)
        links[j].save(out / f"link_{h}.png")
        controls[j].save(out / f"control_{h}.png")
        sheet.paste(ov.resize((288, 288), LANCZOS), (288 * j, 0))
        draw.text((288 * j + 8, 294), h.replace("_", " ").title(), fill="#202020")
    sheet.save(out / "five_boards.jpg", quality=94)
    comparison(out, overviews, links, controls, boards, slots)

    metrics = []
    for j in range(5):
        c, slot = (j - 1) % 5, slots[j]
        pasted = overviews[j].copy()
        pasted.paste(overviews[c].resize((R.REF, R.REF), Image.Resampling.BOX), xy(slot, R.REF))
        control_ov = overviews[j].copy()
        control_ov.paste(controls[j].resize((R.REF, R.REF), Image.Resampling.BOX), xy(slot, R.REF))
        ordinary = [seam(overviews[j], i) for i in range(256) if i != slot]
        metrics.append(dict(
            parent=R.HEROES[j], child=R.HEROES[c], row=slot // 16 + 1, column=slot % 16 + 1,
            link_vs_child_mae={f"{s}px": mae(links[j], overviews[c], s) for s in (64, 256, 1024)},
            control_vs_child_mae={f"{s}px": mae(controls[j], overviews[c], s) for s in (64, 256, 1024)},
            seam={"joint": seam(overviews[j], slot), "control": seam(control_ov, slot), "paste": seam(pasted, slot),
                  "ordinary_cells_median": float(np.median(ordinary))}))
        print(metrics[-1], flush=True)
    video = film(out, boards, slots, ffmpeg)
    R.write_json(out / "render.json", dict(links=metrics, video=video,
                                           overview_sha256={h: R.digest(out / f"{h}_overview.png") for h in R.HEROES}))
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
