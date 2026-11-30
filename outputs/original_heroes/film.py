"""40 s film of the original-hero zoom:  python -m outputs.original_heroes.film <run> [--leg 1.44]

Black frame, a text band on top, the 1024 px mosaic below.
  0.0 s  target of board 0 with its prompt
  4.0 s  forward noising in pixel space, 2.5 s, to pure noise
  6.5 s  16 x 16 white grid appears (1 s); the tile prompt replaces the target prompt
  7.5 s  denoising, 3 s: x_t = sqrt(a) * x0_hat + sqrt(1 - a) * noise, where x0_hat is the recorded
         clean prediction of every tile after each DDIM update (record_board_0) and noise is the
         same pixel noise as in the noising phase
 10.5 s  hold on board 0 (prompt gone), then 5 x (zoom out + hold) back to board 0.
The noise shown is pixel-space noise for illustration; SDXL samples in latent space from t = 836.
"""
import argparse
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file
from torch.nn import functional as F

from outputs.original_heroes import recipe as OH

OH.apply()
from outputs.joint_link16 import recipe as R          # noqa: E402
from outputs.joint_link16 import render              # noqa: E402
from sdxl.run_sdxl_mosaic import _configure_determinism, _load_pipeline   # noqa: E402

SIDE, TOP, FPS = 1024, 132, 30
TARGET_S, NOISE_S, GRID_S, DENOISE_S, FIRST_HOLD_S, HOLD_S = 4.0, 2.5, 1.0, 3.0, 3.7, 3.7
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# SDXL noise schedule (scaled_linear, 1000 steps).
ACP = np.cumprod(1 - np.linspace(0.00085 ** .5, 0.012 ** .5, 1000) ** 2)


def t_for_signal(s):
    """Timestep whose sqrt(alpha_bar) is closest to s."""
    return int(np.abs(np.sqrt(ACP) - s).argmin())


def smooth(v):
    v = min(1., max(0., v))
    return v * v * (3 - 2 * v)


class Writer:
    def __init__(self, path):
        self.proc = subprocess.Popen([render.find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo",
                                      "-pix_fmt", "rgb24", "-s", f"{SIDE}x{SIDE + TOP}", "-r", str(FPS), "-i", "-",
                                      "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                                      "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self.frames = 0
        self.band = {}

    def caption(self, text, alpha):
        key = (text, round(alpha, 2))
        if key not in self.band:
            band = Image.new("RGB", (SIDE, TOP), "black")
            if text and alpha > 0:
                d = ImageDraw.Draw(band)
                label, body = "Prompt: ", text
                lines = textwrap.wrap(label + body, 92)
                v = int(255 * alpha)
                y = (TOP - 30 * len(lines)) // 2
                for n, line in enumerate(lines):
                    x = 24
                    if n == 0:
                        d.text((x, y), label, font=ImageFont.truetype(BOLD, 22), fill=(v, v, v))
                        x += d.textlength(label, font=ImageFont.truetype(BOLD, 22))
                        line = line[len(label):]
                    d.text((x, y + 30 * n), line, font=ImageFont.truetype(FONT, 22), fill=(v, v, v))
            self.band[key] = band
        return self.band[key]

    def put(self, picture, text="", alpha=0.):
        frame = Image.new("RGB", (SIDE, SIDE + TOP), "black")
        frame.paste(self.caption(text, alpha), (0, 0))
        frame.paste(picture, (0, TOP))
        self.proc.stdin.write(frame.tobytes())
        self.frames += 1

    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait() == 0


def grid(im, alpha):
    if alpha <= 0:
        return im
    over = im.copy()
    d = ImageDraw.Draw(over)
    for k in range(1, R.GRID):
        d.line((k * 64, 0, k * 64, SIDE), fill="white", width=1)
        d.line((0, k * 64, SIDE, k * 64), fill="white", width=1)
    return Image.blend(im, over, min(1., alpha))


def mix(clean, noise, s):
    """Pixel-space x_t = s * x0 + sqrt(1 - s^2) * noise, x0 and noise in [-1, 1]."""
    x = s * clean + (1 - s * s) ** .5 * noise
    return Image.fromarray(((x.clip(-1, 1) + 1) * 127.5).round().astype(np.uint8))


@torch.inference_mode()
def x0_boards(run, slot):
    """Clean predictions of all 256 tiles of board 0 after each update (64 px per cell)."""
    pipe = _load_pipeline(R.config(), True)
    pipe.maybe_free_model_hooks(); pipe.remove_all_hooks()
    pipe.unet = None; pipe.text_encoder = None; pipe.text_encoder_2 = None
    vae = pipe.vae.to("cuda")
    rec = run / "record_board_0"
    out = []
    for k in range(1, R.STEPS + 1):
        u = load_file(str(rec / f"update_{k:02d}.safetensors"))
        board = Image.new("RGB", (SIDE, SIDE))
        for i in range(256):
            z = u["synced_link_x0"] if i == slot and "synced_link_x0" in u else u[f"x0_{i:03d}"]
            z = F.avg_pool2d(z.cuda().float(), 2)
            x = vae.decode(z / vae.config.scaling_factor, return_dict=False)[0][0]
            tile = Image.fromarray(((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())
            board.paste(tile.resize((64, 64), Image.Resampling.LANCZOS), render.xy(i, 64))
        out.append(np.asarray(board, np.float32) / 127.5 - 1)
        print("x0 board", k, flush=True)
    del pipe, vae
    torch.cuda.empty_cache()
    return out


def main(run, leg_s, name):
    _configure_determinism(True)
    gen = R.read_json(run / "generation.json")
    tg = R.read_json(run / "targets.json")
    slots = [b["slot"] for b in gen["boards"]]
    times = [int(round(v)) for v in np.linspace(836, 0, R.STEPS)]
    boards_x0 = x0_boards(run, slots[0])
    boards, _, _ = render.decode_boards(run, gen)
    pyramids = [render.pyramid(b) for b in boards]
    del boards
    holds = [render.view(p, 0, 0, 1, SIDE) for p in pyramids]

    target_prompt = tg["targets"][0]["prompt"]
    tile_prompt = R.TILE_PROMPT[R.HEROES[-1]]
    target = np.asarray(R.open_rgb(run / "targets" / f"{R.HEROES[0]}.png").resize((SIDE, SIDE), Image.Resampling.LANCZOS),
                        np.float32) / 127.5 - 1
    noise = np.random.default_rng(0).standard_normal(target.shape).astype(np.float32)
    final = np.asarray(holds[0], np.float32) / 127.5 - 1
    path = run / name
    w = Writer(path)
    fade = int(.4 * FPS)

    # 1. target with its prompt
    n = int(TARGET_S * FPS)
    for f in range(n):
        w.put(mix(target, noise, 1.), target_prompt, min(1., (f + 1) / fade))
    # 2. noising: signal 1 -> 0
    n = int(NOISE_S * FPS)
    for f in range(1, n + 1):
        w.put(mix(target, noise, 1 - smooth(f / n)), target_prompt, 1.)
    pure = mix(target, noise, 0.)
    # 3. grid appears; the prompt changes to the tile prompt
    n = int(GRID_S * FPS)
    for f in range(1, n + 1):
        p = f / n
        text, a = (target_prompt, 1 - p * 2) if p < .5 else (tile_prompt, p * 2 - 1)
        w.put(grid(pure, p), text, a)
    # 4. denoising: signal 0 -> 1, clean estimate = recorded x0 at the matching update
    n = int(DENOISE_S * FPS)
    for f in range(1, n + 1):
        s = smooth(f / n)
        t = t_for_signal(s)
        if f == n:
            clean = final
        elif t >= times[0]:
            clean = boards_x0[0]
        else:
            k = next(k for k in range(1, R.STEPS) if times[k] <= t)       # between update k and k+1
            a = (times[k - 1] - t) / (times[k - 1] - times[k])
            nxt = final if k == R.STEPS - 1 else boards_x0[k]
            clean = (1 - a) * boards_x0[k - 1] + a * nxt
        w.put(grid(mix(clean, noise, s), 1 - smooth((f / n - .75) / .25)), tile_prompt, 1.)
    # 5. hold on board 0; the prompt fades out
    n = int(FIRST_HOLD_S * FPS)
    for f in range(n):
        w.put(holds[0], tile_prompt, max(0., 1 - (f + 1) / fade))
    # 6. five zooms, each followed by a hold
    count = int(round(leg_s * FPS))
    for j in range(5):
        parent = (j + 1) % 5
        for f in range(1, count + 1):
            frame, _ = render.leg_frame(pyramids[parent], pyramids[j], slots[parent], f / count)
            w.put(frame)
        for _ in range(int(HOLD_S * FPS)):
            w.put(holds[parent])
        print("leg", j, flush=True)
    w.close()
    print("wrote", path, f"{w.frames / FPS:.1f} s", R.digest(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--leg", type=float, default=1.44, help="seconds per zoom-out")
    p.add_argument("--name", default="original_heroes_40s.mp4")
    a = p.parse_args()
    main(a.run, a.leg, a.name)
