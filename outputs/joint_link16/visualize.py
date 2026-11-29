"""Film the sampling of one board: whole-target noising, then per-tile denoising.

Reads the states recorded by ``generate.py --record-board J`` and writes an MP4 with
three panels per frame:
  A  x_t, the noisy latent canvas of the whole board (linear latent-to-RGB preview)
  B  x0, the clean prediction of every tile, decoded by the SDXL VAE
  C  a 3 x 3 cell close-up of B (or of A while noise is being added) around the link cell
Every panel shows recorded sampler states. Between two recorded updates the frames
cross-fade, which the caption marks.
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file

from sdxl.hero_cycle import Tail
from sdxl.run_sdxl_mosaic import _configure_determinism, _load_pipeline
from outputs.joint_link16 import recipe as R

W, H, FPS = 1920, 1080, 30
PANEL, TOP = 600, 190
XS = (40, 660, 1280)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG, FG, DIM, ACCENT = (17, 17, 20), (235, 235, 235), (150, 150, 155), (255, 196, 60)


def font(size, bold=False):
    path = BOLD if bold and os.path.exists(BOLD) else FONT
    return ImageFont.truetype(path, size)


class Board:
    """Latent tiles of one board -> board images."""
    def __init__(self, pipe, rgb_map, slot):
        self.vae, self.map, self.slot = pipe.vae, rgb_map, slot

    def canvas(self, tiles):
        z = torch.zeros(4, 2048, 2048, device="cuda")
        for i, t in tiles.items():
            r, c = divmod(i, R.GRID)
            z[:, r * 128:(r + 1) * 128, c * 128:(c + 1) * 128] = t[0].float()
        return z

    def linear(self, tiles, side=PANEL):
        """Linear latent-to-RGB preview of the whole canvas (shows noise faithfully)."""
        z = self.canvas(tiles)
        rgb = torch.einsum("chw,cd->dhw", z, self.map[:4]) + self.map[4][:, None, None]
        im = Image.fromarray((rgb.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy())
        return im, im.resize((side, side), Image.Resampling.LANCZOS)

    @torch.no_grad()
    def decode(self, tiles, side=512):
        """VAE-decode every tile from a 2x pooled latent; return {index: side px image}."""
        out, keys = {}, sorted(tiles)
        for s in range(0, len(keys), 4):
            batch = torch.cat([tiles[i] for i in keys[s:s + 4]]).cuda().float()
            batch = F.avg_pool2d(batch, 2)
            images = self.vae.decode(batch / self.vae.config.scaling_factor, return_dict=False)[0]
            images = ((images.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            for k, i in enumerate(keys[s:s + 4]):
                out[i] = Image.fromarray(images[k]).resize((side, side), Image.Resampling.LANCZOS)
        return out


def mosaic(images, side=PANEL):
    board = Image.new("RGB", (1024, 1024))
    for i, im in images.items():
        board.paste(im.resize((64, 64), Image.Resampling.LANCZOS), (i % 16 * 64, i // 16 * 64))
    return board.resize((side, side), Image.Resampling.LANCZOS)


def zoom_cells(slot):
    r, c = divmod(slot, 16)
    r0, c0 = min(max(r - 1, 0), 13), min(max(c - 1, 0), 13)
    return r0, c0, [(r0 + a) * 16 + c0 + b for a in range(3) for b in range(3)]


def close_up(images, slot):
    _, _, cells = zoom_cells(slot)
    im = Image.new("RGB", (PANEL, PANEL))
    for k, i in enumerate(cells):
        im.paste(images[i].resize((200, 200), Image.Resampling.LANCZOS), (k % 3 * 200, k // 3 * 200))
    return im


def close_up_linear(full, slot):
    r0, c0, _ = zoom_cells(slot)
    return full.crop((c0 * 128, r0 * 128, (c0 + 3) * 128, (r0 + 3) * 128)).resize((PANEL, PANEL), Image.Resampling.NEAREST)


def fit_rgb_map(latents, image):
    """Least-squares affine map from SDXL latents to RGB, fitted on the finished board."""
    xs, ys = [], []
    for i in range(256):
        r, c = divmod(i, 16)
        tile = image.crop((c * 256, r * 256, (c + 1) * 256, (r + 1) * 256)).resize((128, 128), Image.Resampling.BOX)
        ys.append(np.asarray(tile, dtype=np.float32)[::4, ::4].reshape(-1, 3) / 255)
        xs.append(latents[i][0].float().permute(1, 2, 0)[::4, ::4].reshape(-1, 4).numpy())
    x, y = np.concatenate(xs), np.concatenate(ys)
    coef, *_ = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)
    return torch.tensor(coef, dtype=torch.float32, device="cuda")


def frame(state, title, subtitle, captions, tline, notes=(), highlight=True):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((40, 26), title, font=font(40, True), fill=FG)
    d.text((40, 84), subtitle, font=font(25), fill=DIM)
    for x, panel, cap in zip(XS, state, captions):
        if panel is not None:
            im.paste(panel, (x, TOP))
            d.rectangle((x - 1, TOP - 1, x + PANEL, TOP + PANEL), outline=(60, 60, 66))
        d.text((x, TOP - 36), cap, font=font(22, True), fill=FG)
    if highlight and state[1] is not None:
        r0, c0, _ = zoom_cells(state_slot[0])
        s = PANEL / 16
        d.rectangle((XS[1] + c0 * s, TOP + r0 * s, XS[1] + (c0 + 3) * s, TOP + (r0 + 3) * s), outline=ACCENT, width=3)
        r, c = divmod(state_slot[0], 16)
        if state[2] is not None:
            d.rectangle((XS[2] + (c - c0) * 200, TOP + (r - r0) * 200, XS[2] + (c - c0 + 1) * 200, TOP + (r - r0 + 1) * 200),
                        outline=ACCENT, width=3)
    timeline(d, *tline)
    for k, line in enumerate(notes):
        d.text((40, 960 + 30 * k), line, font=font(21), fill=DIM)
    return im


state_slot = [0]
TIMES = None


def timeline(d, t, phase, sync=None):
    x0, x1, y = 40, 1880, 880
    d.text((x0, y - 50), "diffusion time t", font=font(20), fill=DIM)
    d.line((x0, y, x1, y), fill=(90, 90, 96), width=3)
    pos = lambda v: x0 + (x1 - x0) * (1 - v / 1000)
    d.text((x0 - 6, y + 12), "1000", font=font(18), fill=DIM)
    d.text((x1 - 10, y + 12), "0", font=font(18), fill=DIM)
    for k, tk in enumerate(TIMES):
        tk = int(tk)
        colour = ACCENT if phase == "denoise" and k in R.LATE else (200, 200, 205)
        d.ellipse((pos(tk) - 5, y - 5, pos(tk) + 5, y + 5), fill=colour)
    d.text((pos(836) - 20, y + 12), "836", font=font(18), fill=DIM)
    if t is not None:
        d.polygon([(pos(t), y - 12), (pos(t) - 10, y - 30), (pos(t) + 10, y - 30)], fill=ACCENT)
        d.text((pos(t) - 30, y - 62), f"t = {int(t)}", font=font(20, True), fill=ACCENT)
    if phase == "denoise":
        d.text((700, y + 12), "dots: the 12 DDIM updates (yellow = target-colour guidance on)", font=font(20), fill=DIM)
    if sync:
        d.text((1300, y - 50), sync, font=font(20), fill=DIM)


def blend(a, b, w):
    return [None if p is None else (p if w == 0 else Image.blend(p, q, w)) for p, q in zip(a, b)]


@torch.inference_mode()
def main(out, board, video):
    global TIMES
    _configure_determinism(True)
    gen = R.read_json(out / "generation.json")
    slot = gen["boards"][board]["slot"]
    state_slot[0] = slot
    rec = out / f"record_board_{board}"
    hero, tile_hero = R.HEROES[board], R.HEROES[board - 1]
    pipe = _load_pipeline(R.config(), True)
    pipe.maybe_free_model_hooks(); pipe.remove_all_hooks()
    pipe.unet = None; pipe.text_encoder = None; pipe.text_encoder_2 = None
    pipe.vae.to("cuda")
    tail = Tail(pipe.scheduler, R.STEPS)
    TIMES = tail.times.cpu().tolist()
    acp = pipe.scheduler.alphas_cumprod

    final_file = load_file(str(out / gen["boards"][board]["file"]))
    final = {i: final_file["link"] if i == slot else final_file[f"tile_{i:03d}"] for i in range(256)}
    still = out / f"{hero}_4096.jpg"
    finished = Image.open(still if still.exists() else R.ROOT / "run" / still.name).convert("RGB")
    rgb_map = fit_rgb_map(final, finished)
    B = Board(pipe, rgb_map, slot)
    target = R.open_rgb(out / "targets" / f"{hero}.png")

    start = load_file(str(rec / "start.safetensors"))
    base = {i: start[f"base_{i:03d}"] for i in range(256)}
    eps = {i: start[f"eps_{i:03d}"] for i in range(256)}
    updates = [load_file(str(rec / f"update_{k:02d}.safetensors")) for k in range(1, R.STEPS + 1)]

    ffmpeg = os.environ.get("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg")
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)
    emit = lambda im, n=1: [proc.stdin.write(im.tobytes()) for _ in range(n)]
    name, tname = hero.replace("_", " ").title(), tile_hero.replace("_", " ").title()
    r_link, c_link = divmod(slot, 16)

    # 1. Target portrait.
    tgt = target.resize((PANEL, PANEL), Image.Resampling.LANCZOS)
    emit(frame([tgt, None, None], f"1 · {name} target portrait",
               f"SDXL text-to-image, seed {R.TARGETS[hero]['seed']}, 1024 px. This picture is what the mosaic must look like from afar.",
               ("target image", "", ""), (None, "intro"), notes=[R.TARGETS[hero]["prompt"][:150] + "…"], highlight=False), 3 * FPS)

    # 2. Tiled latent canvas and per-tile starting points.
    base_lin_full, base_lin = B.linear(base)
    base_dec = B.decode(base)
    s2 = [base_lin, mosaic(base_dec), close_up(base_dec, slot)]
    caps2 = ("x_0: latent canvas, 16×16 tiles", "decoded start of every tile", "3×3 cells around the link")
    notes2 = ["The 128² target latent is upscaled bicubically to 2048², cut into 256 tiles of 128² (1024 px each),",
              "and each tile keeps only a low-pass of its crop (bright contours kept). The link cell starts from the whole",
              f"{tname} target latent instead (row {r_link + 1}, column {c_link + 1}, yellow box)."]
    emit(frame(s2, "2 · Upscale the target latent and cut it into 256 tiles",
               "Each tile is its own 1024 px SDXL canvas; only its colour layout comes from the target.", caps2,
               (0, "intro"), notes2), int(3.5 * FPS))

    # 3. Forward noising of the whole canvas to t = 836.
    n = 75
    for f in range(1, n + 1):
        s = int(round(836 * (f / n) ** 1.5))
        a = float(acp[s])
        zs = {i: (a ** .5 * base[i].float() + (1 - a) ** .5 * eps[i].float()) for i in range(256)}
        full, lin = B.linear(zs)
        state = [lin, s2[1], close_up_linear(full, slot)]
        emit(frame(state, "3 · Add noise to the whole canvas (forward diffusion)",
                   f"x_t = √ᾱ_t · x_0 + √(1−ᾱ_t) · ε      √ᾱ_t = {a ** .5:.3f}   (one seeded ε per tile)",
                   ("x_t: noisy latent canvas", "signal being buried (x_0)", "close-up of x_t"), (s, "noise"),
                   [f"Noise goes to t = 836 of 1000 (strength 0.84): enough to erase {name}'s details inside each tile,",
                    "while a faint trace of the colour layout survives to steer the tiles."]))
    emit(frame(state, "3 · Add noise to the whole canvas (forward diffusion)", "t = 836 reached: sampling starts here.",
               ("x_t: noisy latent canvas", "signal being buried (x_0)", "close-up of x_t"), (836, "noise")), FPS)

    # 4. Per-tile denoising, 12 DDIM updates.
    prompts = {}
    for i in zoom_cells(slot)[2]:
        if i != slot:
            prompts[i] = R.tile_spec(tile_hero, i, R.cell(target, i))[1]
    example = [p for p in prompts.values()][:2]
    states = []
    for k, u in enumerate(updates, start=1):
        x0 = {i: u[f"x0_{i:03d}"] for i in range(256)}
        if "synced_link_x0" in u:
            x0[slot] = u["synced_link_x0"]
        zt = {i: u[f"z_{i:03d}"] for i in range(256)}
        full, lin = B.linear(zt)
        dec = B.decode(x0)
        states.append((k, [lin, mosaic(dec), close_up(dec, slot)]))
        print("prepared update", k, flush=True)
    full_final, lin_final = B.linear(final)
    dec_final = B.decode(final)
    end_state = [lin_final, mosaic(dec_final), close_up(dec_final, slot)]
    caps4 = ("x_t: canvas before this update", "x̂0: predicted clean tiles", "close-up of x̂0 (link cell in yellow)")
    for idx, (k, st) in enumerate(states):
        t = TIMES[k - 1]
        cfg = R.CFG_EARLY if k - 1 < R.CFG_SWITCH else R.CFG_LATE
        guide = f"target guidance {R.LATE[k - 1]:.2f}" if (k - 1) in R.LATE else "no target guidance"
        sync = f"link sync: low {R.SYNC_LOW[k - 1]:.2f}, detail {R.SYNC_FULL[k - 1]:.2f}"
        sub = f"update {k}/12 · CFG {cfg} · {guide} · each of the 256 tiles is denoised on its own with a {tname} prompt"
        notes = [f"e.g. \"{example[0]}\"", f"e.g. \"{example[1]}\"",
                 f"Link cell: synchronised every update with the decoded preview of the whole {tname} board."]
        title = f"4 · Denoise every tile as a {tname} picture"
        emit(frame(st, title, sub, caps4, (t, "denoise", sync), notes), int(1.1 * FPS))
        nxt = states[idx + 1][1] if idx + 1 < len(states) else end_state
        for f in range(1, 13):
            emit(frame(blend(st, nxt, f / 13), title, sub + "  (cross-fade to next update)", caps4,
                       (t - (t - (TIMES[k] if k < len(TIMES) else 0)) * f / 13, "denoise", sync), notes))

    # 5. Result.
    emit(frame(end_state, f"5 · {name}, made of {tname}s",
               f"Final latents decoded. From afar the tiles add up to {name}; up close each one is a separate {tname} image.",
               ("final x (latent preview)", "final board", "close-up"), (0, "done"),
               [f"The yellow cell is the link: a jointly sampled picture of the entire {tname} board,",
                f"through which the camera passes from the {tname} board to the {name} board."]), 4 * FPS)
    proc.stdin.close()
    assert proc.wait() == 0
    print("wrote", video, R.digest(video), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--board", type=int, default=4)
    parser.add_argument("--video", type=Path, default=Path(__file__).resolve().parent / "thor_from_hulk_denoising.mp4")
    args = parser.parse_args()
    main(args.out, args.board, args.video)
