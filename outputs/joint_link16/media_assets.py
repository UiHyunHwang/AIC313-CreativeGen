"""Decode the recorded sampling states of one board into images for the figure and the video.

Reads <run>/record_board_J (written by ``generate.py --record-board J``) and writes
<run>/media/: per-update images of one example tile and of the link tile, the whole-board
clean predictions, and meta.json. Every image is a recorded sampler state:
  x_t  noisy latent before an update, shown with a linear latent-to-RGB map fitted on the
       finished board (a VAE cannot decode noisy latents meaningfully)
  eps  the noise SDXL predicted, eps = (x_t - sqrt(a) x0) / sqrt(1 - a), shown the same way
  x0   the predicted clean latent (Tweedie estimate), VAE-decoded at full resolution
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from safetensors.torch import load_file

from sdxl.hero_cycle import Tail
from sdxl.run_sdxl_mosaic import _configure_determinism, _load_pipeline
from outputs.joint_link16 import recipe as R
from outputs.joint_link16.visualize import fit_rgb_map

NOISE_TS = [0, 50, 100, 200, 300, 400, 500, 600, 700, 800, 836]


def to_img(x):
    return Image.fromarray(((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())


@torch.inference_mode()
def main(run, board, cell):
    _configure_determinism(True)
    out = run / "media"
    out.mkdir(exist_ok=True)
    rec = run / f"record_board_{board}"
    gen = R.read_json(run / "generation.json")
    slot = gen["boards"][board]["slot"]
    pipe = _load_pipeline(R.config(), True)
    pipe.maybe_free_model_hooks(); pipe.remove_all_hooks()
    pipe.unet = None; pipe.text_encoder = None; pipe.text_encoder_2 = None
    vae = pipe.vae.to("cuda")
    tail = Tail(pipe.scheduler, R.STEPS)
    times = [int(t) for t in tail.times.cpu()]
    acp = pipe.scheduler.alphas_cumprod

    def decode(z, pool=1):
        z = z.cuda().float()
        z = F.avg_pool2d(z, pool) if pool > 1 else z
        return to_img(vae.decode(z / vae.config.scaling_factor, return_dict=False)[0][0])

    final_file = load_file(str(run / gen["boards"][board]["file"]))
    final = {i: final_file["link"] if i == slot else final_file[f"tile_{i:03d}"] for i in range(256)}
    hero = R.HEROES[board]
    coef = fit_rgb_map(final, Image.open(run / f"{hero}_4096.jpg").convert("RGB")).cpu()

    def linear(z):
        rgb = torch.einsum("chw,cd->dhw", z[0].float().cpu(), coef[:4]) + coef[4][:, None, None]
        return Image.fromarray((rgb.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()).resize((512, 512), Image.Resampling.NEAREST)

    start = load_file(str(rec / "start.safetensors"))
    updates = [load_file(str(rec / f"update_{k:02d}.safetensors")) for k in range(1, R.STEPS + 1)]
    for name, i in (("tile", cell), ("link", slot)):
        base, eps0 = start[f"base_{i:03d}"], start[f"eps_{i:03d}"]
        decode(base).save(out / f"{name}_start_x0.png")
        linear(base).save(out / f"{name}_start_x0_linear.png")
        for t in NOISE_TS:
            a = float(acp[t]) if t else 1.0
            linear(a ** .5 * base.float() + (1 - a) ** .5 * eps0.float()).save(out / f"{name}_noise_{t:03d}.png")
        for k, u in enumerate(updates, start=1):
            t = times[k - 1]
            a = float(acp[t])
            z, x0 = u[f"z_{i:03d}"].float(), u[f"x0_{i:03d}"].float()
            linear(z).save(out / f"{name}_u{k:02d}_xt.png")
            eps = (z - a ** .5 * x0) / (1 - a) ** .5
            e = eps[0].cpu()
            e = (e - e.mean()) / (e.std() + 1e-6)
            Image.fromarray(((e[:3].permute(1, 2, 0) * 0.22 + 0.5).clamp(0, 1) * 255).byte().numpy()).resize(
                (512, 512), Image.Resampling.NEAREST).save(out / f"{name}_u{k:02d}_eps.png")
            decode(x0).save(out / f"{name}_u{k:02d}_x0.png")
            if name == "link" and "synced_link_x0" in u:
                decode(u["synced_link_x0"]).save(out / f"link_u{k:02d}_x0_synced.png")
        decode(final[i]).save(out / f"{name}_final.png")
        print("decoded", name, i, flush=True)

    # Whole-board clean predictions after every update (2x pooled decode, 64 px per cell).
    for k, u in enumerate(updates + [None], start=1):
        board_im = Image.new("RGB", (1024, 1024))
        for i in range(256):
            z = final[i] if u is None else (u["synced_link_x0"] if i == slot and "synced_link_x0" in u else u[f"x0_{i:03d}"])
            board_im.paste(decode(z, 2).resize((64, 64), Image.Resampling.LANCZOS), (i % 16 * 64, i // 16 * 64))
        board_im.save(out / (f"board_u{k:02d}_x0.png" if u is not None else "board_final.png"))
        print("board", k, flush=True)
    noisy = Image.new("RGB", (1024, 1024))
    for i in range(256):
        a = float(acp[836])
        z = a ** .5 * start[f"base_{i:03d}"].float() + (1 - a) ** .5 * start[f"eps_{i:03d}"].float()
        noisy.paste(linear(z).resize((64, 64), Image.Resampling.BOX), (i % 16 * 64, i // 16 * 64))
    noisy.save(out / "board_start_noisy.png")
    start_board = Image.new("RGB", (1024, 1024))
    for i in range(256):
        start_board.paste(decode(start[f"base_{i:03d}"], 2).resize((64, 64), Image.Resampling.LANCZOS), (i % 16 * 64, i // 16 * 64))
    start_board.save(out / "board_start_x0.png")
    R.write_json(out / "meta.json", dict(board=board, hero=hero, tile_hero=R.HEROES[board - 1], cell=cell, slot=slot,
                                         times=times, noise_ts=NOISE_TS,
                                         sqrt_alpha={str(t): float(acp[t]) ** .5 for t in set(times + NOISE_TS)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--board", type=int, default=4)
    p.add_argument("--cell", type=int, default=88)
    a = p.parse_args()
    main(a.run, a.board, a.cell)
