"""Small test of the rainbow flare artefacts of the tile sampler.

Re-samples a fixed set of ordinary tiles of a run with sampler variants and measures,
on the decoded 1,024 px tiles:
  neon   fraction of pixels that are saturated and bright (HSV s > .5, v > .5) with a
         green or violet/magenta hue (70-170 or 260-330 degrees), colours absent from the
         Spider-Man/Thor and Captain/Iron palettes used here, i.e. the flares
  hot    fraction of pixels with s > .85 and v > .6 (any hue)
  mae1   |mean tile colour - mean target cell colour| (8-bit RGB): the far-view colour
  mae4   the same on a 4 x 4 reduction of tile and cell
"baseline" is the sampler before the fix (the raw upscaled latent kept in bright areas).
"nomask_bright" is the fix used by generate.py; it must reproduce the run's tiles
exactly (checked in round 2).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from sdxl.hero_cycle import Tail
from sdxl.run_sdxl_mosaic import _configure_determinism, _load_pipeline
from outputs.joint_link16 import recipe as R
from outputs.joint_link16.generate import encode_condition

ROUNDS = {
    # Round 1: CFG, guidance strength and the bright-area mask.
    1: {"baseline": dict(), "cfg_low": dict(cfg=(5.0, 4.0)), "late_half": dict(late=.5),
        "mask_gain1": dict(mask_gain=1.0), "rescale": dict(rescale=.7), "no_mask": dict(no_mask=True)},
    # Round 2: where the mask matters (start latent or guidance), and keeping brightness without it.
    2: {"baseline": dict(), "no_mask": dict(no_mask=True),
        "start_nomask": dict(start_mask=False), "guide_nomask": dict(guide_mask=False),
        "nomask_bright": dict(no_mask=True, bright_gain=1.0)},
}
BOARDS = (0, 2)          # Spider-Man (Thor tiles), Captain America (Iron Man tiles)
BRIGHT, RANDOM = 16, 16  # cells per board: brightest target cells + fixed random cells


def cells(image, slot):
    lum = [float(R.signature(R.cell(image, i), 1)[0, 0] @ [.2126, .7152, .0722]) for i in range(256)]
    order = [i for i in np.argsort(lum)[::-1] if i != slot]
    rest = [i for i in np.random.default_rng(0).permutation(256) if i != slot and i not in order[:BRIGHT]]
    return sorted(int(i) for i in order[:BRIGHT]), sorted(int(i) for i in rest[:RANDOM])


def sample(pipe, tail, cond, clean, mask, seed, cfg=(R.CFG_EARLY, R.CFG_LATE), late=1., mask_gain=1.5,
           rescale=0., no_mask=False, start_mask=True, guide_mask=True, bright_gain=0.):
    bright = mask
    if no_mask:
        start_mask = guide_mask = False
    zero = torch.zeros_like(mask)
    base = torch.lerp(R.lowpass(clean, 2), clean.float(), mask if start_mask else zero)
    eps0 = torch.randn(clean.shape, dtype=clean.dtype, generator=torch.Generator().manual_seed(seed)).cuda()
    z = pipe.scheduler.add_noise(base.to(clean.dtype), eps0, tail.times[:1])
    for k, t in enumerate(tail.times):
        _, previous = tail.alphas[int(t)]
        scale = cfg[0] if k < R.CFG_SWITCH else cfg[1]
        u, v = pipe.unet(torch.cat([z, z]), t, **cond, return_dict=False)[0].chunk(2)
        eps = u + scale * (v - u)
        if rescale:   # guidance rescale (Lin et al., 2024) on the noise prediction
            eps = rescale * eps * (v.std() / eps.std()) + (1 - rescale) * eps
        z_next, x0 = tail.step(eps, t, z)
        if k in R.LATE:
            delta = clean.float() - x0.float()
            shift = torch.lerp(R.lowpass(delta, 4), mask_gain * R.lowpass(delta, 16), mask if guide_mask else zero)
            if bright_gain:   # stronger coarse (4 x 4) pull in bright areas instead of the fine 16 x 16 pull
                shift = shift * (1 + bright_gain * bright)
            z_next = (z_next.float() + float(previous) ** .5 * late * R.LATE[k] * shift).to(z.dtype)
        z = z_next
    return z


def measure(img, ref):
    a = np.asarray(img, dtype=np.float32) / 255
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255
    h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    off = ((h > 70) & (h < 170)) | ((h > 260) & (h < 330))
    t = np.asarray(ref, dtype=np.float32) / 255
    small = lambda x, n: np.asarray(Image.fromarray((x * 255).astype(np.uint8)).resize((n, n), R.BOX), np.float32)
    return dict(neon=float(((s > .5) & (v > .5) & off).mean()), hot=float(((s > .85) & (v > .6)).mean()),
                mae1=float(np.abs(a.mean((0, 1)) - t.mean((0, 1))).mean() * 255),
                mae4=float(np.abs(small(a, 4) - small(t, 4)).mean()))


@torch.inference_mode()
def main(run, out, rnd):
    VARIANTS = ROUNDS[rnd]
    _configure_determinism(True)
    out.mkdir(parents=True, exist_ok=True)
    targets = R.read_json(run / "targets.json")["targets"]
    gen = R.read_json(run / "generation.json")
    assert gen["tile_rule"] == "single" and gen["bright_rule"] == "coarse"
    pipe = _load_pipeline(R.config(), True)
    pipe.maybe_free_model_hooks(); pipe.remove_all_hooks()
    pipe.text_encoder.to("cuda"); pipe.text_encoder_2.to("cuda")
    conds = {j: encode_condition(pipe, R.TILE_PROMPT[R.HEROES[j - 1]], R.TILE_NEGATIVE) for j in BOARDS}
    pipe.text_encoder.to("cpu"); pipe.text_encoder_2.to("cpu"); pipe.unet.to("cuda"); pipe.vae.to("cuda")
    tail = Tail(pipe.scheduler, R.STEPS)
    rows, began = [], time.time()
    for j in BOARDS:
        image = R.open_rgb(run / targets[j]["png"])
        latent = load_file(str((run / targets[j]["png"]).with_suffix(".safetensors")))["latents"].cuda().float()
        canvas = torch.nn.functional.interpolate(latent, size=(2048, 2048), mode="bicubic", align_corners=False).half()
        board = load_file(str(run / gen["boards"][j]["file"]))
        bright, rand = cells(image, gen["boards"][j]["slot"])
        for i in bright + rand:
            r, c = divmod(i, R.GRID)
            clean = canvas[..., r * 128:(r + 1) * 128, c * 128:(c + 1) * 128].contiguous()
            ref = R.cell(image, i)
            mask = R.weight(ref).cuda()
            for name, kw in VARIANTS.items():
                z = sample(pipe, tail, conds[j], clean, mask, R.TILE_SEED + 1000 * j + i, **kw)
                if name == "nomask_bright":
                    assert torch.equal(z.cpu(), board[f"tile_{i:03d}"]), ("fix differs from run", j, i)
                x = pipe.vae.decode(z.float() / pipe.vae.config.scaling_factor, return_dict=False)[0]
                img = Image.fromarray(((x[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())
                img.resize((256, 256), Image.Resampling.LANCZOS).save(out / f"b{j}_c{i:03d}_{name}.jpg", quality=90)
                rows.append(dict(board=j, cell=i, group="bright" if i in bright else "random", variant=name,
                                 **measure(img, ref)))
            print(f"board {j} cell {i} done, {time.time() - began:.0f}s", flush=True)
    summary = {}
    for name in VARIANTS:
        for group in ("bright", "random", "all"):
            sel = [x for x in rows if x["variant"] == name and (group == "all" or x["group"] == group)]
            summary[f"{name}/{group}"] = {m: float(np.mean([x[m] for x in sel])) for m in ("neon", "hot", "mae1", "mae4")}
    R.write_json(out / "flare_test.json", dict(run=run.name, boards=list(BOARDS), round=rnd, variants=VARIANTS,
                                               summary=summary, rows=rows))
    for k, v in summary.items():
        print(k, {m: round(x, 4) for m, x in v.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--round", type=int, default=1)
    a = p.parse_args()
    main(a.run, a.out, a.round)
