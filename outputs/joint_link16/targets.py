"""Stage 1: rebuild the five target portraits from prompt and seed, and record selection history."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from sdxl.run_sdxl_mosaic import _configure_determinism, _decode_latent, _load_pipeline
from outputs.joint_link16.recipe import HEROES, TARGETS, config, digest, write_json


@torch.inference_mode()
def main(out):
    out.mkdir(parents=True, exist_ok=True)
    folder = out / "targets"
    folder.mkdir(exist_ok=True)
    _configure_determinism(True)
    cfg = config()
    pipe = None
    rows = []
    for hero in HEROES:
        spec = TARGETS[hero]
        png, latent = folder / f"{hero}.png", folder / f"{hero}.safetensors"
        if not (png.exists() and latent.exists() and digest(latent) == spec["expected_latent_sha256"]):
            if pipe is None:
                pipe = _load_pipeline(cfg, True)
            z = pipe(prompt=spec["prompt"], negative_prompt=spec["negative"], width=1024, height=1024,
                     num_inference_steps=spec["steps"], guidance_scale=5., eta=0.,
                     generator=torch.Generator().manual_seed(spec["seed"]), output_type="latent").images
            _decode_latent(pipe, z, "cpu-tiles").save(png)
            save_file({"latents": z.cpu().contiguous()}, str(latent))
        sha = digest(latent)
        rows.append(dict(hero=hero, seed=spec["seed"], steps=spec["steps"], guidance_scale=5.0, prompt=spec["prompt"],
                         negative_prompt=spec["negative"], png=str(png.relative_to(out)), png_sha256=digest(png),
                         latent_sha256=sha, matches_recorded_latent=sha == spec["expected_latent_sha256"],
                         selection=spec["history"]))
        print(hero, "bit-exact" if rows[-1]["matches_recorded_latent"] else "DIFFERS from recorded latent", flush=True)
    write_json(out / "targets.json", dict(model=cfg.model_id, revision=cfg.revision, targets=rows,
                                          target_samples_drawn=sum(r["selection"]["candidates"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
