"""Replace one target of an existing run with a prompt variant from recipe.TARGET_VARIANTS.

The other four targets (files and targets.json rows) are copied unchanged from the
source run. The new target is drawn with the same sampler as select_targets.py
(SDXL base, 1,024 px, CFG 5, eta 0). No selection: one draw at the variant's seed.
"""
import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from sdxl.run_sdxl_mosaic import _configure_determinism, _decode_latent, _load_pipeline
from outputs.joint_link16 import recipe as R


@torch.inference_mode()
def main(src, out, variant):
    _configure_determinism(True)
    spec = R.TARGET_VARIANTS[variant]
    hero = spec["hero"]
    data = R.read_json(src / "targets.json")
    (out / "targets").mkdir(parents=True, exist_ok=True)
    for row in data["targets"]:
        if row["hero"] != hero:
            for suffix in (".png", ".safetensors"):
                shutil.copyfile((src / row["png"]).with_suffix(suffix), (out / row["png"]).with_suffix(suffix))
    pipe = _load_pipeline(R.config(), True)
    z = pipe(prompt=spec["prompt"], negative_prompt=spec["negative"], width=1024, height=1024,
             num_inference_steps=spec["steps"], guidance_scale=5., eta=0.,
             generator=torch.Generator().manual_seed(spec["seed"]), output_type="latent").images
    png = out / "targets" / f"{hero}.png"
    _decode_latent(pipe, z, "cpu-tiles").save(png)
    save_file({"latents": z.cpu().contiguous()}, str(png.with_suffix(".safetensors")))
    for row in data["targets"]:
        if row["hero"] == hero:
            row.update(seed=spec["seed"], steps=spec["steps"], prompt=spec["prompt"], negative_prompt=spec["negative"],
                       png_sha256=R.digest(png), latent_sha256=R.digest(png.with_suffix(".safetensors")),
                       selection=dict(rule=f"prompt variant '{variant}' of the {src.name} target, same seed",
                                      history=spec.get("history", "one draw, no selection")))
    data.update(mode=f"{data.get('mode', '')}; {hero} replaced by variant {variant}", source_run=src.name,
                target_samples_drawn=data.get("target_samples_drawn", 0) + spec.get("draws", 1))
    R.write_json(out / "targets.json", data)
    print("replaced", hero, R.digest(png.with_suffix(".safetensors")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--variant", default="spider_man_scene")
    a = parser.parse_args()
    main(a.src, a.out, a.variant)
