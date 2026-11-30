"""Stage 1 (new-target variant): draw pre-registered candidate seeds and choose the five targets jointly.

Prompts, negatives and sampler settings are the ones in recipe.TARGETS. Only the
seeds change. Each hero gets CANDIDATES seeds fixed in advance
(CANDIDATE_SEED + 1000*j + n). Every combination of one candidate per hero is scored:

  total = sum over the 5 links of the best link cost (recipe.link_costs, parent <- child)
        + READ_WEIGHT * sum over the 5 heroes of (1 - p_correct)

p_correct is CLIP's probability (five hero labels) that the target, reduced to its
16 x 16 cell colours, shows the intended hero: how readable the portrait is as a
mosaic. CLIP is a non-generative scorer. The lowest total is kept, with no manual step.
"""
import argparse
from itertools import product
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import save_file
from transformers import CLIPModel, CLIPProcessor

from sdxl.run_sdxl_mosaic import _configure_determinism, _decode_latent, _load_pipeline
from outputs.joint_link16 import recipe as R

CANDIDATES = 6
CANDIDATE_SEED = 9700000
READ_WEIGHT = 0.05
CLIP_ID, CLIP_REVISION = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
LABELS = {"spider_man": "Spider-Man", "iron_man": "Iron Man", "captain_america": "Captain America",
          "hulk": "the Hulk", "thor": "Thor"}


def seeds(j):
    return [CANDIDATE_SEED + 1000 * j + n for n in range(CANDIDATES)]


@torch.inference_mode()
def draw(out):
    folder = out / "candidates"
    folder.mkdir(parents=True, exist_ok=True)
    pipe, rows = None, {}
    for j, hero in enumerate(R.HEROES):
        spec, rows[hero] = R.TARGETS[hero], []
        for seed in seeds(j):
            png = folder / f"{hero}_{seed}.png"
            latent = png.with_suffix(".safetensors")
            if not (png.exists() and latent.exists()):
                if pipe is None:
                    pipe = _load_pipeline(R.config(), True)
                z = pipe(prompt=spec["prompt"], negative_prompt=spec["negative"], width=1024, height=1024,
                         num_inference_steps=spec["steps"], guidance_scale=5., eta=0.,
                         generator=torch.Generator().manual_seed(seed), output_type="latent").images
                _decode_latent(pipe, z, "cpu-tiles").save(png)
                save_file({"latents": z.cpu().contiguous()}, str(latent))
            rows[hero].append(dict(seed=seed, png=png, latent=latent))
            print("candidate", hero, seed, flush=True)
    del pipe
    torch.cuda.empty_cache()
    return rows


@torch.inference_mode()
def readability(rows):
    model = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REVISION, local_files_only=True).cuda().eval()
    proc = CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REVISION, local_files_only=True)
    texts = [f"a portrait of {LABELS[h]}" for h in R.HEROES]
    for j, hero in enumerate(R.HEROES):
        for row in rows[hero]:
            im = R.open_rgb(row["png"])
            layout = im.resize((R.GRID, R.GRID), R.BOX).resize((224, 224), Image.Resampling.NEAREST)
            inputs = proc(text=texts, images=[layout, im.resize((224, 224), R.BOX)], return_tensors="pt", padding=True)
            logits = model(**{k: v.cuda() for k, v in inputs.items()}).logits_per_image.softmax(-1).cpu().numpy()
            row["p_layout"], row["p_full"] = float(logits[0, j]), float(logits[1, j])
            print("clip", hero, row["seed"], round(row["p_layout"], 3), flush=True)
    del model
    torch.cuda.empty_cache()


def main(out):
    _configure_determinism(True)
    rows = draw(out)
    readability(rows)
    images = {h: [R.open_rgb(r["png"]) for r in rows[h]] for h in R.HEROES}
    # links[j][a][b]: parent hero j candidate a, child hero j-1 candidate b.
    links = np.zeros((5, CANDIDATES, CANDIDATES))
    for j in range(5):
        for a, b in product(range(CANDIDATES), repeat=2):
            links[j, a, b] = min(r["score"] for r in R.link_costs(images[R.HEROES[j]][a], images[R.HEROES[j - 1]][b]))
    unread = np.array([[1 - r["p_layout"] for r in rows[h]] for h in R.HEROES])
    combos = []
    for pick in product(range(CANDIDATES), repeat=5):
        link = sum(links[j, pick[j], pick[j - 1]] for j in range(5))
        read = float(sum(unread[j, pick[j]] for j in range(5)))
        combos.append((link + READ_WEIGHT * read, link, read, pick))
    combos.sort()
    total, link, read, best = combos[0]
    print("best", best, total, flush=True)

    folder = out / "targets"
    folder.mkdir(exist_ok=True)
    cfg, chosen = R.config(), []
    for j, hero in enumerate(R.HEROES):
        row, spec = rows[hero][best[j]], R.TARGETS[hero]
        shutil.copyfile(row["png"], folder / f"{hero}.png")
        shutil.copyfile(row["latent"], folder / f"{hero}.safetensors")
        chosen.append(dict(hero=hero, seed=row["seed"], steps=spec["steps"], guidance_scale=5.0, prompt=spec["prompt"],
                           negative_prompt=spec["negative"], png=f"targets/{hero}.png",
                           png_sha256=R.digest(folder / f"{hero}.png"),
                           latent_sha256=R.digest(folder / f"{hero}.safetensors"),
                           selection=dict(candidates=CANDIDATES, seeds=seeds(j),
                                          rule="joint minimum over all 6^5 combinations of link cost + "
                                               f"{READ_WEIGHT} x (1 - CLIP readability); no manual step")))
    candidates = {h: [dict(seed=r["seed"], file=str(r["png"].relative_to(out)), latent_sha256=R.digest(r["latent"]),
                           clip_layout=r["p_layout"], clip_full=r["p_full"]) for r in rows[h]] for h in R.HEROES}
    R.write_json(out / "targets.json", dict(
        model=cfg.model_id, revision=cfg.revision, mode="joint seed selection", targets=chosen,
        target_samples_drawn=5 * CANDIDATES,
        selection=dict(read_weight=READ_WEIGHT, clip=dict(model=CLIP_ID, revision=CLIP_REVISION,
                                                         labels=[f"a portrait of {LABELS[h]}" for h in R.HEROES]),
                       best=dict(pick=list(best), total=total, link=link, unreadability=read),
                       runner_up=[dict(pick=list(c[3]), total=c[0]) for c in combos[1:6]],
                       link_matrix=links.tolist(), candidates=candidates)))

    # Contact sheet: one row per hero, chosen candidate framed.
    sheet = Image.new("RGB", (CANDIDATES * 210, 5 * 236), "white")
    d = ImageDraw.Draw(sheet)
    for j, hero in enumerate(R.HEROES):
        for n, (row, im) in enumerate(zip(rows[hero], images[hero])):
            sheet.paste(im.resize((200, 200), Image.Resampling.LANCZOS), (n * 210 + 5, j * 236 + 5))
            if n == best[j]:
                d.rectangle((n * 210 + 1, j * 236 + 1, n * 210 + 208, j * 236 + 208), outline=(230, 150, 0), width=5)
            d.text((n * 210 + 6, j * 236 + 210), f"{row['seed']}  CLIP16 {row['p_layout']:.2f}", fill="black")
    sheet.save(out / "target_candidates.jpg", quality=92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
