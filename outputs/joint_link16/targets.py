"""Stage 1: draw the target candidates, choose the five targets, redraw Spider-Man with a scene.

1. For each hero, draw recipe.CANDIDATES pre-registered seeds (CANDIDATE_SEED + 1000*j + n)
   with recipe.TARGETS prompts (SDXL base, 1,024 px, CFG 5, eta 0).
2. Score every combination of one candidate per hero:
     total = sum over the 5 links of the best link cost (recipe.link_costs, parent <- child)
           + READ_WEIGHT * sum over the 5 heroes of (1 - p_correct)
   p_correct is CLIP's probability (five hero labels) that the candidate, reduced to its
   16 x 16 cell colours, shows the intended hero. CLIP is a non-generative scorer.
   The lowest total is kept, with no manual step.
3. Redraw the Spider-Man target at its selected seed with recipe.SPIDER_SCENE.
Writes candidates/, targets/, targets.json and target_candidates.jpg.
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

LABELS = {"spider_man": "Spider-Man", "iron_man": "Iron Man", "captain_america": "Captain America",
          "hulk": "the Hulk", "thor": "Thor"}


def seeds(j):
    return [R.CANDIDATE_SEED + 1000 * j + n for n in range(R.CANDIDATES)]


def draw_one(pipe, prompt, negative, steps, seed, png):
    z = pipe(prompt=prompt, negative_prompt=negative, width=1024, height=1024, num_inference_steps=steps,
             guidance_scale=5., eta=0., generator=torch.Generator().manual_seed(seed), output_type="latent").images
    _decode_latent(pipe, z, "cpu-tiles").save(png)
    save_file({"latents": z.cpu().contiguous()}, str(png.with_suffix(".safetensors")))


@torch.inference_mode()
def draw(out):
    folder = out / "candidates"
    folder.mkdir(parents=True, exist_ok=True)
    pipe, rows = None, {}
    for j, hero in enumerate(R.HEROES):
        spec, rows[hero] = R.TARGETS[hero], []
        for seed in seeds(j):
            png = folder / f"{hero}_{seed}.png"
            if not (png.exists() and png.with_suffix(".safetensors").exists()):
                if pipe is None:
                    pipe = _load_pipeline(R.config(), True)
                draw_one(pipe, spec["prompt"], spec["negative"], spec["steps"], seed, png)
            rows[hero].append(dict(seed=seed, png=png, latent=png.with_suffix(".safetensors")))
            print("candidate", hero, seed, flush=True)
    del pipe
    torch.cuda.empty_cache()
    return rows


@torch.inference_mode()
def readability(rows):
    model = CLIPModel.from_pretrained(R.CLIP_ID, revision=R.CLIP_REVISION).cuda().eval()
    proc = CLIPProcessor.from_pretrained(R.CLIP_ID, revision=R.CLIP_REVISION)
    texts = [f"a portrait of {LABELS[h]}" for h in R.HEROES]
    for j, hero in enumerate(R.HEROES):
        for row in rows[hero]:
            im = R.open_rgb(row["png"])
            layout = im.resize((R.GRID, R.GRID), R.BOX).resize((224, 224), Image.Resampling.NEAREST)
            inputs = proc(text=texts, images=[layout, im.resize((224, 224), R.BOX)], return_tensors="pt", padding=True)
            p = model(**{k: v.cuda() for k, v in inputs.items()}).logits_per_image.softmax(-1).cpu().numpy()
            row["p_layout"], row["p_full"] = float(p[0, j]), float(p[1, j])
            print("clip", hero, row["seed"], round(row["p_layout"], 3), flush=True)
    del model
    torch.cuda.empty_cache()


def select(rows):
    images = {h: [R.open_rgb(r["png"]) for r in rows[h]] for h in R.HEROES}
    # links[j][a][b]: parent hero j candidate a, child hero j-1 candidate b.
    links = np.zeros((5, R.CANDIDATES, R.CANDIDATES))
    for j in range(5):
        for a, b in product(range(R.CANDIDATES), repeat=2):
            links[j, a, b] = min(r["score"] for r in R.link_costs(images[R.HEROES[j]][a], images[R.HEROES[j - 1]][b]))
    unread = np.array([[1 - r["p_layout"] for r in rows[h]] for h in R.HEROES])
    combos = []
    for pick in product(range(R.CANDIDATES), repeat=5):
        link = sum(links[j, pick[j], pick[j - 1]] for j in range(5))
        read = float(sum(unread[j, pick[j]] for j in range(5)))
        combos.append((link + R.READ_WEIGHT * read, link, read, pick))
    combos.sort()
    print("best", combos[0][3], combos[0][0], flush=True)
    return combos, links, images


def contact_sheet(out, rows, images, best):
    sheet = Image.new("RGB", (R.CANDIDATES * 210, 5 * 236), "white")
    d = ImageDraw.Draw(sheet)
    for j, hero in enumerate(R.HEROES):
        for n, (row, im) in enumerate(zip(rows[hero], images[hero])):
            sheet.paste(im.resize((200, 200), Image.Resampling.LANCZOS), (n * 210 + 5, j * 236 + 5))
            if n == best[j]:
                d.rectangle((n * 210 + 1, j * 236 + 1, n * 210 + 208, j * 236 + 208), outline=(230, 150, 0), width=5)
            d.text((n * 210 + 6, j * 236 + 210), f"{row['seed']}  CLIP16 {row['p_layout']:.2f}", fill="black")
    sheet.save(out / "target_candidates.jpg", quality=92)


def main(out):
    _configure_determinism(True)
    out.mkdir(parents=True, exist_ok=True)
    rows = draw(out)
    readability(rows)
    combos, links, images = select(rows)
    total, link, read, best = combos[0]
    contact_sheet(out, rows, images, best)

    folder = out / "targets"
    folder.mkdir(exist_ok=True)
    for j, hero in enumerate(R.HEROES):
        if hero != R.SPIDER_SCENE["hero"]:
            row = rows[hero][best[j]]
            shutil.copyfile(row["png"], folder / f"{hero}.png")
            shutil.copyfile(row["latent"], folder / f"{hero}.safetensors")
    scene = R.SPIDER_SCENE
    scene_seed = rows[scene["hero"]][best[R.HEROES.index(scene["hero"])]]["seed"]
    pipe = _load_pipeline(R.config(), True)
    with torch.inference_mode():
        draw_one(pipe, scene["prompt"], scene["negative"], scene["steps"], scene_seed, folder / f"{scene['hero']}.png")
    del pipe
    torch.cuda.empty_cache()

    cfg, chosen = R.config(), []
    for j, hero in enumerate(R.HEROES):
        row, spec = rows[hero][best[j]], R.TARGETS[hero]
        if hero == scene["hero"]:
            spec = scene
            selection = dict(rule="seed chosen jointly (below) with the candidate prompt, then redrawn at that seed "
                                  "with a prompt naming a background", history=scene["history"])
        else:
            selection = dict(rule="joint minimum over all combinations of link cost + "
                                  f"{R.READ_WEIGHT} x (1 - CLIP readability); no manual step")
        png = folder / f"{hero}.png"
        chosen.append(dict(hero=hero, seed=row["seed"], steps=spec["steps"], guidance_scale=5.0, prompt=spec["prompt"],
                           negative_prompt=spec["negative"], png=f"targets/{hero}.png", png_sha256=R.digest(png),
                           latent_sha256=R.digest(png.with_suffix(".safetensors")),
                           selection=dict(candidates=R.CANDIDATES, seeds=seeds(j), **selection)))
    candidates = {h: [dict(seed=r["seed"], file=str(r["png"].relative_to(out)), latent_sha256=R.digest(r["latent"]),
                           clip_layout=r["p_layout"], clip_full=r["p_full"]) for r in rows[h]] for h in R.HEROES}
    R.write_json(out / "targets.json", dict(
        model=cfg.model_id, revision=cfg.revision, targets=chosen,
        target_samples_drawn=5 * R.CANDIDATES + scene["draws"],
        selection=dict(read_weight=R.READ_WEIGHT, clip=dict(model=R.CLIP_ID, revision=R.CLIP_REVISION,
                                                           labels=[f"a portrait of {LABELS[h]}" for h in R.HEROES]),
                       best=dict(pick=list(best), total=total, link=link, unreadability=read),
                       runner_up=[dict(pick=list(c[3]), total=c[0]) for c in combos[1:6]],
                       link_matrix=links.tolist(), candidates=candidates)))
    print("targets", [c["seed"] for c in chosen], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
