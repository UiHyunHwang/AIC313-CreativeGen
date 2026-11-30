"""Every authored input of the joint-link experiment: prompts, seeds, schedules.

This module is self-contained. It depends only on the repository's ``sdxl`` package
and the official SDXL base checkpoint. No image, latent or manifest from an earlier
experiment directory is read at any stage.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from sdxl.config import RunConfig

ROOT = Path(__file__).resolve().parent
GRID = 16                       # 16 x 16 cells per board
TILE = 1024                     # native pixels per tile
LATENT = TILE // 8              # 128 latent pixels per tile
REF = 1024 // GRID              # 64 target pixels per cell
STEPS = 12                      # DDIM updates of the tile tail (t = 836 ... 0)
BOX = Image.Resampling.BOX

# Camera order. Board j is a portrait of HEROES[j] built from tiles of HEROES[j-1].
# One cell of board j (the link cell) shows the whole of board j-1.
HEROES = ("spider_man", "iron_man", "captain_america", "hulk", "thor")

# ---------------------------------------------------------------------------
# Target portraits: plain SDXL text-to-image, 1024 px, eta = 0, CFG 5.
# The seeds are fixed here. "history" records every candidate the project drew for
# the same role and the rule that picked the seed, for the write-up's selection item.
# "expected_latent_sha256" lets targets.py prove that the rebuild is bit-exact.
# ---------------------------------------------------------------------------
HULK_THOR_NEG = "white studio background, isolated cutout, distant figure"
TARGETS = {
    "spider_man": dict(
        seed=42, steps=20, negative="",
        prompt="A centered front-facing portrait of Spider-Man, his red webbed mask and two large white eyes "
               "filling the frame against a charcoal background.",
        expected_latent_sha256="9d8f6e8ce2d706b06cdd5c93eefac7ae8b2a48e22858b90fbdea51780ab8e477",
        history=dict(candidates=1, rule="single draw, no selection")),
    "iron_man": dict(
        seed=9413003, steps=24,
        negative="broad bright yellow faceplate, golden yellow lighting, white studio backdrop, unmasked human, "
                 "distant figure, words",
        prompt="Iron Man in three-quarter view, helmet and massive red armored shoulders filling the frame, burgundy "
               "faceplate with a hint of aged copper, icy white eyes and blue steel reflections in a dark city alley.",
        expected_latent_sha256="003c5fd497483f158cd4edd6ec4654ad1a14359e9f4de4f14aacbf3d2bf4df7e",
        history=dict(candidates=10, rule="4 earlier draws (seeds 9108200-9108203, visual shortlist 0 and 3) were "
                     "superseded; then 6 draws "
                     "(seeds 9413000-9413005, 3 prompts x 2) ranked by an automatic palette/link colour cost, "
                     "lowest cost kept")),
    "captain_america": dict(
        seed=9108212, steps=24, negative="",
        prompt="A centered close portrait of Captain America wearing his dark blue A helmet, his face in warm copper "
               "light with a broad crimson shield and charcoal steel background.",
        expected_latent_sha256="af169146b9107e84afe211bffd13d0b2de931bcf84e62054fbbebce81dfeec25",
        history=dict(candidates=4, rule="4 draws (seeds 9108210-9108213, 2 prompts x 2); a visual shortlist of draws 2 "
                     "and 3 (large readable helmet) was made by eye, then the lower automatic palette/link colour "
                     "cost was kept")),
    "hulk": dict(
        seed=9363100, steps=24, negative=HULK_THOR_NEG,
        prompt="A close cinematic head-and-shoulders portrait of Marvel's Incredible Hulk, a massive olive-green face, "
               "short black hair and a furrowed brow, copper rim light on his cheek, a dark storm-blue steelworks with "
               "warm red furnace reflections behind him.",
        expected_latent_sha256="0464c0b1015c91ca0ae798eaa4a3877c0dafee99ccb4b0871c9e602691216968",
        history=dict(candidates=4, rule="4 draws (seeds 9363100-9363103) ranked by an automatic colour cost, "
                     "lowest cost kept")),
    "thor": dict(
        seed=9253101, steps=24, negative=HULK_THOR_NEG,
        prompt="Thor, the Marvel god of thunder, a close cinematic portrait of a battle-worn blond bearded warrior with "
               "long golden hair and a deep crimson cape over dark silver Asgardian armor, Mjolnir beside his shoulder, "
               "storm-blue stone arches and warm copper rim light.",
        expected_latent_sha256="fddeda16ceb4279a3815cdb0ad0b30779bbd1691a3679c88c96430b8ae25877b",
        history=dict(candidates=4, rule="4 draws (seeds 9253100-9253103) ranked by an automatic colour cost, "
                     "lowest cost kept")),
}

# ---------------------------------------------------------------------------
# Tile prompts. One uniform rule for every board: pose by (row + 2*col) mod 3,
# light word by the mean colour of the target cell; cells in flat target regions
# also name a set and use the scene negative prompt.
# ---------------------------------------------------------------------------
LIGHTS = ("muted neutral lighting", "crimson reflected light", "warm copper lighting",
          "cool steel-blue light", "soft silver light")
INDUSTRIAL = ("in a graphite steel workshop, layered machinery in shadow behind him",
              "in a narrow red-brick passage, warm light bouncing from the walls",
              "inside an amber-lit engine hall, copper pipes and shadowed beams",
              "on a midnight-blue steel catwalk with girders receding behind him",
              "in a silver railway depot, windows casting strong diagonal shadows")
POSES = {
    "captain_america": ("Captain America bracing his shield", "Captain America in his blue helmet, waist-up",
                        "Captain America running with his shield"),
    "spider_man": ("Spider-Man in his red and blue suit, leaning against a railing",
                   "Spider-Man wearing his red webbed mask, waist-up", "Spider-Man crouching on a ledge"),
    "iron_man": ("Iron Man stepping forward in red and gold armor", "Iron Man helmet and shoulders, glowing eyes",
                 "Iron Man landing on one knee"),
    "thor": ("Marvel's Thor, long blond hair and a red cape, wielding Mjolnir",
             "Marvel's Thor in dark Asgardian armor, blond beard and red cape, waist-up",
             "Marvel's Thor raising his hammer, flowing red cape and long blond hair"),
    "hulk": ("Marvel's Incredible Hulk, massive green muscles and short black hair, bracing his fists",
             "the Incredible Hulk, a muscular green giant with a furrowed brow, waist-up",
             "Marvel's Hulk in torn purple trousers, crouching with his knuckles on the ground"),
}
SETS = {
    "captain_america": INDUSTRIAL, "spider_man": INDUSTRIAL, "iron_man": INDUSTRIAL,
    "thor": ("in a shadowed Asgardian stone hall with iron pillars", "between crimson banners on a fortress stair",
             "in a firelit forge with copper pillars", "on a storm-blue bridge among stone arches",
             "in a silver stone arcade lit through tall windows"),
    "hulk": ("in a graphite steel mill with heavy beams", "in a brick foundry reflecting crimson furnace light",
             "on a copper-lit industrial platform", "among storm-blue steel columns",
             "in a metal train shed with sunlit girders"),
}
SCENE_NEGATIVE = ("plain white background, white studio backdrop, isolated cutout, faded sticker, empty seamless "
                  "backdrop, floating figure, product shot")

# Single-prompt variant (generate.py --tiles single): every ordinary tile of a board
# uses its tile hero's one sentence below and one shared negative. No cell is treated
# as background, so start latents and target guidance follow one rule for all cells.
TILE_PROMPT = {
    "spider_man": "Spider-Man in his red and blue suit, a cinematic still, directional light and deep shadows",
    "iron_man": "Iron Man in red and gold armor, a cinematic still, directional light and deep shadows",
    "captain_america": "Captain America in his blue helmet with his shield, a cinematic still, "
                       "directional light and deep shadows",
    "hulk": "Marvel's Incredible Hulk, massive green muscles and short black hair, a cinematic still, "
            "directional light and deep shadows",
    "thor": "Marvel's Thor, long blond hair and a red cape, wielding Mjolnir, a cinematic still, "
            "directional light and deep shadows",
}
TILE_NEGATIVE = SCENE_NEGATIVE

# Target prompt variants used by swap_target.py (run_v4): the same portrait prompt with
# a short scene in place of a plain backdrop. Seed and sampler stay as in the source run.
TARGET_VARIANTS = {
    "spider_man_scene": dict(
        hero="spider_man", seed=9700000, steps=20, negative="", draws=2,
        prompt="A close front-facing head-and-shoulders portrait of Spider-Man, his red webbed mask and two large "
               "white eyes filling the frame, a night city skyline with distant window lights behind him.",
        history="2 draws at seed 9700000. Draw 1 ('A centered front-facing portrait of Spider-Man, ... filling the "
                "frame, against a night city skyline with dark rooftops and distant window lights.') became a small "
                "full-body figure, CLIP 16x16 readability 0.21, and was rejected; draw 2 (this prompt) 0.68."),
}

# Seeds of the per-tile noise. Ordinary tile i of board j: TILE_SEED + 1000*j + i.
# The link tile of board j (synchronised and control arm share it): LINK_SEED + j.
TILE_SEED = 9600000
LINK_SEED = 9609000

# Sampler, identical to the outward_captain_hulk_thor16 tile sampler.
CFG_EARLY, CFG_LATE, CFG_SWITCH = 6.5, 5.0, 5
LATE = {5: .17, 6: .22, 7: .25, 8: .22, 9: .15}
# Flare fix (generate.py --bright coarse, chosen in flare_test.py round 2): bright target
# areas no longer keep the raw upscaled latent at the start or get the fine 16 x 16 pull;
# the coarse pull there is multiplied by 1 + BRIGHT_GAIN * brightness weight instead.
BRIGHT_GAIN = 1.0

# Link synchronisation. At update k the link tile's clean prediction x0 is pulled
# toward y, the encoded preview of the child board's current clean predictions:
#   x0 <- x0 + LOW[k]*(lp(y)-lp(x0)) + FULL[k]*((y-lp(y)) - (x0-lp(x0)))
# lp averages over the 16 x 16 child-cell grid. The final update is left free so the
# last details of the link tile are SDXL's own.
SYNC_LOW = (1., 1., 1., 1., 1., 1., 1., 1., 1., 1., .8, 0.)
SYNC_FULL = (0., .25, .45, .6, .75, .85, .9, .9, .9, .85, .6, 0.)
# Child previews: decode each child tile's x0 after average pooling by this factor.
PREVIEW_POOL = {k: (4 if k < 8 else 2) for k in range(STEPS)}


# ---------------------------------------------------------------------------
def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def config():
    return replace(RunConfig.read(ROOT / "pipeline.json"), offload="model", gpu_memory_limit_gib=None,
                   min_free_gpu_gib=0.)


def open_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def signature(im, n):
    return np.asarray(im.convert("RGB").resize((n, n), BOX), dtype=np.float32) / 255


def cell(image, i):
    r, c = divmod(i, GRID)
    return image.crop((c * REF, r * REF, (c + 1) * REF, (r + 1) * REF))


def lighting(ref):
    r, g, b = signature(ref, 1)[0, 0]
    if min(r, g, b) > .58: return LIGHTS[4]
    if r - g > .13 and g - b < .065: return LIGHTS[1]
    if r - b > .13 and g - b > .04: return LIGHTS[2]
    if b - r > .045: return LIGHTS[3]
    return LIGHTS[0]


def properties(ref):
    a = signature(ref, 16)
    light = a @ [.2126, .7152, .0722]
    return float(light.mean()), float(light.std()), float(np.ptp(a.mean((0, 1))))


def plain(ref):
    m, s, ch = properties(ref)
    return (m > .42 or ch < .11) and s < .075


def tile_spec(tile_hero, i, ref):
    """(flat, prompt) for ordinary cell i whose target crop is ref."""
    r, c = divmod(i, GRID)
    pose = POSES[tile_hero][(r + 2 * c) % 3]
    light = lighting(ref)
    flat = plain(ref)
    if flat:
        return True, pose + " " + SETS[tile_hero][LIGHTS.index(light)] + ", cinematic still, directional light and deep shadows"
    return False, pose + ", " + light


def lowpass(x, side):
    return F.interpolate(F.adaptive_avg_pool2d(x.float(), (side, side)), size=x.shape[-2:], mode="bilinear",
                         align_corners=False)


def weight(ref):
    lum = signature(ref, 16) @ [.2126, .7152, .0722]
    value = torch.tensor(np.clip((lum - .63) / .16, 0, 1), dtype=torch.float32)[None, None]
    return F.interpolate(F.max_pool2d(value, 3, stride=1, padding=1), (LATENT, LATENT), mode="bilinear",
                         align_corners=False)


# ---------------------------------------------------------------------------
# Link placement from the two targets alone, before any tile is sampled.
def _features(a):
    r, g, b = np.moveaxis(a, -1, 0)
    return np.stack([.2126 * r + .7152 * g + .0722 * b, .7 * (r - g), .7 * (b - g)], axis=-1)


def _difference(a, b):
    return float(np.sqrt(np.mean((_features(a) - _features(b)) ** 2, axis=-1)).mean())


def link_costs(parent, child):
    """Score every cell of the parent target as the place for the child target."""
    rgb = lambda im: np.asarray(im, dtype=np.float32) / 255
    mini = child.resize((REF, REF), BOX)
    strips = lambda im: [rgb(im.crop(b).resize(s, BOX)) for b, s in [
        ((0, 0, 4, REF), (1, 8)), ((REF - 4, 0, REF, REF), (1, 8)), ((0, 0, REF, 4), (8, 1)), ((0, REF - 4, REF, REF), (8, 1))]]
    border = strips(mini)
    pattern = rgb(child.resize((4, 4), BOX))
    rows = []
    for i in range(GRID * GRID):
        x, y = i % GRID * REF, i // GRID * REF
        source = rgb(parent.crop((x, y, x + REF, y + REF)).resize((4, 4), BOX))
        seams = []
        for k, (b, s, ok) in enumerate([
                ((x - 4, y, x, y + REF), (1, 8), x > 0), ((x + REF, y, x + REF + 4, y + REF), (1, 8), x + REF < 1024),
                ((x, y - 4, x + REF, y), (8, 1), y > 0), ((x, y + REF, x + REF, y + REF + 4), (8, 1), y + REF < 1024)]):
            if ok:
                seams.append(_difference(border[k], rgb(parent.crop(b).resize(s, BOX))))
        seam, fit = float(np.mean(seams)), _difference(pattern, source)
        rows.append(dict(index=i, score=.45 * seam + .55 * fit, border=seam, target=fit))
    return rows
