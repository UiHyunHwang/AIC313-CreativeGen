"""Every authored input of the final run: prompts, seeds, schedules.

The run depends only on the repository's ``sdxl`` package, the official SDXL base
checkpoint and, for target selection, the CLIP ViT-B/32 checkpoint. No image is read
from anywhere else: every image is generated from the prompts and seeds below.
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
# Target portraits: SDXL text-to-image, 1024 px, CFG 5, eta = 0.
# Stage 1 (targets.py) draws CANDIDATES seeds per hero with these prompts
# (CANDIDATE_SEED + 1000*j + n) and keeps the combination with the lowest
#   sum of link costs + READ_WEIGHT * sum of (1 - CLIP 16 x 16 readability).
# These prompts are also the prompts of the link cells: the link cell of board j
# uses the prompt of hero j-1 below.
# ---------------------------------------------------------------------------
HULK_THOR_NEG = "white studio background, isolated cutout, distant figure"
TARGETS = {
    "spider_man": dict(
        steps=20, negative="",
        prompt="A centered front-facing portrait of Spider-Man, his red webbed mask and two large white eyes "
               "filling the frame against a charcoal background."),
    "iron_man": dict(
        steps=24,
        negative="broad bright yellow faceplate, golden yellow lighting, white studio backdrop, unmasked human, "
                 "distant figure, words",
        prompt="Iron Man in three-quarter view, helmet and massive red armored shoulders filling the frame, burgundy "
               "faceplate with a hint of aged copper, icy white eyes and blue steel reflections in a dark city alley."),
    "captain_america": dict(
        steps=24, negative="",
        prompt="A centered close portrait of Captain America wearing his dark blue A helmet, his face in warm copper "
               "light with a broad crimson shield and charcoal steel background."),
    "hulk": dict(
        steps=24, negative=HULK_THOR_NEG,
        prompt="A close cinematic head-and-shoulders portrait of Marvel's Incredible Hulk, a massive olive-green face, "
               "short black hair and a furrowed brow, copper rim light on his cheek, a dark storm-blue steelworks with "
               "warm red furnace reflections behind him."),
    "thor": dict(
        steps=24, negative=HULK_THOR_NEG,
        prompt="Thor, the Marvel god of thunder, a close cinematic portrait of a battle-worn blond bearded warrior with "
               "long golden hair and a deep crimson cape over dark silver Asgardian armor, Mjolnir beside his shoulder, "
               "storm-blue stone arches and warm copper rim light."),
}
CANDIDATES = 6
CANDIDATE_SEED = 9700000
READ_WEIGHT = 0.05
CLIP_ID, CLIP_REVISION = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

# After selection, the Spider-Man target is redrawn at its selected seed from a prompt
# that names a background. Its link cell (on the Iron Man board) keeps the candidate
# prompt above. Two prompts were drawn for this step; HISTORY records the rejected one.
SPIDER_SCENE = dict(
    hero="spider_man", steps=20, negative="", draws=2,
    prompt="A close front-facing head-and-shoulders portrait of Spider-Man, his red webbed mask and two large "
           "white eyes filling the frame, a night city skyline with distant window lights behind him.",
    history="2 draws at the selected seed. Draw 1 ('A centered front-facing portrait of Spider-Man, his red webbed "
            "mask and two large white eyes filling the frame, against a night city skyline with dark rooftops and "
            "distant window lights.') became a small full-body figure (CLIP 16x16 readability 0.21) and was rejected "
            "by eye and score; draw 2 (this prompt) scored 0.68.")

# ---------------------------------------------------------------------------
# Tile prompts: every ordinary tile of a board uses the one sentence of its tile hero
# and one shared negative prompt.
# ---------------------------------------------------------------------------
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
TILE_NEGATIVE = ("plain white background, white studio backdrop, isolated cutout, faded sticker, empty seamless "
                 "backdrop, floating figure, product shot")

# Seeds of the per-tile noise. Ordinary tile i of board j: TILE_SEED + 1000*j + i.
# The link tile of board j (synchronised and control arm share it): LINK_SEED + j.
TILE_SEED = 9600000
LINK_SEED = 9609000

# Tile sampler (12 DDIM updates from t = 836), as in outward_captain_hulk_thor16, plus
# the flare fix below.
CFG_EARLY, CFG_LATE, CFG_SWITCH = 6.5, 5.0, 5
LATE = {5: .17, 6: .22, 7: .25, 8: .22, 9: .15}
# Flare fix (chosen in flare_test.py): bright target areas do not keep the raw upscaled
# latent at the start and get no fine 16 x 16 pull; their coarse 4 x 4 pull is multiplied
# by 1 + BRIGHT_GAIN * brightness weight instead.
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
