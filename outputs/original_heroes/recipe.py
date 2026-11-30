"""Five original heroes for the joint-link photomosaic zoom.

The method, seeds, schedules and code are exactly those of outputs/joint_link16 (the v5 recipe);
only the heroes and their prompts differ. ``apply()`` swaps them into the joint_link16 recipe
module before a stage runs. No target is redrawn after selection.
"""
from outputs.joint_link16 import recipe as R

# Board j is a portrait of HEROES[j] made of tiles of HEROES[j-1].
HEROES = ("ember_knight", "tide_warden", "moss_ranger", "sun_monk", "moth_rogue")

LABELS = {
    "ember_knight": "a knight in black armor with glowing orange cracks",
    "tide_warden": "a woman in teal scale armor with a coral crown",
    "moss_ranger": "a ranger in a green leaf cloak with a wooden owl mask",
    "sun_monk": "a bald monk in saffron robes with a halo of brass rings",
    "moth_rogue": "a rogue in a violet hood with a pale moth-wing collar",
}

NEG = "white studio background, isolated cutout, distant figure, text, words"
TARGETS = {
    "ember_knight": dict(
        steps=24, negative=NEG,
        prompt="A close front-facing portrait of an original fantasy hero, a knight in soot-black plate armor split by "
               "glowing orange ember cracks, a horned helm with a narrow burning visor, drifting sparks and a dark "
               "smoky forge behind him."),
    "tide_warden": dict(
        steps=24, negative=NEG,
        prompt="A close cinematic portrait of an original fantasy heroine, a sea guardian in teal and pearl scale "
               "armor with a white coral crown and long silver-blue braids, calm grey eyes, deep turquoise waves "
               "and mist behind her."),
    "moss_ranger": dict(
        steps=24, negative=NEG,
        prompt="A close front-facing portrait of an original forest hero, a hooded ranger in a moss-green cloak of "
               "layered leaves wearing a carved pale wooden owl mask with amber eyes, dim green forest light and "
               "ferns behind."),
    "sun_monk": dict(
        steps=24, negative=NEG,
        prompt="A close cinematic portrait of an original hero, a bald desert monk in saffron and orange robes with "
               "golden geometric tattoos on his face and a halo of brass rings behind his head, warm sunset sky "
               "and sand dunes."),
    "moth_rogue": dict(
        steps=24, negative=NEG,
        prompt="A close front-facing portrait of an original night hero, a rogue in a deep violet hooded cloak with "
               "a pale cream moth-wing collar and a silver half-mask, soft moonlight, dark indigo rooftops and "
               "lanterns behind."),
}

SUFFIX = ", a cinematic still, directional light and deep shadows"
TILE_PROMPT = {
    "ember_knight": "An original fantasy knight in black armor with glowing orange ember cracks" + SUFFIX,
    "tide_warden": "An original sea guardian in teal scale armor with a white coral crown" + SUFFIX,
    "moss_ranger": "An original forest ranger in a green leaf cloak with a wooden owl mask" + SUFFIX,
    "sun_monk": "An original bald monk in saffron robes with a halo of brass rings" + SUFFIX,
    "moth_rogue": "An original rogue in a violet hood with a pale moth-wing collar and silver mask" + SUFFIX,
}


def apply():
    R.HEROES = HEROES
    R.TARGETS = TARGETS
    R.TILE_PROMPT = TILE_PROMPT
    # No redraw: the "scene" step re-decodes the selected candidate of hero 0 (same prompt, same seed).
    R.SPIDER_SCENE = dict(hero=HEROES[0], draws=0, history="no redraw; identical to the selected candidate",
                          **TARGETS[HEROES[0]])
    from outputs.joint_link16 import targets
    targets.LABELS = LABELS
