"""Compact explainer film of DDIM noising and denoising for one tile, the link cell and the board.

Uses <run>/media from media_assets.py (recorded sampler states of the Thor board).
Scenes: goal, one tile's start, forward noising, the 12 DDIM updates (x_t, predicted noise,
predicted clean tile), link-cell synchronisation, and the whole board. Between recorded
states the frames cross-fade; every key frame is a recorded state.
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from outputs.joint_link16 import recipe as R

W, H, FPS = 1920, 1080, 30
BG, FG, DIM, ACC, BLUE, PANEL_BG = (18, 22, 36), (240, 240, 244), (150, 155, 170), (255, 170, 60), (110, 160, 255), (34, 40, 60)
SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else SANS, size)


def find_ffmpeg():
    exe = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            exe = shutil.which("ffmpeg")
    assert exe, "FFmpeg is required: pip install imageio-ffmpeg"
    return exe


class Film:
    def __init__(self, path):
        self.proc = subprocess.Popen([find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                      "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                                      "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                                     stdin=subprocess.PIPE)
        self.frames = 0

    def emit(self, im, seconds=None, n=None):
        n = n if n is not None else max(1, round(seconds * FPS))
        data = im.tobytes()
        for _ in range(n):
            self.proc.stdin.write(data)
        self.frames += n

    def fade(self, a, b, seconds):
        n = max(1, round(seconds * FPS))
        for f in range(1, n + 1):
            self.emit(Image.blend(a, b, f / n), n=1)

    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait() == 0


def base(step, title, sub=""):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((60, 40), step, font=font(30, True), fill=ACC)
    d.text((60, 82), title, font=font(46, True), fill=FG)
    if sub:
        d.text((60, 148), sub, font=font(28), fill=DIM)
    return im, d


def put(im, d, pic, x, y, s, label=None, border=None, sub=None):
    im.paste(pic.convert("RGB").resize((s, s), Image.Resampling.LANCZOS), (x, y))
    d.rectangle((x - 2, y - 2, x + s + 1, y + s + 1), outline=border or (70, 76, 96), width=4 if border else 2)
    if label:
        d.text((x + s // 2, y - 22), label, font=font(28, True), fill=FG, anchor="mm")
    if sub:
        d.text((x + s // 2, y + s + 28), sub, font=font(24), fill=DIM, anchor="mm")


def arrow(d, x1, y, x2, colour=DIM, label=None):
    d.line((x1, y, x2 - 18, y), fill=colour, width=6)
    d.polygon([(x2, y), (x2 - 24, y - 14), (x2 - 24, y + 14)], fill=colour)
    if label:
        d.text(((x1 + x2) // 2, y - 30), label, font=font(24), fill=colour, anchor="mm")


def meter(d, x, y, sa):
    """Signal / noise share bar: sqrt(alpha_bar) and sqrt(1 - alpha_bar)."""
    w = 330
    sn = (1 - sa ** 2) ** .5
    d.text((x, y), "signal  √ᾱ", font=font(24), fill=FG)
    d.rectangle((x + 190, y + 4, x + 190 + w, y + 30), fill=PANEL_BG)
    d.rectangle((x + 190, y + 4, x + 190 + int(w * sa), y + 30), fill=(120, 200, 140))
    d.text((x + 200 + w, y), f"{sa:.2f}", font=font(24, True), fill=FG)
    d.text((x, y + 44), "noise  √(1−ᾱ)", font=font(24), fill=FG)
    d.rectangle((x + 190, y + 48, x + 190 + w, y + 74), fill=PANEL_BG)
    d.rectangle((x + 190, y + 48, x + 190 + int(w * sn), y + 74), fill=(200, 120, 120))
    d.text((x + 200 + w, y + 44), f"{sn:.2f}", font=font(24, True), fill=FG)


def timeline(d, times, t, active=None):
    x0, x1, y = 60, 1860, 1000
    d.line((x0, y, x1, y), fill=(80, 86, 106), width=4)
    pos = lambda v: x0 + (x1 - x0) * (1 - v / 1000)
    d.text((x0, y + 18), "t = 1000 (pure noise)", font=font(22), fill=DIM)
    d.text((x1, y + 18), "t = 0 (clean)", font=font(22), fill=DIM, anchor="ra")
    for k, tk in enumerate(times):
        c = ACC if k in R.LATE else (190, 195, 210)
        r = 11 if active == k else 7
        d.ellipse((pos(tk) - r, y - r, pos(tk) + r, y + r), fill=c, outline=FG if active == k else None, width=3)
    if t is not None:
        d.polygon([(pos(t), y - 16), (pos(t) - 12, y - 38), (pos(t) + 12, y - 38)], fill=FG)
        d.text((pos(t), y - 62), f"t = {int(t)}", font=font(24, True), fill=FG, anchor="mm")


def grid_lines(d, x, y, s, colour=(255, 255, 255)):
    for k in range(1, 16):
        d.line((x + k * s / 16, y, x + k * s / 16, y + s), fill=colour, width=1)
        d.line((x, y + k * s / 16, x + s, y + k * s / 16), fill=colour, width=1)


def cell_box(d, x, y, s, idx, colour, width=5):
    r, c = divmod(idx, 16)
    q = s / 16
    d.rectangle((x + c * q, y + r * q, x + (c + 1) * q, y + (r + 1) * q), outline=colour, width=width)


def main(run, video):
    m = run / "media"
    meta = R.read_json(m / "meta.json")
    times, sa = meta["times"], {int(k): v for k, v in meta["sqrt_alpha"].items()}
    cell, slot = meta["cell"], meta["slot"]
    rc = f"row {cell // 16 + 1}, column {cell % 16 + 1}"
    o = lambda name: Image.open(m / name)
    film = Film(video)

    # 1. Goal.
    im, d = base("THE GOAL", "A Thor portrait made of 255 Hulk pictures",
                 "SDXL draws every cell as its own 1,024 px image. This film follows one cell through DDIM sampling.")
    put(im, d, Image.open(run / "targets" / "thor.png"), 260, 300, 600, "Thor target (SDXL text-to-image)")
    put(im, d, Image.open(run / "thor_overview.png"), 1060, 300, 600, "Finished board: 16 × 16 Hulk tiles")
    arrow(d, 890, 600, 1030)
    film.emit(im, 3.5)
    prev = im

    # 2. The tile's start.
    im, d = base("STEP 1 · START", f"Cut the target into 256 tiles; each starts from a blurred crop",
                 "The 128² target latent is upscaled ×16 and cut into 16 × 16 tiles. Each keeps only a 2×2-block low-pass.")
    put(im, d, o("board_start_x0.png"), 160, 290, 600, "256 tile starts x₀")
    grid_lines(d, 160, 290, 600)
    cell_box(d, 160, 290, 600, cell, ACC, 6)
    arrow(d, 800, 590, 1000, ACC, "zoom")
    put(im, d, o("tile_start_x0.png"), 1040, 290, 600, f"x₀ of one tile ({rc})", border=ACC)
    film.fade(prev, im, .6)
    film.emit(im, 3.2)
    prev = im

    # 3. Forward noising.
    nts = meta["noise_ts"]
    keys = []
    for t in nts:
        im, d = base("STEP 2 · FORWARD DIFFUSION", "Bury the tile in Gaussian noise up to t = 836",
                     "x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε        one fixed random ε per tile (seeded)")
        put(im, d, o("tile_start_x0_linear.png"), 160, 290, 520, "x₀ (latent view)")
        arrow(d, 710, 550, 860, DIM, "+ noise")
        put(im, d, o(f"tile_noise_{t:03d}.png"), 890, 290, 520, f"x_t   (t = {t})", border=ACC)
        meter(d, 1450, 420, sa[t] if t else 1.0)
        d.text((1450, 560), "Only a faint colour trace\nsurvives at t = 836:\nenough to steer the tile,\n"
                            "not enough to keep\nThor's details.", font=font(26), fill=DIM, spacing=8)
        timeline(d, times, t)
        keys.append(im)
    film.fade(prev, keys[0], .5)
    for a, b in zip(keys, keys[1:]):
        film.fade(a, b, .42)
    film.emit(keys[-1], 1.0)
    prev = keys[-1]

    # 4. Reverse DDIM updates.
    states = []
    for k in range(1, 13):
        t = times[k - 1]
        im, d = base(f"STEP 3 · DDIM UPDATE {k} / 12",
                     "SDXL predicts the noise; subtracting it gives a guess of the clean tile",
                     f"prompt: “{R.TILE_PROMPT['hulk'][:100]}…”")
        put(im, d, o(f"tile_u{k:02d}_xt.png"), 120, 300, 440, "x_t  (input)")
        arrow(d, 580, 520, 700, BLUE, "SDXL")
        put(im, d, o(f"tile_u{k:02d}_eps.png"), 720, 300, 440, "ε̂  predicted noise")
        arrow(d, 1180, 520, 1300, BLUE, "remove")
        put(im, d, o(f"tile_u{k:02d}_x0.png"), 1320, 300, 440, "x̂₀  predicted clean tile", border=ACC)
        d.text((120, 790), "x̂₀ = (x_t − √(1−ᾱ_t) · ε̂) / √ᾱ_t", font=font(30, True), fill=FG)
        d.text((120, 840), "next x_t = √ᾱ_next · x̂₀ + √(1−ᾱ_next) · ε̂      (deterministic, η = 0)",
               font=font(30), fill=FG)
        if (k - 1) in R.LATE:
            d.text((1320, 790), "+ target-colour guidance:\n  coarse colours of x̂₀ pulled\n  toward the Thor crop",
                   font=font(26, True), fill=ACC, spacing=6)
        else:
            d.text((1320, 790), f"CFG {R.CFG_EARLY if k - 1 < R.CFG_SWITCH else R.CFG_LATE}"
                                "\nearly: layout and colours\nlate: details", font=font(26), fill=DIM, spacing=6)
        timeline(d, times, t, k - 1)
        states.append(im)
    film.fade(prev, states[0], .5)
    for n, st in enumerate(states):
        film.emit(st, 1.25 if n not in (0, 11) else 2.2)
        if n + 1 < len(states):
            film.fade(st, states[n + 1], .3)
    prev = states[-1]

    im, d = base("RESULT", "After 12 updates the tile is a finished Hulk picture",
                 "Its overall colours still match the Thor crop it started from.")
    put(im, d, o("tile_start_x0.png"), 300, 300, 560, "start: blurred Thor crop")
    arrow(d, 890, 580, 1030, ACC, "12 DDIM updates")
    put(im, d, o("tile_final.png"), 1060, 300, 560, "final tile", border=ACC)
    film.fade(prev, im, .5)
    film.emit(im, 2.8)
    prev = im

    # 5. Link cell synchronisation.
    links = []
    for k in (1, 4, 8, 11):
        im, d = base("STEP 4 · THE LINK CELL",
                     "One cell must show the whole Hulk board, drawn at the same time",
                     "After each update: decode all 256 Hulk-board guesses → one preview → pull the link cell's x̂₀ toward it → re-noise.")
        put(im, d, o(f"link_u{k:02d}_x0.png"), 120, 300, 470, "link x̂₀ before")
        arrow(d, 610, 535, 720, BLUE, "sync")
        put(im, d, o(f"link_u{k:02d}_x0_synced.png"), 740, 300, 470, "link x̂₀ after", border=BLUE)
        put(im, d, Image.open(run / "hulk_overview.png"), 1340, 300, 470, "the Hulk board (final)")
        d.text((1340 + 235, 830), "previews of it are the target", font=font(24), fill=DIM, anchor="mm")
        d.text((120, 820), f"update {k}:   colour layout pulled {R.SYNC_LOW[k - 1]:.0%},   "
                           f"details pulled {R.SYNC_FULL[k - 1]:.0%}", font=font(30, True), fill=FG)
        d.text((120, 870), "Five link cells form a cycle, so all five boards are sampled together.",
               font=font(28), fill=DIM)
        timeline(d, times, times[k - 1], k - 1)
        links.append(im)
    film.fade(prev, links[0], .5)
    for n, st in enumerate(links):
        film.emit(st, 2.0)
        if n + 1 < len(links):
            film.fade(st, links[n + 1], .35)
    prev = links[-1]

    # 6. Whole board.
    boards = []
    for k in range(1, 13):
        im, d = base("STEP 5 · ALL 256 TILES AT ONCE", "Every tile follows the same 12 updates",
                     "Predicted clean tiles x̂₀ of the whole Thor board after each update (link cell in blue).")
        put(im, d, o(f"board_u{k:02d}_x0.png"), 560, 230, 720)
        cell_box(d, 560, 230, 720, slot, BLUE, 5)
        cell_box(d, 560, 230, 720, cell, ACC, 5)
        timeline(d, times, times[k - 1], k - 1)
        boards.append(im)
    film.fade(prev, boards[0], .5)
    for a, b in zip(boards, boards[1:]):
        film.emit(a, .35)
        film.fade(a, b, .2)
    im, d = base("DONE", "Thor, made of Hulk pictures; the blue cell holds the whole Hulk board",
                 "The film zooms out through this cell to the next board, and the five boards loop forever.")
    put(im, d, o("board_final.png"), 160, 230, 720)
    cell_box(d, 160, 230, 720, slot, BLUE, 6)
    arrow(d, 900, 590, 1060, BLUE, "link cell")
    put(im, d, Image.open(run / "link_thor.png"), 1080, 230, 720, border=BLUE)
    film.fade(boards[-1], im, .6)
    film.emit(im, 4.0)
    film.close()
    print("wrote", video, f"{film.frames / FPS:.1f} s", R.digest(video), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--video", type=Path, default=None)
    a = p.parse_args()
    main(a.run, a.video or a.run / "ddim_explainer.mp4")
