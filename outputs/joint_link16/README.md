# Joint link sampling for the five-hero outward loop

This experiment rebuilds the `outward_captain_hulk_thor16` loop (Spider-Man → Iron Man → Captain America → Hulk → Thor → Spider-Man, 16 × 16 cells per board, 1,024 px per cell) in a single self-contained run. It changes how the link cell is made. In the earlier model the link cell of board j was filled after generation with a reduced RGB copy of board j-1. Here SDXL generates the link cell together with every other tile. During sampling it is synchronised with board j-1.

## Reproduce from an empty directory

From the repository root, with the `creativegen` environment active, the official SDXL base checkpoint cached, and FFmpeg with libx264 on `PATH` (or `IMAGEIO_FFMPEG_EXE` set, e.g. from `pip install imageio-ffmpeg`):

```bash
bash outputs/joint_link16/run.sh outputs/joint_link16/run
```

| Stage | Script | Time on one 20 GiB A100 slice | Peak GPU |
|---|---|---|---|
| 1. Targets | `targets.py` | 1 min | — |
| 2. Joint sampling (resumable after every update) | `generate.py` | 51 min | 17 GiB reserved |
| 3. Boards, metrics, MP4 | `render.py` | 12 min | VAE only |
| 4. Checks | `verify.py` | seconds | — |

Nothing is read from any other experiment directory. The code depends only on [`sdxl/`](../../sdxl) and `stabilityai/stable-diffusion-xl-base-1.0` at revision `462165984030d82259a11f4367a4eed129e94a7b` ([pipeline.json](pipeline.json)). Every prompt, seed and schedule is in [recipe.py](recipe.py).

## Inputs and selection (write-up items)

- **Targets.** There are five SDXL text-to-image portraits (1,024 px, CFG 5, η = 0). Each seed is fixed in `recipe.py`. `targets.py` regenerates them and checks each latent against the SHA-256 recorded when the portrait was first drawn. All five matched bit for bit. Over the project, 23 target candidates were drawn for these five roles. An automatic colour cost picked each kept seed, and `targets.json` gives the per-hero counts and rules.
- **Tiles.** Every cell is a single draw with no selection: 1,275 ordinary tiles, 5 link tiles and 5 control link tiles. Seeds are `9600000 + 1000·board + cell` and `9609000 + board`.
- **Link placement.** Placement is computed from the two targets alone, before sampling (`recipe.link_costs`: 45 % border colour, 55 % pattern fit).
- **No manual editing.** All outputs come from the scripts.

## Method

1. Every board's cells start from the bicubically upscaled target latent, low-passed, noised to t = 836 and denoised in 12 DDIM updates. This is the same tile sampler as `outward_captain_hulk_thor16`, including its late low-frequency target guidance.
2. **Joint link cell.** The link tile of board j starts from the noised target latent of board j-1 and uses that target's prompt. All 1,280 tiles advance through each timestep together. After each update, every board's current clean predictions x̂₀ are decoded at reduced size (4× or 2× average pooled latents) into a 1,024 px preview of the whole board, which the SDXL VAE encodes. The link tile's x̂₀ is then pulled toward the preview of its child board: fully in the 16 × 16-cell low frequencies, and with a weight rising from 0 to 0.9 in the details. It is then re-noised with its own predicted noise (Tweedie synchronisation, as in SyncTweedies and the multi-scale blending of Generative Powers of Ten). The preview of the child includes the child's own link tile, so the five links form a cycle that is resolved jointly. The final update is left unsynchronised, so the last details of the link tile are SDXL's own.
3. **Control.** A control arm samples the same link tiles with the same seeds, starts and prompts, but without synchronisation.
4. **Rendering.** No board is pasted into another. Each still shows the generated tiles only. While the camera pulls back from board j-1 to board j, board j-1 is drawn over the link cell and faded out while it shrinks from 66 % to 12.5 % of the frame width. The first frame of each leg equals the previous hold and the last frame equals the next hold exactly (checked).

## Results

`render.json` holds all metrics. MAE is the mean absolute 8-bit RGB difference between the link tile and the child board's 1,024 px overview.

| Link (parent ← child) | joint 64 px | control 64 px | joint 256 px | control 256 px | seam joint / paste / ordinary median |
|---|---|---|---|---|---|
| Spider-Man ← Thor | **10.4** | 31.6 | **13.2** | 38.1 | 40.0 / 35.1 / 33.5 |
| Iron Man ← Spider-Man | **12.4** | 25.2 | **14.8** | 33.7 | 28.1 / 26.7 / 30.7 |
| Captain America ← Iron Man | **9.4** | 32.3 | **11.9** | 39.5 | 36.1 / 35.8 / 27.5 |
| Hulk ← Captain America | **9.3** | 26.9 | **11.8** | 34.2 | 40.3 / 39.4 / 28.5 |
| Thor ← Hulk | **10.0** | 26.2 | **11.9** | 31.3 | 35.6 / 34.5 / 33.5 |

Synchronisation brings the generated link tile 2.5–3.5 times closer to its child board than independent sampling. Its border with the neighbouring cells stays within 1.5 units of the pasted copy (seam = mean RGB step across the cell edge at overview scale; the paste column is computed on the same boards for comparison only). During sampling the latent gap between link and child preview fell from 0.85–1.02 to 0.13–0.14 (`generation.json`, `log`). [link_comparison.jpg](run/link_comparison.jpg) shows the child, the control, the joint tile and both parent contexts. The film is `run/joint_link_zoom_out.mp4` (1,024 px, 30 fps, 50 s loop).

Known limits: at full 1,024 px the joint tile is softer than the child overview and its thumbnails drift by a few pixels, which shows as mild ghosting early in the fade. The rainbow flare artefacts of the shared tile sampler are unchanged by this experiment.

## Differences from `outward_captain_hulk_thor16`

- All five boards are regenerated by one sampler in one run, so the boards no longer mix tiles from different earlier generators. Their tiles differ from the earlier boards.
- Tile prompts follow one uniform rule for all boards (pose by `(row + 2·col) mod 3`, light word from the target cell, set and scene negative in flat cells).
- Link positions are recomputed from the targets.
- The output is an MP4. The palette-limited GIF is not produced.

## References

- Podell et al., *SDXL*, ICLR 2024; checkpoint `stabilityai/stable-diffusion-xl-base-1.0`.
- Song et al., *Denoising Diffusion Implicit Models*, ICLR 2021.
- Meng et al., *SDEdit*, ICLR 2022 (noising a guide latent before denoising).
- Roohi, Rajabi, Fleet and Taati, *PhotoQuilt: Training-Free Arbitrary-Resolution Photomosaics via Bootstrapped Tiled Denoising*, arXiv:2606.30968, <https://github.com/KooroshRH/PhotoQuilt> (base code).
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021; checkpoint `openai/clip-vit-base-patch32` at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Used only as a non-generative scorer of target readability in `select_targets.py` (`run_v2` to `run_v5`) and in the Spider-Man prompt check for `run_v4`.
- Lin et al., *Common Diffusion Noise Schedules and Sample Steps Are Flawed*, WACV 2024 (guidance rescale; tested in `flare_test.py`, not used in any output).
- Kim et al., *SyncTweedies*, NeurIPS 2024 (synchronising Tweedie estimates across views).
- Wang et al., *Generative Powers of Ten*, CVPR 2024 (multi-scale zoom consistency).
- Coding assistance: Claude Code. Disclose in the write-up as AI assistance for code.

## Process video (Thor board, Hulk tiles)

`thor_from_hulk_denoising.mp4` (1920×1080, 30 fps, 32 s) shows how the Thor board is sampled: the Thor target, the tiled latent canvas, forward noising of the whole canvas to t = 836, the 12 per-tile DDIM updates with Hulk prompts (x_t, decoded x̂0 and a 3×3 close-up around the link cell), and the result. Every panel shows recorded sampler states. Frames between two updates are cross-fades, and the caption says so. Noisy latents are shown with a linear latent-to-RGB map fitted to the finished board. Clean predictions are VAE-decoded from 2× pooled latents.

```bash
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p outputs/joint_link16/replay && cp -r outputs/joint_link16/run/targets* outputs/joint_link16/replay/
python -m outputs.joint_link16.generate  outputs/joint_link16/replay --record-board 4   # ~52 min, records board 4
python -m outputs.joint_link16.visualize outputs/joint_link16/replay --board 4          # ~10 min
```

The recorded replay reproduced all five board files of `run/` byte for byte.

## Second artwork with new targets (`run_v2`)

Same prompts, sampler and code; only the five target seeds are new. `select_targets.py` draws 6 pre-registered seeds per hero (`9700000 + 1000·j + n`, n = 0…5, 30 samples in total) and scores all 6⁵ = 7,776 combinations jointly:

total = Σ (best link cost of each of the 5 links) + 0.05 · Σ (1 − CLIP readability)

CLIP readability is the probability (`openai/clip-vit-base-patch32`, five hero labels) that the target reduced to its 16 × 16 cell colours shows the intended hero. The lowest total is used, with no manual step. All candidates, scores and the full link matrix are in `run_v2/targets.json`. The candidate sheet is `run_v2/target_candidates.jpg`.

```bash
bash outputs/joint_link16/run_new_targets.sh outputs/joint_link16/run_v2   # ~70 min
```

| Hero | Seed | CLIP 16×16 |
|---|---|---|
| Spider-Man | 9700000 | 0.95 |
| Iron Man | 9701004 | 0.77 |
| Captain America | 9702000 | 0.97 |
| Hulk | 9703005 | 0.95 |
| Thor | 9704003 | 0.49 |

| Link (parent ← child) | joint 64 px | control 64 px | joint 256 px | control 256 px | seam joint / paste / ordinary median |
|---|---|---|---|---|---|
| Spider-Man ← Thor | **11.5** | 32.1 | **14.1** | 38.2 | 26.9 / 27.6 / 33.1 |
| Iron Man ← Spider-Man | **5.9** | 29.8 | **9.4** | 37.6 | 20.6 / 20.3 / 32.7 |
| Captain America ← Iron Man | **9.7** | 32.2 | **12.3** | 38.7 | 29.9 / 30.1 / 28.6 |
| Hulk ← Captain America | **7.7** | 21.8 | **9.9** | 27.8 | 34.8 / 33.7 / 30.1 |
| Thor ← Hulk | **10.4** | 30.2 | **12.5** | 36.0 | 30.3 / 32.6 / 32.9 |

The latent gap between each link tile and its child preview fell from 0.83–1.26 to 0.13–0.15. `verify.py` passed. Film: `run_v2/joint_link_zoom_out.mp4` (sha256 `c220cb96…`). Limits: Iron Man is a small full-body figure, so it reads less well as a mosaic than the close-up faces. The Thor target has the lowest CLIP readability (0.49); the selection traded it for better links.

## Single tile prompt (`run_v3`)

Same targets, seeds, link placement and synchronisation as `run_v2`. Only the tile rule changes (`generate.py --tiles single`): every ordinary tile of a board uses one sentence per tile hero (`recipe.TILE_PROMPT`) and one shared negative (`recipe.TILE_NEGATIVE`). No cell is classified as background, so all cells also share one start-latent rule (2 × 2 colour blocks, bright areas kept) and one target-guidance rule. Each hero therefore has exactly two prompts: its target prompt (whole image, also used by the link tile that shows its board) and its tile prompt.

```bash
bash outputs/joint_link16/run_single_prompt.sh outputs/joint_link16/run_v3   # reuses run_v2 targets if copied in
```

| Board | far-view MAE vs target, 16 px (v2 → v3) | 64 px (v2 → v3) | link 64 px joint / control (v3) | seam joint / ordinary median (v3) |
|---|---|---|---|---|
| Spider-Man | 10.2 → **8.0** | 15.4 → **12.0** | 11.9 / 31.5 | 26.9 / 29.0 |
| Iron Man | 5.1 → 6.0 | 12.9 → **10.6** | 5.9 / 26.8 | 36.6 / 30.6 |
| Captain America | 3.8 → 6.3 | 10.7 → **9.9** | 10.9 / 31.6 | 27.4 / 26.6 |
| Hulk | 6.1 → **5.5** | 12.2 → **10.0** | 8.2 / 20.0 | 24.9 / 27.9 |
| Thor | 5.4 → 5.6 | 11.3 → **10.5** | 11.7 / 28.5 | 23.1 / 35.2 |

Far-view MAE compares each board overview with its target after both are reduced to 16 × 16 or 64 × 64 px. At 64 px all five boards are closer to their targets than in `run_v2`; at 16 px three of five are slightly further. Link synchronisation is unaffected (final latent gap 0.13–0.15). In the former background cells the tiles lose their stone halls and become figures on soft, nearly plain grey grounds ([spider_background_v2_vs_v3.jpg](run_v3/spider_background_v2_vs_v3.jpg), left `run_v2`, right `run_v3`). `verify.py` passed.

## Spider-Man target with a scene (`run_v4`)

`run_v3` with one change: the Spider-Man target is redrawn at the same seed (9700000) from a prompt that names a background (`recipe.TARGET_VARIANTS["spider_man_scene"]`, applied by `swap_target.py`). Two prompts were drawn. The first only replaced "against a charcoal background" with a night skyline and turned into a small full-body figure (CLIP 16 × 16 readability 0.21), so it was rejected. The second asks for a close head-and-shoulders portrait with the skyline behind (0.68; the `run_v3` target scored 0.95). Both draws are recorded in `targets.json`.

```bash
bash outputs/joint_link16/run_spider_scene.sh outputs/joint_link16/run_v3 outputs/joint_link16/run_v4
```

- The Spider-Man board is resampled: 0 of its 254 shared ordinary tiles are identical to `run_v3`. The ordinary tiles of the other four boards are byte-identical to `run_v3` (254–255 per board), which confirms that ordinary tiles depend only on their own target. All five link tiles change, because the links form one synchronised cycle.
- Link positions: Spider ← Thor moves from row 15 col 4 to row 14 col 13; Iron ← Spider moves from row 16 col 16 to row 2 col 1. The other three links do not move.
- Spider-Man board far-view MAE vs target: 16 px 8.0 → 4.9, 64 px 12.0 → 10.4. Link vs child at 64 px: Spider ← Thor 11.9 (control 31.5), Iron ← Spider 10.0 (control 30.6).
- The former grey background cells now follow the skyline: Thor tiles in dusk, desert-orange and storm colours instead of figures on plain grey ([spider_target_board_detail.jpg](run_v4/spider_target_board_detail.jpg): target, board, detail). The board is busier, and the head reads less clearly than the `run_v3` close-up.

## Rainbow flare fix (`flare_test.py`, `run_v5`)

**Test.** `flare_test.py` re-samples 64 ordinary tiles of `run_v4` (Spider-Man and Captain America boards; the 16 brightest target cells and 16 fixed random cells of each) with sampler variants. Its baseline reproduces the `run_v4` tiles byte for byte. The flare measure is the fraction of saturated bright green/violet pixels (HSV s > .5, v > .5, hue 70–170° or 260–330°), colours absent from both boards' palettes.

| Variant (64 tiles) | neon | tiles > 3 % neon | colour error, bright cells (mae1) |
|---|---|---|---|
| baseline | 0.67 % | 6 | 6.7 |
| CFG 5.0 / 4.0 | 0.63 % | 5 | 5.6 |
| guidance rescale 0.7 (Lin et al., 2024) | 0.66 % | 6 | 6.7 |
| late guidance × 0.5 | 0.29 % | 3 | 11.3 |
| no raw latent at start only | 0.51 % | 3 | 7.8 |
| no fine pull in guidance only | 0.24 % | 2 | 8.0 |
| neither (no mask) | 0.16 % | 1 | 9.9 |
| **neither + coarse pull × (1 + brightness)** | **0.23 %** | **1** | **7.3** |

The flares come from the bright-area mask, which kept the bicubically upscaled target latent unchanged at the start and pulled it at fine (16 × 16) scale during guidance. An upscaled latent is not a natural SDXL latent and decodes to neon glows. CFG and guidance rescale do not change them. The fix (`generate.py --bright coarse`, `recipe.BRIGHT_GAIN = 1`) removes both uses of the raw latent and doubles the coarse 4 × 4 pull in bright areas to keep them bright. Sheets: [round 1](flare_test/worst_tiles.jpg), [round 2](flare_test2/round2_tiles.jpg).

**Full run.** `run_v5` = `run_v4` + the fix (`run_flare_fix.sh`). Board-wide neon fraction on the 4,096 px boards:

| Board | run_v4 | run_v5 | far-view MAE 16 / 64 px (v4 → v5) |
|---|---|---|---|
| Spider-Man | 0.57 % | **0.23 %** | 4.9 / 10.4 → 4.9 / 10.5 |
| Iron Man | 0.69 % | **0.48 %** | 6.0 / 10.6 → 5.9 / 10.6 |
| Captain America | 0.22 % | **0.09 %** | 6.3 / 9.9 → 6.4 / 10.0 |
| Hulk | 2.31 % | 2.15 % | 5.5 / 10.0 → 5.5 / 10.0 |
| Thor | 1.07 % | **0.60 %** | 5.6 / 10.5 → 5.5 / 10.6 |

The Hulk figure is dominated by the legitimate green of the Hulk target, so the measure does not apply there. Far-view colour, link placement and link accuracy are unchanged (link vs child at 64 px within 0.2). Some flares remain (lightning, lens glows the prompt invites). `verify.py` passed. Detail: [captain_detail_v4_vs_v5.jpg](run_v5/captain_detail_v4_vs_v5.jpg) (top `run_v4`, bottom `run_v5`).
