# AIC313 CreativeGen · Joint-link photomosaic zoom with SDXL

A five-board, 16 × 16 photomosaic loop. Each board is a portrait made of 256 smaller SDXL pictures, and one cell of every board (the link cell) shows the whole previous board, so the camera can zoom out forever. The link cells are sampled together with their child boards (Tweedie synchronisation during DDIM sampling), so no pixels are pasted between boards.

Only `stabilityai/stable-diffusion-xl-base-1.0` generates images. CLIP ViT-B/32 is used only as a score for choosing the targets.

## Final submission

[`outputs/joint_link16`](outputs/joint_link16/README.md) contains the method, the results, the prompts and seeds, the development history, the references and the reproduction script.

```bash
pip install -r requirements-sdxl.txt
bash outputs/joint_link16/run.sh outputs/joint_link16/final   # one 20 GB GPU, ~75 min
```

The last step compares every output byte for byte with [`expected.json`](outputs/joint_link16/expected.json).

[`outputs/original_heroes`](outputs/original_heroes) runs the same method and code with five original characters and adds a 40 s film (`bash outputs/original_heroes/run.sh`).

## Layout

| Path | Content |
|---|---|
| [`outputs/joint_link16/`](outputs/joint_link16/) | Final method, outputs, pipeline figure, explainer video |
| [`outputs/original_heroes/`](outputs/original_heroes/) | Same method with original characters, 40 s film |
| [`sdxl/`](sdxl/README.md) | Shared SDXL code: pinned model loading, deterministic mode, DDIM tail, tiled decoding, memory guard |
| [`tests/`](tests/) | Unit tests for the shared code (`python -m unittest discover tests`) |
| [`requirements-sdxl.txt`](requirements-sdxl.txt) | Pinned packages |

## Credits

The tiled tail sampler adapts **PhotoQuilt** (Apache 2.0, see [LICENSE](LICENSE)). This repository keeps only its SDXL adaptation; the original FLUX and SD 2.1 backends were removed because the assignment allows SDXL / SD 2 only. The complete reference list is in the [final README](outputs/joint_link16/README.md#references).

```bibtex
@misc{roohi2026photoquilt,
  title={PhotoQuilt: Training-Free Arbitrary-Resolution Photomosaics via Bootstrapped Tiled Denoising},
  author={Koorosh Roohi and Javad Rajabi and Andrew Fleet and Babak Taati},
  year={2026},
  eprint={2606.30968},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2606.30968},
}
```
