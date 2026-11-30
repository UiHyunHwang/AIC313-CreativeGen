# sdxl/: shared SDXL code

These modules are used by [`outputs/joint_link16`](../outputs/joint_link16/README.md).

| Module | Used for |
|---|---|
| `config.py` | Model id and pinned revision of `stabilityai/stable-diffusion-xl-base-1.0` (`RunConfig`) |
| `run_sdxl_mosaic.py` | `_load_pipeline`, `_configure_determinism`, `_decode_latent` (pinned loading, deterministic CUDA settings, decoding) |
| `hero_cycle.py` | `Tail`: the DDIM tail schedule (12 updates from t = 836) |
| `tiling.py`, `decode.py` | Tiled denoising and tiled VAE decoding of large canvases |
| `memory_guard.py` | Stops a run before it exceeds the GPU memory budget |

`run_sdxl_mosaic.py` and `hero_cycle.py` also have command-line entry points from earlier experiments. The final pipeline does not use them.
