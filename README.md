# Recursive Photomosaic

**Seungho Jang · Minjoon Kee · Uihyun Hwang** · AIC313 CreativeGen

[![The complete Marvel zoom film. A single Spider-Man portrait recedes into Iron Man, and the zoom continues through five linked mosaics.](assets/marvel/film-preview.webp)](assets/marvel/recursive-photomosaic.mp4?raw=1)

[**Watch or download the full-resolution film** · 38.7 s · 1920 × 1080 MP4](assets/marvel/recursive-photomosaic.mp4?raw=1)

Pause on Iron Man and look closely. Every square is a picture of Spider-Man. Pull back again and Iron Man becomes one tile in Captain America's portrait. We use **PhotoQuilt** as our photomosaic backbone and SDXL to generate the five linked portraits. [PhotoQuilt repository](https://github.com/KooroshRH/PhotoQuilt)

## Inside the mosaics

The cyan box leads to the enlargement on the left, and the orange box to the one on the right. Each enlargement contains four tiles from the 16 × 16 portrait. Select a still to open it at **3840 × 2160**.

### Iron Man · Spider-Man tiles

[![Iron Man assembled from Spider-Man portraits, with two enlarged 2 × 2 patches.](assets/marvel/iron-man.jpg)](assets/marvel/iron-man.jpg?raw=1)

### Captain America · Iron Man tiles

[![Captain America assembled from Iron Man portraits, with two enlarged 2 × 2 patches.](assets/marvel/captain-america.jpg)](assets/marvel/captain-america.jpg?raw=1)

### Hulk · Captain America tiles

[![Hulk assembled from Captain America portraits, with two enlarged 2 × 2 patches.](assets/marvel/hulk.jpg)](assets/marvel/hulk.jpg?raw=1)

### Thor · Hulk tiles

[![Thor assembled from Hulk portraits, with two enlarged 2 × 2 patches.](assets/marvel/thor.jpg)](assets/marvel/thor.jpg?raw=1)

### Spider-Man · Thor tiles

[![Spider-Man assembled from Thor portraits, with two enlarged 2 × 2 patches.](assets/marvel/spider-man.jpg)](assets/marvel/spider-man.jpg?raw=1)

## How the link works

1. **Choose a place for the next portrait.** SDXL generates candidate portraits for each hero. We select five targets and a link cell in each 16 × 16 grid. The score favors a cell whose colors and neighboring edges fit the portrait that will appear inside it.
2. **Denoise all five mosaics together.** We adapt PhotoQuilt’s tiled denoising to SDXL. Ordinary tiles follow the colors of their region in the target while depicting the previous hero. This is how Thor reads as one portrait from far away and as hundreds of Hulk pictures up close.
3. **Guide one tile with the emerging mosaic.** During DDIM sampling, we assemble the tiles’ predicted clean images into a preview of each board. For example, the current Thor preview pulls the clean prediction of one tile inside Spider-Man toward it, first in color and then in finer detail. The last update lets SDXL finish the tile on its own.

[Method, prompts and link-cell measurements](outputs/joint_link16/README.md) · [Sampling code](outputs/joint_link16/generate.py)

## Reproduce the mosaics

Use Python 3.11, a CUDA-compatible PyTorch installation, and a GPU with 20 GB of memory. The first run needs access to the SDXL and CLIP checkpoints on Hugging Face. Run these commands from the repository root to generate the five mosaics in a fresh output directory.

```bash
python -m pip install -r requirements-sdxl.txt
bash outputs/joint_link16/run.sh outputs/reproduced
```

Allow about 70 minutes on a 20 GB A100 slice. The script writes five `*_4096.jpg` mosaics and the reference zoom film, `joint_link_zoom_out.mp4`, then checks the outputs against the saved reference hashes. The 38.7-second presentation edit and its five gallery stills are available above. [Reproduction details](outputs/joint_link16/README.md#reproduce-from-an-empty-directory) · [Reference hashes](outputs/joint_link16/expected.json)

## Credits

Our photomosaic backbone is *PhotoQuilt: Training-Free Arbitrary-Resolution Photomosaics via Bootstrapped Tiled Denoising* by Koorosh Roohi, Javad Rajabi, Andrew Fleet and Babak Taati. This project adapts the tiled sampler to SDXL and adds joint sampling across the five linked boards. CLIP ViT-B/32 scores candidate targets. [PhotoQuilt paper](https://arxiv.org/abs/2606.30968) · [Upstream code](https://github.com/KooroshRH/PhotoQuilt) · [License](LICENSE)
