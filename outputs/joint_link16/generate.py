"""Stage 2: sample all five boards jointly, synchronising every link cell with its child board.

All 1,280 ordinary tiles and the five link tiles advance through the same 12 DDIM
timesteps together. After each update, every board's current clean predictions (x0)
are decoded to a cheap preview of the whole board, reduced to one 1,024 px image and
encoded by the SDXL VAE. The link tile of the parent board is then pulled toward that
encoding in x0 space and re-noised with its own predicted noise (Tweedie
synchronisation, cf. SyncTweedies and Generative Powers of Ten). Because the five
boards form a cycle, every link preview contains the previous link tile, so the
cycle is resolved jointly rather than in sequence.

A control arm samples the same link tiles with the same prompt, seed and start, but
without synchronisation. The ordinary tiles do not depend on either arm.
"""
import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from sdxl.hero_cycle import Tail
from sdxl.run_sdxl_mosaic import _configure_determinism, _load_pipeline
from outputs.joint_link16 import recipe as R


def encode_condition(pipe, prompt, negative):
    pos, neg, pooled, npooled = pipe.encode_prompt(prompt=prompt, negative_prompt=negative, device="cuda",
                                                   do_classifier_free_guidance=True)
    ids = pipe._get_add_time_ids((1024, 1024), (0, 0), (1024, 1024), dtype=pos.dtype,
                                 text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim).cuda()
    return dict(encoder_hidden_states=torch.cat([neg, pos]),
                added_cond_kwargs=dict(text_embeds=torch.cat([npooled, pooled]), time_ids=torch.cat([ids, ids])))


class Entry:
    """One tile's sampling state."""
    def __init__(self, board, index, kind, key, seed, z, clean=None, mask=None, flat=False):
        self.board, self.index, self.kind, self.key, self.seed = board, index, kind, key, seed
        self.z, self.clean, self.mask, self.flat = z, clean, mask, flat
        self.x0 = None


@torch.no_grad()
def board_preview(pipe, x0s, pool):
    """Decode a board's 256 clean predictions at reduced size and encode the 1,024 px board."""
    vae = pipe.vae
    canvas = torch.zeros(1, 3, 1024, 1024, device="cuda", dtype=torch.float32)
    step = 16 if pool >= 4 else 4
    for start in range(0, 256, step):
        batch = torch.cat([x0s[i] for i in range(start, start + step)]).float()
        batch = F.avg_pool2d(batch, pool) if pool > 1 else batch
        images = vae.decode(batch / vae.config.scaling_factor, return_dict=False)[0].clamp(-1, 1)
        thumbs = F.interpolate(images, size=(R.REF, R.REF), mode="area")
        for k, i in enumerate(range(start, start + step)):
            r, c = divmod(i, R.GRID)
            canvas[..., r * R.REF:(r + 1) * R.REF, c * R.REF:(c + 1) * R.REF] = thumbs[k]
    return vae.encode(canvas).latent_dist.mode() * vae.config.scaling_factor


def synchronise(x0, y, low, full):
    lx, ly = R.lowpass(x0, R.GRID), R.lowpass(y, R.GRID)
    return x0.float() + low * (ly - lx) + full * ((y - ly) - (x0.float() - lx))


@torch.inference_mode()
def main(out, record_board=None, tile_rule="varied", bright="mask"):
    _configure_determinism(True)
    torch.manual_seed(0)
    targets = R.read_json(out / "targets.json")["targets"]
    assert [t["hero"] for t in targets] == list(R.HEROES)
    images = [R.open_rgb(out / t["png"]) for t in targets]
    latents = [load_file(str((out / t["png"]).with_suffix(".safetensors")))["latents"] for t in targets]
    for t in targets:
        assert R.digest((out / t["png"]).with_suffix(".safetensors")) == t["latent_sha256"]

    # Link placement uses the two targets only, so it is fixed before sampling.
    slots, placement = [], []
    for j in range(5):
        rows = R.link_costs(images[j], images[j - 1])
        best = min(rows, key=lambda r: r["score"])
        slots.append(best["index"])
        placement.append(dict(parent=R.HEROES[j], child=R.HEROES[j - 1], row=best["index"] // 16 + 1,
                              column=best["index"] % 16 + 1, **{k: best[k] for k in ("score", "border", "target")}))
    print("slots", slots, flush=True)

    cfg = R.config()
    pipe = _load_pipeline(cfg, True)
    pipe.maybe_free_model_hooks()
    pipe.remove_all_hooks()
    pipe.text_encoder.to("cuda"); pipe.text_encoder_2.to("cuda")

    specs, prompts = {}, {}
    for j in range(5):
        tile_hero = R.HEROES[j - 1]
        for i in range(256):
            if i == slots[j]:
                continue
            if tile_rule == "single":   # one tile prompt per hero, no background/ordinary split
                flat, p = False, R.TILE_PROMPT[tile_hero]
                prompts[flat, p] = (p, R.TILE_NEGATIVE)
            else:
                flat, p = R.tile_spec(tile_hero, i, R.cell(images[j], i))
                prompts[flat, p] = (p, R.SCENE_NEGATIVE if flat else "")
            specs[j, i] = (flat, p)
        child = R.TARGETS[tile_hero]
        prompts["link", j] = (child["prompt"], child["negative"])
    conditions = {key: encode_condition(pipe, *value) for key, value in prompts.items()}
    pipe.text_encoder.to("cpu"); pipe.text_encoder_2.to("cpu")
    pipe.unet.to("cuda"); pipe.vae.to("cuda")
    torch.cuda.empty_cache()

    tail = Tail(pipe.scheduler, R.STEPS)
    t0 = tail.times[:1]
    entries = []
    for j in range(5):
        canvas = F.interpolate(latents[j].cuda().float(), size=(2048, 2048), mode="bicubic", align_corners=False).half()
        for i in range(256):
            r, c = divmod(i, R.GRID)
            if i == slots[j]:
                child = latents[j - 1].cuda()
                for kind in ("link", "control"):
                    seed = R.LINK_SEED + j
                    eps = torch.randn(child.shape, dtype=child.dtype, generator=torch.Generator().manual_seed(seed)).cuda()
                    entries.append(Entry(j, i, kind, ("link", j), seed, pipe.scheduler.add_noise(child, eps, t0)))
                    entries[-1].base, entries[-1].eps = child, eps
                continue
            flat, _ = specs[j, i]
            ref = R.cell(images[j], i)
            clean = canvas[..., r * 128:(r + 1) * 128, c * 128:(c + 1) * 128].contiguous()
            mask = R.weight(ref).cuda()
            highlight = None
            if bright == "coarse":   # flare fix: no raw upscaled latent in bright areas (see flare_test.py)
                highlight, mask = mask, torch.zeros_like(mask)
            if flat:
                _, contrast, _ = R.properties(ref)
                mask = mask * min(1., max(0., (contrast - .035) / .12))
                base = torch.lerp(R.lowpass(clean, 1), clean.float(), mask) * .65
            else:
                base = torch.lerp(R.lowpass(clean, 2), clean.float(), mask)
            seed = R.TILE_SEED + 1000 * j + i
            eps = torch.randn(clean.shape, dtype=clean.dtype, generator=torch.Generator().manual_seed(seed)).cuda()
            entries.append(Entry(j, i, "tile", specs[j, i], seed, pipe.scheduler.add_noise(base.to(clean.dtype), eps, t0),
                                 clean, mask, flat))
            entries[-1].base, entries[-1].eps = base.to(clean.dtype), eps
            entries[-1].highlight = highlight
    ordinary = [e for e in entries if e.kind == "tile"]
    links = {e.board: e for e in entries if e.kind == "link"}
    controls = [e for e in entries if e.kind == "control"]
    assert len(ordinary) == 1275 and len(links) == 5

    # Resume from the last completed update, if any.
    ckpt = out / "sampling_state.safetensors"
    start = 0
    if ckpt.exists():
        state = load_file(str(ckpt))
        start = int(state.pop("completed").item())
        for e in entries:
            e.z = state[f"{e.kind}_{e.board}_{e.index}"].cuda()
        print("resumed after update", start, flush=True)

    # Optional record of one board for visualisation: start, then x_t and x0 at every update.
    recorded = [e for e in entries if e.board == record_board and e.kind != "control"]
    if recorded:
        assert start == 0, "recording needs a fresh run"
        rec_dir = out / f"record_board_{record_board}"
        rec_dir.mkdir(exist_ok=True)
        save_file({**{f"base_{e.index:03d}": e.base.cpu().contiguous() for e in recorded},
                   **{f"eps_{e.index:03d}": e.eps.cpu().contiguous() for e in recorded}}, str(rec_dir / "start.safetensors"))
    for e in entries:
        e.base = e.eps = None

    log, began = [], time.time()
    for k in range(start, R.STEPS):
        t = tail.times[k]
        alpha, previous = tail.alphas[int(t)]
        scale = R.CFG_EARLY if k < R.CFG_SWITCH else R.CFG_LATE

        snapshot = {f"z_{e.index:03d}": e.z.cpu().contiguous() for e in recorded}

        def predict(e):
            u, v = pipe.unet(torch.cat([e.z, e.z]), t, **conditions[e.key], return_dict=False)[0].chunk(2)
            return u + scale * (v - u)

        for n, e in enumerate(ordinary):
            eps = predict(e)
            z_next, x0 = tail.step(eps, t, e.z)
            if k in R.LATE:
                delta = e.clean.float() - x0.float()
                shift = torch.lerp(R.lowpass(delta, 1 if e.flat else 4), 1.5 * R.lowpass(delta, 16), e.mask)
                if e.highlight is not None:   # coarse pull, stronger in bright areas
                    shift = shift * (1 + R.BRIGHT_GAIN * e.highlight)
                z_next = (z_next.float() + float(previous) ** .5 * R.LATE[k] * shift).to(e.z.dtype)
            e.x0, e.z = x0.half(), z_next
            if (n + 1) % 255 == 0:
                print(f"update {k + 1}/{R.STEPS}: {n + 1}/1275 tiles, {time.time() - began:.0f}s", flush=True)
        for e in controls:
            e.z = tail.step(predict(e), t, e.z)[0]
        link_eps = {}
        for j, e in links.items():
            link_eps[j] = predict(e)
            e.x0 = tail.step(link_eps[j], t, e.z)[1].half()
        record = dict(update=k + 1, t=int(t), low=R.SYNC_LOW[k], full=R.SYNC_FULL[k])
        if R.SYNC_LOW[k] or R.SYNC_FULL[k]:
            pool = R.PREVIEW_POOL[k]
            previews = {}
            for b in range(5):
                x0s = {e.index: e.x0 for e in ordinary if e.board == b}
                x0s[slots[b]] = links[b].x0
                previews[b] = board_preview(pipe, x0s, pool)
            gaps = []
            for j, e in links.items():
                y = previews[j - 1 if j else 4]
                gaps.append(float((y - e.x0.float()).abs().mean()))
                x0 = synchronise(e.x0, y, R.SYNC_LOW[k], R.SYNC_FULL[k])
                if j == record_board:
                    snapshot["synced_link_x0"] = x0.half().cpu().contiguous()
                e.z = (previous ** .5 * x0 + (1 - previous) ** .5 * link_eps[j]).to(e.z.dtype)
            record.update(preview_pool=pool, latent_gap_before_sync=gaps)
        else:
            for j, e in links.items():
                e.z = (previous ** .5 * e.x0.float() + (1 - previous) ** .5 * link_eps[j]).to(e.z.dtype)
        if recorded:
            snapshot.update({f"x0_{e.index:03d}": e.x0.cpu().contiguous() for e in recorded})
            save_file(snapshot, str(rec_dir / f"update_{k + 1:02d}.safetensors"))
        record["seconds"] = time.time() - began
        log.append(record)
        print(record, flush=True)
        state = {f"{e.kind}_{e.board}_{e.index}": e.z.cpu().contiguous() for e in entries}
        state["completed"] = torch.tensor(k + 1)
        save_file(state, str(ckpt.with_suffix(".tmp")))
        ckpt.with_suffix(".tmp").replace(ckpt)

    # Final latents: one file per board plus both link arms.
    boards = []
    for j in range(5):
        tensors = {f"tile_{e.index:03d}": e.z.cpu().contiguous() for e in ordinary if e.board == j}
        tensors["link"] = links[j].z.cpu().contiguous()
        tensors["control"] = next(e for e in controls if e.board == j).z.cpu().contiguous()
        path = out / f"board_{j}_{R.HEROES[j]}.safetensors"
        save_file(tensors, str(path))
        tiles = [dict(index=e.index, seed=e.seed, scene=e.key[0], prompt=e.key[1]) for e in ordinary if e.board == j]
        boards.append(dict(subject=R.HEROES[j], tile_subject=R.HEROES[j - 1], file=path.name, sha256=R.digest(path),
                           slot=slots[j], link_seed=links[j].seed, link_prompt=prompts["link", j][0], tiles=tiles))
    R.write_json(out / "generation.json", dict(
        model=cfg.model_id, revision=cfg.revision, tile_rule=tile_rule, bright_rule=bright, grid=R.GRID, updates=R.STEPS, start_timestep=int(tail.times[0]),
        sync_low=R.SYNC_LOW, sync_full=R.SYNC_FULL, preview_pool=R.PREVIEW_POOL, placement=placement, boards=boards,
        samples=dict(ordinary_tiles=len(ordinary), link_tiles=5, control_link_tiles=5, selection="none: one draw per cell"),
        log=log, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))
    ckpt.unlink()
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--tiles", choices=("varied", "single"), default="varied",
                        help="varied: pose/light/background rule (run, run_v2); single: one tile prompt per hero")
    parser.add_argument("--bright", choices=("mask", "coarse"), default="mask",
                        help="mask: keep the upscaled target latent in bright areas (run..run_v4); "
                             "coarse: flare fix, coarse guidance with BRIGHT_GAIN instead")
    parser.add_argument("--record-board", type=int, default=None, help="save every update of this board (0-4)")
    args = parser.parse_args()
    main(args.out, args.record_board, args.tiles, args.bright)
