"""Stage 4: check every recorded digest and the measured link and loop properties.

With --reference (default: expected.json), also check that the run reproduces the
submitted run byte for byte: target latents, link slots, board latents, overviews, video.
"""
import argparse
from pathlib import Path

from outputs.joint_link16 import recipe as R


def main(out, reference=None):
    targets = R.read_json(out / "targets.json")["targets"]
    for t in targets:
        latent = (out / t["png"]).with_suffix(".safetensors")
        assert R.digest(latent) == t["latent_sha256"], t["hero"]
    gen = R.read_json(out / "generation.json")
    for b in gen["boards"]:
        assert R.digest(out / b["file"]) == b["sha256"], b["file"]
        assert len(b["tiles"]) == 255 and b["slot"] not in {t["index"] for t in b["tiles"]}
    report = R.read_json(out / "render.json")
    assert R.digest(out / report["video"]["file"]) == report["video"]["sha256"]
    for h, sha in report["overview_sha256"].items():
        assert R.digest(out / f"{h}_overview.png") == sha, h
    for leg in report["video"]["legs"]:
        assert leg["start_vs_hold_mae"] == 0 and leg["end_vs_hold_mae"] == 0, leg
    for link in report["links"]:
        assert link["link_vs_child_mae"]["256px"] < link["control_vs_child_mae"]["256px"], link
    print("verified: targets, 5 boards, video, overviews, seamless leg boundaries, links closer than control")
    if reference:
        ref = R.read_json(reference)
        assert {t["hero"]: dict(seed=t["seed"], latent_sha256=t["latent_sha256"]) for t in targets} == ref["targets"]
        assert [b["slot"] for b in gen["boards"]] == ref["slots"]
        assert {b["file"]: b["sha256"] for b in gen["boards"]} == ref["boards"]
        assert report["overview_sha256"] == ref["overviews"]
        assert report["video"]["sha256"] == ref["video_sha256"]
        print("reproduced: identical to", reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, default=R.ROOT / "expected.json",
                        help="digests of the submitted run; pass '' to skip")
    args = parser.parse_args()
    main(args.out, args.reference if str(args.reference) else None)
