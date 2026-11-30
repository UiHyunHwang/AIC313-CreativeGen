"""Stage 4: check every recorded digest and the measured link and loop properties."""
import argparse
from pathlib import Path

from outputs.joint_link16 import recipe as R


def main(out):
    targets = R.read_json(out / "targets.json")["targets"]
    for t in targets:
        latent = (out / t["png"]).with_suffix(".safetensors")
        assert R.digest(latent) == t["latent_sha256"], t["hero"]
        fixed = R.TARGETS[t["hero"]]
        if t["seed"] == fixed["seed"]:      # the original targets must also match their recorded latents
            assert t["latent_sha256"] == fixed["expected_latent_sha256"], t["hero"]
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
