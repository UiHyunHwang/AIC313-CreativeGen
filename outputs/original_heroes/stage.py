"""Run one joint_link16 stage with the original-hero recipe:  python -m outputs.original_heroes.stage <stage> <out>"""
import sys
from pathlib import Path

from outputs.original_heroes import recipe

recipe.apply()
stage, out = sys.argv[1], Path(sys.argv[2])
if stage == "targets":
    from outputs.joint_link16 import targets
    targets.main(out)
elif stage == "generate":
    from outputs.joint_link16 import generate
    generate.main(out, record_board=0)
elif stage == "render":
    from outputs.joint_link16 import render
    render.main(out)
else:
    raise SystemExit(f"unknown stage {stage}")
