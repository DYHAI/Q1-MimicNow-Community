#!/usr/bin/env python3
"""Generate the collidable body-pair list for the selected robot MJCF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    from mimicnow.robot import MJCF_PATH

    model = mujoco.MjModel.from_xml_path(MJCF_PATH)
    bodies = []
    for g in range(model.ngeom):
        if model.geom_contype[g] or model.geom_conaffinity[g] or model.geom_group[g] == 4:
            name = model.body(model.geom_bodyid[g]).name
            if name not in bodies:
                bodies.append(name)
    pairs = []
    for i, a in enumerate(bodies):
        aid = model.body(a).id
        parent = model.body_parentid[aid]
        for b in bodies[i + 1:]:
            bid = model.body(b).id
            # The simulator excludes directly connected articulation links by default.
            if model.body_parentid[bid] == aid or parent == bid:
                continue
            pairs.append([a, b])
    payload = {
        "description": "Every pair of bodies with collision geoms, excluding direct parent-child links.",
        "source_mjcf": str(MJCF_PATH),
        "pairs": pairs,
    }
    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"bodies": len(bodies), "pairs": len(pairs), "out": str(out)}))


if __name__ == "__main__":
    main()
