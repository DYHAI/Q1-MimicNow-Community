#!/usr/bin/env python3
"""Retarget the prepared 29-DoF G1 BONES-SEED store to QyroTech Q1 (22 DoF).

The transform is deterministic and clip-local:

* pelvis XY is expressed relative to the clip's first frame and scaled by the Q1/G1 nominal
  height ratio; Z is scaled around the nominal pelvis heights and floored above the ground;
* root orientation and angular velocity are preserved;
* the 22 Q1 joints with matching G1 names are copied and clipped to the Q1 XML limits;
* Q1 world linear velocity and joint velocities are recomputed from the retargeted trajectory.

Input/output state layout (float32):
  position 3, rotation matrix 9, world linear velocity 3, world angular velocity 3,
  joint position 22, joint velocity 22 = 62 columns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

G1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
Q1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
)

G1_WIDTH = 76
Q1_WIDTH = 62
G1_HOME_HEIGHT = 0.76
Q1_HOME_HEIGHT = 0.42


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def q1_limits(xml_path: Path):
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    lo, hi = [], []
    for name in Q1_JOINT_NAMES:
        jid = model.joint(name).id
        lower, upper = model.jnt_range[jid]
        lo.append(float(lower))
        hi.append(float(upper))
    return np.asarray(lo, np.float32), np.asarray(hi, np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=str(ROOT / "data/bones_seed/g1_50hz"))
    p.add_argument("--output", default=str(ROOT / "data/bones_seed/q1_50hz"))
    p.add_argument("--q1-xml", default=str(ROOT / "data/q1_description/xml/q1_v3_mc_without_scene.xml"))
    p.add_argument("--height-scale", type=float, default=(Q1_HOME_HEIGHT / G1_HOME_HEIGHT))
    p.add_argument("--min-root-height", type=float, default=0.09)
    args = p.parse_args()

    source, output = Path(args.input), Path(args.output)
    library = json.loads((source / "library.json").read_text())
    source_states = np.load(source / "states.npy", mmap_mode="r")
    if source_states.shape[1] != G1_WIDTH:
        raise ValueError(f"Expected a 76-column G1 motion store, got {source_states.shape}")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "states.npy").exists() or (output / "library.json").exists():
        p.error("Output already contains a prepared store")
    target = np.lib.format.open_memmap(output / "states.npy", mode="w+", dtype=np.float32,
                                       shape=(len(source_states), Q1_WIDTH))

    g1_index = {name: i for i, name in enumerate(G1_JOINT_NAMES)}
    selected = np.asarray([g1_index[name] for name in Q1_JOINT_NAMES], np.int64)
    lo, hi = q1_limits(Path(args.q1_xml))
    scale = float(args.height_scale)
    dt = 0.02
    clipped_values = 0
    z_floor_values = 0
    started = time.monotonic()

    for number, clip in enumerate(library["motions"]):
        a, b = clip["start"], clip["end_inclusive"] + 1
        row = np.asarray(source_states[a:b], dtype=np.float32)
        n = len(row)
        root_p = row[:, :3]
        out = np.empty((n, Q1_WIDTH), dtype=np.float32)
        original_p = root_p.copy()
        out[:, 0:2] = (original_p[:, 0:2] - original_p[0, 0:2]) * scale
        z = Q1_HOME_HEIGHT + (original_p[:, 2] - G1_HOME_HEIGHT) * scale
        floor = z < args.min_root_height
        z_floor_values += int(floor.sum())
        out[:, 2] = np.maximum(z, args.min_root_height)
        out[:, 3:12] = row[:, 3:12]
        out[:, 12:15] = np.gradient(out[:, 0:3], dt, axis=0)
        out[:, 15:18] = row[:, 15:18]
        q_source = row[:, 18:47][:, selected]
        q = np.clip(q_source, lo, hi)
        clipped_values += int(np.any(np.abs(q - q_source) > 1e-7, axis=1).sum())
        out[:, 18:40] = q
        out[:, 40:62] = np.gradient(q, dt, axis=0)
        target[a:b] = out
        if number % 5000 == 0:
            print(json.dumps({"clips": number, "frames": b, "seconds": time.monotonic() - started}), flush=True)
    target.flush()
    del target

    q1_motions = []
    for clip in library["motions"]:
        q1_motions.append({
            "name": clip["name"], "filename": clip["filename"], "source_frames": clip["source_frames"],
            "resampled_frames": clip["resampled_frames"], "start": clip["start"],
            "end_inclusive": clip["end_inclusive"], "sha256": clip.get("sha256"),
        })
    q1_library = {
        "dataset": "bones-studio/seed", "revision": library.get("revision"),
        "source_motion_library_sha256": sha256(source / "library.json"),
        "source_fps": library.get("source_fps", 120.0), "control_fps": 50,
        "robot": "q1", "joint_names": list(Q1_JOINT_NAMES),
        "num_frames": len(source_states), "motion_count": len(q1_motions),
        "state_width": Q1_WIDTH, "dtype": "float32",
        "retarget": {
            "method": "clip-local proportional root scaling + same-name joint retarget",
            "height_scale": scale, "g1_home_height": G1_HOME_HEIGHT, "q1_home_height": Q1_HOME_HEIGHT,
            "min_root_height": args.min_root_height, "dropped_g1_joints": sorted(set(G1_JOINT_NAMES) - set(Q1_JOINT_NAMES)),
            "clipped_clip_frames": clipped_values, "z_floor_frames": z_floor_values,
        },
        "states_sha256": sha256(output / "states.npy"),
        "motions": q1_motions,
    }
    (output / "library.json").write_text(json.dumps(q1_library, indent=2) + "\n")
    print(json.dumps({k: v for k, v in q1_library.items() if k != "motions"}), flush=True)


if __name__ == "__main__":
    main()
