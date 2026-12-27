#!/usr/bin/env python3
"""Render random BONES-SEED clips with the final policy in headless Newton GL.

Each selected clip is played once from its first state with the deterministic evaluator policy.
The camera stays in front of the robot, follows its yaw and position, and renders clean frames
without UI, text, reference ghosting, or overlays.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")[:100]


def choose_clips(library_path: Path, eval_path: Path | None, count: int, seed: int):
    library = json.loads(library_path.read_text())
    motions = library["motions"]
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(motions), size=count, replace=False)
    metrics = json.loads(eval_path.read_text()).get("per_clip_precise", {}) if eval_path else {}
    selected = []
    for number, index in enumerate(indices, 1):
        index = int(index)
        clip = motions[index]
        metric = metrics.get(clip["name"], {})
        selected.append({"video": number, "index": index, **clip, "evaluation": metric})
    return selected


def camera_pose(S):
    """Front-facing, horizon-stable camera following the robot's root position and yaw."""
    p = S[0][0].detach().cpu().numpy().astype(np.float64)
    R = S[1][0].detach().cpu().numpy().astype(np.float64)
    forward = R[:, 0].copy()
    forward[2] = 0.0
    norm = np.linalg.norm(forward)
    if norm < 1e-8:
        forward = np.array([1.0, 0.0, 0.0])
    else:
        forward /= norm
    left = np.array([-forward[1], forward[0], 0.0])
    eye = p + 2.45 * forward + 0.36 * left + np.array([0.0, 0.0, 0.48])
    target = p + np.array([0.0, 0.0, 0.02])
    return tuple(eye.tolist()), tuple(target.tolist())


def open_encoder(path: Path, width: int, height: int, fps: int):
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def write_frame(encoder, frame: np.ndarray, shape: tuple[int, int]):
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or tuple(frame.shape[:2]) != shape:
        got = None if frame is None else tuple(frame.shape)
        raise RuntimeError(f"Unexpected camera frame shape {got}; expected {shape + (3,)}")
    encoder.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=str(ROOT / "runs/seed0_5100steps/final.pt"))
    p.add_argument("--motion-dir", default=None)
    p.add_argument("--evaluation", default=str(ROOT / "runs/seed0_5100steps/full_evaluation.json"))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--videos", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=50)
    p.add_argument("--frame-limit", type=int, help="Development cap; omit for complete clips")
    p.add_argument("--only", type=int, nargs="+", help="Render only these selected video numbers")
    args = p.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.motion_dir is None:
        import torch as _torch
        _ck = _torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        _run_args = _ck["args"]
        _robot = _run_args.get("robot", "g1")
        _motion = Path(_run_args.get("motion_dir", f"data/bones_seed/{_robot}_50hz"))
        args.motion_dir = str(_motion if _motion.is_absolute() else ROOT / _motion)
    library_path = Path(args.motion_dir) / "library.json"
    eval_path = Path(args.evaluation) if args.evaluation else None
    selected = choose_clips(library_path, eval_path, args.videos, args.seed)
    manifest = {
        "seed": args.seed, "source_clips": 129514, "requested": args.videos,
        "width": args.width, "height": args.height, "fps": args.fps,
        "checkpoint": str(Path(args.checkpoint).resolve()), "videos": selected,
    }
    manifest_path = output_dir / "selection.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    from isaaclab.app import launch_simulation
    from isaaclab.visualizers import VisualizerCfg, WindowCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg
    import torch
    import mimicnow.networks as networks
    from mimicnow import start_state
    from mimicnow.compact_motion import CompactMotionLib
    from mimicnow.env import TrackingSim, make_sim
    from mimicnow.kinematics import RobotKinematics
    from mimicnow.mdp import GOAL_FRAME_DIM, MDP, OBS_DIM
    from mimicnow.networks import Policy
    from mimicnow.robot import default_joint_pos_list

    dev = "cuda:0"
    ck = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    arch, run_args = ck["architecture"], ck["args"]
    os.environ["MIMICNOW_ROBOT"] = run_args.get("robot", "g1")
    K, Hh = run_args["goal_frames"], run_args["hist"]
    start_gap = run_args.get("start_gap", 0.01)
    kin = RobotKinematics(dev)
    motion = CompactMotionLib(args.motion_dir, kin, dev, reserve_gib=2.)
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev))
    networks.AMP_DTYPE = None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pi = Policy(
        OBS_DIM, GOAL_FRAME_DIM * K, hist=Hh, hidden=tuple(arch["policy_hidden"]),
        encoder_hidden=arch.get("encoder_hidden"), action_prior=arch.get("action_prior", "off"),
        action_prior_rho=arch.get("action_prior_rho", 0.),
    ).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    pi.exact = True

    sim_cfg = make_sim(dev)
    sim_cfg.visualizer_cfgs = [
        VisualizerCfg(
            headless=True,
            window=WindowCfg(size=(args.width, args.height), fps=float(args.fps)),
            background_color=(0.035, 0.050, 0.075),
            enable_markers=False,
            enable_live_plots=False,
            backend=NewtonGLBackendCfg(
                enable_picking=False, enable_shadows=True, enable_sky=True,
                show_joints=False, show_contacts=False, show_collision=False,
                show_springs=False, show_inertia_boxes=False, show_com=False,
            ),
        )
    ]
    only = set(args.only or [])
    results = []
    with launch_simulation(sim_cfg, {"visualizer": ["newton_gl"]}), torch.no_grad():
        env = TrackingSim(sim_cfg, 1, motion, mdp, eval_mode=True)
        if start_gap:
            start_state.install(env, kin, start_gap)
        visualizer = env.sim.visualizers[0]
        for item in selected:
            if only and item["video"] not in only:
                continue
            started = time.monotonic()
            clip_id = item["index"]
            filename = f"video_{item['video']:02d}_{safe_name(item['name'])}.mp4"
            output = output_dir / filename
            frame = motion.clip_start[clip_id].reshape(1).to(dev)
            env.done_eval[:] = False
            env.failed_eval[:] = False
            env.reset(torch.arange(1, device=dev), frame)
            visualizer.reset()
            eye, target = camera_pose(env.state())
            visualizer.set_camera_view(eye, target)

            encoder = open_encoder(output, args.width, args.height, args.fps)
            frames = 0
            steps = 0
            ret = 0.0
            hist = None
            try:
                # First output frame is the exact reset state.
                write_frame(encoder, visualizer.render_rgb_array(), (args.height, args.width))
                frames += 1
                max_steps = int(motion.clip_len[clip_id].item()) - 1
                if args.frame_limit is not None:
                    max_steps = min(max_steps, args.frame_limit - 1)
                while steps < max_steps and not bool(env.done_eval[0]):
                    S = env.state()
                    o = mdp.obs(S, env.a_prev, env.xi, env.f)
                    if hist is None:
                        hist = o.unsqueeze(1).expand(-1, Hh, -1).clone()
                    else:
                        hist = torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
                    action = pi(hist, motion.goal(env.f, K))
                    out = env.step(action)
                    ret += float(out["r"][0].cpu())
                    steps += 1
                    eye, target = camera_pose(env.state())
                    visualizer.set_camera_view(eye, target)
                    write_frame(encoder, visualizer.render_rgb_array(), (args.height, args.width))
                    frames += 1
            finally:
                encoder.stdin.close()
                code = encoder.wait()
            if code:
                raise RuntimeError(f"ffmpeg failed for {output} with code {code}")
            record = {
                "video": item["video"], "index": clip_id, "name": item["name"],
                "archive_path": item["filename"], "output": filename,
                "reference_frames": item["resampled_frames"],
                "rendered_frames": frames, "physics_steps": steps,
                "seconds": (frames - 1) / args.fps,
                "failed": bool(env.failed_eval[0]), "complete_clip": steps == int(motion.clip_len[clip_id].item()) - 1,
                "render_s": time.monotonic() - started,
                "norm_return": ret / max(steps, 1) / 0.1,
                "evaluation_norm_return": item.get("evaluation", {}).get("norm_return"),
            }
            results.append(record)
            manifest["render_results"] = results
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            print(json.dumps(record), flush=True)

    manifest["completed"] = len(results)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output_dir": str(output_dir), "videos": len(results),
                      "total_frames": sum(r["rendered_frames"] for r in results)}), flush=True)


if __name__ == "__main__":
    main()
