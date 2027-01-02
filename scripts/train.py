#!/usr/bin/env python3
"""Train MimicNow from a YAML config, optionally evaluate the hand-in checkpoint.

  python scripts/train.py --config configs/mimicnow.yaml --seed 0 --run-dir runs/<name> \
      [--max-wall-seconds 900] [--cache-dir runs/code_cache] [--evaluate]

The process clock starts before argparse, YAML, Torch, CUDA, data or simulator imports: the budget covers
initialization, compilation, CUDA-graph capture and saving final.pt. Compile caches (Inductor, Triton, CUDA, Warp)
live in --cache-dir; a populated cache makes later runs start faster. With --evaluate, scripts/evaluate.py scores
final.pt on the whole benchmark afterwards (output final_evaluation.json, log final_evaluation.log).
"""
# The clock starts before any heavy import.
import time
PROCESS_START = time.monotonic()

import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def yaml_to_argv(config):
    """YAML mapping -> argparse flags of mimicnow/train.py (booleans as --flag / --no-flag)."""
    argv = []
    for key, value in config.items():
        if isinstance(value, bool):
            argv.append(("--" if value else "--no-") + key)
        elif isinstance(value, list):
            argv += ["--" + key, *map(str, value)]
        else:
            argv += ["--" + key, str(value)]
    return argv


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-wall-seconds", type=float, default=900)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cache-dir", help="Persistent compile caches (default: <run-dir>/code_cache)")
    p.add_argument("--evaluate", action="store_true", help="Evaluate final.pt with scripts/evaluate.py after training")
    p.add_argument("--iterations", type=int, help="Override the config's iteration cap")
    p.add_argument("--init-policy", help="Warm-start the policy from an evaluation checkpoint")
    p.add_argument("--start-iteration", type=int,
                   help="Completed iterations before this run (default: checkpoint iteration)")
    p.add_argument("--initial-sim-steps", type=int,
                   help="Completed simulator environment steps (default: checkpoint sim_steps)")
    p.add_argument("--checkpoint-seconds", type=float, nargs="*",
                   help="Save intermediate at_XXXXs.pt checkpoints at these process times")
    p.add_argument("--robot", choices=("q1", "g1"), help="Override the config's robot profile")
    p.add_argument("--motion-dir", help="Override the config's prepared motion store")
    p.add_argument("--schedule-wall-seconds", type=float,
                   help="Map the paper-style time schedule onto this fixed-iteration run")
    p.add_argument("--schedule-end-iteration", type=int,
                   help="Final iteration of the mapped paper-style time schedule")
    args = p.parse_args()
    run_dir = Path(args.run_dir).resolve()
    if (run_dir / "final.pt").exists():
        p.error("The run directory already holds a trained policy; use a new one")
    if args.evaluate:
        # Training in its own process (its clock starts there), then the evaluation in another: each has the GPU.
        child = [sys.executable, str(Path(__file__).resolve()), *(a for a in sys.argv[1:] if a != "--evaluate")]
        result = subprocess.run(child)
        if result.returncode:
            raise SystemExit(result.returncode)
        evaluate(run_dir, args.config)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config).resolve()
    cache = Path(args.cache_dir).resolve() if args.cache_dir else run_dir / "code_cache"
    cache.mkdir(parents=True, exist_ok=True)
    for key, sub in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"),
                     ("CUDA_CACHE_PATH", "cuda"), ("WARP_CACHE_PATH", "warp")]:
        os.environ[key] = str(cache / sub)
    os.environ["MIMICNOW_PROCESS_START"] = str(PROCESS_START)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    # Optional local compiler toolchain (gcc and Python headers for Triton / Inductor) when the system has none.
    toolchain = ROOT / ".toolchain/root/usr"
    if toolchain.exists():
        os.environ["PATH"] = str(toolchain / "bin") + os.pathsep + os.environ["PATH"]
        os.environ["LD_LIBRARY_PATH"] = str(toolchain / "lib/x86_64-linux-gnu") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["C_INCLUDE_PATH"] = os.pathsep.join([str(toolchain / "include"), str(toolchain / "include/python3.12"),
            str(toolchain / "include/x86_64-linux-gnu/python3.12"), os.environ.get("C_INCLUDE_PATH", "")])
        os.environ["CC"] = str(toolchain / "bin/gcc")
        os.environ["CXX"] = str(toolchain / "bin/g++")
    os.chdir(ROOT)  # relative paths of the config (data, curricula) are repository paths
    import yaml
    import warp as wp
    wp.config.kernel_cache_dir = str(cache / "warp")
    config = yaml.safe_load(config_path.read_text()) or {}
    if args.iterations is not None:
        config["iterations"] = args.iterations
    if args.init_policy:
        import torch
        checkpoint_path = Path(args.init_policy).resolve()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("checkpoint_type") != "evaluation" or "pi" not in checkpoint:
            p.error("--init-policy expects an evaluation checkpoint with policy weights")
        config["init_policy"] = str(checkpoint_path)
        if args.start_iteration is None:
            config["start_iteration"] = int(checkpoint.get("iteration", 0))
        if args.initial_sim_steps is None:
            config["initial_sim_steps"] = int(checkpoint.get("sim_steps", 0))
    if args.start_iteration is not None:
        config["start_iteration"] = args.start_iteration
    if args.initial_sim_steps is not None:
        config["initial_sim_steps"] = args.initial_sim_steps
    if args.checkpoint_seconds is not None:
        config["checkpoint_seconds"] = args.checkpoint_seconds
    if args.robot is not None:
        config["robot"] = args.robot
    if args.motion_dir is not None:
        config["motion_dir"] = args.motion_dir
    if args.schedule_wall_seconds is not None:
        config["schedule_wall_seconds"] = args.schedule_wall_seconds
    if args.schedule_end_iteration is not None:
        config["schedule_end_iteration"] = args.schedule_end_iteration
    argv = [str(ROOT / "mimicnow/train.py"), *yaml_to_argv(config), "--seed", str(args.seed),
            "--log_dir", str(run_dir), "--max_wall_seconds", str(args.max_wall_seconds)]
    sys.argv = argv
    try:
        runpy.run_path(argv[0], run_name="__main__")
    finally:
        # Training and checkpointing are done (or raised): stop the compiler worker pools now instead of waiting
        # in Torch's exit handler. Nothing that training computed is changed by this.
        if "torch" in sys.modules:
            try:
                from mimicnow.compiler_cleanup import shutdown_inductor_workers
                shutdown_inductor_workers()
            except Exception as exc:
                print(f"compiler worker shutdown failed ({type(exc).__name__}: {exc}); Torch's exit handling applies",
                      flush=True)


def evaluate(run_dir, config_path):
    """Score final.pt with scripts/evaluate.py on the benchmark the run was trained on."""
    import yaml
    from mimicnow.config import build_parser
    config = yaml.safe_load(Path(config_path).read_text()) or {}
    # mimicnow/train.py writes args.json from the effective arguments: the YAML config
    # plus the CLI overrides of this script (--robot, --motion-dir, ...). Use that, so
    # the evaluation runs on the motion store the policy was actually trained on.
    args_path = run_dir / "args.json"
    trained_args = json.loads(args_path.read_text(encoding="utf-8")) if args_path.exists() else {}
    motion_dir = trained_args.get("motion_dir") or config.get("motion_dir") or build_parser().get_default("motion_dir")
    command = [sys.executable, str(ROOT / "scripts/evaluate.py"), "--motion-dir", motion_dir,
               "--checkpoint", str(run_dir / "final.pt"), "--output", str(run_dir / "final_evaluation.json")]
    with (run_dir / "final_evaluation.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    print(f"evaluation of {run_dir / 'final.pt'}: return code {result.returncode}, "
          f"{run_dir / 'final_evaluation.json'}", flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
