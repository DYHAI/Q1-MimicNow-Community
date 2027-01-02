"""scripts/train.py --evaluate must score the run on the motion store it was trained on.

mimicnow/train.py writes args.json from the effective arguments (YAML + CLI overrides);
evaluate() used to rebuild the motion_dir from the YAML alone, so ``--motion-dir`` /
``--robot`` overrides on the command line (and a config without motion_dir) made the
evaluation read a different motion store than the training run.
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_train_script():
    spec = importlib.util.spec_from_file_location("scripts_train", ROOT / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _motion_dir_passed_to_evaluate(monkeypatch, tmp_path, config_text, trained_args):
    train = _load_train_script()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    if trained_args is not None:
        (run_dir / "args.json").write_text(json.dumps(trained_args), encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_text, encoding="utf-8")

    captured = {}

    class _Result:
        returncode = 0

    def _fake_run(command, **kwargs):
        captured["command"] = command
        return _Result()

    monkeypatch.setattr(train.subprocess, "run", _fake_run)
    train.evaluate(run_dir, config_path)
    command = captured["command"]
    return command[command.index("--motion-dir") + 1]


def test_evaluate_uses_motion_dir_the_run_was_trained_with(monkeypatch, tmp_path):
    # config says q1, CLI overrode it to g1: the saved args.json reflects the override
    motion_dir = _motion_dir_passed_to_evaluate(
        monkeypatch,
        tmp_path,
        "robot: q1\nmotion_dir: data/bones_seed/q1_50hz\n",
        {"robot": "g1", "motion_dir": "data/bones_seed/g1_50hz"},
    )
    assert motion_dir == "data/bones_seed/g1_50hz"


def test_evaluate_falls_back_to_config_when_args_json_is_absent(monkeypatch, tmp_path):
    motion_dir = _motion_dir_passed_to_evaluate(
        monkeypatch,
        tmp_path,
        "motion_dir: data/custom_store\n",
        None,
    )
    assert motion_dir == "data/custom_store"
