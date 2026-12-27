#!/usr/bin/env python3
"""Build the compact Q1 assets used by website/.

The browser viewer needs three things:

* the Q1 visual model (meshes and primitive geoms), packed into one binary;
* selected 50 Hz Q1 reference motions, packed as position + quaternion + 22 joints;
* enough evaluation metadata to label clips honestly, including real failures.

By default this exports the same 44 "showcase" motions used by the MimicNow website,
retargeted to Q1, grouped into the same six categories.  Passing ``--evaluation`` adds
the real full-library result, moves the failed showcase clips into the failure group,
and fills the failure group with representative clips from the full evaluated library.

    python tools/export_website_assets.py
    python tools/export_website_assets.py \
        --evaluation runs/q1_seed0_5100steps_v4/full_evaluation.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML = ROOT / "data/q1_description/xml/q1_v3_mc_without_scene.xml"
MOTION_DIR = ROOT / "data/bones_seed/q1_50hz"
OUT_DIR = ROOT / "website/assets"
CONTROL_FPS = 50
STATE_WIDTH = 62
WEB_STRIDE = 30  # root xyz, root quaternion xyzw, 22 hinge angles, visual ground-clearance lift
GROUND_CLEARANCE_EPS_M = 0.005

# The six groups and motion names mirror the curated MimicNow browser demo.  Every name
# exists in BONES-SEED; labels are translated for the Chinese Q1 page.
SHOWCASE = [
    ("翻腾与落地", "Flips & rolls", [
        ("flip_360_002__A304", "前空翻 360°"),
        ("flip_360_hero_landing_001__A304", "前空翻 360° · 英雄落地"),
        ("flip_180_R_001__A304", "前空翻 180°"),
        ("flip_090_002__A304", "前空翻 90°"),
    ]),
    ("旋转与跳跃", "Spins & jumps", [
        ("fire_in_the_hole_180_R_002__A474", "Fire in the hole 180°"),
        ("fire_in_the_hole_270_R_001__A474", "Fire in the hole 270°"),
        ("fire_in_the_hole_360_R_003__A475", "Fire in the hole 360°"),
        ("fancy_spin_R_001__A431", "花式旋转"),
        ("turn_jump_360_002__A054_M", "转体跳 360°"),
        ("broad_jump_002__A359", "双脚立定跳远"),
        ("jump_001__A036", "原地起跳"),
        ("jumping_rope_001__A438", "跳绳"),
        ("skipping_R_001__A360_M", "轻跳"),
    ]),
    ("地面动作与起身", "Floor & stand-ups", [
        ("faint_stand_up_lying_R_001__A492", "倒地后站起"),
        ("stand_up_lying_R_002__A475", "仰卧起身"),
        ("stand_up_lying_stomach_R_002__A472", "俯卧起身"),
        ("stand_up_lying_side_R_002__A472", "侧卧起身"),
        ("crossed_legs_R_001__A432", "盘腿坐"),
        ("dozing_cross_legged_R_001__A428", "盘腿打盹"),
        ("fetal_position_R_001__A429_M", "蜷缩姿势"),
        ("push_up_loop_001__A359", "俯卧撑"),
        ("elbow_plank_003__A360", "肘撑平板"),
        ("kneeling_start_003__A186", "跪姿"),
    ]),
    ("舞蹈", "Dance", [
        ("moonwalk_R_001__A533", "太空步"),
        ("dance_hiphop_running_man_R_001__A313", "Running man"),
        ("dance_hiphop_wutang_R_101__A313", "Hip-hop：Wu-Tang"),
        ("dance_hiphop_bart_simpson_R_001__A311", "Hip-hop：Bart Simpson"),
        ("victory_dance_brick_brick_slide_slide_R_003__A309", "Brick, brick, slide"),
        ("dance_latino_salsa_step_360_R_002__A325", "萨尔萨转体 360°"),
        ("dance_retro_twist_step_R_fast_002__A315", "复古扭扭舞"),
        ("egypt_dance_R_001__A168", "埃及舞"),
        ("lasso_dance_R_001__A276", "套索舞"),
        ("dance_freedom_wheels_001__A467", "Freedom wheels"),
        ("ninja_style_003__A467", "忍者风格"),
    ]),
    ("运动与对抗", "Sports", [
        ("scissor_kick_R_002__A362", "剪刀踢"),
        ("shadow_boxing_R_001__A362", "空击拳"),
        ("squat_001__A362", "深蹲"),
        ("m_cheering_stadium_002__A041", "体育场欢呼"),
    ]),
    ("行走与跑动", "Everyday", [
        ("walk_forward_stop_002__A041", "行走并停下"),
        ("walk_hands_on_back_loop_001__A182", "背手行走"),
        ("jog_ff_loop_180_R_001__A050", "慢跑"),
        ("run_start_180_R_001__A328", "转身起跑"),
        ("turn_run_360_R_003__A332_M", "转体跑 360°"),
        ("titan_run_R_001__A529", "Titan 跑"),
    ]),
]

# Until the full Q1 evaluation has finished these clips are shown as "high-difficulty
# candidates", never as failures.  Once --evaluation is supplied they are replaced by
# clips whose real evaluation record says failed=true.
PENDING_CANDIDATES = [
    "flip_360_hero_landing_001__A304",
    "fire_in_the_hole_360_R_003__A475",
    "faint_stand_up_lying_R_001__A492",
    "stand_up_lying_stomach_R_002__A472",
    "elbow_plank_003__A360",
    "dance_hiphop_bart_simpson_R_001__A311",
    "scissor_kick_R_002__A362",
    "titan_run_R_001__A529",
]

EXTRA_MOTION_QUOTAS = [
    ("Locomotion", "更多行走运动", 45, 10),
    ("Dances", "更多舞蹈", 25, 5),
    ("Everyday", "更多日常动作", 22, 6),
    ("Sport", "更多体育对抗", 16, 4),
    ("Communication", "更多交流互动", 9, 3),
    ("Interactions", "更多游戏交互", 4, 2),
    ("Gaming", "更多游戏交互", 2, 2),
    ("Other", "更多其他动作", 0, 1),
]
EXTRA_CATEGORY_ORDER = [
    "更多行走运动", "更多舞蹈", "更多体育对抗", "更多日常动作",
    "更多交流互动", "更多游戏交互", "更多其他动作",
]
EXTRA_TARGET = 156  # 44 curated + 156 additional = 200 main-list motions
EXTRA_PACKAGE_CATEGORY = {package: category for package, category, _, _ in EXTRA_MOTION_QUOTAS}


def json_num(x, digits=6):
    value = float(x)
    return round(value, digits) if math.isfinite(value) else None


def export_model(out_dir: Path):
    """Export visual Q1 model metadata and mesh/primitives binary."""
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    blob = bytearray()
    meshes = []
    for mesh_id in range(model.nmesh):
        a = model.mesh_vertadr[mesh_id]
        n = model.mesh_vertnum[mesh_id]
        verts = model.mesh_vert[a:a + n].astype("<f4")
        fa = model.mesh_faceadr[mesh_id]
        fn = model.mesh_facenum[mesh_id]
        faces = model.mesh_face[fa:fa + fn].astype("<u4")
        verts_offset = len(blob)
        blob += verts.tobytes()
        faces_offset = len(blob)
        blob += faces.tobytes()
        meshes.append({
            "name": model.mesh(mesh_id).name,
            "vert_offset": verts_offset,
            "vert_count": int(n),
            "face_offset": faces_offset,
            "face_count": int(fn),
        })

    bodies = []
    for body_id in range(1, model.nbody):
        bodies.append({
            "id": body_id,
            "name": model.body(body_id).name,
            "parent": int(model.body_parentid[body_id]),
            "pos": [json_num(x) for x in model.body_pos[body_id]],
            "quat_wxyz": [json_num(x) for x in model.body_quat[body_id]],
        })

    joints = []
    for joint_id in range(model.njnt):
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            continue
        joints.append({
            "name": model.joint(joint_id).name,
            "body": int(model.jnt_bodyid[joint_id]),
            "axis": [json_num(x) for x in model.jnt_axis[joint_id]],
            "pos": [json_num(x) for x in model.jnt_pos[joint_id]],
        })

    geom_type_names = {
        int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
        int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
        int(mujoco.mjtGeom.mjGEOM_BOX): "box",
        int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
    }
    geoms = []
    for geom_id in range(model.ngeom):
        # Keep only visual geoms.  Colliding foot/head mesh duplicates and the small
        # contact spheres are physics helpers, not part of the visible robot.
        if int(model.geom_contype[geom_id]) != 0 or int(model.geom_conaffinity[geom_id]) != 0:
            continue
        kind = geom_type_names.get(int(model.geom_type[geom_id]))
        if kind not in {"mesh", "cylinder", "sphere", "box"}:
            continue
        entry = {
            "body": int(model.geom_bodyid[geom_id]),
            "type": kind,
            "pos": [json_num(x) for x in model.geom_pos[geom_id]],
            "quat_wxyz": [json_num(x) for x in model.geom_quat[geom_id]],
            "rgba": [json_num(x, 4) for x in model.geom_rgba[geom_id]],
        }
        if kind == "mesh":
            entry["mesh"] = int(model.geom_dataid[geom_id])
        else:
            entry["size"] = [json_num(x) for x in model.geom_size[geom_id]]
        geoms.append(entry)

    model_meta = {
        "format": "q1_visual_assets_v1",
        "source": str(ROBOT_XML.relative_to(ROOT)),
        "bodies": bodies,
        "joints": joints,
        "meshes": meshes,
        "geoms": geoms,
    }
    (out_dir / "q1_model.json").write_text(json.dumps(model_meta, separators=(",", ":")) + "\n")
    (out_dir / "q1_model.bin").write_bytes(blob)
    return model_meta, len(blob)


def human_label(name: str) -> str:
    base = name.removesuffix("_M")
    stem = base.rsplit("__", 1)[0]
    text = stem.replace("_R", "").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def eval_record(per_clip: dict, name: str):
    rec = per_clip.get(name)
    if not rec:
        return None
    return {
        "failed": bool(rec["failed"]),
        "norm_return": json_num(rec["norm_return"], 5),
        "body_position_rmse_m": json_num(rec["body_position_rmse_m"], 5),
        "first_failure_seconds": (json_num(rec["first_failure_seconds"], 2)
                                  if rec.get("first_failure_seconds") is not None else None),
        "max_termination_margin": json_num(rec["max_termination_margin"], 4),
        "survived_steps": int(rec["survived_steps"]),
        "full_reference_steps": int(rec["full_reference_steps"]),
    }


def select_failures(evaluation: dict, curated_names: list[str], limit: int = 50):
    """Choose showcase failures first, then a varied set of real failures."""
    per_clip = evaluation.get("per_clip_precise", {})
    chosen = []
    seen = set()

    def add(name, label=None, source="showcase"):
        rec = eval_record(per_clip, name)
        if not rec or not rec["failed"] or name in seen:
            return
        seen.add(name)
        chosen.append({
            "name": name,
            "label": label or human_label(name),
            "source": source,
            "eval": rec,
        })

    showcase_failed = []
    for name, label, _ in CURATED_ORDER:
        if name in curated_names:
            rec = eval_record(per_clip, name)
            if rec and rec["failed"]:
                showcase_failed.append((name, label))
    for name, label in showcase_failed:
        add(name, label, "showcase")

    # Add failures that start after the policy has had to do some real tracking, so the
    # list is more informative than clips that fall on frame zero.
    candidates = []
    for name, rec in per_clip.items():
        if not rec.get("failed") or name in seen:
            continue
        fail_s = rec.get("first_failure_seconds")
        if fail_s is None:
            continue
        fam = name.removesuffix("_M").rsplit("__", 1)[0]
        duration = rec.get("full_reference_steps", 1) * 0.02
        # Prefer clips that fail during a meaningful attempt, not immediately and not
        # after the full clip has essentially finished.
        score = (min(max(fail_s, 0.0), 3.5)
                 + min(duration, 8.0) * 0.08
                 + (0.3 if not name.endswith("_M") else 0.0))
        candidates.append((score, name, fam))
    candidates.sort(reverse=True)
    used_families = {c["name"].removesuffix("_M").rsplit("__", 1)[0] for c in chosen}
    for _, name, fam in candidates:
        if fam in used_families:
            continue
        add(name, None, "full_library")
        used_families.add(fam)
        if len(chosen) >= limit:
            break
    for _, name, _ in candidates:
        if len(chosen) >= limit:
            break
        add(name, None, "full_library")
    for name, label in showcase_failed:
        if len(chosen) >= limit:
            break
        add(name, label, "showcase")
    return chosen[:limit]


CURATED_ORDER = [
    (name, label, (group_name, group_en, group_idx))
    for group_idx, (group_name, group_en, clips) in enumerate(SHOWCASE)
    for name, label in clips
]


def select_extra_actions(library: dict, evaluation: dict, taxonomy: dict,
                         curated_names: set[str]) -> list[dict]:
    """Select 156 varied, non-mirror clips across the full evaluated library."""
    per_clip = evaluation["per_clip_precise"]
    motions = library["motions"]
    group_ids = taxonomy["clip_group_ids"]
    family_ids = taxonomy["clip_family_ids"]
    families = taxonomy["families"]
    groups = taxonomy["groups"]
    name_to_family = {m["name"]: family_ids[i] for i, m in enumerate(motions)}
    used_families = {name_to_family[n] for n in curated_names if n in name_to_family}
    buckets = defaultdict(lambda: {"success": [], "failure": []})

    for i, motion in enumerate(motions):
        name = motion["name"]
        if name in curated_names or name.endswith("_M"):
            continue
        rec = per_clip.get(name)
        if not rec:
            continue
        duration = motion["resampled_frames"] * 0.02
        if duration < 2.0 or duration > 12.0:
            continue
        package = groups[group_ids[i]]["package"]
        family = family_ids[i]
        content = families[family].get("content_name") or name.rsplit("__", 1)[0]
        label = content.replace("_R", "").replace("_", " ").strip()
        if not label:
            label = name.rsplit("__", 1)[0].replace("_", " ")
        if rec["failed"]:
            fail_s = rec.get("first_failure_seconds")
            if fail_s is None:
                continue
            # Prefer instructive failures after a real tracking attempt, not immediate drops.
            score = (min(fail_s, 5.0) - 0.04 * abs(duration - 6.0)
                     - 0.15 * rec["body_position_rmse_m"])
            buckets[package]["failure"].append((score, name, family, label))
        else:
            score = (rec["norm_return"] - 0.12 * rec["max_termination_margin"]
                     - 0.008 * abs(duration - 5.0))
            buckets[package]["success"].append((score, name, family, label))

    for bucket in buckets.values():
        bucket["success"].sort(reverse=True)
        bucket["failure"].sort(reverse=True)

    chosen = []
    chosen_names = set()
    label_counts = defaultdict(int)

    def take(package: str, kind: str, count: int) -> int:
        if count <= 0:
            return 0
        added = 0
        remaining = []
        for item in buckets[package][kind]:
            _, name, family, label = item
            if (added < count and name not in chosen_names and family not in used_families
                    and name not in curated_names):
                label_counts[label] += 1
                display = label if label_counts[label] == 1 else f"{label} · {name.rsplit('__', 1)[-1]}"
                rec = eval_record(per_clip, name)
                chosen.append({
                    "name": name,
                    "label": display,
                    "eval": rec,
                    "kind": kind,
                    "browser_category": EXTRA_PACKAGE_CATEGORY[package],
                })
                chosen_names.add(name)
                used_families.add(family)
                added += 1
            elif name not in chosen_names and family not in used_families:
                remaining.append(item)
        buckets[package][kind] = remaining
        return added

    for package, _, success_quota, failure_quota in EXTRA_MOTION_QUOTAS:
        take(package, "success", success_quota)
        take(package, "failure", failure_quota)

    # Fill any category shortfall from every remaining evaluated clip, keeping families unique.
    fill_kinds = ["success", "failure"]
    while len(chosen) < EXTRA_TARGET:
        progressed = False
        for package in sorted(buckets):
            for kind in fill_kinds:
                if len(chosen) >= EXTRA_TARGET:
                    break
                if take(package, kind, 1):
                    progressed = True
        if not progressed:
            break
    if len(chosen) != EXTRA_TARGET:
        raise RuntimeError(f"Could only select {len(chosen)} extra motions; expected {EXTRA_TARGET}")
    return chosen


def export_motions(library: dict, evaluation: dict | None, out_dir: Path,
                   stress_evaluation: dict | None = None, taxonomy: dict | None = None):
    by_name = {m["name"]: m for m in library["motions"]}
    states = np.load(MOTION_DIR / "states.npy", mmap_mode="r")
    visual_model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    visual_data = mujoco.MjData(visual_model)
    visual_geoms = [
        g for g in range(visual_model.ngeom)
        if visual_model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        and visual_model.geom_contype[g] == 0
    ]
    joint_qpos_adr = [int(visual_model.jnt_qposadr[visual_model.joint(n).id]) for n in library["joint_names"]]
    curated_names = [name for name, _, _ in CURATED_ORDER]
    missing = [n for n in curated_names if n not in by_name]
    if missing:
        raise ValueError(f"Curated clips missing from Q1 library: {missing}")
    extra_actions = []

    if evaluation is not None:
        failures = select_failures(evaluation, curated_names)
        for row in failures:
            row["protocol"] = "standard"
        if stress_evaluation is not None and len(failures) < 50:
            existing = {row["name"] for row in failures}
            for row in select_failures(stress_evaluation, curated_names, 50):
                if row["name"] in existing:
                    continue
                row["protocol"] = "stress"
                failures.append(row)
                existing.add(row["name"])
                if len(failures) >= 50:
                    break
        pending = False
    else:
        failures = []
        existing = set(curated_names)
        for name in PENDING_CANDIDATES:
            if name not in existing:
                continue
            m = by_name[name]
            label = next(label for n, label, _ in CURATED_ORDER if n == name)
            failures.append({
                "name": name,
                "label": label,
                "source": "pending_candidate",
                "eval": None,
            })
        pending = True

    if evaluation is not None and taxonomy is not None:
        extra_actions = select_extra_actions(library, evaluation, taxonomy, set(curated_names))

    all_names = []
    for name, _, _ in CURATED_ORDER:
        if name not in all_names:
            all_names.append(name)
    for failure in failures:
        if failure["name"] not in all_names:
            all_names.append(failure["name"])
    for action in extra_actions:
        if action["name"] not in all_names:
            all_names.append(action["name"])

    blob = bytearray()
    offsets = {}
    for name in all_names:
        clip = by_name[name]
        a = clip["start"]
        b = clip["end_inclusive"] + 1
        raw = np.asarray(states[a:b], dtype=np.float32)
        n = len(raw)
        packed = np.empty((n, WEB_STRIDE), dtype="<f4")
        packed[:, 0:3] = raw[:, 0:3]  # root position
        matrices = raw[:, 3:12].reshape(-1, 3, 3)
        packed[:, 3:7] = Rotation.from_matrix(matrices).as_quat().astype(np.float32)  # xyzw
        packed[:, 7:29] = raw[:, 18:40]  # 22 Q1 joint angles
        # Retargeting clamps the pelvis root, not every visual link.  During crouches,
        # crawls and floor work, hands/feet/head can therefore be a few millimetres to
        # ~16 cm below z=0 in the reference.  Store a per-frame, nonnegative clearance
        # lift so the browser can keep the rendered mesh on top of the floor without
        # modifying the motion used for training/evaluation.
        lifts = np.zeros(n, dtype=np.float32)
        for frame in range(n):
            q = raw[frame]
            visual_data.qpos[:3] = q[:3]
            quat_xyzw = packed[frame, 3:7]
            visual_data.qpos[3:7] = quat_xyzw[[3, 0, 1, 2]]
            for joint_index, qpos_adr in enumerate(joint_qpos_adr):
                visual_data.qpos[qpos_adr] = q[18 + joint_index]
            mujoco.mj_kinematics(visual_model, visual_data)
            min_z = float("inf")
            for geom_id in visual_geoms:
                mesh_id = visual_model.geom_dataid[geom_id]
                va = visual_model.mesh_vertadr[mesh_id]
                vn = visual_model.mesh_vertnum[mesh_id]
                row_z = visual_data.geom_xmat[geom_id].reshape(3, 3)[2]
                z = (visual_model.mesh_vert[va:va + vn] @ row_z + visual_data.geom_xpos[geom_id, 2]).min()
                if z < min_z:
                    min_z = float(z)
            lifts[frame] = max(0.0, GROUND_CLEARANCE_EPS_M - min_z)
        packed[:, 29] = lifts
        offsets[name] = {"frame_offset": len(blob) // (WEB_STRIDE * 4), "frames": n}
        blob += packed.tobytes()
    (out_dir / "q1_motions.bin").write_bytes(blob)

    per_clip = evaluation.get("per_clip_precise", {}) if evaluation else {}
    category_priority = {
        "行走与跑动": 0,
        "运动与对抗": 1,
        "舞蹈": 2,
        "旋转与跳跃": 3,
        "地面动作与起身": 4,
        "翻腾与落地": 5,
    }
    categories = []
    failed_showcase = []

    def showcase_row(name, label, group_name, group_en, rec):
        clip = by_name[name]
        return {
            "name": name,
            "label": label,
            "category": group_name,
            "category_en": group_en,
            "frames": int(clip["resampled_frames"]),
            "duration": round(clip["resampled_frames"] * 0.02, 2),
            "frame_offset": offsets[name]["frame_offset"],
            "stride": WEB_STRIDE,
            "evaluation": rec,
        }

    for group_name, group_en, clips in SHOWCASE:
        rows = []
        for name, label in clips:
            rec = eval_record(per_clip, name) if evaluation else None
            row = showcase_row(name, label, group_name, group_en, rec)
            # Main browser: every successful showcase clip comes first.  Failed
            # showcase clips are retained and appended as one final section below.
            if evaluation is not None and rec and rec["failed"]:
                failed_showcase.append(row)
                continue
            rows.append(row)
        if rows:
            categories.append({"name": group_name, "name_en": group_en, "clips": rows})
    categories.sort(key=lambda item: category_priority.get(item["name"], 99))

    extra_success = defaultdict(list)
    extra_failures = []
    for action in extra_actions:
        name = action["name"]
        rec = action["eval"]
        clip = by_name[name]
        package = None
        # The package is recovered from the selection category by the first matching family;
        # keep the broad browser group stored on the action at selection time below.
        package = action.get("browser_category")
        row = {
            "name": name,
            "label": action["label"],
            "category": package or ("失败动作" if rec["failed"] else "更多动作"),
            "category_en": "More motions" if not rec["failed"] else "Failed",
            "frames": int(clip["resampled_frames"]),
            "duration": round(clip["resampled_frames"] * 0.02, 2),
            "frame_offset": offsets[name]["frame_offset"],
            "stride": WEB_STRIDE,
            "evaluation": rec,
        }
        if rec["failed"]:
            row["category"] = "失败动作"
            extra_failures.append(row)
        else:
            extra_success[package or "更多动作"].append(row)
    for category_name in EXTRA_CATEGORY_ORDER:
        rows = extra_success.get(category_name)
        if rows:
            categories.append({
                "name": category_name,
                "name_en": category_name.removeprefix("更多"),
                "clips": rows,
            })

    failed_showcase.extend(extra_failures)
    if failed_showcase:
        for row in failed_showcase:
            row["category"] = "失败动作"
            row["category_en"] = "Failed"
        categories.append({"name": "失败动作", "name_en": "Failed", "clips": failed_showcase})

    failure_rows = []
    for f in failures:
        name = f["name"]
        clip = by_name[name]
        row = {
            "name": name,
            "label": f["label"],
            "category": "失败动作",
            "category_en": "Failed motions",
            "frames": int(clip["resampled_frames"]),
            "duration": round(clip["resampled_frames"] * 0.02, 2),
            "frame_offset": offsets[name]["frame_offset"],
            "stride": WEB_STRIDE,
            "evaluation": f["eval"],
            "failure_source": f["source"],
            "failure_protocol": f.get("protocol"),
        }
        if not evaluation:
            row["category"] = "高难候选 · 评测进行中"
            row["category_en"] = "High-difficulty candidates"
        failure_rows.append(row)

    default_clip = "walk_forward_stop_002__A041"
    if default_clip not in offsets:
        default_clip = next(iter(offsets))
    summary = None
    if evaluation is not None:
        summary = {
            "evaluated_clips": int(evaluation["evaluated_clips"]),
            "n_failed": int(evaluation["n_failed"]),
            "failure_rate": json_num(evaluation["n_failed"] / max(1, evaluation["evaluated_clips"]), 6),
            "norm_return": json_num(evaluation["norm_return"], 6),
            "mean_body_position_rmse_m": json_num(evaluation["mean_body_position_rmse_m"], 6),
            "evaluation_s": json_num(evaluation["evaluation_s"], 2),
            "n_margin_over_0p8": int(evaluation.get("n_margin_over_0p8", 0)),
            "n_margin_over_0p9": int(evaluation.get("n_margin_over_0p9", 0)),
            "checkpoint_sha256": evaluation.get("checkpoint_sha256"),
            "eval_friction": evaluation.get("eval_friction", 1.0),
            "eval_action_noise": evaluation.get("eval_action_noise", 0.0),
        }
    failure_protocol = None
    if evaluation is not None and any(row.get("failure_protocol") == "stress" for row in failure_rows):
        failure_protocol = {
            "kind": "stress",
            "standard_failures": int(evaluation["n_failed"]),
            "friction": json_num(stress_evaluation.get("eval_friction", 1.0), 4),
            "action_noise": json_num(stress_evaluation.get("eval_action_noise", 0.0), 4),
        }
    demo = {
        "format": "q1_mimicnow_web_demo_v1",
        "robot": "Q1",
        "dof": 22,
        "joint_names": list(library["joint_names"]),
        "control_fps": CONTROL_FPS,
        "library_motion_count": int(library["motion_count"]),
        "library_frame_count": int(library["num_frames"]),
        "default_clip": default_clip,
        "ground_clearance_epsilon_m": GROUND_CLEARANCE_EPS_M,
        "categories": categories,
        "failures": failure_rows,
        "failure_group_pending": pending,
        "failure_protocol": failure_protocol,
        "workspace_evaluation": summary,
    }
    (out_dir / "demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=2) + "\n")
    return demo, len(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", default=str(MOTION_DIR / "library.json"))
    p.add_argument("--categories", default=str(ROOT / "configs/curricula/bones_seed_categories.json"))
    p.add_argument("--evaluation", help="full_evaluation.json from scripts/evaluate.py")
    p.add_argument("--stress-evaluation", help="Optional stress-test evaluation used when standard failures < 50")
    p.add_argument("--output-dir", default=str(OUT_DIR))
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    evaluation = None
    stress_evaluation = None
    if args.evaluation:
        evaluation = json.loads(Path(args.evaluation).read_text())
    if args.stress_evaluation:
        stress_evaluation = json.loads(Path(args.stress_evaluation).read_text())
    library = json.loads(Path(args.library).read_text())
    taxonomy = json.loads(Path(args.categories).read_text())

    model_meta, model_bytes = export_model(out)
    demo, motion_bytes = export_motions(library, evaluation, out, stress_evaluation, taxonomy)
    report = {
        "model_bodies": len(model_meta["bodies"]),
        "model_meshes": len(model_meta["meshes"]),
        "model_geoms": len(model_meta["geoms"]),
        "model_bytes": model_bytes,
        "showcase_clips": sum(len(c["clips"]) for c in demo["categories"]),
        "showcase_failures": sum(
            1 for x in demo["failures"] if x.get("failure_source") == "showcase"
        ),
        "failure_clips": len(demo["failures"]),
        "motion_bytes": motion_bytes,
        "failure_group_pending": demo["failure_group_pending"],
        "failure_protocol": demo["failure_protocol"],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
