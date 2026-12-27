"""Robot profiles for QyroTech Q1 (22 DoF) and Unitree G1 (29 DoF).

Set ``MIMICNOW_ROBOT=q1`` (the default in this repository) or ``g1`` before importing
this module.  The profile selects the MJCF/USD asset, joint order, initial pose,
joint limits, reflected-motor dynamics and MimicNow action scaling.
"""
from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ROBOT = os.environ.get("MIMICNOW_ROBOT", "q1").strip().lower()


def _q1_profile():
    names = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
        "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_roll_joint", "waist_yaw_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    ]
    default = {
        "left_hip_pitch_joint": -0.09, "left_hip_roll_joint": -0.02, "left_hip_yaw_joint": -0.02,
        "left_knee_joint": 0.22, "left_ankle_pitch_joint": -0.13, "left_ankle_roll_joint": 0.0,
        "right_hip_pitch_joint": -0.09, "right_hip_roll_joint": 0.02, "right_hip_yaw_joint": 0.02,
        "right_knee_joint": 0.22, "right_ankle_pitch_joint": -0.13, "right_ankle_roll_joint": 0.0,
        "waist_roll_joint": 0.0, "waist_yaw_joint": 0.0,
        "left_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.18,
        "left_shoulder_yaw_joint": 0.0, "left_elbow_joint": 1.4,
        "right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": -0.18,
        "right_shoulder_yaw_joint": 0.0, "right_elbow_joint": 1.4,
    }
    # (stiffness, damping, effort_limit, velocity_limit, reflected armature).
    dynamics = {}
    for name in names:
        if any(k in name for k in ("hip_", "knee_")) or name == "waist_yaw_joint":
            dynamics[name] = (30.0, 1.5, 36.0, 36.0, 0.002)
        elif name == "waist_roll_joint":
            dynamics[name] = (80.0, 3.5, 36.0, 36.0, 0.002)
        elif "ankle_" in name:
            dynamics[name] = (20.0, 0.8, 21.0, 32.0, 0.002)
        else:
            dynamics[name] = (20.0, 0.8, 21.0, 22.0, 0.002)
    tracked = [
        "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
        "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
        "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    ]
    return {
        "names": names,
        "default": default,
        "dynamics": dynamics,
        "action_scale": {name: 0.25 for name in names},
        "tracked": tracked,
        "root_height": 0.42,
        "mjcf": os.path.join(DATA_DIR, "q1_description/xml/q1_v3_mc_without_scene.xml"),
        "usd": os.path.join(DATA_DIR, "q1_usd/q1_v3.usda"),
        "variants": {},
    }


def _g1_profile():
    names = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
        "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ]
    default = {
        ".*_hip_pitch_joint": -0.312, ".*_knee_joint": 0.669, ".*_ankle_pitch_joint": -0.363,
        ".*_elbow_joint": 0.6,
        "left_shoulder_roll_joint": 0.2, "left_shoulder_pitch_joint": 0.2,
        "right_shoulder_roll_joint": -0.2, "right_shoulder_pitch_joint": 0.2,
    }
    natural = 10 * 2.0 * 3.1415926535
    damping_ratio = 2.0
    arm = {
        "5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425,
    }
    motor = {
        "hip_pitch": (88.0, 32.0, arm["7520_14"]), "hip_roll": (139.0, 20.0, arm["7520_22"]),
        "hip_yaw": (88.0, 32.0, arm["7520_14"]), "knee": (139.0, 20.0, arm["7520_22"]),
        "ankle_pitch": (50.0, 37.0, 2 * arm["5020"]), "ankle_roll": (50.0, 37.0, 2 * arm["5020"]),
        "waist_yaw": (88.0, 32.0, arm["7520_14"]), "waist_roll": (50.0, 37.0, 2 * arm["5020"]),
        "waist_pitch": (50.0, 37.0, 2 * arm["5020"]),
        "shoulder_pitch": (25.0, 37.0, arm["5020"]), "shoulder_roll": (25.0, 37.0, arm["5020"]),
        "shoulder_yaw": (25.0, 37.0, arm["5020"]), "elbow": (25.0, 37.0, arm["5020"]),
        "wrist_roll": (25.0, 37.0, arm["5020"]), "wrist_pitch": (5.0, 22.0, arm["4010"]),
        "wrist_yaw": (5.0, 22.0, arm["4010"]),
    }
    dynamics, scales = {}, {}
    for name in names:
        key = name.replace("left_", "").replace("right_", "").replace("_joint", "")
        effort, velocity, reflected = motor[key]
        kp = reflected * natural**2
        kd = 2 * damping_ratio * reflected * natural
        dynamics[name] = (kp, kd, effort, velocity, reflected)
        scales[name] = 0.25 * effort / kp
    tracked = [
        "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
        "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
        "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    ]
    return {
        "names": names, "default": default, "dynamics": dynamics, "action_scale": scales, "tracked": tracked,
        "root_height": 0.76,
        "mjcf": os.path.join(DATA_DIR, "g1_description/g1_29dof.xml"),
        "usd": os.path.join(DATA_DIR, "g1_usd/g1_29dof/g1_29dof.usda"),
        "variants": {"Physics": "mujoco"},
    }


PROFILE = _q1_profile() if ROBOT == "q1" else _g1_profile() if ROBOT == "g1" else None
if PROFILE is None:
    raise ValueError(f"Unknown MIMICNOW_ROBOT={ROBOT!r}; expected 'q1' or 'g1'")

JOINT_NAMES = PROFILE["names"]
NUM_JOINTS = len(JOINT_NAMES)
MJCF_PATH = PROFILE["mjcf"]
USD_PATH = PROFILE["usd"]
TRACKED_BODIES = PROFILE["tracked"]
ROOT_HEIGHT = PROFILE["root_height"]
DEFAULT_JOINT_POS = PROFILE["default"]
JOINT_DYNAMICS = PROFILE["dynamics"]
ACTION_SCALE = PROFILE["action_scale"]

# Backwards-compatible names used by the upstream G1 scripts.
G1_JOINT_NAMES = JOINT_NAMES


def default_joint_pos_list() -> list[float]:
    if ROBOT == "q1":
        return [float(DEFAULT_JOINT_POS[name]) for name in JOINT_NAMES]
    import re

    out = []
    for name in JOINT_NAMES:
        value = 0.0
        for pattern, candidate in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                value = candidate
        out.append(value)
    return out


def action_scale(joint_name: str) -> float:
    return float(ACTION_SCALE[joint_name])


def joint_dynamics(joint_name: str) -> tuple[float, float, float, float, float]:
    return JOINT_DYNAMICS[joint_name]


def _actuators() -> dict[str, ImplicitActuatorCfg]:
    actuators = {}
    for name in JOINT_NAMES:
        stiffness, damping, effort, velocity, armature = joint_dynamics(name)
        actuators[name.replace("_joint", "")] = ImplicitActuatorCfg(
            joint_names_expr=[name], effort_limit_sim=effort, velocity_limit_sim=velocity,
            stiffness=stiffness, damping=damping, armature=armature,
        )
    return actuators


init_joint_pos = (
    {name: DEFAULT_JOINT_POS[name] for name in JOINT_NAMES} if ROBOT == "q1" else DEFAULT_JOINT_POS
)
ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH, variants=PROFILE["variants"], activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, ROOT_HEIGHT), joint_pos=init_joint_pos, joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators=_actuators(),
)
G1_CFG = ROBOT_CFG
