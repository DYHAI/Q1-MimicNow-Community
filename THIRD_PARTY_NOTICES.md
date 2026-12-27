# Third-party notices

This repository is a community adaptation of MimicNow.  The original method, training
code and paper are by Yen-Jen Wang, Shuying Deng, Haozhe Jiang, S. Shankar Sastry,
Haozhi Qi and Pieter Abbeel (MimicNow, arXiv:2612.39768).  The upstream code is
distributed under the Apache License 2.0 in `LICENSE`.

## Robot models

- **QyroTech Q1 (`data/q1_description/`, `data/q1_usd/`)**: URDF, MJCF, STL meshes and
  converted USD used by the Q1 profile.  The source assets were taken from QyroTech's
  public `qyro_rl_mjlab` repository (`src/assets/robots/q1_v3`).  No separate license file
  was present in the public source snapshot; copyright and model rights remain with
  QyroTech.  Contact the rights holder before commercial redistribution.
- **Unitree G1 (`data/g1_description/`, `data/g1_usd/`)**: Unitree Robotics
  `g1_29dof_rev_1_0`, BSD 3-Clause; see `data/g1_description/LICENSE`.

## Motion data

BONES-SEED motion data is not included in this repository.  The scripts download the
gated dataset under its own license.  The Q1 store contains a deterministic retarget of
the same 129,514 clip selection used by MimicNow; it does not change the source dataset's
terms.

## Website dependencies

- **Three.js 0.160.0** and `OrbitControls.js`: MIT License; see
  `website/vendor/THREE-LICENSE.txt`.
- **Noto Sans SC Variable**: SIL Open Font License 1.1; see
  `website/vendor/noto-sans-sc/LICENSE`.
