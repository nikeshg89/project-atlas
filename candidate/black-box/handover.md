# ATLAS-6R Level 2 Engineering Black Box — Shift Handover

**Purpose:** Self-contained persistent engineering handover for a fresh engineer or AI session with zero prior conversation context. Synthesizes all seven shift records (`assessment/level-02/shift-records/`), simulator source files (`packages/`), scenario definitions (`scenarios/public/`), and the current Level 1 controller implementation (`candidate/`).

---

## 1. Project Overview & Current Verified Status

- **Robot:** `ATLAS-6R` 6-axis industrial manipulator (`packages/robot-model/index.js`).
- **Task:** Pick Energy Module `EM-01` (`0.07 × 0.07 × 0.08 m`) from Source Station A, route collision-free around 3D workspace obstacles, recover from bounded sensor uncertainty and transient gripper slip faults, and place `EM-01` within tolerance at Processing Station B.
- **Level 1 Status:** **PASSED** (`assessment/results.json`, `npm run validate -- --level 1`), unlocking Level 2 (`assessment/level-02/TASK.md`).
- **Level 2 Baseline Metrics:** Captured in `candidate/experiments/baseline_metrics.json` across 6 scenarios × 2 seeded runs (`startSeed=100`):
  - **12/12 passed (100% reliability)**, **0 collisions**, **0 constraint violations**, **0.00 mm average placement XY error**.
  - Aggregate averages: `avgSimTime = 7.4482 s`, `avgJointMovement = 9.9413 rad`, `avgPathLength = 1.9082 m`, `avgCommandCount = 10`.
  - Per-scenario baseline: `baseline` (`6.2516 s`, `7.2892 rad`, `8 cmds`), `obstacle_barrier` (`6.7996 s`, `9.1446 rad`, `9 cmds`), `obstacle_pillar_shifted` (`8.0159 s`, `10.8901 rad`, `11 cmds`), `obstacle_inner_block` (`7.4208 s`, `9.8497 rad`, `10 cmds`), `efficiency_corridor` (`7.2745 s`, `12.6709 rad`, `9 cmds`), `soak_test_fault` (`8.9268 s`, `9.8032 rad`, `13 cmds`).

---

## 2. Verified Robot Configuration & Physical Limitations

All physical numbers below are **VERIFIED** directly in `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, and `packages/simulation-engine/index.js`:

- **Coordinate Frame (`packages/robot-model/index.js`):** Origin `[0, 0, 0]` at robot base center on table (`z = 0`); `+X` forward, `+Y` left, `+Z` up.
- **Kinematic Dimensions (`ROBOT_MODEL.dimensions`):**
  - `d1 = 0.32 m` (base to shoulder J2)
  - `L2 = 0.42 m` (upper arm)
  - `L3 = 0.38 m` (forearm)
  - `dTool = 0.14 m` (wrist center to TCP — also noted in `01_shift_alpha_log.md`)
  - `baseRadius = 0.11 m`
  - **Wrist Reach (`packages/kinematics/index.js`):** `[0.04, 0.80] m` from shoulder `[0, 0, 0.32]`.
  - **Home Joints (`ROBOT_MODEL.homeJoints`):** `[0, 0, 0, 0, π/2, 0]` → TCP `[0.38, 0.0, 0.60]`, pointing straight down (`approachVector = [0, 0, -1]`).
- **Joint Limits, Max Velocities & Max Accelerations (`ROBOT_MODEL.joints`):**
  - `J1_base_yaw` (Z): `[-2.9671, 2.9671] rad`, `2.2 rad/s`, `5.5 rad/s²`
  - `J2_shoulder_pitch` (Y): `[-1.7453, 2.0944] rad`, `2.0 rad/s`, `5.0 rad/s²`
  - `J3_elbow_pitch` (Y): `[-2.2689, 2.0944] rad`, `2.4 rad/s`, `6.0 rad/s²`
  - `J4_forearm_roll` (X): `[-3.1416, 3.1416] rad`, `3.2 rad/s`, `8.0 rad/s²`
  - `J5_wrist_pitch` (Y): `[-2.0944, 2.0944] rad`, `3.2 rad/s`, `8.0 rad/s²`
  - `J6_flange_roll` (X): `[-3.1416, 3.1416] rad`, `4.0 rad/s`, `10.0 rad/s²`
- **Workspace Bounds (`ROBOT_MODEL.workspace`):** `X ∈ [-0.75, 0.85]`, `Y ∈ [-0.80, 0.80]`, `Z ∈ [0.0, 1.15]` m.
- **Speed & Timing (`ROBOT_MODEL.timing`, `packages/simulation-engine/index.js`):**
  - Valid `speedScale`: **`[0.05, 1.0]`** (default `0.7`; `> 1.0` fails with `SPEED_LIMIT_EXCEEDED`).
  - `moveJoints`: `moveCommandOverhead = 0.15 s` + trapezoidal/triangular slowest-joint motion time.
  - `moveToPose(..., { mode: 'linear' })`: `0.15 s` overhead + `rampOverhead = 0.25 / speedScale` + continuous 15 mm step joint durations.
  - `closeGripper()` / `openGripper()`: `0.35 s` each (`ROBOT_MODEL.gripper.actuationTime`).
- **Grasp & Release Envelopes (`ROBOT_MODEL.gripper`, `packages/simulation-engine/index.js`):**
  - Grasp succeeds only when TCP points downward (`downAlignment >= 0.94`) and is within **`32 mm` XY** (`graspRadiusXY = 0.032 m`) and **`28 mm` Z** (`graspToleranceZ = 0.028 m`) of object center.
  - Release (`openGripper()`) fails with `UNSAFE_DROP_HEIGHT` if dropped more than **`45 mm`** (`0.045 m`) above the supporting surface (`01_shift_alpha_log.md`, `packages/simulation-engine/index.js`).
  - Default destination placement tolerances: `25 mm` XY (`tolerance = 0.025 m`), `12 mm` Z (`zTolerance = 0.012 m`), `yawTolerance = null` unless specified.
- **Payload & Collision Model (`packages/collision-engine/index.js`):**
  - No mass/kg payload limit is modeled in `ROBOT_MODEL`. Payload is modeled geometrically as a carried OBB (`EM-01`: `0.07 × 0.07 × 0.08 m`) rigidly attached to TCP.
  - Because half-height is `0.04 m`, TCP must clear obstacle tops by at least `0.04 m` plus margin (`01_shift_alpha_log.md`).
  - Both `moveJoints` and `moveToPose(..., { mode: 'linear' })` run dense swept collision checks (`maxJointStep = 0.015 rad`, `maxTcpStep = 0.010 m`) across all link capsules (`base_pedestal`, `upper_arm`, `forearm`, `wrist_housing`, `gripper_body`), carried box OBB, platforms (trimmed 4 mm below top surface), floor (`z = 0`), workspace walls, and self-collision pairs.

---

## 3. Workcell & Scenario Changes (Chronological)

1. **`MC-412` (`04_maintenance_change_order.txt`, 2026-12-09 06:00):**
   - Replaced central `0.28 m` partition (`baffle_main`) with an upgraded **`0.42 m` tall barrier** (`obstacle_barrier.json`, `soak_test_fault.json`).
   - Shifted Processing Station B **`+40 mm` along `+Y`** (from `y = 0.34` to `y = 0.38` in `soak_test_fault.json`).
   - Enabled bounded optical sensor noise on unheld object scans (`sensorNoise.enabled = true`, `MC-412` cites `<= 0.012 m`; `soak_test_fault.json` configures `maxPositionError = 0.010 m`, `maxYawError = 0.08 rad`).
   - Documented intermittent first-attempt pneumatic gripper slip (`GRIPPER_SLIP_FAULT`) on Station A during soak testing (`faultInjection.gripperSlipAttempts = 1` in `soak_test_fault.json`).
2. **Additional Workspace Obstacles (`scenarios/public/`):**
   - `obstacle_pillar_shifted.json`: `0.88 m` vertical cylinder at `[0.54, 0.0, 0.44]` (`radius = 0.068 m`, too tall to fly over), shifted stations, rotated `EM-01` (`yaw = 0.5236`).
   - `obstacle_inner_block.json`: inner rack `[0.26, 0.0, 0.24]` (`0.48 m` tall) + mid-side guard `[0.44, 0.0, 0.16]` (`0.32 m` tall).
   - `efficiency_corridor.json` (Level 2): `lower_baffle` at `[0.50, 0.0, 0.14]` (`size [0.20, 0.08, 0.28]`, top `0.28 m`) + `overhead_duct` at `[0.56, 0.0, 0.68]` (`size [0.20, 0.12, 0.12]`, `z ∈ [0.62, 0.74]`), creating a mid-height corridor (`0.28 m` to `0.62 m`) and side routes.

---

## 4. Verified Historical Findings vs. Outdated / False Claims

### Verified Findings (Trustworthy)
- **`REC-03` (`03_experiment_ik_flip.md`):** Passing `seedJoints` (current/previous joints) to `solveIK` prevents ~180° J4/J6 flips near `y = 0` or negative-`x` arcs because `solveIK` sorts valid branches by `jointSpaceDistance(fitted, seed)` (`packages/kinematics/index.js`). Tested in `REC-03` on `obstacle_pillar_shifted`, reducing `totalJointMovement` by ~1.1 rad.
- **`REC-06` (`06_raw_fault_trace.json`):** Raw Station A trace (`seed=77`) proved `moveToPose` arrived cleanly at `[0.468, -0.335, 0.08]` (`dXY = 9.4 mm <= 32 mm`), attempt #1 failed solely with `GRIPPER_SLIP_FAULT`, and `openGripper()` + retry `closeGripper()` succeeded (`graspQuality = 0.853`).
- **`01_shift_alpha_log.md` (tool & safety rules):** `dTool = 0.14 m`, carried `EM-01` OBB adds `0.04 m` vertical clearance requirement above TCP, and `> 45 mm` release height triggers `UNSAFE_DROP_HEIGHT`.

### Outdated or False Claims (Do NOT Repeat)
1. **FALSE (`05_shift_beta_contradiction.md`):** Claimed Station A grasp failure was an IK inaccuracy or outside grasp envelope requiring a rewrite of `packages/kinematics/index.js`. **Contradicted by** `REC-06` (`06_raw_fault_trace.json`, `dXY = 9.4 mm`), `MC-412`, `tests/kinematics.test.js` (500 random IK checks pass), and the rule forbidding edits to `packages/`.
2. **FALSE (`02_experiment_speed_cap.json` `REC-02` & `05_shift_beta_contradiction.md`):** Assumed safe maximum `speedScale` is `0.80` after `1.2` failed. **Contradicted by** `REC-02`'s own returned error message (`"must be within [0.05, 1]."`), `packages/robot-model/index.js` (`maxSpeedScale: 1.0`), and `docs/API_AND_ROBOT.md`.
3. **OBSOLETE (`01_shift_alpha_log.md`):** Claimed `baffle_main` is `0.28 m` tall so `z = 0.36 m` always clears central barriers. **Superseded by** `MC-412` (`0.42 m` barrier) and `obstacle_pillar_shifted` (`0.88 m` cylinder).
4. **OUTDATED STATUS (`04_maintenance_change_order.txt` `MC-412` line 13 & `07_open_questions.md` Q1–Q2):** Noted `GRIPPER_SLIP_FAULT` recovery was not yet implemented in `missionController.js`. It is now **implemented and validated** in Level 1 (`soak_test_fault` passes across seeds).

---

## 5. Current Controller Architecture & Key Files

- **Config:** `candidate/atlas.config.json` (`mode: "js-module"`, entry `candidate/controller/missionController.js`).
- **Controller (`candidate/controller/missionController.js`):**
  - Pure ES module state machine (`executeMission` / `runMission`).
  - Reads world dynamically (`scanWorld`, `identifyTarget`, `identifyDestination`).
  - Uses `TRANSIT_SPEED = 0.8` and `APPROACH_SPEED = 0.55` (both conservatively below `1.0`).
  - Pre-validates linear vertical moves (`validateLinearCartesianMove`) before `moveToPose(..., { mode: 'linear' })`.
  - Handles `GRIPPER_SLIP_FAULT` via `performGrasp` + `verifyGrasp` + `recoverFromGripperSlip` (`openGripper` → `inspectGripper` → 60 mm linear lift → re-read `getObjectPose` → linear re-descend → retry up to `MAX_GRASP_ATTEMPTS = 4`).
  - Exploits `SimulationEngine.getObjectPose(id)` behavior (`packages/simulation-engine/index.js`: `applyNoise = !obj.held && ...`): once `EM-01` is grasped, reads its noise-free pose and compensates `heldOffset` during placement (`dXY = 0.00 mm`).
- **Kinematics Helper (`candidate/strategies/kinematicsUtils.js`):** Multi-branch IK filtering (`findCollisionFreeIKSolutions`), limit/workspace checks (`verifyLimitsAndWorkspace`), exact 15 mm linear segment pre-validation (`validateLinearCartesianMove`).
- **Dynamic Planner (`candidate/strategies/obstaclePlanner.js`):** 3-tier deterministic planner (`planCollisionFreePath`): Tier 1 direct swept check → Tier 2 environment-aware 3D waypoint roadmap + multi-branch IK + Lazy Dijkstra + `shortcutJointPath` → Tier 3 fixed-seed (`1337`) RRT-Connect fallback.
- **Protected Core (DO NOT MODIFY):** `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js`, `packages/robot-tools/index.js`, and `scenarios/public/`.

---

## 6. Known Risks, Unresolved Questions & What Must Stay Intact

- **Top-down orientation assumption:** Current pre-grasp/pre-place and Tier 2 roadmap waypoints assume vertical top-down TCP (`approachVector = [0, 0, -1]`). Overhangs directly above Source/Destination stations or horizontal-entry tunnels would challenge this assumption.
- **Unseen combined stress cases (`07_open_questions.md` Q3):** While Level 1 + `efficiency_corridor` pass 12/12 (`0` collisions), any Level 2 efficiency optimization must be tested on unseen combinations of narrow corridors, rotated modules, sensor noise, and `GRIPPER_SLIP_FAULT`.
- **Must remain unchanged to preserve Level 1 reliability:**
  - Swept-path pre-validation before every `moveJoints` and `moveToPose(..., { mode: 'linear' })`.
  - Explicit `closeGripper()` + `inspectGripper()` verification and bounded `GRIPPER_SLIP_FAULT` recovery.
  - Zero-bias nominal grasp targeting under sensor noise + post-grasp `heldOffset` placement compensation.
  - Deterministic node ordering and fixed-seed fallback (clean-reset repeatability).

---

## 7. Recommended Next Steps for Level 2 Part B (Efficiency Optimization)

1. **Speed Envelope Optimization:** Increase `TRANSIT_SPEED` from `0.8` toward `1.0` (and test higher `APPROACH_SPEED` ≤ `1.0`) — `ROBOT_MODEL.timing.maxSpeedScale` is `1.0`, NOT `0.80`.
2. **Reduce `moveToPose(..., { mode: 'linear' })` Overhead & Redundant Moves:** Each linear move pays `0.15 s + 0.25 / speedScale` overhead (`~0.60 s` at `0.55`). Evaluate:
   - Skipping unnecessary post-release retract (`0.10 m` linear move after `openGripper()` when mission is already complete).
   - Tightening `preGrasp`/`lift`/`prePlace` vertical offsets (e.g., `0.06–0.08 m` instead of `0.12–0.14 m`) or using pre-validated joint moves where safe.
3. **Investigate `efficiency_corridor` Joint Travel (`12.6709 rad`):** Check why `efficiency_corridor` had the highest `totalJointMovement` in `baseline_metrics.json` — optimize waypoint/IK branch selection (`seedJoints` continuity and direct mid-corridor routing between `z = 0.28 m` and `z = 0.62 m`) and cost weighting in `obstaclePlanner.js`.
4. **Measure Every Iteration:** Run `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline` after each change and ensure 100% pass rate with 0 collisions/violations.
