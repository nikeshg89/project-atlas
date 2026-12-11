# Level 1 Engineering Questionnaire Answers

## 1. Language & Routing Approach

I kept the default JavaScript (`js-module`) architecture configured in `candidate/atlas.config.json` and implemented the mission controller as pure ES modules across `candidate/controller/missionController.js`, `candidate/strategies/obstaclePlanner.js`, and `candidate/strategies/kinematicsUtils.js` (with zero Node-only `fs` imports so it executes identically in the CLI, browser dashboard, and evaluation harness).

For dynamic collision-free planning (`planCollisionFreePath`), the controller reads `env.workspace`, `env.platforms`, `env.obstacles`, `EM-01` pose, and `env.destination` from `scanEnvironment()` and `getObjectPose()`, then runs a deterministic 3-tier planner with descending safety-margin preference (`[15 mm, 8 mm, 3 mm, 0 mm]`):
1. **Tier 1 (Direct Swept Check):** Checks `checkCollision({ fromJoints, toJoints })` directly to each collision-free goal IK branch and takes the lowest-cost segment immediately when unobstructed (used in `baseline`).
2. **Tier 2 (Environment-Aware 3D Roadmap + Lazy Dijkstra):** Dynamically generates deterministic 3D Cartesian waypoints from corridor offsets, 8-direction obstacle-circumference bypasses (scaled by cylinder radius or rotated box half-extents and obstacle height), dynamic Z layers above obstacle tops, and cylindrical `(r, theta, z)` arcs around the robot base. Up to 2 collision-free IK branches per waypoint (plus joint-space hub configurations) are added to a roadmap and searched via Lazy Dijkstra, evaluating `checkCollision({ fromJoints, toJoints })` on demand before relaxing edges, followed by deterministic path shortcutting. This automatically routes over the 0.42 m barrier in `obstacle_barrier`, around the 0.88 m cylinder in `obstacle_pillar_shifted`, and around/over the inner rack + mid-guard in `obstacle_inner_block`.
3. **Tier 3 (Deterministic Fixed-Seed RRT-Connect Fallback):** If Tier 2 finds no route, a fixed-seed (`1337`) bi-directional RRT-Connect planner in 6-DOF joint space searches for a collision-free path and shortcuts it deterministically.

---

## 2. Physical Limits & Swept Collisions

**Swept link and carried-box collision checking combined with multi-branch IK selection** mattered most. A waypoint whose endpoint is collision-free can still sweep the forearm, wrist, or carried `0.07 × 0.07 × 0.08 m` `EM-01` OBB through a barrier or tall column along the joint-space interpolation, and a single default IK branch (`allSolutions[0]`) can collide where an alternate shoulder/elbow/wrist branch clears the obstacle.

To handle this safely:
- Every joint-space segment is verified with `checkCollision({ fromJoints, toJoints })` before `moveJoints()` is ever called.
- Every vertical Cartesian approach, lift, and placement move is pre-validated step-by-step via `validateLinearCartesianMove()` using the exact 15 mm discretization of `SimulationEngine.moveToPose(..., { mode: 'linear' })` before execution.
- Pre-grasp and pre-place configurations are filtered across all IK branches (`allSolutions`) so the chosen branch is collision-free both statically and along the vertical linear descent, and release height is fixed at `2 mm` above the platform resting center (well within the `45 mm` `UNSAFE_DROP_HEIGHT` limit and `4 mm` clear of the trimmed platform collision solid).

---

## 3. Fault & Uncertainty Recovery

- **`GRIPPER_SLIP_FAULT` recovery:** `performGrasp()` checks both the `closeGripper()` response (`ok` and `code`) and `inspectGripper()` (`state === 'closed'`, `holdingObjectId === targetId`, `contactDetected`, `graspQuality > 0.2`). When `GRIPPER_SLIP_FAULT` occurs (as on attempt #1 in `soak_test_fault`), `recoverFromGripperSlip()` calls `openGripper()`, confirms via `inspectGripper()` that the jaws are open (`holdingObjectId === null`), performs a pre-validated 60 mm vertical lift, re-reads `getObjectPose(targetId)`, descends linearly back to the nominal grasp pose, and retries within a bounded `MAX_GRASP_ATTEMPTS = 4` policy. Any non-slip gripper error fails fast instead of being ignored.
- **Bounded sensor uncertainty (`±10 mm` XY, `±2.5 mm` Z, `±0.08 rad` yaw):** Before grasping, the controller commands the nominal sensor pose from `getObjectPose(targetId)` without adding any arbitrary XY offset, keeping the TCP safely inside the `32 mm` XY / `28 mm` Z capture envelope. Immediately after a verified grasp (`obj.held === true`), `SimulationEngine.getObjectPose(targetId)` returns the noise-free true pose of the held module; comparing this against `getEndEffectorPose()` yields the exact `heldOffset`, which is subtracted (and rotated by `dYaw` if yaw tolerance is active) when computing `placeTcpPos`, achieving `0.00 mm` placement error in `soak_test_fault`.

---

## 4. Custom Scenario & Verification

- **Custom Scenario (`candidate/experiments/custom_dual_hazard.json`):** `custom_dual_hazard` combines an offset `0.88 m` vertical cylinder (`[0.54, 0.08, 0.44]`, `radius = 0.065 m`) with an angled `0.38 m` inner box barrier (`[0.27, -0.04, 0.19]`, `size = [0.16, 0.10, 0.38]`, `yaw = 0.35 rad`), shifted Source (`[0.48, -0.36, 0.02]`) and Destination (`[0.38, 0.42, 0.02]`) stations, and a `45°` rotated `EM-01` (`yaw = 0.7854 rad`). It passes cleanly (`simTime=7.7428s`, `pathLen=2.0526m`, `jointMove=11.7446rad`, `cmds=10`, `collisions=0`, `violations=0`, `dXY=0.00mm`).
- **Obstacle layout that could still break the solution:** Because the controller always commands top-down gripper orientations (`approachVector = [0, 0, -1]`) at waypoints and during approach/placement, an **overhead overhang or ceiling tunnel directly above Source Station A or Processing Station B** (blocking top-down vertical access) or a **maze requiring a tilted gripper wrist pitch (`approachVector ≠ [0, 0, -1]`) to thread through a horizontal slot** could defeat the current top-down approach/release and roadmap waypoints (though Tier 3 joint-space RRT-Connect can traverse tilted mid-transit configurations if start/goal allow top-down access).
- **Detail verified directly from source & simulator runs:** Rather than assuming how sensor noise behaves after grasping or how `closeGripper` treats rotated modules, I inspected `packages/simulation-engine/index.js` directly and verified: (1) `getObjectPose(id)` sets `applyNoise = !obj.held && this._sensorNoise.enabled`, so reading `getObjectPose(id)` post-grasp yields the true un-noised held center; and (2) during initial testing of `custom_dual_hazard`, placing the `0.88 m` cylinder at `x = 0.46` caused the robot's initial `HOME_JOINTS` wrist/gripper capsule (`x = 0.38`, `r = 0.032 m`) to overlap the cylinder (`0.46 - 0.065 - 0.032 = 0.363 < 0.38`), which I caught from the actual simulation failure and corrected to `[0.54, 0.08, 0.44]`.
