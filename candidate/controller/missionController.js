/**
 * PROJECT ATLAS — Level 1 Autonomous Mission Controller (ATLAS-6R)
 *
 * Pure ES module (no Node-only fs imports) so it executes deterministically
 * in both the headless CLI runner, browser dashboard, and evaluator.
 *
 * Implements:
 *   - Dynamic environment perception (`scanWorld`, `identifyTarget`, `identifyDestination`)
 *   - Multi-branch IK + FK workspace/joint limit verification
 *   - Dynamic 3D obstacle-aware swept-collision planning (`obstaclePlanner.js`)
 *   - Explicit grasp verification & bounded `GRIPPER_SLIP_FAULT` recovery
 *   - Post-grasp noise-free held-object offset compensation for accurate placement
 */

import {
  vecSub,
  wrapAngle,
  findCollisionFreeIKSolutions,
  validateLinearCartesianMove,
  verifyLimitsAndWorkspace,
} from '../strategies/kinematicsUtils.js';
import { planCollisionFreePath } from '../strategies/obstaclePlanner.js';

const TRANSIT_SPEED = 0.8;
const APPROACH_SPEED = 0.55;
const MAX_GRASP_ATTEMPTS = 4;

/**
 * Validate standard `{ ok, code, data, message }` response contract.
 */
function assertToolOk(res, actionName) {
  if (!res || typeof res !== 'object') {
    throw new Error(`${actionName} returned an invalid response.`);
  }
  if (!res.ok) {
    const code = res.code || 'UNKNOWN_ERROR';
    const msg = res.message || 'No diagnostic message provided.';
    const err = new Error(`${actionName} failed [${code}]: ${msg}`);
    err.code = code;
    err.details = res.details || null;
    throw err;
  }
  return res;
}

/**
 * Dynamically scan workspace, platforms, obstacles, objects, and destination.
 */
export function scanWorld(tools) {
  const res = assertToolOk(tools.scanEnvironment(), 'scanEnvironment');
  if (!res.data || !Array.isArray(res.data.objects) || !res.data.destination) {
    throw new Error('scanEnvironment returned incomplete world data.');
  }
  return res.data;
}

/**
 * Dynamically identify the target object (e.g. EM-01) and fetch its nominal pose.
 */
export function identifyTarget(tools, env) {
  const targetId = env.destination?.targetObjectId || env.objects[0]?.id;
  if (!targetId) {
    throw new Error('No target object ID found in environment.');
  }
  const poseRes = assertToolOk(tools.getObjectPose(targetId), `getObjectPose(${targetId})`);
  if (!poseRes.data || !Array.isArray(poseRes.data.position)) {
    throw new Error(`getObjectPose(${targetId}) returned invalid pose data.`);
  }
  return poseRes.data;
}

/**
 * Dynamically identify Processing Station B destination parameters.
 */
export function identifyDestination(env, targetObj) {
  const dest = env.destination;
  if (!dest || !Array.isArray(dest.position)) {
    throw new Error('No valid destination found in scanned environment.');
  }
  const platform = (env.platforms || []).find(
    (p) => p.id === dest.id || p.role === 'destination'
  );
  const surfaceZ = dest.surfaceZ ?? (platform ? platform.position[2] + platform.size[2] * 0.5 : 0);
  return {
    id: dest.id,
    targetObjectId: dest.targetObjectId || targetObj.id,
    position: [...dest.position],
    surfaceZ,
    tolerance: dest.tolerance ?? 0.025,
    zTolerance: dest.zTolerance ?? 0.012,
    yawTolerance: dest.yawTolerance ?? null,
    yaw: dest.yaw ?? 0,
  };
}

/**
 * Validate every segment in a joint-space waypoint sequence using swept collision & limit checks.
 */
export function validatePath(tools, path, workspace, safetyMargin = 0) {
  if (!Array.isArray(path) || path.length < 2) {
    return { valid: false, reason: 'Path must contain at least 2 waypoints.' };
  }
  let minClearance = Infinity;
  for (let i = 0; i < path.length; i++) {
    const lim = verifyLimitsAndWorkspace(tools, path[i], workspace);
    if (!lim.valid) {
      return { valid: false, reason: `Waypoint ${i}: ${lim.reason}` };
    }
    if (i > 0) {
      const swept = tools.checkCollision(
        { fromJoints: path[i - 1], toJoints: path[i] },
        { safetyMargin }
      );
      if (!swept.ok) {
        return { valid: false, reason: `Segment ${i - 1}->${i}: ${swept.message}` };
      }
      if (swept.data.colliding) {
        return { valid: false, reason: `Segment ${i - 1}->${i} collides.` };
      }
      if (swept.data.minClearance < minClearance) {
        minClearance = swept.data.minClearance;
      }
    }
  }
  return { valid: true, minClearance };
}

/**
 * Execute a pre-validated joint-space waypoint sequence safely.
 */
export function executeSafeMotion(tools, path, speedScale = TRANSIT_SPEED) {
  const clampedSpeed = Math.min(1.0, Math.max(0.05, speedScale));
  const results = [];
  for (let i = 1; i < path.length; i++) {
    const res = assertToolOk(
      tools.moveJoints(path[i], { speedScale: clampedSpeed }),
      `moveJoints(waypoint ${i}/${path.length - 1})`
    );
    results.push(res.data);
  }
  return results;
}

/**
 * Verify that the gripper actually holds the target object using `inspectGripper()`.
 */
export function verifyGrasp(tools, targetId) {
  const res = assertToolOk(tools.inspectGripper(), 'inspectGripper');
  const g = res.data;
  const holding = Boolean(
    g.state === 'closed' &&
    g.holdingObjectId === targetId &&
    g.contactDetected &&
    g.graspQuality > 0.2
  );
  return { holding, gripper: g };
}

/**
 * Recover cleanly from a transient `GRIPPER_SLIP_FAULT`:
 *   1. Open the gripper and verify open state.
 *   2. Lift slightly to a validated re-approach pose and re-read nominal object pose.
 *   3. Descend linearly back to the grasp pose.
 */
export function recoverFromGripperSlip(tools, targetId, graspYaw, workspace) {
  const openRes = assertToolOk(tools.openGripper(), 'openGripper(slip-recovery)');
  void openRes;

  const inspectOpen = assertToolOk(tools.inspectGripper(), 'inspectGripper(post-open)');
  if (inspectOpen.data.state !== 'open' || inspectOpen.data.holdingObjectId !== null) {
    throw new Error(`Gripper failed to reset cleanly after slip: state=${inspectOpen.data.state}`);
  }

  const curJoints = assertToolOk(tools.getJointPositions(), 'getJointPositions').data;
  const curTcp = assertToolOk(tools.getEndEffectorPose(), 'getEndEffectorPose').data.position;

  // Lift 60 mm vertically if collision-free, then re-read nominal pose and re-descend
  const reapproachPos = [curTcp[0], curTcp[1], curTcp[2] + 0.06];
  const upCheck = validateLinearCartesianMove(tools, curJoints, reapproachPos, graspYaw, {
    safetyMargin: 0,
    workspace,
  });
  if (upCheck.valid) {
    assertToolOk(
      tools.moveToPose(tools.createTopDownPose(reapproachPos, graspYaw), {
        mode: 'linear',
        speedScale: APPROACH_SPEED,
      }),
      'moveToPose(slip-reapproach-up)'
    );

    const refreshed = assertToolOk(tools.getObjectPose(targetId), `getObjectPose(${targetId})`).data;
    const afterUpJoints = assertToolOk(tools.getJointPositions(), 'getJointPositions').data;
    const downCheck = validateLinearCartesianMove(
      tools,
      afterUpJoints,
      refreshed.position,
      graspYaw,
      { safetyMargin: 0, workspace }
    );
    if (!downCheck.valid) {
      throw new Error(`Re-approach linear descent blocked: ${downCheck.reason}`);
    }
    assertToolOk(
      tools.moveToPose(tools.createTopDownPose(refreshed.position, graspYaw), {
        mode: 'linear',
        speedScale: APPROACH_SPEED,
      }),
      'moveToPose(slip-reapproach-down)'
    );
  }
}

/**
 * Execute grasp with explicit inspection and bounded `GRIPPER_SLIP_FAULT` recovery.
 */
export function performGrasp(tools, targetId, graspYaw, workspace) {
  for (let attempt = 1; attempt <= MAX_GRASP_ATTEMPTS; attempt++) {
    const closeRes = tools.closeGripper();

    if (closeRes && closeRes.ok) {
      const check = verifyGrasp(tools, targetId);
      if (check.holding) {
        return { attempt, gripper: check.gripper };
      }
      throw new Error(
        `closeGripper returned OK, but inspectGripper failed verification for "${targetId}".`
      );
    }

    const code = closeRes?.code || 'UNKNOWN_GRIPPER_ERROR';
    if (code === 'GRIPPER_SLIP_FAULT') {
      // Inspect gripper explicitly to confirm slip state before resetting
      verifyGrasp(tools, targetId);
      if (attempt === MAX_GRASP_ATTEMPTS) {
        throw new Error(
          `Exceeded max grasp attempts (${MAX_GRASP_ATTEMPTS}) due to persistent GRIPPER_SLIP_FAULT.`
        );
      }
      recoverFromGripperSlip(tools, targetId, graspYaw, workspace);
      continue;
    }

    // Do not ignore other gripper errors
    throw new Error(`closeGripper failed [${code}]: ${closeRes?.message || 'Unknown error'}`);
  }

  throw new Error(`Failed to grasp "${targetId}" within ${MAX_GRASP_ATTEMPTS} attempts.`);
}

/**
 * Verify that the gripper opened cleanly and released the module.
 */
export function verifyRelease(tools) {
  const inspectRes = assertToolOk(tools.inspectGripper(), 'inspectGripper(post-release)');
  const g = inspectRes.data;
  if (g.state !== 'open' || g.holdingObjectId !== null) {
    throw new Error(`Release verification failed: state=${g.state}, holding=${g.holdingObjectId}`);
  }
  return g;
}

/**
 * Plan and execute safe linear placement and release at Processing Station B.
 */
export function performPlacement(tools, placeTcpPos, placeYaw, workspace) {
  const curJoints = assertToolOk(tools.getJointPositions(), 'getJointPositions(pre-place)').data;
  const downCheck = validateLinearCartesianMove(tools, curJoints, placeTcpPos, placeYaw, {
    safetyMargin: 0,
    workspace,
  });
  if (!downCheck.valid) {
    throw new Error(`Linear placement descent failed pre-validation: ${downCheck.reason}`);
  }

  assertToolOk(
    tools.moveToPose(tools.createTopDownPose(placeTcpPos, placeYaw), {
      mode: 'linear',
      speedScale: APPROACH_SPEED,
    }),
    'moveToPose(place-descent)'
  );

  const openRes = assertToolOk(tools.openGripper(), 'openGripper(release)');
  const gripperAfter = verifyRelease(tools);

  // Retract vertically after release if collision-free
  const postReleaseJoints = assertToolOk(tools.getJointPositions(), 'getJointPositions(post-release)').data;
  const retractPos = [placeTcpPos[0], placeTcpPos[1], placeTcpPos[2] + 0.10];
  const retractCheck = validateLinearCartesianMove(
    tools,
    postReleaseJoints,
    retractPos,
    placeYaw,
    { safetyMargin: 0, workspace }
  );
  if (retractCheck.valid) {
    assertToolOk(
      tools.moveToPose(tools.createTopDownPose(retractPos, placeYaw), {
        mode: 'linear',
        speedScale: APPROACH_SPEED,
      }),
      'moveToPose(post-release-retract)'
    );
  }

  return { releaseData: openRes.data, gripper: gripperAfter };
}

/**
 * Full deterministic state-machine mission controller for ATLAS-6R Level 1.
 */
export async function executeMission(tools, context = {}) {
  const stageHistory = [];
  const enterStage = (stage) => {
    stageHistory.push(stage);
  };

  // 1. INITIALIZE
  enterStage('INITIALIZE');
  const initState = assertToolOk(tools.getRobotState(), 'getRobotState').data;
  const initJoints = [...initState.joints];
  const initTcp = [...initState.endEffectorPose.position];

  // Ensure gripper starts open
  if (initState.gripper.state !== 'open') {
    assertToolOk(tools.openGripper(), 'openGripper(init)');
  }

  // 2. SCAN_ENVIRONMENT
  enterStage('SCAN_ENVIRONMENT');
  const env = scanWorld(tools);
  const workspace = env.workspace;

  // 3. IDENTIFY_OBJECT
  enterStage('IDENTIFY_OBJECT');
  const targetObj = identifyTarget(tools, env);
  const graspPos = [...targetObj.position];
  const graspYaw = targetObj.yaw || 0;

  // 4. IDENTIFY_DESTINATION
  enterStage('IDENTIFY_DESTINATION');
  const dest = identifyDestination(env, targetObj);

  // 5. PLAN_APPROACH
  enterStage('PLAN_APPROACH');
  let approachPlan = null;
  let preGraspPos = null;
  for (const offsetZ of [0.12, 0.09, 0.15, 0.07]) {
    const candPos = [graspPos[0], graspPos[1], graspPos[2] + offsetZ];
    const candPose = tools.createTopDownPose(candPos, graspYaw);
    const ikRes = findCollisionFreeIKSolutions(tools, candPose, initJoints, {
      safetyMargin: 0.002,
      workspace,
    });
    if (!ikRes.ok) continue;

    // Keep only pre-grasp IK branches that also permit a collision-free vertical descent to graspPos
    const validPreGraspJoints = [];
    for (const sol of ikRes.solutions) {
      const desc = validateLinearCartesianMove(tools, sol.joints, graspPos, graspYaw, {
        safetyMargin: 0,
        workspace,
      });
      if (desc.valid) validPreGraspJoints.push(sol.joints);
    }
    if (validPreGraspJoints.length === 0) continue;

    const planned = planCollisionFreePath(
      tools,
      initJoints,
      validPreGraspJoints,
      initTcp,
      candPos,
      env,
      { yaw: graspYaw }
    );
    if (planned.ok) {
      const vCheck = validatePath(tools, planned.path, workspace, 0);
      if (vCheck.valid) {
        approachPlan = planned;
        preGraspPos = candPos;
        break;
      }
    }
  }
  if (!approachPlan) {
    throw new Error('PLAN_APPROACH failed: no collision-free approach path found.');
  }

  // Publish initial preview path
  const previewApproachPts = approachPlan.path.map(
    (q) => assertToolOk(tools.computeFK(q), 'computeFK').data.tcp.position
  );
  tools.setPlannedPath([...previewApproachPts, graspPos]);

  // 6. MOVE_TO_PRE_GRASP
  enterStage('MOVE_TO_PRE_GRASP');
  executeSafeMotion(tools, approachPlan.path, TRANSIT_SPEED);

  // 7. APPROACH_OBJECT
  enterStage('APPROACH_OBJECT');
  const preGraspJoints = assertToolOk(tools.getJointPositions(), 'getJointPositions').data;
  const graspDescentCheck = validateLinearCartesianMove(
    tools,
    preGraspJoints,
    graspPos,
    graspYaw,
    { safetyMargin: 0, workspace }
  );
  if (!graspDescentCheck.valid) {
    throw new Error(`Grasp descent blocked: ${graspDescentCheck.reason}`);
  }
  assertToolOk(
    tools.moveToPose(tools.createTopDownPose(graspPos, graspYaw), {
      mode: 'linear',
      speedScale: APPROACH_SPEED,
    }),
    'moveToPose(approach-grasp)'
  );

  // 8 & 9. CLOSE_GRIPPER & VERIFY_GRASP (with GRIPPER_SLIP_FAULT recovery)
  enterStage('CLOSE_GRIPPER');
  enterStage('VERIFY_GRASP');
  const graspResult = performGrasp(tools, targetObj.id, graspYaw, workspace);

  // Read updated (noise-free while held) object pose and TCP pose to determine exact grasp offset
  const heldObj = assertToolOk(tools.getObjectPose(targetObj.id), `getObjectPose(${targetObj.id}:held)`).data;
  const tcpAtGrasp = assertToolOk(tools.getEndEffectorPose(), 'getEndEffectorPose(at-grasp)').data.position;
  const heldOffset = vecSub(heldObj.position, tcpAtGrasp);

  // Lift vertically to clear the source station before cross-cell transport
  const jointsAtGrasp = assertToolOk(tools.getJointPositions(), 'getJointPositions(at-grasp)').data;
  let liftPos = null;
  for (const liftDelta of [0.14, 0.10, 0.18, 0.08, 0.05]) {
    const candLift = [tcpAtGrasp[0], tcpAtGrasp[1], tcpAtGrasp[2] + liftDelta];
    const liftCheck = validateLinearCartesianMove(tools, jointsAtGrasp, candLift, graspYaw, {
      safetyMargin: 0.002,
      workspace,
    });
    if (liftCheck.valid) {
      liftPos = candLift;
      break;
    }
  }
  if (!liftPos) {
    // Relax safety margin to 0 if needed
    for (const liftDelta of [0.12, 0.08, 0.05]) {
      const candLift = [tcpAtGrasp[0], tcpAtGrasp[1], tcpAtGrasp[2] + liftDelta];
      const liftCheck = validateLinearCartesianMove(tools, jointsAtGrasp, candLift, graspYaw, {
        safetyMargin: 0,
        workspace,
      });
      if (liftCheck.valid) {
        liftPos = candLift;
        break;
      }
    }
  }
  if (liftPos) {
    assertToolOk(
      tools.moveToPose(tools.createTopDownPose(liftPos, graspYaw), {
        mode: 'linear',
        speedScale: APPROACH_SPEED,
      }),
      'moveToPose(post-grasp-lift)'
    );
  }

  // 10. PLAN_TRANSPORT
  enterStage('PLAN_TRANSPORT');
  const liftJoints = assertToolOk(tools.getJointPositions(), 'getJointPositions(post-lift)').data;
  const liftTcp = assertToolOk(tools.getEndEffectorPose(), 'getEndEffectorPose(post-lift)').data.position;

  // Compute exact placement TCP target accounting for any held grasp offset and optional yaw requirement
  let dYaw = 0;
  let placeYaw = graspYaw;
  if (dest.yawTolerance != null) {
    dYaw = wrapAngle((dest.yaw ?? 0) - heldObj.yaw);
    placeYaw = wrapAngle(graspYaw + dYaw);
  }
  const cosD = Math.cos(dYaw);
  const sinD = Math.sin(dYaw);
  const rotOffX = heldOffset[0] * cosD - heldOffset[1] * sinD;
  const rotOffY = heldOffset[0] * sinD + heldOffset[1] * cosD;

  // Place 2 mm above resting surface Z (well within 45 mm safe release height and clears trimmed platform)
  const restingCenterZ = dest.surfaceZ + heldObj.size[2] * 0.5;
  const targetReleaseObjZ = Math.max(dest.position[2], restingCenterZ) + 0.002;
  const placeTcpPos = [
    dest.position[0] - rotOffX,
    dest.position[1] - rotOffY,
    targetReleaseObjZ - heldOffset[2],
  ];

  let transportPlan = null;
  let prePlacePos = null;
  for (const offsetZ of [0.12, 0.09, 0.15, 0.07]) {
    const candPrePlace = [placeTcpPos[0], placeTcpPos[1], placeTcpPos[2] + offsetZ];
    const candPose = tools.createTopDownPose(candPrePlace, placeYaw);
    const ikRes = findCollisionFreeIKSolutions(tools, candPose, liftJoints, {
      safetyMargin: 0.002,
      workspace,
    });
    if (!ikRes.ok) continue;

    const validPrePlaceJoints = [];
    for (const sol of ikRes.solutions) {
      const desc = validateLinearCartesianMove(tools, sol.joints, placeTcpPos, placeYaw, {
        safetyMargin: 0,
        workspace,
      });
      if (desc.valid) validPrePlaceJoints.push(sol.joints);
    }
    if (validPrePlaceJoints.length === 0) continue;

    const planned = planCollisionFreePath(
      tools,
      liftJoints,
      validPrePlaceJoints,
      liftTcp,
      candPrePlace,
      env,
      { yaw: placeYaw }
    );
    if (planned.ok) {
      const vCheck = validatePath(tools, planned.path, workspace, 0);
      if (vCheck.valid) {
        transportPlan = planned;
        prePlacePos = candPrePlace;
        break;
      }
    }
  }
  if (!transportPlan) {
    throw new Error('PLAN_TRANSPORT failed: no collision-free transport path found.');
  }

  // Publish full transport preview path for dashboard visualization
  const previewTransportPts = transportPlan.path.map(
    (q) => assertToolOk(tools.computeFK(q), 'computeFK(transport)').data.tcp.position
  );
  tools.setPlannedPath([...previewApproachPts, graspPos, ...previewTransportPts, placeTcpPos]);

  // 11. EXECUTE_TRANSPORT
  enterStage('EXECUTE_TRANSPORT');
  executeSafeMotion(tools, transportPlan.path, TRANSIT_SPEED);

  // 12, 13, 14, 15. PLAN_RELEASE -> MOVE_TO_DESTINATION -> OPEN_GRIPPER -> VERIFY_RELEASE
  enterStage('PLAN_RELEASE');
  enterStage('MOVE_TO_DESTINATION');
  enterStage('OPEN_GRIPPER');
  enterStage('VERIFY_RELEASE');
  const placementResult = performPlacement(tools, placeTcpPos, placeYaw, workspace);

  // 16. COMPLETE
  enterStage('COMPLETE');
  const missionStatus = assertToolOk(tools.getMissionStatus(), 'getMissionStatus').data;

  return {
    controller: 'atlas-level1-dynamic-planner',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    stages: stageHistory,
    preGraspPos,
    liftPos,
    prePlacePos,
    graspAttempts: graspResult.attempt,
    heldOffset,
    transportStrategy: transportPlan.strategy,
    transportWaypoints: transportPlan.path.length,
    placementResult,
    missionStatus,
  };
}

export async function runMission(tools, context = {}) {
  return executeMission(tools, context);
}

export default runMission;
