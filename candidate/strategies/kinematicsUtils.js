/**
 * Kinematics, Workspace, and Swept-Motion Validation Helpers for ATLAS-6R.
 *
 * Pure ES module (no Node-only fs imports) so it executes identically in
 * headless CLI, browser dashboard, and evaluation environments.
 */

export function vecAdd(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vecSub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vecDist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function vecDistXY(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

export function wrapAngle(a) {
  let x = ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  if (x <= -Math.PI) x += 2 * Math.PI;
  return x;
}

/**
 * Weighted joint-space distance matching ATLAS-6R IK branch metric.
 */
export function jointDistance(qA, qB, weights = [1.4, 1.2, 1.0, 0.7, 0.7, 0.5]) {
  let sum = 0;
  for (let i = 0; i < 6; i++) {
    const d = qA[i] - qB[i];
    sum += weights[i] * d * d;
  }
  return Math.sqrt(sum);
}

/**
 * Deterministic motion-time cost proxy between two joint configurations.
 */
export function jointMotionCost(qA, qB, robotSpec) {
  const jointsSpec = robotSpec?.joints;
  if (!jointsSpec) return jointDistance(qA, qB);
  let maxT = 0;
  let sumDq = 0;
  for (let i = 0; i < 6; i++) {
    const dq = Math.abs(qB[i] - qA[i]);
    sumDq += dq;
    const t = dq / (jointsSpec[i]?.maxVelocity || 2.0);
    if (t > maxT) maxT = t;
  }
  // Primary: duration proxy; secondary tie-breaker: total joint displacement
  return maxT + 0.05 * sumDq + 0.15;
}

/**
 * Verify joint limits and workspace bounds for a joint configuration via FK.
 */
export function verifyLimitsAndWorkspace(tools, joints, workspace) {
  if (!Array.isArray(joints) || joints.length !== 6) {
    return { valid: false, reason: 'Invalid joint array length.' };
  }
  const spec = tools.getRobotSpec();
  for (let i = 0; i < 6; i++) {
    const q = joints[i];
    const lim = spec.joints[i];
    if (!Number.isFinite(q) || q < lim.min - 1e-6 || q > lim.max + 1e-6) {
      return { valid: false, reason: `Joint ${lim.name} out of limits: ${q}` };
    }
  }
  const fkRes = tools.computeFK(joints);
  if (!fkRes.ok) {
    return { valid: false, reason: fkRes.message || 'FK failed' };
  }
  if (workspace) {
    const tcp = fkRes.data.tcp.position;
    if (
      tcp[0] < workspace.xMin || tcp[0] > workspace.xMax ||
      tcp[1] < workspace.yMin || tcp[1] > workspace.yMax ||
      tcp[2] < workspace.zMin || tcp[2] > workspace.zMax
    ) {
      return { valid: false, reason: `TCP [${tcp.join(', ')}] outside workspace bounds.` };
    }
  }
  return { valid: true, fk: fkRes.data };
}

/**
 * Solve IK and return all collision-free joint solutions sorted by distance from seedJoints.
 *
 * @param {object} tools
 * @param {object} targetPose
 * @param {number[]} seedJoints
 * @param {{ safetyMargin?: number, workspace?: object }} [options]
 */
export function findCollisionFreeIKSolutions(tools, targetPose, seedJoints, options = {}) {
  const safetyMargin = options.safetyMargin ?? 0;
  const workspace = options.workspace ?? null;

  const ikRes = tools.solveIK(targetPose, { seedJoints });
  if (!ikRes.ok) {
    return { ok: false, code: ikRes.code, message: ikRes.message, solutions: [] };
  }

  const valid = [];
  for (const sol of ikRes.data.allSolutions || []) {
    const lim = verifyLimitsAndWorkspace(tools, sol.joints, workspace);
    if (!lim.valid) continue;

    const col = tools.checkCollision(sol.joints, { safetyMargin });
    if (!col.ok || col.data.colliding) continue;

    valid.push({
      joints: sol.joints,
      branch: sol.branch,
      distanceFromSeed: sol.distanceFromSeed,
      minClearance: col.data.minClearance,
      fk: lim.fk,
    });
  }

  if (valid.length === 0) {
    return {
      ok: false,
      code: 'COLLISION_OR_LIMIT',
      message: 'All IK branches collide or violate workspace/joint limits.',
      solutions: [],
    };
  }

  return { ok: true, code: 'OK', solutions: valid };
}

/**
 * Pre-validate an entire straight-line Cartesian move (`moveToPose(..., { mode: 'linear' })`)
 * using the exact 15 mm step discretization of SimulationEngine.
 *
 * @param {object} tools
 * @param {number[]} startJoints
 * @param {[number, number, number]} targetPosition
 * @param {number} yaw
 * @param {{ safetyMargin?: number, workspace?: object }} [options]
 */
export function validateLinearCartesianMove(tools, startJoints, targetPosition, yaw, options = {}) {
  const safetyMargin = options.safetyMargin ?? 0;
  const workspace = options.workspace ?? null;

  const startFk = tools.computeFK(startJoints);
  if (!startFk.ok) {
    return { valid: false, reason: 'Start FK invalid.' };
  }
  const pStart = startFk.data.tcp.position;
  const pEnd = targetPosition;
  const dist = vecDist(pStart, pEnd);
  const steps = Math.max(2, Math.ceil(dist / 0.015));

  let prevQ = [...startJoints];
  let minClearance = Infinity;

  for (let k = 1; k <= steps; k++) {
    const u = k / steps;
    const pInterp = [
      pStart[0] + (pEnd[0] - pStart[0]) * u,
      pStart[1] + (pEnd[1] - pStart[1]) * u,
      pStart[2] + (pEnd[2] - pStart[2]) * u,
    ];
    const pose = tools.createTopDownPose(pInterp, yaw);
    const ik = tools.solveIK(pose, { seedJoints: prevQ });
    if (!ik.ok) {
      return { valid: false, reason: `Linear IK failed at step ${k}/${steps}: ${ik.message}` };
    }
    const lim = verifyLimitsAndWorkspace(tools, ik.data.joints, workspace);
    if (!lim.valid) {
      return { valid: false, reason: lim.reason };
    }
    const swept = tools.checkCollision(
      { fromJoints: prevQ, toJoints: ik.data.joints },
      { safetyMargin }
    );
    if (!swept.ok || swept.data.colliding) {
      return {
        valid: false,
        reason: swept.ok ? 'Swept collision during linear segment.' : swept.message,
      };
    }
    if (swept.data.minClearance < minClearance) {
      minClearance = swept.data.minClearance;
    }
    prevQ = ik.data.joints;
  }

  return {
    valid: true,
    endJoints: prevQ,
    minClearance,
    steps,
  };
}
