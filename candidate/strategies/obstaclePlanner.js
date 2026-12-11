/**
 * Dynamic 3D Obstacle-Aware Path Planner for ATLAS-6R.
 *
 * Implements a deterministic 3-tier planning pipeline:
 *   1. Direct swept-collision check.
 *   2. Environment-aware 3D waypoint generation + multi-branch IK + Lazy Dijkstra roadmap search.
 *   3. Deterministic fixed-seed bi-directional RRT-Connect fallback in 6-DOF joint space.
 * Followed by deterministic path shortcutting.
 *
 * Pure ES module (no Node-only fs imports).
 */

import {
  jointDistance,
  jointMotionCost,
  vecDist,
  wrapAngle,
  verifyLimitsAndWorkspace,
} from './kinematicsUtils.js';

/**
 * Deterministic Mulberry32 PRNG (used only with fixed seed in Tier 3 fallback).
 */
function createDeterministicRng(seed = 1337) {
  let a = seed >>> 0 || 1;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Simple deterministic binary MinHeap for Dijkstra.
 */
class MinHeap {
  constructor() {
    this._items = [];
  }
  get size() {
    return this._items.length;
  }
  push(node, cost) {
    this._items.push({ node, cost });
    this._siftUp(this._items.length - 1);
  }
  pop() {
    const top = this._items[0];
    const last = this._items.pop();
    if (this._items.length > 0) {
      this._items[0] = last;
      this._siftDown(0);
    }
    return top;
  }
  _siftUp(i) {
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this._items[p].cost <= this._items[i].cost) break;
      [this._items[p], this._items[i]] = [this._items[i], this._items[p]];
      i = p;
    }
  }
  _siftDown(i) {
    const n = this._items.length;
    while (true) {
      let best = i;
      const l = 2 * i + 1;
      const r = 2 * i + 2;
      if (l < n && this._items[l].cost < this._items[best].cost) best = l;
      if (r < n && this._items[r].cost < this._items[best].cost) best = r;
      if (best === i) break;
      [this._items[i], this._items[best]] = [this._items[best], this._items[i]];
      i = best;
    }
  }
}

/**
 * Generate deterministic 3D Cartesian candidate waypoints from current environment geometry.
 * Never uses hardcoded scenario coordinates or hardcoded detours.
 *
 * @param {[number, number, number]} startPos
 * @param {[number, number, number]} goalPos
 * @param {object} env - Output of tools.scanEnvironment().data
 * @param {object} robotSpec - Output of tools.getRobotSpec()
 * @returns {Array<[number, number, number]>}
 */
export function generateCandidateWaypoints(startPos, goalPos, env, robotSpec) {
  const ws = env.workspace || robotSpec.workspace;
  const { d1, L2, L3, dTool } = robotSpec.dimensions;
  const maxWristReach = L2 + L3 - 0.02;
  const minWristReach = Math.abs(L2 - L3) + 0.02;

  const xMin = ws.xMin + 0.07;
  const xMax = ws.xMax - 0.07;
  const yMin = ws.yMin + 0.07;
  const yMax = ws.yMax - 0.07;
  const zMin = Math.max(ws.zMin + 0.14, 0.16);
  const zMax = ws.zMax - 0.07;

  const rawPoints = [];
  const addPoint = (x, y, z) => {
    if (
      !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) ||
      x < xMin || x > xMax || y < yMin || y > yMax || z < zMin || z > zMax
    ) {
      return;
    }
    // Check approximate top-down wrist center reachability from shoulder [0, 0, d1]
    const wristZ = z + dTool;
    const wristDist = Math.hypot(x, y, wristZ - d1);
    if (wristDist > maxWristReach || wristDist < minWristReach) {
      return;
    }
    // Avoid robot base pedestal cylinder (r <= 0.13) at low heights
    if (Math.hypot(x, y) < 0.14 && z < d1 + 0.08) {
      return;
    }
    rawPoints.push([x, y, z]);
  };

  const obstacles = env.obstacles || [];

  // Dynamic Z layers derived from start, goal, and obstacle tops
  const zLayersSet = new Set([
    0.22, 0.30, 0.38, 0.48, 0.58, 0.68, 0.78,
    Number(startPos[2].toFixed(3)),
    Number(goalPos[2].toFixed(3)),
  ]);
  for (const obs of obstacles) {
    const obsH = obs.type === 'cylinder' ? obs.height : (obs.size?.[2] ?? 0.2);
    const obsTop = obs.position[2] + obsH * 0.5;
    if (obsTop + 0.11 <= zMax) zLayersSet.add(Number((obsTop + 0.11).toFixed(3)));
    if (obsTop + 0.19 <= zMax) zLayersSet.add(Number((obsTop + 0.19).toFixed(3)));
  }
  const zLayers = [...zLayersSet]
    .filter((z) => z >= zMin && z <= zMax)
    .sort((a, b) => a - b);

  // 1. Direct and offset corridor points between start and goal
  const midX = 0.5 * (startPos[0] + goalPos[0]);
  const midY = 0.5 * (startPos[1] + goalPos[1]);
  const dxSG = goalPos[0] - startPos[0];
  const dySG = goalPos[1] - startPos[1];
  const distSG = Math.hypot(dxSG, dySG) || 1;
  const nx = -dySG / distSG;
  const ny = dxSG / distSG;

  for (const frac of [0.25, 0.5, 0.75]) {
    const bx = startPos[0] + dxSG * frac;
    const by = startPos[1] + dySG * frac;
    for (const lat of [0, 0.14, -0.14, 0.26, -0.26]) {
      for (const z of zLayers) {
        addPoint(bx + nx * lat, by + ny * lat, z);
      }
    }
  }

  // 2. Obstacle-circumference bypass points (radial and aligned to obstacle yaw)
  for (const obs of obstacles) {
    const [ox, oy, oz] = obs.position;
    const obsH = obs.type === 'cylinder' ? obs.height : (obs.size?.[2] ?? 0.2);
    const obsTop = oz + obsH * 0.5;
    const yaw = obs.yaw || 0;

    let rx = 0.08;
    let ry = 0.08;
    if (obs.type === 'cylinder') {
      rx = obs.radius;
      ry = obs.radius;
    } else if (Array.isArray(obs.size)) {
      rx = obs.size[0] * 0.5;
      ry = obs.size[1] * 0.5;
    }

    const obsZChoices = [
      0.24,
      0.34,
      0.44,
      Math.max(0.24, Math.min(0.45, obsTop * 0.65)),
      obsTop + 0.12,
      obsTop + 0.22,
    ];

    const dirs = 8;
    for (let d = 0; d < dirs; d++) {
      const localAngle = (d * 2 * Math.PI) / dirs;
      const worldAngle = localAngle + yaw;
      const ca = Math.cos(localAngle);
      const sa = Math.sin(localAngle);
      // Support radius along direction in local obstacle frame
      const supportR = obs.type === 'cylinder'
        ? rx
        : Math.hypot(rx * ca, ry * sa);

      for (const clearance of [0.13, 0.21, 0.30]) {
        const dist = supportR + clearance;
        const wx = ox + dist * Math.cos(worldAngle);
        const wy = oy + dist * Math.sin(worldAngle);
        for (const z of obsZChoices) {
          addPoint(wx, wy, z);
        }
      }
    }

    // Over-the-top center points if obstacle top is reachable
    if (obsTop + 0.12 <= zMax) {
      addPoint(ox, oy, obsTop + 0.12);
      addPoint(ox, oy, obsTop + 0.20);
    }
  }

  // 3. Polar / cylindrical arc waypoints around the robot base (natural J1 motion)
  const thetaStart = Math.atan2(startPos[1], startPos[0]);
  const thetaGoal = Math.atan2(goalPos[1], goalPos[0]);
  const dThetaShort = wrapAngle(thetaGoal - thetaStart);
  const dThetaLong = dThetaShort >= 0 ? dThetaShort - 2 * Math.PI : dThetaShort + 2 * Math.PI;

  const angleSet = new Set([
    0, Math.PI / 6, -Math.PI / 6, Math.PI / 3, -Math.PI / 3,
    Math.PI / 2, -Math.PI / 2, (2 * Math.PI) / 3, (-2 * Math.PI) / 3,
  ]);
  for (const frac of [0.25, 0.5, 0.75]) {
    angleSet.add(wrapAngle(thetaStart + dThetaShort * frac));
    angleSet.add(wrapAngle(thetaStart + dThetaLong * frac));
  }
  const angles = [...angleSet].sort((a, b) => a - b);
  const radii = [0.20, 0.28, 0.36, 0.46, 0.56, 0.65];
  const arcHeights = [0.25, 0.38, 0.52, 0.68];

  for (const theta of angles) {
    const ct = Math.cos(theta);
    const st = Math.sin(theta);
    for (const r of radii) {
      for (const z of arcHeights) {
        addPoint(r * ct, r * st, z);
      }
    }
  }

  // Also include elevated midpoint above workcell center
  addPoint(midX, midY, Math.min(zMax - 0.08, 0.65));

  // Deduplicate nearby points deterministically (keep first seen within 0.04 m)
  const unique = [];
  const minSep = 0.04;
  for (const pt of rawPoints) {
    let close = false;
    for (let i = 0; i < unique.length; i++) {
      if (vecDist(pt, unique[i]) < minSep) {
        close = true;
        break;
      }
    }
    if (!close) unique.push(pt);
  }

  return unique;
}

/**
 * Check if a joint configuration is already represented within threshold in node list.
 */
function isNearDuplicateJoints(joints, nodes, minDiff = 0.10) {
  for (let i = 0; i < nodes.length; i++) {
    const q = nodes[i].joints;
    let maxD = 0;
    for (let j = 0; j < 6; j++) {
      const d = Math.abs(q[j] - joints[j]);
      if (d > maxD) maxD = d;
    }
    if (maxD < minDiff) return true;
  }
  return false;
}

/**
 * Deterministic Lazy Dijkstra search on a joint-space roadmap.
 * Swept collisions are evaluated lazily only on edges relaxed from settled nodes.
 */
function searchRoadmapLazyDijkstra(tools, nodes, startIdx, goalIndices, safetyMargin, robotSpec) {
  const n = nodes.length;
  const goalSet = new Set(goalIndices);
  const K = 18;

  // Build deterministic adjacency list (K nearest neighbors + all goals)
  const adj = new Array(n);
  for (let i = 0; i < n; i++) {
    const cands = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      if (i === startIdx && j === startIdx) continue;
      cands.push({ j, cost: jointMotionCost(nodes[i].joints, nodes[j].joints, robotSpec) });
    }
    cands.sort((a, b) => a.cost - b.cost || a.j - b.j);

    const picked = new Set();
    const neighbors = [];
    for (let k = 0; k < Math.min(K, cands.length); k++) {
      picked.add(cands[k].j);
      neighbors.push(cands[k]);
    }
    // Ensure direct connection attempts to every goal node
    for (const gIdx of goalIndices) {
      if (gIdx !== i && !picked.has(gIdx)) {
        neighbors.push({
          j: gIdx,
          cost: jointMotionCost(nodes[i].joints, nodes[gIdx].joints, robotSpec),
        });
      }
    }
    adj[i] = neighbors;
  }

  const dist = new Array(n).fill(Infinity);
  const parent = new Array(n).fill(-1);
  const closed = new Array(n).fill(false);
  const edgeCache = new Map(); // key "min_max" -> boolean (true = collision-free)

  const checkEdge = (u, v) => {
    const a = Math.min(u, v);
    const b = Math.max(u, v);
    const key = `${a}_${b}`;
    if (edgeCache.has(key)) return edgeCache.get(key);
    const res = tools.checkCollision(
      { fromJoints: nodes[u].joints, toJoints: nodes[v].joints },
      { safetyMargin }
    );
    const safe = Boolean(res.ok && !res.data.colliding);
    edgeCache.set(key, safe);
    return safe;
  };

  const heap = new MinHeap();
  dist[startIdx] = 0;
  heap.push(startIdx, 0);

  while (heap.size > 0) {
    const { node: u, cost: d } = heap.pop();
    if (closed[u] || d > dist[u]) continue;
    closed[u] = true;

    if (goalSet.has(u)) {
      const path = [];
      let cur = u;
      while (cur !== -1) {
        path.push(nodes[cur].joints);
        cur = parent[cur];
      }
      path.reverse();
      return {
        found: true,
        path,
        cost: dist[u],
        checkedEdges: edgeCache.size,
      };
    }

    for (const edge of adj[u]) {
      const v = edge.j;
      if (closed[v]) continue;
      const candDist = dist[u] + edge.cost;
      if (candDist >= dist[v]) continue;

      if (checkEdge(u, v)) {
        dist[v] = candDist;
        parent[v] = u;
        heap.push(v, candDist);
      }
    }
  }

  return { found: false, path: null, cost: Infinity, checkedEdges: edgeCache.size };
}

/**
 * Deterministic fixed-seed Bi-Directional RRT-Connect fallback in 6-DOF joint space.
 */
function planRRTConnectDeterministic(tools, startJoints, goalJointsList, safetyMargin, robotSpec) {
  const rng = createDeterministicRng(1337);
  const jointsSpec = robotSpec.joints;
  const maxIter = 300;
  const stepSize = 0.35;

  const treeA = [{ q: [...startJoints], parent: -1 }];
  const treeB = goalJointsList.map((q) => ({ q: [...q], parent: -1 }));

  const sampleQ = () => {
    const q = new Array(6);
    for (let i = 0; i < 6; i++) {
      q[i] = jointsSpec[i].min + rng() * (jointsSpec[i].max - jointsSpec[i].min);
    }
    return q;
  };

  const nearestIdx = (tree, qTarget) => {
    let bestIdx = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDistance(tree[i].q, qTarget);
      if (d < bestD) {
        bestD = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  };

  const steer = (qFrom, qTo) => {
    let maxDq = 0;
    for (let i = 0; i < 6; i++) {
      maxDq = Math.max(maxDq, Math.abs(qTo[i] - qFrom[i]));
    }
    if (maxDq <= stepSize) return [...qTo];
    const ratio = stepSize / maxDq;
    return qFrom.map((v, i) => v + (qTo[i] - v) * ratio);
  };

  const extend = (tree, qTarget) => {
    const idx = nearestIdx(tree, qTarget);
    const qNew = steer(tree[idx].q, qTarget);
    const staticCol = tools.checkCollision(qNew, { safetyMargin });
    if (!staticCol.ok || staticCol.data.colliding) return { status: 'trapped', idx: -1 };
    const swept = tools.checkCollision(
      { fromJoints: tree[idx].q, toJoints: qNew },
      { safetyMargin }
    );
    if (!swept.ok || swept.data.colliding) return { status: 'trapped', idx: -1 };

    const newIdx = tree.length;
    tree.push({ q: qNew, parent: idx });
    const reached = jointDistance(qNew, qTarget) < 1e-3;
    return { status: reached ? 'reached' : 'advanced', idx: newIdx };
  };

  const connect = (tree, qTarget) => {
    let lastIdx = -1;
    for (let step = 0; step < 12; step++) {
      const res = extend(tree, qTarget);
      if (res.status === 'trapped') return { status: 'trapped', idx: lastIdx };
      lastIdx = res.idx;
      if (res.status === 'reached') return { status: 'reached', idx: lastIdx };
    }
    return { status: 'advanced', idx: lastIdx };
  };

  const extractPath = (tree, idx) => {
    const pts = [];
    let cur = idx;
    while (cur !== -1) {
      pts.push(tree[cur].q);
      cur = tree[cur].parent;
    }
    pts.reverse();
    return pts;
  };

  let swapped = false;
  for (let iter = 0; iter < maxIter; iter++) {
    const qRand = sampleQ();
    const activeA = swapped ? treeB : treeA;
    const activeB = swapped ? treeA : treeB;

    const ext = extend(activeA, qRand);
    if (ext.status !== 'trapped') {
      const conn = connect(activeB, activeA[ext.idx].q);
      if (conn.status === 'reached') {
        const pA = extractPath(activeA, ext.idx);
        const pB = extractPath(activeB, conn.idx);
        const full = swapped
          ? [...pB, ...pA.reverse().slice(1)]
          : [...pA, ...pB.reverse().slice(1)];
        return { found: true, path: full };
      }
    }
    swapped = !swapped;
  }

  return { found: false, path: null };
}

/**
 * Deterministically shortcut redundant intermediate waypoints when swept segments are collision-free.
 */
export function shortcutJointPath(tools, path, safetyMargin = 0) {
  if (!path || path.length <= 2) return path;
  const result = [path[0]];
  let i = 0;
  while (i < path.length - 1) {
    let nextIdx = i + 1;
    for (let j = path.length - 1; j > i + 1; j--) {
      const swept = tools.checkCollision(
        { fromJoints: path[i], toJoints: path[j] },
        { safetyMargin }
      );
      if (swept.ok && !swept.data.colliding) {
        nextIdx = j;
        break;
      }
    }
    result.push(path[nextIdx]);
    i = nextIdx;
  }
  return result;
}

/**
 * Plan a collision-free joint-space path from `startJoints` to one of `goalJointsList`.
 *
 * @param {object} tools
 * @param {number[]} startJoints
 * @param {number[][]} goalJointsList
 * @param {[number, number, number]} startPos
 * @param {[number, number, number]} goalPos
 * @param {object} env
 * @param {{ yaw?: number, safetyMargins?: number[] }} [options]
 */
export function planCollisionFreePath(
  tools,
  startJoints,
  goalJointsList,
  startPos,
  goalPos,
  env,
  options = {}
) {
  const robotSpec = tools.getRobotSpec();
  const ws = env.workspace || robotSpec.workspace;
  const yaw = options.yaw ?? 0;
  const safetyMargins = options.safetyMargins ?? [0.015, 0.008, 0.003, 0.0];

  if (!Array.isArray(goalJointsList) || goalJointsList.length === 0) {
    return { ok: false, code: 'NO_GOAL_CONFIG', message: 'No collision-free goal IK configuration provided.' };
  }

  for (const margin of safetyMargins) {
    // Tier 1: Direct swept check to any valid goal branch (pick lowest cost)
    let bestDirect = null;
    let bestDirectCost = Infinity;
    for (const qGoal of goalJointsList) {
      const swept = tools.checkCollision(
        { fromJoints: startJoints, toJoints: qGoal },
        { safetyMargin: margin }
      );
      if (swept.ok && !swept.data.colliding) {
        const cost = jointMotionCost(startJoints, qGoal, robotSpec);
        if (cost < bestDirectCost) {
          bestDirectCost = cost;
          bestDirect = qGoal;
        }
      }
    }
    if (bestDirect) {
      return {
        ok: true,
        strategy: 'direct',
        safetyMargin: margin,
        path: [startJoints, bestDirect],
      };
    }

    // Tier 2: Build deterministic environment-aware roadmap + Lazy Dijkstra
    const candidates3D = generateCandidateWaypoints(startPos, goalPos, env, robotSpec);
    const nodes = [{ joints: [...startJoints], kind: 'start' }];
    const goalIndices = [];

    for (const qGoal of goalJointsList) {
      const col = tools.checkCollision(qGoal, { safetyMargin: margin });
      if (col.ok && !col.data.colliding) {
        goalIndices.push(nodes.length);
        nodes.push({ joints: [...qGoal], kind: 'goal' });
      }
    }
    if (goalIndices.length === 0) continue;

    // Add elevated/tucked joint-space hub configurations around base yaw
    const hubYaws = [-Math.PI * 0.75, -Math.PI / 2, -Math.PI / 4, 0, Math.PI / 4, Math.PI / 2, Math.PI * 0.75];
    for (const q1 of hubYaws) {
      for (const [q2, q3, q5] of [
        [0, 0, Math.PI / 2],
        [-0.35, -0.35, Math.PI / 2 + 0.7],
        [0.25, -0.65, Math.PI / 2 + 0.4],
      ]) {
        const qHub = [q1, q2, q3, 0, q5, yaw];
        const lim = verifyLimitsAndWorkspace(tools, qHub, ws);
        if (!lim.valid) continue;
        const col = tools.checkCollision(qHub, { safetyMargin: margin });
        if (col.ok && !col.data.colliding && !isNearDuplicateJoints(qHub, nodes, 0.12)) {
          nodes.push({ joints: qHub, kind: 'hub' });
        }
      }
    }

    // Convert 3D waypoints to up to 2 distinct collision-free IK branches each
    for (const pt of candidates3D) {
      const pose = tools.createTopDownPose(pt, yaw);
      const ik = tools.solveIK(pose, { seedJoints: startJoints });
      if (!ik.ok) continue;

      let keptForPt = 0;
      for (const sol of ik.data.allSolutions || []) {
        const lim = verifyLimitsAndWorkspace(tools, sol.joints, ws);
        if (!lim.valid) continue;
        const col = tools.checkCollision(sol.joints, { safetyMargin: margin });
        if (!col.ok || col.data.colliding) continue;
        if (!isNearDuplicateJoints(sol.joints, nodes, 0.10)) {
          nodes.push({ joints: sol.joints, kind: 'waypoint', pt });
          keptForPt++;
          if (keptForPt >= 2) break;
        }
      }
    }

    const search = searchRoadmapLazyDijkstra(tools, nodes, 0, goalIndices, margin, robotSpec);
    if (search.found) {
      const smoothed = shortcutJointPath(tools, search.path, margin);
      return {
        ok: true,
        strategy: 'roadmap-dijkstra',
        safetyMargin: margin,
        nodeCount: nodes.length,
        checkedEdges: search.checkedEdges,
        path: smoothed,
      };
    }

    // Tier 3: Deterministic seeded RRT-Connect fallback (without strict margin if needed)
    const rrt = planRRTConnectDeterministic(tools, startJoints, goalJointsList, margin, robotSpec);
    if (rrt.found) {
      const smoothed = shortcutJointPath(tools, rrt.path, margin);
      return {
        ok: true,
        strategy: 'rrt-connect-deterministic',
        safetyMargin: margin,
        path: smoothed,
      };
    }
  }

  return {
    ok: false,
    code: 'PLANNING_FAILED',
    message: 'Failed to find a collision-free path across all planning tiers.',
  };
}
