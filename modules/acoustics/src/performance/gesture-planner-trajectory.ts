// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';
import type {
  ExciterLimits,
  ExciterTrajectory,
  GestureElement,
  GesturePlan,
  PartGestureOptions,
  PlannedContact
} from './gesture-planner';
import type {PerformanceAction} from './performance-action';

const QUINTIC_PEAK_SPEED = 1.875;
const QUINTIC_PEAK_ACCELERATION = 10 / Math.sqrt(3);
const ZERO: Vector3Tuple = [0, 0, 0];

type SegmentShape = 'quintic' | 'quadratic' | 'approach' | 'recovery' | 'linear';
type SampleTarget = Float32Array | number[];

/** Polynomial segment on the audio clock (s), with instrument-local positions and scalar in m. */
export interface GestureSegment {
  startTime: number;
  endTime: number;
  start: Vector3Tuple;
  end: Vector3Tuple;
  shape: SegmentShape;
  arc?: Vector3Tuple;
  startScalar?: number;
  endScalar?: number;
}

/** Exact instrument-local XYZ state (m, m/s) at a score contact time (s). */
export interface ContactSnapshot {
  time: number;
  position: Vector3Tuple;
  velocity: Vector3Tuple;
}

type AnalyticTrajectory = ExciterTrajectory & {
  // Keep the polynomials with the trajectory so structured cloning preserves exact queries.
  segments: readonly GestureSegment[];
  snapshots: readonly ContactSnapshot[];
  scalarMaximumFloat32?: number;
};

/** Returns the Euclidean distance between instrument-local points in metres. */
export function computeDistance(first: Vector3Tuple, second: Vector3Tuple): number {
  return Math.hypot(first[0] - second[0], first[1] - second[1], first[2] - second[2]);
}

/** Offsets an instrument-local point (m) along a unit direction by a distance (m). */
export function offsetPoint(
  point: Vector3Tuple,
  direction: Vector3Tuple,
  distance: number
): Vector3Tuple {
  return [
    point[0] + direction[0] * distance,
    point[1] + direction[1] * distance,
    point[2] + direction[2] * distance
  ];
}

/**
 * Bounds the minimum duration (s) of a rest-to-rest minimum-jerk displacement (m).
 * The peaks of 10u³ − 15u⁴ + 6u⁵ are 1.875 in speed and 10/√3 in acceleration.
 * See Flash and Hogan (1985), doi:10.1523/JNEUROSCI.05-07-01688.1985.
 */
export function computeTravelTime(distance: number, limits: ExciterLimits): number {
  return Math.max(
    (QUINTIC_PEAK_SPEED * distance) / limits.maximumSpeed,
    Math.sqrt((QUINTIC_PEAK_ACCELERATION * distance) / limits.maximumAcceleration)
  );
}

/**
 * Bounds a raised arc (m) that fits alongside the minimum-jerk chord. The arch
 * 64u³(1−u)³ has zero slope and curvature at its endpoints, |slope| ≤ 4 and
 * |curvature| ≤ 24. The triangle inequality combines its peaks with the chord's.
 */
export function computeArcHeight(
  distance: number,
  duration: number,
  limits: ExciterLimits,
  restHeight: number
): number {
  return Math.max(
    0,
    Math.min(
      restHeight,
      (limits.maximumSpeed * duration - QUINTIC_PEAK_SPEED * distance) / 4,
      (limits.maximumAcceleration * duration ** 2 - QUINTIC_PEAK_ACCELERATION * distance) / 24
    )
  );
}

/** Builds an analytic trajectory and samples it at uniform intervals (Hz). */
export function createTrajectory(
  exciterId: string,
  partId: string,
  kind: ExciterTrajectory['kind'],
  sampleRate: number,
  segments: readonly GestureSegment[],
  contacts: PlannedContact[],
  snapshots: readonly ContactSnapshot[] = [],
  scalarMaximum?: number
): ExciterTrajectory {
  const startTime = segments[0].startTime;
  const endTime = segments[segments.length - 1].endTime;
  const sampleCount = Math.ceil((endTime - startTime) * sampleRate) + 1;
  const positions = new Float32Array(3 * sampleCount);
  const velocities = new Float32Array(3 * sampleCount);
  const scalar =
    kind === 'bow' || kind === 'key' || kind === 'damper'
      ? new Float32Array(sampleCount)
      : undefined;
  const scalarMaximumFloat32 =
    scalarMaximum === undefined ? undefined : roundFloat32Down(scalarMaximum);
  const trajectory: AnalyticTrajectory = {
    exciterId,
    partId,
    kind,
    startTime,
    sampleRate,
    sampleCount,
    positions,
    velocities,
    scalar,
    contacts,
    segments,
    snapshots,
    scalarMaximumFloat32
  };
  let segmentIndex = 0;
  let snapshotIndex = 0;
  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
    const time = startTime + sampleIndex / sampleRate;
    while (segments[segmentIndex + 1]?.startTime <= time) {
      segmentIndex++;
    }
    while (snapshots[snapshotIndex]?.time < time) {
      snapshotIndex++;
    }
    evaluateSegment(
      segments[segmentIndex],
      time,
      positions,
      velocities,
      sampleIndex * 3,
      scalar,
      sampleIndex,
      snapshots[snapshotIndex]?.time === time ? snapshots[snapshotIndex] : undefined
    );
    if (
      scalar &&
      scalarMaximumFloat32 !== undefined &&
      scalar[sampleIndex] > scalarMaximumFloat32
    ) {
      scalar[sampleIndex] = scalarMaximumFloat32;
    }
  }
  return trajectory;
}

// Move down one positive Float32 value only when round-to-nearest exceeded the physical bound.
function roundFloat32Down(value: number): number {
  const nearest = Math.fround(value);
  if (nearest <= value) {
    return nearest;
  }
  const encoded = new Float32Array([nearest]);
  const bits = new Uint32Array(encoded.buffer);
  bits[0]--;
  return encoded[0];
}

/**
 * Evaluates an exciter on the audio clock (s) without allocating. XYZ outputs are in m
 * and m/s. An optional one-entry buffer receives the scalar in m. Positions clamp and
 * velocity is zero outside the trajectory. At a strike, velocity is the incoming value.
 */
export function sampleExciterTrajectory(
  trajectory: ExciterTrajectory,
  time: number,
  targetPosition: SampleTarget,
  targetVelocity?: SampleTarget,
  targetScalar?: SampleTarget
): void {
  if (!('segments' in trajectory)) {
    sampleUniformTrajectory(trajectory, time, targetPosition, targetVelocity, targetScalar);
    return;
  }

  const {segments, snapshots, scalarMaximumFloat32} = trajectory as AnalyticTrajectory;
  let lower = 0;
  let upper = segments.length;
  while (upper - lower > 1) {
    const middle = Math.floor((lower + upper) / 2);
    if (segments[middle].startTime <= time) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  const segment = segments[lower];
  lower = 0;
  upper = snapshots.length;
  while (lower < upper) {
    const middle = Math.floor((lower + upper) / 2);
    if (snapshots[middle].time < time) {
      lower = middle + 1;
    } else {
      upper = middle;
    }
  }
  evaluateSegment(
    segment,
    time,
    targetPosition,
    targetVelocity,
    0,
    targetScalar,
    0,
    snapshots[lower]?.time === time ? snapshots[lower] : undefined
  );
  if (targetScalar instanceof Float32Array && scalarMaximumFloat32 !== undefined) {
    targetScalar[0] = Math.min(targetScalar[0], scalarMaximumFloat32);
  }
}

function evaluateSegment(
  segment: GestureSegment,
  time: number,
  position: SampleTarget,
  velocity: SampleTarget | undefined,
  offset: number,
  scalar: SampleTarget | undefined,
  scalarOffset: number,
  snapshot: ContactSnapshot | undefined
): void {
  const {start, end, startTime, endTime, shape, arc} = segment;
  const duration = endTime - startTime;
  const unit = duration > 0 ? Math.max(0, Math.min(1, (time - startTime) / duration)) : 1;
  const complement = 1 - unit;
  const unitSquared = unit * unit;
  let weight: number;
  let slope: number;
  switch (shape) {
    case 'quadratic':
      weight = unitSquared;
      slope = 2 * unit;
      break;
    case 'approach':
      weight = unitSquared * unit;
      slope = 3 * unitSquared;
      break;
    case 'recovery':
      weight = unit * (3 - unit * (3 - unit));
      slope = 3 * complement * complement;
      break;
    case 'linear':
      weight = unit;
      slope = 1;
      break;
    case 'quintic':
      weight = unitSquared * unit * (10 + unit * (-15 + 6 * unit));
      slope = 30 * unitSquared * complement * complement;
      break;
  }
  const arcProduct = unit * complement;
  const arcWeight = arc ? 64 * arcProduct ** 3 : 0;
  const arcSlope = arc ? 192 * arcProduct ** 2 * (1 - 2 * unit) : 0;
  const inverseDuration = time >= startTime && time <= endTime && duration > 0 ? 1 / duration : 0;
  for (let axis = 0; axis < 3; axis++) {
    const rise = (arc ?? ZERO)[axis];
    const distance = end[axis] - start[axis];
    position[offset + axis] =
      snapshot?.position[axis] ??
      (unit === 1 ? end[axis] : start[axis] + distance * weight + rise * arcWeight);
    if (velocity) {
      velocity[offset + axis] =
        snapshot?.velocity[axis] ?? (distance * slope + rise * arcSlope) * inverseDuration;
    }
  }
  if (scalar) {
    const startScalar = segment.startScalar ?? 0;
    const endScalar = segment.endScalar ?? startScalar;
    scalar[scalarOffset] =
      unit === 1 ? endScalar : startScalar + (endScalar - startScalar) * weight;
  }
}

function sampleUniformTrajectory(
  trajectory: ExciterTrajectory,
  time: number,
  position: SampleTarget,
  velocity: SampleTarget | undefined,
  scalar: SampleTarget | undefined
): void {
  const frame = (time - trajectory.startTime) * trajectory.sampleRate;
  const bounded = Math.min(trajectory.sampleCount - 1, Math.max(0, frame));
  const first = Math.floor(bounded);
  const last = Math.ceil(bounded);
  const fraction = bounded - first;
  for (let axis = 0; axis < 3; axis++) {
    const before = first * 3 + axis;
    const after = last * 3 + axis;
    position[axis] =
      (1 - fraction) * trajectory.positions[before] + fraction * trajectory.positions[after];
    if (velocity) {
      velocity[axis] =
        frame === bounded
          ? (1 - fraction) * trajectory.velocities[before] + fraction * trajectory.velocities[after]
          : 0;
    }
  }
  if (scalar) {
    const samples = trajectory.scalar;
    scalar[0] = samples ? (1 - fraction) * samples[first] + fraction * samples[last] : 0;
  }
}

/** Geometry and physical input resolved for a single score action. */
export interface GestureNote {
  actionIndex: number;
  action: PerformanceAction;
  element: GestureElement;
  point: Vector3Tuple;
  normal: Vector3Tuple;
  stringPosition: number;
}

/** Shared settings and output buffers for a group of notes in one part. */
export interface GesturePart {
  partId: string;
  options: PartGestureOptions;
  sampleRate: number;
  limits: ExciterLimits;
  plan: GesturePlan;
}

/** Records the score-time contact (s), position (m) and speed (m/s) for a planned note. */
export function recordGestureContact(
  part: GesturePart,
  note: GestureNote,
  exciterId: string,
  impactVelocity: number,
  contactPoint = note.point
): PlannedContact {
  const {actionIndex, action, element} = note;
  const contact = {
    actionIndex,
    time: action.time,
    elementId: element.elementId,
    exciterId,
    impactVelocity,
    contactPoint
  };
  part.plan.contacts.push(contact);
  return contact;
}

/** Reports a feasibility or velocity adjustment by input action index. */
export function warnGesture(part: GesturePart, note: GestureNote, message: string): void {
  part.plan.warnings.push(`Gesture action ${note.actionIndex}: ${message}`);
}
