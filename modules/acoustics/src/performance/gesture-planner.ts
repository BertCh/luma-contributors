// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';
import type {ExcitationKind} from '../physical-synthesis/excitation';
import type {MalletProperties} from '../physical-synthesis/hertzian-contact';
import {planMallets} from './gesture-planner-mallet';
import {planBow, planFingers, planPiano} from './gesture-planner-strings';
import {type GestureNote, type GesturePart, warnGesture} from './gesture-planner-trajectory';
import type {PerformanceAction} from './performance-action';

export {sampleExciterTrajectory} from './gesture-planner-trajectory';

/** Contact geometry in the instrument's local coordinate frame. */
export interface GestureElement {
  elementId: string;
  /** Strike point or fallback string contact point in metres. */
  contactPoint: Vector3Tuple;
  /** Direction from the element toward the approaching exciter. Defaults to [0, 0, 1]. */
  contactNormal?: Vector3Tuple;
  /** String endpoints in metres, used together to locate bridge-relative string contacts. */
  bridgePoint?: Vector3Tuple;
  nutPoint?: Vector3Tuple;
  /** Tension (N) and vibrating length (m) for the static deflection of a plucked string. */
  stringTension?: number;
  stringLength?: number;
  /** Optional piano key and damper rest positions in metres. Travel follows local Z. */
  keyPoint?: Vector3Tuple;
  damperPoint?: Vector3Tuple;
}

/** Bounds on free-flight exciter speed (m/s) and acceleration (m/s²). */
export interface ExciterLimits {
  maximumSpeed: number;
  maximumAcceleration: number;
}

/** Geometry, part settings and output sampling for score-timed gestures. */
export interface GesturePlanOptions {
  elements: readonly GestureElement[];
  /** Defaults to `${partId}:${pitch}`. */
  resolveElementId?: (action: PerformanceAction) => string;
  parts?: Record<string, PartGestureOptions>;
  /** Uniform samples per second, default 240 Hz. */
  trajectorySampleRate?: number;
}

/** Player and instrument settings for a part. */
export interface PartGestureOptions {
  /** Defaults to the event's exciter. Pluck articulations always use fingers. */
  exciter?: 'mallet' | 'hammer' | 'bow' | 'finger';
  /** Defaults to two mallets or four fingers. Bows and separate key hammers use fixed counts. */
  exciterCount?: number;
  /** Overrides free-flight bounds. Bow stroke reversals are idealized instantaneous changes. */
  limits?: ExciterLimits;
  /** Dimensionless impact restitution override, from zero to one. */
  coefficientOfRestitution?: number;
  /** Use the voice's mallet properties (SI) for the Hunt–Crossley rebound estimate. */
  mallet?: MalletProperties;
  /** Mallet travel clearance or finger follow-through distance in metres. Defaults to 0.03 m. */
  restHeight?: number;
  /** Usable bow hair from frog to tip in metres. Defaults to 0.65 m. */
  bowLength?: number;
  /** Rest in seconds after which a bow retakes at the frog. Defaults to 0.5 s. */
  bowResetAfter?: number;
  /** Hammer rest-to-string distance in metres. Defaults to 0.047 m. */
  hammerBlowDistance?: number;
  /** Time in seconds from first finger contact to pluck release. Defaults to 0.04 s. */
  pluckHoldTime?: number;
}

/** An exciter's contact or pluck release at a fixed score time. */
export interface PlannedContact {
  actionIndex: number;
  /** Audio-clock time in seconds. */
  time: number;
  elementId: string;
  exciterId: string;
  /** Approach speed (m/s), signed for bow strokes and zero for quasistatic pluck release. */
  impactVelocity: number;
  /** Instrument-local position in metres at the impact, stroke onset or finger release. */
  contactPoint: Vector3Tuple;
}

/** One exciter's uniform sample buffers with analytic evaluation through sampleExciterTrajectory. */
export interface ExciterTrajectory {
  exciterId: string;
  partId: string;
  kind: 'mallet' | 'hammer' | 'bow' | 'finger' | 'key' | 'damper';
  /** Time in seconds of sample zero. Preparations may begin before audio-clock zero. */
  startTime: number;
  sampleRate: number;
  sampleCount: number;
  /** Interleaved instrument-local XYZ in metres. For bows, XYZ tracks the hair/string contact. */
  positions: Float32Array;
  /** Interleaved instrument-local XYZ derivatives in m/s. */
  velocities: Float32Array;
  /** Metres from the bow frog, metres of key depression, or metres of damper lift. */
  scalar?: Float32Array;
  contacts: PlannedContact[];
}

/** Scheduled copies, planned contacts in input-action order, motion and feasibility diagnostics. */
export interface GesturePlan {
  actions: PerformanceAction[];
  contacts: PlannedContact[];
  trajectories: ExciterTrajectory[];
  warnings: string[];
}

type MusicalExciter = NonNullable<PartGestureOptions['exciter']>;
const EXCITERS: Record<ExcitationKind, MusicalExciter | undefined> = {
  strike: 'mallet',
  hammer: 'hammer',
  bow: 'bow',
  pluck: 'finger',
  breath: undefined
};

// Player bounds are configurable model assumptions. The mallet speed scale is consistent with
// Dahl (2011), "Striking movements: A survey of motion analysis of percussionists", Fig. 3.
// 400 m/s² corresponds to reaching 10 m/s over 0.125 m at constant acceleration.
// Hammer limits apply at the head (after the action's mechanical amplification).
// Bow and finger caps allow 2 m/s in approximately 67 ms or 25 ms respectively,
// as adjustable arm and finger motion assumptions rather than measured maxima.
const DEFAULT_LIMITS: Record<MusicalExciter, ExciterLimits> = {
  mallet: {maximumSpeed: 10, maximumAcceleration: 400},
  hammer: {maximumSpeed: 10, maximumAcceleration: 2000},
  bow: {maximumSpeed: 2, maximumAcceleration: 30},
  finger: {maximumSpeed: 2, maximumAcceleration: 80}
};
const DEFAULT_NORMAL: Vector3Tuple = [0, 0, 1];

/**
 * Plans exciter motion backward from score times (s) using instrument-local geometry (m).
 * Returns fresh action and event objects. Each planned event uses the score time and exciter
 * speed, including signed bow velocity (m/s). The Hertz voice supplies strike force and
 * duration. Piano event duration follows an explicit release.
 *
 * Unsupported events (such as breath) pass through. Missing geometry or an unreachable
 * contact is reported by input action index. Its audio action stays scheduled and has
 * no gesture. Use voice interaction frames for deformation and rebound during actual contact.
 */
export function planPerformanceGestures(
  actions: readonly PerformanceAction[],
  options: GesturePlanOptions
): GesturePlan {
  const sampleRate = options.trajectorySampleRate ?? 240;
  requirePositive(sampleRate, 'trajectorySampleRate');
  const geometry = new Map<string, {element: GestureElement; normal: Vector3Tuple}>();
  for (const element of options.elements) {
    if (geometry.has(element.elementId)) {
      throw new RangeError(`Duplicate gesture element "${element.elementId}"`);
    }
    const normal = validateElement(element);
    const {contactPoint, bridgePoint, nutPoint, keyPoint, damperPoint} = element;
    geometry.set(element.elementId, {
      normal,
      element: {
        ...element,
        contactPoint: [...contactPoint],
        bridgePoint: bridgePoint && [...bridgePoint],
        nutPoint: nutPoint && [...nutPoint],
        keyPoint: keyPoint && [...keyPoint],
        damperPoint: damperPoint && [...damperPoint]
      }
    });
  }
  const plan: GesturePlan = {
    actions: actions.map(action => ({...action, event: {...action.event}})),
    contacts: [],
    trajectories: [],
    warnings: []
  };
  const parts = new Map<string, Map<MusicalExciter, GestureNote[]>>();
  for (let actionIndex = 0; actionIndex < actions.length; actionIndex++) {
    const action = plan.actions[actionIndex];
    const exciter = EXCITERS[action.event.kind];
    if (!exciter) {
      continue;
    }
    validateAction(action, actionIndex);
    action.event.time = action.time;
    if (exciter === 'mallet') {
      delete action.event.force;
      delete action.event.duration;
    } else if (exciter === 'hammer' && action.releaseTime !== undefined) {
      action.event.duration = action.releaseTime - action.time;
    }
    const elementId =
      options.resolveElementId?.(actions[actionIndex]) ?? `${action.partId}:${action.pitch}`;
    const target = geometry.get(elementId);
    if (!target) {
      plan.warnings.push(`Gesture action ${actionIndex}: missing element "${elementId}"`);
      continue;
    }
    const {element, normal} = target;
    const eventPosition = typeof action.event.position === 'number' ? action.event.position : 0;
    // WaveguideString and BowedString accept plucks from the nut; bow and hammer
    // positions are bridge-relative. Preserve the event convention for synthesis.
    const stringPosition = exciter === 'finger' ? 1 - eventPosition : eventPosition;
    const point =
      exciter !== 'mallet' &&
      typeof action.event.position === 'number' &&
      element.bridgePoint &&
      element.nutPoint
        ? interpolatePoint(element.bridgePoint, element.nutPoint, stringPosition)
        : element.contactPoint;
    let exciterGroups = parts.get(action.partId);
    if (!exciterGroups) {
      exciterGroups = new Map();
      parts.set(action.partId, exciterGroups);
    }
    let notes = exciterGroups.get(exciter);
    if (!notes) {
      notes = [];
      exciterGroups.set(exciter, notes);
    }
    notes.push({actionIndex, action, element, point, normal, stringPosition});
  }

  for (const [partId, groups] of parts) {
    const partOptions =
      options.parts && Object.hasOwn(options.parts, partId) ? options.parts[partId] : {};
    for (const [exciter, notes] of groups) {
      validatePart(partOptions, exciter, partId);
      const part: GesturePart = {
        partId,
        options: partOptions,
        sampleRate,
        limits: partOptions.limits ?? DEFAULT_LIMITS[exciter],
        plan
      };
      if (partOptions.exciter && partOptions.exciter !== exciter && exciter !== 'finger') {
        warnGesture(
          part,
          notes[0],
          `event kind uses ${exciter} instead of the part's ${partOptions.exciter}`
        );
      }
      notes.sort((first, second) => first.action.time - second.action.time);
      switch (exciter) {
        case 'mallet':
          planMallets(part, notes);
          break;
        case 'hammer':
          planPiano(part, notes);
          break;
        case 'bow':
          planBow(part, notes);
          break;
        case 'finger':
          planFingers(part, notes);
          break;
      }
    }
  }
  plan.contacts.sort((first, second) => first.actionIndex - second.actionIndex);
  return plan;
}

function requirePositive(value: number, name: string): void {
  if (!(value > 0 && Number.isFinite(value))) {
    throw new RangeError(`${name} must be finite and positive`);
  }
}

function validateElement(element: GestureElement): Vector3Tuple {
  const {
    elementId,
    contactPoint,
    bridgePoint,
    nutPoint,
    keyPoint,
    damperPoint,
    stringLength,
    stringTension
  } = element;
  const label = `Gesture element "${elementId}"`;
  for (const point of [contactPoint, bridgePoint, nutPoint, keyPoint, damperPoint]) {
    if (point && (point.length !== 3 || !point.every(Number.isFinite))) {
      throw new RangeError(`${label} positions must contain three finite coordinates in metres`);
    }
  }
  if (Boolean(bridgePoint) !== Boolean(nutPoint)) {
    throw new RangeError(`${label} needs both bridgePoint and nutPoint`);
  }
  if (stringLength !== undefined) requirePositive(stringLength, `${label} stringLength`);
  if (stringTension !== undefined) requirePositive(stringTension, `${label} stringTension`);
  if (!element.contactNormal) {
    return DEFAULT_NORMAL;
  }
  const [normalX, normalY, normalZ] = element.contactNormal;
  const length = Math.hypot(normalX, normalY, normalZ);
  requirePositive(length, `${label} contactNormal magnitude`);
  return [normalX / length, normalY / length, normalZ / length];
}

function validateAction(action: PerformanceAction, actionIndex: number): void {
  const {time, releaseTime, event} = action;
  const {velocity, duration, force, position} = event;
  if (
    !Number.isFinite(time) ||
    (releaseTime !== undefined && (!Number.isFinite(releaseTime) || releaseTime < time)) ||
    (velocity !== undefined &&
      (!Number.isFinite(velocity) || (velocity < 0 && event.kind !== 'bow'))) ||
    (duration !== undefined && (!Number.isFinite(duration) || duration < 0)) ||
    (force !== undefined && event.kind === 'pluck' && (!Number.isFinite(force) || force < 0)) ||
    ((event.kind === 'bow' || event.kind === 'pluck') && typeof position !== 'number') ||
    (event.kind !== 'strike' && typeof position === 'number' && !(position >= 0 && position <= 1))
  ) {
    throw new RangeError(
      `Gesture action ${actionIndex} has invalid time, position, velocity, force or duration`
    );
  }
}

function validatePart(options: PartGestureOptions, exciter: MusicalExciter, partId: string): void {
  const label = `Gesture part "${partId}"`;
  const {
    exciterCount,
    limits,
    coefficientOfRestitution,
    restHeight,
    bowLength,
    bowResetAfter,
    hammerBlowDistance,
    pluckHoldTime
  } = options;
  if (
    (exciter === 'mallet' || exciter === 'finger') &&
    exciterCount !== undefined &&
    !(Number.isSafeInteger(exciterCount) && exciterCount > 0)
  ) {
    throw new RangeError(`${label} exciterCount must be a positive integer`);
  }
  if (limits) {
    requirePositive(limits.maximumSpeed, `${label} maximumSpeed`);
    requirePositive(limits.maximumAcceleration, `${label} maximumAcceleration`);
  }
  if (
    coefficientOfRestitution !== undefined &&
    !(coefficientOfRestitution >= 0 && coefficientOfRestitution <= 1)
  ) {
    throw new RangeError(`${label} coefficientOfRestitution must be between zero and one`);
  }
  for (const [name, value] of [
    ['restHeight', restHeight],
    ['bowResetAfter', bowResetAfter],
    ['hysteresisDamping', options.mallet?.hysteresisDamping]
  ] as const) {
    if (value !== undefined && !(value >= 0 && Number.isFinite(value))) {
      throw new RangeError(`${label} ${name} must be finite and nonnegative`);
    }
  }
  for (const [name, value] of [
    ['bowLength', bowLength],
    ['hammerBlowDistance', hammerBlowDistance],
    ['pluckHoldTime', pluckHoldTime]
  ] as const) {
    if (value !== undefined) requirePositive(value, `${label} ${name}`);
  }
}

function interpolatePoint(start: Vector3Tuple, end: Vector3Tuple, fraction: number): Vector3Tuple {
  return [
    start[0] + (end[0] - start[0]) * fraction,
    start[1] + (end[1] - start[1]) * fraction,
    start[2] + (end[2] - start[2]) * fraction
  ];
}
