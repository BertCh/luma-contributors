// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MALLETS,
  type MalletProperties,
  computeImpliedRestitution
} from '../physical-synthesis/hertzian-contact';
import type {PlannedContact} from './gesture-planner';
import {
  type ContactSnapshot,
  type GestureNote,
  type GesturePart,
  type GestureSegment,
  computeArcHeight,
  computeDistance,
  computeTravelTime,
  createTrajectory,
  offsetPoint,
  recordGestureContact,
  warnGesture
} from './gesture-planner-trajectory';

const DEFAULT_MALLET: MalletProperties = MALLETS.yarn;
const PREPARATION_CLEARANCE = 0.002;
const BISECTION_STEPS = 24;

interface MalletStroke {
  requestedSpeed: number;
  speed: number;
  approach: number;
  recovery: number;
}

interface MalletNote extends GestureNote {
  stroke: MalletStroke;
}

/**
 * Allocates two mallets by default in instrument-local X order, then solves bounded flight
 * backward from contacts (s). The wrist/arm stroke uses a cubic acceleration ramp with
 * preferred effective preparation acceleration A/2, so h = v²/A, plus up to 2 mm clearance
 * tapered to zero at v = 0. Shortening the ramp raises its peak acceleration to at most A.
 * Rebound is an instantaneous collision for flight planning. Its outward speed is e·v,
 * where e is the rigid-target Hunt–Crossley estimate (1975, doi:10.1115/1.3423596) or an override.
 * It joins the minimum-jerk transfer at a zero-velocity, zero-acceleration turning point.
 */
export function planMallets(part: GesturePart, notes: readonly GestureNote[]): void {
  const {maximumSpeed, maximumAcceleration} = part.limits;
  const {options} = part;
  const damping = (options.mallet ?? DEFAULT_MALLET).hysteresisDamping ?? 0;
  const restitution = options.coefficientOfRestitution;
  const restHeight = options.restHeight ?? 0.03;
  const reboundSpeed = (speed: number) =>
    speed * (restitution ?? Math.max(0, computeImpliedRestitution(damping, speed)));
  // Above the maximum of v·(1−2λv/3), use its monotone envelope for the
  // feasibility bound. A speed reduction on another gap then cannot invalidate this gap.
  const boundReboundSpeed = (speed: number) =>
    reboundSpeed(
      restitution === undefined && damping > 0 ? Math.min(speed, 0.75 / damping) : speed
    );
  const malletNotes: MalletNote[] = notes.map(note => {
    const requestedSpeed = note.action.event.velocity ?? 1;
    return {
      ...note,
      stroke: {
        requestedSpeed,
        speed: Math.min(maximumSpeed, requestedSpeed),
        approach: 1,
        recovery: 1
      }
    };
  });
  const fitsGap = (
    previous: MalletNote,
    next: MalletNote,
    speedFraction: number,
    heightFraction: number,
    conservative = false
  ) => {
    const approachSpeed = next.stroke.speed * speedFraction;
    const exitSpeed = (conservative ? boundReboundSpeed : reboundSpeed)(
      previous.stroke.speed * speedFraction
    );
    const approach = computeStrokeTime(approachSpeed, maximumAcceleration, heightFraction);
    const recovery = computeStrokeTime(exitSpeed, maximumAcceleration, heightFraction);
    const approachHeight = (approachSpeed * approach) / 3;
    const recoveryHeight = (exitSpeed * recovery) / 3;
    const distance = conservative
      ? computeDistance(previous.point, next.point) + approachHeight + recoveryHeight
      : computeDistance(
          offsetPoint(next.point, next.normal, approachHeight),
          offsetPoint(previous.point, previous.normal, recoveryHeight)
        );
    return (
      approach + recovery + computeTravelTime(distance, part.limits) <=
      next.action.time - previous.action.time
    );
  };
  const slots = allocateHands(
    part,
    malletNotes,
    options.exciterCount ?? 2,
    (previous, next) => fitsGap(previous, next, 0, 0),
    (previous, next) => fitsGap(previous, next, 1, 0)
  );

  for (let slotIndex = 0; slotIndex < slots.length; slotIndex++) {
    const track = slots[slotIndex];
    if (track.length === 0) {
      continue;
    }
    // Try reducing the neighboring preparation and recovery heights before reducing speed.
    // Scale both strikes in a tight gap to preserve their relative dynamics.
    for (let index = track.length - 1; index > 0; index--) {
      const previous = track[index - 1];
      const next = track[index];
      const fraction = solveLargestFraction(fraction => fitsGap(previous, next, fraction, 0));
      previous.stroke.speed *= fraction;
      next.stroke.speed *= fraction;
    }
    // A later reduction can separate turning points that previously coincided.
    // If that happened, use monotone distance bounds on the repair sweep.
    if (track.some((next, index) => index > 0 && !fitsGap(track[index - 1], next, 1, 0))) {
      for (let index = track.length - 1; index > 0; index--) {
        const previous = track[index - 1];
        const next = track[index];
        const fraction = solveLargestFraction(fraction =>
          fitsGap(previous, next, fraction, 0, true)
        );
        previous.stroke.speed *= fraction;
        next.stroke.speed *= fraction;
      }
    }
    for (let index = 1; index < track.length; index++) {
      const previous = track[index - 1];
      const next = track[index];
      const heightFraction = solveLargestFraction(fraction => fitsGap(previous, next, 1, fraction));
      previous.stroke.recovery = heightFraction;
      next.stroke.approach = heightFraction;
    }
    const exciterId = `${part.partId}:mallet:${slotIndex}`;
    const segments: GestureSegment[] = [];
    const snapshots: ContactSnapshot[] = [];
    const contacts: PlannedContact[] = [];
    for (const note of track) {
      const {action, stroke} = note;
      const time = action.time;
      const speed = stroke.speed;
      const exitSpeed = reboundSpeed(speed);
      const approachTime = computeStrokeTime(speed, maximumAcceleration, stroke.approach);
      const recoveryTime = computeStrokeTime(exitSpeed, maximumAcceleration, stroke.recovery);
      const approachPoint = offsetPoint(note.point, note.normal, (speed * approachTime) / 3);
      const recoveryHeight = (exitSpeed * recoveryTime) / 3;
      const recoveryPoint = offsetPoint(note.point, note.normal, recoveryHeight);
      const approachStart = time - approachTime;
      const previous = segments[segments.length - 1];
      if (previous && approachStart > previous.endTime) {
        const duration = approachStart - previous.endTime;
        const distance = computeDistance(previous.end, approachPoint);
        const height = computeArcHeight(distance, duration, part.limits, restHeight);
        segments.push({
          startTime: previous.endTime,
          endTime: approachStart,
          start: previous.end,
          end: approachPoint,
          shape: 'quintic',
          arc: offsetPoint([0, 0, 0], note.normal, height)
        });
      }
      segments.push(
        {
          startTime: approachStart,
          endTime: time,
          start: approachPoint,
          end: note.point,
          shape: 'approach'
        },
        {
          startTime: time,
          endTime: time + recoveryTime,
          start: note.point,
          end: recoveryPoint,
          shape: 'recovery'
        }
      );
      if (note.actionIndex === track[track.length - 1].actionIndex && recoveryHeight < restHeight) {
        const end = offsetPoint(note.point, note.normal, restHeight);
        segments.push({
          startTime: time + recoveryTime,
          endTime:
            time + recoveryTime + computeTravelTime(restHeight - recoveryHeight, part.limits),
          start: recoveryPoint,
          end,
          shape: 'quintic'
        });
      }
      if (speed < stroke.requestedSpeed) {
        warnGesture(
          part,
          note,
          `mallet velocity reduced from ${stroke.requestedSpeed} to ${speed} m/s`
        );
      }
      action.event.velocity = speed;
      contacts.push(recordGestureContact(part, note, exciterId, speed));
      snapshots.push({
        time,
        position: note.point,
        velocity: offsetPoint([0, 0, 0], note.normal, -speed)
      });
    }
    part.plan.trajectories.push(
      createTrajectory(
        exciterId,
        part.partId,
        'mallet',
        part.sampleRate,
        segments,
        contacts,
        snapshots
      )
    );
  }
}

function computeStrokeTime(speed: number, acceleration: number, heightFraction: number): number {
  // With s(u) = h·u³, v = 3h/t and peak acceleration = 2v/t.
  // The added clearance h₀·v²/(v² + A·h₀) keeps both height and duration monotone.
  const clearanceScale = acceleration * PREPARATION_CLEARANCE;
  const preferredTime =
    ((3 * speed) / acceleration) * (1 + clearanceScale / (speed ** 2 + clearanceScale));
  const minimumTime = (2 * speed) / acceleration;
  return minimumTime + heightFraction * (preferredTime - minimumTime);
}

function solveLargestFraction(fits: (fraction: number) => boolean): number {
  if (fits(1)) {
    return 1;
  }
  let lower = 0;
  let upper = 1;
  for (let step = 0; step < BISECTION_STEPS; step++) {
    const fraction = (lower + upper) / 2;
    if (fits(fraction)) {
      lower = fraction;
    } else {
      upper = fraction;
    }
  }
  return lower;
}

/**
 * Assigns playable notes to a fixed number of hands in instrument-local X order.
 * At a chord, try to preserve the left-to-right ordering of its notes. Between chords,
 * prefer assignments that do not cross the last known positions of other hands,
 * and then choose the nearest available hand or estimated home position (m).
 */
export function allocateHands<Note extends GestureNote>(
  part: GesturePart,
  notes: readonly Note[],
  count: number,
  canFollow: (previous: Note, next: Note) => boolean,
  canKeepSpeed: (previous: Note, next: Note) => boolean = canFollow
): Note[][] {
  const slots = Array.from({length: Math.min(count, notes.length)}, (): Note[] => []);
  let minimum = Infinity;
  let maximum = -Infinity;
  for (const {point} of notes) {
    minimum = Math.min(minimum, point[0]);
    maximum = Math.max(maximum, point[0]);
  }

  let first = 0;
  while (first < notes.length) {
    const time = notes[first].action.time;
    let end = first + 1;
    while (notes[end]?.action.time === time) {
      end++;
    }
    const chord = notes.slice(first, end).sort((left, right) => left.point[0] - right.point[0]);
    const choices = chord.map((note, noteIndex) => {
      const candidates: {
        slotIndex: number;
        reduction: number;
        crossings: number;
        distance: number;
      }[] = [];
      for (let slotIndex = 0; slotIndex < slots.length; slotIndex++) {
        const slot = slots[slotIndex];
        const previous = slot[slot.length - 1];
        if (previous && !canFollow(previous, note)) {
          continue;
        }
        const home = minimum + ((slotIndex + 0.5) / slots.length) * (maximum - minimum);
        const distance = previous
          ? computeDistance(previous.point, note.point)
          : Math.abs(home - note.point[0]);
        let crossings = Math.max(0, slotIndex - noteIndex - (slots.length - chord.length));
        for (let otherIndex = 0; otherIndex < slots.length; otherIndex++) {
          const otherSlot = slots[otherIndex];
          const other = otherSlot[otherSlot.length - 1];
          if (other && (other.point[0] - note.point[0]) * (otherIndex - slotIndex) < 0) {
            crossings++;
          }
        }
        candidates.push({
          slotIndex,
          reduction: Number(Boolean(previous && !canKeepSpeed(previous, note))),
          crossings,
          distance
        });
      }
      return candidates.sort(
        (first, second) =>
          first.reduction - second.reduction ||
          first.crossings - second.crossings ||
          first.distance - second.distance
      );
    });
    const assignments: (number | undefined)[] = Array(slots.length).fill(undefined);
    const visited = new Uint8Array(slots.length);
    function assignNote(noteIndex: number): boolean {
      // Prefer a free hand. If all reachable hands are reserved, try to move an
      // earlier note to another hand before declaring the chord unplayable.
      for (const {slotIndex} of choices[noteIndex]) {
        if (!visited[slotIndex] && assignments[slotIndex] === undefined) {
          assignments[slotIndex] = noteIndex;
          return true;
        }
      }
      for (const {slotIndex} of choices[noteIndex]) {
        if (visited[slotIndex]) {
          continue;
        }
        visited[slotIndex] = 1;
        const assigned = assignments[slotIndex];
        if (assigned !== undefined && assignNote(assigned)) {
          assignments[slotIndex] = noteIndex;
          return true;
        }
      }
      return false;
    }
    for (let noteIndex = 0; noteIndex < chord.length; noteIndex++) {
      visited.fill(0);
      if (!assignNote(noteIndex)) {
        warnGesture(
          part,
          chord[noteIndex],
          'no hand can reach the scheduled contact within the flight limits'
        );
      }
    }
    for (let slotIndex = 0; slotIndex < slots.length; slotIndex++) {
      const assigned = assignments[slotIndex];
      if (assigned !== undefined) {
        slots[slotIndex].push(chord[assigned]);
      }
    }
    first = end;
  }
  return slots;
}
