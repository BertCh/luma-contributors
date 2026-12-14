// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';
import type {PlannedContact} from './gesture-planner';
import {allocateHands} from './gesture-planner-mallet';
import {
  type ContactSnapshot,
  type GestureNote,
  type GesturePart,
  type GestureSegment,
  computeDistance,
  computeTravelTime,
  createTrajectory,
  offsetPoint,
  recordGestureContact,
  warnGesture
} from './gesture-planner-trajectory';

const KEY_DIP = 0.01;
const DAMPER_CLEARANCE = 0.003;
const DAMPER_FALL_TIME = 0.03;
const ZERO: Vector3Tuple = [0, 0, 0];
const UP: Vector3Tuple = [0, 0, 1];

interface PianoStroke {
  note: GestureNote;
  start: number;
  speed: number;
  release?: number;
}

/**
 * Plans grand-piano action travel backward from the hammer-string impact. Uniform
 * acceleration from rest over d gives travel time 2d/v. With 47 mm of blow distance,
 * that predicts 94 ms at 1 m/s and 19 ms at 5 m/s. Askenfelt and Jansson (1990/91)
 * and Goebl et al. (2005, doi:10.1121/1.1944648) give roughly 148 ms and 28 ms
 * for those attacks including the measured offsets between key bottom and impact.
 * The model lumps the lever train and escapement into one effective travel ratio.
 * https://www.speech.kth.se/music/5_lectures/askenflt/timing.html
 */
export function planPiano(part: GesturePart, notes: readonly GestureNote[]): void {
  const distance = part.options.hammerBlowDistance ?? 0.047;
  const returnTime = computeTravelTime(distance, part.limits);
  const speedLimit = Math.min(
    part.limits.maximumSpeed,
    Math.sqrt(2 * distance * part.limits.maximumAcceleration)
  );
  const keys = new Map<string, PianoStroke[]>();
  for (const note of notes) {
    const {action, element} = note;
    const {time, releaseTime, event} = action;
    const requested = event.velocity ?? 3;
    const speed = Math.min(speedLimit, requested);
    if (speed === 0) {
      warnGesture(part, note, 'a stationary hammer cannot traverse the blow distance');
      continue;
    }
    const start = time - (2 * distance) / speed;
    let strokes = keys.get(element.elementId);
    if (!strokes) {
      strokes = [];
      keys.set(element.elementId, strokes);
    }
    const previous = strokes[strokes.length - 1];
    if (previous) {
      const previousTime = previous.note.action.time;
      if (
        previousTime + returnTime > start ||
        (previous.release ?? previousTime) + DAMPER_FALL_TIME > start
      ) {
        warnGesture(part, note, 'hammer or key cannot return before the next preparation');
        continue;
      }
      previous.release ??= start - DAMPER_FALL_TIME;
    }
    if (speed < requested) {
      warnGesture(part, note, `hammer velocity reduced from ${requested} to ${speed} m/s`);
    }
    event.velocity = speed;
    const release = releaseTime ?? (event.duration ? time + event.duration : undefined);
    strokes.push({note, start, speed, release});
  }
  for (const [elementId, strokes] of keys) {
    if (strokes.length === 0) {
      continue;
    }
    const hammerId = `${part.partId}:hammer:${elementId}`;
    const hammerSegments: GestureSegment[] = [];
    const keySegments: GestureSegment[] = [];
    const damperSegments: GestureSegment[] = [];
    const snapshots: ContactSnapshot[] = [];
    const contacts: PlannedContact[] = [];
    for (const {note, start, speed, release} of strokes) {
      const {point, normal, element} = note;
      const {time} = note.action;
      const rest = offsetPoint(point, normal, distance);
      hammerSegments.push(
        {startTime: start, endTime: time, start: rest, end: point, shape: 'quadratic'},
        // The voice supplies contact and rebound. The visible mechanism resets to its rest point.
        {startTime: time, endTime: time + returnTime, start: point, end: rest, shape: 'quintic'}
      );
      // An approximately 10 mm key dip and a fixed lever ratio give the same phase as the
      // hammer. The damper begins to unseat at half dip. The 3 mm clearance is a visual
      // travel assumption, with a 30 ms fall matching the PianoString damper envelope.
      const key = element.keyPoint ?? element.contactPoint;
      const depressed = offsetPoint(key, UP, -KEY_DIP);
      const damper = element.damperPoint ?? point;
      const lifted = offsetPoint(damper, UP, DAMPER_CLEARANCE);
      keySegments.push({
        startTime: start,
        endTime: time,
        start: key,
        end: depressed,
        shape: 'quadratic',
        endScalar: KEY_DIP
      });
      damperSegments.push({
        startTime: start + (time - start) * Math.sqrt(0.5),
        endTime: time,
        start: damper,
        end: lifted,
        shape: 'quintic',
        endScalar: DAMPER_CLEARANCE
      });
      if (release !== undefined) {
        keySegments.push({
          startTime: release,
          endTime: release + DAMPER_FALL_TIME,
          start: depressed,
          end: key,
          shape: 'quintic',
          startScalar: KEY_DIP,
          endScalar: 0
        });
        // The voice models damper engagement as a linear ramp over the same fall time.
        damperSegments.push({
          startTime: release,
          endTime: release + DAMPER_FALL_TIME,
          start: lifted,
          end: damper,
          shape: 'linear',
          startScalar: DAMPER_CLEARANCE,
          endScalar: 0
        });
      }
      contacts.push(recordGestureContact(part, note, hammerId, speed));
      snapshots.push({time, position: point, velocity: offsetPoint(ZERO, normal, -speed)});
    }
    const {partId, sampleRate} = part;
    part.plan.trajectories.push(
      createTrajectory(hammerId, partId, 'hammer', sampleRate, hammerSegments, contacts, snapshots),
      createTrajectory(`${partId}:key:${elementId}`, partId, 'key', sampleRate, keySegments, []),
      createTrajectory(
        `${partId}:damper:${elementId}`,
        partId,
        'damper',
        sampleRate,
        damperSegments,
        []
      )
    );
  }
}

/**
 * Alternates constant signed hair velocity (m/s), where positive is frog to tip.
 * The hair/string intersection is fixed during sounding strokes. Finite hair travel
 * bounds the speed over that stroke. At a long rest the bow retakes toward the frog.
 * Minimum-jerk travel between string contact points can shorten the preceding stroke.
 */
export function planBow(part: GesturePart, notes: readonly GestureNote[]): void {
  const bowLength = part.options.bowLength ?? 0.65;
  const resetAfter = part.options.bowResetAfter ?? 0.5;
  const playable: GestureNote[] = [];
  for (const note of notes) {
    const previous = playable[playable.length - 1];
    if (
      previous &&
      note.action.time - previous.action.time <=
        computeTravelTime(computeDistance(previous.point, note.point), part.limits)
    ) {
      warnGesture(
        part,
        note,
        'the bow cannot reach the scheduled contact within the flight limits'
      );
    } else {
      playable.push(note);
    }
  }
  const exciterId = `${part.partId}:bow:0`;
  const contacts: PlannedContact[] = [];
  const segments: GestureSegment[] = [];
  let direction = 1;
  let hair = 0;
  for (let index = 0; index < playable.length; index++) {
    const note = playable[index];
    const next = playable[index + 1];
    const {action, point} = note;
    const {event, time, releaseTime} = action;
    const precedingStroke = segments[segments.length - 1];
    if (precedingStroke && time > precedingStroke.endTime) {
      const gap = time - precedingStroke.endTime;
      const retake = gap > resetAfter;
      const hairAtStart = hair;
      if (retake) {
        direction = 1;
        if (computeTravelTime(hair, part.limits) <= gap) {
          hair = 0;
        }
      }
      segments.push({
        startTime: precedingStroke.endTime,
        endTime: time,
        start: precedingStroke.end,
        end: point,
        shape: 'quintic',
        startScalar: hairAtStart,
        endScalar: hair
      });
    }
    const available = direction > 0 ? bowLength - hair : hair;
    const requested = Math.abs(event.velocity ?? 0.2);
    const travel = next ? computeTravelTime(computeDistance(point, next.point), part.limits) : 0;
    const nextStart = next ? next.action.time - travel : Infinity;
    const release = releaseTime ?? Infinity;
    const naturalDuration = requested > 0 ? available / requested : 0;
    const horizon = event.duration === undefined ? nextStart : time + event.duration;
    const intendedEnd = Math.min(release, horizon);
    const scheduledEnd = intendedEnd === Infinity ? time + naturalDuration : intendedEnd;
    const endTime = Math.max(time, Math.min(scheduledEnd, nextStart));
    const duration = endTime - time;
    const speed = Math.min(
      requested,
      part.limits.maximumSpeed,
      duration > 0 ? available / duration : Infinity
    );
    if (speed < requested) {
      warnGesture(part, note, `bow velocity reduced from ${requested} to ${speed} m/s`);
    }
    if (endTime < scheduledEnd) {
      warnGesture(part, note, 'bow stroke shortened to reach the next contact');
    }
    event.velocity = direction * speed;
    if (event.duration === undefined || endTime < time + event.duration) {
      event.duration = duration;
    }
    const endHair = Math.max(0, Math.min(bowLength, hair + event.velocity * duration));
    segments.push({
      startTime: time,
      endTime,
      start: point,
      end: point,
      shape: 'linear',
      startScalar: hair,
      endScalar: endHair
    });
    contacts.push(recordGestureContact(part, note, exciterId, event.velocity));
    direction = -direction;
    hair = endHair;
  }
  part.plan.trajectories.push(
    createTrajectory(
      exciterId,
      part.partId,
      'bow',
      part.sampleRate,
      segments,
      contacts,
      [],
      bowLength
    )
  );
}

interface FingerNote extends GestureNote {
  rest: Vector3Tuple;
  released: Vector3Tuple;
  followThrough: Vector3Tuple;
  arrivalTime: number;
  approachStart: number;
  followThroughEnd: number;
  recoveryEnd: number;
}

/**
 * Plans a quasistatic transverse pluck. For small slopes the two straight string
 * segments balance F = T·y·(1/(Lp) + 1/(L(1−p))), so y = F·L·p(1−p)/T in metres.
 * The finger reaches the undeflected string a fixed hold time before onset, then
 * loads it from rest and releases at zero velocity, as in the waveguide initialization.
 */
export function planFingers(part: GesturePart, notes: readonly GestureNote[]): void {
  const holdTime = part.options.pluckHoldTime ?? 0.04;
  const clearance = part.options.restHeight ?? 0.03;
  const approachDuration = computeTravelTime(clearance, part.limits);
  const fingerNotes: FingerNote[] = notes.map(note => {
    const {action, point, normal, element, stringPosition} = note;
    const {stringTension, stringLength} = element;
    const force = action.event.force ?? 1;
    const displacement =
      stringTension && stringLength
        ? (force * stringLength * stringPosition * (1 - stringPosition)) / stringTension
        : 0;
    const arrivalTime = action.time - holdTime;
    const followThroughEnd = action.time + approachDuration;
    return {
      ...note,
      rest: offsetPoint(point, normal, clearance),
      released: offsetPoint(point, normal, displacement),
      followThrough: offsetPoint(point, normal, displacement + clearance),
      arrivalTime,
      approachStart: arrivalTime - approachDuration,
      followThroughEnd,
      recoveryEnd: followThroughEnd + computeTravelTime(displacement, part.limits)
    };
  });
  const slots = allocateHands(
    part,
    fingerNotes,
    part.options.exciterCount ?? 4,
    (previous, next) =>
      previous.recoveryEnd +
        computeTravelTime(computeDistance(previous.rest, next.rest), part.limits) <=
      next.approachStart
  );
  for (let slotIndex = 0; slotIndex < slots.length; slotIndex++) {
    const track = slots[slotIndex];
    if (track.length === 0) {
      continue;
    }
    const exciterId = `${part.partId}:finger:${slotIndex}`;
    const segments: GestureSegment[] = [];
    const contacts: PlannedContact[] = [];
    for (const note of track) {
      const {
        approachStart,
        arrivalTime,
        followThroughEnd,
        recoveryEnd,
        point,
        rest,
        released,
        followThrough
      } = note;
      const {time} = note.action;
      const previous = segments[segments.length - 1];
      if (previous && approachStart > previous.endTime) {
        segments.push({
          startTime: previous.endTime,
          endTime: approachStart,
          start: previous.end,
          end: rest,
          shape: 'quintic'
        });
      }
      segments.push(
        {startTime: approachStart, endTime: arrivalTime, start: rest, end: point, shape: 'quintic'},
        {startTime: arrivalTime, endTime: time, start: point, end: released, shape: 'quintic'},
        {
          startTime: time,
          endTime: followThroughEnd,
          start: released,
          end: followThrough,
          shape: 'quintic'
        },
        {
          startTime: followThroughEnd,
          endTime: recoveryEnd,
          start: followThrough,
          end: rest,
          shape: 'quintic'
        }
      );
      contacts.push(recordGestureContact(part, note, exciterId, 0, released));
    }
    part.plan.trajectories.push(
      createTrajectory(exciterId, part.partId, 'finger', part.sampleRate, segments, contacts)
    );
  }
}
