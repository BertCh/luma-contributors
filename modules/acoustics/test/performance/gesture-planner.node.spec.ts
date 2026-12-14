// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {MATERIALS} from '../../src/modal-analysis/materials';
import type {Vector3Tuple} from '../../src/modal-analysis/modal-model';
import {
  type ExciterTrajectory,
  type GestureElement,
  planPerformanceGestures,
  sampleExciterTrajectory
} from '../../src/performance/gesture-planner';
import type {PerformanceAction} from '../../src/performance/performance-action';
import {MALLETS} from '../../src/physical-synthesis/hertzian-contact';
import {INTERACTION_FIELD} from '../../src/physical-synthesis/interaction-state';
import {ModalResonatorBank} from '../../src/physical-synthesis/modal-resonator-bank';
import {createUndercutBarModel} from '../../src/physical-synthesis/percussion-models';
import {createStringPhysicalProperties} from '../../src/physical-synthesis/string-physics';
import {WaveguideString} from '../../src/physical-synthesis/waveguide-string';

const LIMITS = {maximumSpeed: 5, maximumAcceleration: 300};
const MARIMBA: GestureElement[] = [
  {elementId: 'marimba:60', contactPoint: [-0.17, 0, 0.113456789]},
  {elementId: 'marimba:72', contactPoint: [0.27, 0.01, 0.12], contactNormal: [0, 0.6, 0.8]},
  {elementId: 'marimba:84', contactPoint: [0.56, 0, 0.1]}
];

function createStrike(
  noteIndex: number,
  time: number,
  pitch: number,
  velocity = 2
): PerformanceAction {
  return {
    time,
    partId: 'marimba',
    noteIndex,
    pitch,
    event: {kind: 'strike', time, position: 0.5, velocity, duration: 0.002, force: 16}
  };
}

function readTrajectory(trajectory: ExciterTrajectory, time: number) {
  const position = [0, 0, 0];
  const velocity = [0, 0, 0];
  const scalar = [0];
  sampleExciterTrajectory(trajectory, time, position, velocity, scalar);
  return {position, velocity, scalar: scalar[0]};
}

function expectVector(actual: number[], expected: Vector3Tuple): number {
  const error = Math.hypot(
    actual[0] - expected[0],
    actual[1] - expected[1],
    actual[2] - expected[2]
  );
  expect(error).toBeLessThan(1e-9);
  return error;
}

test('preserves precise mallet contacts for unsorted input, leaps, repeats and a chord', () => {
  const actions = [
    createStrike(0, 0.34387, 84, 3),
    createStrike(1, 0.03761, 60, 2),
    createStrike(2, 0.03761, 72, 2),
    createStrike(3, 0.63691, 84, 3),
    createStrike(4, 0.94603, 60, 2)
  ];
  const plan = planPerformanceGestures(actions, {elements: MARIMBA});
  expect(plan.contacts.map(contact => contact.time)).toEqual(actions.map(action => action.time));
  expect(plan.warnings).toEqual([]);
  expect(plan.contacts[1].exciterId).not.toBe(plan.contacts[2].exciterId);
  const positionErrors: number[] = [];
  const velocityErrors: number[] = [];
  for (const contact of plan.contacts) {
    const action = plan.actions[contact.actionIndex];
    const element = MARIMBA.find(candidate => candidate.elementId === contact.elementId)!;
    const normal = element.contactNormal ?? [0, 0, 1];
    const trajectory = plan.trajectories.find(
      candidate => candidate.exciterId === contact.exciterId
    )!;
    const {position, velocity} = readTrajectory(trajectory, contact.time);
    positionErrors.push(expectVector(position, element.contactPoint));
    velocityErrors.push(
      expectVector(velocity, [
        -contact.impactVelocity * normal[0],
        -contact.impactVelocity * normal[1],
        -contact.impactVelocity * normal[2]
      ])
    );
    expect(action.event.velocity).toBe(contact.impactVelocity);
    expect(action.event).not.toHaveProperty('force');
    expect(action.event).not.toHaveProperty('duration');
    expect(action).not.toBe(actions[contact.actionIndex]);
    expect(actions[contact.actionIndex].event.duration).toBe(0.002);
    expect(actions[contact.actionIndex].event.force).toBe(16);
  }
  console.log(
    `Maximum contact error: ${Math.max(...positionErrors)} m, ${Math.max(...velocityErrors)} m/s`
  );
});

test('shrinks mallet preparation before reducing speed and respects flight limits', () => {
  const actions = [
    createStrike(0, 0.1, 60, 5),
    createStrike(1, 0.179, 60, 5),
    createStrike(2, 0.198, 60, 5),
    createStrike(3, 0.5, 72, 4)
  ];
  const plan = planPerformanceGestures(actions, {
    elements: MARIMBA,
    trajectorySampleRate: 2400,
    parts: {marimba: {exciterCount: 1, limits: LIMITS}}
  });
  const trajectory = plan.trajectories[0];
  const reduced = plan.contacts[2];
  expect(plan.contacts.map(contact => contact.time)).toEqual(actions.map(action => action.time));
  expect(plan.contacts[0].impactVelocity).toBe(5);
  expect(reduced.impactVelocity).toBeLessThan(5);
  expect(reduced.impactVelocity).toBeGreaterThan(0);
  expect(plan.actions[2].event.velocity).toBe(reduced.impactVelocity);
  expect(plan.warnings.some(warning => /action 2.*velocity/i.test(warning))).toBe(true);
  expect(trajectory.positions).toHaveLength(trajectory.sampleCount * 3);
  expect(trajectory.velocities).toHaveLength(trajectory.sampleCount * 3);
  let maximumSpeed = 0;
  let maximumAcceleration = 0;
  for (let index = 0; index < trajectory.sampleCount; index++) {
    const offset = 3 * index;
    const velocity = trajectory.velocities;
    const time = trajectory.startTime + index / trajectory.sampleRate;
    const previousTime = time - 1 / trajectory.sampleRate;
    maximumSpeed = Math.max(
      maximumSpeed,
      Math.hypot(velocity[offset], velocity[offset + 1], velocity[offset + 2])
    );
    // The finite difference across impact measures a contact impulse, rather than flight acceleration.
    if (
      index > 0 &&
      !trajectory.contacts.some(contact => contact.time >= previousTime && contact.time <= time)
    ) {
      maximumAcceleration = Math.max(
        maximumAcceleration,
        trajectory.sampleRate *
          Math.hypot(
            velocity[offset] - velocity[offset - 3],
            velocity[offset + 1] - velocity[offset - 2],
            velocity[offset + 2] - velocity[offset - 1]
          )
      );
    }
  }
  console.log(
    `Mallet flight maxima: ${maximumSpeed.toFixed(3)} m/s and ${maximumAcceleration.toFixed(3)} m/s²`
  );
  expect(maximumSpeed).toBeLessThanOrEqual(LIMITS.maximumSpeed * 1.01);
  expect(maximumAcceleration).toBeLessThanOrEqual(LIMITS.maximumAcceleration * 1.01);
});

test('shortens the preparation without slowing an elastic repeat when the turning points match', () => {
  const first = createStrike(0, 0.1, 60, 5);
  const second = createStrike(1, 0.19, 60, 5);
  const options = {
    elements: MARIMBA,
    parts: {marimba: {exciterCount: 1, limits: LIMITS, restHeight: 0}}
  };
  const solo = planPerformanceGestures([second], options).trajectories[0];
  const repeated = planPerformanceGestures([first, second], options);
  expect(repeated.warnings).toEqual([]);
  expect(repeated.contacts.map(contact => contact.impactVelocity)).toEqual([5, 5]);
  const time = second.time - 0.004;
  const soloHeight = readTrajectory(solo, time).position[2];
  const shorterHeight = readTrajectory(repeated.trajectories[0], time).position[2];
  expect(shorterHeight).toBeLessThan(soloHeight);
});

test('assigns two reachable notes in a chord when one note has only one feasible hand', () => {
  const elements: GestureElement[] = [
    {elementId: 'marimba:60', contactPoint: [0, 1, 0]},
    {elementId: 'marimba:62', contactPoint: [1, 0, 0]},
    {elementId: 'marimba:64', contactPoint: [0.42, 0.5, 0]},
    {elementId: 'marimba:65', contactPoint: [0.47, 1, 0]}
  ];
  const plan = planPerformanceGestures(
    [
      createStrike(0, 0.1, 60, 0.5),
      createStrike(1, 0.1, 62, 0.5),
      createStrike(2, 0.255, 64, 0.5),
      createStrike(3, 0.255, 65, 0.5)
    ],
    {elements}
  );
  expect(plan.contacts).toHaveLength(4);
  expect(plan.contacts[0].exciterId).toBe(plan.contacts[3].exciterId);
  expect(plan.contacts[1].exciterId).toBe(plan.contacts[2].exciterId);
});

test('preserves analytic contact precision when transferring sample buffers across a worker boundary', () => {
  const plan = planPerformanceGestures([createStrike(0, 0.021381, 72, 1.234)], {elements: MARIMBA});
  const original = plan.trajectories[0];
  const clone = structuredClone(original, {
    transfer: [original.positions.buffer, original.velocities.buffer]
  });
  const {position, velocity} = readTrajectory(clone, plan.contacts[0].time);
  expectVector(position, MARIMBA[1].contactPoint);
  expectVector(velocity, [0, -1.234 * 0.6, -1.234 * 0.8]);
});

test('raises mallet preparation with impact speed and solves the stroke backward', () => {
  const heights = [1, 2, 4].map(speed => {
    const plan = planPerformanceGestures([createStrike(0, 0.01, 60, speed)], {
      elements: MARIMBA,
      parts: {marimba: {limits: LIMITS}}
    });
    const trajectory = plan.trajectories[0];
    const {position, velocity} = readTrajectory(trajectory, trajectory.startTime);
    expectVector(velocity, [0, 0, 0]);
    const height = position[2] - MARIMBA[0].contactPoint[2];
    // For a cubic downstroke from rest, v = 3h / elapsed time.
    expect(height).toBeCloseTo((speed * (0.01 - trajectory.startTime)) / 3, 12);
    expect(height).toBeGreaterThanOrEqual(speed ** 2 / LIMITS.maximumAcceleration);
    return height;
  });
  expect(heights[0]).toBeLessThan(heights[1]);
  expect(heights[1]).toBeLessThan(heights[2]);
});

test('drives dynamic Hertz voices from the planned velocity alone', () => {
  const sampleRate = 48000;
  const mallet = {...MALLETS.yarn, hysteresisDamping: 0.06};
  const actions = [
    createStrike(0, 0.05, 60, 1),
    createStrike(1, 0.3, 72, 2),
    createStrike(2, 0.6, 84, 3)
  ];
  const plan = planPerformanceGestures(actions, {elements: MARIMBA, parts: {marimba: {mallet}}});
  expect(plan.contacts).toHaveLength(3);
  let renderMilliseconds = 0;
  let renderedFrames = 0;
  const errors: number[] = [];
  for (const contact of plan.contacts) {
    const action = plan.actions[contact.actionIndex];
    const model = createUndercutBarModel({
      length: 0.48 - 0.02 * contact.actionIndex,
      width: 0.055,
      thickness: 0.026,
      material: MATERIALS['wood-rosewood'],
      undercut: {length: 0.17, depth: 0.006},
      modeCount: 6
    });
    const voice = new ModalResonatorBank(model, {sampleRate, mallet, contactModel: 'dynamic'});
    const layout = voice.enableInteractionState();
    const state = new Float32Array(layout.frameLength);
    const contactFrame = Math.round(contact.time * sampleRate);
    const audio = new Float32Array(contactFrame + 600);
    const renderStart = performance.now();
    voice.renderBlock(audio, 0, contactFrame);
    renderedFrames += contactFrame;
    // Capture with frame period one. Read immediately after excite, before integrating the hit.
    voice.excite(action.event);
    voice.writeInteractionState(state, 0);
    expect(state[INTERACTION_FIELD.EXCITER_VELOCITY]).toBe(-contact.impactVelocity);
    for (let frameIndex = contactFrame; frameIndex < audio.length; frameIndex++) {
      voice.renderBlock(audio, frameIndex, 1);
      voice.writeInteractionState(state, 0);
      renderedFrames++;
      if (state[INTERACTION_FIELD.CONTACT] === 0) {
        break;
      }
    }
    renderMilliseconds += performance.now() - renderStart;
    expect(state[INTERACTION_FIELD.CONTACT]).toBe(0);
    expect(state[INTERACTION_FIELD.EXCITER_VELOCITY]).toBeGreaterThan(0);
    const trajectory = plan.trajectories.find(
      candidate => candidate.exciterId === contact.exciterId
    )!;
    const normal = MARIMBA[contact.actionIndex].contactNormal ?? [0, 0, 1];
    const {velocity} = readTrajectory(trajectory, contact.time + 1e-9);
    const rebound = velocity[0] * normal[0] + velocity[1] * normal[1] + velocity[2] * normal[2];
    // Hunt–Crossley rigid-target estimate versus first free-flight sample of the finite-mass bar.
    const predicted =
      contact.impactVelocity * (1 - (2 / 3) * mallet.hysteresisDamping * contact.impactVelocity);
    expect(rebound).toBeCloseTo(predicted, 6);
    const error = Math.abs(state[INTERACTION_FIELD.EXCITER_VELOCITY] / predicted - 1);
    errors.push(error);
    expect(error).toBeLessThan(0.1);
  }
  console.log(
    `Hertz rebound errors: ${errors.map(error => (100 * error).toFixed(2)).join(', ')}%; ` +
      `${renderedFrames} audio frames and per-impact frame-period-1 capture in ${renderMilliseconds.toFixed(2)} ms`
  );
});

test('times piano hammer travel, key dip and damper return from fixed score times', () => {
  const action: PerformanceAction = {
    time: 1.15,
    releaseTime: 1.42,
    partId: 'piano',
    noteIndex: 0,
    pitch: 60,
    event: {kind: 'hammer', time: 1.15, position: 0.125, velocity: 2, duration: 0.18}
  };
  const blow = 0.047;
  const plan = planPerformanceGestures([action], {
    elements: [{elementId: 'piano:60', contactPoint: [0.2, 0, 0.3]}],
    parts: {piano: {hammerBlowDistance: blow}}
  });
  const hammer = plan.trajectories.find(trajectory => trajectory.kind === 'hammer')!;
  const key = plan.trajectories.find(trajectory => trajectory.kind === 'key')!;
  const damper = plan.trajectories.find(trajectory => trajectory.kind === 'damper')!;
  const travel = (2 * blow) / action.event.velocity!;
  expect(key.startTime).toBeCloseTo(action.time - travel, 12);
  expect(readTrajectory(key, action.time).scalar).toBeCloseTo(0.01, 12);
  expect(readTrajectory(hammer, action.time - travel / 2).position[2]).toBeCloseTo(
    0.3 + 0.75 * blow,
    12
  );
  expectVector(readTrajectory(hammer, action.time).velocity, [0, 0, -2]);
  expect(damper.startTime).toBeCloseTo(action.time - travel * (1 - Math.sqrt(0.5)), 12);
  const lift = readTrajectory(damper, action.time).scalar;
  expect(lift).toBeGreaterThan(0);
  expect(readTrajectory(damper, action.releaseTime!).scalar).toBe(lift);
  expect(readTrajectory(damper, action.releaseTime! + 0.015).scalar).toBeCloseTo(lift / 2, 12);
  expect(readTrajectory(damper, action.releaseTime! + 0.04).scalar).toBe(0);
  expect(plan.actions[0].event.duration).toBe(action.releaseTime! - action.time);
});

test('alternates signed bow motion at boundaries and limits travel within the hair', () => {
  const element: GestureElement = {
    elementId: 'violin:60',
    contactPoint: [0.1, 0, 0],
    bridgePoint: [0.1, 0, 0],
    nutPoint: [0.1, 0.4, 0]
  };
  const plan = planPerformanceGestures(
    [0.031, 1.031, 1.531, 3.031].map((time, noteIndex) => ({
      time,
      noteIndex,
      partId: 'violin',
      pitch: 60,
      event: {
        kind: 'bow',
        time,
        position: 0.25,
        velocity: 0.5,
        duration: noteIndex === 0 ? 1 : 0.5,
        pressure: 0.8
      }
    })),
    {elements: [element], parts: {violin: {bowLength: 0.3}}}
  );
  const trajectory = plan.trajectories[0];
  expect(plan.actions.map(action => Math.sign(action.event.velocity!))).toEqual([1, -1, 1, 1]);
  expect(plan.actions[0].event.velocity).toBeCloseTo(0.3, 12);
  expect(plan.actions[0].event.pressure).toBe(0.8);
  expect(plan.warnings.some(warning => /action 0.*velocity/i.test(warning))).toBe(true);
  for (const contact of plan.contacts) {
    const start = readTrajectory(trajectory, contact.time);
    const after = readTrajectory(trajectory, contact.time + 0.001);
    expectVector(start.position, [0.1, 0.1, 0]);
    expect((after.scalar - start.scalar) / 0.001).toBeCloseTo(contact.impactVelocity, 10);
    expect(plan.actions[contact.actionIndex].event.velocity).toBe(contact.impactVelocity);
  }
  const beforeReverse = readTrajectory(trajectory, plan.contacts[1].time - 0.001);
  expect(beforeReverse.scalar).toBeLessThan(
    readTrajectory(trajectory, plan.contacts[1].time).scalar
  );
  expect(readTrajectory(trajectory, plan.contacts[3].time).scalar).toBe(0);
  for (const position of trajectory.scalar!) {
    expect(position).toBeGreaterThanOrEqual(0);
    expect(position).toBeLessThanOrEqual(0.3);
  }
});

test('loads the plucked string at the bridge-relative point and releases at the score onset', () => {
  const time = 0.30517;
  const action: PerformanceAction = {
    time,
    partId: 'harp',
    noteIndex: 0,
    pitch: 60,
    event: {kind: 'pluck', time, position: 0.75, force: 8}
  };
  const plan = planPerformanceGestures([action], {
    elements: [
      {
        elementId: 'harp:60',
        contactPoint: [0, 0, 0],
        bridgePoint: [0, 0, 0],
        nutPoint: [0, 0.6, 0],
        stringLength: 0.6,
        stringTension: 90
      }
    ]
  });
  const trajectory = plan.trajectories[0];
  const displacement = (8 * 0.6 * 0.75 * 0.25) / 90;
  expect(plan.contacts[0].time).toBe(time);
  expectVector(readTrajectory(trajectory, time - 0.04).position, [0, 0.15, 0]);
  expectVector(readTrajectory(trajectory, time).position, [0, 0.15, displacement]);
  expect(readTrajectory(trajectory, time + 0.01).position[2]).toBeGreaterThan(displacement);
  expect(plan.actions[0].event.force).toBe(8);
  expect(plan.actions[0].event.position).toBe(0.75);
  const voice = new WaveguideString(
    createStringPhysicalProperties({
      length: 0.6,
      tension: 90,
      diameter: 0.001,
      material: 'nylon'
    })
  );
  const layout = voice.enableInteractionState();
  const state = new Float32Array(layout.frameLength);
  voice.excite(plan.actions[0].event);
  voice.writeInteractionState(state, 0);
  expect(state[INTERACTION_FIELD.CONTACT_POSITION]).toBe(0.25);
  // The voice samples the triangular shape on its discrete travelling-wave rails.
  const relativeError = Math.abs(state[INTERACTION_FIELD.EXCITER_POSITION] / displacement - 1);
  expect(relativeError).toBeLessThan(0.01);
  console.log(`Waveguide pluck displacement error: ${(100 * relativeError).toFixed(2)}%`);
});

test('reports unreachable notes by input index without shifting or fabricating contacts', () => {
  const actions = [createStrike(0, 0.1, 60), createStrike(1, 0.101, 84), createStrike(2, 0.8, 72)];
  const plan = planPerformanceGestures(actions, {
    elements: MARIMBA,
    parts: {marimba: {exciterCount: 1}},
    resolveElementId: action => `marimba:${action.pitch}`
  });
  expect(plan.contacts.map(contact => contact.actionIndex)).toEqual([0, 2]);
  expect(plan.actions.map(action => action.time)).toEqual(actions.map(action => action.time));
  expect(plan.warnings).toHaveLength(1);
  expect(plan.warnings[0]).toMatch(/action 1.*reach/i);
});

test('plans and samples a thousand mallet notes in under 200 ms', () => {
  const actions = Array.from({length: 1000}, (_, index) =>
    createStrike(index, index * 0.117, 60 + 12 * (index % 3), 2)
  );
  const start = performance.now();
  const plan = planPerformanceGestures(actions, {elements: MARIMBA});
  const elapsed = performance.now() - start;
  console.log(`Planned 1000 mallet notes in ${elapsed.toFixed(2)} ms`);
  expect(plan.contacts).toHaveLength(1000);
  expect(elapsed).toBeLessThan(200);
});
