// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {Vector3Tuple} from '../../src/modal-analysis/modal-model';
import {computeImpulseResponse} from '../../src/room-acoustics/image-source-method';
import {getMixingTime} from '../../src/room-acoustics/reverberation-time';
import type {RoomGeometry, SurfaceMaterial} from '../../src/room-acoustics/room-types';
import {
  computeEarlyReflections,
  computeSourceEarlyResponses,
  renderEarlyImpulseResponse,
  renderSharedLateTail
} from '../../src/room-acoustics/source-early-reflections';

const MATERIAL: SurfaceMaterial = {name: 'Panel', absorption: [0.12, 0.17, 0.2, 0.25, 0.3, 0.35]};
const ROOM: RoomGeometry = {
  kind: 'shoebox',
  width: 10,
  depth: 8,
  height: 4,
  surfaces: {
    left: MATERIAL,
    right: MATERIAL,
    front: MATERIAL,
    back: MATERIAL,
    floor: {...MATERIAL, absorption: [0.2, 0.3, 0.5, 0.6, 0.7, 0.9]},
    ceiling: MATERIAL
  }
};
const SPEED = 343;
const SAMPLE_RATE = 48000;
const LISTENER: Vector3Tuple = [6, 4, 1.2];
const SOURCES = [
  {sourceId: 'bar', position: [4, 3, 1.1]},
  {sourceId: 'bell', position: [1.3, 5.7, 2.6]}
] as const;

function getDirection(start: Vector3Tuple, end: Vector3Tuple): Vector3Tuple {
  const distance = Math.hypot(end[0] - start[0], end[1] - start[1], end[2] - start[2]);
  return [
    (end[0] - start[0]) / distance,
    (end[1] - start[1]) / distance,
    (end[2] - start[2]) / distance
  ];
}

test('computes distinct direct and mirrored floor paths for each source', () => {
  const responses = computeSourceEarlyResponses({
    room: ROOM,
    sources: SOURCES,
    listenerPosition: LISTENER,
    sampleRate: SAMPLE_RATE
  });
  const directDelays: number[] = [];
  const floorDelays: number[] = [];
  for (const [index, response] of responses.entries()) {
    const {sourceId, position} = SOURCES[index];
    expect(response.sourceId).toBe(sourceId);
    const direct = response.reflections[0];
    const floor = response.reflections.filter(
      path => path.order === 1 && path.surfaces[0] === 'floor'
    )[0];
    const [width, depth, height] = position;
    const floorDistance = Math.hypot(
      width - LISTENER[0],
      depth - LISTENER[1],
      -height - LISTENER[2]
    );
    const directDistance = Math.hypot(
      width - LISTENER[0],
      depth - LISTENER[1],
      height - LISTENER[2]
    );
    expect(direct.order).toBe(0);
    expect(Math.abs(direct.delay - directDistance / SPEED)).toBeLessThan(1e-9);
    expect(Math.abs(floor.delay - floorDistance / SPEED)).toBeLessThan(1e-9);
    const expectedDirection = getDirection(LISTENER, [width, depth, -height]);
    for (const axis of [0, 1, 2] as const) {
      expect(Math.abs(floor.arrivalDirection[axis] - expectedDirection[axis])).toBeLessThan(1e-12);
    }
    directDelays.push(direct.delay);
    floorDelays.push(floor.delay);
  }
  expect(directDelays[0]).not.toBe(directDelays[1]);
  expect(floorDelays[0]).not.toBe(floorDelays[1]);
});

test('folds all wall crossings in order and preserves specular directions, lengths and energy', () => {
  const sourcePosition = SOURCES[0].position;
  const reflections = computeEarlyReflections({
    room: ROOM,
    sourcePosition,
    listenerPosition: LISTENER,
    maximumDelay: 0.1
  });
  const planes = {
    left: [0, 0],
    right: [0, ROOM.width],
    front: [1, 0],
    back: [1, ROOM.depth],
    floor: [2, 0],
    ceiling: [2, ROOM.height]
  } as const;
  expect(reflections.some(path => path.order === 3)).toBe(true);
  expect(reflections.some(path => path.surfaces.join(',') === 'left,right,left')).toBe(true);
  for (const [index, path] of reflections.entries()) {
    if (index > 0) expect(path.delay).toBeGreaterThanOrEqual(reflections[index - 1].delay);
    expect(path.pathPoints).toHaveLength(path.order + 2);
    expect(path.pathPoints[0]).toEqual(sourcePosition);
    expect(path.pathPoints.at(-1)).toEqual(LISTENER);
    expect(path.surfaces).toHaveLength(path.order);
    let totalLength = 0;
    for (let point = 1; point < path.pathPoints.length; point++) {
      const previous = path.pathPoints[point - 1];
      const current = path.pathPoints[point];
      totalLength += Math.hypot(
        current[0] - previous[0],
        current[1] - previous[1],
        current[2] - previous[2]
      );
    }
    expect(Math.abs(totalLength - path.distance)).toBeLessThan(1e-9);
    const emission = getDirection(sourcePosition, path.pathPoints[1]);
    const arrival = getDirection(LISTENER, path.pathPoints[path.order]);
    for (const axis of [0, 1, 2] as const) {
      expect(Math.abs(path.emissionDirection[axis] - emission[axis])).toBeLessThan(1e-12);
      expect(Math.abs(path.arrivalDirection[axis] - arrival[axis])).toBeLessThan(1e-12);
    }
    for (const [hit, surface] of path.surfaces.entries()) {
      const [normalAxis, plane] = planes[surface];
      const point = path.pathPoints[hit + 1];
      expect(Math.abs(point[normalAxis] - plane)).toBeLessThan(1e-9);
      const incoming = getDirection(path.pathPoints[hit], point);
      const outgoing = getDirection(point, path.pathPoints[hit + 2]);
      for (const axis of [0, 1, 2] as const) {
        expect(
          Math.abs(outgoing[axis] - (axis === normalAxis ? -incoming[axis] : incoming[axis]))
        ).toBeLessThan(1e-12);
      }
    }
    for (const [band, gain] of path.bandGains.entries()) {
      const retainedEnergy = path.surfaces.reduce(
        (energy, surface) => energy * (1 - ROOM.surfaces[surface].absorption[band]),
        1
      );
      expect(Math.abs((gain * path.distance) ** 2 - retainedEnergy)).toBeLessThan(1e-12);
    }
  }
});

test('applies air loss and the reflection delay cutoff independently of direct-path inclusion', () => {
  const options = {room: ROOM, sourcePosition: SOURCES[0].position, listenerPosition: LISTENER};
  const dry = computeEarlyReflections(options);
  expect(dry.every(path => path.delay <= getMixingTime(ROOM))).toBe(true);
  const air = computeEarlyReflections({
    ...options,
    maximumDelay: 0.012,
    includeDirect: false,
    airAbsorption: true
  });
  expect(air.map(path => path.surfaces)).toEqual([['floor']]);
  const floor = dry.filter(path => path.order === 1 && path.surfaces[0] === 'floor')[0];
  // ISO 9613-1 reference attenuation in the 4 kHz band is 29.666 dB/km for the default atmosphere.
  const ratio = 10 ** ((-29.666 * floor.distance) / 20000);
  // 29.666 rounds the independent ISO calculation. The 2 ppm tolerance
  // covers that rounding and rejects using energy attenuation for pressure.
  expect(Math.abs(air[0].bandGains[5] / floor.bandGains[5] - ratio)).toBeLessThan(2e-6);
});

test('centres the direct pulse at the fractional arrival for mono and both stereo receivers', () => {
  const sourcePosition = SOURCES[0].position;
  const reflections = computeEarlyReflections({
    room: ROOM,
    sourcePosition,
    listenerPosition: LISTENER,
    maximumReflectionOrder: 0
  });
  const earSpacing = 0.175;
  const listenerAzimuth = Math.PI / 2;
  const mono = renderEarlyImpulseResponse(reflections, {sampleRate: SAMPLE_RATE});
  const stereo = renderEarlyImpulseResponse(reflections, {
    sampleRate: SAMPLE_RATE,
    channelCount: 2,
    earSpacing,
    listenerAzimuth
  });
  for (const [index, channel] of [...mono, ...stereo].entries()) {
    const receiverDepth = LISTENER[1] + [0, -earSpacing / 2, earSpacing / 2][index];
    const distance = Math.hypot(
      sourcePosition[0] - LISTENER[0],
      sourcePosition[1] - receiverDepth,
      sourcePosition[2] - LISTENER[2]
    );
    const expected = (distance * SAMPLE_RATE) / SPEED;
    const peak = channel.reduce(
      (best, pressure, sample) => (pressure > channel[best] ? sample : best),
      0
    );
    expect(peak).toBe(Math.round(expected));
    const first = Math.floor(expected);
    const centroid = first + channel[first + 1] / (channel[first] + channel[first + 1]);
    expect(Math.abs(centroid - expected)).toBeLessThan(1e-6);
  }
});

test('plumbs the band-filtered specular response through the equal-power fade', () => {
  const sourcePosition = SOURCES[0].position;
  const options = {
    room: ROOM,
    sourcePosition,
    listenerPosition: LISTENER,
    sampleRate: SAMPLE_RATE,
    duration: 0.1,
    maximumReflectionOrder: 1,
    airAbsorption: true,
    channelCount: 2,
    listenerAzimuth: 0.4
  } as const;
  const [source] = computeSourceEarlyResponses({
    ...options,
    sources: [{sourceId: 'bar', position: sourcePosition}]
  });
  const specular = computeImpulseResponse({...options, lateReverberation: false});
  for (const [channelIndex, channel] of source.impulseResponse.entries()) {
    const legacy = specular.channels[channelIndex];
    for (let sample = 0; sample < channel.length; sample++) {
      const elapsed = (sample / SAMPLE_RATE - specular.mixingTime) / 0.02;
      const weight = elapsed <= 0 ? 1 : Math.cos((Math.PI * elapsed) / 2);
      // All first-order paths fit inside the transition. Differences are float32 rounding.
      expect(Math.abs(channel[sample] - weight * legacy[sample])).toBeLessThan(3e-8);
    }
  }
});

function getWindowEnergy(channel: Float32Array, start: number, end: number): number {
  let energy = 0;
  for (let sample = start; sample < end; sample++) energy += channel[sample] ** 2;
  return energy;
}

test('places the source-dependent direct arrivals before the shared hall tail', () => {
  const room: RoomGeometry = {...ROOM, width: 30, depth: 24, height: 12};
  const listenerPosition: Vector3Tuple = [18, 12, 3.6];
  const sources = [
    {sourceId: 'bar', position: [12, 9, 3.3]},
    {sourceId: 'bell', position: [3.9, 17.1, 7.8]}
  ] as const;
  const options = {
    room,
    listenerPosition,
    sampleRate: SAMPLE_RATE,
    duration: 0.25,
    maximumReflectionOrder: 12,
    airAbsorption: false
  };
  const [tail] = renderSharedLateTail(options);
  const mixingTime = Math.sqrt(30 * 24 * 12) / 1000;
  const mixingSample = Math.ceil(mixingTime * SAMPLE_RATE);
  expect(tail.subarray(0, mixingSample).every(pressure => pressure === 0)).toBe(true);
  for (const [index, response] of computeSourceEarlyResponses({...options, sources}).entries()) {
    const [early] = response.impulseResponse;
    const distance = Math.hypot(
      ...listenerPosition.map((position, axis) => position - sources[index].position[axis])
    );
    const arrival = Math.floor((distance / SPEED) * SAMPLE_RATE);
    expect(early.length).toBe(Math.ceil((mixingTime + 0.02) * SAMPLE_RATE));
    expect(arrival + 1).toBeLessThan(mixingSample);
    // Only the direct path reaches this two-sample window. Fractional delay
    // preserves its 1/r area to Float32 accuracy.
    expect(early[arrival] + early[arrival + 1]).toBeCloseTo(1 / distance, 6);
  }
});

test('uses room-only tail power and the Eyring slope after the fade', () => {
  const absorption = 0.2;
  const material = {
    name: 'Uniform surface',
    absorption: [absorption, absorption, absorption, absorption, absorption, absorption]
  } as const;
  const room = {
    ...ROOM,
    surfaces: {
      left: material,
      right: material,
      front: material,
      back: material,
      floor: material,
      ceiling: material
    }
  };
  const options = {room, listenerPosition: LISTENER, sampleRate: SAMPLE_RATE, duration: 0.45};
  const [tail] = renderSharedLateTail(options);
  const [sameTail] = renderSharedLateTail({...options, listenerPosition: [2, 3, 2]});
  expect(sameTail).toEqual(tail);
  const energy = getWindowEnergy(tail, 0.05 * SAMPLE_RATE, 0.2 * SAMPLE_RATE);
  const laterEnergy = getWindowEnergy(tail, 0.25 * SAMPLE_RATE, 0.4 * SAMPLE_RATE);
  const volume = room.width * room.depth * room.height;
  const area = 2 * (room.width * room.depth + room.width * room.height + room.depth * room.height);
  const eyringTime = (24 * Math.LN10 * volume) / (SPEED * area * -Math.log1p(-absorption));
  const expectedDecibels = (-60 * 0.2) / eyringTime;
  expect(Math.abs(10 * Math.log10(laterEnergy / energy) - expectedDecibels)).toBeLessThan(0.5);
});
