// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUPerceptionBoxRecordAdapter,
  getGPUPerceptionBoxRecordParameterValues
} from '../../../src/pointcloud-analysis/perception-metrics-adapters/index';
import {
  GPU_OBJECT_BOX_RECORD_LAYOUT as RECORD,
  GPU_OBJECT_BOX_STATUS as STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {MAXIMUM_PERCEPTION_METRIC_INSTANCES} from '../../../src/raster-analysis/perception-metrics/index';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

type Triplet = readonly [number, number, number];
const SCORING_FRAME = {
  origin: [2, -3, 5],
  up: [1, 0, 0],
  horizontalX: [0, 0, 1]
} as const;
const TILTED_UP = [0.267261266708374, 0.534522533416748, 0.8017837405204773] as const;

function putBox(
  words: Uint32Array,
  row: number,
  options: {
    center?: Triplet;
    size?: Triplet;
    yaw?: number;
    up?: Triplet;
    score?: number;
    status?: number;
  } = {}
) {
  const {
    center = [5, 7, 11],
    size = [4, 2, 1],
    yaw = Math.PI / 6,
    up = SCORING_FRAME.up,
    score = 1,
    status = STATUS.ok
  } = options;
  const start = row * RECORD.strideWords;
  const floats = new Float32Array(words.buffer);
  floats.set(center, start + RECORD.center);
  floats.set(size, start + RECORD.size);
  floats.set(up, start + RECORD.up);
  floats[start + RECORD.yaw] = yaw;
  floats[start + RECORD.confidence] = score;
  words[start + RECORD.status] = status;
}

it('converts ordered v1 dimensions and seeded signed yaws and rejects out-of-range yaw', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const count = MAXIMUM_PERCEPTION_METRIC_INSTANCES;
  const records = new Uint32Array(count * RECORD.strideWords);
  for (let row = 0; row < count; row++) putBox(records, row, {status: STATUS.tooFewPoints});
  putBox(records, 0);
  const expected = [{center: [6, -10, 3], size: [4, 1, 2], yaw: Math.PI / 6, score: 1}];
  let seed = 0x23d791ab;
  const next = (limit: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 16) % limit;
  };
  for (let row = 1; row <= 24; row++) {
    const center = [next(61) / 8, -next(43) / 4, next(13) / 2] as const;
    const size = [4 + next(7) / 4, 2 + next(3) / 4, 1 + next(3) / 8] as const;
    const yaw = (next(49) - 24) / 32;
    const score = (next(15) + 1) / 16;
    putBox(records, row, {center, size, yaw, score, status: STATUS.partial});
    // With scoring +Z = source +X and scoring +X = source +Z, scoring +Y = source -Y.
    expected.push({
      center: [center[2] - 5, -center[1] - 3, center[0] - 2],
      size: [size[0], size[2], size[1]],
      yaw,
      score
    });
  }
  for (const [index, yaw] of [2, Math.PI / 2, -2, NaN, Infinity].entries()) {
    putBox(records, 25 + index, {yaw});
  }
  putBox(records, 30, {center: [Infinity, 0, 4]});
  putBox(records, 31, {size: [4, 0, 1]});
  putBox(records, count - 1);
  const boxes = fixture.view('uint32', records);
  const parameters = fixture.view(
    'float32',
    getGPUPerceptionBoxRecordParameterValues(SCORING_FRAME)
  );
  const centers = fixture.view('float32', new Float32Array(count * 4).fill(-99));
  const sizes = fixture.view('float32x3', new Float32Array(count * 3).fill(-99));
  const confidence = fixture.view('float32', new Float32Array(count).fill(-99));
  const validity = fixture.view('uint32', new Uint32Array(count).fill(0xdeadbeef));
  const convertedCenters = fixture.graph.createDataView(centers.view.buffer, {
    format: 'float32x4',
    length: count
  });
  try {
    fixture.graph.add(
      new GPUPerceptionBoxRecordAdapter({
        boxes: boxes.view,
        parameters: parameters.view,
        output: {
          centerYaw: convertedCenters,
          size: sizes.view,
          confidence: confidence.view,
          validity: validity.view
        }
      })
    );
    await fixture.run();
    const [actualCenters, actualSizes, scores, valid] = await Promise.all([
      readFloats(centers.buffer),
      readFloats(sizes.buffer),
      readFloats(confidence.buffer),
      readIntegers(validity.buffer)
    ]);
    for (let row = 0; row < count; row++) {
      const target = row === count - 1 ? expected[0] : expected[row];
      expect(valid[row]).toBe(Number(Boolean(target)));
      if (target) {
        expect(actualCenters.slice(4 * row, 4 * row + 3)).toEqual(target.center);
        expect(actualSizes.slice(3 * row, 3 * row + 3)).toEqual(target.size);
        expect(scores[row]).toBe(target.score);
        // Unit axes are exact. Allow 16 float32 rounding units in radians for trig, atan2 and encoding.
        expect(Math.abs(actualCenters[4 * row + 3] - target.yaw)).toBeLessThanOrEqual(
          16 * 2 ** -24
        );
      } else {
        expect(actualCenters.slice(4 * row, 4 * row + 4)).toEqual([NaN, NaN, NaN, NaN]);
        expect(actualSizes.slice(3 * row, 3 * row + 3)).toEqual([NaN, NaN, NaN]);
        expect(scores[row]).toBeNaN();
      }
    }
    putBox(records, 25, {yaw: -0.375});
    boxes.buffer.write(records);
    await fixture.run();
    expect((await readIntegers(validity.buffer))[25]).toBe(1);
    expect((await readFloats(confidence.buffer))[25]).toBe(1);

    // Reuse the same pipeline across gravity changes, including exact equality at zero tolerance.
    putBox(records, 0, {up: TILTED_UP});
    boxes.buffer.write(records);
    for (const [up, gravityTolerance, expectedValidity] of [
      [TILTED_UP, 0, 1],
      [TILTED_UP, 1e-8, 1],
      [TILTED_UP, 1e-4, 1],
      [[-TILTED_UP[0], -TILTED_UP[1], -TILTED_UP[2]], 0, 0],
      [TILTED_UP, 0, 1]
    ] as const) {
      parameters.buffer.write(
        getGPUPerceptionBoxRecordParameterValues({
          up,
          horizontalX: [1, 0, 0],
          gravityTolerance
        })
      );
      await fixture.run();
      expect((await readIntegers(validity.buffer))[0]).toBe(expectedValidity);
      expect((await readFloats(confidence.buffer))[0]).toBe(expectedValidity ? 1 : NaN);
    }
  } finally {
    fixture.destroy();
  }
});
