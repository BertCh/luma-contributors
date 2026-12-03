// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUSkylineCameraPoseParameterValues,
  GPUSkylineCameraPose,
  polishSkylineCameraPose,
  type SkylineCameraPosePolishInput
} from '../../../src/gpu-terrain/skyline-camera-pose/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {SKYLINE_PARAMETER_SLOTS} from '../../../src/gpu-terrain/skyline-camera-pose/skyline-camera-pose-parameters';
import {
  createHorizonEndpointFixture,
  createInvertedSkylineFixture,
  createNarrowFieldOfViewFixture,
  createNorthSeamFixture,
  createOffAxisSkylineFixture,
  createRepeatingSkylineGridFixture,
  createSkylineFixture,
  createSteepSegmentFixture,
  scoreSkylineGridOnCPU
} from './skyline-camera-pose-oracle';

type GridInput = Omit<SkylineCameraPosePolishInput, 'yawCosts' | 'yawBestIds' | 'candidates'>;

function createSkylineGraph(
  device: Device,
  input: GridInput,
  maximumCandidates: number,
  capacity: number,
  packScoreViews = false
) {
  const {grid, skylineRows, horizonAngles, azimuthCount} = input;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const storage = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  const skyline = createInputBuffer(device, skylineRows);
  // Include a preceding observer-sized slice to exercise nonzero GPUPointHorizonProfile offsets.
  const horizonData = new Float32Array(2 * horizonAngles.length).fill(-90);
  horizonData.set(horizonAngles, horizonAngles.length);
  const horizon = createInputBuffer(device, horizonData);
  buffers.push(skyline, horizon);
  const settings = new GPUParameterBuffer(device, {
    id: 'camera-settings',
    format: 'float32',
    length: input.parameters.length,
    values: input.parameters
  });
  const horizonView = importGraphBuffer(graph, 'horizon-profile', horizon, 'float32');
  const cellCount = grid.yawCount * grid.pitchCount * grid.rollCount * grid.fieldOfViewCount;
  const scoreStorage = storage(
    'grid-scores',
    'float32',
    cellCount + (packScoreViews ? grid.yawCount : 0)
  );
  const scores = graph.createDataView(scoreStorage.view.buffer, {
    format: 'float32',
    length: cellCount
  });
  const yawStorage = packScoreViews ? undefined : storage('yaw-costs', 'float32', grid.yawCount);
  const yawCosts =
    yawStorage?.view ??
    graph.createDataView(scoreStorage.view.buffer, {
      format: 'float32',
      length: grid.yawCount,
      byteOffset: cellCount * Float32Array.BYTES_PER_ELEMENT
    });
  const yawBestIds = storage('yaw-best-ids', 'uint32', grid.yawCount);
  const ids = storage('candidate-ids', 'uint32', capacity);
  const count = storage('candidate-count', 'uint32', 1);
  const requiredCount = storage('required-candidate-count', 'uint32', 1);
  const overflow = storage('candidate-capacity-overflow', 'uint32', 1);
  graph.add(
    new GPUSkylineCameraPose({
      device,
      grid,
      azimuthCount,
      maximumCandidates,
      skylineRows: importGraphBuffer(graph, 'photo-skyline', skyline, 'float32'),
      horizonAngles: graph.createDataView(horizonView.buffer, {
        format: 'float32',
        length: horizonAngles.length,
        byteOffset: horizonAngles.length * 4
      }),
      parameters: settings.importToGraph(graph),
      output: {
        scores,
        yawCosts,
        yawBestIds: yawBestIds.view,
        candidates: {
          ids: ids.view,
          status: {count: count.view, requiredCount: requiredCount.view, overflow: overflow.view}
        }
      }
    })
  );
  const compiled = graph.compile();
  return {
    settings,
    horizon,
    async run() {
      submitGraph(device, compiled, undefined);
      const [scoreRows, yawRows, yawIds, idsRows, [liveCount], [required], [dropped]] =
        await Promise.all([
          readFloat32(scoreStorage.buffer),
          yawStorage && readFloat32(yawStorage.buffer),
          readUint32(yawBestIds.buffer),
          readUint32(ids.buffer),
          readUint32(count.buffer),
          readUint32(requiredCount.buffer),
          readUint32(overflow.buffer)
        ]);
      return {
        scores: Float32Array.from(scoreRows.slice(0, cellCount)),
        yawCosts: Float32Array.from(yawRows ?? scoreRows.slice(cellCount)),
        yawBestIds: Uint32Array.from(yawIds),
        candidates: {ids: Uint32Array.from(idsRows), count: liveCount, overflow: dropped},
        requiredCount: required
      };
    },
    destroy() {
      compiled.destroy();
      settings.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectCosts(actual: Float32Array, expected: Float32Array, tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (const [index, cost] of expected.entries()) {
    if (Number.isNaN(cost)) {
      expect(Number.isNaN(actual[index]), `missing cost at ${index}`).toBe(true);
    } else {
      expect(Number.isFinite(actual[index]), `finite cost at ${index}`).toBe(true);
      expect(Math.abs(actual[index] - cost), `cost at ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

it('matches every cell of a four-axis grid and seeds a pose recovery through an occlusion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSkylineFixture();
  const maximumCandidates = 4;
  const oracle = scoreSkylineGridOnCPU(fixture, maximumCandidates);
  const run = createSkylineGraph(device, fixture, maximumCandidates, maximumCandidates);
  try {
    const result = await run.run();
    // The fixed float32 tree and GPU trigonometry are compared to serial float64 row errors in pixels.
    expectCosts(result.scores, oracle.scores, 0.005);
    expectCosts(result.yawCosts, oracle.yawCosts, 0.005);
    expect(result.candidates.count).toBe(maximumCandidates);
    expect(result.requiredCount).toBe(maximumCandidates);
    expect(result.candidates.overflow).toBe(0);
    const rankedGPU = Array.from(result.scores, (cost, index) => ({cost, index}))
      .filter(({cost}) => Number.isFinite(cost))
      .sort((first, second) => first.cost - second.cost || first.index - second.index);
    expect(Array.from(result.candidates.ids.slice(0, result.candidates.count))).toEqual(
      rankedGPU.slice(0, maximumCandidates).map(({index}) => index)
    );
    const refined = polishSkylineCameraPose({...fixture, ...result, maximumIterations: 96});
    expect(refined.pose).not.toBeNull();
    for (const key of ['yaw', 'pitch', 'roll', 'horizontalFieldOfView'] as const) {
      expect(Math.abs(refined.pose![key] - fixture.truth[key]), key).toBeLessThan(0.2);
    }
    expect(refined.confidence.inlierFraction).toBeGreaterThan(0.8);
    expect(refined.confidence.covariance?.every(Number.isFinite)).toBe(true);
  } finally {
    run.destroy();
  }
});

it('ranks exact ties across north, reports capacity loss, and clears status on invalid replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {yawCount: 3, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const camera = {
    yaw: {start: 0, step: 8},
    pitch: {start: 0, step: 0},
    roll: {start: 0, step: 0},
    horizontalFieldOfView: {start: 22, step: 0},
    imageHeight: 20,
    minimumOverlap: 1,
    firstAzimuthIndex: 23
  };
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, camera, 24);
  // A wrapped window with endpoints at -15 and +15. Only the first yaw has full coverage.
  const input = {
    grid,
    parameters,
    skylineRows: new Float32Array(9).fill(10),
    azimuthCount: 24,
    horizonAngles: new Float32Array(3)
  };
  const run = createSkylineGraph(device, input, 3, 1);
  try {
    const partial = await run.run();
    const oracle = scoreSkylineGridOnCPU(input, 3);
    expectCosts(partial.scores, oracle.scores, 1e-5);
    expectCosts(partial.yawCosts, oracle.yawCosts, 1e-5);
    expect(partial.candidates).toEqual({ids: Uint32Array.of(0), count: 1, overflow: 0});
    expect(partial.requiredCount).toBe(1);

    const allowPartial = getGPUSkylineCameraPoseParameterValues(
      grid,
      {
        ...camera,
        minimumOverlap: 0.55
      },
      input.azimuthCount
    );
    run.settings.write(allowPartial);
    const withPenalty = await run.run();
    expectCosts(
      withPenalty.scores,
      scoreSkylineGridOnCPU({...input, parameters: allowPartial}, 3).scores,
      1e-5
    );
    expect(withPenalty.scores[1]).toBeGreaterThan(0);
    expect(withPenalty.scores[1]).toBeLessThan(2);

    const narrowView = getGPUSkylineCameraPoseParameterValues(
      grid,
      {
        ...camera,
        horizontalFieldOfView: {start: 10, step: 0},
        yaw: {start: 0, step: 4}
      },
      input.azimuthCount
    );
    run.settings.write(narrowView);
    const ties = await run.run();
    expectCosts(ties.scores, Float32Array.of(0, 0, 0), 1e-5);
    expect(ties.requiredCount).toBe(3);
    expect(ties.yawBestIds).toEqual(Uint32Array.of(0, 1, 2));
    expect(ties.candidates).toEqual({ids: Uint32Array.of(0), count: 1, overflow: 1});

    const badSettings = narrowView.slice();
    badSettings[SKYLINE_PARAMETER_SLOTS.truncation] = NaN;
    run.settings.write(badSettings);
    const invalidSettings = await run.run();
    expect(Array.from(invalidSettings.scores).every(Number.isNaN)).toBe(true);
    expect(Array.from(invalidSettings.yawCosts).every(Number.isNaN)).toBe(true);
    expect(invalidSettings.candidates.count).toBe(0);
    expect(invalidSettings.yawBestIds).toEqual(new Uint32Array(3).fill(0xffffffff));
    expect(invalidSettings.requiredCount).toBe(0);
    expect(invalidSettings.candidates.overflow).toBe(0);

    run.settings.write(narrowView);
    run.horizon.write(Float32Array.of(-90, NaN, -90), input.horizonAngles.length * 4);
    const invalidHorizon = await run.run();
    expect(Array.from(invalidHorizon.scores).every(Number.isNaN)).toBe(true);
    expect(invalidHorizon.candidates.count).toBe(0);
    expect(invalidHorizon.requiredCount).toBe(0);
    expect(invalidHorizon.candidates.overflow).toBe(0);
  } finally {
    run.destroy();
  }
});

it('ranks the wide true pose ahead of the artificially small angular errors at narrow FOV', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createNarrowFieldOfViewFixture();
  const oracle = scoreSkylineGridOnCPU(fixture, 1);
  const run = createSkylineGraph(device, fixture, 1, 1);
  try {
    const result = await run.run();
    expectCosts(result.scores, oracle.scores, 0.005);
    expect(result.candidates).toEqual({ids: Uint32Array.of(2), count: 1, overflow: 0});
    expect(Math.abs(result.scores[2] - 0.8)).toBeLessThan(0.01);
    expect(result.scores[1]).toBeGreaterThan(4);
  } finally {
    run.destroy();
  }
});

it('retains the sub-bin row error on either representation of north at 2^24 azimuth bins', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const zero = createNorthSeamFixture(0);
  const fullTurn = createNorthSeamFixture(180);
  const run = createSkylineGraph(device, zero, 1, 1);
  try {
    const first = await run.run();
    run.settings.write(fullTurn.parameters);
    const second = await run.run();
    for (const [result, validYaw] of [
      [first, 0],
      [second, 1]
    ] as const) {
      expect(result.candidates).toEqual({ids: Uint32Array.of(validYaw), count: 1, overflow: 0});
      expect(result.scores[1 - validYaw]).toBeNaN();
      // Pixel residuals are large at this focal length. Allow under 0.03% float32 trig error.
      expect(
        Math.abs(result.scores[validYaw] - zero.expectedCost) / zero.expectedCost
      ).toBeLessThan(0.0003);
    }
    expect(first.scores[0]).toBe(second.scores[1]);
  } finally {
    run.destroy();
  }
});

it('keeps the forward-projected north pose ahead of a steep, distant southern skyline', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createSteepSegmentFixture();
  expect(
    input.wrongRows.every((row, column) => Math.abs(row - input.skylineRows[column]) > 4)
  ).toBe(true);
  const run = createSkylineGraph(device, input, 1, 1);
  try {
    const result = await run.run();
    expect(result.candidates.ids).toEqual(Uint32Array.of(0));
    expect(result.scores[0]).toBeCloseTo(0.8, 3);
    expect(result.scores[1]).toBe(4);
  } finally {
    run.destroy();
  }
});

it('ranks the falling sky boundary ahead of the inverted copy', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const run = createSkylineGraph(device, createInvertedSkylineFixture(), 1, 1);
  try {
    const result = await run.run();
    expect(result.candidates.ids).toEqual(Uint32Array.of(3));
    expect(result.scores[0]).toBeNaN();
    expect(result.scores[3]).toBeLessThan(0.001);
  } finally {
    run.destroy();
  }
});

it('retains the local interpolation phase of wide-field off-axis rays at 2^24 bins', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const run = createSkylineGraph(device, createOffAxisSkylineFixture(), 1, 1);
  try {
    const result = await run.run();
    expect(result.candidates.count).toBe(1);
    expect(result.scores[0]).toBeLessThan(0.02);
  } finally {
    run.destroy();
  }
});

it('accepts exact cropped and nodata endpoints and replays a shifted window on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createHorizonEndpointFixture(7, 1, 1, 5);
  for (const horizonAngles of [input.horizonAngles, Float32Array.of(0, 0, -90)]) {
    const run = createSkylineGraph(device, {...input, horizonAngles}, 1, 1);
    try {
      const first = await run.run();
      expect(first.scores[0]).toBe(0);
      expect(first.candidates.count).toBe(1);
      // Shift the observed DEM slice from [-45°, 0°] to [0°, 45°].
      const shifted = input.parameters.slice();
      shifted[SKYLINE_PARAMETER_SLOTS.firstAzimuthIndex] = 0;
      run.settings.write(shifted);
      run.horizon.write(new Float32Array(horizonAngles.length).fill(1), horizonAngles.length * 4);
      expect((await run.run()).candidates.count).toBe(0);
      // Shift camera yaw by the same bin. The new slice is one degree higher.
      shifted[SKYLINE_PARAMETER_SLOTS.yawStart] = 45;
      run.settings.write(shifted);
      const recovered = await run.run();
      expect(recovered.candidates.count).toBe(1);
      expect(recovered.scores[0]).toBeGreaterThan(0.1);
      shifted[SKYLINE_PARAMETER_SLOTS.firstAzimuthIndex] = input.azimuthCount;
      run.settings.write(shifted);
      expect((await run.run()).candidates.count).toBe(0);
    } finally {
      run.destroy();
    }
  }
});

it('rejects five of six matches when the float32 overlap product rounds down to five', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const overlap = 0.8333333730697632;
  expect(5 / 6).toBeLessThan(overlap);
  expect(Math.fround(6 * overlap)).toBe(5);
  const input = createHorizonEndpointFixture(7, overlap, 0, 6);
  const run = createSkylineGraph(device, input, 1, 1);
  try {
    const rejected = await run.run();
    expect(rejected.scores[0]).toBeNaN();
    expect(rejected.requiredCount).toBe(0);
    const relaxed = input.parameters.slice();
    relaxed[SKYLINE_PARAMETER_SLOTS.minimumOverlap] = Math.fround(5 / 6);
    run.settings.write(relaxed);
    expect((await run.run()).candidates.count).toBe(1);
  } finally {
    run.destroy();
  }
});

it('publishes stable per-yaw winning IDs for modes outside the ranked shortlist', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createRepeatingSkylineGridFixture();
  const {grid} = input;
  const run = createSkylineGraph(device, input, 2, 2);
  try {
    const result = await run.run();
    expect(Array.from(result.candidates.ids, index => index % grid.yawCount)).toEqual([0, 0]);
    for (let yaw = 0; yaw < grid.yawCount; yaw++) {
      const ids = [yaw, yaw + grid.yawCount, yaw + 2 * grid.yawCount]
        .filter(index => Number.isFinite(result.scores[index]))
        .sort((first, second) => result.scores[first] - result.scores[second] || first - second);
      expect(result.yawBestIds[yaw]).toBe(ids[0] ?? 0xffffffff);
    }
    const polished = polishSkylineCameraPose({...input, ...result});
    expect(polished.confidence.modeRatio).toBeCloseTo(1, 5);
    expect(polished.confidence.score).toBeLessThan(1e-5);
  } finally {
    run.destroy();
  }
});

it('publishes scores and yaw costs into disjoint words of the same buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createHorizonEndpointFixture(7, 0.5, 0, 6);
  const run = createSkylineGraph(device, input, 1, 1, true);
  try {
    const result = await run.run();
    expect(result.candidates.count).toBe(1);
    expect(result.scores[0]).toBeCloseTo(4 / 6, 6);
    expect(result.yawCosts).toEqual(result.scores);
  } finally {
    run.destroy();
  }
});
