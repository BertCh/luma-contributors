// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUPointCloudHeightParameterValues,
  GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT,
  GPUPointCloudHeight,
  type GPUPointCloudHeightProps
} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-height';
import {getGPUPointCloudGridParameterValues} from '../../src/pointcloud-analysis/operations/pointcloud-grid-parameters';
import {makeSpatialFixture, readIntegers} from '../spatial-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  computeHeightReference,
  HEIGHT_COVERAGE_BIT,
  HEIGHT_GRID,
  HEIGHT_PRECISION_LIMIT_CASES,
  IDW_SETTINGS,
  MAXIMUM_FLOAT32,
  MINIMUM_ODD_NORMAL,
  NEAR_FIRST_CENTER
} from './height-extreme-reference';
import {addLegacyHeightNodes} from './height-legacy-wgsl';

const QUERIES = [
  [1, 1, 0],
  NEAR_FIRST_CENTER,
  [0.5, 0.5, 0],
  [0.5, 0.5, -MAXIMUM_FLOAT32],
  [0.5, 0.5, MAXIMUM_FLOAT32],
  [2, 1, 0],
  [0.5, 0.5, NaN],
  [0.25, 0.25, 0],
  [0.75, 1, 0],
  // Adjacent dyadic fractions near one quarter expose rounded bilinear products at the endpoint.
  [0.75, 0.75 + 2 ** -24, 0],
  [1, 0.5, 5]
] as const;

const SCENES = [
  {name: 'positive endpoint', elevations: new Float32Array(4).fill(MAXIMUM_FLOAT32), exact: true},
  {name: 'negative endpoint', elevations: new Float32Array(4).fill(-MAXIMUM_FLOAT32), exact: true},
  {
    name: 'an overflowing IDW prefix followed by opposite-signed support',
    elevations: [MAXIMUM_FLOAT32, MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32],
    exactBilinearMidpoint: true,
    precisionLimitAtNearFirstCenter: true,
    exact: false
  },
  {
    name: 'opposite signs after a late scale change',
    elevations: [MAXIMUM_FLOAT32 / 4, MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32 / 4],
    precisionLimitAtNearFirstCenter: true,
    exact: false
  },
  {
    name: 'wrong coverage bit and nonfinite terrain',
    elevations: [MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, NaN, MAXIMUM_FLOAT32],
    coverage: [2, 1, 2, 2],
    exact: true
  },
  {
    name: 'one supported tap',
    elevations: [MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, NaN, MAXIMUM_FLOAT32],
    coverage: [2, 1, 2, 1],
    exact: true
  },
  {
    name: 'replay at ordinary magnitude',
    elevations: [2, 6, 9, 9],
    coverage: [2, 2, 0, 0],
    exact: false
  },
  {
    name: 'normal elevation with an odd significand',
    elevations: [MINIMUM_ODD_NORMAL, 0, 0, 0],
    coverage: [2, 0, 0, 0],
    exact: true
  }
];

const SAMPLING_CASES = [
  {name: 'cell', interpolation: undefined, runtime: false},
  {name: 'bilinear', interpolation: {method: 'bilinear'}, runtime: false},
  {
    name: 'bilinear with packed grid and coverage',
    interpolation: {method: 'bilinear'},
    runtime: true
  },
  {name: 'IDW', interpolation: IDW_SETTINGS, runtime: false},
  {name: 'IDW with packed grid and settings', interpolation: IDW_SETTINGS, runtime: true}
] as const;

function getRuntimeHeightViews(
  fixture: ReturnType<typeof makeSpatialFixture>,
  interpolation: GPUPointCloudHeightProps['interpolation'],
  runtime: boolean
) {
  if (!runtime) return {};
  return {
    gridParameters: fixture.view('float32', getGPUPointCloudGridParameterValues(HEIGHT_GRID)).view,
    parameters: fixture.view(
      'uint32',
      getGPUPointCloudHeightParameterValues(
        {coverageBit: HEIGHT_COVERAGE_BIT, interpolation},
        HEIGHT_GRID
      )
    ).view
  };
}

it.each(SAMPLING_CASES)('samples extreme 2×2 terrain using $name', async ({interpolation, runtime}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = fixture.view('float32x3', new Float32Array(QUERIES.flat()));
    const terrain = fixture.view('float32', new Float32Array(4));
    const coverage = fixture.view('uint32', new Uint32Array(4));
    const heights = fixture.view('float32', new Float32Array(QUERIES.length).fill(NaN));
    const status = fixture.view('uint32', new Uint32Array(QUERIES.length).fill(0xffffffff));
    fixture.graph.add(
      new GPUPointCloudHeight({
        positions: positions.view,
        terrain: terrain.view,
        coverage: coverage.view,
        coverageBit: HEIGHT_COVERAGE_BIT,
        grid: HEIGHT_GRID,
        interpolation,
        ...getRuntimeHeightViews(fixture, interpolation, runtime),
        output: {heights: heights.view, status: status.view}
      })
    );

    for (const scene of SCENES) {
      const elevations = Float32Array.from(scene.elevations);
      const coverageWords = Uint32Array.from(scene.coverage ?? [2, 2, 2, 2]);
      terrain.buffer.write(elevations);
      coverage.buffer.write(coverageWords);
      await fixture.run();

      const expected = QUERIES.map(position => {
        if (
          position === NEAR_FIRST_CENTER &&
          interpolation?.method === 'idw' &&
          scene.precisionLimitAtNearFirstCenter
        ) {
          return {height: 0, status: GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT};
        }
        return computeHeightReference(position, elevations, coverageWords, interpolation);
      });
      const expectedWords = new Uint32Array(
        Float32Array.from(expected, result => result.height).buffer
      );
      const actualWords = Uint32Array.from(await readIntegers(heights.buffer));
      const actualHeights = new Float32Array(actualWords.buffer);
      expect(await readIntegers(status.buffer), scene.name).toEqual(
        expected.map(result => result.status)
      );
      const magnitude = Math.max(...elevations.filter(Number.isFinite).map(Math.abs));
      // For varying terrain, normalize error by the input magnitude so cancellation near zero
      // still uses a float32-scale tolerance. The exact-centre and ordinary two-tap results use words.
      expected.forEach((result, index) => {
        const label = `${scene.name}, query ${index}`;
        const exactCenter = QUERIES[index][0] === 0.5 && QUERIES[index][1] === 0.5;
        const cancellingBilinearMidpoint =
          scene.exactBilinearMidpoint && interpolation?.method === 'bilinear' && index === 0;
        const ordinaryTwoTap =
          scene.name === 'replay at ordinary magnitude' && index === QUERIES.length - 1;
        if (
          scene.exact ||
          !interpolation ||
          result.status !== 0 ||
          exactCenter ||
          cancellingBilinearMidpoint ||
          ordinaryTwoTap
        ) {
          expect(actualWords[index], label).toBe(expectedWords[index]);
        } else {
          expect(Number.isFinite(actualHeights[index]), label).toBe(true);
          expect(Math.abs(actualHeights[index] - result.height), label).toBeLessThanOrEqual(
            16 * 2 ** -23 * magnitude
          );
        }
      });
    }
  } finally {
    fixture.destroy();
  }
});

const EXACT_REVIEW_CASES = [
  ...HEIGHT_PRECISION_LIMIT_CASES.map(example => ({
    ...example,
    status: GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT,
    heightWords: example.queries.map(() => 0)
  })),
  {
    name: 'an interpolated height two ULPs from the endpoint',
    interpolation: IDW_SETTINGS,
    elevations: new Float32Array(4).fill(MAXIMUM_FLOAT32 - 2 ** 105),
    coverage: [2, 2, 2, 2] as const,
    queries: [[1, 1, MAXIMUM_FLOAT32]] as const,
    status: 0,
    heightWords: [0x74000000]
  }
];

const EXACT_REVIEW_RUNS = EXACT_REVIEW_CASES.flatMap(example =>
  [false, true].map(runtime => ({...example, runtime}))
);

it.each(EXACT_REVIEW_RUNS)(
  'publishes exact height and status words for $name (runtime settings $runtime)',
  async ({interpolation, elevations, coverage, queries, status, heightWords, runtime}) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeSpatialFixture(device);
    try {
      const heights = fixture.view('float32', new Float32Array(queries.length).fill(NaN));
      const statusWords = fixture.view('uint32', new Uint32Array(queries.length).fill(0xffffffff));
      fixture.graph.add(
        new GPUPointCloudHeight({
          positions: fixture.view('float32x3', new Float32Array(queries.flat())).view,
          terrain: fixture.view('float32', Float32Array.from(elevations)).view,
          coverage: fixture.view('uint32', Uint32Array.from(coverage)).view,
          coverageBit: HEIGHT_COVERAGE_BIT,
          grid: HEIGHT_GRID,
          interpolation,
          ...getRuntimeHeightViews(fixture, interpolation, runtime),
          output: {heights: heights.view, status: statusWords.view}
        })
      );
      await fixture.run();
      expect(await readIntegers(statusWords.buffer)).toEqual(queries.map(() => status));
      expect(await readIntegers(heights.buffer)).toEqual(heightWords);
    } finally {
      fixture.destroy();
    }
  }
);

it.each(SAMPLING_CASES)('matches the pre-change $name words on ordinary replay', async ({
  interpolation,
  runtime
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const queries = [...QUERIES, [0.8125, 1.09375, -2]];
    const positions = fixture.view('float32x3', new Float32Array(queries.flat()));
    const terrain = fixture.view('float32', new Float32Array(4));
    const coverage = fixture.view('uint32', new Uint32Array(4));
    const heights = fixture.view('float32', new Float32Array(queries.length).fill(NaN));
    const status = fixture.view('uint32', new Uint32Array(queries.length).fill(0xffffffff));
    const legacyHeights = fixture.view('float32', new Float32Array(queries.length));
    const legacyStatus = fixture.view('uint32', new Uint32Array(queries.length));
    const inputs = {
      positions: positions.view,
      terrain: terrain.view,
      coverage: coverage.view,
      ...getRuntimeHeightViews(fixture, interpolation, runtime)
    };
    fixture.graph.add(
      new GPUPointCloudHeight({
        ...inputs,
        coverageBit: HEIGHT_COVERAGE_BIT,
        grid: HEIGHT_GRID,
        interpolation,
        output: {heights: heights.view, status: status.view}
      })
    );
    addLegacyHeightNodes(
      fixture.graph,
      inputs,
      {heights: legacyHeights.view, status: legacyStatus.view},
      interpolation?.method
    );

    for (const {elevations, coverageWords} of [
      {elevations: [1, 10, -3, 0.125], coverageWords: [2, 2, 2, 2]},
      {elevations: [2, 6, 9, 9], coverageWords: [2, 2, 0, 0]}
    ]) {
      terrain.buffer.write(Float32Array.from(elevations));
      coverage.buffer.write(Uint32Array.from(coverageWords));
      await fixture.run();
      expect(await readIntegers(heights.buffer)).toEqual(await readIntegers(legacyHeights.buffer));
      expect(await readIntegers(status.buffer)).toEqual(await readIntegers(legacyStatus.buffer));
    }
  } finally {
    fixture.destroy();
  }
});
