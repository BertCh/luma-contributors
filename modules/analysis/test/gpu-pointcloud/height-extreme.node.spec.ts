// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {getPointCloudHeightSupportText} from '../../../../website/src/gpu/runs/entries/dataframe-pointcloud-records/_lib/pointcloud-display';
import {
  GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT,
  GPUPointCloudHeight,
  type GPUPointCloudHeightProps
} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-height';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';
import {
  computeHeightReference,
  HEIGHT_GRID,
  HEIGHT_PRECISION_LIMIT_CASES,
  IDW_SETTINGS,
  MAXIMUM_FLOAT32,
  NEAR_FIRST_CENTER
} from './height-extreme-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

it('labels a precision-limited height in the live readout', () => {
  expect(getPointCloudHeightSupportText(GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT)).toBe(
    'height precision limit'
  );
  expect(getPointCloudHeightSupportText(0xffffffff)).toBe('unknown height status');
});

function createHeightFixture() {
  const graph = new GPUCommandGraph(device);
  const props = {
    grid: HEIGHT_GRID,
    positions: createTransientView(graph, 'positions', 'float32x3', 1),
    terrain: createTransientView(graph, 'terrain', 'float32', 4),
    coverage: createTransientView(graph, 'coverage', 'uint32', 4),
    output: {
      heights: createTransientView(graph, 'heights', 'float32', 1),
      status: createTransientView(graph, 'status', 'uint32', 1)
    }
  } satisfies GPUPointCloudHeightProps;
  return {graph, props};
}

it('keeps constructor checks for finite IDW settings and the support budget', () => {
  const {props} = createHeightFixture();
  for (const radius of [-1, 1e-30, 1e20]) {
    expect(
      () => new GPUPointCloudHeight({...props, interpolation: {...IDW_SETTINGS, radius}})
    ).toThrow(
      /^gpu-pointcloud-height interpolation\.radius must be positive with a finite nonzero float32 square$/
    );
  }
  expect(
    () => new GPUPointCloudHeight({...props, interpolation: {...IDW_SETTINGS, radius: 65}})
  ).toThrow(/^gpu-pointcloud-height interpolation\.radius in cells must be at most 64$/);
  for (const power of [0, 1e-50, 9]) {
    expect(
      () => new GPUPointCloudHeight({...props, interpolation: {...IDW_SETTINGS, power}})
    ).toThrow(
      /^gpu-pointcloud-height interpolation\.power must be positive in float32 and at most GPU_POINT_CLOUD_MAXIMUM_IDW_POWER \(8\)$/
    );
  }
  expect(
    () => new GPUPointCloudHeight({...props, interpolation: {...IDW_SETTINGS, minimumSupport: 0}})
  ).toThrow(
    /^gpu-pointcloud-height interpolation\.minimumSupport must be an integer in \[1, 4294967295\]$/
  );
});

it.each([
  {interpolation: undefined, accumulator: undefined},
  {interpolation: {method: 'bilinear'}, accumulator: 'elevation'},
  {interpolation: IDW_SETTINGS, accumulator: 'meanElevation'}
] as const)('uses one scaled accumulation per interpolated query ($accumulator)', ({
  interpolation,
  accumulator
}) => {
  const {graph, props} = createHeightFixture();
  const contributor = new GPUPointCloudHeight({...props, interpolation});
  const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
  const source = sources.configurations.map(kernel => kernel.source).join('\n');
  expect(source).toContain('let height=position.z-elevation;');
  if (accumulator) {
    expect(source).toContain('word - 0x00800000u');
    expect(source).toContain(`${accumulator} = halveTerrainElevation(${accumulator});`);
    expect(source).toContain('elevation=restoreTerrainElevation(elevation,');
    expect(source).toContain('writeStatus(index, 4u); return;');
  } else {
    expect(source).toContain('elevation = readTerrain(cellIndex);');
    expect(source).not.toContain('halveTerrainElevation');
  }
});

it.each(HEIGHT_PRECISION_LIMIT_CASES)('pins the mathematical result when $name', ({
  interpolation,
  elevations,
  coverage,
  queries,
  referenceHeightWords
}) => {
  const terrain = Float32Array.from(elevations);
  const coverageWords = Uint32Array.from(coverage);
  const results = queries.map(position =>
    computeHeightReference(position, terrain, coverageWords, interpolation)
  );
  expect(results.map(result => result.status)).toEqual(queries.map(() => 0));
  const heights = Float32Array.from(results, result => result.height);
  expect([...new Uint32Array(heights.buffer)]).toEqual(referenceHeightWords);
});

it('derives the exact endpoint for the near-centre IDW overflow case', () => {
  const distanceSquared = (NEAR_FIRST_CENTER[1] - 0.5) ** 2;
  // The next tap is one cell east. Its squared distance and the combined relative weight both
  // round to 1 at this offset. Adding its contribution to MAX crosses the float32 overflow midpoint.
  expect(Math.fround(1 + distanceSquared)).toBe(1);
  expect(Math.fround(MAXIMUM_FLOAT32 + distanceSquared * MAXIMUM_FLOAT32)).toBe(Infinity);

  const terrain = new Float32Array(4).fill(MAXIMUM_FLOAT32);
  const coverage = Uint32Array.of(2, 2, 2, 2);
  for (const interpolation of [{method: 'bilinear'}, IDW_SETTINGS] as const) {
    expect(computeHeightReference(NEAR_FIRST_CENTER, terrain, coverage, interpolation)).toEqual({
      height: -MAXIMUM_FLOAT32,
      status: 0
    });
    expect(
      computeHeightReference([0.5, 0.5, -MAXIMUM_FLOAT32], terrain, coverage, interpolation)
    ).toEqual({height: 0, status: 3});
  }
});

it('derives cancellation, an unequal weighted result, and support boundaries on the 2×2 grid', () => {
  const terrain = Float32Array.of(
    MAXIMUM_FLOAT32 / 4,
    MAXIMUM_FLOAT32,
    -MAXIMUM_FLOAT32,
    -MAXIMUM_FLOAT32 / 4
  );
  const coverage = Uint32Array.of(2, 2, 2, 2);
  for (const interpolation of [{method: 'bilinear'}, IDW_SETTINGS] as const) {
    expect(computeHeightReference([1, 1, 0], terrain, coverage, interpolation)).toEqual({
      height: 0,
      status: 0
    });
  }
  // At (3/4, 1), the left and right column means are -3M/8 and +3M/8.
  // Bilinear column weights are 3/4 and 1/4; IDW squared distances are 5/16 and 13/16.
  expect(computeHeightReference([0.75, 1, 0], terrain, coverage, {method: 'bilinear'})).toEqual({
    height: Math.fround((3 * MAXIMUM_FLOAT32) / 16),
    status: 0
  });
  expect(computeHeightReference([0.75, 1, 0], terrain, coverage, IDW_SETTINGS)).toEqual({
    height: Math.fround(MAXIMUM_FLOAT32 / 6),
    status: 0
  });

  terrain[2] = NaN;
  coverage[1] = 1;
  expect(computeHeightReference([1, 1, 0], terrain, coverage, {method: 'bilinear'})).toEqual({
    height: 0,
    status: 2
  });
  expect(computeHeightReference([1, 1, 0], terrain, coverage, IDW_SETTINGS)).toEqual({
    height: 0,
    status: 0
  });
  coverage[3] = 1;
  expect(computeHeightReference([1, 1, 0], terrain, coverage, IDW_SETTINGS)).toEqual({
    height: 0,
    status: 2
  });
  expect(computeHeightReference([0.5, 0.5, 0], terrain, coverage, IDW_SETTINGS)).toEqual({
    height: -MAXIMUM_FLOAT32 / 4,
    status: 0
  });
});
