// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  addRoofStatisticsRecipe,
  getGPURoofStatisticsParameterValues
} from '../../../src/gpu-terrain/roof-statistics/index';
import {ROOF_HEIGHT_QUANTILE_WGSL} from '../../../src/gpu-terrain/roof-statistics/roof-statistics-quantiles';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeRoofStatisticsOnCPU,
  createGeographicRoofScene,
  createMidpointRoofScene,
  createOverflowingDifferenceScene,
  createOverlappingRoofScene,
  createRebasedMembershipScene,
  createRoofScene,
  createRoofWithoutGroundScene,
  FOOTPRINTS,
  GRID,
  HEIGHT_PROBABILITIES,
  packFootprints,
  SLOPE_CLASS_EDGES,
  SURFACE_NO_DATA,
  TERRAIN_NO_DATA
} from './roof-statistics-oracle';

function createFixture(
  device: Device,
  crossingCapacity: number,
  scene = createRoofScene(),
  options: {probabilities?: Float32Array; slopeEdges?: Float32Array} = {}
) {
  const graph = new GPUCommandGraph(device);
  const resources: Buffer[] = [];
  const count = scene.footprints.length;
  const parameters = getGPURoofStatisticsParameterValues(scene.grid);
  const footprints = packFootprints(scene.footprints, scene.grid);
  const probabilityValues = options.probabilities ?? HEIGHT_PROBABILITIES;
  const slopeEdges = options.slopeEdges ?? SLOPE_CLASS_EDGES;
  function input<Format extends 'float32' | 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device, data);
    resources.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format)};
  }
  function output<Format extends 'float32' | 'uint32'>(id: string, format: Format, length = count) {
    const buffer = createOutputBuffer(device, length);
    resources.push(buffer);
    return {
      view: importGraphBuffer(graph, id, buffer, format),
      read: () => (format === 'float32' ? readFloat32(buffer) : readUint32(buffer))
    };
  }

  try {
    const surfaceValidity = input('surface-validity', 'uint32', scene.surfaceValidity);
    const edges = input('slope-class-edges', 'float32', slopeEdges);
    const probabilities = input('height-probabilities', 'float32', probabilityValues);
    const rasterizationParameters = input(
      'rasterization-parameters',
      'float32',
      parameters.rasterization
    );
    const derivativeParameters = input('derivative-parameters', 'float32', parameters.derivatives);
    const heightMedian = output('height-median', 'float32');
    const heightCount = output('height-count', 'uint32');
    const heightValidity = output('height-validity', 'uint32');
    const quantiles = output('quantiles', 'float32', count * probabilityValues.length);
    const groundMedian = output('ground-median', 'float32');
    const groundCount = output('ground-count', 'uint32');
    const groundValidity = output('ground-validity', 'uint32');
    const classCounts = output('class-counts', 'uint32', count * (slopeEdges.length - 1));
    const slopeCount = output('slope-count', 'uint32');
    const slopeValidity = output('slope-validity', 'uint32');
    const candidateOverflow = output('crossing-overflow', 'uint32', 1);
    const invalidInput = output('invalid-input', 'uint32', 1);
    const complete = output('complete', 'uint32', 1);
    const unresolvedCount = output('unresolved', 'uint32', 1);

    const result = addRoofStatisticsRecipe(graph, {
      surfaceGrid: scene.grid,
      terrainGrid: scene.grid,
      surface: {
        id: 'surface',
        format: 'float32',
        storage: {kind: 'buffer', values: input('surface', 'float32', scene.surface).view},
        validity: surfaceValidity.view,
        scale: 2,
        noDataValue: SURFACE_NO_DATA
      },
      terrain: {
        id: 'terrain',
        format: 'float32',
        storage: {kind: 'buffer', values: input('terrain', 'float32', scene.terrain).view},
        validity: input('terrain-validity', 'uint32', scene.terrainValidity).view,
        offset: 100,
        noDataValue: TERRAIN_NO_DATA
      },
      footprints: {
        positions: input('positions', 'float32x2', footprints.positions).view,
        featureOffsets: input('feature-offsets', 'uint32', footprints.featureOffsets).view,
        polygonOffsets: input('polygon-offsets', 'uint32', footprints.polygonOffsets).view,
        ringOffsets: input('ring-offsets', 'uint32', footprints.ringOffsets).view,
        crossingCapacity
      },
      rasterizationParameters: rasterizationParameters.view,
      derivativeParameters: derivativeParameters.view,
      slopeClassEdges: edges.view,
      heightProbabilities: probabilities.view,
      output: {
        height: {
          median: heightMedian.view,
          validCount: heightCount.view,
          validity: heightValidity.view,
          quantiles: quantiles.view
        },
        ground: {
          median: groundMedian.view,
          validCount: groundCount.view,
          validity: groundValidity.view
        },
        slope: {
          classCounts: classCounts.view,
          validCount: slopeCount.view,
          validity: slopeValidity.view
        },
        status: {
          candidateOverflow: candidateOverflow.view,
          invalidInput: invalidInput.view,
          complete: complete.view,
          unresolvedCount: unresolvedCount.view
        }
      }
    });
    const compiled = graph.compile();
    return {
      scene,
      estimatedNodes: result.estimatedCommandNodeCount,
      scheduledNodes: compiled.preflight.nodes.length,
      surfaceValidity: surfaceValidity.buffer,
      edges: edges.buffer,
      probabilities: probabilities.buffer,
      rasterizationParameters: rasterizationParameters.buffer,
      derivativeParameters: derivativeParameters.buffer,
      async read() {
        submitGraph(device, compiled);
        return {
          heightMedian: await heightMedian.read(),
          heightCount: await heightCount.read(),
          heightValidity: await heightValidity.read(),
          quantiles: await quantiles.read(),
          groundMedian: await groundMedian.read(),
          groundCount: await groundCount.read(),
          groundValidity: await groundValidity.read(),
          classCounts: await classCounts.read(),
          slopeCount: await slopeCount.read(),
          slopeValidity: await slopeValidity.read(),
          candidateOverflow: (await candidateOverflow.read())[0],
          unresolvedCount: (await unresolvedCount.read())[0],
          invalidInput: (await invalidInput.read())[0],
          complete: (await complete.read())[0]
        };
      },
      destroy() {
        compiled.destroy();
        for (const resource of resources) resource.destroy();
      }
    };
  } catch (error) {
    for (const resource of resources) resource.destroy();
    throw error;
  }
}

function expectFloats(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) expect(actual[index]).toBeNaN();
    else expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(1e-5);
  }
}

function expectMatchesCPU(
  actual: Awaited<ReturnType<ReturnType<typeof createFixture>['read']>>,
  expected: ReturnType<typeof computeRoofStatisticsOnCPU>
) {
  const {rows} = expected;
  expectFloats(
    actual.heightMedian,
    rows.map(row => row.height.median)
  );
  expectFloats(
    actual.groundMedian,
    rows.map(row => row.ground.median)
  );
  expectFloats(
    actual.quantiles,
    rows.flatMap(row => row.quantiles)
  );
  expect(actual.heightCount).toEqual(rows.map(row => row.height.validCount));
  expect(actual.heightValidity).toEqual(rows.map(row => row.height.validity));
  expect(actual.groundCount).toEqual(rows.map(row => row.ground.validCount));
  expect(actual.groundValidity).toEqual(rows.map(row => row.ground.validity));
  expect(actual.slopeCount).toEqual(rows.map(row => row.slope.validCount));
  expect(actual.slopeValidity).toEqual(rows.map(row => row.slope.validity));
  expect(actual.classCounts).toEqual(rows.flatMap(row => row.slope.classCounts));
  expect(actual.candidateOverflow).toBe(0);
  expect(actual.unresolvedCount).toBe(0);
  expect(actual.invalidInput).toBe(expected.invalidInput);
  expect(actual.complete).toBe(expected.complete);
}

it('matches center-inclusion and linear percentiles with a courtyard and an all-invalid roof', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 64);
  try {
    expect(fixture.scheduledNodes).toBeLessThanOrEqual(fixture.estimatedNodes);
    expectMatchesCPU(await fixture.read(), computeRoofStatisticsOnCPU(fixture.scene));

    // Changing the zFactor moves the plane's pitch from 45° to atan(1/2) ≈ 26.565°.
    fixture.derivativeParameters.write(getGPURoofStatisticsParameterValues(GRID, 0.5).derivatives);
    expectMatchesCPU(
      await fixture.read(),
      computeRoofStatisticsOnCPU(fixture.scene, undefined, undefined, 0.5)
    );

    const badProbabilities = Float32Array.of(0, 0.25, 0.5, -1, 1);
    fixture.probabilities.write(badProbabilities);
    expectMatchesCPU(
      await fixture.read(),
      computeRoofStatisticsOnCPU(fixture.scene, undefined, badProbabilities, 0.5)
    );

    const badEdges = Float32Array.of(0, 30, 5, 90);
    fixture.probabilities.write(HEIGHT_PROBABILITIES);
    fixture.edges.write(badEdges);
    expectMatchesCPU(
      await fixture.read(),
      computeRoofStatisticsOnCPU(fixture.scene, badEdges, undefined, 0.5)
    );

    fixture.edges.write(SLOPE_CLASS_EDGES);
    const mismatchedSpacing = getGPURoofStatisticsParameterValues(GRID, 0.5).derivatives;
    mismatchedSpacing[0] = 4;
    fixture.derivativeParameters.write(mismatchedSpacing);
    const mismatched = await fixture.read();
    expect(mismatched.candidateOverflow).toBe(0);
    expect(mismatched.invalidInput).toBe(1);
    expect(mismatched.complete).toBe(0);
    expect(mismatched.slopeCount).toEqual([0, 0, 0]);
    expect(mismatched.slopeValidity).toEqual([0, 0, 0]);
    expect(mismatched.classCounts).toEqual(Array(9).fill(0));
    expect(mismatched.heightCount).toEqual([60, 0, 0]);
    expect(mismatched.groundCount).toEqual([62, 12, 0]);

    const zeroScale = getGPURoofStatisticsParameterValues(GRID).derivatives;
    zeroScale[2] = 0;
    fixture.derivativeParameters.write(zeroScale);
    const badScale = await fixture.read();
    expect(badScale.invalidInput).toBe(1);
    expect(badScale.complete).toBe(0);
    expect(badScale.slopeValidity).toEqual([0, 0, 0]);
    expect(badScale.slopeCount).toEqual([0, 0, 0]);
    expect(badScale.classCounts).toEqual(Array(9).fill(0));
    expect(badScale.heightMedian).toEqual([-4, NaN, NaN]);

    const shiftedPlacement = getGPURoofStatisticsParameterValues(GRID).rasterization;
    shiftedPlacement[0] += 2;
    fixture.derivativeParameters.write(getGPURoofStatisticsParameterValues(GRID).derivatives);
    fixture.rasterizationParameters.write(shiftedPlacement);
    const misplaced = await fixture.read();
    expect(misplaced.invalidInput).toBe(1);
    expect(misplaced.complete).toBe(0);
    expectNoSummaries(misplaced, FOOTPRINTS.length);

    const emptySurface = new Uint32Array(fixture.scene.surfaceValidity.length);
    fixture.surfaceValidity.write(emptySurface);
    fixture.rasterizationParameters.write(getGPURoofStatisticsParameterValues(GRID).rasterization);
    expectMatchesCPU(
      await fixture.read(),
      computeRoofStatisticsOnCPU({...fixture.scene, surfaceValidity: emptySurface})
    );
  } finally {
    fixture.destroy();
  }
});

function expectNoSummaries(
  actual: Awaited<ReturnType<ReturnType<typeof createFixture>['read']>>,
  rowCount: number
) {
  const empty = Array(rowCount).fill(0);
  expect(actual.heightCount).toEqual(empty);
  expect(actual.heightValidity).toEqual(empty);
  expect(actual.groundCount).toEqual(empty);
  expect(actual.groundValidity).toEqual(empty);
  expect(actual.slopeCount).toEqual(empty);
  expect(actual.slopeValidity).toEqual(empty);
  expect(actual.heightMedian).toEqual(Array(rowCount).fill(NaN));
  expect(actual.groundMedian).toEqual(Array(rowCount).fill(NaN));
  expect(actual.classCounts).toEqual(Array(rowCount * (SLOPE_CLASS_EDGES.length - 1)).fill(0));
  expect(actual.quantiles).toEqual(Array(rowCount * HEIGHT_PROBABILITIES.length).fill(NaN));
}

it('withholds duplicate-footprint results and reports one multiply claimed center', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createOverlappingRoofScene();
  const fixture = createFixture(device, 64, scene);
  try {
    // An independent, per-feature rasterstats calculation would yield height 12 in both rows.
    expect(
      computeRoofStatisticsOnCPU(scene).rows.map(row => [row.height.validCount, row.height.median])
    ).toEqual([
      [1, 12],
      [1, 12]
    ]);
    const actual = await fixture.read();
    expect(actual.candidateOverflow).toBe(0);
    expect(actual.invalidInput).toBe(0);
    expect(actual.unresolvedCount).toBe(1);
    expect(actual.complete).toBe(0);
    expectNoSummaries(actual, 2);
  } finally {
    fixture.destroy();
  }
});

it('classifies a row-only 45 degree DSM ramp on a nonsquare grid with no DTM returns', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createRoofWithoutGroundScene();
  const fixture = createFixture(device, 64, scene);
  try {
    const actual = await fixture.read();
    expectMatchesCPU(actual, computeRoofStatisticsOnCPU(scene));
    expect(actual.heightCount).toEqual([0]);
    expect(actual.slopeCount).toEqual([1]);
    expect(actual.classCounts).toEqual([0, 0, 1]);
  } finally {
    fixture.destroy();
  }
});

it('classifies an equatorial 3×3 WGS84 roof in the subdegree band with no explicit context', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createGeographicRoofScene();
  const slopeEdges = Float32Array.of(0, 1, 45, 90);
  const fixture = createFixture(device, 64, scene, {slopeEdges});
  try {
    const actual = await fixture.read();
    expectMatchesCPU(actual, computeRoofStatisticsOnCPU(scene, slopeEdges));
    // One metre per roughly 111.32 ground metres gives 0.515°, compared with 89.94° in degrees.
    expect(actual.slopeCount).toEqual([1]);
    expect(actual.classCounts).toEqual([1, 0, 0]);
    expect(actual.complete).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('keeps the close-edge center after rebasing its polygon and grid together', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createRebasedMembershipScene();
  const fixture = createFixture(device, 64, scene);
  try {
    const actual = await fixture.read();
    expectMatchesCPU(actual, computeRoofStatisticsOnCPU(scene));
    expect(actual.heightCount).toEqual([1]);
    expect(actual.heightMedian).toEqual([12]);
  } finally {
    fixture.destroy();
  }
});

it('publishes the exact raster median in the p50 column and excludes float32 overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const midpoint = createFixture(device, 64, createMidpointRoofScene(), {
    probabilities: Float32Array.of(0.5)
  });
  try {
    const actual = await midpoint.read();
    expect(actual.heightCount).toEqual([2]);
    expect(actual.heightMedian).toEqual([2 ** -14]);
    expect(actual.quantiles).toEqual([2 ** -14]);
  } finally {
    midpoint.destroy();
  }
  const scene = createOverflowingDifferenceScene();
  const overflowing = createFixture(device, 64, scene);
  try {
    const actual = await overflowing.read();
    expectMatchesCPU(actual, computeRoofStatisticsOnCPU(scene));
    expect(actual.heightCount).toEqual([0]);
    expect(actual.groundCount).toEqual([1]);
  } finally {
    overflowing.destroy();
  }
});

it('retains a quarter-step rank at the cell limit without a data-sized test allocation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffer = createOutputBuffer(device, 2);
  try {
    const result = importGraphBuffer(graph, 'rank-output', buffer, 'float32x2');
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'roof-dyadic-rank-fixture',
        operation: 'GPURoofStatisticsRecipe',
        invocationCount: 1,
        bindings: [{name: 'results', view: result, type: 'f32', access: 'read_write'}],
        declarations: ROOF_HEIGHT_QUANTILE_WGSL,
        body: `let rank = getRoofHeightQuantileRank(16777216u, 0.75);
  results[resultsOffset] = f32(rank.whole);
  results[resultsOffset + 1u] = 20.0 * getDyadicOrderStatisticFraction(rank);`
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readFloat32(buffer)).toEqual([12_582_911, 5]);
    } finally {
      compiled.destroy();
    }
  } finally {
    buffer.destroy();
  }
});

it('reports a crossing-budget failure and suppresses partial footprint summaries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 2);
  try {
    const actual = await fixture.read();
    const missingCounts = Array(FOOTPRINTS.length).fill(0xffffffff);
    const emptyValidity = Array(FOOTPRINTS.length).fill(0);
    expect(actual.candidateOverflow).toBe(1);
    expect(actual.invalidInput).toBe(0);
    expect(actual.complete).toBe(0);
    expect(actual.heightCount).toEqual(missingCounts);
    expect(actual.groundCount).toEqual(missingCounts);
    expect(actual.slopeCount).toEqual(missingCounts);
    expect(actual.classCounts).toEqual(Array(actual.classCounts.length).fill(0xffffffff));
    expect(actual.heightValidity).toEqual(emptyValidity);
    expect(actual.groundValidity).toEqual(emptyValidity);
    expect(actual.slopeValidity).toEqual(emptyValidity);
    expect(actual.heightMedian).toEqual(Array(FOOTPRINTS.length).fill(NaN));
    expect(actual.groundMedian).toEqual(Array(FOOTPRINTS.length).fill(NaN));
    expect(actual.quantiles).toEqual(
      Array(FOOTPRINTS.length * HEIGHT_PROBABILITIES.length).fill(NaN)
    );
  } finally {
    fixture.destroy();
  }
});
