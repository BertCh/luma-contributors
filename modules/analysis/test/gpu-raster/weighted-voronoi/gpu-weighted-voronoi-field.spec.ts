// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUWeightedVoronoiFieldParameterValues,
  GPUWeightedVoronoiField,
  GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH,
  type GPUWeightedVoronoiFieldMode
} from '../../../src/raster-analysis/weighted-voronoi/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeWeightedVoronoiOnCPU,
  DISCONNECTED_SEEDS,
  SHEARED_GRID,
  TIED_SEEDS,
  type WeightedVoronoiScene
} from './weighted-voronoi-oracle';

type ExpectedFrame = {
  allocation: number[];
  distances: number[];
  validity: number[];
  cellCount: number[];
};

async function expectGraphMatchesOracle(
  scenes: readonly [WeightedVoronoiScene, ...WeightedVoronoiScene[]],
  mode: GPUWeightedVoronoiFieldMode,
  expectedFrames?: readonly ExpectedFrame[]
) {
  const initial = scenes[0];
  const {grid, metric} = initial;
  const cellCount = grid.width * grid.height;
  const seedCount = initial.weights.length;
  const maskValues = (scene: WeightedVoronoiScene) =>
    scene.mask ?? new Uint32Array(cellCount).fill(1);
  const parameterValues = ({grid, localOrigin}: WeightedVoronoiScene) =>
    getGPUWeightedVoronoiFieldParameterValues({localOrigin, mode}, grid);
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const resources: {destroy(): void}[] = [];
  const track = <Resource extends {destroy(): void}>(resource: Resource) => {
    resources.push(resource);
    return resource;
  };
  const makeOutput = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    rows: number
  ) => {
    const buffer = track(createOutputBuffer(device, rows));
    const view = importGraphBuffer(graph, name, buffer, format, rows);
    return {buffer, view};
  };

  try {
    const positions = track(createInputBuffer(device, initial.positions));
    const weights = track(createInputBuffer(device, initial.weights));
    const parameters = track(
      new GPUParameterBuffer(device, {
        id: 'parameters',
        format: 'float32',
        length: GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH,
        values: parameterValues(initial)
      })
    );
    const mask = scenes.some(scene => scene.mask)
      ? track(createInputBuffer(device, maskValues(initial)))
      : undefined;
    const allocation = makeOutput('allocation', 'uint32', cellCount);
    const distances = makeOutput('distances', 'float32', cellCount);
    const validity = makeOutput('validity', 'uint32', cellCount);
    const allocatedCellCount = makeOutput('cell-count', 'uint32', seedCount);
    const approximation = makeOutput('approximation', 'uint32', 1);
    graph.add(
      new GPUWeightedVoronoiField({
        grid,
        metric,
        mode,
        seedPositions: importGraphBuffer(graph, 'positions', positions, 'float32x2', seedCount),
        seedWeights: importGraphBuffer(graph, 'weights', weights, 'float32', seedCount),
        parameters: parameters.importToGraph(graph),
        mask: mask && importGraphBuffer(graph, 'mask', mask, 'uint32', cellCount),
        output: {
          allocation: allocation.view,
          distances: distances.view,
          validity: validity.view,
          cellCount: allocatedCellCount.view,
          status: {approximation: approximation.view}
        }
      })
    );

    const compiled = graph.compile();
    try {
      for (const [frame, scene] of scenes.entries()) {
        if (frame !== 0) {
          positions.write(scene.positions);
          weights.write(scene.weights);
          parameters.write(parameterValues(scene));
          mask?.write(maskValues(scene));
        }
        approximation.buffer.write(Uint32Array.of(99));
        submitGraph(device, compiled);
        const expected = expectedFrames?.[frame] ?? computeWeightedVoronoiOnCPU(scene);
        const [actualAllocation, actualDistances, actualValidity, actualCounts, actualStatus] =
          await Promise.all([
            readUint32(allocation.buffer),
            readFloat32(distances.buffer),
            readUint32(validity.buffer),
            readUint32(allocatedCellCount.buffer),
            readUint32(approximation.buffer)
          ]);
        expect(actualAllocation).toEqual(Array.from(expected.allocation));
        expect(actualValidity).toEqual(Array.from(expected.validity));
        expect(actualCounts).toEqual(Array.from(expected.cellCount));
        expect(actualStatus).toEqual([mode === 'jump-flood' ? 1 : 0]);
        expected.distances.forEach((score, cell) => {
          const label = `frame ${frame}, cell ${cell}`;
          const actual = actualDistances[cell];
          if (Number.isNaN(score)) {
            expect(actual, label).toBeNaN();
          } else if (!Number.isFinite(score)) {
            expect(actual, label).toBe(score);
          } else {
            expect(Number.isFinite(actual), label).toBe(true);
            // Hand-derived cases use a relative tolerance even below one, so zero cannot pass
            // for tiny nonzero scores. General oracle comparisons also allow absolute error.
            const referenceScale = expectedFrames ? Math.abs(score) : Math.max(1, Math.abs(score));
            expect(Math.abs(actual - score), label).toBeLessThanOrEqual(2e-5 * referenceScale);
          }
        });
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const resource of resources) resource.destroy();
  }
}

it.each([
  ['ordinary allocation and exact ties', TIED_SEEDS],
  ['disconnected multiplicative regions over partial tiles', DISCONNECTED_SEEDS],
  ['power on a sheared north-up grid with outside seeds and masked cells', SHEARED_GRID]
] as const)('matches global brute force for %s', async (_label, scene) => {
  await expectGraphMatchesOracle([scene], 'exact');
});

it('keeps winners and ties beyond the first 64 seed rows on multiple tiles', async () => {
  const grid = {...TIED_SEEDS.grid, width: 19, height: 13};
  const positions = new Float32Array(2 * 72);
  const weights = new Float32Array(72).fill(-10000);
  for (let seed = 0; seed < weights.length; seed++) {
    positions[seed * 2] = ((seed * 13) % 23) - 2;
    positions[seed * 2 + 1] = ((seed * 17) % 17) - 1;
  }
  positions.set([0, 0, 0, 0, 18, 12], 2 * 65);
  weights.set([0, 0, 0], 65);
  const scene: WeightedVoronoiScene = {grid, positions, weights, metric: 'power'};
  expect(computeWeightedVoronoiOnCPU(scene).allocation[0]).toBe(65);
  await expectGraphMatchesOracle([scene], 'exact');
});

it('recomputes exact scores, masks and counts on replay, including when all seeds become unusable', async () => {
  const moved: WeightedVoronoiScene = {
    ...TIED_SEEDS,
    grid: {...TIED_SEEDS.grid, affine: [1, 0, 3, 0, 1, 0]},
    positions: Float32Array.of(0, 0, 7, 0),
    weights: Float32Array.of(0, 2),
    mask: Uint32Array.of(1, 0, 1, 0, 3)
  };
  await expectGraphMatchesOracle(
    [TIED_SEEDS, moved, {...moved, weights: Float32Array.of(NaN, Infinity)}, TIED_SEEDS],
    'exact'
  );
});

it('labels jump flooding as approximate and clears old anchors and counts on replay', async () => {
  const collision: WeightedVoronoiScene = {
    ...TIED_SEEDS,
    positions: Float32Array.of(-1, 1, -1, -1, 4, 0),
    weights: Float32Array.of(1, 1, 1),
    // Even though the left anchor is masked, its seed can still be assigned past the mask.
    mask: Uint32Array.of(0, 7, 1, 1, 1)
  };
  const empty = {...collision, weights: Float32Array.of(NaN, NaN, NaN)};
  await expectGraphMatchesOracle([collision, empty, collision], 'jump-flood');
});

it('publishes jump-flood anchor selection on a 1×1 raster with no halving passes', async () => {
  await expectGraphMatchesOracle(
    [
      {
        ...TIED_SEEDS,
        grid: {...TIED_SEEDS.grid, width: 1},
        positions: Float32Array.of(-1, 0, 2, 0),
        weights: Float32Array.of(0, 6),
        metric: 'power'
      }
    ],
    'jump-flood'
  );
});

it.each([
  'additive',
  'multiplicative'
] as const)('preserves the tiny normal %s distance when the squares would underflow', async metric => {
  const weights = metric === 'additive' ? Float32Array.of(0, 0) : Float32Array.of(1, 1);
  await expectGraphMatchesOracle(
    [
      {
        ...TIED_SEEDS,
        grid: {...TIED_SEEDS.grid, width: 1},
        positions: Float32Array.of(2 ** -80, 0, 2 ** -81, 0),
        weights,
        metric
      }
    ],
    'exact',
    [{allocation: [1], distances: [2 ** -81], validity: [1], cellCount: [0, 1]}]
  );
});

it('keeps the coincident multiplicative winner when both weights are doubled', async () => {
  const scene: WeightedVoronoiScene = {
    ...TIED_SEEDS,
    grid: {...TIED_SEEDS.grid, width: 1},
    positions: Float32Array.of(0, 0, 1, 0),
    weights: Float32Array.of(2 ** -33, 1),
    metric: 'multiplicative'
  };
  const expected = {allocation: [0], distances: [0], validity: [1], cellCount: [1, 0]};
  await expectGraphMatchesOracle(
    [
      scene,
      {...scene, weights: Float32Array.of(2 ** -32, 2)},
      {...scene, weights: Float32Array.of(2 ** -149, 1)}
    ],
    'exact',
    [expected, expected, expected]
  );
});

it.each([
  'exact',
  'jump-flood'
] as const)('orders and publishes %s multiplicative ratios across float32 exponent limits', async mode => {
  const scene: WeightedVoronoiScene = {
    ...TIED_SEEDS,
    grid: {...TIED_SEEDS.grid, width: 1},
    positions: Float32Array.of(2, 0, 1, 0),
    weights: Float32Array.of(2 ** -149, 2 ** -149),
    metric: 'multiplicative'
  };
  await expectGraphMatchesOracle(
    [
      scene,
      {
        ...scene,
        positions: Float32Array.of(2 ** -80, 0, 2 ** -81, 0),
        weights: Float32Array.of(2 ** 100, 2 ** 100)
      },
      {
        ...scene,
        positions: Float32Array.of(2 ** -79, 0, 2 ** -80, 0),
        weights: Float32Array.of(2 ** 69, 2 ** 69)
      },
      {
        ...scene,
        positions: Float32Array.of(2 ** -148, 0, 2 ** -149, 0)
      }
    ],
    mode,
    [
      {allocation: [1], distances: [Infinity], validity: [1], cellCount: [0, 1]},
      {allocation: [1], distances: [0], validity: [1], cellCount: [0, 1]},
      {allocation: [1], distances: [2 ** -149], validity: [1], cellCount: [0, 1]},
      {allocation: [1], distances: [1], validity: [1], cellCount: [0, 1]}
    ]
  );
});

it('recovers a power score of one from rounded squared sums and rounded products', async () => {
  const scene: WeightedVoronoiScene = {
    ...TIED_SEEDS,
    grid: {...TIED_SEEDS.grid, width: 1},
    positions: Float32Array.of(8192, 1),
    weights: Float32Array.of(2 ** 26),
    metric: 'power'
  };
  const expected = {allocation: [0], distances: [1], validity: [1], cellCount: [1]};
  await expectGraphMatchesOracle(
    [
      scene,
      {...scene, positions: Float32Array.of(8193, 0), weights: Float32Array.of(2 ** 26 + 2 ** 14)}
    ],
    'exact',
    [expected, expected]
  );
});

it.each([
  'exact',
  'jump-flood'
] as const)('keeps the %s power winner when a coordinate difference rounds before squaring', async mode => {
  await expectGraphMatchesOracle(
    [
      {
        ...TIED_SEEDS,
        grid: {...TIED_SEEDS.grid, width: 1, affine: [1, 0, 1, 0, 1, 0]},
        positions: Float32Array.of(1, 0, 2 ** 25, 0),
        weights: Float32Array.of(1, 2 ** 50),
        metric: 'power'
      }
    ],
    mode,
    [{allocation: [1], distances: [Math.fround(-67_108_863)], validity: [1], cellCount: [0, 1]}]
  );
});

it.each([
  'exact',
  'jump-flood'
] as const)('orders and publishes %s additive scores when the norm rounds to the weight', async mode => {
  const scene: WeightedVoronoiScene = {
    ...TIED_SEEDS,
    grid: {...TIED_SEEDS.grid, width: 1},
    positions: Float32Array.of(8192, 1, 0, 0),
    weights: Float32Array.of(8192, -(2 ** -15))
  };
  await expectGraphMatchesOracle(
    [
      scene,
      {...scene, weights: Float32Array.of(8192, -(2 ** -13))},
      {
        ...scene,
        positions: Float32Array.of(1, 8193, 0, 0),
        weights: Float32Array.of(8193, -(2 ** -13))
      }
    ],
    mode,
    [
      {allocation: [1], distances: [2 ** -15], validity: [1], cellCount: [0, 1]},
      {allocation: [0], distances: [2 ** -14], validity: [1], cellCount: [1, 0]},
      {
        allocation: [0],
        distances: [Math.fround(1 / (Math.hypot(1, 8193) + 8193))],
        validity: [1],
        cellCount: [1, 0]
      }
    ]
  );
});

it('evaluates an exact forward affine whose inverse is too large for jump flooding', async () => {
  await expectGraphMatchesOracle(
    [
      {
        ...TIED_SEEDS,
        grid: {...TIED_SEEDS.grid, width: 2, affine: [2 ** -80, 0, 0, 0, 1, 0]},
        positions: Float32Array.of(0, 0),
        weights: Float32Array.of(0)
      }
    ],
    'exact',
    [{allocation: [0, 0], distances: [0, 2 ** -80], validity: [1, 1], cellCount: [2]}]
  );
});

it('propagates jump-flood seed rows vertically from anchors in the first raster row', async () => {
  await expectGraphMatchesOracle(
    [
      {
        ...TIED_SEEDS,
        grid: {...TIED_SEEDS.grid, height: 4}
      }
    ],
    'jump-flood'
  );
});

it('publishes the consequential shared-anchor collision on the two routes', async () => {
  const scene: WeightedVoronoiScene = {
    ...TIED_SEEDS,
    positions: Float32Array.of(0, 0, -1, 0),
    weights: Float32Array.of(1, 4),
    metric: 'multiplicative'
  };
  const validity = [1, 1, 1, 1, 1];
  await expectGraphMatchesOracle([scene], 'exact', [
    {allocation: [0, 1, 1, 1, 1], distances: [0, 0.5, 0.75, 1, 1.25], validity, cellCount: [1, 4]}
  ]);
  await expectGraphMatchesOracle([scene], 'jump-flood', [
    {allocation: [0, 0, 0, 0, 0], distances: [0, 1, 2, 3, 4], validity, cellCount: [5, 0]}
  ]);
});
