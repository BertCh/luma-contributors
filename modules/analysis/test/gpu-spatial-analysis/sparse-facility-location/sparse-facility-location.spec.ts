// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUSparseFacilityLocation,
  getGPUSparseFacilityLocationParameterValues,
  type GPUSparseFacilityLocationObjective
} from '../../../src/gpu-spatial-analysis/sparse-facility-location/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeFacilityOutput} from './sparse-facility-output-fixture';
import {
  ALL_SERVED_MEDIAN_SCENE,
  buildCoverage,
  COVERAGE_PLANTED_SCENE,
  exactFacilitySolution,
  type FacilityScene,
  flattenCoverage,
  GRID_HALO_SCENE,
  IDENTICAL_COVERAGE_SCENE,
  localFacilitySolution,
  makeScene,
  MEDIAN_PLANTED_SCENE,
  measureFacilityGap,
  REACH_LOSS_SCENE,
  RESTART_SCENE,
  SWAP_TIE_SCENE,
  TIE_SCENE,
  TINY_DISTANCE_SCENE
} from './sparse-facility-reference';

type RunOptions = {
  objective: GPUSparseFacilityLocationObjective;
  maximumIterations?: number;
  startCount?: number;
  capacity?: number;
  gridSize?: readonly [number, number];
  bounds?: readonly [number, number, number, number];
};

async function withFacilityGraph<Result>(
  scene: FacilityScene,
  options: RunOptions,
  test: (
    run: (updates?: {
      parameters?: Float32Array;
      seed?: number;
      candidates?: Float32Array;
    }) => Promise<FacilityReadback>
  ) => Promise<Result>
): Promise<Result> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: `sparse-facility-${options.objective}`});
  const inputs: Buffer[] = [];
  const outputBuffers = new Map<string, Buffer>();
  const makeInput = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    inputs.push(buffer);
    return importGraphBuffer(graph, name, buffer, format);
  };
  const readOutput = (name: string, format: 'float32' | 'uint32', length?: number) => {
    if (length === 0) return Promise.resolve([]);
    const buffer = outputBuffers.get(name)!;
    return format === 'uint32' ? readUint32(buffer, length) : readFloat32(buffer, length);
  };
  const bounds = options.bounds ?? [-1, -1, 32, 32];
  const candidateCount = scene.candidates.length / 2;
  const demandCount = scene.demands.length / 2;
  try {
    const parameters = makeInput(
      'parameters',
      'float32',
      getGPUSparseFacilityLocationParameterValues({bounds, cutoffDistance: scene.cutoff})
    );
    const seed = makeInput('seed', 'uint32', Uint32Array.of(0));
    const output = makeFacilityOutput(
      (name, format, length) => {
        const buffer = createOutputBuffer(device, length);
        outputBuffers.set(name, buffer);
        return importGraphBuffer(graph, name, buffer, format, length);
      },
      candidateCount,
      demandCount,
      options.capacity ?? 128
    );
    const candidatePositions = makeInput('candidates', 'float32x2', scene.candidates);
    const candidateBuffer = inputs[inputs.length - 1];
    graph.add(
      new GPUSparseFacilityLocation({
        candidatePositions,
        demandPositions: makeInput('demands', 'float32x2', scene.demands),
        demandWeights: makeInput('input-demand-weights', 'float32', scene.weights),
        maximumFacilityCount: scene.facilityBudget,
        maximumIterations: options.maximumIterations ?? 4,
        startCount: options.startCount,
        gridSize: options.gridSize ?? [8, 8],
        objective: options.objective,
        parameters,
        seed,
        output
      })
    );
    const compiled = graph.compile();
    try {
      return await test(async updates => {
        if (updates?.parameters) inputs[0].write(updates.parameters);
        if (updates?.seed !== undefined) inputs[1].write(Uint32Array.of(updates.seed));
        if (updates?.candidates) candidateBuffer.write(updates.candidates);
        submitGraph(device, compiled, undefined);
        const [edgeCount] = await readOutput('coverage-count', 'uint32', 1);
        const [
          offsets,
          demandRows,
          distances,
          edgeWeights,
          selected,
          assignments,
          assignedCosts,
          [objective],
          [coveredWeight],
          [requiredCount],
          [overflow],
          [complete],
          [invalidCount],
          [approximation],
          [iterationCount],
          [converged],
          [iterationLimitReached]
        ] = await Promise.all([
          readOutput('coverage-offsets', 'uint32'),
          readOutput('coverage-demand-rows', 'uint32', edgeCount),
          readOutput('coverage-distances', 'float32', edgeCount),
          readOutput('coverage-weights', 'float32', edgeCount),
          readOutput('selected-facilities', 'uint32'),
          readOutput('assignments', 'uint32'),
          readOutput('assigned-costs', 'float32'),
          readOutput('objective', 'float32'),
          readOutput('covered-weight', 'float32'),
          readOutput('coverage-required-count', 'uint32'),
          readOutput('coverage-overflow', 'uint32'),
          readOutput('complete', 'uint32'),
          readOutput('invalid-count', 'uint32'),
          readOutput('approximation', 'uint32'),
          readOutput('iteration-count', 'uint32'),
          readOutput('converged', 'uint32'),
          readOutput('iteration-limit-reached', 'uint32')
        ]);
        return {
          coverage: {
            offsets,
            demandRows,
            distances,
            edgeWeights,
            count: edgeCount,
            requiredCount,
            overflow
          },
          selected: selected.flatMap((flag, row) => (flag ? [row] : [])),
          assignments,
          assignedCosts,
          objective,
          coveredWeight,
          status: {
            complete,
            invalidCount,
            approximation,
            iterationCount,
            converged,
            iterationLimitReached
          }
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [...inputs, ...outputBuffers.values()]) buffer.destroy();
  }
}

type FacilityReadback = {
  coverage: ReturnType<typeof flattenCoverage> & {
    count: number;
    requiredCount: number;
    overflow: number;
  };
  selected: number[];
  assignments: number[];
  assignedCosts: number[];
  objective: number;
  coveredWeight: number;
  status: {
    complete: number;
    invalidCount: number;
    approximation: number;
    iterationCount: number;
    converged: number;
    iterationLimitReached: number;
  };
};

function expectDistances(actual: number[], expected: number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [row, value] of expected.entries()) {
    if (value === Infinity) expect(actual[row], `row ${row}`).toBe(Infinity);
    else expect(actual[row], `row ${row}`).toBeCloseTo(value, 5);
  }
}

function expectMatchesCPU(
  readback: FacilityReadback,
  scene: FacilityScene,
  objective: GPUSparseFacilityLocationObjective,
  maximumIterations: number,
  startCount = 1,
  seed = 0
) {
  const coverage = flattenCoverage(buildCoverage(scene), scene.weights);
  expect(readback.coverage).toMatchObject({
    offsets: coverage.offsets,
    demandRows: coverage.demandRows,
    edgeWeights: coverage.edgeWeights,
    count: coverage.demandRows.length,
    requiredCount: coverage.demandRows.length,
    overflow: 0
  });
  expectDistances(readback.coverage.distances, coverage.distances);
  const expected = localFacilitySolution(scene, objective, maximumIterations, startCount, seed);
  expect(readback.selected).toEqual(expected.selected);
  expect(readback.assignments).toEqual(expected.assignments);
  expectDistances(readback.assignedCosts, expected.assignedCosts);
  expect(readback.coveredWeight).toBe(Math.fround(expected.coveredWeight));
  expect(readback.objective).toBeCloseTo(expected.objective, 5);
  expect(readback.status).toEqual({
    complete: 1,
    invalidCount: 0,
    approximation: 1,
    iterationCount: expected.iterationCount,
    converged: Number(expected.converged),
    iterationLimitReached: Number(expected.iterationLimitReached)
  });
}

it.each([
  ['maximum-coverage', 4, COVERAGE_PLANTED_SCENE, 0, undefined],
  ['p-median', 4, MEDIAN_PLANTED_SCENE, 0, 0],
  ['p-median', 0, MEDIAN_PLANTED_SCENE, 0, 6]
] as const)('matches cutoff %s local search and records the cutoff-objective gap at a budget of %s', async (objective, maximumIterations, scene, coveredWeightGap, weightedDistanceGap) => {
  await withFacilityGraph(scene, {objective, maximumIterations}, async run => {
    const result = await run();
    expectMatchesCPU(result, scene, objective, maximumIterations);
    expect(measureFacilityGap(scene, objective, result.selected)).toEqual({
      coveredWeightGap,
      weightedDistanceGap
    });
  });
});

it('chooses the lower removal row before the lower addition row on a tied improving swap', async () => {
  await withFacilityGraph(
    SWAP_TIE_SCENE,
    {objective: 'maximum-coverage', maximumIterations: 1},
    async run => {
      const result = await run();
      expectMatchesCPU(result, SWAP_TIE_SCENE, 'maximum-coverage', 1);
      expect(result.selected).toEqual([2, 3, 5]);
      expect(result.status.iterationLimitReached).toBe(1);
    }
  );
});

it('uses a per-frame seed to escape a strict one-swap local optimum reproducibly', async () => {
  const objective = 'maximum-coverage';
  const exact = exactFacilitySolution(RESTART_SCENE, objective);
  await withFacilityGraph(RESTART_SCENE, {objective, startCount: 2}, async run => {
    const baseline = await run({seed: 2});
    expectMatchesCPU(baseline, RESTART_SCENE, objective, 4, 2, 2);
    expect(
      measureFacilityGap(RESTART_SCENE, objective, baseline.selected, exact).coveredWeightGap
    ).toBe(3);
    const restarted = await run({seed: 3});
    expectMatchesCPU(restarted, RESTART_SCENE, objective, 4, 2, 3);
    expect(
      measureFacilityGap(RESTART_SCENE, objective, restarted.selected, exact).coveredWeightGap
    ).toBe(0);
    expect(await run()).toEqual(restarted);
  });
});

it('resolves cutoff and assignment ties and resets all publication on replay', async () => {
  const objective = 'maximum-coverage';
  const bounds = [-1, -1, 32, 32] as const;
  await withFacilityGraph(TIE_SCENE, {objective, bounds}, async run => {
    expectMatchesCPU(await run(), TIE_SCENE, objective, 4);
    const narrowed = {...TIE_SCENE, cutoff: 0.5};
    expectMatchesCPU(
      await run({
        parameters: getGPUSparseFacilityLocationParameterValues({
          bounds,
          cutoffDistance: narrowed.cutoff
        })
      }),
      narrowed,
      objective,
      4
    );
    const badCandidates = TIE_SCENE.candidates.slice();
    badCandidates[0] = NaN;
    const invalid = await run({
      parameters: Float32Array.of(-1, -1, 32, 32, NaN),
      candidates: badCandidates
    });
    expect(invalid.coverage).toMatchObject({
      offsets: [0, 0, 0, 0],
      count: 0,
      requiredCount: 0,
      overflow: 0
    });
    expect(invalid.status).toEqual({
      complete: 0,
      invalidCount: 2,
      approximation: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });
    expect(invalid.selected).toEqual([]);
    expect(invalid.assignments).toEqual([0xffffffff, 0xffffffff]);
    expect(invalid.assignedCosts).toEqual([Infinity, Infinity]);
    expect(invalid.objective).toBeNaN();
    expect(invalid.coveredWeight).toBeNaN();
    expectMatchesCPU(
      await run({
        parameters: getGPUSparseFacilityLocationParameterValues({
          bounds,
          cutoffDistance: TIE_SCENE.cutoff
        }),
        candidates: TIE_SCENE.candidates
      }),
      TIE_SCENE,
      objective,
      4
    );
  });
});

it('reports invalid weights and demand positions excluded by the grid bounds', async () => {
  const scene = {...TIE_SCENE, weights: Float32Array.of(-5, 9)};
  await withFacilityGraph(
    scene,
    {
      objective: 'p-median',
      bounds: [0, -1, 5, 1]
    },
    async run => {
      const result = await run();
      expect(result.coverage).toMatchObject({count: 2, requiredCount: 2, overflow: 0});
      expect(result.status).toEqual({
        complete: 0,
        invalidCount: 2,
        approximation: 0,
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0
      });
      expect(result.selected).toEqual([]);
      expect(result.objective).toBeNaN();
    }
  );
});

it('certifies a fixed all-open solution even with a zero swap budget', async () => {
  const scene = {...TIE_SCENE, facilityBudget: 3};
  await withFacilityGraph(
    scene,
    {objective: 'maximum-coverage', maximumIterations: 0},
    async run => {
      expectMatchesCPU(await run(), scene, 'maximum-coverage', 0);
    }
  );
});

it('withholds the optimization when the caller truncates the coverage CSR', async () => {
  await withFacilityGraph(TIE_SCENE, {objective: 'p-median', capacity: 1}, async run => {
    const result = await run();
    expect(result.coverage).toEqual({
      offsets: [0, 1, 1, 1],
      demandRows: [0],
      distances: [1],
      edgeWeights: [5],
      count: 1,
      requiredCount: 2,
      overflow: 1
    });
    expect(result.selected).toEqual([]);
    expect(result.assignments).toEqual([0xffffffff, 0xffffffff]);
    expect(result.status).toEqual({
      complete: 0,
      invalidCount: 0,
      approximation: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });
    expect(result.objective).toBeNaN();
  });
});

it('finds the two heaviest isolated sites in a fixed 10,000 by 10,000 scene with 10,000 edges', async () => {
  const rows = 10_000;
  const coordinates = new Float32Array(rows * 2);
  const weights = new Float32Array(rows).fill(1);
  for (let row = 0; row < rows; row++) coordinates[row * 2] = 4 * row;
  weights[217] = 17;
  weights[6719] = 25;
  weights[9000] = 11;
  const scene: FacilityScene = {
    candidates: coordinates,
    demands: coordinates,
    weights,
    cutoff: 0.75,
    facilityBudget: 2
  };
  await withFacilityGraph(
    scene,
    {
      objective: 'maximum-coverage',
      maximumIterations: 2,
      capacity: 12_000,
      gridSize: [10_000, 1],
      bounds: [-1, -1, 40_000, 1]
    },
    async run => {
      const result = await run();
      expect(result.coverage).toMatchObject({
        count: rows,
        requiredCount: rows,
        overflow: 0,
        offsets: Array.from({length: rows + 1}, (_, row) => row),
        demandRows: Array.from({length: rows}, (_, row) => row),
        distances: Array<number>(rows).fill(0),
        edgeWeights: Array.from(weights)
      });
      expect(result.selected).toEqual([217, 6719]);
      expect(result.coveredWeight).toBe(42);
      expect(result.objective).toBe(42);
      expect(result.assignments[217]).toBe(217);
      expect(result.assignments[6719]).toBe(6719);
      expect(result.assignments[9000]).toBe(0xffffffff);
      expect(result.status).toEqual({
        complete: 1,
        invalidCount: 0,
        approximation: 1,
        iterationCount: 0,
        converged: 1,
        iterationLimitReached: 0
      });
    }
  );
}, 30_000);

it('rejects a p-median swap that loses the only served weight even with much heavier unreachable demand', async () => {
  await withFacilityGraph(REACH_LOSS_SCENE, {objective: 'p-median'}, async run => {
    const result = await run();
    expectMatchesCPU(result, REACH_LOSS_SCENE, 'p-median', 4);
    expect(result).toMatchObject({
      selected: [0],
      coveredWeight: 1,
      objective: 1,
      assignments: [0, 0xffffffff],
      status: {complete: 1, converged: 1, iterationCount: 0, iterationLimitReached: 0}
    });
  });
});

it('converges without swapping between identical high-dynamic-range coverage lists', async () => {
  await withFacilityGraph(IDENTICAL_COVERAGE_SCENE, {objective: 'maximum-coverage'}, async run => {
    const result = await run();
    expect(result.selected).toEqual([0]);
    expect(result.assignments).toEqual(Array<number>(32).fill(0));
    expect(result.coverage.offsets).toEqual([0, 32, 64]);
    // The exact weight has an odd low bit at this magnitude. Publication uses float32.
    expect(Math.abs(result.coveredWeight - (2 ** 24 + 93))).toBeLessThanOrEqual(2);
    expect(result.status).toMatchObject({
      complete: 1,
      iterationCount: 0,
      converged: 1,
      iterationLimitReached: 0
    });
  });
});

it('keeps the in-cutoff edge across a rounded high-resolution grid boundary', async () => {
  await withFacilityGraph(
    GRID_HALO_SCENE,
    {
      objective: 'maximum-coverage',
      bounds: [-524288, -1, 524288, 1],
      gridSize: [1048576, 1]
    },
    async run => {
      const result = await run();
      expectMatchesCPU(result, GRID_HALO_SCENE, 'maximum-coverage', 4);
      expect(result).toMatchObject({
        coverage: {offsets: [0, 1], demandRows: [0], distances: [0.98828125], count: 1},
        assignments: [0],
        coveredWeight: 7,
        status: {complete: 1}
      });
    }
  );
}, 30_000);

it('preserves a representable tiny distance and picks the unique nearest site', async () => {
  await withFacilityGraph(TINY_DISTANCE_SCENE, {objective: 'p-median'}, async run => {
    const result = await run();
    expectMatchesCPU(result, TINY_DISTANCE_SCENE, 'p-median', 4);
    expect(result.coverage.distances).toEqual([2 ** -80, 0]);
    expect(result.selected).toEqual([1]);
    expect(result.objective).toBe(0);
  });
});

it('matches the hand-computed classical weighted p-median optimum with every demand served', async () => {
  await withFacilityGraph(ALL_SERVED_MEDIAN_SCENE, {objective: 'p-median'}, async run => {
    const result = await run();
    expectMatchesCPU(result, ALL_SERVED_MEDIAN_SCENE, 'p-median', 4);
    expect(result).toMatchObject({
      selected: [1],
      coveredWeight: 4,
      objective: 12,
      assignments: [1, 1, 1],
      assignedCosts: [4, 1, 6]
    });
    expect(measureFacilityGap(ALL_SERVED_MEDIAN_SCENE, 'p-median', result.selected)).toEqual({
      coveredWeightGap: 0,
      weightedDistanceGap: 0
    });
  });
});

it('sorts and scores two 10,000-edge hubs, including a winning swap from an isolated start', async () => {
  const rowCount = 10_000;
  const candidates = new Float32Array(rowCount * 2);
  const demands = new Float32Array(rowCount * 2);
  const weights = new Float32Array(rowCount).fill(1);
  for (let row = 0; row < rowCount; row++) {
    if (row > 1) candidates[2 * row] = 100 + 4 * row;
    // Larger IDs come from the first cell when the walker visits cells by ascending column.
    demands[2 * row] = row < 5000 ? 0.75 : 0.25;
  }
  await withFacilityGraph(
    {candidates, demands, weights, cutoff: 1.2, facilityBudget: 1},
    {
      objective: 'maximum-coverage',
      maximumIterations: 2,
      capacity: 2 * rowCount,
      startCount: 2,
      gridSize: [40_000, 1],
      bounds: [-1.9, -1, 50_000, 1]
    },
    async run => {
      const result = await run({seed: 2});
      expect(result.coverage).toMatchObject({
        offsets: [0, rowCount, ...Array<number>(rowCount - 1).fill(2 * rowCount)],
        demandRows: Array.from({length: 2 * rowCount}, (_, row) => row % rowCount),
        distances: Array.from({length: 2 * rowCount}, (_, row) =>
          row % rowCount < 5000 ? 0.75 : 0.25
        ),
        count: 2 * rowCount,
        requiredCount: 2 * rowCount,
        overflow: 0
      });
      expect(result.selected).toEqual([0]);
      expect(result.assignments).toEqual(Array<number>(rowCount).fill(0));
      expect(result.coveredWeight).toBe(rowCount);
      expect(result.status).toMatchObject({complete: 1, converged: 1, iterationCount: 1});
    }
  );
}, 30_000);

it('retains the 13–84–85 cutoff edge and excludes its just-outside neighbours', async () => {
  const scene: FacilityScene = {
    candidates: Float32Array.of(0, 0),
    demands: Float32Array.of(13, 84, 13, 84 + 2 ** -17, 85, 2 ** -18),
    weights: Float32Array.of(1, 2, 4),
    cutoff: 85,
    facilityBudget: 1
  };
  await withFacilityGraph(
    scene,
    {objective: 'maximum-coverage', bounds: [0, 0, 86, 86]},
    async run => {
      const result = await run();
      expect(result.coverage).toMatchObject({
        offsets: [0, 1],
        demandRows: [0],
        distances: [85],
        count: 1
      });
      expect(result.assignments).toEqual([0, 0xffffffff, 0xffffffff]);
      expect(result.coveredWeight).toBe(1);
      expect(result.objective).toBe(1);
      expect(result.status.complete).toBe(1);
    }
  );
});

const SCORE_PRECISION_UNIT = 2 ** -23;
const DISTINCT_COVERAGE_GAINS = makeScene(
  [0, 10],
  [0, 10, 10],
  [2, 1, 1 + SCORE_PRECISION_UNIT],
  1,
  1
);
const DISTINCT_MEDIAN_GAINS = makeScene(
  [1.5 + 3 * SCORE_PRECISION_UNIT, 1.5 + 2 * SCORE_PRECISION_UNIT],
  [0],
  [1.5],
  2,
  1
);

it.each([
  ['maximum-coverage', DISTINCT_COVERAGE_GAINS],
  ['p-median', DISTINCT_MEDIAN_GAINS]
] as const)('picks the strictly better %s site with zero or one swap allowed', async (objective, scene) => {
  for (const maximumIterations of [0, 1]) {
    await withFacilityGraph(scene, {objective, maximumIterations}, async run => {
      const result = await run();
      expectMatchesCPU(result, scene, objective, maximumIterations);
      expect(result.selected).toEqual([1]);
      expect(result.status.iterationCount).toBe(0);
      expect(result.status.converged).toBe(maximumIterations);
      expect(measureFacilityGap(scene, objective, result.selected).coveredWeightGap).toBe(0);
    });
  }
});

it('accepts and independently verifies an improving p-median swap below the publication precision', async () => {
  await withFacilityGraph(
    DISTINCT_MEDIAN_GAINS,
    {objective: 'p-median', maximumIterations: 2, startCount: 2},
    async run => {
      const result = await run({seed: 0});
      expectMatchesCPU(result, DISTINCT_MEDIAN_GAINS, 'p-median', 2, 2, 0);
      expect(result.selected).toEqual([1]);
      expect(result.status).toMatchObject({iterationCount: 1, converged: 1});
      expect(result.objective).toBe(Math.fround(1.5 * DISTINCT_MEDIAN_GAINS.candidates[2]));
    }
  );
});

it('keeps a seeded p-median start with strictly lower exact cost and identical published cost', async () => {
  const endpointWeight = 1.5 + 3 * SCORE_PRECISION_UNIT;
  const middleWeight = 1.5 + 2 * SCORE_PRECISION_UNIT;
  const scene = makeScene(
    [0, -1.5, 1.5],
    [-1.5, 0, 1.5],
    [endpointWeight, middleWeight, endpointWeight],
    3,
    2
  );
  await withFacilityGraph(
    scene,
    {
      objective: 'p-median',
      maximumIterations: 0,
      startCount: 2,
      bounds: [-2, -1, 2, 1]
    },
    async run => {
      const baseline = await run({seed: 0});
      const restart = await run({seed: 1});
      expect(baseline.selected).toEqual([0, 1]);
      expect(restart.selected).toEqual([1, 2]);
      expect(restart.objective).toBe(baseline.objective);
      expect(measureFacilityGap(scene, 'p-median', baseline.selected).weightedDistanceGap).toBe(
        1.5 * SCORE_PRECISION_UNIT
      );
      expect(measureFacilityGap(scene, 'p-median', restart.selected).weightedDistanceGap).toBe(0);
    }
  );
});

it('publishes the same exactly representable weight in both demand orders', async () => {
  const high = 1 + SCORE_PRECISION_UNIT;
  const total = 5 + 4 * SCORE_PRECISION_UNIT;
  for (const weights of [
    [high, high, high, high, 1],
    [high, 1, high, high, high]
  ]) {
    const scene = makeScene([0], [1, 1, 1, 1, 1], weights, 1, 1);
    for (const objective of ['maximum-coverage', 'p-median'] as const) {
      await withFacilityGraph(scene, {objective}, async run => {
        const result = await run();
        expect(result.coveredWeight).toBe(total);
        expect(result.objective).toBe(total);
      });
    }
  }
});

it('covers the reachable lattice boundary from outside and prunes 10,000 unreachable sites', async () => {
  const rowCount = 10_000;
  const demands = new Float32Array(2 * rowCount);
  const candidates = Float32Array.from({length: 2 * rowCount}, (_, index) =>
    index % 2 === 0 ? -2 : 0
  );
  const weights = new Float32Array(rowCount).fill(1);
  await withFacilityGraph(
    {candidates, demands, weights, cutoff: 1, facilityBudget: 1},
    {
      objective: 'maximum-coverage',
      maximumIterations: 0,
      capacity: rowCount,
      bounds: [0, 0, 10, 10]
    },
    async run => {
      const empty = await run();
      expect(empty.coverage).toMatchObject({count: 0, requiredCount: 0, overflow: 0});
      expect(empty.coveredWeight).toBe(0);
      expect(empty.status).toMatchObject({complete: 1, invalidCount: 0});
      candidates[0] = -1;
      const boundary = await run({candidates});
      expect(boundary.coverage).toMatchObject({
        count: rowCount,
        requiredCount: rowCount,
        overflow: 0
      });
      expect(boundary.assignments).toEqual(Array<number>(rowCount).fill(0));
      expect(boundary.coveredWeight).toBe(rowCount);
    }
  );
}, 30_000);

it('reports a raw subnormal grid span as invalid and accepts the smallest normal span', async () => {
  const scene = makeScene([0], [0], [1], 1, 1);
  await withFacilityGraph(scene, {objective: 'maximum-coverage'}, async run => {
    for (const parameters of [
      Float32Array.of(0, 0, 2 ** -140, 1, 1),
      Float32Array.of(-(2 ** -127), 0, 2 ** -127, 1, 1)
    ]) {
      const invalid = await run({parameters});
      expect(invalid.coverage.count).toBe(0);
      expect(invalid.status).toMatchObject({complete: 0, invalidCount: 1});
    }
    const valid = await run({parameters: Float32Array.of(0, 0, 2 ** -126, 1, 1)});
    expect(valid.coverage.count).toBe(1);
    expect(valid.assignments).toEqual([0]);
    expect(valid.coveredWeight).toBe(1);
    expect(valid.status).toMatchObject({complete: 1, invalidCount: 0});
  });
});
