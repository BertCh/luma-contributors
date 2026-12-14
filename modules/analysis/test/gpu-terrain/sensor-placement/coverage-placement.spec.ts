// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUViewshedCoveragePlacementParameterValues} from '../../../src/gpu-terrain/sensor-placement/coverage-placement-parameters';
import {
  GPUViewshedCoveragePlacement,
  type GPUViewshedCoveragePlacementStatus
} from '../../../src/gpu-terrain/sensor-placement/gpu-viewshed-coverage-placement';
import {addViewshedCoverageMasksRecipe} from '../../../src/gpu-terrain/sensor-placement/viewshed-coverage-masks-recipe';
import {
  GPU_TERRAIN_VISIBILITY,
  getGPUTerrainViewshedParameterValues
} from '../../../src/gpu-terrain/terrain-analysis/gpu-terrain-viewshed';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {computeTerrainViewshed} from '../terrain-analysis/terrain-analysis-oracle';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {makeAsymmetricTerrainFixture, makeCoverageOutputs} from './coverage-placement-fixture';
import {
  BUDGETED_COVERAGE,
  EXACT_RANKING_CASES,
  FIXED_COVERAGE,
  NESTED_COVERAGE,
  SUBOPTIMAL_GREEDY_COVERAGE,
  WEIGHTED_COVERAGE,
  computeGreedyCoverage,
  computeOptimalCoverage,
  packCandidateMasks,
  type CoverageFixture
} from './coverage-placement-oracle';

function createCoverageGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  const input = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Uint32Array | Float32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, values.length);
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.set(name, buffer);
    const view = importGraphBuffer(graph, name, buffer, format, length);
    return length === 0
      ? graph.createDataView(view.buffer, {format, length, byteOffset: buffer.byteLength})
      : view;
  };
  const getBuffer = (name: string) => {
    const buffer = buffers.get(name);
    if (!buffer) throw new Error(`No coverage test buffer named ${name}`);
    return buffer;
  };
  return {
    graph,
    input,
    output,
    getBuffer,
    destroy: () => {
      for (const buffer of buffers.values()) buffer.destroy();
    }
  };
}

async function withCoverageGraph(
  device: Device,
  run: (context: ReturnType<typeof createCoverageGraph>, submit: () => void) => Promise<void>
) {
  const context = createCoverageGraph(device);
  let compiled: ReturnType<typeof context.graph.compile> | undefined;
  try {
    await run(context, () => {
      compiled ??= context.graph.compile();
      submitGraph(device, compiled, undefined);
    });
  } finally {
    try {
      compiled?.destroy();
    } finally {
      context.destroy();
    }
  }
}

function addPlacement(
  context: ReturnType<typeof createCoverageGraph>,
  fixture: CoverageFixture,
  visibilityMasks: GraphDataView<'uint32'>
) {
  const {graph, input, output} = context;
  const {
    targetsByCandidate,
    targetCount,
    maximumSiteCount,
    maximumIterations,
    fixedSites,
    costs,
    weights
  } = fixture;
  const selectionCapacity = maximumSiteCount - (fixedSites?.length ?? 0);
  const result = makeCoverageOutputs(output, targetCount, selectionCapacity);
  graph.add(
    new GPUViewshedCoveragePlacement({
      visibilityMasks,
      candidateCount: targetsByCandidate.length,
      targetCount,
      maximumSiteCount,
      maximumIterations,
      fixedSites: fixedSites?.length
        ? input('fixed-sites', 'uint32', Uint32Array.from(fixedSites))
        : undefined,
      targetWeights: weights ? input('weights', 'float32', Float32Array.from(weights)) : undefined,
      costs: costs ? input('costs', 'uint32', Uint32Array.from(costs)) : undefined,
      parameters: costs
        ? input(
            'budget',
            'uint32',
            getGPUViewshedCoveragePlacementParameterValues(fixture.costBudget ?? 0)
          )
        : undefined,
      output: result
    })
  );
}

async function expectCoverageResult(
  context: ReturnType<typeof createCoverageGraph>,
  expected: ReturnType<typeof computeGreedyCoverage>,
  invalidCount = 0
) {
  const {getBuffer} = context;
  const count = expected.chosenSites.length;
  const status: Record<keyof GPUViewshedCoveragePlacementStatus, number> = {
    count,
    requiredCount: count,
    overflow: 0,
    complete: Number(invalidCount === 0 && expected.iterationLimitReached === 0),
    iterationCount: count,
    converged: Number(invalidCount === 0 && expected.iterationLimitReached === 0),
    iterationLimitReached: expected.iterationLimitReached,
    approximation: Number(invalidCount === 0),
    invalidCount
  };
  for (const [name, value] of Object.entries(status)) {
    expect(await readUint32(getBuffer(name)), name).toEqual([value]);
  }
  if (count > 0) {
    expect(await readUint32(getBuffer('ids'), count)).toEqual(expected.chosenSites);
    expect(await readFloat32(getBuffer('marginalGains'), count)).toEqual(expected.marginalGains);
  }
  const [coveredWeight] = await readFloat32(getBuffer('coveredWeight'));
  expect(coveredWeight).toBe(expected.coveredWeight);
  expect(await readUint32(getBuffer('coverageCounts'))).toEqual(expected.coverageCounts);
  return coveredWeight;
}

const MULTI_TILE_COVERAGE: CoverageFixture = {
  targetsByCandidate: Array.from({length: 258}, (_, candidate) => {
    if (candidate >= 256) return [8191, 8192, 8201];
    if (candidate === 0) return [30, 8192];
    if (candidate === 1) return [31];
    return [];
  }),
  targetCount: 8202,
  maximumSiteCount: 2
};

const cases: [name: string, fixture: CoverageFixture][] = [
  [
    'skips nested sets, ignores padding and resolves equal gains by candidate index',
    NESTED_COVERAGE
  ],
  ['seeds fixed coverage with unit weights', FIXED_COVERAGE],
  ['changes the choice with weights and includes fixed coverage in redundancy', WEIGHTED_COVERAGE],
  [
    'matches plain greedy on a case where exhaustive selection is better',
    SUBOPTIMAL_GREEDY_COVERAGE
  ],
  [
    'includes the second scoring tile and compares candidates across argmax lane strides',
    MULTI_TILE_COVERAGE
  ],
  [
    'publishes a partial result at an explicit iteration cap',
    {...WEIGHTED_COVERAGE, maximumIterations: 1}
  ],
  ['probes a zero iteration cap without picking', {...FIXED_COVERAGE, maximumIterations: 0}],
  [
    'does not report exhaustion when no gain exists at a zero iteration cap',
    {
      ...FIXED_COVERAGE,
      weights: new Float32Array(FIXED_COVERAGE.targetCount),
      maximumIterations: 0
    }
  ],
  [
    'publishes fixed-only coverage with zero output rows for new sites',
    {...FIXED_COVERAGE, maximumSiteCount: 1}
  ],
  ['publishes an empty result at a zero site budget', {...NESTED_COVERAGE, maximumSiteCount: 0}]
];

it.each(cases)('GPUViewshedCoveragePlacement %s', async (_name, fixture) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCoverageGraph(device, async (context, submit) => {
    const masks = context.input(
      'masks',
      'uint32',
      packCandidateMasks(fixture.targetsByCandidate, fixture.targetCount, true)
    );
    addPlacement(context, fixture, masks);
    submit();
    const coveredWeight = await expectCoverageResult(context, computeGreedyCoverage(fixture));
    if (
      !fixture.costs &&
      fixture.maximumIterations === undefined &&
      fixture.targetsByCandidate.length < 10
    ) {
      expect(coveredWeight).toBeGreaterThanOrEqual(
        (1 - 1 / Math.E) * computeOptimalCoverage(fixture)
      );
    }
  });
});

it.each(EXACT_RANKING_CASES)('GPUViewshedCoveragePlacement $name', async ({
  fixture,
  coveredWeight,
  coverageCounts
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCoverageGraph(device, async (context, submit) => {
    const masks = context.input(
      'masks',
      'uint32',
      packCandidateMasks(fixture.targetsByCandidate, fixture.targetCount)
    );
    addPlacement(context, fixture, masks);
    submit();
    await expectCoverageResult(context, {
      chosenSites: [1],
      marginalGains: [coveredWeight],
      coveredWeight,
      coverageCounts,
      iterationLimitReached: 0
    });
  });
});

it('replays with new cost budgets and clears stale results after invalid GPU inputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCoverageGraph(device, async (context, submit) => {
    const fixture = {
      ...BUDGETED_COVERAGE,
      fixedSites: [0, 1],
      maximumSiteCount: 4,
      weights: new Float32Array(BUDGETED_COVERAGE.targetCount).fill(1)
    };
    const masks = context.input(
      'masks',
      'uint32',
      packCandidateMasks(fixture.targetsByCandidate, fixture.targetCount)
    );
    addPlacement(context, fixture, masks);
    submit();
    await expectCoverageResult(context, computeGreedyCoverage(fixture));

    context.getBuffer('budget').write(getGPUViewshedCoveragePlacementParameterValues(1));
    context.getBuffer('fixed-sites').write(new Uint32Array([1, 3]));
    const updated = {...fixture, fixedSites: [1, 3], costBudget: 1};
    submit();
    await expectCoverageResult(context, computeGreedyCoverage(updated));

    context.getBuffer('fixed-sites').write(new Uint32Array([1, 1]));
    context.getBuffer('weights').write(new Float32Array([Number.NaN, -1]));
    context.getBuffer('costs').write(new Uint32Array([0]));
    submit();
    await expectCoverageResult(
      context,
      {
        chosenSites: [],
        marginalGains: [],
        coveredWeight: 0,
        coverageCounts: new Array(fixture.targetCount).fill(0),
        iterationLimitReached: 0
      },
      4
    );

    context.getBuffer('fixed-sites').write(new Uint32Array([1, 3]));
    context.getBuffer('weights').write(new Float32Array([1, 1]));
    context.getBuffer('costs').write(new Uint32Array([4]));
    submit();
    await expectCoverageResult(context, computeGreedyCoverage(updated));
  });
});

it('ranks by affordable gain per cost and debits each newly selected site', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCoverageGraph(device, async (context, submit) => {
    const fixture = BUDGETED_COVERAGE;
    const masks = context.input(
      'masks',
      'uint32',
      packCandidateMasks(fixture.targetsByCandidate, fixture.targetCount)
    );
    addPlacement(context, fixture, masks);
    submit();
    await expectCoverageResult(context, computeGreedyCoverage(fixture));
    context.getBuffer('budget').write(getGPUViewshedCoveragePlacementParameterValues(2));
    submit();
    await expectCoverageResult(context, computeGreedyCoverage({...fixture, costBudget: 2}));
  });
});

it('packs visible cells from the existing viewshed and consumes the packed masks in the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCoverageGraph(device, async (context, submit) => {
    const {graph, input, output, getBuffer} = context;
    const targetCount = 35;
    const grid = makeGPURasterMetadata({width: targetCount, height: 1});
    const heights = new Float32Array(targetCount);
    const validity = Uint32Array.from({length: targetCount}, (_, targetIndex) =>
      Number(targetIndex !== 2 && targetIndex !== 32)
    );
    const parameters = [0, 33, -1].map(column =>
      getGPUTerrainViewshedParameterValues({observer: [column, 0], maximumDistance: 3}, grid)
    );
    const targetsByCandidate = parameters.map(settings =>
      computeTerrainViewshed(heights, validity, grid.width, grid.height, settings).flatMap(
        (code, targetIndex) => (code === GPU_TERRAIN_VISIBILITY.visible ? [targetIndex] : [])
      )
    );
    expect(targetsByCandidate).toEqual([[0, 1, 3], [30, 31, 33, 34], []]);
    const {outputs} = addViewshedCoverageMasksRecipe(graph, {
      grid,
      elevation: {
        id: 'elevation',
        format: 'float32',
        storage: {kind: 'buffer', values: input('elevation', 'float32', heights)},
        validity: input('elevation-validity', 'uint32', validity)
      },
      candidateParameters: parameters.map((values, candidate) =>
        input(`observer-${candidate}`, 'float32', values)
      ),
      output: {visibilityMasks: output('packed', 'uint32', 6)}
    });
    const fixture = {targetsByCandidate, targetCount, maximumSiteCount: 2};
    addPlacement(context, fixture, outputs.visibilityMasks);
    submit();
    expect(await readUint32(getBuffer('packed'))).toEqual(
      Array.from(packCandidateMasks(targetsByCandidate, targetCount))
    );
    await expectCoverageResult(context, computeGreedyCoverage(fixture));
  });
});

it('packs the two raster rows in affine order and clears hidden and marginal cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid, heights, parameters, tolerance, targetsByCandidate, packedMasks} =
    makeAsymmetricTerrainFixture();
  await withCoverageGraph(device, async ({graph, input, output, getBuffer}, submit) => {
    addViewshedCoverageMasksRecipe(graph, {
      grid,
      elevation: {
        id: 'ridge',
        format: 'float32',
        storage: {kind: 'buffer', values: input('ridge', 'float32', heights)}
      },
      candidateParameters: parameters.map((values, candidate) =>
        input(`ridge-observer-${candidate}`, 'float32', values)
      ),
      toleranceParameters: input('tolerance', 'float32', tolerance),
      output: {visibilityMasks: output('ridge-masks', 'uint32', packedMasks.length)}
    });
    submit();
    const packed = getBuffer('ridge-masks');
    expect(await readUint32(packed)).toEqual(packedMasks);

    await withCoverageGraph(device, async (placement, submitPlacement) => {
      const masks = importGraphBuffer(
        placement.graph,
        'ridge-masks',
        packed,
        'uint32',
        packedMasks.length
      );
      const fixture = {targetsByCandidate, targetCount: heights.length, maximumSiteCount: 2};
      addPlacement(placement, fixture, masks);
      submitPlacement();
      await expectCoverageResult(placement, computeGreedyCoverage(fixture));
    });
  });
});
