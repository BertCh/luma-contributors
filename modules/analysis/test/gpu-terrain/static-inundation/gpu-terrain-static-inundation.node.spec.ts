// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  addTerrainStaticInundationRecipe,
  getGPUTerrainStaticInundationParameterValues,
  type GPUTerrainStaticInundationProps
} from '../../../src/gpu-terrain/static-inundation/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  getDeclaredNodes
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  BASIN_STAGE,
  floodBasinOnCPU,
  HAND_PROFILE,
  MAXIMUM_FLOAT32,
  screenHANDProfileOnCPU
} from './static-inundation-oracle';

const ID = 'static-inundation-fixture';

function createProps(
  context: ReturnType<typeof createKernelAuditContext>
): Extract<GPUTerrainStaticInundationProps, {mode: 'connected-stage'}> {
  const grid = makeGPURasterMetadata({width: 3, height: 2});
  const view = context.view;
  return {
    id: ID,
    mode: 'connected-stage',
    grid,
    elevation: makeGPURasterBand(view('float32', 6), grid),
    parameters: view('float32', 1),
    sourceMask: view('uint32', 6),
    barrierMask: view('uint32', 6),
    output: {
      wetExtent: view('uint32', 6),
      depth: view('float32', 6),
      validity: view('uint32', 6),
      status: {
        complete: view('uint32', 1),
        converged: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}

it('checks the queue oracle against the original DEM by inspection', () => {
  const four = floodBasinOnCPU(BASIN_STAGE, 4);
  const eight = floodBasinOnCPU(BASIN_STAGE, 8);
  const wetIndices = (extent: number[]) => extent.flatMap((wet, index) => (wet ? [index] : []));
  expect(wetIndices(four.wetExtent)).toEqual([0, 1, 7, 13, 20]);
  expect(wetIndices(eight.wetExtent)).toEqual([0, 1, 7, 13, 15, 20]);
  expect(four.depth[0]).toBe(1);
  expect(four.depth[13]).toBe(1.5);
  expect(four.depth[27]).toBe(0);
  expect(eight.depth[16]).toBe(0);
  expect(eight.depth[17]).toBe(0);
  expect(eight.depth[29]).toBe(0);
  expect(eight.validity.flatMap((valid, index) => (valid ? [] : [index]))).toEqual([8, 24, 25]);
  for (const index of [8, 24, 25]) expect(eight.depth[index]).toBeNaN();
});

it('checks the relative-stage oracle against two manually traced stream elevations', () => {
  expect(screenHANDProfileOnCPU(HAND_PROFILE, 4)).toEqual({
    wetExtent: [0, 1, 1, 1, 1, 0, 0, 0],
    depth: [0, 1, 4, 4, 1, NaN, NaN, NaN],
    validity: [1, 1, 1, 1, 1, 0, 0, 0]
  });
  expect(screenHANDProfileOnCPU(HAND_PROFILE, 3).depth).toEqual([0, 0, 3, 3, 0, NaN, NaN, NaN]);
  expect(screenHANDProfileOnCPU([-MAXIMUM_FLOAT32], MAXIMUM_FLOAT32)).toEqual({
    wetExtent: [1],
    depth: [NaN],
    validity: [0]
  });
});

it('packs exactly one float32 stage and refuses invalid controls', () => {
  expect(
    getGPUTerrainStaticInundationParameterValues({mode: 'connected-stage', stage: -0.1})
  ).toEqual(new Float32Array([-0.1]));
  expect(getGPUTerrainStaticInundationParameterValues({mode: 'hand', stage: 0}, ID)).toEqual(
    new Float32Array([0])
  );
  for (const stage of [-1, NaN, Infinity, Number.MAX_VALUE]) {
    expect(() => getGPUTerrainStaticInundationParameterValues({mode: 'hand', stage}, ID)).toThrow(
      `${ID} stage must be a finite number in [0, Infinity]`
    );
  }
  expect(() =>
    getGPUTerrainStaticInundationParameterValues({mode: 'flow' as never, stage: 1}, ID)
  ).toThrow(`${ID} mode must be 'connected-stage' or 'hand'`);
});

it('refuses invalid grid, band, mask, stage, status and destination declarations without adding work', () => {
  const context = createKernelAuditContext('inundation-validation');
  try {
    const props = createProps(context);
    const {output} = props;
    const wrongFormat = context.view('uint32', 1) as unknown as GraphDataView<'float32'>;
    const shortMask = context.view('uint32', 5);
    const longStatus = context.view('uint32', 2);
    const unsupportedStatus = context.view('uint32', 1);
    const aliasedDepth = makeGPURasterBand(output.depth, props.grid);
    const cases: [Partial<typeof props>, string][] = [
      [{mode: 'flow' as never}, "mode must be 'connected-stage' or 'hand'"],
      [{grid: undefined as never}, 'grid must provide six affine coefficients'],
      [{grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers'],
      [
        {grid: {...props.grid, affine: [1, 0, NaN, 0, -1, 0]}},
        'grid affine must be six finite values'
      ],
      [{elevation: undefined as never}, 'elevation must provide a raster band with storage'],
      [{elevation: {...props.elevation, id: ''}}, 'elevation.id must be nonempty'],
      [
        {elevation: {...props.elevation, scale: Number.MAX_VALUE}},
        'elevation.scale must be a finite number'
      ],
      [
        {elevation: {...props.elevation, offset: Number.MAX_VALUE}},
        'elevation.offset must be a finite number'
      ],
      [{parameters: wrongFormat}, 'parameters must be packed, uint32-aligned float32'],
      [{parameters: context.view('float32', 2)}, 'parameters must have 1 rows'],
      [{sourceMask: shortMask}, 'sourceMask must have 6 rows'],
      [{barrierMask: shortMask}, 'barrierMask must have 6 rows'],
      [{connectivity: 6 as never}, 'connectivity must be 4 or 8'],
      [{maximumIterations: 0}, 'maximumIterations must be an integer in [1, 64]'],
      [{maximumIterations: 65}, 'maximumIterations must be an integer in [1, 64]'],
      [{output: undefined as never}, 'output must provide wetExtent, depth, validity and status'],
      [{output: {...output, status: undefined as never}}, 'output.status must provide complete'],
      [{output: {...output, depth: undefined as never}}, 'output.depth must be one packed view'],
      [{output: {...output, validity: shortMask}}, 'output.validity must have 6 rows'],
      [
        {output: {...output, status: {...output.status, complete: longStatus}}},
        'output.status.complete must have 1 rows'
      ],
      [
        {
          output: {
            ...output,
            status: {...output.status, overflow: unsupportedStatus}
          } as typeof output
        },
        'output.status.overflow has no writer'
      ],
      [
        {output: {...output, validity: output.wetExtent}},
        'output.validity must use a separate output buffer'
      ],
      [
        {elevation: aliasedDepth},
        'outputs must not share buffers with inputs: output.depth conflicts with elevation.storage.values'
      ]
    ];
    const before = getAuditResourceCounts(context);
    for (const [changes, message] of cases) {
      expect(() => addTerrainStaticInundationRecipe(context.graph, {...props, ...changes})).toThrow(
        `${ID} ${message}`
      );
      expect(getAuditResourceCounts(context)).toEqual(before);
    }
    const streams = context.view('uint32', 6);
    const flowDirections = context.view('uint32', 6);
    const flowFractions = context.view('float32', 48);
    const handProps = {...props, mode: 'hand' as const, streams};
    expect(() => addTerrainStaticInundationRecipe(context.graph, handProps)).toThrow(
      `${ID} flowDirections and flowFractions require exactly one routing input`
    );
    expect(() =>
      addTerrainStaticInundationRecipe(context.graph, {...handProps, flowDirections, flowFractions})
    ).toThrow(`${ID} flowDirections and flowFractions require exactly one routing input`);
    expect(() =>
      addTerrainStaticInundationRecipe(context.graph, {...handProps, flowDirections: shortMask})
    ).toThrow(`${ID} flowDirections must have 6 rows`);
  } finally {
    context.device.destroy();
  }
});

it('names the recipe and foreign port before creating the preparation graph', () => {
  const context = createKernelAuditContext('inundation-owner');
  const foreign = createKernelAuditContext('inundation-foreign');
  try {
    const props = createProps(context);
    const sourceMask = foreign.view('uint32', 6);
    const before = getAuditResourceCounts(context);
    expect(() =>
      addTerrainStaticInundationRecipe(context.graph, {...props, id: 'basin', sourceMask})
    ).toThrow('basin sourceMask views must belong to the target graph');
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    foreign.device.destroy();
    context.device.destroy();
  }
});

it('declares bounded stages and an atomic source-root scatter in the portable binding budget', () => {
  const context = createKernelAuditContext('inundation-nodes');
  try {
    const props = createProps(context);
    const result = addTerrainStaticInundationRecipe(context.graph, {
      ...props,
      maximumIterations: 64
    });
    expect(result.outputs.depth).toBe(props.output.depth);
    expect(result.status.stages.map(stage => stage.stage)).toEqual([
      'connected-components',
      'static-inundation-screen'
    ]);
    expect(result.status.stages[1].status.complete).toBe(props.output.status.complete);
    const nodes = getDeclaredNodes(context);
    expect(nodes.length).toBeLessThanOrEqual(result.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${ID}-mark-source-roots`)).toContain('atomicStore(&sourceRoots');
    const threshold = sources.get(`${ID}-threshold`)!;
    expect(threshold).toContain('cell.flags & BELOW_STAGE');
    expect(threshold).toContain('KNOWN | BELOW_STAGE | DEPTH_OVERFLOW');
    expect(threshold.indexOf('KNOWN | BELOW_STAGE | DEPTH_OVERFLOW')).toBeLessThan(
      threshold.indexOf('return StageCell(stage - referenceHeight')
    );
    const publication = sources.get(`${ID}-publish`)!;
    expect(publication).toContain('converged[convergedOffset]');
    expect(publication).toContain('flags & DEPTH_OVERFLOW');
    for (const {source} of sources.getConfigurations(`${ID}-publish`)) {
      expect(getStorageBindingCount(source)).toBe(8);
    }
  } finally {
    context.device.destroy();
  }
});

it('budgets the D8 pointer snapshot for an explicit one-round HAND request', () => {
  const context = createKernelAuditContext('inundation-d8-nodes');
  try {
    const props = createProps(context);
    const result = addTerrainStaticInundationRecipe(context.graph, {
      ...props,
      mode: 'hand',
      flowDirections: context.view('uint32', 6),
      streams: context.view('uint32', 6),
      maximumIterations: 1
    });
    const nodes = getDeclaredNodes(context);
    expect(nodes.length).toBeLessThanOrEqual(result.estimatedCommandNodeCount);
    expect(
      getParsedKernelSources(nodes).has(`${ID}-internal-watersheds-pointer-round-0-snapshot`)
    ).toBe(true);
  } finally {
    context.device.destroy();
  }
});
