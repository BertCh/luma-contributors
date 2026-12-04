// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  getGPUTerrainRunoffEnsembleParameterValues,
  GPUTerrainRunoffEnsemble,
  GPU_TERRAIN_RUNOFF_ENSEMBLE_MAXIMUM_WORLD_COUNT,
  type GPUTerrainRunoffEnsembleProps
} from '../../../src/gpu-terrain/surface-runoff/scenario-evaluator/scenario-ensemble/index';
import {
  createKernelAuditContext,
  recordShaderModules
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  CELL_COUNT,
  FIXTURE_GRID,
  WORLD_FIXTURES,
  createRunoffSummary,
  createRunoffTerrain,
  createRunoffWorld,
  createShallowWaterWorld,
  type RunoffEnsembleTestAllocate
} from './runoff-ensemble-fixture';
import {foldRunoffCheckpoints, getClosedBasinDepth} from './runoff-ensemble-reference';

function makeDeclarationFixture() {
  const context = createKernelAuditContext('runoff-ensemble');
  const allocate: RunoffEnsembleTestAllocate = (name, format, length) =>
    context.graph.createDataView(
      context.graph.importBuffer({
        id: name,
        usage: Buffer.STORAGE,
        byteLength: length * (format === 'float32x2' ? 8 : 4)
      }),
      {format, length}
    );
  const worlds = WORLD_FIXTURES.map((fixture, index) =>
    createRunoffWorld(allocate, FIXTURE_GRID, `world-${index}`, fixture)
  );
  const props = {
    grid: FIXTURE_GRID,
    elevation: createRunoffTerrain(allocate),
    ...createRunoffSummary(allocate),
    timeStepping: 'fixed',
    stepCount: 1,
    worlds
  } as const satisfies GPUTerrainRunoffEnsembleProps;
  return {context, allocate, props};
}

it('folds only usable accepted depths with a per-cell denominator and strict threshold', () => {
  const first = {
    complete: 1,
    depth: [0.625, 0.375, 0.25, 2],
    depthRemainder: [0, 0, 0.125, 0],
    validity: [1, 1, 1, 0]
  };
  const second = {
    complete: 1,
    depth: [0.125, 0.625, 0.5, 3],
    depthRemainder: [0, 0, 0, 0],
    validity: [1, 0, 1, 0]
  };
  const refused = {...first, complete: 0, depth: [5, 5, 5, 5], validity: [1, 1, 1, 1]};
  const expected = {
    validCount: [2, 1, 2, 0],
    validity: [1, 1, 1, 0],
    exceedanceProbability: [0.5, 0, 0.5, NaN],
    complete: 0,
    invalidCount: 1
  };
  expect(foldRunoffCheckpoints([first, refused, second], 4, 0.375)).toEqual(expected);
  expect(foldRunoffCheckpoints([second, refused, first], 4, 0.375)).toEqual(expected);
  expect(foldRunoffCheckpoints([first], 4, NaN)).toEqual({
    validCount: [1, 1, 1, 0],
    validity: [0, 0, 0, 0],
    exceedanceProbability: [NaN, NaN, NaN, NaN],
    complete: 0,
    invalidCount: 0
  });
  expect(getClosedBasinDepth(0.5, 1 / 32, 2, 0)).toBe(0.5625);
  expect(getClosedBasinDepth(0.375, 1 / 32, 0.5, 0.5)).toBe(0.375);
});

it('distinguishes positive, zero and negative sub-ulp depth corrections at the threshold', () => {
  const checkpoint = {
    complete: 1,
    depth: [1, 1, 1],
    depthRemainder: [2 ** -25, 0, -(2 ** -25)],
    validity: [1, 1, 1]
  };
  expect(checkpoint.depthRemainder.map(remainder => Math.fround(1 + remainder))).toEqual([1, 1, 1]);
  expect(foldRunoffCheckpoints([checkpoint], 3, 1)).toEqual({
    validCount: [1, 1, 1],
    validity: [1, 1, 1],
    exceedanceProbability: [1, 0, 0],
    complete: 1,
    invalidCount: 0
  });
});

it('captures the elevation discriminant and view once', () => {
  const {context, props} = makeDeclarationFixture();
  let kindReads = 0;
  let valueReads = 0;
  try {
    const elevation = {
      ...props.elevation,
      storage: {
        get kind(): 'buffer' {
          kindReads++;
          return 'buffer';
        },
        get values() {
          valueReads++;
          return props.elevation.storage.values;
        }
      }
    };
    const ensemble = new GPUTerrainRunoffEnsemble({...props, elevation});
    ensemble.getCommandNodes(context.graph);
    expect([kindReads, valueReads]).toEqual([1, 1]);
  } finally {
    context.device.destroy();
  }
});

it('validates the one-word threshold packer in float32', () => {
  expect(getGPUTerrainRunoffEnsembleParameterValues(0.375)).toEqual(Float32Array.of(0.375));
  for (const threshold of [-1, NaN, Infinity, 1e40]) {
    expect(() => getGPUTerrainRunoffEnsembleParameterValues(threshold)).toThrow(
      /^terrain-runoff-ensemble depthThreshold must be a finite number in \[0, Infinity\]/
    );
  }
});

it('refuses invalid worlds, rebinding layouts, summary ports and expanded command budgets', () => {
  const {context, allocate, props} = makeDeclarationFixture();
  const {graph} = context;
  const [first, second] = props.worlds;
  const offsetParameters = graph.createDataView(
    graph.importBuffer({
      id: 'offset-parameters',
      byteLength: 256 + first.parameters.rowByteLength * first.parameters.length,
      usage: Buffer.STORAGE
    }),
    {format: 'float32', length: first.parameters.length, byteOffset: 256}
  );
  const noStorage = graph.createDataView(
    graph.importBuffer({id: 'no-storage', byteLength: CELL_COUNT * 4, usage: Buffer.COPY_DST}),
    {format: 'uint32', length: CELL_COUNT}
  );
  const validate = (input: unknown, message: RegExp) =>
    expect(() => new GPUTerrainRunoffEnsemble(input as GPUTerrainRunoffEnsembleProps)).toThrow(
      message
    );
  try {
    validate(
      {...props, solver: 'unknown'},
      /^terrain-runoff-ensemble solver must be surface or shallow-water/
    );
    validate(
      {...props, maximumIterations: 1},
      /^terrain-runoff-ensemble maximumIterations requires solver shallow-water/
    );
    validate(
      {...props, maximumRetries: 1},
      /^terrain-runoff-ensemble maximumRetries requires solver shallow-water/
    );
    validate({...props, worlds: null}, /^terrain-runoff-ensemble worlds must be an array/);
    for (const length of [0, GPU_TERRAIN_RUNOFF_ENSEMBLE_MAXIMUM_WORLD_COUNT + 1]) {
      validate(
        {...props, worlds: Array(length)},
        /^terrain-runoff-ensemble worlds\.length .*\[1, 128\]/
      );
    }
    validate({...props, worlds: [undefined]}, /^terrain-runoff-ensemble worlds\[0\] must supply/);
    validate({...props, grid: null}, /^terrain-runoff-ensemble grid must supply raster metadata/);
    validate(
      {...props, grid: {...props.grid, affine: undefined}},
      /^terrain-runoff-ensemble grid\.affine must contain six finite values/
    );
    validate(
      {...props, elevation: null},
      /^terrain-runoff-ensemble elevation must supply a buffer raster band/
    );
    validate(
      {...props, elevation: {...props.elevation, storage: {kind: 'texture'}}},
      /^terrain-runoff-ensemble elevation\.storage must be a buffer/
    );
    validate(
      {...props, elevation: {...props.elevation, storage: undefined}},
      /^terrain-runoff-ensemble elevation\.storage must be a buffer/
    );
    for (const values of [undefined, 1, {}]) {
      validate(
        {...props, elevation: {...props.elevation, storage: {kind: 'buffer', values}}},
        /^terrain-runoff-ensemble elevation\.storage\.values must be a graph data view/
      );
    }
    validate(
      {...props, stepCount: -1},
      /^terrain-runoff-ensemble worlds\[0\] stepCount .*\[0, 256\]/
    );
    validate(
      {...props, solver: 'shallow-water'},
      /^terrain-runoff-ensemble worlds\[0\] state\.momentum must be a view/
    );
    validate(
      {...props, depthThreshold: allocate('three-thresholds', 'float32', 3)},
      /^terrain-runoff-ensemble depthThreshold must have 1 rows/
    );
    validate(
      {...props, depthThreshold: allocate('integer-threshold', 'uint32', 1)},
      /^terrain-runoff-ensemble depthThreshold must be .*float32/
    );
    validate(
      {...props, worlds: [{...first, parameters: offsetParameters}]},
      /^terrain-runoff-ensemble worlds\[0\]\.parameters\.byteOffset must be 0/
    );
    validate(
      {...props, output: null},
      /^terrain-runoff-ensemble output must supply the exceedance views/
    );
    for (const status of [null, 1]) {
      validate(
        {...props, output: {...props.output, status}},
        /^terrain-runoff-ensemble output\.status must supply complete and invalidCount/
      );
      validate(
        {...props, worlds: [{...first, output: {...first.output, status}}]},
        /^terrain-runoff-ensemble worlds\[0\]\.output\.status must supply/
      );
    }
    validate(
      {...props, output: {...props.output, validCount: noStorage}},
      /^terrain-runoff-ensemble output\.validCount must use Buffer\.STORAGE/
    );
    validate(
      {
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, convergence: props.output.status.complete}
        }
      },
      /^terrain-runoff-ensemble output\.status.*convergence/
    );
    validate(
      {...props, worlds: [{...first, state: null}]},
      /^terrain-runoff-ensemble worlds\[0\]\.state must supply/
    );
    validate(
      {...props, worlds: [{...first, output: null}]},
      /^terrain-runoff-ensemble worlds\[0\]\.output must supply/
    );
    for (const massBalance of [null, 1]) {
      validate(
        {
          ...props,
          worlds: [
            {...first, output: {...first.output, status: {...first.output.status, massBalance}}}
          ]
        },
        /^terrain-runoff-ensemble worlds\[0\]\.output\.status\.massBalance must supply/
      );
    }
    validate(
      {...props, worlds: [first, {...second, state: {...second.state, depth: first.state.depth}}]},
      /^terrain-runoff-ensemble worlds\[1\]\.state\.depth must use a distinct buffer; conflicts with worlds\[0\]\.state\.depth/
    );
    validate(
      {...props, worlds: [first, {...second, parameters: first.parameters}]},
      /^terrain-runoff-ensemble worlds\[1\]\.parameters must use a distinct buffer; conflicts with worlds\[0\]\.parameters/
    );
    validate(
      {...props, output: {...props.output, exceedanceProbability: first.state.depth}},
      /^terrain-runoff-ensemble output\.exceedanceProbability must use a distinct buffer; conflicts with worlds\[0\]\.state\.depth/
    );
    validate(
      {
        ...props,
        worlds: [{...first, state: {...first.state, depth: props.elevation.storage.values}}]
      },
      /^terrain-runoff-ensemble worlds\[0\] state\.depth must use a distinct physical buffer/
    );
    validate(
      {
        ...props,
        stepCount: 256,
        worlds: Array.from({length: 7}, (_, index) =>
          createRunoffWorld(allocate, FIXTURE_GRID, `budget-${index}`, WORLD_FIXTURES[0])
        )
      },
      /^terrain-runoff-ensemble estimated command node count .*32768/
    );
  } finally {
    context.device.destroy();
  }
});

it('declares one rebound model and preserves the captured world order and port identities', () => {
  const {context, allocate, props} = makeDeclarationFixture();
  try {
    const worlds = WORLD_FIXTURES.map((fixture, index) =>
      createShallowWaterWorld(allocate, FIXTURE_GRID, `shallow-${index}`, fixture)
    );
    const first = worlds[0];
    const originalComplete = first.output.status.complete;
    const ensemble = new GPUTerrainRunoffEnsemble({...props, solver: 'shallow-water', worlds});
    worlds.reverse();
    first.output.status.complete = allocate('ignored-complete', 'uint32', 1);
    const nodes = ensemble.getCommandNodes(context.graph);
    expect(nodes.map(node => node.id)).toEqual([
      'terrain-runoff-ensemble-forward',
      'terrain-runoff-ensemble-reset-fold',
      'terrain-runoff-ensemble-fold-world-0',
      'terrain-runoff-ensemble-fold-world-1',
      'terrain-runoff-ensemble-fold-world-2',
      'terrain-runoff-ensemble-publish-fold'
    ]);
    expect(nodes[0].type).toBe('copy');
    expect(nodes[0].workload?.commandCount).toBeGreaterThan(3);
    expect(
      nodes.reduce((count, node) => count + (node.workload?.commandCount ?? 1), 0)
    ).toBeLessThanOrEqual(ensemble.estimatedCommandNodeCount);
    expect(nodes[2].resources).toContainEqual(
      expect.objectContaining({buffer: originalComplete, usage: 'storage-read'})
    );
    const shaders = new Map<string, string>();
    recordShaderModules([nodes[1], nodes[2], nodes[5]], module => {
      shaders.set(module.nodeId, module.source);
    });
    expect(shaders.get(nodes[1].id)).toContain('counts[cell + 1u] = 0u');
    expect(shaders.get(nodes[2].id)).toContain('complete[completeOffset] != 1u');
    expect(shaders.get(nodes[2].id)).toContain('addRunoffChange(depthWords, -threshold)');
    expect(shaders.get(nodes[2].id)).toContain('difference.x == 0.0 && difference.y > 0.0');
    expect(shaders.get(nodes[5].id)).toContain('f32(counts[cell + 1u]) / f32(denominator)');
  } finally {
    context.device.destroy();
  }
});

it('releases allocated batch descriptors after setup fails and retries a failed model disposal', () => {
  const {context, props} = makeDeclarationFixture();
  const ensemble = new GPUTerrainRunoffEnsemble(props);
  const initialError = new Error('second descriptor allocation failed');
  const cleanupError = new Error('compiled model destruction failed');
  const compiled = new GPUCommandGraph(context.device).compile();
  const destroyModel = vi
    .spyOn(compiled, 'destroy')
    .mockImplementationOnce(() => {
      throw cleanupError;
    })
    .mockImplementationOnce(() => {
      throw cleanupError;
    });
  // Only the inner compiler is stubbed. The rebinder allocates and releases real NullDevice
  // descriptor buffers through the production callback.
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockReturnValue(compiled);
  const descriptors: Buffer[] = [];
  const createBuffer = context.device.createBuffer.bind(context.device);
  const allocation = vi.spyOn(context.device, 'createBuffer').mockImplementation(options => {
    const id = 'id' in options ? options.id : undefined;
    if (id === `${ensemble.id}-batch-1`) throw initialError;
    const buffer = createBuffer(options);
    if (id === `${ensemble.id}-batch-0`) descriptors.push(buffer);
    return buffer;
  });
  try {
    const [forward] = ensemble.getCommandNodes(context.graph);
    expect(() => forward.compile({device: context.device})).toThrow(initialError);
    expect(destroyModel).toHaveBeenCalledTimes(1);
    expect(descriptors).toHaveLength(1);
    expect(descriptors[0].destroyed).toBe(true);
    expect(() => ensemble.destroy()).toThrow(/terrain-runoff-ensemble resource cleanup failed/);
    expect(destroyModel).toHaveBeenCalledTimes(2);
    expect(() => ensemble.destroy()).not.toThrow();
    expect(destroyModel).toHaveBeenCalledTimes(3);
    expect(() => ensemble.destroy()).not.toThrow();
    expect(destroyModel).toHaveBeenCalledTimes(3);
  } finally {
    compile.mockRestore();
    destroyModel.mockRestore();
    allocation.mockRestore();
    compiled.destroy();
    for (const buffer of descriptors) if (!buffer.destroyed) buffer.destroy();
    context.device.destroy();
  }
});
