// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  GPUDirtyRegionInvalidation,
  getGPUDirtyRegionInvalidationParameterValues,
  type GPUDirtyRegionInvalidationProps
} from '../../../src/analysis-core/dirty-region/index';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {referenceDirtyRegion, referenceRasterChain} from './dirty-region-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function makeProps(graph: GPUCommandGraph, width = 10, height = 9) {
  const cellCount = width * height;
  const tileCount = Math.ceil(width / 8) * Math.ceil(height / 8);
  const stage = (stageIndex: number) => {
    const cacheBuffer = graph.importBuffer({
      id: `cache-${stageIndex}`,
      byteLength: cellCount * 4,
      usage: Buffer.STORAGE
    });
    return {
      radius: stageIndex,
      bindings: [
        {
          name: 'cacheValues',
          view: graph.createDataView(cacheBuffer, {format: 'uint32', length: cellCount}),
          kind: 'raster' as const,
          access: 'read_write' as const
        }
      ],
      source: `fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  cacheValues[cacheValuesOffset + cellIndex] = column + row;
}`
    };
  };
  const stageOutput = (stageIndex: number) => ({
    pixelBounds: createTransientView(graph, `bounds-${stageIndex}`, 'uint32', 4),
    tileMask: createTransientView(graph, `mask-${stageIndex}`, 'uint32', tileCount),
    status: {count: createTransientView(graph, `count-${stageIndex}`, 'uint32', 1)}
  });
  return {
    width,
    height,
    parameters: createTransientView(graph, 'parameters', 'uint32', 5),
    stages: [stage(0), stage(1)],
    output: {
      stages: [stageOutput(0), stageOutput(1)],
      status: {
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)
      }
    }
  } satisfies GPUDirtyRegionInvalidationProps;
}

it('guards dimensions, stage counts, parameter shape and missing output maps', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  expect(() => new GPUDirtyRegionInvalidation({...props, width: 0})).toThrow(
    /^dirty-region-invalidation width must be an integer in \[1, 33554432\]/
  );
  expect(() => new GPUDirtyRegionInvalidation({...props, height: 2.5})).toThrow(
    /^dirty-region-invalidation height must be an integer in \[1, 33554432\]/
  );
  expect(() => new GPUDirtyRegionInvalidation({...props, width: 8192, height: 8192})).toThrow(
    /^dirty-region-invalidation width \* height cells must be at most 33554432/
  );
  for (const stages of [[], Array(65).fill(props.stages[0])]) {
    expect(() => new GPUDirtyRegionInvalidation({...props, stages})).toThrow(
      /^dirty-region-invalidation stages.length must be an integer in \[1, 64\]/
    );
  }
  expect(
    () => new GPUDirtyRegionInvalidation({...props, parameters: props.output.status.complete})
  ).toThrow(/^dirty-region-invalidation parameters must have 5 rows/);
  const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 5);
  expect(
    () =>
      new GPUDirtyRegionInvalidation({
        ...props,
        parameters: wrongFormat as unknown as typeof props.parameters
      })
  ).toThrow(/^dirty-region-invalidation parameters must be packed, uint32-aligned uint32/);
  expect(
    () =>
      new GPUDirtyRegionInvalidation({
        ...props,
        output: {...props.output, stages: []}
      })
  ).toThrow(/^dirty-region-invalidation output\.stages\.length must equal stages\.length \(2\)/);
});

it('guards stage radius, WGSL input and cache binding shape and access', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const [stage, nextStage] = props.stages;
  const [binding] = stage.bindings;
  const makeContributor = (changes: Partial<GPUDirtyRegionInvalidationProps['stages'][number]>) =>
    new GPUDirtyRegionInvalidation({...props, stages: [{...stage, ...changes}, nextStage]});

  expect(() => makeContributor({radius: 11})).toThrow(
    /^dirty-region-invalidation stages\[0\]\.radius.*\[0, 10\]/
  );
  expect(() => makeContributor({source: '   '})).toThrow(
    /^dirty-region-invalidation stages\[0\]\.source/
  );
  expect(() => makeContributor({bindings: Array(8).fill(binding)})).toThrow(
    /^dirty-region-invalidation stages\[0\]\.bindings\.length.*\[1, 7\]/
  );
  expect(() => makeContributor({bindings: [{...binding, access: 'read'}]})).toThrow(
    /^dirty-region-invalidation stages\[0\]\.bindings must have at least one read_write raster cache/
  );
  expect(() => makeContributor({bindings: [{...binding, view: props.parameters}]})).toThrow(
    /^dirty-region-invalidation stages\[0\]\.bindings\[0\]\.view must have 90 rows/
  );
  const transientCache = createTransientView(graph, 'transient-cache', 'uint32', 90);
  expect(() => makeContributor({bindings: [{...binding, view: transientCache}]})).toThrow(
    /^dirty-region-invalidation stages\[0\]\.bindings\[0\]\.view must use an imported persistent raster cache/
  );
  expect(() => makeContributor({bindings: [{...binding, name: 'dirtyBounds'}]})).toThrow(
    /^dirty-region-invalidation stages\[0\]\.bindings .*collide at dirtyBounds/
  );
  for (const name of ['any', 'vec4', 'array']) {
    expect(() => makeContributor({bindings: [{...binding, name}]})).toThrow(
      `dirty-region-invalidation stages[0].bindings[0].name must not shadow a generated WGSL builtin (${name})`
    );
  }
  expect(() =>
    makeContributor({bindings: [binding, {...binding, name: 'inPlace', access: 'read'}]})
  ).toThrow(
    /^dirty-region-invalidation stages\[0\]\.bindings\[0\] must not share a buffer with read-only stages\[0\]\.bindings\[1\]/
  );
  expect(() =>
    makeContributor({bindings: [{...binding, view: nextStage.bindings[0].view}]})
  ).toThrow(/^dirty-region-invalidation .*stages\[0\]\.bindings\[0\].*stages\[1\]\.bindings\[0\]/);
});

it('requires full-grid reads while permitting a one-word auxiliary threshold', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph, 19, 17);
  const [stage, nextStage] = props.stages;
  const threshold = createTransientView(graph, 'threshold', 'float32', 1);
  const read = {name: 'threshold', view: threshold, access: 'read' as const};
  expect(
    () =>
      new GPUDirtyRegionInvalidation({
        ...props,
        stages: [{...stage, bindings: [...stage.bindings, {...read, kind: 'raster'}]}, nextStage]
      })
  ).toThrow(/^dirty-region-invalidation stages\[0\]\.bindings\[1\]\.view must have 323 rows/);
  expect(
    () =>
      new GPUDirtyRegionInvalidation({
        ...props,
        stages: [{...stage, bindings: [...stage.bindings, {...read, kind: 'auxiliary'}]}, nextStage]
      })
  ).not.toThrow();
});

it('refuses the backward cache dependency that goes stale after edits in two tiles', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const {width, height} = props;
  const source = new Uint32Array(width * height);
  const incremental = {first: source.slice(), second: source.slice()};
  const full = {first: source.slice(), second: source.slice()};
  const wholeGrid = Array<number>(source.length).fill(1);
  function replay(caches: typeof incremental, visited: readonly number[]) {
    for (const [index, flag] of visited.entries()) {
      if (flag) caches.first[index] = caches.second[index];
    }
    for (const [index, flag] of visited.entries()) {
      if (flag) caches.second[index] = source[index];
    }
  }
  for (const column of [0, 8]) {
    source[column] = 1;
    const {stages} = referenceDirtyRegion(width, height, [0, 0], [column, 0, column + 1, 1]);
    replay(incremental, stages[0].visited);
    replay(full, wholeGrid);
  }
  expect(incremental.first[0]).toBe(0);
  expect(full.first[0]).toBe(1);

  const [firstStage, secondStage] = props.stages;
  const input = createTransientView(graph, 'two-edit-input', 'uint32', source.length);
  const pointwiseCopy = `fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  cacheValues[cacheValuesOffset + cellIndex] = inputValues[inputValuesOffset + cellIndex];
}`;
  const read = {name: 'inputValues', access: 'read' as const, kind: 'raster' as const};
  const stages = [
    {
      ...firstStage,
      source: pointwiseCopy,
      bindings: [firstStage.bindings[0], {...read, view: secondStage.bindings[0].view}]
    },
    {
      ...secondStage,
      radius: 0,
      source: pointwiseCopy,
      bindings: [secondStage.bindings[0], {...read, view: input}]
    }
  ];
  expect(() => new GPUDirtyRegionInvalidation({...props, stages})).toThrow(
    /^dirty-region-invalidation stages\[0\]\.bindings\[1\]\.view must not overlap a cache written by later stages\[1\]\.bindings\[0\]\.view/
  );
  expect(
    () => new GPUDirtyRegionInvalidation({...props, stages: [...stages].reverse()})
  ).not.toThrow();

  const packedCache = graph.importBuffer({
    id: 'packed-cache',
    byteLength: 2 * source.byteLength,
    usage: Buffer.STORAGE
  });
  const laterCache = graph.createDataView(packedCache, {
    format: 'uint32',
    length: source.length,
    byteOffset: source.byteLength
  });
  const disjointRead = graph.createDataView(packedCache, {format: 'uint32', length: source.length});
  expect(
    () =>
      new GPUDirtyRegionInvalidation({
        ...props,
        stages: [
          {...stages[0], bindings: [firstStage.bindings[0], {...read, view: disjointRead}]},
          {
            ...stages[1],
            bindings: [
              {...secondStage.bindings[0], view: laterCache},
              {...read, view: input}
            ]
          }
        ]
      })
  ).not.toThrow();
  const overlappingRead = graph.createDataView(packedCache, {
    format: 'uint32',
    length: source.length,
    byteOffset: 4
  });
  expect(
    () =>
      new GPUDirtyRegionInvalidation({
        ...props,
        stages: [
          {...stages[0], bindings: [firstStage.bindings[0], {...read, view: overlappingRead}]},
          {
            ...stages[1],
            bindings: [
              {...secondStage.bindings[0], view: laterCache},
              {...read, view: input}
            ]
          }
        ]
      })
  ).toThrow(/must not overlap a cache written by later stages\[1\]/);
});

it('refuses parameter and cache wrappers of the same native storage', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const [stage, nextStage] = props.stages;
  const bufferProps = {byteLength: 90 * 4, usage: Buffer.STORAGE};
  const parameterBuffer = device.createBuffer(bufferProps);
  const cacheBuffer = device.createBuffer(bufferProps);
  const nativeHandle = {};
  Object.defineProperty(parameterBuffer, 'handle', {value: nativeHandle});
  Object.defineProperty(cacheBuffer, 'handle', {value: nativeHandle});
  try {
    const parameters = importGraphBuffer(graph, 'aliased-parameters', parameterBuffer, 'uint32', 5);
    const cache = importGraphBuffer(graph, 'aliased-cache', cacheBuffer, 'uint32', 90);
    expect(
      () =>
        new GPUDirtyRegionInvalidation({
          ...props,
          parameters,
          stages: [{...stage, bindings: [{...stage.bindings[0], view: cache}]}, nextStage]
        })
    ).toThrow(
      /^dirty-region-invalidation parameters and stages\[0\]\.bindings\[0\] must use one graph handle for the same writable physical buffer/
    );
  } finally {
    cacheBuffer.destroy();
    parameterBuffer.destroy();
  }
});

it('guards output lengths, duplicate destinations, and unwritten status views', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const [stage, nextStage] = props.output.stages;
  const makeContributor = (changes: Partial<typeof stage>) =>
    new GPUDirtyRegionInvalidation({
      ...props,
      output: {...props.output, stages: [{...stage, ...changes}, nextStage]}
    });
  expect(() => makeContributor({tileMask: props.parameters})).toThrow(
    /^dirty-region-invalidation output\.stages\[0\]\.tileMask must have 4 rows/
  );
  expect(() => makeContributor({pixelBounds: props.parameters})).toThrow(
    /^dirty-region-invalidation output\.stages\[0\]\.pixelBounds must have 4 rows/
  );
  expect(() => makeContributor({status: {count: stage.tileMask}})).toThrow(
    /^dirty-region-invalidation output\.stages\[0\]\.status\.count must have 1 rows/
  );
  expect(() => makeContributor({tileMask: stage.pixelBounds})).toThrow(
    /^dirty-region-invalidation output\.stages\[0\]\.tileMask must not share a buffer with read-only output\.stages\[0\]\.pixelBounds/
  );
  const unsupportedStatus = {...props.output.status, overflow: stage.status.count};
  expect(
    () =>
      new GPUDirtyRegionInvalidation({
        ...props,
        output: {...props.output, status: unsupportedStatus}
      })
  ).toThrow(
    /^dirty-region-invalidation output\.status\.overflow has no writer; supported fields: complete, invalidCount/
  );
  expect(() =>
    new GPUDirtyRegionInvalidation(props).getCommandNodes(new GPUCommandGraph(device))
  ).toThrow(/^dirty-region-invalidation views must belong to the target graph/);
});

it('names missing nested ports and malformed stage declarations at the caller boundary', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const [stage, nextStage] = props.stages;
  const [stageOutput, nextStageOutput] = props.output.stages;
  const [binding] = stage.bindings;
  const emptyRead = createTransientView(graph, 'empty-read', 'uint32', 0);
  const aliasedBounds = graph.createDataView(props.parameters.buffer, {
    format: 'uint32',
    length: 4
  });
  const withStage = (change: object) => ({stages: [{...stage, ...change}, nextStage]});
  const withStageOutput = (change: object) => ({
    output: {...props.output, stages: [{...stageOutput, ...change}, nextStageOutput]}
  });
  const cases: [object, RegExp][] = [
    [{stages: undefined}, /^dirty-region-invalidation stages must be an ordered array/],
    [
      {output: undefined},
      /^dirty-region-invalidation output must supply the stage outputs and status/
    ],
    [
      {output: {...props.output, stages: undefined}},
      /^dirty-region-invalidation output\.stages must be an ordered array/
    ],
    [
      {output: {...props.output, status: undefined}},
      /^dirty-region-invalidation output\.status must supply complete and invalidCount/
    ],
    [
      {stages: [undefined, nextStage]},
      /^dirty-region-invalidation stages\[0\] must supply a raster stage/
    ],
    [
      withStage({bindings: undefined}),
      /^dirty-region-invalidation stages\[0\]\.bindings must be an array/
    ],
    [
      withStage({bindings: [undefined]}),
      /^dirty-region-invalidation stages\[0\]\.bindings\[0\] must supply a raster binding/
    ],
    [
      withStage({bindings: [{...binding, access: 'atomic'}]}),
      /^dirty-region-invalidation stages\[0\]\.bindings\[0\]\.access must be read or read_write/
    ],
    [
      withStage({bindings: [{...binding, kind: 'auxiliary'}]}),
      /^dirty-region-invalidation stages\[0\]\.bindings\[0\]\.kind must be raster or a read-only auxiliary/
    ],
    [
      withStage({
        bindings: [binding, {name: 'emptyRead', view: emptyRead, kind: 'auxiliary', access: 'read'}]
      }),
      /^dirty-region-invalidation stages\[0\]\.bindings\[1\]\.view\.length must be an integer in \[1, 4294967295\]/
    ],
    [
      {output: {...props.output, stages: [undefined, nextStageOutput]}},
      /^dirty-region-invalidation output\.stages\[0\] must supply a stage output/
    ],
    [
      withStageOutput({status: undefined}),
      /^dirty-region-invalidation output\.stages\[0\]\.status must supply count/
    ],
    [
      withStageOutput({
        status: {...stageOutput.status, overflow: props.output.status.invalidCount}
      }),
      /^dirty-region-invalidation output\.stages\[0\]\.status\.overflow has no writer; supported fields: count/
    ],
    [
      withStageOutput({pixelBounds: aliasedBounds}),
      /^dirty-region-invalidation outputs must not share buffers with inputs: output\.stages\[0\]\.pixelBounds conflicts with parameters/
    ]
  ];
  for (const [overrides, message] of cases) {
    expect(() => new GPUDirtyRegionInvalidation({...props, ...overrides})).toThrow(message);
  }
});

it('snapshots validated fields and declares one indirect 64-lane raster dispatch per stage', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const contributor = new GPUDirtyRegionInvalidation(props);
  props.width = 1;
  props.stages[1].radius = 8;
  props.stages[1].source = 'unusable WGSL';
  props.stages[1].bindings[0].name = 'changedBinding';
  props.output.stages.length = 0;

  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(8);
  expect(
    nodes
      .filter(node => node.type === 'compute' && node.condition?.source === 'gpu')
      .map(({id}) => id)
  ).toEqual([
    'dirty-region-invalidation-stage-0-recompute',
    'dirty-region-invalidation-stage-1-recompute'
  ]);
  const parsed = getParsedKernelSources(nodes);
  expect(parsed.size).toBe(8);
  expect(parsed.constantsById.get('dirty-region-invalidation-stage-1-bounds')).toMatchObject({
    RASTER_WIDTH: 10,
    INFLUENCE_RADIUS: 1
  });
  const raster = parsed.get('dirty-region-invalidation-stage-1-recompute');
  expect(raster).toContain('@workgroup_size(64)');
  expect(raster).toContain('workgroupIndex >= tileExtent.x * tileExtent.y');
  expect(raster).toContain('cacheValues[cacheValuesOffset + cellIndex]');
  expect(raster).not.toContain('changedBinding');
});

it('packs half-open bounds and rejects malformed parameter words', () => {
  expect(Array.from(getGPUDirtyRegionInvalidationParameterValues([1, 2, 3, 4], 2))).toEqual([
    1, 2, 3, 4, 2
  ]);
  expect(Array.from(getGPUDirtyRegionInvalidationParameterValues([3, 2, 3, 7]))).toEqual([
    3, 2, 3, 7, 0
  ]);
  expect(() => getGPUDirtyRegionInvalidationParameterValues([-1, 0, 2, 2])).toThrow(
    /^dirty-region-invalidation pixelBounds.minimumColumn must be an integer in \[0, 4294967295\]/
  );
  expect(() => getGPUDirtyRegionInvalidationParameterValues([2, 0, 1, 2])).toThrow(
    /^dirty-region-invalidation pixelBounds must have ordered half-open edges/
  );
  const incomplete = [0, 0, 1] as unknown as Parameters<
    typeof getGPUDirtyRegionInvalidationParameterValues
  >[0];
  expect(() => getGPUDirtyRegionInvalidationParameterValues(incomplete)).toThrow(
    /^dirty-region-invalidation pixelBounds must contain four half-open edges/
  );
  expect(() => getGPUDirtyRegionInvalidationParameterValues([0, 0, 1, 1], 64)).toThrow(
    /^dirty-region-invalidation firstStage must be an integer in \[0, 63\]/
  );
});

it('derives an exact downstream halo without expanding from tile-rounded bounds', () => {
  const {stages} = referenceDirtyRegion(19, 17, [1, 1, 0], [6, 7, 7, 8]);
  expect(stages.map(stage => stage.pixelBounds)).toEqual([
    [5, 6, 8, 9],
    [4, 5, 9, 10],
    [4, 5, 9, 10]
  ]);
  expect(stages.map(stage => stage.count)).toEqual([2, 4, 4]);
  expect(stages[0].tileMask).toEqual([1, 0, 0, 1, 0, 0, 0, 0, 0]);
  expect(stages[1].tileMask).toEqual([1, 1, 0, 1, 1, 0, 0, 0, 0]);
  expect(
    referenceDirtyRegion(19, 17, [3, 1, 0], [8, 8, 8, 12]).stages.map(stage => stage.count)
  ).toEqual([0, 0, 0]);
  expect(
    referenceDirtyRegion(19, 17, [1, 1, 0], [18, 16, 400, 400], 1).stages.map(stage => stage.count)
  ).toEqual([0, 2, 2]);
});

it('hand-checks a cross-tile impulse and clamped corner in the full raster oracle', () => {
  const values = new Float32Array(19 * 17);
  values[7 * 19 + 6] = 72;
  const impulse = referenceRasterChain(19, 17, values, 1);
  expect(impulse.mean[7 * 19 + 7]).toBe(8);
  expect(impulse.mean[7 * 19 + 8]).toBe(0);
  expect(impulse.slope[7 * 19 + 8]).toBe(4);
  expect(impulse.selection[7 * 19 + 8]).toBe(1);
  expect(impulse.selection[7 * 19 + 9]).toBe(0);
  values[16 * 19 + 18] = 72;
  expect(referenceRasterChain(19, 17, values, 1).mean[16 * 19 + 18]).toBe(32);
});

it('distinguishes paired differences from a sequential float32 Sobel sum at cutoff zero', () => {
  const constant = 1 + 2 ** -23;
  const sequential = [-1, -2, -1, 1, 2, 1].reduce(
    (sum, weight) => Math.fround(sum + Math.fround((weight * constant) / 8)),
    0
  );
  const paired = referenceRasterChain(3, 3, new Float32Array(9).fill(constant), 0);
  expect(Math.abs(sequential)).toBe(2 ** -26);
  expect(Math.abs(sequential) > 0).toBe(true);
  expect(paired.slope[4]).toBe(0);
  expect(paired.selection[4]).toBe(0);
});
