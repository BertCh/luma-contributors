// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUNestedEmptySpaceSkipTraversal,
  type GPUNestedEmptySpaceSkipTraversalProps
} from '../../../src/raster-analysis/empty-space-skip/nested-empty-space-skip/gpu-nested-empty-space-skip-traversal';
import {
  GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT,
  GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT,
  GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT
} from '../../../src/raster-analysis/empty-space-skip/nested-empty-space-skip/nested-empty-space-skip-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  createNestedSkipScene,
  traceNestedSkipDenseReference
} from './nested-empty-space-skip-reference';

const MISSING = 0xffffffff;

function createProps(graph: GPUCommandGraph): GPUNestedEmptySpaceSkipTraversalProps {
  const rayCount = 2;
  return {
    id: 'nested-skip-test',
    input: {
      dimensions: [13, 11, 9],
      bricks: createTransientView(graph, 'bricks', 'uint32x2', 33),
      brickCells: createTransientView(graph, 'cells', 'uint32', 10)
    },
    rayStarts: createTransientView(graph, 'starts', 'sint32x3', rayCount),
    rayEnds: createTransientView(graph, 'ends', 'sint32x3', rayCount),
    output: {hits: createTransientView(graph, 'hits', 'uint32x4', rayCount)}
  };
}

it('checks dense-grid first hits and simultaneous face events against hand-counted results', () => {
  const {occupied, known, partialKnown, rays} = createNestedSkipScene();
  const expected = [
    [167, 12, 1, 0],
    [168, 1, 1, 0],
    [1256, 9, 1, 0],
    [MISSING, 8, 1, 0],
    [177, 9, 1, 0],
    [64, 13, 1, 0],
    [636, 2, 1, 0],
    [1286, 1, 1, 0],
    [MISSING, 0, 1, 0],
    [MISSING, 11, 1, 0],
    [MISSING, 1, 1, 0],
    [1256, 1, 1, 0],
    [MISSING, 10, 1, 0],
    [MISSING, 0, 0, 0],
    [MISSING, 13, 1, 0],
    [177, 5, 1, 0],
    [MISSING, 22, 1, 0]
  ];
  expect(rays.map(ray => traceNestedSkipDenseReference(occupied, known, ray))).toEqual(expected);
  const partial = [...expected];
  partial[0] = [MISSING, 10, 0, 0];
  partial[5] = [MISSING, 9, 0, 0];
  partial[9] = [MISSING, 10, 0, 0];
  partial[16] = [MISSING, 16, 0, 0];
  expect(rays.map(ray => traceNestedSkipDenseReference(occupied, partialKnown, ray))).toEqual(partial);
});

it.each(['complete', 'candidateOverflow', 'overflow', 'unresolvedCount'] as const)(
  'refuses a composed input carrying only producer status.%s',
  statusField => {
    const graph = new GPUCommandGraph(createNullWebGPUDevice());
    const props = propsWithTags(graph);
    const input = {
      ...props.input,
      status: {[statusField]: createTransientView(graph, 'producer-status', 'uint32', 1)}
    };
    expect(() => new GPUNestedEmptySpaceSkipTraversal({...props, input})).toThrow(
      /^nested-empty-space-skip-traversal input\.status must be omitted/
    );
  }
);

it('rejects longitude and latitude and accepts a declared Cartesian lattice', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const longitudeLatitude = {
    ...props,
    spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'} as const
  };
  expect(() => new GPUNestedEmptySpaceSkipTraversal(longitudeLatitude)).toThrow(
    /^nested-skip-test spatialContext does not support longitude-latitude coordinates/
  );

  const lattice = {
    coordinateSpace: 'discrete-grid',
    metric: 'none',
    gridFamily: 'cartesian'
  } as const;
  expect(
    () => new GPUNestedEmptySpaceSkipTraversal({...props, spatialContext: lattice})
  ).not.toThrow();
  const hexagonalGrid = {...lattice, gridFamily: 'h3'};
  expect(
    () => new GPUNestedEmptySpaceSkipTraversal({...props, spatialContext: hexagonalGrid})
  ).toThrow(/^nested-skip-test spatialContext\.gridFamily must be 'cartesian'/);
});

it('refuses out-of-range shapes, view capacities, and per-ray budgets with named bounds', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const reject = (patch: Partial<GPUNestedEmptySpaceSkipTraversalProps>, expected: RegExp) =>
    expect(() => new GPUNestedEmptySpaceSkipTraversal({...props, ...patch})).toThrow(expected);
  const rejectInput = (patch: Partial<typeof props.input>, expected: RegExp) =>
    reject({input: {...props.input, ...patch}}, expected);
  reject(
    {input: null as unknown as typeof props.input},
    /^nested-skip-test input must supply dimensions and bricks/
  );
  reject(
    {output: null as unknown as typeof props.output},
    /^nested-skip-test output must supply hits/
  );
  rejectInput(
    {dimensions: [1, 1] as unknown as typeof props.input.dimensions},
    /^nested-skip-test input\.dimensions must have exactly 3 axes/
  );
  rejectInput(
    {dimensions: [0, 1, 1]},
    /^nested-skip-test input\.dimensions\[0\] must be an integer in \[1, 8192\]/
  );
  rejectInput(
    {dimensions: [1, 1.5, 1]},
    /^nested-skip-test input\.dimensions\[1\] must be an integer in \[1, 8192\]/
  );
  rejectInput(
    {dimensions: [1, 1, 8193]},
    /^nested-skip-test input\.dimensions\[2\] must be an integer in \[1, 8192\]/
  );
  rejectInput(
    {dimensions: [8192, 513, 1]},
    /^nested-skip-test input\.dimensions cellCount must be at most 4194304/
  );
  for (const maximumIterations of [-1, 2.5, 34]) {
    reject(
      {maximumIterations},
      /^nested-skip-test maximumIterations must be an integer in \[0, 33\]/
    );
  }
  for (const count of [0, GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT + 8]) {
    rejectInput(
      {bricks: createTransientView(graph, `bricks-${count}`, 'uint32x2', count)},
      /^nested-skip-test input\.bricks length must be an integer in \[1, 8388601\]/
    );
  }
  rejectInput(
    {bricks: createTransientView(graph, 'partial-child-block', 'uint32x2', 8)},
    /^nested-skip-test input\.bricks length must be one root plus a multiple of 8 child rows/
  );
  for (const count of [0, GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT + 1]) {
    rejectInput(
      {brickCells: createTransientView(graph, `atlas-${count}`, 'uint32', count)},
      /^nested-skip-test input\.brickCells length must be an integer in \[1, 4194304\]/
    );
  }
  reject(
    {
      rayStarts: createTransientView(
        graph,
        'too-many-rays',
        'sint32x3',
        GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT + 1
      )
    },
    /^nested-skip-test rayStarts length must be at most 1048576/
  );
});

it('refuses mismatched packed formats, ragged rays and writable aliases', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 2);
  const stridedBricks = graph.createDataView(props.input.bricks.buffer, {
    format: 'uint32x2',
    byteStride: 12,
    length: 9
  });
  const cases = [
    {
      patch: {input: {...props.input, bricks: wrongFormat as unknown as typeof props.input.bricks}},
      message: /^nested-skip-test input\.bricks must be packed, uint32-aligned uint32x2/
    },
    {
      patch: {input: {...props.input, bricks: stridedBricks}},
      message: /^nested-skip-test input\.bricks must be packed, uint32-aligned uint32x2/
    },
    {
      patch: {
        input: {...props.input, brickCells: wrongFormat as unknown as typeof props.input.brickCells}
      },
      message: /^nested-skip-test input\.brickCells must be packed, uint32-aligned uint32/
    },
    {
      patch: {rayStarts: wrongFormat as unknown as typeof props.rayStarts},
      message: /^nested-skip-test rayStarts must be packed, uint32-aligned sint32x3/
    },
    {
      patch: {rayEnds: wrongFormat as unknown as typeof props.rayEnds},
      message: /^nested-skip-test rayEnds must be packed, uint32-aligned sint32x3/
    },
    {
      patch: {output: {hits: wrongFormat as unknown as typeof props.output.hits}},
      message: /^nested-skip-test output\.hits must be packed, uint32-aligned uint32x4/
    },
    {
      patch: {rayEnds: createTransientView(graph, 'short-ends', 'sint32x3', 1)},
      message: /^nested-skip-test rayEnds must have 2 rows/
    },
    {
      patch: {output: {hits: createTransientView(graph, 'short-hits', 'uint32x4', 1)}},
      message: /^nested-skip-test output\.hits must have 2 rows/
    },
    {
      patch: {
        output: {
          hits: graph.createDataView(props.input.bricks.buffer, {
            format: 'uint32x4',
            byteOffset: 64,
            length: 2
          })
        }
      },
      message:
        /^nested-skip-test outputs must not share buffers with inputs: output\.hits conflicts with input\.bricks/
    }
  ];
  for (const {patch, message} of cases) {
    expect(() => new GPUNestedEmptySpaceSkipTraversal({...props, ...patch})).toThrow(message);
  }
});

it('preflights graph ownership and storage usage before declaring the trace', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  const foreign = new GPUCommandGraph(device);
  expect(() => new GPUNestedEmptySpaceSkipTraversal(props).getCommandNodes(foreign)).toThrow(
    /^nested-skip-test views must belong to the target graph/
  );
  const buffer = graph.createTransientBuffer({
    id: 'copy-only',
    usage: Buffer.COPY_DST,
    byteLength: 24
  });
  props.rayEnds = graph.createDataView(buffer, {format: 'sint32x3', length: 2});
  expect(() => new GPUNestedEmptySpaceSkipTraversal(props).getCommandNodes(graph)).toThrow(
    /^nested-skip-test rayEnds chunk 0 buffer usage must include Buffer\.STORAGE/
  );
});

it('accepts empty ray views at the end of a buffer and still checks graph ownership', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const rayBuffer = graph.createTransientBuffer({id: 'rays', usage: Buffer.STORAGE, byteLength: 4});
  const hitBuffer = graph.createTransientBuffer({id: 'hits', usage: Buffer.STORAGE, byteLength: 4});
  const rayView = graph.createDataView(rayBuffer, {format: 'sint32x3', length: 0, byteOffset: 4});
  const hitView = graph.createDataView(hitBuffer, {format: 'uint32x4', length: 0, byteOffset: 4});
  const empty = new GPUNestedEmptySpaceSkipTraversal({
    id: 'empty-rays',
    input: {dimensions: [1, 1, 1], bricks: createTransientView(graph, 'bricks', 'uint32x2', 1)},
    rayStarts: rayView,
    rayEnds: rayView,
    output: {hits: hitView}
  });
  expect(empty.estimatedCommandNodeCount).toBe(0);
  expect(empty.getCommandNodes(graph)).toEqual([]);
  expect(() => empty.getCommandNodes(new GPUCommandGraph(device))).toThrow(
    /^empty-rays views must belong to the target graph/
  );
});

it('captures input and output shapes and emits one bounded invocation per ray', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const dimensions: [number, number, number] = [8192, 16, 32];
  const props = createProps(graph);
  props.input.dimensions = dimensions;
  props.maximumIterations = 0;
  const originalHits = props.output.hits;
  const traversal = new GPUNestedEmptySpaceSkipTraversal(props);
  dimensions[0] = 1;
  props.maximumIterations = 1;
  props.input.brickCells = undefined;
  props.output.hits = createTransientView(graph, 'replacement', 'uint32x4', 1);

  const nodes = traversal.getCommandNodes(graph);
  expect(nodes).toHaveLength(traversal.estimatedCommandNodeCount);
  expect(nodes[0].workload?.maximumInvocationCount).toBe(2);
  const writable = nodes[0].resources?.find(resource => resource.usage === 'storage-read-write');
  expect(writable && 'buffer' in writable && writable.buffer).toBe(originalHits);
  const kernels = getParsedKernelSources(nodes);
  const kernel = kernels.configurations[0];
  expect(kernel.constants).toMatchObject({
    GRID_WIDTH: 8192,
    GRID_HEIGHT: 16,
    GRID_DEPTH: 32,
    ROOT_BRICK_SIDE: 8192,
    BRICK_LEVEL_COUNT: 14,
    BRICK_COUNT: 33,
    BRICK_CELL_WORD_COUNT: 10,
    MAXIMUM_ITERATIONS: 0
  });
  expect(getStorageBindingCount(kernel.source)).toBe(5);
  expect(kernel.source).toContain('getEmptySpaceSkipCellAt(ray, dimensions, nextTime)');
  expect(kernel.source).toContain('stepEmptySpaceSkipCell(ray, cell, nextTime)');

  const tags = new GPUNestedEmptySpaceSkipTraversal(propsWithTags(graph));
  const tagOnly = getParsedKernelSources(tags.getCommandNodes(graph)).configurations[0];
  expect(getStorageBindingCount(tagOnly.source)).toBe(4);
  expect(tagOnly.source).not.toContain('brickCellsOffset');
});

function propsWithTags(graph: GPUCommandGraph): GPUNestedEmptySpaceSkipTraversalProps {
  const rayStarts = createTransientView(graph, 'tag-starts', 'sint32x3', 2);
  const rayEnds = createTransientView(graph, 'tag-ends', 'sint32x3', 2);
  const bricks = createTransientView(graph, 'tag-only', 'uint32x2', 1);
  const hits = createTransientView(graph, 'tag-hits', 'uint32x4', 2);
  return {input: {dimensions: [1, 1, 1], bricks}, rayStarts, rayEnds, output: {hits}};
}
