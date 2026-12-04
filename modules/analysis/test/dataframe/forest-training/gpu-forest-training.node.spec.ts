// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUForestTraining,
  getGPUForestTrainingParameterValues,
  type GPUForestTrainingProps
} from '../../../src/dataframe-analysis/forest-training/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  MISSING,
  PINNED_BOOTSTRAP_ROWS,
  computeReferenceForest,
  getSeededReferenceRows,
  makeClassTieFixture,
  makeMulticlassFixture,
  makeSeededFixture,
  makeZeroGainFixture
} from './forest-training-reference';

function makeProps() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `forest-training-test-${sequence++}`, format, length);
  const props: GPUForestTrainingProps = {
    rowCount: 8,
    featureCount: 2,
    binCount: 3,
    outputCount: 3,
    treeCount: 2,
    maximumDepth: 2,
    bootstrapRowCount: 8,
    featureBins: view('uint32', 16),
    labels: view('uint32', 8),
    bootstrapRows: view('uint32', 16),
    output: {
      nodes: view('uint32', 84),
      trees: view('uint32', 8),
      leafValues: view('float32', 42),
      parameters: view('float32', 4),
      status: {complete: view('uint32', 1), invalidCount: view('uint32', 1)}
    }
  };
  return {device, graph, props, view};
}

it('rejects invalid declared shapes, bootstrap routes and output destinations', () => {
  const {device, graph, props, view} = makeProps();
  const {output} = props;
  try {
    const packedStatus = view('uint32', 2).buffer;
    const adjacentStatus = {
      complete: graph.createDataView(packedStatus, {format: 'uint32', length: 1}),
      invalidCount: graph.createDataView(packedStatus, {format: 'uint32', byteOffset: 4, length: 1})
    };
    const refusals: [object, string][] = [
      [{rowCount: 0}, 'rowCount must be an integer in [1, 1048576]'],
      [{featureCount: 33}, 'featureCount must be an integer in [1, 32]'],
      [{binCount: 33}, 'binCount must be an integer in [1, 32]'],
      [{outputCount: 0}, 'outputCount must be an integer in [1, 32]'],
      [{treeCount: 65}, 'treeCount must be an integer in [1, 64]'],
      [{bootstrapRowCount: 2049}, 'bootstrapRowCount must be an integer in [1, 2048]'],
      [{maximumDepth: 9}, 'maximumDepth must be an integer in [0, 8]'],
      [
        {featureCount: 32, binCount: 32, outputCount: 32, maximumDepth: 8, treeCount: 64},
        'treeCount, maximumDepth, featureCount, binCount and outputCount histogram words must be at most 4194304'
      ],
      [{bootstrapRows: undefined}, 'provide exactly one of bootstrapRows and parameters'],
      [{parameters: view('uint32', 2)}, 'provide exactly one of bootstrapRows and parameters'],
      [
        {featureBins: view('float32', 16)},
        'featureBins must be packed, uint32-aligned uint32 GPU data'
      ],
      [{featureBins: view('uint32', 15)}, 'featureBins must have 16 rows'],
      [{labels: view('uint32', 7)}, 'labels must have 8 rows'],
      [{bootstrapRows: view('uint32', 15)}, 'bootstrapRows must have 16 rows'],
      [{bootstrapRows: undefined, parameters: view('uint32', 1)}, 'parameters must have 2 rows'],
      [{output: null}, 'output must provide nodes, trees, leafValues, parameters and status'],
      [{output: {...output, status: {}}}, 'output.status.complete must be one packed view'],
      [{output: {...output, status: null}}, 'output.status must provide complete and invalidCount'],
      [{output: {...output, nodes: view('uint32', 83)}}, 'output.nodes must have 84 rows'],
      [{output: {...output, trees: view('uint32', 7)}}, 'output.trees must have 8 rows'],
      [
        {output: {...output, leafValues: view('float32', 41)}},
        'output.leafValues must have 42 rows'
      ],
      [{output: {...output, parameters: view('float32', 3)}}, 'output.parameters must have 4 rows'],
      [
        {output: {...output, status: {...output.status, invalidCount: view('uint32', 2)}}},
        'output.status.invalidCount must have 1 rows'
      ],
      [
        {output: {...output, status: {...output.status, overflow: view('uint32', 1)}}},
        'output.status.overflow has no writer'
      ],
      [
        {output: {...output, status: {...output.status, invalidCount: output.status.complete}}},
        'output.status.complete chunk 0 and output.status.invalidCount chunk 0 logical byte ranges must not overlap'
      ],
      [
        {output: {...output, status: adjacentStatus}},
        'output.status.complete chunk 0 and output.status.invalidCount chunk 0 aligned binding byte ranges must not overlap'
      ],
      [
        {output: {...output, trees: props.labels}},
        'outputs must not share buffers with inputs: output.trees conflicts with labels'
      ]
    ];
    for (const [overrides, message] of refusals) {
      expect(() => Reflect.construct(GPUForestTraining, [{...props, ...overrides}])).toThrow(
        `forest-training ${message}`
      );
    }
    expect(getGPUForestTrainingParameterValues(0xffffffff, 7)).toEqual(
      Uint32Array.of(0xffffffff, 7)
    );
    expect(() => getGPUForestTrainingParameterValues(-1)).toThrow(
      'forest-training seed must be an integer in [0, 4294967295]'
    );
    expect(() => getGPUForestTrainingParameterValues(1, 0.3)).toThrow(
      'forest-training scenario must be an integer in [0, 4294967295]'
    );
  } finally {
    device.destroy();
  }
});

it('accepts adjacent tree and parameter subviews written by separate dispatches', () => {
  const {device, graph, props, view} = makeProps();
  try {
    const packed = view('uint32', 8).buffer;
    const contributor = new GPUForestTraining({
      ...props,
      treeCount: 1,
      bootstrapRows: view('uint32', 8),
      output: {
        ...props.output,
        nodes: view('uint32', 42),
        leafValues: view('float32', 21),
        trees: graph.createDataView(packed, {format: 'uint32', length: 4}),
        parameters: graph.createDataView(packed, {format: 'float32', byteOffset: 16, length: 4})
      }
    });
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('checks dense histogram storage before declaring scratch', () => {
  const {device, graph, props} = makeProps();
  try {
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 352}
    });
    const contributor = new GPUForestTraining(props);
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'forest-training histogram scratch needs 384 bytes in one binding (limit 352)'
    );
  } finally {
    device.destroy();
  }
});

it.each([
  'explicit',
  'seeded'
] as const)('captures the %s fit and declares audited kernels', route => {
  const {device, graph, props, view} = makeProps();
  try {
    if (route === 'seeded') {
      props.bootstrapRows = undefined;
      props.parameters = view('uint32', 2);
    }
    const contributor = new GPUForestTraining(props);
    props.featureCount = 1;
    props.maximumDepth = 0;
    props.bootstrapRows = view('uint32', 1);
    props.output.status.complete = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.model).toEqual({
      featureCount: 2,
      outputCount: 3,
      treeCount: 2,
      nodeCount: 14,
      maximumDepth: 2,
      task: 'classification',
      transform: 'identity'
    });
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(18);
    const expectedSlots = new Map<string, number>([
      ['clear-histogram-depth-0', 1],
      ['tally-histogram-depth-0', 2],
      ['finalize-level-depth-0', 3],
      ['evaluate-splits-depth-0', 4],
      ['route-draws-depth-0', 0],
      ['clear-histogram-depth-1', 5],
      ['tally-histogram-depth-1', 6],
      ['finalize-level-depth-1', 7],
      ['evaluate-splits-depth-1', 8],
      ['route-draws-depth-1', 0],
      ['clear-histogram-depth-2', 9],
      ['tally-histogram-depth-2', 10],
      ['finalize-level-depth-2', 11]
    ]);
    const gatedNodes = nodes.filter(node => node.type === 'compute' && node.condition);
    expect(gatedNodes).toHaveLength(expectedSlots.size);
    for (const [suffix, slot] of expectedSlots) {
      const node = gatedNodes.find(candidate => candidate.id === `forest-training-${suffix}`);
      expect(node?.condition).toMatchObject({
        source: 'gpu',
        mode: 'indirect',
        buffer: {id: 'forest-training-internal-level-dispatch'},
        byteOffset: slot * 12
      });
    }
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(kernels.filter(kernel => kernel.source.includes('fn getBootstrapRow'))).toHaveLength(
      route === 'seeded' ? 1 : 0
    );
    expect(kernels.filter(kernel => kernel.source.includes('atomicAdd(&histogram'))).toHaveLength(
      3
    );
    expect(kernels.filter(kernel => kernel.source.includes('let positiveGain'))).toHaveLength(2);
    for (const kernel of kernels.filter(candidate =>
      candidate.source.includes('var totalByClass')
    )) {
      expect(kernel.source).toContain('arrayLength(&histogram) - missingBase');
      expect(kernel.source).toMatch(/classIndex < classLimit[\s\S]*totalByClass\[classIndex\] =/);
    }
    expect(kernels.some(kernel => kernel.source.includes('var classTotals: array'))).toBe(false);
    expect(
      kernels.filter(kernel => kernel.source.includes('dispatch[dispatchOffset + 0u] = 0u'))
    ).toHaveLength(2);
    for (const kernel of kernels) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
    }
  } finally {
    device.destroy();
  }
});

it('pins the dedicated forest bootstrap address across both trees', () => {
  expect(getSeededReferenceRows(makeSeededFixture(), [9, 0])).toEqual(PINNED_BOOTSTRAP_ROWS);
});

it('resolves a mathematical class tie by exact votes before rounding probabilities', () => {
  const result = computeReferenceForest(makeClassTieFixture());
  expect(result.leafValues).toEqual([0.3, 0.7, 0.3, 0.7, 0.7, 0.3, 0.7, 0.3]);
  expect(result.scores).toEqual([0.5, 0.5]);
  expect(result.predictions).toEqual([0]);
});

it('exhaustive enumeration finds the hand-derived ties, split directions and class votes', () => {
  const result = computeReferenceForest(makeMulticlassFixture());
  expect(result.nodes.slice(0, 12)).toEqual([
    0,
    1,
    2,
    0x3f800000,
    3,
    MISSING,
    1,
    3,
    4,
    0,
    2,
    MISSING
  ]);
  expect(result.nodes.slice(42, 48)).toEqual([1, 8, 9, 0, 2, MISSING]);
  expect(result.trees).toEqual([0, 7, 0x3f000000, 0, 7, 14, 0x3f000000, 0]);
  expect(result.scores).toEqual([1, 0, 0, 0, 1, 0, 0.5, 0, 0.5, 0, 1, 0, 0, 1, 0, 0, 0.5, 0.5]);
  expect(result.predictions).toEqual([0, 1, 0, 1, 1, 1]);
  expect(result.leafIndices).toEqual([3, 1, 4, 2, 2, 1, 4, 2, 4, 2, 2, 2]);
});

it('exhaustive enumeration stops at zero gain and preserves a depth-zero weighted histogram', () => {
  const zeroGain = computeReferenceForest(makeZeroGainFixture());
  expect(zeroGain.nodes.slice(0, 6)).toEqual([MISSING, MISSING, MISSING, 0, 0, 0]);
  expect(zeroGain.leafValues.slice(0, 2)).toEqual([0.5, 0.5]);
  expect(zeroGain.leafValues.slice(2).every(value => value === 0)).toBe(true);
  expect(zeroGain.predictions).toEqual([0, 0, 0, 0]);

  const tree = computeReferenceForest({...makeMulticlassFixture(), maximumDepth: 0});
  expect(tree.leafValues).toEqual([3 / 8, 3 / 8, 2 / 8, 5 / 8, 3 / 8, 0]);
  expect(tree.predictions).toEqual([0, 0, 0, 0, 0, 0]);
});
