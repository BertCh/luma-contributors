// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getValidateNeuralCSRBody,
  VALIDATE_NEURAL_CSR_WGSL
} from '../../../src/gpu-network/graph-signal-filter/graph-neural-operator/graph-neural-operator-kernels';
import {
  GPUGraphNeuralOperator,
  type GPUGraphNeuralOperatorProps
} from '../../../src/gpu-network/graph-signal-filter/graph-neural-operator/index';
import {
  GRAPH_SIGNAL_CSR_EDGE_WGSL,
  GRAPH_SIGNAL_CSR_ROW_WGSL
} from '../../../src/gpu-network/graph-signal-filter/graph-signal-csr-wgsl';
import {
  getValidateGraphSignalBody,
  VALIDATE_GRAPH_SIGNAL_WGSL,
  VALIDATE_WEIGHTED_GRAPH_SIGNAL_WGSL
} from '../../../src/gpu-network/graph-signal-filter/graph-signal-filter-kernels';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateDenseGraphNeuralOperator,
  makeDenseGraphNeuralFixture
} from './graph-neural-operator-reference';

function createContext(vertexCount = 4) {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `view-${viewCount++}`, format, length);
  const props: GPUGraphNeuralOperatorProps = {
    id: 'graph-neural-test',
    topology: {
      offsets: view('uint32', vertexCount + 1),
      neighbors: view('uint32', 5),
      weights: view('float32', 5),
      status: {complete: view('uint32', 1)}
    },
    inputChannelCount: 2,
    messageChannelCount: 3,
    outputChannelCount: 2,
    input: view('float32', 2 * vertexCount),
    mask: view('uint32', vertexCount),
    weights: {
      message: view('float32', 6),
      update: view('float32', 10),
      updateBias: view('float32', 2)
    },
    output: {
      values: view('float32', 2 * vertexCount),
      validity: view('uint32', vertexCount),
      status: {complete: view('uint32', 1), inputIncomplete: view('uint32', 1)}
    }
  };
  return {device, graph, view, props};
}

type Context = ReturnType<typeof createContext>;

describe('GPUGraphNeuralOperator admission', () => {
  const refusals: [string, (context: Context) => unknown, RegExp][] = [
    [
      'absent topology',
      ({props}) => Reflect.deleteProperty(props, 'topology'),
      /topology must supply packed CSR views/
    ],
    [
      'primitive topology',
      ({props}) => Reflect.set(props, 'topology', false),
      /topology must supply packed CSR views/
    ],
    [
      'offset format',
      ({props, view}) => Reflect.set(props.topology, 'offsets', view('float32', 5)),
      /topology\.offsets must be packed.*uint32/
    ],
    [
      'neighbor format',
      ({props, view}) => Reflect.set(props.topology, 'neighbors', view('float32', 5)),
      /topology\.neighbors must be packed.*uint32/
    ],
    [
      'edge weight rows',
      ({props, view}) => (props.topology.weights = view('float32', 4)),
      /topology\.weights must have 5 rows/
    ],
    [
      'zero vertices',
      ({props, view}) => (props.topology.offsets = view('uint32', 1)),
      /topology vertex count.*1.*1048576/
    ],
    [
      'vertex cap',
      ({props, view}) => (props.topology.offsets = view('uint32', 1_048_578)),
      /topology vertex count.*1.*1048576/
    ],
    [
      'edge cap',
      ({props, view}) => (props.topology.neighbors = view('uint32', 8_388_609)),
      /topology\.neighbors length.*8388608/
    ],
    [
      'malformed input status',
      ({props}) => Reflect.set(props.topology, 'status', null),
      /topology\.status must supply complete/
    ],
    [
      'unsupported input evidence',
      ({props, view}) => Object.assign(props.topology.status!, {overflow: view('uint32', 1)}),
      /topology\.status\.overflow is unsupported/
    ],
    [
      'certificate is scalar',
      ({props, view}) => (props.topology.status = {complete: view('uint32', 2)}),
      /topology\.status\.complete must have 1 rows/
    ],
    ['zero feature width', ({props}) => (props.inputChannelCount = 0), /inputChannelCount.*1.*64/],
    [
      'message width cap',
      ({props}) => (props.messageChannelCount = 65),
      /messageChannelCount.*1.*64/
    ],
    [
      'fractional output width',
      ({props}) => (props.outputChannelCount = 1.5),
      /outputChannelCount.*1.*64/
    ],
    [
      'activation',
      ({props}) => Reflect.set(props, 'activation', 'gelu'),
      /activation must be identity or relu/
    ],
    [
      'input tensor rows',
      ({props, view}) => (props.input = view('float32', 7)),
      /input must have 8 rows/
    ],
    ['mask rows', ({props, view}) => (props.mask = view('uint32', 8)), /mask must have 4 rows/],
    [
      'mask format',
      ({props, view}) => Reflect.set(props, 'mask', view('float32', 4)),
      /mask must be packed.*uint32/
    ],
    [
      'absent weights',
      ({props}) => Reflect.deleteProperty(props, 'weights'),
      /weights must supply message, update and updateBias/
    ],
    [
      'primitive weights',
      ({props}) => Reflect.set(props, 'weights', 7),
      /weights must supply message, update and updateBias/
    ],
    [
      'message weight rows',
      ({props, view}) => (props.weights.message = view('float32', 5)),
      /weights\.message must have 6 rows/
    ],
    [
      'update weight rows',
      ({props, view}) => (props.weights.update = view('float32', 6)),
      /weights\.update must have 10 rows/
    ],
    [
      'bias rows',
      ({props, view}) => (props.weights.updateBias = view('float32', 3)),
      /weights\.updateBias must have 2 rows/
    ],
    [
      'absent output',
      ({props}) => Reflect.deleteProperty(props, 'output'),
      /output must supply values, validity and status/
    ],
    [
      'primitive output',
      ({props}) => Reflect.set(props, 'output', true),
      /output must supply values, validity and status/
    ],
    [
      'output tensor rows',
      ({props, view}) => (props.output.values = view('float32', 7)),
      /output\.values must have 8 rows/
    ],
    [
      'output validity rows',
      ({props, view}) => (props.output.validity = view('uint32', 8)),
      /output\.validity must have 4 rows/
    ],
    [
      'absent output status',
      ({props}) => Reflect.deleteProperty(props.output, 'status'),
      /output\.status must supply complete and inputIncomplete/
    ],
    [
      'unsupported output status',
      ({props, view}) => Object.assign(props.output.status, {overflow: view('uint32', 1)}),
      /output\.status\.overflow has no writer/
    ],
    [
      'output status is scalar',
      ({props, view}) => (props.output.status.inputIncomplete = view('uint32', 2)),
      /output\.status\.inputIncomplete must have 1 rows/
    ],
    [
      'output status is required',
      ({props}) => Reflect.deleteProperty(props.output.status, 'complete'),
      /output\.status\.complete must be one packed view/
    ],
    [
      'aliased output and input',
      ({props}) => (props.output.values = props.input),
      /outputs must not share buffers with inputs: output\.values conflicts with input$/
    ],
    [
      'aliased status outputs',
      ({props}) => (props.output.status.inputIncomplete = props.output.status.complete),
      /outputs must not share buffers with inputs: output\.status\.complete conflicts with output\.status\.inputIncomplete$/
    ]
  ];

  it.each(refusals)('rejects %s', (_name, change, message) => {
    const context = createContext();
    try {
      change(context);
      expect(() => new GPUGraphNeuralOperator(context.props)).toThrow(
        new RegExp(`^graph-neural-test ${message.source}`)
      );
    } finally {
      context.device.destroy();
    }
  });

  it('diagnoses a primitive props argument with the default contributor ID', () => {
    expect(() => Reflect.construct(GPUGraphNeuralOperator, [false])).toThrow(
      /^graph-neural-operator props must be an object$/
    );
  });

  it.each([
    {route: 'sparse', edgeCount: 5, bindingCount: 6},
    {route: 'edgeless', edgeCount: 0, bindingCount: 4}
  ])('declares an unmasked $route graph with exactly $bindingCount bindings available', ({
    edgeCount,
    bindingCount
  }) => {
    const {graph, device, props, view} = createContext();
    try {
      props.mask = undefined;
      props.topology.neighbors = view('uint32', edgeCount);
      props.topology.weights = view('float32', edgeCount);
      const producer = new GPUGraphNeuralOperator(props);
      Object.assign(device.limits, {
        maxStorageBuffersPerShaderStage: bindingCount,
        maxBindingsPerBindGroup: bindingCount
      });
      expect(producer.getCommandNodes(graph)).toHaveLength(producer.estimatedCommandNodeCount);

      Object.assign(device.limits, {maxStorageBuffersPerShaderStage: bindingCount - 1});
      expect(() => producer.getCommandNodes(graph)).toThrow(
        new RegExp(`^graph-neural-test storage buffer count must be at most ${bindingCount - 1}$`)
      );
    } finally {
      device.destroy();
    }
  });

  it('refuses a foreign graph view and device binding limits before declaring kernels', () => {
    const {graph, device, props} = createContext();
    try {
      const foreignGraph = new GPUCommandGraph(device);
      const foreign = createTransientView(foreignGraph, 'foreign', 'float32', 8);
      const foreignProducer = new GPUGraphNeuralOperator({...props, input: foreign});
      expect(() => foreignProducer.getCommandNodes(graph)).toThrow(
        /^graph-neural-test views must belong to the target graph/
      );

      // The inputs and outputs fit this mock limit. The [4, 2 + 3] scratch matrix needs 80 bytes.
      Object.assign(device.limits, {maxStorageBufferBindingSize: 64});
      const producer = new GPUGraphNeuralOperator(props);
      recordWGSLKernelNodes(graph);
      expect(() => producer.getCommandNodes(graph)).toThrow(
        /^graph-neural-test update input scratch needs 80 bytes in one binding \(limit 64\)/
      );
      expect(getWGSLKernelNodeRecord(graph, 'graph-neural-test-initialize')).toBeUndefined();
    } finally {
      device.destroy();
    }
  });

  it('snapshots nested views and bounds a two-block sparse declaration', () => {
    const {graph, device, props, view} = createContext(4097);
    try {
      const inputMask = props.mask;
      const edgeWeights = props.topology.weights;
      const certificate = props.topology.status?.complete;
      const complete = props.output.status.complete;
      const messageWeights = props.weights.message;
      props.activation = 'relu';
      const producer = new GPUGraphNeuralOperator(props);
      props.inputChannelCount = 1;
      props.activation = 'identity';
      props.mask = undefined;
      props.topology.weights = view('float32', 5);
      props.topology.status = undefined;
      props.weights.message = view('float32', 6);
      props.output.status.complete = view('uint32', 1);

      recordWGSLKernelNodes(graph);
      const nodes = producer.getCommandNodes(graph);
      expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
      expect(nodes.filter(node => node.id.endsWith('-scalar-row'))).toHaveLength(4);
      const getNode = (name: string) => getWGSLKernelNodeRecord(graph, `graph-neural-test-${name}`);
      const boundView = (name: string, binding: string): GraphDataView | undefined =>
        getNode(name)?.bindings.find(port => port.name === binding)?.view;
      expect(boundView('initialize', 'certificate')).toBe(certificate);
      expect(boundView('check-weights', 'messageWeights')).toBe(messageWeights);
      expect(boundView('normalize-csr', 'edgeWeights')).toBe(edgeWeights);
      expect(boundView('normalize-csr', 'vertexMask')).toBe(inputMask);
      expect(boundView('publish', 'complete')).toBe(complete);
      expect(getNode('validate-csr')?.source).toContain('slot < MAXIMUM_ROW_LENGTH');
      expect(getNode('normalize-csr')?.body).toContain(
        'if (!admitted || index == VERTEX_COUNT) { return; }'
      );
      expect(getNode('channel-1-pack')?.constants).toMatchObject({CHANNEL: 1});
      expect(getNode('publish')?.body).toContain('value = max(0.0, value);');
    } finally {
      device.destroy();
    }
  });
});

it('uses shared CSR admission for both graph signal kernels', () => {
  const filterBody = getValidateGraphSignalBody(true, true, false);
  const neuralBody = getValidateNeuralCSRBody(true, true);
  for (const [declarations, body] of [
    [VALIDATE_WEIGHTED_GRAPH_SIGNAL_WGSL, filterBody],
    [VALIDATE_NEURAL_CSR_WGSL, neuralBody]
  ]) {
    expect(declarations).toContain(GRAPH_SIGNAL_CSR_ROW_WGSL);
    expect(declarations).toContain(GRAPH_SIGNAL_CSR_EDGE_WGSL);
    expect(body).toContain('isCSRRowAdmitted(index, first, last)');
    expect(body).toContain('isCSREdgeAdmitted(slot, neighbor, previousNeighbor, weight)');
  }
  expect(VALIDATE_GRAPH_SIGNAL_WGSL).toContain(GRAPH_SIGNAL_CSR_ROW_WGSL);
  expect(getValidateGraphSignalBody(false, false, false)).toContain(
    'isCSRRowAdmitted(index, first, last)'
  );
  expect(getValidateNeuralCSRBody(false, false)).toContain('isCSRRowAdmitted(index, first, last)');
  expect(VALIDATE_WEIGHTED_GRAPH_SIGNAL_WGSL).toContain('if (!isCSRSpanInRange(first, last))');
  expect(filterBody).toContain('!hasReciprocal(index, neighbor, weight)');
  expect(neuralBody).not.toContain('hasReciprocal');
  expect(neuralBody).toContain(
    'if (retainReceiver && vertexMask[vertexMaskOffset + neighbor] != 0u)'
  );
});

describe('dense graph neural operator reference', () => {
  it('gathers by receiver, includes self edges once, and updates an isolated row from self', () => {
    const actual = evaluateDenseGraphNeuralOperator(makeDenseGraphNeuralFixture());
    expect(actual.values).toEqual([
      7.25, 10, 10.75, -7.75, 11.5, -15, 0, 8.5, 13.5, 15, 12, -17.5, 4.5, -11, 4, 11.5
    ]);
    expect(actual.validity).toEqual([1, 1, 1, 1]);
  });

  it('renormalizes the retained neighbors and never uses features of a masked source', () => {
    const fixture = makeDenseGraphNeuralFixture();
    fixture.features = [fixture.features[0], [NaN, Infinity], ...fixture.features.slice(2)];
    fixture.mask = [2, 0, 1, 1];
    fixture.activation = 'relu';
    const actual = evaluateDenseGraphNeuralOperator(fixture);
    expect(actual.validity).toEqual([1, 0, 1, 1]);
    expect(actual.values[0]).toBe(0);
    expect(actual.values[1]).toBeCloseTo(15.4, 12);
    expect(actual.values[2]).toBeCloseTo(13.6, 12);
    expect(actual.values[3]).toBe(0);
    expect(actual.values.slice(4, 8)).toEqual([NaN, NaN, NaN, NaN]);
    expect(actual.values.slice(8)).toEqual([0, 8, 7, 0, 4.5, 0, 4, 11.5]);
  });
});
