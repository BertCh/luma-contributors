// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  GPUGraph,
  GPUGraphCompiler,
  gpuGraph,
  type GPUGraphVectorFormat,
  type GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {GPUVector} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {getEfficientTAMCheckpointLayout} from '../../../src/raster-analysis/video-segment-anything/efficienttam-weights';
import {GPUVideoSegmentAnythingOperation} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything-operation';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  createVectorView,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {createEfficientTAMHistoryReference} from './efficienttam-history-reference';
import {
  createFixtureFrameOperationProps,
  type FixtureFrameOperationProps
} from './efficienttam-operation-fixture';

it('declares the bank as borrowed mutable state and snapshots each named frame port', () => {
  const props = createFixtureFrameOperationProps();
  const imageBand = {...props.image[0]};
  const weights = {...props.weights};
  const output = {...props.output, status: {...props.output.status}};
  const operation = new GPUVideoSegmentAnythingOperation({
    ...props,
    image: [imageBand, props.image[1], props.image[2]],
    weights,
    output
  });
  imageBand.validity = 'changed-validity';
  weights['image_encoder.trunk'] = 'changed-weight';
  output.status.complete = 'changed-complete';
  props.grid.width = 1;

  expect(operation.ports).toMatchObject({
    memory: 'history-bank',
    memoryState: 'history-state',
    redValidity: 'red-validity',
    'weights.image_encoder.trunk': 'weight-image_encoder.trunk',
    'points.coordinates': 'point-coordinates',
    complete: 'frame-complete'
  });
  expect(operation.ports['weights.memory_attention']).toBeUndefined();
  expect(operation.contract.values.filter(use => use.access === 'read-write')).toEqual([
    {value: 'history-bank', access: 'read-write', shape: {length: 240}},
    {value: 'history-state', access: 'read-write', shape: {length: 3}}
  ]);
  expect(operation.contract.outputs).toEqual({
    'mask-logits': {type: 'vector', format: 'float32', length: 1024},
    'low-logits': {type: 'vector', format: 'float32', length: 64},
    'predicted-iou': {type: 'vector', format: 'float32', length: 1},
    'object-score': {type: 'vector', format: 'float32', length: 1},
    'frame-complete': {type: 'vector', format: 'uint32', length: 1}
  });

  const tracking = new GPUVideoSegmentAnythingOperation(createFixtureFrameOperationProps('track'));
  expect(tracking.ports['weights.memory_attention']).toBe('weight-memory_attention');
  expect(tracking.ports['points.coordinates']).toBeUndefined();
  props.grid.width = 32;
  const box = new GPUVideoSegmentAnythingOperation({...props, points: undefined, box: 'box'});
  expect(box.ports['box']).toBe('box');
  const mask = new GPUVideoSegmentAnythingOperation({
    ...props,
    points: undefined,
    maskPrompt: 'binary-mask'
  });
  expect(mask.ports['maskPrompt']).toBe('binary-mask');
  expect(operation.ports['weights.no_mem_embed']).toBe('weight-no_mem_embed');
  expect(mask.ports['weights.no_mem_embed']).toBeUndefined();
});

it('rejects incompatible named frame props and conflicting state or result bindings at construction', () => {
  const props = createFixtureFrameOperationProps();
  const refusals: [string, Partial<FixtureFrameOperationProps>][] = [
    ["stage must be 'initialize', 'track' or 'reset'", {stage: 'decode' as never}],
    ['grid must specify width and height', {grid: undefined}],
    ['grid.width must be an integer in [1, 1024]', {grid: {width: 0, height: 32}}],
    ['configuration must supply the model dimensions', {configuration: null as never}],
    [
      'configuration.imageSize must be divisible by 16',
      {configuration: {...props.configuration!, imageSize: 18}}
    ],
    [
      'does not support longitude-latitude coordinates',
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}}
    ],
    ['points must supply count, coordinates and labels', {points: null as never}],
    ['stage initialize requires points, box or maskPrompt', {points: undefined}],
    ['stage track requires points, box and maskPrompt to be omitted', {stage: 'track'}],
    ['maskPrompt must be supplied without points or box', {maskPrompt: 'mask'}],
    ['points.count must be an integer in [1, 32]', {points: {...props.points!, count: 33}}],
    ['image must contain exactly three planar RGB bands', {image: [] as never}],
    ['image[0] must name a values port', {image: [null as never, props.image[1], props.image[2]]}],
    [
      'inputs.red must be a non-empty graph value name',
      {image: [{values: ''}, props.image[1], props.image[2]]}
    ],
    [
      'inputs.redValidity must be a non-empty graph value name',
      {image: [{values: 'red', validity: ''}, props.image[1], props.image[2]]}
    ],
    [
      'inputs.points.labels must be a non-empty graph value name',
      {points: {...props.points!, labels: ''}}
    ],
    ['weights must supply logical names for the required groups', {weights: null as never}],
    [
      'weights.image_encoder.trunk must be a non-empty graph value name',
      {weights: {...props.weights, 'image_encoder.trunk': ''}}
    ],
    [
      'output must supply maskLogits, lowResolutionLogits, iou, objectScoreLogit and status.complete',
      {output: undefined}
    ],
    ['output.status must supply complete', {output: {...props.output, status: null as never}}],
    [
      'output.status.overflow has no writer; supported fields: complete',
      {
        output: {
          ...props.output,
          status: Object.create({complete: 'frame-complete', overflow: 'unexpected'})
        }
      }
    ],
    [
      'outputs.complete.value must be a non-empty graph value name',
      {output: {...props.output, status: {complete: ''}}}
    ],
    ['outputs.memory.value must be a non-empty graph value name', {memory: ''}],
    [
      'outputs.memory must name a graph value ("red-values") that no other port uses',
      {memory: 'red-values'}
    ],
    [
      'outputs.memoryState must name a graph value ("history-bank") that no other port uses',
      {memoryState: props.memory}
    ],
    [
      'outputs.maskLogits must name a graph value ("history-bank") that no other port uses',
      {output: {...props.output, maskLogits: props.memory}}
    ],
    [
      'outputs.objectScoreLogit must name a graph value ("predicted-iou") that no other port uses',
      {output: {...props.output, objectScoreLogit: props.output.iou}}
    ]
  ];
  for (const [message, override] of refusals) {
    expect(() => new GPUVideoSegmentAnythingOperation({...props, ...override})).toThrow(
      `named-initialize ${message}`
    );
  }
  expect(() => new GPUVideoSegmentAnythingOperation({stage: 'reset', memoryState: ''})).toThrow(
    'video-segment-anything-reset inputs.memoryState must be a non-empty graph value name'
  );
});

it('lowers an imported bank named like scratch and two trackers with the same default ID', () => {
  const {device} = createKernelAuditContext('named-frame-scopes');
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const graph = new GPUGraph();
  const bindings: Record<string, GPUVector> = {};
  const buffers: Buffer[] = [];
  const bind = (name: string, format: 'float32' | 'uint32', length: number, state = false) => {
    const descriptor = gpuGraph.vector(format, {length});
    if (state) graph.addState(name, descriptor);
    else graph.addInput(name, descriptor);
    const buffer = device.createBuffer({byteLength: 4 * length, usage: Buffer.STORAGE});
    buffers.push(buffer);
    bindings[name] = new GPUVector({
      type: 'buffer',
      name,
      buffer,
      format,
      length,
      ownsBuffer: false
    });
  };

  try {
    const props = createFixtureFrameOperationProps('track');
    for (const {values, validity} of props.image) {
      bind(values, 'float32', 1024);
      if (validity) bind(validity, 'uint32', 1024);
    }
    const {groups} = getEfficientTAMCheckpointLayout(props.configuration);
    for (const [name, length] of groups) bind(props.weights[name], 'float32', length);

    const addTrack = (id: string | undefined, memory: string) => {
      const memoryState = `${memory}-state`;
      bind(memory, 'float32', 240, true);
      bind(memoryState, 'uint32', 3, true);
      graph.add(
        new GPUVideoSegmentAnythingOperation({
          ...props,
          id,
          memory,
          memoryState,
          output: {
            maskLogits: `${memory}-mask`,
            lowResolutionLogits: `${memory}-low-mask`,
            iou: `${memory}-iou`,
            objectScoreLogit: `${memory}-score`,
            status: {complete: `${memory}-complete`}
          }
        })
      );
    };
    // An unrelated resource also occupies the first automatically chosen scratch ID.
    graph.vector('video-segment-anything-frame-0:frame-invalid-neural-attention', 'uint32', 1);
    addTrack('frame', 'frame-invalid-neural-attention');
    addTrack(undefined, 'first-default-bank');
    addTrack(undefined, 'second-default-bank');

    const {lowering, vectors} = new GPUGraphCompiler(device).compile(graph, {vectors: bindings});
    expect(vectors.get('frame-invalid-neural-attention')?.data[0].buffer.id).toBe(
      'frame-invalid-neural-attention'
    );
    const publishers = lowering.nodes.filter(node => node.nodeId.endsWith('-publish-grid-mask'));
    expect(publishers.map(node => node.operationPath)).toEqual([
      ['frame'],
      ['video-segment-anything-track'],
      ['video-segment-anything-track']
    ]);
    expect(new Set(publishers.map(node => node.nodeId)).size).toBe(3);
  } finally {
    for (const vector of Object.values(bindings)) vector.destroy();
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
});

it('lowers reset to one zero fill of the bound uint32 state and validates its view', () => {
  const reset = new GPUVideoSegmentAnythingOperation({stage: 'reset', memoryState: 'history'});
  const context = createKernelAuditContext('named-reset');
  const unexpected = () => {
    throw new Error('Reset must resolve only the state vector');
  };
  const lower = (vector: GraphVectorView) =>
    reset.createNodes({
      graph: context.graph,
      resolveVector: <Format extends GPUGraphVectorFormat>(port: string) => {
        expect(port).toBe('memoryState');
        return vector as GraphVectorView<Format>;
      },
      resolveScalar: unexpected,
      resolveTexture: unexpected,
      resolveTextureView: unexpected
    });
  const state = context.view('uint32', 3);
  const node = lower(createVectorView('history', 'uint32', [state]));
  expect(reset.contract.outputs).toBeUndefined();
  expect(reset.contract.values).toEqual([
    {value: 'history', access: 'read-write', shape: {length: 3}}
  ]);
  const kernels = getGPUCommandNodeKernelSources([node]);
  expect(kernels).toHaveLength(1);
  expect(kernels[0].source).toContain('fillTarget[fillTargetOffset + index] = 0u;');
  const split = createVectorView('history', 'uint32', [
    context.view('uint32', 1),
    context.view('uint32', 2)
  ]);
  expect(() => lower(split)).toThrow(
    'video-segment-anything-reset memoryState must be exactly one packed chunk'
  );
  expect(() => lower(createVectorView('history', 'float32', [context.view('float32', 3)]))).toThrow(
    'video-segment-anything-reset memoryState must have format uint32'
  );
  expect(() => lower(createVectorView('history', 'uint32', [context.view('uint32', 2)]))).toThrow(
    'video-segment-anything-reset memoryState must have 3 rows'
  );
  const copyOnly = context.graph.createTransientBuffer({
    id: 'copy-only',
    byteLength: 12,
    usage: Buffer.COPY_SRC
  });
  const noStorage = context.graph.createDataView(copyOnly, {format: 'uint32', length: 3});
  expect(() => lower(createVectorView('history', 'uint32', [noStorage]))).toThrow(
    'video-segment-anything-reset memoryState buffer must have STORAGE usage'
  );
});

it('models independent spatial and pointer wraps, an anchor replacement, and an explicit reset', () => {
  const history = createEfficientTAMHistoryReference();
  const frame = (marker: number) => ({
    spatial: [marker, 0, 0, 0],
    pointer: [marker, 0, 0, 0, 0, 0, 0, 0]
  });
  expect(history.apply('track', frame(1))).toBe(false);
  expect(history.apply('initialize', frame(100))).toBe(true);
  for (let index = 1; index <= 30; index++) expect(history.apply('track', frame(index))).toBe(true);
  expect(history.state).toEqual([1, 15, 0]);
  expect(history.apply('track', frame(31))).toBe(true);
  expect(history.state).toEqual([1, 15, 1]);
  const bank = history.bank;
  expect([0, 16, 32, 48, 64, 80, 96].map(offset => bank[offset])).toEqual([
    100, 31, 26, 27, 28, 29, 30
  ]);
  expect(Array.from({length: 16}, (_, slot) => bank[112 + slot * 8])).toEqual([
    100, 31, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
  ]);
  expect(history.apply('initialize')).toBe(false);
  expect(history.apply('track')).toBe(false);
  expect(history.state).toEqual([1, 15, 1]);
  expect(history.bank).toEqual(bank);
  expect(history.apply('initialize', frame(200))).toBe(true);
  expect(history.history).toEqual([frame(200)]);
  expect(history.state).toEqual([1, 0, 0]);
  expect([history.bank[0], history.bank[16], history.bank[112], history.bank[120]]).toEqual([
    200, 31, 200, 31
  ]);
  const beforeReset = history.bank;
  expect(history.apply('reset')).toBe(true);
  expect(history.apply('track', frame(32))).toBe(false);
  expect(history.history).toEqual([]);
  expect(history.state).toEqual([0, 0, 0]);
  expect(history.bank).toEqual(beforeReset);
});
