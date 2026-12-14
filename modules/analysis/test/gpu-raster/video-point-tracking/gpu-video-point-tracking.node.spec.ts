// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {
  GPUVideoPointTracking,
  GPUVideoPointTrackingOperation,
  getBootsTapirWeightLayout,
  type GPUVideoPointTrackingProps,
  type VideoPointTrackingOperationProps
} from '../../../src/raster-analysis/video-point-tracking/index';
import {stripWGSLComments} from '../../../src/testing/wgsl-memory-usage';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {findReservedIdentifiers} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  QUERIES,
  referenceHeatmapPosition,
  referenceSparseBootsTapir,
  roundedTieHeatmap
} from './bootstapir-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(maximumIterations = 0) {
  const context = createKernelAuditContext('video-point-tracking');
  const {device, view} = context;
  devices.push(device);
  // The null device leaves these limits at zero. Match the WebGPU limits required
  // by the shared neural producers before testing the contributor's own validation.
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const weights = Object.fromEntries(
    Object.entries(getBootsTapirWeightLayout().tensors).map(([name, shape]) => [
      name,
      view(
        'float32',
        shape.reduce((product, axis) => product * axis)
      )
    ])
  );
  const props = {
    id: 'tapir-node',
    device,
    grid: {width: 32, height: 16},
    initialGrid: {width: 16, height: 16},
    refinementGrids: [
      {width: 16, height: 16},
      {width: 32, height: 16}
    ],
    frameCount: 3,
    queryCount: 2,
    video: view('float32', 32 * 16 * 3 * 3),
    queries: view('float32', 6),
    weights,
    maximumIterations,
    output: {
      positions: view('float32', 12),
      occlusion: view('float32', 6),
      expectedDistance: view('float32', 6),
      validity: view('uint32', 6),
      status: {
        complete: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  } satisfies GPUVideoPointTrackingProps;
  return {...context, props};
}

it('derives the trained tensor layout including grouped temporal taps and the recurrent projection', () => {
  const {elementCount, tensors} = getBootsTapirWeightLayout();
  expect(elementCount).toBe(54_699_335);
  expect(Object.keys(tensors)).toHaveLength(218);
  expect(tensors['resnet_torch.initial_conv.weight']).toEqual([64, 3, 7, 7]);
  expect(tensors['resnet_torch.block_groups.2.blocks.0.proj_conv.weight']).toEqual([
    256, 128, 1, 1
  ]);
  expect(tensors['extra_convs.blocks.4.conv.weight']).toEqual([1024, 256, 3, 3]);
  expect(tensors['torch_pips_mixer.blocks.0.mlp1_up.weight']).toEqual([2048, 1, 3]);
  expect(tensors['torch_pips_mixer.blocks.0.layer_norm.bias']).toBeUndefined();
  expect(tensors['torch_pips_mixer.linear.weight']).toEqual([512, 535]);
  expect(tensors['torch_pips_mixer.linear_1.weight']).toEqual([388, 512]);
});

it('checks the independent oracle against a local tie, a strict-radius exclusion and source anchoring', () => {
  expect(referenceHeatmapPosition([3, 3, 3, 3], 2, 2)).toEqual([1, 1]);
  expect(referenceHeatmapPosition([5, -100, -100, -100, -100, 5], 6, 1)).toEqual([0.5, 0.5]);
  const initial = referenceSparseBootsTapir(QUERIES, 0);
  expect(initial.positions.slice(0, 2)).toEqual([12, 3]);
  expect(initial.positions.slice(-2)).toEqual([2, 15]);
  expect(initial.occlusion).toEqual([2, 2, 2, 2, 2, 2]);
  expect(initial.expectedDistance).toEqual([-1, -1, -1, -1, -1, -1]);
  const refined = referenceSparseBootsTapir(QUERIES, 1);
  // At the seed, the high tap is fully supported, the low tap has 7/8 weight,
  // and the pooled left tap is fully outside. GELU of the negative next-frame tap rounds to zero.
  const firstHidden = 0.2 + 0.875;
  expect(refined.positions[0]).toBeCloseTo(
    12 +
      2 *
        (0.2 +
          (0.1 * ((firstHidden * 511) / 512)) /
            Math.sqrt((firstHidden ** 2 * 511) / 512 ** 2 + 1e-5)),
    5
  );
  expect(refined.positions[6]).not.toBe(refined.positions[8]);
  expect(refined.occlusion).toEqual([1.75, 1.75, 1.75, 1.75, 1.75, 1.75]);
  expect(refined.expectedDistance).toEqual([-0.5, -0.5, -0.5, -0.5, -0.5, -0.5]);
});

it('breaks separated rounded softmax ties by the first raster cell', () => {
  const heatmap = roundedTieHeatmap();
  expect(heatmap[6]).toBeGreaterThan(heatmap[0]);
  expect(Math.fround(heatmap[6] * 20)).toBe(Math.fround(heatmap[0] * 20));
  const [x, y] = referenceHeatmapPosition(heatmap, 8, 2);
  expect(x).toBeCloseTo(0.5, 5);
  expect(y).toBeCloseTo(0.5, 5);
});

it.each([
  [{grid: {width: 0, height: 16}}, /grid.width.*1.*4096/],
  [{initialGrid: {width: 17, height: 16}}, /initialGrid.width must be a multiple of 16/],
  [{initialGrid: {width: 16, height: 528}}, /initialGrid.height.*16.*512/],
  [{refinementGrids: []}, /refinementGrids.length.*1.*3/],
  [
    {refinementGrids: [{width: 16, height: 17}]},
    /refinementGrids\[0\].height must be a multiple of 16/
  ],
  [{frameCount: 65}, /frameCount.*1.*64/],
  [{queryCount: 257}, /queryCount.*1.*256/],
  [
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    /spatialContext.*does not support longitude-latitude/
  ],
  [
    {spatialContext: {coordinateSpace: 'planar', metric: 'native'}},
    /spatialContext.*does not support the native metric/
  ],
  [{maximumIterations: 9}, /maximumIterations.*0.*8/]
] as const)('refuses incompatible dimensions or work budgets %j', (patch, message) => {
  const {props} = fixture();
  expect(() => new GPUVideoPointTracking({...props, ...patch})).toThrow(
    new RegExp(`^tapir-node.*${message.source}`)
  );
});

it('refuses wrong or missing views, unsupported status words and aliasing', () => {
  const {props, view} = fixture();
  expect(() => new GPUVideoPointTracking({...props, video: view('float32', 1)})).toThrow(
    /^tapir-node.*video must have 4608 rows/
  );
  expect(() => new GPUVideoPointTracking({...props, mask: view('uint32', 7)})).toThrow(
    /^tapir-node.*mask must have 1536 rows/
  );
  const wrongFormat = view('uint32', 6) as unknown as GraphDataView<'float32'>;
  expect(() => new GPUVideoPointTracking({...props, queries: wrongFormat})).toThrow(
    /^tapir-node.*queries must be packed, uint32-aligned float32/
  );
  expect(() => new GPUVideoPointTracking({...props, weights: {}})).toThrow(
    /^tapir-node.*weights.resnet_torch.initial_conv.weight must be one packed view/
  );
  const stem = 'resnet_torch.initial_conv.weight';
  expect(
    () =>
      new GPUVideoPointTracking({
        ...props,
        weights: {...props.weights, [stem]: view('float32', 64 * 3 * 49 + 1)}
      })
  ).toThrow(/^tapir-node.*weights.resnet_torch.initial_conv.weight must have 9408 rows/);
  const output = {...props.output, validity: view('uint32', 12)};
  expect(() => new GPUVideoPointTracking({...props, output})).toThrow(
    /^tapir-node.*output.validity must have 6 rows/
  );
  const status = {...props.output.status, converged: view('uint32', 1)};
  expect(() => new GPUVideoPointTracking({...props, output: {...props.output, status}})).toThrow(
    /^tapir-node.*output.status.converged has no writer/
  );
  expect(
    () =>
      new GPUVideoPointTracking({
        ...props,
        output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}
      })
  ).toThrow(/^tapir-node.*output.status.complete must have 1 rows/);
  expect(
    () =>
      new GPUVideoPointTracking({
        ...props,
        output: {...props.output, expectedDistance: props.queries}
      })
  ).toThrow(/^tapir-node.*output.expectedDistance conflicts with queries/);
  expect(
    () =>
      new GPUVideoPointTracking({
        ...props,
        output: {...props.output, expectedDistance: props.output.occlusion}
      })
  ).toThrow(/^tapir-node.*output.occlusion conflicts with output.expectedDistance/);
});

it.each([
  false,
  true
])('refuses a non-enumerable status destination (inherited = %s)', inherited => {
  const {props, view} = fixture();
  const status = {...props.output.status};
  const record = inherited ? {} : status;
  Object.defineProperty(record, 'converged', {value: view('uint32', 1)});
  if (inherited) Object.setPrototypeOf(status, record);
  expect(
    () =>
      new GPUVideoPointTracking({
        ...props,
        output: {...props.output, status}
      })
  ).toThrow(/^tapir-node.*output.status.converged has no writer/);
});

it('refuses an input view without STORAGE and enforces graph ownership', () => {
  const {props, graph} = fixture();
  const buffer = graph.createTransientBuffer({
    id: 'copy-only-queries',
    byteLength: 24,
    usage: Buffer.COPY_DST
  });
  const queries = graph.createDataView(buffer, {format: 'float32', length: 6});
  expect(() => new GPUVideoPointTracking({...props, queries})).toThrow(
    /^tapir-node.*queries buffer usage must include Buffer.STORAGE/
  );
  const contributor = new GPUVideoPointTracking(props);
  const foreign = fixture();
  expect(() => contributor.getCommandNodes(foreign.graph)).toThrow(
    /^tapir-node.*graph.device must match device/
  );
  expect(() => contributor.getCommandNodes(new GPUCommandGraph(props.device))).toThrow(
    /^tapir-node.*views must belong to the target graph/
  );
});

it('validates the storage binding start rather than the packed view offset', () => {
  const {props, graph, buffer} = fixture();
  const queries = graph.createDataView(buffer(512), {
    format: 'float32',
    length: props.queries.length,
    byteOffset: 260
  });
  expect(() => new GPUVideoPointTracking({...props, queries})).not.toThrow();

  Object.assign(props.device.limits, {minStorageBufferOffsetAlignment: 512});
  expect(() => new GPUVideoPointTracking({...props, queries})).toThrow(
    /^tapir-node.*queries binding offset must be aligned to 512 bytes/
  );
});

it('preflights backbone bindings before adding any scratch or command nodes', () => {
  const context = fixture();
  const limit = 32 * 1024 * 1024;
  Object.assign(context.device.limits, {maxStorageBufferBindingSize: limit});
  const contributor = new GPUVideoPointTracking({
    ...context.props,
    initialGrid: {width: 512, height: 512}
  });
  const before = getAuditResourceCounts(context);
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(
    /^tapir-node.*backbone activation scratch.*limit 33554432/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('snapshots plan inputs and bounds the declared multi-resolution graph', () => {
  const {props, graph} = fixture(5);
  const contributor = new GPUVideoPointTracking(props);
  props.initialGrid.width = 27;
  props.refinementGrids[1].width = 17;
  props.maximumIterations = 0;
  props.weights['resnet_torch.initial_conv.weight'] = props.video;
  props.output.status.complete = props.output.status.iterationCount;

  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(
    sources.some(source => source.source.includes('deltaX * deltaX + deltaY * deltaY < 25'))
  ).toBe(true);
  expect(sources.some(source => source.source.includes('2.0 / 32.0, 2.0 / 16.0'))).toBe(true);
  const correlationSources = sources.filter(source =>
    source.source.includes('interpolateFeature(frame, channel, coordinate)')
  );
  const mixerSources = sources.filter(source => source.source.includes('let start = row * 49u'));
  expect(correlationSources.length).toBeGreaterThan(0);
  expect(mixerSources.length).toBeGreaterThan(0);
  for (const {source} of [...correlationSources, ...mixerSources]) {
    expect(findReservedIdentifiers(stripWGSLComments(source))).toEqual([]);
  }
  expect(
    nodes.some(
      node =>
        node.id.endsWith('cost-occ-sums') && node.workload?.operation === 'GPUSegmentedReduction'
    )
  ).toBe(true);
  expect(nodes.some(node => node.id.endsWith('level-0-round-3-update'))).toBe(true);
  expect(nodes.some(node => node.id.endsWith('level-1-reset'))).toBe(true);
  expect(nodes.some(node => node.id.endsWith('level-1-round-0-update'))).toBe(true);
  expect(nodes.some(node => node.id.endsWith('level-1-round-1-update'))).toBe(false);
});

it('declares typed operation ports and refuses conflicting logical names', () => {
  const {props} = fixture();
  const operationProps: VideoPointTrackingOperationProps = {
    ...props,
    video: 'video',
    queries: 'queries',
    weights: Object.fromEntries(Object.keys(props.weights).map(name => [name, name])),
    output: {
      positions: 'positions',
      occlusion: 'occlusion',
      expectedDistance: 'expectedDistance',
      validity: 'validity',
      status: {complete: 'complete', iterationCount: 'rounds', iterationLimitReached: 'limited'}
    }
  };
  const operation = new GPUVideoPointTrackingOperation(operationProps);
  expect(operation.outputs['positions']).toEqual({
    value: 'positions',
    format: 'float32',
    length: 12
  });
  expect(operation.outputs['iterationCount']).toEqual({
    value: 'rounds',
    format: 'uint32',
    length: 1
  });
  expect(
    () =>
      new GPUVideoPointTrackingOperation({
        ...operationProps,
        output: {...operationProps.output, positions: 'video'}
      })
  ).toThrow(/^tapir-node.*outputs.positions.*no other port uses/);
  const hiddenStatus = Object.defineProperty({...operationProps.output.status}, 'converged', {
    value: 'hidden-destination'
  });
  expect(
    () =>
      new GPUVideoPointTrackingOperation({
        ...operationProps,
        output: {...operationProps.output, status: hiddenStatus}
      })
  ).toThrow(/^tapir-node.*output.status.converged has no writer/);
  const inheritedStatus = {...operationProps.output.status};
  Object.setPrototypeOf(inheritedStatus, hiddenStatus);
  expect(
    () =>
      new GPUVideoPointTrackingOperation({
        ...operationProps,
        output: {...operationProps.output, status: inheritedStatus}
      })
  ).toThrow(/^tapir-node.*output.status.converged has no writer/);
  operation.destroy();
});
