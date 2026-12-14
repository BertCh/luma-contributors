// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {GPUImageFeatureMatchOperation} from '../../../src/raster-analysis/image-feature-match/gpu-image-feature-match-operation';
import {
  GPUImageFeatureMatch,
  type GPUImageFeatureMatchProps
} from '../../../src/raster-analysis/image-feature-match/gpu-image-feature-match';
import {
  getGPUImageFeatureMatchParameterValues,
  getXFeatWeightLayout
} from '../../../src/raster-analysis/image-feature-match/image-feature-match-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import checkpoint from './fixtures/checkpoint.json';
import synthetic from './fixtures/synthetic.json';
import {
  AFFINE_SEED_CASES,
  band,
  decodeFloat32,
  getAffineSample,
  getXFeatOperationProps,
  outputViews,
  REDUCED_CHANNELS,
  texturedBand
} from './xfeat-test-data';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(real = false, size = 32) {
  const context = createKernelAuditContext('xfeat');
  const {device, view} = context;
  devices.push(device);
  const channels = real ? undefined : {...REDUCED_CHANNELS};
  const layout = getXFeatWeightLayout(channels);
  const grid = {width: size, height: size};
  const keypointCount = real ? 4096 : 12;
  const props: GPUImageFeatureMatchProps = {
    id: 'xfeat-node',
    first: {grid, bands: [band(view('float32', size * size))]},
    second: {grid: {...grid}, bands: [band(view('float32', size * size))]},
    weights: {layout, shards: layout.shardLengths.map(length => view('float32', length))},
    channels,
    keypointCount,
    maximumIterations: real ? 256 : 8,
    parameters: view('float32', 5),
    output: outputViews(
      (name, format, length) => view(format, length, name),
      keypointCount,
      3,
      true
    )
  };
  return {...context, props};
}

it('records independent dustbin, border and mutual-neighbour answers', () => {
  expect(synthetic.handChecks.dustbinPixel).toBeCloseTo(1 / 66, 15);
  expect(synthetic.handChecks.bilinearMiddle).toBe(10);
  expect(synthetic.handChecks.bilinearBorder).toBe(1);
  expect(synthetic.handChecks.mutual).toEqual({
    leftRows: [0, 2],
    rightRows: [0, 1],
    scores: [1, 0.8]
  });
  expect(synthetic.handChecks.threshold).toEqual({leftRows: [0], rightRows: [0], scores: [1]});
  expect(decodeFloat32(synthetic.first.descriptors)).toHaveLength(12 * 64);
  expect(checkpoint.inlierCount).toBeGreaterThan(30);
  expect(checkpoint.inlierCount).toBeLessThan(checkpoint.matches.leftRows.length);
  expect(checkpoint.affine).not.toBeNull();
  checkpoint.affine?.forEach((value, index) => {
    expect(value).toBeCloseTo([1, 0, 8, 0, 1, -8][index], 10);
  });
});

it('describes the full sparse XFeat checkpoint and packs exact per-frame seed halves', () => {
  const layout = getXFeatWeightLayout();
  expect(layout.shardLengths).toHaveLength(9);
  expect(layout.shardLengths.reduce((total, length) => total + length, 0)).toBe(659282);
  expect(Object.keys(layout.layers)).toHaveLength(27);
  expect(layout.layers['block5.2'].shape).toEqual([128, 128, 3, 3]);
  expect(layout.layers['keypoint_head.3'].shape).toEqual([65, 64, 1, 1]);
  expect(Array.from(getGPUImageFeatureMatchParameterValues({seed: 0x1234fedc})).slice(3)).toEqual([
    0xfedc, 0x1234
  ]);
  expect(() => getGPUImageFeatureMatchParameterValues({seed: -1})).toThrow(
    /^image-feature-match.*seed.*0.*4294967295/
  );
  expect(() => getGPUImageFeatureMatchParameterValues({detectionThreshold: NaN})).toThrow(
    /^image-feature-match.*detectionThreshold.*0.*1/
  );
  expect(() => getGPUImageFeatureMatchParameterValues({cosineThreshold: 2})).toThrow(
    /^image-feature-match.*cosineThreshold.*-1.*1/
  );
  expect(() => getGPUImageFeatureMatchParameterValues({inlierRadius: -1})).toThrow(
    /^image-feature-match.*inlierRadius.*0.*512/
  );
});

it('refuses unsupported image, channel, K and fit settings before any graph declarations', () => {
  const context = fixture();
  const {props, view} = context;
  const before = getAuditResourceCounts(context);
  const refuse = (change: Partial<GPUImageFeatureMatchProps>, message: RegExp) =>
    expect(() => new GPUImageFeatureMatch({...props, ...change})).toThrow(message);
  refuse(
    {first: {...props.first, grid: {width: 31, height: 32}}},
    /^xfeat-node.*first.grid.width.*32.*512/
  );
  refuse(
    {second: {...props.second, grid: {width: 32, height: 513}}},
    /^xfeat-node.*second.grid.height.*32.*512/
  );
  refuse(
    {first: {...props.first, bands: [] as unknown as GPUImageFeatureMatchProps['first']['bands']}},
    /^xfeat-node.*first.bands.*one grayscale or three RGB/
  );
  refuse(
    {first: {...props.first, bands: [{...props.first.bands[0], noDataValue: 0}]}},
    /^xfeat-node.*first.bands\[0\].noDataValue.*validity/
  );
  refuse(
    {first: {...props.first, bands: [{...props.first.bands[0], scale: 2}]}},
    /^xfeat-node.*first.bands\[0\].scale and offset.*1 and 0/
  );
  refuse(
    {
      first: {
        ...props.first,
        bands: [band(props.first.bands[0].storage.values, props.output.first.status.count)]
      }
    },
    /^xfeat-node.*first.bands\[0\].validity.*1024 rows/
  );
  refuse(
    {first: {...props.first, bands: [band(props.output.first.scores)]}},
    /^xfeat-node.*first.bands\[0\].values.*1024 rows/
  );
  refuse({keypointCount: 4097}, /^xfeat-node.*keypointCount.*1.*4096/);
  refuse({channels: {...REDUCED_CHANNELS, stem: 0}}, /^xfeat-node.*channels.stem.*1/);
  refuse({maximumIterations: 257}, /^xfeat-node.*maximumIterations.*1.*256/);
  refuse(
    {maximumIterations: undefined},
    /^xfeat-node.*output.affine and maximumIterations must be supplied together/
  );
  refuse(
    {parameters: props.output.matches.leftRows as unknown as GraphDataView<'float32'>},
    /^xfeat-node.*parameters.*packed.*float32/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
  refuse({parameters: view('float32', 4)}, /^xfeat-node.*parameters.*5 rows/);
});

it('checks sharded layer names, shapes, offsets and binding bytes', () => {
  const {props, device, view} = fixture();
  const {weights} = props;
  const layout = weights.layout;
  const layers = layout.layers;
  const skip = layers['skip1.1'];
  const patch = (change: Partial<typeof layout>) =>
    new GPUImageFeatureMatch({...props, weights: {...weights, layout: {...layout, ...change}}});
  expect(() => patch({shardLengths: []})).toThrow(
    /^xfeat-node.*weights.shards length.*shardLengths/
  );
  expect(() => patch({layers: {}})).toThrow(/^xfeat-node.*weights.layout.layers.*exactly 27/);
  const {'skip1.1': removed, ...remaining} = layers;
  expect(() => patch({layers: {...remaining, unexpected: removed}})).toThrow(
    /^xfeat-node.*weights.layout.layers\[skip1.1\] must exist/
  );
  expect(() => patch({layers: {...layers, 'skip1.1': {...skip, shape: [2, 1, 1, 1]}}})).toThrow(
    /^xfeat-node.*skip1.1.*shape.*4, 1, 1, 1/
  );
  expect(() => patch({layers: {...layers, 'skip1.1': {...skip, shard: 9}}})).toThrow(
    /^xfeat-node.*skip1.1.*shard.*0.*8/
  );
  expect(() => patch({layers: {...layers, 'skip1.1': {...skip, offset: -1}}})).toThrow(
    /^xfeat-node.*skip1.1.*offset.*0/
  );
  expect(() =>
    patch({layers: {...layers, 'block1.0': {...layers['block1.0'], offset: 1}}})
  ).toThrow(/^xfeat-node.*block1.0.*offset must equal 0/);
  expect(() =>
    patch({shardLengths: layout.shardLengths.map((length, index) => length + Number(index === 0))})
  ).toThrow(/^xfeat-node.*weights.layout.shardLengths\[0\].*packed extent 8/);
  const shortShard = [view('float32', 7), ...weights.shards.slice(1)];
  expect(
    () => new GPUImageFeatureMatch({...props, weights: {...weights, shards: shortShard}})
  ).toThrow(/^xfeat-node.*weights.shards\[0\].*8 rows/);

  const limits = device.limits;
  Object.defineProperty(device, 'limits', {value: {...limits, maxStorageBufferBindingSize: 6000}});
  expect(() => new GPUImageFeatureMatch(props)).toThrow(/^xfeat-node.*binding \(limit 6000\)/);
});

it('checks maxBufferSize per activation allocation even when the aggregate estimate is larger', () => {
  const {props, view, device} = fixture(false, 512);
  const mebibyte = 1024 ** 2;
  const activationBytes = 128 * mebibyte;
  const limits = {
    ...device.limits,
    maxStorageBufferBindingSize: activationBytes,
    maxBufferSize: 256 * mebibyte
  };
  Object.defineProperty(device, 'limits', {value: limits});
  const channels = {...REDUCED_CHANNELS, stem: 128};
  const layout = getXFeatWeightLayout(channels);
  const wide = {
    ...props,
    channels,
    weights: {layout, shards: layout.shardLengths.map(length => view('float32', length))}
  };
  expect(new GPUImageFeatureMatch(wide).estimatedPeakActivationByteLength).toBeGreaterThan(
    limits.maxBufferSize
  );
  Object.defineProperty(device, 'limits', {
    value: {...limits, maxBufferSize: activationBytes - 4}
  });
  expect(() => new GPUImageFeatureMatch(wide)).toThrow(
    /^xfeat-node.*first activation block1.0 buffer bytes.*134217724/
  );
});

it('refuses parameters without storage usage before changing graph resources', () => {
  const context = fixture();
  const {device, graph, props} = context;
  const buffer = device.createBuffer({byteLength: 20, usage: Buffer.COPY_DST});
  const handle = graph.importBuffer(
    {id: 'copy-only-parameters', byteLength: 20, usage: Buffer.COPY_DST},
    buffer
  );
  const parameters = graph.createDataView(handle, {format: 'float32', length: 5});
  const before = getAuditResourceCounts(context);
  expect(() => new GPUImageFeatureMatch({...props, parameters})).toThrow(
    /^xfeat-node parameters buffer usage must include Buffer\.STORAGE/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('keeps both checkpoint textures inside the input domain, including the reviewed peak', () => {
  const {width, height, translation} = checkpoint;
  const first = texturedBand(width, height);
  const second = texturedBand(width, height, translation[0], translation[1]);
  const sample = first[39 * width + 87];
  expect(sample).toBe(Math.fround(1074 / 1152));
  expect(second[31 * width + 95]).toBe(sample);
  for (const image of [first, second]) {
    expect(image.every(value => Number.isFinite(value) && value >= 0 && value <= 1)).toBe(true);
  }
});

it('pins XFeat affine draws and distinct triples against the shared CPU Philox', () => {
  for (const {seed, draws, rows} of AFFINE_SEED_CASES) {
    expect(getAffineSample(seed, 0, 6)).toEqual({draws, rows});
  }
});

it('checks caller output sizes, status vocabulary, aliases and graph ownership', () => {
  const {props, view} = fixture();
  const {output} = props;
  const refuse = (changed: typeof output, expected: RegExp) =>
    expect(() => new GPUImageFeatureMatch({...props, output: changed})).toThrow(expected);
  refuse(
    {...output, matches: {...output.matches, scores: view('float32', 4)}},
    /^xfeat-node.*output.matches.scores.*3 rows/
  );
  refuse(
    {...output, first: {...output.first, coordinates: view('float32', 12)}},
    /^xfeat-node.*output.first.coordinates.*24 rows/
  );
  refuse(
    {
      ...output,
      matches: {...output.matches, status: {...output.matches.status, count: view('uint32', 2)}}
    },
    /^xfeat-node.*output.matches.status.count.*1 rows?/
  );
  const unsupportedStatus = {...output.matches.status, unresolvedCount: view('uint32', 1)};
  refuse(
    {...output, matches: {...output.matches, status: unsupportedStatus}},
    /^xfeat-node.*status.unresolvedCount.*count, requiredCount, overflow, complete/
  );
  refuse(
    {...output, matches: {...output.matches, rightRows: output.matches.leftRows}},
    /^xfeat-node.*output.matches.rightRows.*disjoint|^xfeat-node.*output.matches.leftRows.*output.matches.rightRows/
  );
  refuse(
    {
      ...output,
      matches: {
        ...output.matches,
        status: {...output.matches.status, count: output.first.status.count}
      }
    },
    /^xfeat-node.*output.*count/
  );
  const foreign = fixture();
  refuse(
    {...output, first: {...output.first, descriptors: foreign.props.output.first.descriptors}},
    /^xfeat-node.*output.first.descriptors.*parameters graph/
  );
});

it.each([
  ['first', 'requiredCount', 'first', 'count'],
  ['first', 'requiredCount', 'first', 'overflow'],
  ['second', 'requiredCount', 'second', 'count'],
  ['second', 'requiredCount', 'second', 'overflow'],
  ['matches', 'overflow', 'matches', 'complete'],
  ['first', 'invalidCount', 'matches', 'complete'],
  ['second', 'invalidCount', 'matches', 'complete']
] as const)('refuses sharing read-only %s.%s and writable %s.%s status storage', (readSide, readOnly, writeSide, writable) => {
  const context = fixture();
  const {props, graph, buffer} = context;
  const storage = buffer(260);
  const readView = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset: 0});
  const writeView = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset: 256});
  const readOutput = {
    ...props.output,
    [readSide]: {
      ...props.output[readSide],
      status: {...props.output[readSide].status, [readOnly]: readView}
    }
  };
  const output = {
    ...readOutput,
    [writeSide]: {
      ...readOutput[writeSide],
      status: {...readOutput[writeSide].status, [writable]: writeView}
    }
  };
  const before = getAuditResourceCounts(context);
  expect(() => new GPUImageFeatureMatch({...props, output})).toThrow(
    `xfeat-node output.${writeSide}.status.${writable} must not share a buffer with read-only output.${readSide}.status.${readOnly}`
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('accepts maximumIterations as the affine budget in both contributor forms', () => {
  const {props} = fixture();
  expect(new GPUImageFeatureMatch({...props, maximumIterations: 64})).toBeInstanceOf(
    GPUImageFeatureMatch
  );

  const namedProps = getXFeatOperationProps(64);
  const operation = new GPUImageFeatureMatchOperation(namedProps);
  try {
    expect(operation.outputs['affine.status.iterationCount']).toEqual({
      value: 'iterationCount',
      format: 'uint32',
      length: 1
    });
    expect(
      () => new GPUImageFeatureMatchOperation({...namedProps, maximumIterations: 257})
    ).toThrow(/^xfeat-operation.*maximumIterations.*1.*256/);
  } finally {
    operation.destroy();
  }
});

it('refuses absent ports, invalid device profiles and read/write aliases by name', () => {
  const {props, view, device} = fixture();
  const refuse = (change: Partial<GPUImageFeatureMatchProps>, message: RegExp) =>
    expect(() => new GPUImageFeatureMatch({...props, ...change})).toThrow(message);
  const absent = <Value>() => undefined as unknown as Value;
  refuse({first: absent()}, /^xfeat-node.*first must supply a grid and bands/);
  refuse({first: {...props.first, grid: absent()}}, /^xfeat-node.*first.grid.*width and height/);
  refuse(
    {first: {...props.first, bands: [absent()]}},
    /^xfeat-node.*first.bands\[0\].*float32 buffer band/
  );
  const invalidBand = {...props.first.bands[0], format: 'uint32' as 'float32'};
  refuse(
    {first: {...props.first, bands: [invalidBand]}},
    /^xfeat-node.*first.bands\[0\].*float32 buffer band/
  );
  refuse({output: absent()}, /^xfeat-node.*output must supply first, second and matches/);
  refuse(
    {output: {...props.output, second: absent()}},
    /^xfeat-node.*output.second.*keypoint output views/
  );
  refuse(
    {output: {...props.output, matches: absent()}},
    /^xfeat-node.*output.matches.*match output views/
  );
  const {matches} = props.output;
  refuse(
    {output: {...props.output, matches: {...matches, status: absent()}}},
    /^xfeat-node.*matches.status must supply count/
  );
  refuse(
    {output: {...props.output, matches: {...matches, leftRows: view('uint32', 13)}}},
    /^xfeat-node.*matches.leftRows length.*1.*12/
  );
  refuse(
    {
      output: {
        ...props.output,
        matches: {...matches, status: {...matches.status, overflow: absent()}}
      }
    },
    /^xfeat-node.*matches.status.overflow must supply one uint32 row/
  );
  const parameters = view('float32', 5);
  const alias = outputViews(
    (name, format, length) => view(format, length, `alias-${name}`),
    12,
    5,
    true
  );
  refuse(
    {parameters, output: {...alias, matches: {...alias.matches, scores: parameters}}},
    /^xfeat-node.*matches.scores.*parameters/
  );
  refuse({weights: absent()}, /^xfeat-node.*weights must supply shards and layout/);
  refuse(
    {weights: {...props.weights, layout: absent()}},
    /^xfeat-node.*weights.layout.*shardLengths and layers/
  );
  refuse(
    {weights: {shards: [], layout: {shardLengths: [], layers: {}}}},
    /^xfeat-node.*weights.shards length.*1.*27/
  );
  const limits = device.limits;
  Object.defineProperty(device, 'limits', {value: {...limits, maxStorageBuffersPerShaderStage: 7}});
  refuse({}, /^xfeat-node.*device.maxStorageBuffersPerShaderStage.*at least 8/);
  Object.defineProperty(device, 'limits', {value: {...limits, maxComputeWorkgroupSizeX: 128}});
  refuse({}, /^xfeat-node.*device workgroup X and invocation limits.*at least 256/);
  Object.defineProperty(device, 'limits', {value: {...limits, maxBufferSize: 4000}});
  refuse({}, /^xfeat-node.*first.bands\[0\].values buffer bytes.*4000/);
  Object.defineProperty(device, 'limits', {value: limits});
  const foreign = fixture().graph;
  const contributor = new GPUImageFeatureMatch(props);
  expect(() => contributor.getCommandNodes(foreign)).toThrow(/^xfeat-node.*target graph/);
});

it('accepts repacking at layer boundaries and refuses unused trailing shard storage', () => {
  const {props, view} = fixture();
  const {layout} = props.weights;
  let offset = 0;
  const layers = Object.fromEntries(
    Object.entries(layout.layers).map(([name, layer]) => {
      const [outputs, inputs, height, width] = layer.shape;
      const record = {...layer, offset, shard: 0};
      offset += outputs * (inputs * height * width + 1);
      return [name, record];
    })
  );
  function packed(length: number) {
    return new GPUImageFeatureMatch({
      ...props,
      weights: {layout: {layers, shardLengths: [length]}, shards: [view('float32', length)]}
    });
  }
  expect(packed(offset)).toBeInstanceOf(GPUImageFeatureMatch);
  expect(() => packed(offset + 1)).toThrow(
    /^xfeat-node.*weights.layout.shardLengths\[0\].*packed extent/
  );
});

it('checks the planned storage binding against the device before declaring resources', () => {
  const context = fixture();
  const {device, graph, props} = context;
  const contributor = new GPUImageFeatureMatch(props);
  const before = getAuditResourceCounts(context);
  Object.defineProperty(device, 'limits', {
    value: {...device.limits, maxStorageBufferBindingSize: 1024}
  });
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^xfeat-node.*largest planned storage binding.*limit 1024/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('snapshots topology and reflects the maximum-profile graph within its node and storage budgets', () => {
  const {props, graph} = fixture(true, 512);
  const before = getAuditResourceCounts({graph, device: graph.device});
  const contributor = new GPUImageFeatureMatch(props);
  expect(getAuditResourceCounts({graph, device: graph.device})).toEqual(before);
  const originalCoordinates = props.output.first.coordinates;
  props.first.grid.width = 31;
  props.output.first.coordinates = props.output.first.scores;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(contributor.estimatedPeakActivationByteLength).toBeLessThanOrEqual(
    graph.device.limits.maxBufferSize
  );
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(sources.length).toBeGreaterThan(55);
  for (const {source} of sources) {
    expect(new WgslReflect(source).entry.compute).toHaveLength(1);
  }
  expect(sources.some(({source}) => source.includes('channel < 65u'))).toBe(true);
  expect(sources.some(({source}) => source.includes('atomicAdd(&votes'))).toBe(true);
  expect(
    nodes.some(node =>
      node.resources?.some(
        resource => 'buffer' in resource && resource.buffer === originalCoordinates
      )
    )
  ).toBe(true);
});

it('declares operation outputs and checks logical names and capacity before lowering', () => {
  const props = getXFeatOperationProps();
  const operation = new GPUImageFeatureMatchOperation(props);
  try {
    expect(operation.inputs['weightShard0']).toBe('weights0');
    expect(operation.outputs['first.descriptors']).toEqual({
      value: 'firstDescriptors',
      format: 'float32',
      length: 768
    });
    expect(operation.outputs['matches.status.complete']).toEqual({
      value: 'complete',
      format: 'uint32',
      length: 1
    });
    expect(() => new GPUImageFeatureMatchOperation({...props, matchCapacity: 13})).toThrow(
      /^xfeat-operation.*matchCapacity.*1.*12/
    );
    expect(() => new GPUImageFeatureMatchOperation({...props, parameters: ''})).toThrow(
      /^xfeat-operation.*inputs.parameters.*non-empty graph value name/
    );
    expect(
      () =>
        new GPUImageFeatureMatchOperation({
          ...props,
          output: {
            ...props.output,
            matches: {...props.output.matches, scores: 'leftImage'}
          }
        })
    ).toThrow(/^xfeat-operation.*outputs.matches.scores.*no other port uses/);
  } finally {
    operation.destroy();
  }
});
