// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPURasterPrithviEncoder,
  GPURasterPrithviEncoderOperation,
  getPrithviEncoderWeightLayout,
  packPrithviEncoderWeights,
  type GPURasterPrithviEncoderProps,
  type PrithviRasterFrame
} from '../../../src/raster-analysis/prithvi-encoder/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  computePrithviReference,
  makeReferenceHls,
  REFERENCE_BLOCKS,
  referenceGelu,
  referenceLayerNorm,
  referencePatchPosition,
  referenceSinCos
} from './prithvi-encoder-reference';
import {
  makePrithviTestCheckpoint,
  testBand,
  testFrame,
  TEST_GRID,
  TEST_LOCATION,
  TEST_LOCATION_CONTEXT,
  TEST_TIME,
  TEST_WEIGHT_SHARD_BYTES
} from './prithvi-encoder-test-data';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture() {
  const context = createKernelAuditContext('prithvi-test');
  const {device, view} = context;
  devices.push(device);
  // Match the WebGPU limits used by the shared neural kernel audit fixtures.
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const layout = getPrithviEncoderWeightLayout(TEST_WEIGHT_SHARD_BYTES);
  const pixelCount = TEST_GRID.width * TEST_GRID.height;
  const frames = Array.from({length: 2}, () =>
    testFrame(
      Array.from({length: 6}, () =>
        testBand(view('float32', pixelCount), view('uint32', pixelCount))
      )
    )
  );
  const props = {
    id: 'prithvi-test',
    grid: {...TEST_GRID} as GPURasterMetadata,
    frames,
    standardize: true,
    weights: layout.bufferLengths.map(length => view('float32', length)),
    maximumWeightBufferBytes: TEST_WEIGHT_SHARD_BYTES,
    temporalCoordinates: view('float32', 4),
    locationCoordinates: view('float32', 2),
    spatialContext: {...TEST_LOCATION_CONTEXT},
    output: {
      vectors: view('float32', 6 * 384),
      validity: view('uint32', 6),
      status: {complete: view('uint32', 1)}
    }
  } satisfies GPURasterPrithviEncoderProps;
  return {...context, props, layout};
}

it.each([
  {
    limits: {maxBindingsPerBindGroup: 6},
    error: /^prithvi-test bindings per group must be at most 6/
  },
  {limits: {maxBindGroups: 0}, error: /^prithvi-test bind group count must be at most 0/}
])('refuses insufficient bind group limits ($limits) before declaring scratch', ({
  limits,
  error
}) => {
  const context = fixture();
  const contributor = new GPURasterPrithviEncoder(context.props);
  Object.assign(context.device.limits, limits);
  const before = getAuditResourceCounts(context);
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(error);
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('validates packed HLS rasters, coordinates, weights and caller-owned output contracts', () => {
  const {props, view, graph, buffer} = fixture();
  const refuse = (changes: Partial<GPURasterPrithviEncoderProps>, message: RegExp) => {
    expect(() => new GPURasterPrithviEncoder({...props, ...changes})).toThrow(
      new RegExp(`^prithvi-test ${message.source}`)
    );
  };
  refuse({frames: null as unknown as PrithviRasterFrame[]}, /frames must be an array/);
  refuse({frames: []}, /frames\.length.*\[1, 4\]/);
  refuse({frames: Array.from({length: 5}, () => props.frames[0])}, /frames\.length.*\[1, 4\]/);
  refuse({grid: {...TEST_GRID, width: 40}}, /grid width and height.*multiples of 16/);
  refuse({grid: {...TEST_GRID, height: 240}}, /grid width and height.*224/);
  refuse(
    {grid: {...TEST_GRID, affine: [1, 2] as unknown as GPURasterMetadata['affine']}},
    /grid\.affine must contain six finite values/
  );
  refuse({grid: {...TEST_GRID, affine: [1, 2, 0, 2, 4, 0]}}, /grid\.affine.*nonsingular/);
  refuse({standardize: 0 as unknown as boolean}, /standardize must be boolean/);
  refuse(
    {frames: [{} as PrithviRasterFrame]},
    /frames\[0\]\.blue must supply a float32 buffer band/
  );
  const changeBlue = (blue: Partial<PrithviRasterFrame['blue']>) => ({
    frames: [{...props.frames[0], blue: {...props.frames[0].blue, ...blue}}, props.frames[1]]
  });
  refuse(changeBlue({scale: 0.0001}), /frames\[0\]\.blue scale\/offset.*1\/0/);
  refuse(changeBlue({noDataValue: -9999}), /frames\[0\]\.blue\.noDataValue.*validity/);
  refuse(
    changeBlue({validity: view('uint32', 1)}),
    /frames\[0\]\.blue\.validity must have 1536 rows/
  );
  refuse(
    changeBlue({
      storage: {kind: 'buffer', values: view('uint32', 1536) as unknown as GraphDataView<'float32'>}
    }),
    /frames\[0\]\.blue\.storage\.values.*float32/
  );
  refuse({temporalCoordinates: view('float32', 2)}, /temporalCoordinates must have 4 rows/);
  refuse({locationCoordinates: view('float32', 3)}, /locationCoordinates must have 2 rows/);
  refuse({spatialContext: undefined}, /spatialContext must accompany locationCoordinates/);
  refuse({spatialContext: {coordinateSpace: 'planar', metric: 'none'}}, /spatialContext.*planar/);
  refuse(
    {spatialContext: {...TEST_LOCATION_CONTEXT, datum: 'EPSG:4269'}},
    /spatialContext\.datum must be WGS84/
  );
  refuse({maximumWeightBufferBytes: 1024}, /weights tensor.*maximumWeightBufferBytes/);
  refuse({weights: []}, /weights must have \d+ rows/);
  refuse(
    {weights: [view('float32', 1), ...props.weights.slice(1)]},
    /weights\[0\] must have \d+ rows/
  );
  refuse(
    {output: {...props.output, vectors: view('float32', 2303)}},
    /output\.vectors must have 2304 rows/
  );
  refuse(
    {output: {...props.output, validity: view('uint32', 5)}},
    /output\.validity must have 6 rows/
  );
  refuse(
    {output: {...props.output, status: {} as typeof props.output.status}},
    /output\.status must supply complete/
  );
  refuse(
    {output: {...props.output, status: {complete: view('uint32', 2)}}},
    /output\.status\.complete must have 1 rows/
  );
  refuse(
    {
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          overflow: props.output.status.complete
        } as typeof props.output.status
      }
    },
    /output\.status\.overflow.*supported fields: complete/
  );
  const statusView = graph.createDataView(props.output.validity.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: props.output.validity.byteOffset
  });
  refuse(
    {output: {...props.output, status: {complete: statusView}}},
    /.*logical byte ranges must not overlap/
  );
  const packed = buffer(28, 'packed-validity-and-complete');
  const packedValidity = graph.createDataView(packed, {format: 'uint32', length: 6});
  const packedComplete = graph.createDataView(packed, {
    format: 'uint32',
    length: 1,
    byteOffset: 24
  });
  expect(
    () =>
      new GPURasterPrithviEncoder({
        ...props,
        output: {...props.output, validity: packedValidity, status: {complete: packedComplete}}
      })
  ).not.toThrow();
  const shared = buffer(2304 * 4 + 64, 'shared-aligned-binding');
  const shiftedVectors = graph.createDataView(shared, {
    format: 'float32',
    length: 2304,
    byteOffset: 64
  });
  const precedingValidity = graph.createDataView(shiftedVectors.buffer, {
    format: 'uint32',
    length: 6
  });
  refuse(
    {output: {...props.output, vectors: shiftedVectors, validity: precedingValidity}},
    /.*aligned binding byte ranges must not overlap/
  );
  const readFromOutput = graph.createDataView(props.output.vectors.buffer, {
    format: 'float32',
    length: 1536,
    byteOffset: props.output.vectors.byteOffset
  });
  refuse(
    changeBlue({storage: {kind: 'buffer', values: readFromOutput}}),
    /outputs.*output\.vectors.*frames\[0\]\.blue/
  );
});

it('keeps the captured bindings and derives area and point patch affines', () => {
  const {props, graph, view} = fixture();
  const point = new GPURasterPrithviEncoder({
    ...props,
    grid: {...props.grid, pixelInterpretation: 'point'}
  });
  expect(point.embeddingGrid.affine).toEqual([480, 32, 340, 64, -480, 205]);
  const contributor = new GPURasterPrithviEncoder(props);
  const capturedComplete = props.output.status.complete;
  expect(contributor.embeddingGrid.affine).toEqual([480, 32, 100, 64, -480, 400]);
  expect(contributor.embeddingGrid.coordinateReferenceSystem).toEqual(
    TEST_GRID.coordinateReferenceSystem
  );
  expect([contributor.embeddingGrid.width, contributor.embeddingGrid.height]).toEqual([3, 2]);
  expect([contributor.pixelCount, contributor.dimensions]).toEqual([6, 384]);
  props.frames.splice(0);
  props.grid.width = 16;
  props.weights.splice(0);
  props.output.status.complete = view('uint32', 3);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(contributor.getCommandNodes(graph)).toBe(nodes);
  const statusWriter = nodes.find(node => node.id === 'prithvi-test-publish-status');
  const written = statusWriter?.resources?.find(
    resource => resource.usage === 'storage-read-write'
  );
  expect(written && 'buffer' in written ? written.buffer : undefined).toBe(capturedComplete);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  const sources = kernels.map(kernel => kernel.source);
  for (const {id, source} of kernels) expect(() => new WgslReflect(source), id).not.toThrow();
  expect(sources.filter(source => source.includes('leftTile'))).toHaveLength(49);
  expect(sources.filter(source => source.includes('TOKEN_CAPACITY = 13u'))).toHaveLength(12);
  expect(
    sources.some(
      source =>
        source.includes('getPrithviMetadataPhase(coordinate, frequencyIndex)') &&
        source.includes('latitude')
    )
  ).toBe(true);
  const finalProjection = kernels.find(kernel => kernel.id.includes('block-11-contract-epilogue'));
  expect(finalProjection?.source).toContain('abs(value) <= 1.7014117331926443e+38');
  expect(finalProjection?.source).toContain('select(0.0, value, usable)');
  expect(
    sources.some(source => source.includes('sampleBicubic') && source.includes('positionStart'))
  ).toBe(true);
  expect(sources.some(source => source.includes('1u + frame * 6u + patchIndex'))).toBe(true);
});

it('captures the second frame before a band getter removes it from the input array', () => {
  const {props, graph} = fixture();
  const frames = [...props.frames];
  const firstBlue = frames[0].blue;
  frames[0] = {
    ...frames[0],
    get blue() {
      frames.pop();
      return firstBlue;
    }
  };
  const contributor = new GPURasterPrithviEncoder({...props, frames});
  expect(frames).toHaveLength(1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.filter(node => node.id.startsWith('prithvi-test-gather-1-'))).toHaveLength(6);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(contributor.dimensions).toBe(384);
});

it('reports adjacent tiles in level-zero patch coordinates and validates optional metadata', () => {
  const {props} = fixture();
  const first = new GPURasterPrithviEncoder({
    ...props,
    grid: {...props.grid, level: 0, levelZeroOrigin: [32, 16]}
  }).embeddingGrid;
  const second = new GPURasterPrithviEncoder({
    ...props,
    grid: {
      ...props.grid,
      level: 0,
      levelZeroOrigin: [80, 16],
      affine: [30, 2, 1540, 4, -30, 592]
    }
  }).embeddingGrid;
  expect([first.level, second.level]).toEqual([0, 0]);
  expect([first.levelZeroOrigin, second.levelZeroOrigin]).toEqual([
    [2, 1],
    [5, 1]
  ]);
  expect(second.affine[2] - first.affine[2]).toBe(first.width * first.affine[0]);
  expect(second.affine[5] - first.affine[5]).toBe(first.width * first.affine[3]);
  const overview = new GPURasterPrithviEncoder({
    ...props,
    grid: {...props.grid, level: 2, levelZeroOrigin: [36, 17]}
  }).embeddingGrid;
  expect([overview.level, overview.levelZeroOrigin]).toEqual([2, [2.25, 1.0625]]);
  expect(() => new GPURasterPrithviEncoder({...props, grid: {...props.grid, level: -1}})).toThrow(
    /^prithvi-test grid\.level.*integer/
  );
  expect(
    () =>
      new GPURasterPrithviEncoder({
        ...props,
        grid: {...props.grid, levelZeroOrigin: [Infinity, 16]}
      })
  ).toThrow(/^prithvi-test grid\.levelZeroOrigin.*finite/);
});

it('packs checkpoint matrices and generates position axes with the 72/72/48 split', () => {
  const checkpoint = makePrithviTestCheckpoint();
  const layout = getPrithviEncoderWeightLayout(TEST_WEIGHT_SHARD_BYTES);
  const buffers = packPrithviEncoderWeights(checkpoint, TEST_WEIGHT_SHARD_BYTES);
  expect(buffers.map(buffer => buffer.length)).toEqual(layout.bufferLengths);
  expect(buffers.length).toBeGreaterThan(1);
  expect(layout.bufferLengths.every(length => length * 4 <= TEST_WEIGHT_SHARD_BYTES)).toBe(true);
  expect(Object.values(layout.tensors).every(tensor => tensor.offset % 64 === 0)).toBe(true);
  const patch = layout.tensors['patch_embed.proj.weight'];
  expect(buffers[patch.buffer][patch.offset + 18 * 192]).toBe(0.5);
  expect(buffers[patch.buffer][patch.offset + (5 * 256 + 33) * 192]).toBe(-0.25);
  const positions = layout.tensors['pos_embed'];
  const table = buffers[positions.buffer];
  expect(table.slice(positions.offset, positions.offset + 192).every(value => value === 0)).toBe(
    true
  );
  const token = positions.offset + (1 + 196 + 14 + 2) * 192;
  expect(table[token]).toBeCloseTo(Math.sin(2), 6);
  expect(table[token + 72]).toBeCloseTo(Math.sin(1), 6);
  expect(table[token + 144]).toBeCloseTo(Math.sin(1), 6);
  expect(() =>
    packPrithviEncoderWeights({...checkpoint, 'encoder.cls_token': new Float32Array(1)})
  ).toThrow(/^raster-prithvi-encoder weights tensor cls_token must have 192 rows/);
  expect(() => packPrithviEncoderWeights({})).toThrow(
    /^raster-prithvi-encoder weights tensor cls_token must be a Float32Array/
  );
});

it('checks the float64 oracle against closed forms and observes both coordinate inputs', () => {
  expect(referenceSinCos(0, 4)).toEqual([0, 0, 1, 1]);
  expect(referenceGelu(1)).toBeCloseTo(0.841344746068543, 13);
  expect(referenceGelu(-1)).toBeCloseTo(-0.158655253931457, 13);
  const expectedMidpoint =
    (Math.sin(6) + Math.sin(7)) / 2 +
    (3 / 32) * (Math.sin(7) - Math.sin(5) - Math.sin(8) + Math.sin(6));
  const position = referencePatchPosition(1, 0, 1, 3, 1);
  expect(position[0]).toBeCloseTo(expectedMidpoint, 13);
  expect(position[72]).toBe(0);
  expect(position[144]).toBeCloseTo(Math.sin(1), 13);
  const positive = referenceLayerNorm([1, -1])[0];
  expect(positive).toBeCloseTo(0.9375 / Math.sqrt(1.00001) - 0.03125, 13);
  const props = {width: 48, height: 32, frames: makeReferenceHls(48, 32, 2)};
  const all = computePrithviReference({
    ...props,
    temporalCoordinates: TEST_TIME,
    locationCoordinates: TEST_LOCATION
  });
  const noDate = computePrithviReference({...props, locationCoordinates: TEST_LOCATION});
  const noLocation = computePrithviReference({...props, temporalCoordinates: TEST_TIME});
  expect(all.every(Number.isFinite)).toBe(true);
  expect(all).toHaveLength(2304);
  expect(all.some((value, index) => Math.abs(value - noDate[index]) > 0.05)).toBe(true);
  expect(all.some((value, index) => Math.abs(value - noLocation[index]) > 0.05)).toBe(true);
  expect(all.slice(0, 192).some((value, index) => Math.abs(value - all[index + 192]) > 0.05)).toBe(
    true
  );
  const fullInput = {...props, temporalCoordinates: TEST_TIME, locationCoordinates: TEST_LOCATION};
  function distinguish(result: Float64Array) {
    expect(all.some((value, index) => Math.abs(value - result[index]) > 0.002)).toBe(true);
  }
  for (const block of REFERENCE_BLOCKS) {
    const wrong = REFERENCE_BLOCKS.map(candidate =>
      candidate === block ? REFERENCE_BLOCKS[(block.index + 1) % 12] : candidate
    );
    distinguish(computePrithviReference(fullInput, wrong));
  }
  distinguish(computePrithviReference(fullInput, [...REFERENCE_BLOCKS].reverse()));
  distinguish(computePrithviReference(fullInput, REFERENCE_BLOCKS, true));
  const swappedBands = fullInput.frames.map(([blue, green, red, ...bands]) => [
    red,
    green,
    blue,
    ...bands
  ]);
  distinguish(computePrithviReference({...fullInput, frames: swappedBands}));
});

it('preflights operation graph names and declares the same output sizes', () => {
  const weights = getPrithviEncoderWeightLayout().bufferLengths.map((_, index) => `shard-${index}`);
  const props = {
    id: 'prithvi-operation',
    grid: TEST_GRID,
    frames: [
      {
        blue: {values: 'blue'},
        green: {values: 'green'},
        red: {values: 'red'},
        narrowNir: {values: 'narrowNir'},
        swir1: {values: 'swir1'},
        swir2: {values: 'swir2'}
      }
    ],
    weights,
    output: {vectors: 'vectors', validity: 'validity', status: {complete: 'complete'}}
  };
  const operation = new GPURasterPrithviEncoderOperation(props);
  expect(operation.outputs['vectors']).toEqual({
    value: 'vectors',
    format: 'float32',
    length: 6 * 192
  });
  expect(operation.outputs['validity'].length).toBe(6);
  expect(operation.outputs['complete'].length).toBe(1);
  expect(
    () =>
      new GPURasterPrithviEncoderOperation({...props, output: {...props.output, vectors: 'blue'}})
  ).toThrow(/^prithvi-operation outputs\.vectors.*no other port uses/);
  const frames = [props.frames[0], {...props.frames[0], blue: {values: 'second-blue'}}];
  const firstBlue = frames[0].blue;
  frames[0] = {
    ...frames[0],
    get blue() {
      frames.pop();
      return firstBlue;
    }
  };
  const captured = new GPURasterPrithviEncoderOperation({...props, frames});
  expect(frames).toHaveLength(1);
  expect(captured.inputs['frames[1].blue.values']).toBe('second-blue');
  expect(captured.outputs['vectors'].length).toBe(6 * 384);
});
