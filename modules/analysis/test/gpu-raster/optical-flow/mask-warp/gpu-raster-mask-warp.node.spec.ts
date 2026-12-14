// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {
  GPURasterMaskWarp,
  GPURasterMaskWarpOperation,
  MAXIMUM_RASTER_MASK_WARP_AXIS,
  type GPURasterMaskWarpProps,
  type RasterMaskWarpOperationProps,
  type RasterMaskWarpSampling
} from '../../../../src/raster-analysis/optical-flow/mask-warp/index';
import {createKernelAuditContext} from '../../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../../utils/gpu-contributor-test-utils';
import {
  fractionalProbabilityFrame,
  maskWarpSamplingChecks,
  nearestBoundaryFrame,
  translatedMaskFrame,
  warpRasterMaskReference
} from './raster-mask-warp-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(width = 4, height = 3) {
  const context = createKernelAuditContext('mask-warp');
  devices.push(context.device);
  const {view} = context;
  const length = width * height;
  const props = {
    id: 'mask-warp-test',
    grid: {width, height},
    input: {
      id: 'ids',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', length)},
      validity: view('uint32', length)
    },
    flow: {u: view('float32', length), v: view('float32', length)},
    flowValidity: view('uint32', length),
    visibility: view('uint32', length),
    inputComplete: view('uint32', 1),
    flowComplete: view('uint32', 1),
    sampling: 'nearest',
    output: {
      values: view('uint32', length),
      validity: view('uint32', length),
      coverage: view('uint32', length),
      status: {complete: view('uint32', 1), unresolvedCount: view('uint32', 1)}
    }
  } satisfies GPURasterMaskWarpProps<'uint32'>;
  return {...context, props};
}

it('translates touching instances, distinguishes background and occlusion, and keeps exact IDs', () => {
  const result = warpRasterMaskReference(translatedMaskFrame());
  const missing = 0xffffffff;
  expect(result.values).toEqual([
    missing,
    missing,
    missing,
    missing,
    missing,
    0,
    0xfe123457,
    missing,
    missing,
    0,
    0xfe123457,
    7
  ]);
  expect(result.coverage).toEqual([0, 0, 0, 0, 0, 1, 1, 2, 0, 1, 1, 1]);
  expect(result.validity).toEqual([0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1]);
  expect(result.unresolvedCount).toBe(7);
  expect(result.complete).toBe(0);
});

it('uses half-up nearest ties and an open upper edge', () => {
  const result = warpRasterMaskReference(nearestBoundaryFrame());
  expect(result.values).toEqual([11, 0xffffffff, 33, 0xffffffff, 66, 55]);
  expect(result.coverage).toEqual([1, 0, 1, 0, 1, 1]);
});

it.each(maskWarpSamplingChecks())('checks the reference for $name', ({frame, expected}) => {
  expect(warpRasterMaskReference(frame)).toEqual(expected);
});

it('removes coverage from visible background when the source validity is zero', () => {
  const frame = translatedMaskFrame();
  const targetIndex = 5; // Target (1, 1) gathers source (0, 0), which is ID 0.
  const baseline = warpRasterMaskReference(frame);
  expect(baseline.values[targetIndex]).toBe(0);
  expect(baseline.coverage[targetIndex]).toBe(1);
  const sourceValidity = new Uint32Array(frame.source.length).fill(1);
  sourceValidity[0] = 0;
  const masked = warpRasterMaskReference({...frame, sourceValidity});
  expect(masked.values[targetIndex]).toBe(0xffffffff);
  expect(masked.coverage[targetIndex]).toBe(0);
  expect(masked.validity[targetIndex]).toBe(0);
  expect(masked.unresolvedCount).toBe(8);
});

it('interpolates four weighted taps, handles exact edges, and refuses missing positive-weight taps', () => {
  const frame = fractionalProbabilityFrame();
  const result = warpRasterMaskReference(frame);
  // At (0.25, 0.5), the two horizontal blends are 0.0625 and 0.3125.
  expect(result.values).toEqual([0.1875, NaN, 1, NaN, 0.5, NaN, NaN, 0.25, 0.5, NaN, NaN, 0]);
  expect(result.coverage).toEqual([1, 0, 1, 0, 1, 0, 2, 1, 1, 0, 0, 1]);
  expect(result.unresolvedCount).toBe(6);
  const nearest = warpRasterMaskReference({...frame, sampling: 'nearest'});
  expect(nearest.values[0]).toBe(0.25);
  expect(nearest.values[1]).toBe(0);
  expect(nearest.values[3]).toBe(1);
});

it('keeps explicit occlusion when a certificate is invalid and refuses the reserved ID', () => {
  const frame = nearestBoundaryFrame();
  frame.source[1] = 0xffffffff;
  frame.visibility[3] = 0;
  frame.horizontal.fill(0);
  const available = warpRasterMaskReference(frame);
  expect(available.values).toEqual([11, 0xffffffff, 33, 0xffffffff, 55, 66]);
  expect(available.coverage).toEqual([1, 0, 1, 2, 1, 1]);
  const withheld = warpRasterMaskReference({...frame, flowComplete: 0});
  expect(withheld.coverage).toEqual([0, 0, 0, 2, 0, 0]);
  expect(withheld.unresolvedCount).toBe(6);
});

it('rejects invalid shape, formats, sampling and raster calibration at construction', () => {
  const {props} = fixture();
  const reject = (override: Partial<GPURasterMaskWarpProps>, requirement: RegExp) =>
    expect(() => new GPURasterMaskWarp({...props, ...override})).toThrow(requirement);
  reject({grid: undefined}, /^mask-warp-test grid must declare width and height/);
  reject({grid: {width: 0, height: 3}}, /^mask-warp-test grid\.width.*1.*8388608/);
  reject({grid: {width: 4, height: 1.5}}, /^mask-warp-test grid\.height.*1.*8388608/);
  reject(
    {grid: {width: MAXIMUM_RASTER_MASK_WARP_AXIS, height: 3}},
    /^mask-warp-test grid pixel count.*1.*16777216/
  );
  reject({sampling: 'bilinear'}, /^mask-warp-test sampling must be 'nearest' for uint32/);
  reject({sampling: 'linear' as RasterMaskWarpSampling}, /^mask-warp-test sampling.*bilinear/);
  reject({input: undefined}, /^mask-warp-test input must be a uint32 or float32 buffer band/);
  reject(
    {input: {...props.input, format: 'sint32' as 'uint32'}},
    /^mask-warp-test input\.format.*uint32.*float32/
  );
  reject(
    {input: {...props.input, storage: undefined as never}},
    /^mask-warp-test input\.storage must be a buffer/
  );
  reject(
    {input: {...props.input, noDataValue: 7}},
    /^mask-warp-test input\.noDataValue must be undefined or 0xffffffff for uint32/
  );
  reject(
    {input: {...props.input, scale: 2}},
    /^mask-warp-test input\.scale and input\.offset must be identity/
  );
  reject(
    {input: {...props.input, offset: -1}},
    /^mask-warp-test input\.scale and input\.offset must be identity/
  );
  reject({flow: undefined}, /^mask-warp-test flow must supply u and v/);
  reject({output: undefined}, /^mask-warp-test output must supply values, validity and coverage/);
});

it('accepts the canonical missing-category sentinel only on uint32 input bands', () => {
  const {props, view} = fixture();
  const sentinel = 0xffffffff;
  expect(
    () =>
      new GPURasterMaskWarp({
        ...props,
        input: {...props.input, noDataValue: sentinel}
      })
  ).not.toThrow();
  expect(
    () =>
      new GPURasterMaskWarp({
        ...props,
        input: {
          ...props.input,
          format: 'float32',
          storage: {kind: 'buffer', values: view('float32', 12)},
          noDataValue: sentinel
        },
        output: {...props.output, values: view('float32', 12)}
      })
  ).toThrow(/^mask-warp-test input\.noDataValue must be undefined or 0xffffffff for uint32/);
});

it.each([
  ['grid', 'must declare width and height', 'must declare width and height'],
  ['input', 'must be a uint32 or float32 buffer band', 'must supply a format and value name'],
  ['flow', 'must supply u and v views', 'must supply u and v names'],
  [
    'output',
    'must supply values, validity and coverage',
    'must supply values, validity and coverage'
  ]
] as const)('rejects a truthy primitive %s through both constructors', (name, direct, operation) => {
  const {props} = fixture();
  expect(() => new GPURasterMaskWarp({...props, [name]: 1 as never})).toThrow(
    new RegExp(`^mask-warp-test ${name} ${direct}`)
  );

  const namedProps: RasterMaskWarpOperationProps = {
    id: 'mask-warp-operation-test',
    grid: {width: 4, height: 3},
    input: {format: 'uint32', values: 'instances'},
    flow: {u: 'horizontal', v: 'vertical'},
    visibility: 'visible',
    sampling: 'nearest',
    output: {values: 'warped', validity: 'validity', coverage: 'coverage'}
  };
  expect(() => new GPURasterMaskWarpOperation({...namedProps, [name]: 1 as never})).toThrow(
    new RegExp(`^mask-warp-operation-test ${name} ${operation}`)
  );
});

it('rejects a primitive props argument through both constructors', () => {
  const message =
    /^raster-mask-warp props must supply grid, input, flow, visibility, sampling and output/;
  expect(() => new GPURasterMaskWarp(1 as never)).toThrow(message);
  expect(() => new GPURasterMaskWarpOperation(1 as never)).toThrow(message);
});

it('rejects missing, mispacked, mis-sized, mismatched and unbacked ports and status fields', () => {
  const {props, view, graph, buffer} = fixture();
  const reject = (override: Partial<GPURasterMaskWarpProps>, requirement: RegExp) =>
    expect(() => new GPURasterMaskWarp({...props, ...override})).toThrow(requirement);
  const short = view('uint32', 11);
  const floatView = view('float32', 12);
  const strided = graph.createDataView(buffer(96), {format: 'float32', length: 12, byteStride: 8});
  const noStorage = graph.createDataView(
    graph.createTransientBuffer({id: 'copy-only', byteLength: 48, usage: Buffer.COPY_DST}),
    {format: 'uint32', length: 12}
  );
  reject(
    {input: {...props.input, storage: {...props.input.storage, values: short}}},
    /^mask-warp-test input\.storage\.values must have 12 rows/
  );
  reject(
    {input: {...props.input, validity: short}},
    /^mask-warp-test input\.validity must have 12 rows/
  );
  reject({visibility: undefined}, /^mask-warp-test visibility must be one packed view/);
  reject(
    {visibility: noStorage},
    /^mask-warp-test visibility buffer usage must include Buffer\.STORAGE/
  );
  reject({flow: {...props.flow, u: strided}}, /^mask-warp-test flow\.u.*packed.*float32/);
  reject(
    {flow: {...props.flow, v: view('float32', 11)}},
    /^mask-warp-test flow\.v must have 12 rows/
  );
  reject({flowValidity: short}, /^mask-warp-test flowValidity must have 12 rows/);
  reject({inputComplete: short}, /^mask-warp-test inputComplete must have 1 rows/);
  reject({flowComplete: short}, /^mask-warp-test flowComplete must have 1 rows/);
  reject(
    {output: {...props.output, values: floatView}},
    /^mask-warp-test output\.values.*packed.*uint32/
  );
  reject(
    {output: {...props.output, validity: short}},
    /^mask-warp-test output\.validity must have 12 rows/
  );
  reject(
    {output: {...props.output, coverage: short}},
    /^mask-warp-test output\.coverage must have 12 rows/
  );
  reject(
    {output: {...props.output, status: null as never}},
    /^mask-warp-test output\.status must map/
  );
  reject(
    {
      output: {
        ...props.output,
        status: {...props.output.status, overflow: view('uint32', 1)} as typeof props.output.status
      }
    },
    /^mask-warp-test output\.status\.overflow has no writer.*complete.*unresolvedCount/
  );
  reject(
    {output: {...props.output, status: {complete: short}}},
    /^mask-warp-test output\.status\.complete must have 1 rows/
  );
  reject(
    {
      output: {
        ...props.output,
        status: {unresolvedCount: floatView as unknown as GraphDataView<'uint32'>}
      }
    },
    /^mask-warp-test output\.status\.unresolvedCount.*packed.*uint32/
  );
  reject(
    {output: {...props.output, values: props.input.storage.values}},
    /^mask-warp-test outputs must not share buffers with inputs: output\.values conflicts with input\.storage\.values/
  );
  reject(
    {output: {...props.output, coverage: props.output.validity}},
    /^mask-warp-test.*output\.validity.*output\.coverage.*ranges must not overlap/
  );
});

it('snapshots its topology and emits bounded kernels with typed gathers on both routes', () => {
  const {props, graph, view} = fixture(17, 17);
  const originalComplete = props.output.status.complete;
  const producer = new GPURasterMaskWarp(props);
  props.grid.width = 1;
  const replacement = view('uint32', 2);
  props.output.status.complete = replacement;
  const nodes = producer.getCommandNodes(graph);
  expect(nodes.length).toBe(6);
  expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
  const statusResources = nodes.find(node => node.id === 'mask-warp-test-status')?.resources;
  expect(
    statusResources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === originalComplete &&
        resource.usage === 'storage-read-write'
    )
  ).toBe(true);
  expect(
    statusResources?.some(resource => 'buffer' in resource && resource.buffer === replacement)
  ).toBe(false);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  const gather = kernels.find(kernel => kernel.id.endsWith('-sample'));
  expect(gather?.constants).toMatchObject({WIDTH: 17, HEIGHT: 17, INVOCATION_COUNT: 289});
  expect(gather?.source).toMatch(/var<storage, read> inputValues: array<u32>/);
  expect(gather?.source).toContain('displacement >= lastCenterOffset + vec2f(0.5)');
  expect(gather?.source).toContain('destinationPixel + nearestOffset');

  const {props: floatProps, graph: floatGraph, view: floatView} = fixture();
  const values = floatView('float32', 12);
  const bilinear = new GPURasterMaskWarp({
    ...floatProps,
    input: {...floatProps.input, format: 'float32', storage: {kind: 'buffer', values}},
    sampling: 'bilinear',
    output: {...floatProps.output, values: floatView('float32', 12), status: undefined}
  });
  const floatKernels = getGPUCommandNodeKernelSources(bilinear.getCommandNodes(floatGraph));
  expect(floatKernels).toHaveLength(2);
  expect(floatKernels[1].source).toMatch(/var<storage, read> inputValues: array<f32>/);
  expect(floatKernels[1].source).toContain('ceil(displacement)');
  for (const {source} of [
    ...kernels.filter(kernel => kernel.operation === 'GPURasterMaskWarp'),
    ...floatKernels
  ]) {
    expect(new WgslParser().parse(source).length).toBeGreaterThan(0);
    expect(source.match(/@binding\(/g)?.length).toBeLessThanOrEqual(8);
  }
});
