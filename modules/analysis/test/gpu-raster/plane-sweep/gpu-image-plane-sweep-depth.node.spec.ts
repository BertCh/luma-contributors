// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUImagePlaneSweepDepth,
  GPUImagePlaneSweepDepthOperation,
  getGPUImagePlaneSweepDepthParameterValues,
  type GPUImagePlaneSweepDepthProps,
  type ImagePlaneSweepDepthOperationProps
} from '../../../src/raster-analysis/multiview-depth/plane-sweep/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  makeNearRigidCoincidentPlaneSweepPair,
  makeNearRigidPlaneSweepRayPair,
  makePerspectivePlaneSweepPair,
  makePlaneSweepPixelBoundary,
  makePlaneSweepStrip,
  makePlaneSweepStripWithEarlyOccluder,
  renderPlaneSweepScene,
  scorePlaneSweepPixel
} from './plane-sweep-depth-reference';

const contexts: KernelAuditContext[] = [];
afterEach(() => {
  for (const {device} of contexts.splice(0)) device.destroy();
});

function makeFixture() {
  const context = createKernelAuditContext('plane-sweep');
  contexts.push(context);
  const {device, view} = context;
  Object.assign(device.limits, {minStorageBufferOffsetAlignment: 256});
  const props = {
    device,
    grid: {width: 5, height: 1},
    viewCount: 4,
    planeCount: 3,
    minimumSupport: 2,
    image: {
      id: 'luminance',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', 20)},
      validity: view('uint32', 20)
    },
    intrinsics: view('float32', 36),
    extrinsics: view('float32', 48),
    parameters: view('float32', 3),
    prior: {
      id: 'prior',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', 5)},
      validity: view('uint32', 5)
    },
    inputStatus: {complete: view('uint32', 1)},
    output: {
      depth: view('float32', 5),
      selectedPlane: view('uint32', 5),
      support: view('uint32', 5),
      ambiguity: view('float32', 5),
      validity: view('uint32', 5),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  } satisfies GPUImagePlaneSweepDepthProps;
  return {context, props};
}

it('packs the range and cutoff in shader order and rejects unusable float32 parameters', () => {
  const pack = getGPUImagePlaneSweepDepthParameterValues;
  expect(Array.from(pack({minimumDepth: 2, maximumDepth: 6}))).toEqual([2, 6, Math.fround(0.15)]);
  expect(Array.from(pack({minimumDepth: 1, maximumDepth: 2, maximumPhotometricError: 0}))).toEqual([
    1, 2, 0
  ]);
  expect(() => pack({minimumDepth: 0, maximumDepth: 2})).toThrow(
    /^image-plane-sweep-depth minimumDepth must be a finite number in/
  );
  expect(() => pack({minimumDepth: 1, maximumDepth: Infinity})).toThrow(
    /^image-plane-sweep-depth maximumDepth must be a finite number in/
  );
  expect(() => pack({minimumDepth: 1, maximumDepth: 1 + 2 ** -25})).toThrow(
    /^image-plane-sweep-depth maximumDepth must be greater than minimumDepth in float32/
  );
  expect(() => pack({minimumDepth: 1, maximumDepth: 2, maximumPhotometricError: 1.1})).toThrow(
    /^image-plane-sweep-depth maximumPhotometricError must be a finite number in \[0, 1\]/
  );
});

it('rejects invalid shapes, bands, packed views and output overlap before declaration', () => {
  const {context, props} = makeFixture();
  const {view, graph, device} = context;
  const refuse = (override: Partial<GPUImagePlaneSweepDepthProps>, expected: string) => {
    const resources = getAuditResourceCounts(context);
    expect(() => new GPUImagePlaneSweepDepth({...props, ...override})).toThrow(
      `image-plane-sweep-depth ${expected}`
    );
    expect(getAuditResourceCounts(context)).toEqual(resources);
  };
  refuse({device: undefined}, 'device must support WebGPU compute');
  refuse(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    'spatialContext does not support longitude-latitude coordinates'
  );
  refuse(
    {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
    'spatialContext does not support the none metric'
  );
  refuse({grid: undefined}, 'grid must supply width and height');
  refuse({grid: {width: 0, height: 1}}, 'grid.width must be an integer in [1, 2048]');
  refuse({grid: {width: 5, height: 2049}}, 'grid.height must be an integer in [1, 2048]');
  refuse({viewCount: 1}, 'viewCount must be an integer in [2, 8]');
  refuse({viewCount: 9}, 'viewCount must be an integer in [2, 8]');
  refuse({planeCount: 1}, 'planeCount must be an integer in [2, 64]');
  refuse({planeCount: 65}, 'planeCount must be an integer in [2, 64]');
  refuse({minimumSupport: 0}, 'minimumSupport must be an integer in [1, 3]');
  refuse({minimumSupport: 4}, 'minimumSupport must be an integer in [1, 3]');
  refuse(
    {grid: {width: 2048, height: 17}, planeCount: 64},
    'grid.width × grid.height × planeCount must be at most 2097152'
  );
  refuse({image: undefined}, 'image must be a float32 buffer band');
  refuse(
    {image: {...props.image, format: 'uint32' as 'float32'}},
    'image must be a float32 buffer band'
  );
  refuse({image: {...props.image, noDataValue: -1}}, 'image.noDataValue must be undefined');
  refuse({image: {...props.image, scale: 2}}, 'image.scale and offset must be identity (1 and 0)');
  refuse(
    {image: {...props.image, storage: {...props.image.storage, values: view('float32', 19)}}},
    'image.storage.values must have 20 rows'
  );
  refuse(
    {image: {...props.image, validity: view('uint32', 1)}},
    'image.validity must have 20 rows'
  );
  refuse(
    {intrinsics: view('uint32', 36) as unknown as GraphDataView<'float32'>},
    'intrinsics must be packed, uint32-aligned float32 GPU data'
  );
  refuse({extrinsics: view('float32', 36)}, 'extrinsics must have 48 rows');
  refuse({parameters: view('float32', 2)}, 'parameters must have 3 rows');
  refuse(
    {
      prior: {...props.prior, storage: {...props.prior.storage, values: props.image.storage.values}}
    },
    'prior.storage.values must have 5 rows'
  );
  refuse(
    {prior: {...props.prior, validity: props.image.validity}},
    'prior.validity must have 5 rows'
  );
  refuse({inputStatus: {complete: props.output.validity}}, 'inputStatus.complete must have 1 rows');
  refuse(
    {output: undefined},
    'output must supply depth, selectedPlane, support, ambiguity, validity and status'
  );
  for (const name of ['depth', 'ambiguity'] as const) {
    refuse(
      {output: {...props.output, [name]: view('float32', 4)}},
      `output.${name} must have 5 rows`
    );
  }
  for (const name of ['selectedPlane', 'support', 'validity'] as const) {
    refuse(
      {output: {...props.output, [name]: view('uint32', 4)}},
      `output.${name} must have 5 rows`
    );
  }
  refuse(
    {output: {...props.output, status: undefined!}},
    'output.status must supply complete and approximation'
  );
  for (const name of ['complete', 'approximation'] as const) {
    refuse(
      {output: {...props.output, status: {...props.output.status, [name]: view('uint32', 2)}}},
      `output.status.${name} must have 1 rows`
    );
  }
  const unsupportedStatus = Object.create({overflow: view('uint32', 1)});
  Object.assign(unsupportedStatus, props.output.status);
  refuse(
    {output: {...props.output, status: unsupportedStatus}},
    'output.status.overflow has no writer'
  );
  refuse(
    {output: {...props.output, depth: props.prior.storage.values}},
    'outputs must not share buffers with inputs'
  );
  refuse(
    {output: {...props.output, support: props.output.selectedPlane}},
    'output.selectedPlane chunk 0 and output.support chunk 0 aligned binding byte ranges must not overlap'
  );

  const nonStorage = graph.createTransientBuffer({
    id: 'copy-only',
    byteLength: 20,
    usage: Buffer.COPY_SRC
  });
  refuse(
    {
      output: {
        ...props.output,
        validity: graph.createDataView(nonStorage, {format: 'uint32', length: 5})
      }
    },
    'output.validity buffer usage must include Buffer.STORAGE'
  );
  const outOfRange = Object.create(props.output.depth, {
    byteOffset: {value: 4}
  }) as GraphDataView<'float32'>;
  refuse(
    {output: {...props.output, depth: outOfRange}},
    'output.depth byte range end must be at most 20'
  );
  const shifted = graph.createDataView(context.buffer(276), {
    format: 'float32',
    length: 5,
    byteOffset: 256
  });
  Object.assign(device.limits, {minStorageBufferOffsetAlignment: 512});
  refuse(
    {output: {...props.output, depth: shifted}},
    'output.depth binding offset must be a multiple of 512'
  );
  Object.assign(device.limits, {
    minStorageBufferOffsetAlignment: 256,
    maxStorageBufferBindingSize: 160
  });
  refuse({}, 'extrinsics needs 192 bytes in one binding (limit 160)');
  Object.assign(device.limits, {maxStorageBufferBindingSize: 134217728, maxBufferSize: 160});
  refuse({}, 'extrinsics buffer byteLength must be at most 160');
});

it('preflights scratch and graph membership before creating graph resources', () => {
  const {context, props} = makeFixture();
  const contributor = new GPUImagePlaneSweepDepth({...props, planeCount: 64});
  const before = getAuditResourceCounts(context);
  Object.assign(context.device.limits, {maxStorageBufferBindingSize: 1024});
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(
    /^image-plane-sweep-depth scores needs 2560 bytes in one binding \(limit 1024\)/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
  Object.assign(context.device.limits, {
    maxStorageBufferBindingSize: 134217728,
    maxStorageBuffersPerShaderStage: 6
  });
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(
    /^image-plane-sweep-depth kernel storage bindings must be at most 6/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
  Object.assign(context.device.limits, {maxStorageBuffersPerShaderStage: 8, maxBufferSize: 1024});
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(
    /^image-plane-sweep-depth scores byteLength must be at most 1024/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
  const foreign = makeFixture().context;
  expect(() => contributor.getCommandNodes(foreign.graph)).toThrow(
    /^image-plane-sweep-depth device must match the graph device/
  );
  const mixed = new GPUImagePlaneSweepDepth({...props, intrinsics: foreign.view('float32', 36)});
  expect(() => mixed.getCommandNodes(context.graph)).toThrow(
    /^image-plane-sweep-depth views must belong to the target graph/
  );
});

it('declares bounded kernels from captured shape and optional ports', () => {
  const {context, props} = makeFixture();
  const contributor = new GPUImagePlaneSweepDepth(props);
  props.grid.width = 99;
  props.planeCount = 8;
  props.image.storage.values = makeFixture().props.image.storage.values;
  props.output.status.complete = makeFixture().props.output.status.complete;
  const nodes = contributor.getCommandNodes(context.graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes.map(({id}) => id)).toEqual([
    'image-plane-sweep-depth-calibrate',
    'image-plane-sweep-depth-score',
    'image-plane-sweep-depth-select',
    'image-plane-sweep-depth-publish'
  ]);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  expect(kernels.map(({source}) => getStorageBindingCount(source))).toEqual([7, 6, 5, 6]);
  for (const {source} of kernels) expect(new WgslReflect(source).entry.compute).toHaveLength(1);
  expect(kernels[0].constants).toMatchObject({PLANE_COUNT: 3, VIEW_COUNT: 4});
  expect(kernels[0].source).toContain('if (!(depth > previousDepth))');
  expect(kernels[0].source).toContain('isFiniteVector(projectedTranslation / minimumDepth)');
  expect(kernels[1].constants).toMatchObject({
    WIDTH: 5,
    HEIGHT: 1,
    PLANE_COUNT: 3,
    MINIMUM_SUPPORT: 2
  });
  expect(kernels[1].source).toContain('let pixelIndex = index / PLANE_COUNT;');
  expect(kernels[1].source).toContain('fraction == 0.0');
  expect(kernels[1].source).toContain('sweepGeometry[sweepGeometryOffset + planeIndex]');
  expect(kernels[2].source).toContain('sweepGeometry[sweepGeometryOffset + planeIndex]');
  expect(kernels[2].source).toContain('priorDistance < bestPriorDistance');
});

it('declares the operation ports and refuses repeated graph destinations', () => {
  const {props} = makeFixture();
  const operationProps: ImagePlaneSweepDepthOperationProps = {
    device: props.device,
    grid: props.grid,
    viewCount: 4,
    planeCount: 3,
    spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'meters'},
    image: {values: 'luminance', validity: 'mask'},
    intrinsics: 'intrinsics',
    extrinsics: 'extrinsics',
    parameters: 'settings',
    prior: {values: 'hint', validity: 'hint-mask'},
    inputStatus: {complete: 'camera-complete'},
    output: {
      depth: 'depth',
      selectedPlane: 'plane',
      support: 'support',
      ambiguity: 'ambiguity',
      validity: 'validity',
      status: {complete: 'complete', approximation: 'approximation'}
    }
  };
  const operation = new GPUImagePlaneSweepDepthOperation(operationProps);
  expect(operation.inputs).toMatchObject({
    imageValues: 'luminance',
    imageMask: 'mask',
    priorValues: 'hint',
    priorMask: 'hint-mask',
    inputComplete: 'camera-complete'
  });
  expect(operation.outputs['selectedPlane']).toEqual({value: 'plane', format: 'uint32', length: 5});
  expect(operation.outputs['complete']).toEqual({value: 'complete', format: 'uint32', length: 1});
  expect(
    () =>
      new GPUImagePlaneSweepDepthOperation({
        ...operationProps,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
      })
  ).toThrow(
    /^image-plane-sweep-depth spatialContext does not support longitude-latitude coordinates/
  );
  expect(
    () =>
      new GPUImagePlaneSweepDepthOperation({
        ...operationProps,
        output: {...operationProps.output, depth: 'luminance'}
      })
  ).toThrow(/^image-plane-sweep-depth outputs.depth must name a graph value/);
  expect(() => new GPUImagePlaneSweepDepthOperation({...operationProps, prior: null!})).toThrow(
    /^image-plane-sweep-depth prior must supply a graph name for values when defined/
  );
});

it('recovers the integer shift, rejects occlusion and requires only interpolation taps with positive weight', () => {
  const scene = makePlaneSweepStrip();
  expect(scorePlaneSweepPixel(scene, 2, 0)).toMatchObject({
    depth: 2,
    selectedPlane: 0,
    support: 2,
    validity: 1
  });
  // Skip depth 3 next to the winner. Depth 4 shifts half a pixel and costs 1/16.
  expect(scorePlaneSweepPixel(scene, 2, 0).ambiguity).toBeCloseTo(15 / 16, 12);
  scene.mask![scene.width + 3] = 0;
  expect(scorePlaneSweepPixel(scene, 2, 0)).toEqual({
    depth: 2,
    selectedPlane: 0,
    support: 2,
    validity: 1,
    ambiguity: 0
  });
  scene.mask![2] = 0;
  expect(scorePlaneSweepPixel(scene, 2, 0)).toEqual({
    depth: NaN,
    selectedPlane: 0xffffffff,
    support: 0,
    validity: 0,
    ambiguity: NaN
  });
});

it('uses the prior on an exact tie and leaves the matching ambiguity visible', () => {
  const scene = makePlaneSweepStrip();
  scene.image.fill(0.5);
  expect(scorePlaneSweepPixel(scene, 2, 0)).toEqual({
    depth: 4,
    selectedPlane: 2,
    support: 3,
    validity: 1,
    ambiguity: 1
  });
  scene.priorMask![2] = 0;
  expect(scorePlaneSweepPixel(scene, 2, 0)).toEqual({
    depth: 2,
    selectedPlane: 0,
    support: 3,
    validity: 1,
    ambiguity: 1
  });
  scene.priorMask![2] = 1;
  scene.prior![2] = 10;
  expect(scorePlaneSweepPixel(scene, 2, 0).selectedPlane).toBe(0);
});

it('counts an admissible first view without averaging it into the lowest two costs', () => {
  const scene = makePlaneSweepStripWithEarlyOccluder();
  const result = scorePlaneSweepPixel(scene, 2, 0);
  // The first source has cost 1/8 at both compared planes. It contributes support,
  // while the two lower-cost sources alone give the distant plane a cost of 1/16.
  expect(result).toMatchObject({depth: 2, support: 3});
  expect(result.ambiguity).toBeCloseTo(15 / 16, 12);
});

it('projects to the only enabled source pixel with a perspective divide and reference skew', () => {
  const scene = makePerspectivePlaneSweepPair();
  // At depth 2 the skewed reference ray yields (1, 2, 2) in reference-camera coordinates.
  // Source Z is 4, so the source projection is (8 * 1 / 4, 4 * 2 / 4) = (2, 2).
  expect(scorePlaneSweepPixel(scene, 4, 2)).toEqual({
    depth: 2,
    selectedPlane: 1,
    support: 1,
    ambiguity: 0,
    validity: 1
  });
});

it('finds no stereo match when two accepted near-rigid poses share a camera center', () => {
  const scene = makeNearRigidCoincidentPlaneSweepPair();
  // Both supplied poses map world (64, 0, 0) to camera (0, 0, 0).
  expect(scorePlaneSweepPixel(scene, 2, 2)).toEqual({
    depth: NaN,
    selectedPlane: 0xffffffff,
    support: 0,
    ambiguity: NaN,
    validity: 0
  });
});

it('uses inverse reference scaling to land exactly on a valid source column', () => {
  const scene = makeNearRigidPlaneSweepRayPair();
  // The horizontal scale in the source intrinsics cancels the inverse reference rotation.
  expect(scorePlaneSweepPixel(scene, 1, 0)).toEqual({
    depth: 1,
    selectedPlane: 0,
    support: 1,
    ambiguity: 0,
    validity: 1
  });
});

it('treats a coordinate near a pixel center as integer and requires genuinely fractional taps', () => {
  const near = makePlaneSweepPixelBoundary(-(2 ** -28), 1);
  const fractional = makePlaneSweepPixelBoundary(-(2 ** -14), 1);
  expect(scorePlaneSweepPixel(near, 1, 0)).toEqual({
    depth: 1,
    selectedPlane: 0,
    support: 1,
    ambiguity: 0,
    validity: 1
  });
  expect(scorePlaneSweepPixel(fractional, 1, 0).validity).toBe(0);
});

it('distinguishes a constant-depth plane from a tilted plane at known pixels', () => {
  const front = renderPlaneSweepScene(0);
  const tilted = renderPlaneSweepScene(0.5);
  // The tilted surface has Z = 4 / (1 + (column - 8) / 16).
  const columns = [5, 8, 11];
  expect(columns.map(column => scorePlaneSweepPixel(front, column, 8).depth)).toEqual([4, 4, 4]);
  expect(columns.map(column => scorePlaneSweepPixel(tilted, column, 8).depth)).toEqual([5, 4, 3]);
  expect(columns.map(column => scorePlaneSweepPixel(tilted, column, 8).support)).toEqual([2, 2, 2]);
});
