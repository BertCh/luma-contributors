// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUImagePlaneSweepDepth,
  type GPUImagePlaneSweepDepthProps
} from '../../../src/raster-analysis/multiview-depth/plane-sweep/gpu-image-plane-sweep-depth';
import {
  GPUImagePlaneSweepDepthOperation,
  type ImagePlaneSweepDepthOperationProps
} from '../../../src/raster-analysis/multiview-depth/plane-sweep/gpu-image-plane-sweep-depth-operation';
import {getGPUImagePlaneSweepDepthSourcePixelOriginValues} from '../../../src/raster-analysis/multiview-depth/plane-sweep/plane-sweep-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {scorePlaneSweepPixel} from './plane-sweep-depth-reference';
import {
  intersectScenePlane,
  KNOWN_PLANE_X,
  makeCroppedPointScene,
  projectToSource,
  REFERENCE_SHEAR,
  REFERENCE_WINDOW
} from './plane-sweep-points-reference';

const contexts: KernelAuditContext[] = [];
afterEach(() => {
  for (const {device} of contexts.splice(0)) device.destroy();
});

function makeFixture() {
  const context = createKernelAuditContext('plane-sweep-points');
  contexts.push(context);
  const {device, view} = context;
  Object.assign(device.limits, {minStorageBufferOffsetAlignment: 256});
  const props = {
    device,
    grid: {width: 2, height: 2},
    viewCount: 2,
    planeCount: 3,
    referenceImageWindow: {sourceWidth: 8, sourceHeight: 6, sourcePixelOrigin: view('uint32', 2)},
    image: {id: 'image', format: 'float32', storage: {kind: 'buffer', values: view('float32', 8)}},
    intrinsics: view('float32', 18),
    extrinsics: view('float32', 24),
    parameters: view('float32', 3),
    output: {
      depth: view('float32', 4),
      selectedPlane: view('uint32', 4),
      support: view('uint32', 4),
      ambiguity: view('float32', 4),
      validity: view('uint32', 4),
      points: {
        positions: view('float32x3', 4),
        pixelRows: view('uint32', 4),
        validity: view('uint32', 4)
      },
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  } satisfies GPUImagePlaneSweepDepthProps;
  return {context, props};
}

it('checks the crop and uint32 lineage range before declaring resources', () => {
  const {props, context} = makeFixture();
  const window = props.referenceImageWindow;
  const before = getAuditResourceCounts(context);
  const refuse = (
    referenceImageWindow: GPUImagePlaneSweepDepthProps['referenceImageWindow'],
    reason: string
  ) => {
    expect(() => new GPUImagePlaneSweepDepth({...props, referenceImageWindow})).toThrow(
      `image-plane-sweep-depth referenceImageWindow${reason}`
    );
  };
  for (const malformed of [
    null,
    true
  ] as unknown as GPUImagePlaneSweepDepthProps['referenceImageWindow'][]) {
    refuse(malformed, ' must be an object with sourceWidth, sourceHeight and sourcePixelOrigin');
  }
  refuse({...window, sourceWidth: 1}, '.sourceWidth must be an integer in [2, 4294967295]');
  refuse({...window, sourceHeight: 1}, '.sourceHeight must be an integer in [2, 4294967295]');
  refuse(
    {...window, sourceWidth: 65536, sourceHeight: 65536},
    '.sourceWidth × sourceHeight must be at most 4294967295'
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
  refuse({...window, sourcePixelOrigin: null!}, '.sourcePixelOrigin must be one packed view');
  refuse(
    {...window, sourcePixelOrigin: context.view('uint32', 1)},
    '.sourcePixelOrigin must have 2 rows'
  );
  refuse(
    {
      ...window,
      sourcePixelOrigin: context.view('float32', 2) as unknown as GraphDataView<'uint32'>
    },
    '.sourcePixelOrigin must be packed, uint32-aligned uint32 GPU data'
  );
  expect(
    new GPUImagePlaneSweepDepth({
      ...props,
      referenceImageWindow: {
        ...window,
        sourceWidth: 65535,
        sourceHeight: 65537
      }
    }).estimatedCommandNodeCount
  ).toBe(5);
});

it('packs the unsigned crop coordinates in column-row order without coercing invalid numbers', () => {
  const pack = getGPUImagePlaneSweepDepthSourcePixelOriginValues;
  expect(pack([7, 11])).toEqual(Uint32Array.of(7, 11));
  expect(pack([0xfffffffe, 0])).toEqual(Uint32Array.of(0xfffffffe, 0));
  expect(() => pack(null!)).toThrow(
    'image-plane-sweep-depth referenceImageWindow.sourcePixelOrigin must contain two integers'
  );
  expect(() => pack([0xffffffff, 0])).toThrow(
    'image-plane-sweep-depth referenceImageWindow.sourcePixelOrigin[0]'
  );
  expect(() => pack([0, 4.5])).toThrow(
    'image-plane-sweep-depth referenceImageWindow.sourcePixelOrigin[1]'
  );
});

it('checks each packed point view, position byte range and output alias', () => {
  const {props, context} = makeFixture();
  const {graph, view} = context;
  const {output} = props;
  const {points} = output;
  const refuse = (
    pointOutputs: GPUImagePlaneSweepDepthProps['output']['points'],
    reason: string
  ) => {
    expect(
      () => new GPUImagePlaneSweepDepth({...props, output: {...output, points: pointOutputs}})
    ).toThrow(`image-plane-sweep-depth ${reason}`);
  };
  for (const malformed of [
    null,
    true
  ] as unknown as GPUImagePlaneSweepDepthProps['output']['points'][]) {
    refuse(malformed, 'output.points must be an object with positions, pixelRows and validity');
  }
  refuse({...points, positions: undefined!}, 'output.points.positions must be one packed view');
  refuse(
    {...points, positions: view('float32x4', 4) as unknown as GraphDataView<'float32x3'>},
    'output.points.positions must be packed, uint32-aligned float32x3 GPU data'
  );
  refuse({...points, positions: view('float32x3', 3)}, 'output.points.positions must have 4 rows');
  for (const name of ['pixelRows', 'validity'] as const) {
    refuse(
      {...points, [name]: view('float32', 4) as unknown as GraphDataView<'uint32'>},
      `output.points.${name} must be packed, uint32-aligned uint32 GPU data`
    );
    refuse({...points, [name]: view('uint32', 3)}, `output.points.${name} must have 4 rows`);
  }
  const copyOnly = graph.createTransientBuffer({
    id: 'point-copy-only',
    byteLength: 48,
    usage: Buffer.COPY_SRC
  });
  refuse(
    {...points, positions: graph.createDataView(copyOnly, {format: 'float32x3', length: 4})},
    'output.points.positions buffer usage must include Buffer.STORAGE'
  );
  const positionsPastEnd = Object.create(points.positions, {
    byteOffset: {value: 4}
  }) as GraphDataView<'float32x3'>;
  refuse(
    {...points, positions: positionsPastEnd},
    'output.points.positions byte range end must be at most 48'
  );
  refuse(
    {...points, validity: output.validity},
    'output.validity chunk 0 and output.points.validity chunk 0 aligned binding byte ranges must not overlap'
  );
  const borrowedInput = graph.createDataView(props.image.storage.values.buffer, {
    format: 'uint32',
    length: 4
  });
  refuse(
    {...points, pixelRows: borrowedInput},
    'outputs must not share buffers with inputs: output.points.pixelRows conflicts with image.storage.values'
  );
  const prefixedPositions = graph.createDataView(context.buffer(112), {
    format: 'float32x3',
    length: 4,
    byteOffset: 64
  });
  Object.assign(context.device.limits, {maxStorageBufferBindingSize: 100});
  refuse(
    {...points, positions: prefixedPositions},
    'output.points.positions needs 112 bytes in one binding (limit 100)'
  );
});

it('captures point and crop origin views and adds one kernel after the original four', () => {
  const {context, props} = makeFixture();
  const contributor = new GPUImagePlaneSweepDepth(props);
  props.referenceImageWindow.sourcePixelOrigin =
    makeFixture().props.referenceImageWindow.sourcePixelOrigin;
  props.referenceImageWindow.sourceWidth = 5;
  props.output.points.positions = makeFixture().props.output.points.positions;
  const nodes = contributor.getCommandNodes(context.graph);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes.map(({id}) => id)).toEqual(
    ['calibrate', 'score', 'select', 'publish', 'unproject'].map(
      stage => `image-plane-sweep-depth-${stage}`
    )
  );
  const pointKernel = kernels[4];
  expect(pointKernel.constants).toMatchObject({
    WIDTH: 2,
    HEIGHT: 2,
    SOURCE_WIDTH: 8,
    SOURCE_HEIGHT: 6
  });
  expect(pointKernel.constants).not.toHaveProperty('SOURCE_COLUMN');
  expect(pointKernel.constants).not.toHaveProperty('SOURCE_ROW');
  expect(getStorageBindingCount(pointKernel.source)).toBe(7);
  expect(new WgslReflect(pointKernel.source).entry.compute).toHaveLength(1);
  expect(pointKernel.source).toContain('positionsOffset + index * 3u');
  expect(pointKernel.source).toContain('results[resultWord + 2u]');
  expect(pointKernel.source).toContain('sourcePixelOrigin[sourcePixelOriginOffset + 1u]');
  expect(pointKernel.source).toContain(
    'sourceColumn <= SOURCE_WIDTH - WIDTH && sourceRow <= SOURCE_HEIGHT - HEIGHT'
  );
  expect(pointKernel.source).toContain('focals >= vec2f(9.5367431640625e-7)');
  const numericGuard = pointKernel.source.indexOf('if (canUnproject(depth, calibration, pose))');
  expect(numericGuard).toBeGreaterThanOrEqual(0);
  expect(numericGuard).toBeLessThan(pointKernel.source.indexOf('let rayY'));
  expect(pointKernel.source).toContain('vec3f(rayX, rayY, 1.0) * depth - pose.translation');
  expect(pointKernel.source).toContain('invertPoseRotation(pose.rotation) * centeredPoint');
});

it('reserves all scratch ranges under one internal graph resource ID', () => {
  const {context, props} = makeFixture();
  const {graph} = context;
  const before = getAuditResourceCounts(context);
  graph.add(new GPUImagePlaneSweepDepth(props));
  expect(getAuditResourceCounts(context)).toEqual({
    ...before,
    nodes: before.nodes + 5,
    buffers: before.buffers + 1
  });

  const occupied = makeFixture();
  const scratchId = 'image-plane-sweep-depth-internal-scratch';
  occupied.context.graph.importBuffer({id: scratchId, byteLength: 4, usage: Buffer.STORAGE});
  const occupiedCounts = getAuditResourceCounts(occupied.context);
  occupied.context.graph.add(new GPUImagePlaneSweepDepth(occupied.props));
  expect(getAuditResourceCounts(occupied.context)).toEqual({
    ...occupiedCounts,
    nodes: occupiedCounts.nodes + 5,
    buffers: occupiedCounts.buffers + 1
  });
  expect(() =>
    occupied.context.graph.importBuffer({
      id: `${scratchId}-1`,
      byteLength: 4,
      usage: Buffer.STORAGE
    })
  ).toThrow('already in use');
});

it('preflights the cropped binding count and combined scratch size before registration', () => {
  const {context, props} = makeFixture();
  const contributor = new GPUImagePlaneSweepDepth(props);
  const before = getAuditResourceCounts(context);
  Object.assign(context.device.limits, {maxStorageBuffersPerShaderStage: 6});
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(
    /^image-plane-sweep-depth kernel storage bindings must be at most 6/
  );
  Object.assign(context.device.limits, {maxStorageBuffersPerShaderStage: 8, maxBufferSize: 575});
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(
    /^image-plane-sweep-depth scratch byteLength must be at most 575/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('preflights foreign point views before declaring scratch', () => {
  const {context, props} = makeFixture();
  props.output.points.positions = makeFixture().props.output.points.positions;
  const before = getAuditResourceCounts(context);
  expect(() => new GPUImagePlaneSweepDepth(props).getCommandNodes(context.graph)).toThrow(
    /^image-plane-sweep-depth views must belong to the target graph/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('declares named point outputs and rejects missing or reused destinations', () => {
  const {props} = makeFixture();
  const operationProps: ImagePlaneSweepDepthOperationProps = {
    device: props.device,
    grid: props.grid,
    viewCount: 2,
    planeCount: 3,
    referenceImageWindow: {...props.referenceImageWindow, sourcePixelOrigin: 'crop-origin'},
    image: {values: 'image'},
    intrinsics: 'intrinsics',
    extrinsics: 'extrinsics',
    parameters: 'parameters',
    output: {
      depth: 'depth',
      selectedPlane: 'plane',
      support: 'support',
      ambiguity: 'ambiguity',
      validity: 'validity',
      status: {complete: 'complete', approximation: 'approximation'},
      points: {positions: 'scene-points', pixelRows: 'pixel-rows', validity: 'point-validity'}
    }
  };
  const operation = new GPUImagePlaneSweepDepthOperation(operationProps);
  expect(operation.inputs['sourcePixelOrigin']).toBe('crop-origin');
  expect(operation.outputs).toMatchObject({
    pointPositions: {value: 'scene-points', format: 'float32x3', length: 4},
    pointPixelRows: {value: 'pixel-rows', format: 'uint32', length: 4},
    pointValidity: {value: 'point-validity', format: 'uint32', length: 4}
  });
  for (const malformed of [null, true]) {
    expect(
      () =>
        new GPUImagePlaneSweepDepthOperation({
          ...operationProps,
          output: {
            ...operationProps.output,
            points: malformed as unknown as typeof operationProps.output.points
          }
        })
    ).toThrow(/^image-plane-sweep-depth output.points must be an object with graph names/);
    expect(
      () =>
        new GPUImagePlaneSweepDepthOperation({
          ...operationProps,
          referenceImageWindow: malformed as unknown as typeof operationProps.referenceImageWindow
        })
    ).toThrow(/^image-plane-sweep-depth referenceImageWindow must be an object/);
  }
  expect(
    () =>
      new GPUImagePlaneSweepDepthOperation({
        ...operationProps,
        referenceImageWindow: {
          ...operationProps.referenceImageWindow!,
          sourcePixelOrigin: ''
        }
      })
  ).toThrow(
    /^image-plane-sweep-depth inputs.sourcePixelOrigin must be a non-empty graph value name/
  );
  const points = operationProps.output.points!;
  const refusals = [
    ['positions', 'pointPositions'],
    ['pixelRows', 'pointPixelRows'],
    ['validity', 'pointValidity']
  ] as const;
  for (const [field, port] of refusals) {
    expect(
      () =>
        new GPUImagePlaneSweepDepthOperation({
          ...operationProps,
          output: {
            ...operationProps.output,
            points: {...points, [field]: ''}
          }
        })
    ).toThrow(`image-plane-sweep-depth outputs.${port}.value must be a non-empty graph value name`);
  }
  expect(
    () =>
      new GPUImagePlaneSweepDepthOperation({
        ...operationProps,
        output: {
          ...operationProps.output,
          points: {...points, validity: 'validity'}
        }
      })
  ).toThrow(/^image-plane-sweep-depth outputs.pointValidity must name a graph value/);
});

it('has a hand-checkable intersection and forward projection for a cropped, skewed camera', () => {
  const point = intersectScenePlane(10, 13, KNOWN_PLANE_X);
  expect(point[0]).toBe(2);
  expect(point[1]).toBeCloseTo(7 / 8 - (7 / 6) * REFERENCE_SHEAR, 13);
  expect(point[2]).toBeCloseTo(-7 / 6, 13);
  const projection = projectToSource(point);
  expect(projection[0]).toBeCloseTo(10, 13);
  expect(projection[1]).toBeCloseTo(13, 13);
  expect(projection[2]).toBe(4);
  expect(13 * REFERENCE_WINDOW.sourceWidth + 10).toBe(257);
  const scene = makeCroppedPointScene();
  expect(scorePlaneSweepPixel(scene, 3, 2)).toEqual({
    depth: 4,
    selectedPlane: 1,
    support: 2,
    ambiguity: 0,
    validity: 1
  });
  expect(scorePlaneSweepPixel(scene, 2, 2).validity).toBe(0);
});
