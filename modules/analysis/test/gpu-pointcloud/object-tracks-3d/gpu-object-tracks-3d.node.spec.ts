// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUObjectTracks3D,
  GPUObjectTracks3DOperation,
  MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_IMAGE_AXIS,
  MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_PIXEL_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_SAMPLE_COUNT,
  type GPUObjectTracks3DProps,
  type GPUObjectTracks3DOperationProps
} from '../../../src/pointcloud-analysis/object-tracks-3d/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeObjectTracks3DReference,
  makeRotatedPointMapFixture,
  renderObjectTracks3DFixture
} from './object-tracks-3d-reference';

function makeDeclaration() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x3' | 'float32x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `track-test-${sequence++}`, format, length);
  const frameCount = 5;
  const objectCount = 3;
  const queryCount = 5;
  const pixelCount = frameCount * 13 * 4;
  const queryRows = frameCount * queryCount;
  const rowCount = frameCount * objectCount;
  const depth = {
    kind: 'depth' as const,
    depth: view('float32', pixelCount),
    intrinsics: view('float32x4', frameCount),
    validity: view('uint32', pixelCount)
  };
  const pointTracks = {
    queryCount,
    positions: view('float32', 2 * queryRows),
    occlusion: view('float32', queryRows),
    validity: view('uint32', queryRows),
    objectIds: view('uint32', queryCount)
  };
  const cameraToWorld = {
    transform: view('float32', frameCount * GPU_POSE_RECORD_LAYOUT.wordCount),
    validity: view('uint32', frameCount)
  };
  const props: GPUObjectTracks3DProps = {
    id: 'test-tracks',
    grid: {width: 13, height: 4},
    frameCount,
    objectIds: view('uint32', objectCount),
    frameStamps: view('uint32', frameCount * GPU_FRAME_STAMP_LAYOUT.wordCount),
    labels: view('uint32', pixelCount),
    geometry: depth,
    pointTracks,
    cameraToWorld,
    inputComplete: view('uint32', 1),
    output: {
      frameStamps: view('uint32', rowCount * GPU_FRAME_STAMP_LAYOUT.wordCount),
      objectId: view('uint32', rowCount),
      xyz: view('float32x3', rowCount),
      velocity: view('float32x3', rowCount),
      velocityValidity: view('uint32', rowCount),
      validity: view('uint32', rowCount),
      gap: view('uint32', rowCount),
      occlusion: view('uint32', rowCount),
      pointCount: view('uint32', rowCount),
      status: {complete: view('uint32', 1)}
    }
  };
  return {graph, props, view, depth, pointTracks, cameraToWorld, rowCount, pixelCount};
}

it('resolves medians, real elapsed time across a gap and visible versus hidden queries by hand', () => {
  const fixture = renderObjectTracks3DFixture();
  const hybrid = computeObjectTracks3DReference(fixture);
  expect(hybrid.complete).toBe(1);
  expect(hybrid.rows.slice(0, 5).map(row => row.xyz)).toEqual([
    [-2, 0, 2],
    [NaN, NaN, NaN],
    [1.125, 0, 2],
    [5.125, 0, 2],
    [NaN, NaN, NaN]
  ]);
  expect(hybrid.rows.slice(0, 5).map(row => row.pointCount)).toEqual([5, 0, 4, 4, 0]);
  expect(hybrid.rows.slice(0, 5).map(row => row.occlusion)).toEqual([0, 1, 0, 0, 0]);
  expect(hybrid.rows[2].velocity).toEqual([25 / 12, 0, 0]);
  expect(hybrid.rows[3].velocity).toEqual([2, 0, 0]);
  expect(hybrid.rows[5].objectId).toBe(42);
  expect(hybrid.rows[5].velocityValidity).toBe(0);
  expect(hybrid.rows[6].velocity).toEqual([0, 0, 0]);
  expect(hybrid.rows[8]).toMatchObject({validity: 1, occlusion: 0, pointCount: 3});
  expect(hybrid.rows.slice(10).every(row => row.gap === 1 && row.occlusion === 0)).toBe(true);

  const masks = computeObjectTracks3DReference({...fixture, pointTracks: undefined});
  expect(masks.rows[0]).toMatchObject({xyz: [-1.5, 0, 2], pointCount: 4});
  expect(masks.rows[1]).toMatchObject({gap: 1, occlusion: 0});
  expect(masks.rows[2].velocity).toEqual([5 / 3, 0, 0]);

  const queries = computeObjectTracks3DReference({
    ...fixture,
    labels: undefined,
    cameraToWorld: undefined
  });
  expect(queries.rows[0].xyz).toEqual([-2.25, 0, 2]);
  expect(queries.rows[2].xyz).toEqual([0.25, 0, 2]);
});

it('takes the median after a world transform, including a negative world Z', () => {
  const fixture = makeRotatedPointMapFixture();
  const world = computeObjectTracks3DReference(fixture).rows[0];
  expect(world.pointCount).toBe(3);
  expect(world.xyz[0]).toBeCloseTo(10 - Math.SQRT2, 6);
  expect(world.xyz.slice(1)).toEqual([20, -3]);
  expect(
    computeObjectTracks3DReference({...fixture, cameraToWorld: undefined}).rows[0].xyz
  ).toEqual([0, 0, 2]);
});

it('validates all construction bounds, layouts, status fields and output aliases', () => {
  const {graph, props, view, depth, pointTracks, cameraToWorld, rowCount, pixelCount} =
    makeDeclaration();
  const reject = (patch: Partial<GPUObjectTracks3DProps>, message: string | RegExp) => {
    expect(() => new GPUObjectTracks3D({...props, ...patch})).toThrow(message);
  };
  reject(
    {grid: {width: 0, height: 4}},
    `test-tracks grid.width must be an integer in [1, ${MAXIMUM_OBJECT_TRACKS_3D_IMAGE_AXIS}]`
  );
  reject(
    {grid: {width: 13, height: 2.5}},
    `test-tracks grid.height must be an integer in [1, ${MAXIMUM_OBJECT_TRACKS_3D_IMAGE_AXIS}]`
  );
  reject(
    {frameCount: 257},
    `test-tracks frameCount must be an integer in [1, ${MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT}]`
  );
  reject(
    {grid: {width: 4096, height: 4096}},
    `test-tracks grid.width × grid.height × frameCount must be at most ${MAXIMUM_OBJECT_TRACKS_3D_PIXEL_COUNT}`
  );
  reject(
    {objectIds: view('uint32', 1025)},
    `test-tracks objectIds.length must be an integer in [1, ${MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT}]`
  );
  reject(
    {frameStamps: view('uint32', 19)},
    'test-tracks frameStamps.length must be an integer in [20, 20]'
  );
  const copyBuffer = graph.createTransientBuffer({
    id: 'only-copy',
    byteLength: 80,
    usage: Buffer.COPY_DST
  });
  const copyStamps = graph.createDataView(copyBuffer, {format: 'uint32', length: 20});
  reject(
    {frameStamps: copyStamps},
    'test-tracks frameStamps buffer usage must include Buffer.STORAGE'
  );
  reject(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    'test-tracks spatialContext does not support longitude-latitude'
  );
  reject(
    {spatialContext: {coordinateSpace: 'planar', metric: 'native'}},
    "test-tracks spatialContext.units must be 'meters'"
  );
  reject(
    {labels: undefined, pointTracks: undefined},
    'test-tracks labels or pointTracks must be supplied'
  );
  reject({labels: view('uint32', pixelCount - 1)}, 'test-tracks labels.length');
  reject(
    {labels: undefined, labelSlotObjectIds: view('uint32', 10)},
    'test-tracks labelSlotObjectIds requires labels'
  );
  reject(
    {labelEncoding: 'object-id', labelSlotObjectIds: view('uint32', 10)},
    "test-tracks labelSlotObjectIds requires labelEncoding 'slot'"
  );
  reject(
    {labelSlotObjectIds: view('uint32', 6)},
    'test-tracks labelSlotObjectIds.length / frameCount must be an integer'
  );
  reject(
    {labelSlotObjectIds: view('uint32', 0)},
    'test-tracks labelSlotObjectIds.length / frameCount must be an integer'
  );
  reject(
    {pointTracks: {...pointTracks, queryCount: 16385}},
    `test-tracks pointTracks.queryCount must be an integer in [1, ${MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT}]`
  );
  reject(
    {pointTracks: {...pointTracks, positions: view('float32', 49)}},
    'test-tracks pointTracks.positions.length'
  );
  reject(
    {pointTracks: {...pointTracks, occlusion: view('float32', 24)}},
    'test-tracks pointTracks.occlusion.length'
  );
  reject(
    {pointTracks: {...pointTracks, validity: view('uint32', 24)}},
    'test-tracks pointTracks.validity.length'
  );
  reject(
    {pointTracks: {...pointTracks, objectIds: view('uint32', 4)}},
    'test-tracks pointTracks.objectIds.length'
  );
  reject(
    {
      grid: {width: 1024, height: 1024},
      labels: view('uint32', 5 * 1024 * 1024)
    },
    `test-tracks labels.length + pointTracks.queryCount × frameCount must be at most ${MAXIMUM_OBJECT_TRACKS_3D_SAMPLE_COUNT}`
  );
  reject(
    {geometry: {...depth, validity: view('uint32', 1)}},
    'test-tracks geometry.validity.length'
  );
  reject({geometry: {...depth, depth: view('float32', 1)}}, 'test-tracks geometry.depth.length');
  reject(
    {geometry: {...depth, intrinsics: view('float32x4', 4)}},
    'test-tracks geometry.intrinsics.length'
  );
  reject(
    {geometry: {kind: 'point-map', pointMap: view('float32x3', 1)}},
    'test-tracks geometry.pointMap.length'
  );
  reject(
    {cameraToWorld: {...cameraToWorld, transform: view('float32', 5)}},
    'test-tracks cameraToWorld.transform.length'
  );
  reject(
    {cameraToWorld: {...cameraToWorld, validity: view('uint32', 4)}},
    'test-tracks cameraToWorld.validity.length'
  );
  reject({inputComplete: view('uint32', 2)}, 'test-tracks inputComplete.length');
  reject(
    {output: {...props.output, xyz: view('float32x3', rowCount - 1)}},
    'test-tracks output.xyz.length'
  );
  reject(
    {output: {...props.output, frameStamps: view('uint32', rowCount)}},
    'test-tracks output.frameStamps.length'
  );
  reject(
    {
      output: {...props.output, xyz: view('uint32', rowCount) as unknown as typeof props.output.xyz}
    },
    /test-tracks output\.xyz.*float32x3/
  );
  reject(
    {output: {...props.output, validity: props.output.gap}},
    /test-tracks .*aligned binding byte ranges must not overlap/
  );
  reject(
    {output: {...props.output, status: {complete: view('uint32', 2)}}},
    'test-tracks output.status.complete.length'
  );
  const extraStatus = {...props.output.status, overflow: view('uint32', 1)};
  reject(
    {output: {...props.output, status: extraStatus}},
    /test-tracks output\.status\.overflow.*complete/
  );
  reject(
    {output: {...props.output, status: {complete: props.inputComplete!}}},
    /test-tracks outputs must not share buffers with inputs.*output\.status\.complete.*inputComplete/
  );
  const packed = view('uint32', 128);
  const sharedValidity = graph.createDataView(packed.buffer, {format: 'uint32', length: rowCount});
  const sharedVelocityValidity = graph.createDataView(packed.buffer, {
    format: 'uint32',
    length: rowCount,
    byteOffset: 256
  });
  reject(
    {output: {...props.output, validity: sharedValidity, velocityValidity: sharedVelocityValidity}},
    'test-tracks output.velocityValidity must not share a buffer with read-only output.validity'
  );
});

it('declares the captured graph, parses its WGSL and stays within core bindings and the node budget', () => {
  const {graph, props, view, depth, pointTracks, rowCount} = makeDeclaration();
  const originalPositions = pointTracks.positions;
  const originalOutput = props.output.xyz;
  const originalLabelMapping = view('uint32', 10);
  props.labelSlotObjectIds = originalLabelMapping;
  const contributor = new GPUObjectTracks3D(props);
  pointTracks.positions = view('float32', 1);
  depth.depth = view('float32', 1);
  props.geometry = {kind: 'point-map', pointMap: view('float32x3', 1)};
  props.output.xyz = view('float32x3', 1);
  props.labels = undefined;
  props.labelSlotObjectIds = undefined;
  props.frameCount = 1;

  const nodes = contributor.getCommandNodes(graph);
  expect(contributor.getCommandNodes(graph)).toBe(nodes);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const shaders = getParsedKernelSources(nodes);
  for (const {source} of shaders.configurations) {
    expect(source.match(/@binding\(/g)?.length ?? 0).toBeLessThanOrEqual(8);
  }
  expect(shaders.get('test-tracks-locate-queries')).toContain('let query = index / 5u');
  expect(shaders.get('test-tracks-locate-mask-pixels')).toContain('frame * 2u + label');
  expect(shaders.get('test-tracks-locate-queries')).toContain('pixelEdgeToCentre(13.0)');
  expect(shaders.get('test-tracks-apply-camera-poses')).toContain(
    'poseRecordRotation(pose) * position'
  );
  expect(shaders.get('test-tracks-lift')).toContain('index - 260u');
  expect(shaders.get('test-tracks-median-2')).toContain('first + (count - 1u) / 2u');
  expect(shaders.get('test-tracks-publish-velocity')).toContain('predecessor / 5u != index / 5u');
  expect(shaders.get('test-tracks-publish-velocity')).toContain(
    'timeWordsDifferenceToF32(readFrameTime(frame)'
  );
  const locate = nodes.find(node => node.id === 'test-tracks-locate-queries');
  const locateMasks = nodes.find(node => node.id === 'test-tracks-locate-mask-pixels');
  const publish = nodes.find(node => node.id === 'test-tracks-publish-centroids');
  expect(
    locate?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === originalPositions
    )
  ).toBe(true);
  expect(
    locateMasks?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === originalLabelMapping
    )
  ).toBe(true);
  expect(
    publish?.resources?.some(resource => 'buffer' in resource && resource.buffer === originalOutput)
  ).toBe(true);
  expect(originalOutput.length).toBe(rowCount);
});

it('declares logical graph values for the fixed trajectories and checks name collisions', () => {
  const props: GPUObjectTracks3DOperationProps = {
    id: 'test-track-operation',
    grid: {width: 2, height: 3},
    frameCount: 4,
    objectCount: 2,
    objectIds: 'selected-identities',
    frameStamps: 'clip-stamps',
    geometry: {kind: 'point-map', pointMap: 'camera-points'},
    labels: 'labels',
    output: {
      frameStamps: 'row-stamps',
      objectId: 'row-object',
      xyz: 'median',
      velocity: 'velocity',
      velocityValidity: 'velocity-valid',
      validity: 'observed',
      gap: 'gap',
      occlusion: 'occluded',
      pointCount: 'observation-count',
      status: {complete: 'complete'}
    }
  };
  const operation = new GPUObjectTracks3DOperation(props);
  try {
    expect(operation.inputs['pointMap']).toBe('camera-points');
    expect(operation.outputs['xyz']).toEqual({value: 'median', format: 'float32x3', length: 8});
    expect(operation.outputs['frameStamps']).toEqual({
      value: 'row-stamps',
      format: 'uint32',
      length: 32
    });
    expect(operation.outputs['complete']).toEqual({value: 'complete', format: 'uint32', length: 1});
    expect(
      () =>
        new GPUObjectTracks3DOperation({
          ...props,
          output: {...props.output, xyz: props.objectIds}
        })
    ).toThrow(/test-track-operation outputs\.xyz must name a graph value/);
  } finally {
    operation.destroy();
  }

  let geometryKindReads = 0;
  // Deliberately exercise a JavaScript descriptor that disagrees with its first discriminator read.
  const geometry = {
    get kind() {
      return geometryKindReads++ === 0 ? 'point-map' : 'depth';
    },
    pointMap: 'camera-points'
  } as GPUObjectTracks3DOperationProps['geometry'];
  const captured = new GPUObjectTracks3DOperation({...props, id: undefined, geometry});
  try {
    expect(captured.id).toBe('gpu-object-tracks-3d');
    expect(captured.inputs['pointMap']).toBe('camera-points');
    expect(captured.inputs).not.toHaveProperty('depth');
    expect(geometryKindReads).toBe(1);
  } finally {
    captured.destroy();
  }
});

it('uses the sprint contributor ID by default', () => {
  const {props} = makeDeclaration();
  expect(new GPUObjectTracks3D({...props, id: undefined}).id).toBe('gpu-object-tracks-3d');
});
