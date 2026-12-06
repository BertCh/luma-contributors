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
  GPUPointTrackPixelCentres,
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
  makeSeededTrajectoryFixture,
  renderObjectTracks3DFixture
} from './object-tracks-3d-reference';
import {dispatchTrackKernel} from './track-kernel-audit';
import {OBJECT_TRACKS_VELOCITY_WGSL} from '../../../src/pointcloud-analysis/object-tracks-3d/object-tracks-3d-kernels';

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

  for (const [patch, diagnostic] of [
    [{labels: undefined}, 'labels or pointTracks must be supplied'],
    [
      {
        labels: undefined,
        labelSlotObjectIds: 'slot-map',
        pointTracks: {
          queryCount: 1,
          positions: 'positions',
          occlusion: 'hidden',
          validity: 'query-good',
          objectIds: 'query-ids'
        }
      },
      'labelSlotObjectIds requires labels'
    ],
    [
      {labelEncoding: 'object-id', labelSlotObjectIds: 'slot-map'},
      "labelSlotObjectIds requires labelEncoding 'slot'"
    ],
    [{geometry: undefined}, "geometry.kind must be 'depth' or 'point-map'"],
    [{geometry: {kind: 'point-map'}}, 'geometry.pointMap must name a graph value'],
    [{geometry: {kind: 'depth', intrinsics: 'pinhole'}}, 'geometry.depth must name a graph value'],
    [{geometry: {kind: 'depth', depth: 'depth'}}, 'geometry.intrinsics must name a graph value'],
    [{output: undefined}, 'output must supply trajectory value names'],
    [
      {output: {...props.output, status: undefined}},
      'output.status must supply a complete value name'
    ],
    [
      {objectCount: 0},
      `objectCount must be an integer in [1, ${MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT}]`
    ],
    [
      {frameCount: MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT + 1},
      `frameCount must be an integer in [1, ${MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT}]`
    ]
  ] as const) {
    expect(
      () =>
        new GPUObjectTracks3DOperation({
          ...props,
          ...patch
        } as GPUObjectTracks3DOperationProps)
    ).toThrow(`test-track-operation ${diagnostic}`);
  }
  const maximum = new GPUObjectTracks3DOperation({
    ...props,
    grid: {width: MAXIMUM_OBJECT_TRACKS_3D_IMAGE_AXIS, height: 1},
    frameCount: MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT,
    objectCount: MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT
  });
  try {
    expect(maximum.outputs['xyz'].length).toBe(
      MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT * MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT
    );
  } finally {
    maximum.destroy();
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

it('reports a finite zero-matrix pose as a gap independently of metadata', () => {
  const {input} = makeSeededTrajectoryFixture();
  const first = input.cameraToWorld!.transform.slice();
  first.fill(0, 12, 24);
  const actual = computeObjectTracks3DReference({
    ...input,
    cameraToWorld: {transform: first}
  });
  expect(actual.rows[1]).toMatchObject({
    pointCount: 0,
    validity: 0,
    gap: 1,
    xyz: [NaN, NaN, NaN]
  });
  expect(actual.complete).toBe(1);
});

it('matches the closed-form dyadic medians and validity across seeded trajectory clips', () => {
  const {input, expected} = makeSeededTrajectoryFixture();
  const actual = computeObjectTracks3DReference(input);
  expect(actual.complete).toBe(1);
  for (const [index, row] of actual.rows.entries()) {
    const {count, xyz} = expected[index];
    expect(row).toMatchObject({
      xyz,
      pointCount: count,
      validity: Number(count > 0),
      gap: Number(count === 0)
    });
  }
});

it('checks the pixel-centre adapter at minimum and maximum pair counts and names invalid ports', () => {
  const {graph, view} = makeDeclaration();
  const maxPairs = MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT * MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT;
  const positions = view('float32', 2);
  const output = view('float32', 2);
  const kernel = new GPUPointTrackPixelCentres({positions, output});
  const nodes = kernel.getCommandNodes(graph);
  expect(nodes).toHaveLength(1);
  expect(getParsedKernelSources(nodes).size).toBe(1);
  expect(
    nodes[0].resources?.filter(
      resource =>
        'buffer' in resource && (resource.buffer === positions || resource.buffer === output)
    )
  ).toHaveLength(2);
  const largestPositions = view('float32', maxPairs * 2);
  expect(
    () =>
      new GPUPointTrackPixelCentres({
        positions: largestPositions,
        output: view('float32', maxPairs * 2)
      })
  ).not.toThrow();
  for (const length of [1, 3, maxPairs * 2 + 2]) {
    expect(
      () =>
        new GPUPointTrackPixelCentres({
          positions: view('float32', length),
          output
        })
    ).toThrow(
      `gpu-point-track-pixel-centres positions.length / 2 must be an integer in [1, ${maxPairs}]`
    );
  }
  expect(() => new GPUPointTrackPixelCentres({positions, output: view('float32', 4)})).toThrow(
    'gpu-point-track-pixel-centres output must have 2 rows'
  );
  expect(() => new GPUPointTrackPixelCentres({positions, output: positions})).toThrow(
    /gpu-point-track-pixel-centres .*output.*positions/
  );
  expect(
    () =>
      new GPUPointTrackPixelCentres({
        positions: view('uint32', 2) as never,
        output
      })
  ).toThrow(
    'gpu-point-track-pixel-centres positions must be packed, uint32-aligned float32 GPU data'
  );
  expect(() => kernel.getCommandNodes(makeDeclaration().graph)).toThrow(
    /gpu-point-track-pixel-centres .*belong/
  );
});

it('audits the generated pixel conversion across the half-open left edge in Node', () => {
  const {graph, view} = makeDeclaration();
  const positions = Float32Array.of(-(2 ** -26), 0.5, 0, 0.5);
  const centres = new Float32Array(positions.length);
  const nodes = new GPUPointTrackPixelCentres({
    positions: view('float32', positions.length),
    output: view('float32', centres.length)
  }).getCommandNodes(graph);
  const [kernel] = getParsedKernelSources(nodes).configurations;
  dispatchTrackKernel(kernel, {positions, centres});
  expect(Array.from(centres)).toEqual([-0.5 - 2 ** -24, 0, -0.5, 0]);
});

it('audits the emitted even-median words through translated position in Node', () => {
  const {graph, props, rowCount} = makeDeclaration();
  const nodes = new GPUObjectTracks3D(props).getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  const run = (name: string, arrays: Record<string, Uint32Array | Float32Array>) => {
    const [kernel] = sources.getConfigurations(`test-tracks-${name}`);
    // The interpreter lacks ldexp. The scale for this fixture is a normal, exact power of two.
    const source = kernel.source.replace(
      'ldexp(f32(errorUnits), i32(smallerExponent) - 150)',
      'f32(errorUnits) * exp2(f32(i32(smallerExponent) - 150))'
    );
    try {
      dispatchTrackKernel({...kernel, source}, arrays);
    } catch (error) {
      throw new Error(`Node could not dispatch ${name}`, {cause: error});
    }
  };
  const medians = new Float32Array(rowCount * 6);
  const endpointWords = new Uint32Array(Float32Array.of(1024, 1024, 1024, 1024 + 2 ** -13).buffer);
  const sortedCoordinates = endpointWords.map(word => word ^ 0x80000000);
  const segmentOffsets = new Uint32Array(rowCount + 1).fill(4);
  segmentOffsets.set([0, 2]);
  run('median-2', {segmentOffsets, sortedCoordinates, medians});
  const frameMotion = new Uint32Array(5 * 8);
  const frameFloats = new Float32Array(frameMotion.buffer);
  frameFloats[6] = frameFloats[14] = -1024;
  frameMotion[10] = 1000;
  const metadata = Uint32Array.of(0);
  const xyz = new Float32Array(rowCount * 3);
  run('publish-centroids', {
    objectIds: Uint32Array.of(7, 8, 9),
    frameMotion,
    metadata,
    medians,
    xyz,
    outputObjectId: new Uint32Array(rowCount),
    outputFrameStamps: new Uint32Array(rowCount * 4)
  });
  expect(xyz[2]).toBe(0);
  expect(xyz[5]).toBe(2 ** -14);
  expect(medians[5]).toBe(0);
  expect(medians[11]).toBe(2 ** -14);
});

it('audits moving and common pose translation cancellation in the emitted WGSL helper', () => {
  const rates = new Float32Array(2);
  // The interpreter lacks ldexp. This fixture only uses exact, normal powers of two.
  const source = OBJECT_TRACKS_VELOCITY_WGSL.replace(
    'ldexp(f32(errorUnits), i32(smallerExponent) - 150)',
    'f32(errorUnits) * exp2(f32(i32(smallerExponent) - 150))'
  );
  dispatchTrackKernel(
    {
      id: 'moving-pose-rate',
      operation: 'trajectory velocity',
      constants: {},
      configurationKey: '',
      entryPoint: 'main',
      source: `
      @group(0) @binding(0) var<storage, read> frameMotion: array<u32>;
      @group(0) @binding(1) var<storage, read_write> rates: array<f32>;
      const frameMotionOffset = 0u;
      ${source}
      @compute @workgroup_size(1) fn main() {
        let previous = bitcast<f32>(frameMotion[0]);
        rates[0] = worldDifferenceRate(1024.0, previous, -1024.0, 0.0, 0.00006103515625, 0.0, 1.0);
        rates[1] = worldDifferenceRate(1024.0, 1024.0, -1024.0, -1024.0, 0.00006103515625, 0.0, 1.0);
      }
    `
    },
    {frameMotion: new Uint32Array(Float32Array.of(2 ** -15).buffer), rates}
  );
  expect(Array.from(rates)).toEqual([2 ** -15, 2 ** -14]);
});

it('pins the committed even-median rate with identity poses', () => {
  const cases = [
    [0.1, 0.1, 0.2, 1, 0.5],
    [0.1, 0.3, 0.1, 0.8, 0.25],
    [0.3, 0.6, 0.7, 1.2, 0.5],
    [0.1, 0.1, 0.1, 0.2, 0.05000000447034836]
  ];
  const encoded = Float32Array.from(
    cases.flatMap(([first, second, third, fourth]) => {
      const previous = (Math.fround(first) + Math.fround(second)) / 2;
      const current = (Math.fround(third) + Math.fround(fourth)) / 2;
      return [
        Math.fround(previous),
        Math.fround(current),
        previous - Math.fround(previous),
        current - Math.fround(current)
      ];
    })
  );
  const rates = new Float32Array(cases.length);
  const source = OBJECT_TRACKS_VELOCITY_WGSL.replace(
    'ldexp(f32(errorUnits), i32(smallerExponent) - 150)',
    'f32(errorUnits) * exp2(f32(i32(smallerExponent) - 150))'
  );
  dispatchTrackKernel(
    {
      id: 'identity-pose-rate',
      operation: 'trajectory velocity',
      constants: {},
      configurationKey: '',
      entryPoint: 'main',
      source: `
      @group(0) @binding(0) var<storage, read> frameMotion: array<u32>;
      @group(0) @binding(1) var<storage, read_write> rates: array<f32>;
      const frameMotionOffset = 0u;
      ${source}
      @compute @workgroup_size(4) fn main(@builtin(global_invocation_id) index: vec3u) {
        let start = index.x * 4u;
        let previous = bitcast<f32>(frameMotion[start]);
        let current = bitcast<f32>(frameMotion[start + 1u]);
        let previousCorrection = bitcast<f32>(frameMotion[start + 2u]);
        let currentCorrection = bitcast<f32>(frameMotion[start + 3u]);
        rates[index.x] = worldDifferenceRate(current, previous, 0.0, 0.0, currentCorrection, previousCorrection, 1.0);
      }
    `
    },
    {frameMotion: new Uint32Array(encoded.buffer), rates}
  );
  expect(Array.from(rates)).toEqual(cases.map(([, , , , expected]) => expected));
});
