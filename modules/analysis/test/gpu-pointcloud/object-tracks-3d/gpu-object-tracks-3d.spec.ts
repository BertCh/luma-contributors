// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPU_BACKGROUND_LABEL,
  GPU_FRAME_STAMP_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUObjectTracks3D,
  GPUObjectTracks3DOperation,
  GPUPointTrackPixelCentres,
  type GPUObjectTracks3DGeometry,
  type GPUObjectTracks3DProps
} from '../../../src/pointcloud-analysis/object-tracks-3d/index';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeObjectTracks3DReference,
  makeGapPointMapFixture,
  makeRotatedPointMapFixture,
  makeSeededTrajectoryFixture,
  makeSlottedLabelFixture,
  packTrackFixtureStamps,
  renderObjectTracks3DFixture,
  type ObjectTracks3DReferenceInput
} from './object-tracks-3d-reference';

const BYTE_OFFSET = 12;
const ABSOLUTE_TOLERANCE = 0.00001;
const RELATIVE_TOLERANCE = 0.000002;

function declareTracks(device: Device, fixture: ObjectTracks3DReferenceInput, edgeOrigin = false) {
  const harness = makeSpatialFixture(device);
  const {graph, view} = harness;
  const {
    width,
    height,
    frameStamps,
    objectIds,
    geometry,
    labels,
    labelEncoding,
    labelSlotObjectIds,
    pointTracks,
    cameraToWorld,
    inputComplete
  } = fixture;
  const floats = (values: Float32Array) => view('float32', values, BYTE_OFFSET);
  const integers = (values: Uint32Array) => view('uint32', values, BYTE_OFFSET);
  const triples = (values: Float32Array) => view('float32x3', values, BYTE_OFFSET);
  const frameCount = frameStamps.length / GPU_FRAME_STAMP_LAYOUT.wordCount;
  const rowCount = frameCount * objectIds.length;
  const stampBuffer = integers(frameStamps);
  const idBuffer = integers(objectIds);
  const completeBuffer =
    inputComplete === undefined ? undefined : integers(Uint32Array.of(inputComplete));
  const poseValidityBuffer = cameraToWorld?.validity ? integers(cameraToWorld.validity) : undefined;
  const poseBuffer = cameraToWorld && floats(cameraToWorld.transform);
  const querySource = pointTracks && floats(pointTracks.positions);
  const queryPositions =
    edgeOrigin && querySource
      ? floats(new Float32Array(pointTracks!.positions.length))
      : querySource;
  if (edgeOrigin && querySource && queryPositions) {
    graph.add(
      new GPUPointTrackPixelCentres({
        positions: querySource.view,
        output: queryPositions.view
      })
    );
  }
  const geometryValidity = geometry.validity && integers(geometry.validity).view;
  const source: GPUObjectTracks3DGeometry =
    geometry.kind === 'depth'
      ? {
          kind: 'depth',
          depth: floats(geometry.depth).view,
          intrinsics: graph.createDataView(floats(geometry.intrinsics).view.buffer, {
            format: 'float32x4',
            length: frameCount,
            byteOffset: BYTE_OFFSET
          }),
          validity: geometryValidity
        }
      : {kind: 'point-map', pointMap: triples(geometry.pointMap).view, validity: geometryValidity};
  const buffers = {
    frameStamps: integers(new Uint32Array(rowCount * GPU_FRAME_STAMP_LAYOUT.wordCount).fill(255)),
    objectId: integers(new Uint32Array(rowCount).fill(255)),
    xyz: triples(new Float32Array(rowCount * 3).fill(-99)),
    velocity: triples(new Float32Array(rowCount * 3).fill(-99)),
    velocityValidity: integers(new Uint32Array(rowCount).fill(255)),
    validity: integers(new Uint32Array(rowCount).fill(255)),
    gap: integers(new Uint32Array(rowCount).fill(255)),
    occlusion: integers(new Uint32Array(rowCount).fill(255)),
    pointCount: integers(new Uint32Array(rowCount).fill(255)),
    complete: integers(Uint32Array.of(255))
  };
  const props: GPUObjectTracks3DProps = {
    grid: {width, height},
    frameCount,
    objectIds: idBuffer.view,
    frameStamps: stampBuffer.view,
    geometry: source,
    labels: labels && integers(labels).view,
    labelEncoding,
    labelSlotObjectIds: labelSlotObjectIds && integers(labelSlotObjectIds).view,
    pointTracks: pointTracks && {
      queryCount: pointTracks.objectIds.length,
      objectIds: integers(pointTracks.objectIds).view,
      positions: queryPositions!.view,
      occlusion: floats(pointTracks.occlusion).view,
      validity: integers(pointTracks.validity).view
    },
    cameraToWorld: cameraToWorld && {
      transform: poseBuffer!.view,
      validity: poseValidityBuffer?.view
    },
    inputComplete: completeBuffer?.view,
    output: {
      frameStamps: buffers.frameStamps.view,
      objectId: buffers.objectId.view,
      xyz: buffers.xyz.view,
      velocity: buffers.velocity.view,
      velocityValidity: buffers.velocityValidity.view,
      validity: buffers.validity.view,
      gap: buffers.gap.view,
      occlusion: buffers.occlusion.view,
      pointCount: buffers.pointCount.view,
      status: {complete: buffers.complete.view}
    }
  };
  graph.add(new GPUObjectTracks3D(props));
  return {
    harness,
    buffers,
    stampBuffer,
    idBuffer,
    completeBuffer,
    poseValidityBuffer,
    poseBuffer,
    querySource
  };
}

async function expectTrajectories(
  buffers: ReturnType<typeof declareTracks>['buffers'],
  fixture: ObjectTracks3DReferenceInput
) {
  const expected = computeObjectTracks3DReference(fixture);
  for (const column of [
    'objectId',
    'velocityValidity',
    'validity',
    'gap',
    'occlusion',
    'pointCount'
  ] as const) {
    const actual = await readIntegers(buffers[column].buffer, BYTE_OFFSET);
    expect(actual, column).toEqual(expected.rows.map(row => row[column]));
  }
  expect(await readIntegers(buffers.frameStamps.buffer, BYTE_OFFSET)).toEqual(
    expected.rows.flatMap(row => row.frameStamps)
  );
  for (const column of ['xyz', 'velocity'] as const) {
    const actual = await readFloats(buffers[column].buffer, BYTE_OFFSET);
    const expectedValues = expected.rows.flatMap(row => row[column]);
    expect(actual).toHaveLength(expectedValues.length);
    for (const [component, value] of expectedValues.entries()) {
      const label = `${column} component ${component}`;
      if (Number.isNaN(value)) {
        expect(actual[component], label).toBeNaN();
      } else {
        expect(Number.isFinite(actual[component]), label).toBe(true);
        const tolerance = Math.max(ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE * Math.abs(value));
        expect(Math.abs(actual[component] - value), label).toBeLessThanOrEqual(tolerance);
      }
    }
  }
  expect(await readIntegers(buffers.complete.buffer, BYTE_OFFSET)).toEqual([expected.complete]);
}

it('lifts masks, query-major tracks, and both from rendered motion on the GPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = renderObjectTracks3DFixture();
  const inputs = [
    fixture,
    {...fixture, pointTracks: undefined},
    {...fixture, labels: undefined, cameraToWorld: undefined}
  ];
  for (const input of inputs) {
    const {harness, buffers} = declareTracks(device, input);
    try {
      await harness.run();
      await expectTrajectories(buffers, input);
    } finally {
      harness.destroy();
    }
  }
});

it('uses the containing point-map cell and transforms points before taking a world median', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rotated = makeRotatedPointMapFixture();
  const cellQueries = {
    ...rotated,
    labels: undefined,
    cameraToWorld: undefined,
    pointTracks: {
      objectIds: Uint32Array.of(7, 7, 7, 7),
      positions: Float32Array.of(0.5 - 2 ** -25, 0, 0.5, 0, 3.4, 0, 3.5, 0),
      validity: Uint32Array.of(1, 1, 1, 1),
      occlusion: Float32Array.of(-1, -1, -1, -1)
    }
  };
  expect(computeObjectTracks3DReference(cellQueries).rows[0]).toMatchObject({
    xyz: [-1, 2, 2],
    pointCount: 2
  });
  for (const input of [rotated, cellQueries]) {
    const {harness, buffers} = declareTracks(device, input);
    try {
      await harness.run();
      await expectTrajectories(buffers, input);
    } finally {
      harness.destroy();
    }
  }
});

it('rewrites observations, velocities and the completeness certificate on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = renderObjectTracks3DFixture();
  const {harness, buffers, stampBuffer, idBuffer, completeBuffer, poseValidityBuffer} =
    declareTracks(device, fixture);
  try {
    await harness.run();
    await expectTrajectories(buffers, fixture);

    const duplicateTimes = packTrackFixtureStamps([0, 500_000, 500_000, 3_500_000, 5_000_000]);
    const regressiveTimes = packTrackFixtureStamps([0, 500_000, 1_500_000, 3_500_000, -1]);
    const duplicateIndices = fixture.frameStamps.slice();
    duplicateIndices[GPU_FRAME_STAMP_LAYOUT.wordCount + GPU_FRAME_STAMP_LAYOUT.frameIndexLow] = 0;
    for (const badStamps of [duplicateTimes, regressiveTimes, duplicateIndices]) {
      stampBuffer.buffer.write(badStamps, BYTE_OFFSET);
      await harness.run();
      await expectTrajectories(buffers, {...fixture, frameStamps: badStamps});
    }

    const badIds = Uint32Array.of(42, 7, 99);
    stampBuffer.buffer.write(fixture.frameStamps, BYTE_OFFSET);
    idBuffer.buffer.write(badIds, BYTE_OFFSET);
    await harness.run();
    await expectTrajectories(buffers, {...fixture, objectIds: badIds});

    const poseValidity = Uint32Array.of(1, 1, 0, 1, 1);
    idBuffer.buffer.write(fixture.objectIds, BYTE_OFFSET);
    poseValidityBuffer!.buffer.write(poseValidity, BYTE_OFFSET);
    const poseGap = {...fixture, cameraToWorld: {...fixture.cameraToWorld, validity: poseValidity}};
    expect(computeObjectTracks3DReference(poseGap).rows[3].velocity).toEqual([57 / 28, 0, 0]);
    await harness.run();
    expect(await readIntegers(buffers.complete.buffer, BYTE_OFFSET)).toEqual([1]);
    await expectTrajectories(buffers, poseGap);

    poseValidityBuffer!.buffer.write(fixture.cameraToWorld.validity, BYTE_OFFSET);
    completeBuffer!.buffer.write(Uint32Array.of(0), BYTE_OFFSET);
    await harness.run();
    await expectTrajectories(buffers, {...fixture, inputComplete: 0});

    completeBuffer!.buffer.write(Uint32Array.of(1), BYTE_OFFSET);
    await harness.run();
    await expectTrajectories(buffers, fixture);
  } finally {
    harness.destroy();
  }
});

it('keeps subpixel velocity after shifting the world origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const origin of [0, 500_000]) {
    const fixture: ObjectTracks3DReferenceInput = {
      width: 1,
      height: 1,
      frameStamps: packTrackFixtureStamps([0, 31_250]),
      objectIds: Uint32Array.of(7),
      labels: Uint32Array.of(0, 0),
      geometry: {kind: 'point-map', pointMap: Float32Array.of(0, 0, 2, 1 / 128, 0, 2)},
      cameraToWorld: {
        transform: Float32Array.of(
          1,
          0,
          0,
          origin,
          0,
          1,
          0,
          0,
          0,
          0,
          1,
          0,
          1,
          0,
          0,
          origin,
          0,
          1,
          0,
          0,
          0,
          0,
          1,
          0
        )
      }
    };
    const {harness, buffers} = declareTracks(device, fixture);
    try {
      await harness.run();
      await expectTrajectories(buffers, fixture);
      expect(await readFloats(buffers.xyz.buffer, BYTE_OFFSET)).toEqual([
        origin,
        0,
        2,
        Math.fround(origin + 1 / 128),
        0,
        2
      ]);
      expect((await readFloats(buffers.velocity.buffer, BYTE_OFFSET)).slice(3)).toEqual([
        0.25, 0, 0
      ]);
      expect(await readIntegers(buffers.velocityValidity.buffer, BYTE_OFFSET)).toEqual([0, 1]);
    } finally {
      harness.destroy();
    }
  }
});

it.each([
  {mode: 'default slot labels', labelEncoding: undefined, firstTimestamp: 5_000_000_000_000_000n},
  {mode: 'stable-ID labels', labelEncoding: 'object-id' as const, firstTimestamp: -1n}
])('preserves zero IDs and resolves a one-microsecond interval with $mode', async ({
  labelEncoding,
  firstTimestamp
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: ObjectTracks3DReferenceInput = {
    width: 2,
    height: 1,
    frameStamps: packTrackFixtureStamps([firstTimestamp, firstTimestamp + 1n], 0xffffffffn),
    objectIds: Uint32Array.of(0),
    labels: Uint32Array.of(0, GPU_BACKGROUND_LABEL, 0, GPU_BACKGROUND_LABEL),
    labelEncoding,
    geometry: {
      kind: 'point-map',
      pointMap: Float32Array.of(0, 0, 2, 99, 99, 99, 1, 0, 2, 99, 99, 99)
    }
  };
  const {harness, buffers} = declareTracks(device, fixture);
  try {
    await harness.run();
    await expectTrajectories(buffers, fixture);
    expect(await readIntegers(buffers.objectId.buffer, BYTE_OFFSET)).toEqual([0, 0]);
    expect(await readIntegers(buffers.pointCount.buffer, BYTE_OFFSET)).toEqual([1, 1]);
    const [speedX, speedY, speedZ] = (await readFloats(buffers.velocity.buffer, BYTE_OFFSET)).slice(
      3
    );
    expect(Math.abs(speedX - 1_000_000)).toBeLessThanOrEqual(1);
    expect([speedY, speedZ]).toEqual([0, 0]);
  } finally {
    harness.destroy();
  }
});

it.each([
  {mode: 'stable-ID labels', labelSlots: false},
  {mode: 'zero-based label slots', labelSlots: true}
])('lowers the named operation with $mode and publishes three-axis motion across a mask gap', async ({
  labelSlots
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeGapPointMapFixture();
  const output = {
    frameStamps: 'row-stamps',
    objectId: 'row-id',
    xyz: 'row-position',
    velocity: 'row-velocity',
    velocityValidity: 'row-velocity-valid',
    validity: 'row-observed',
    gap: 'row-gap',
    occlusion: 'row-occluded',
    pointCount: 'row-samples',
    status: {complete: 'tracks-complete'}
  };
  const operation = new GPUObjectTracks3DOperation({
    grid: {width: fixture.width, height: fixture.height},
    frameCount: fixture.frameStamps.length / GPU_FRAME_STAMP_LAYOUT.wordCount,
    objectCount: fixture.objectIds.length,
    objectIds: 'selected-ids',
    frameStamps: 'frame-stamps',
    geometry: {kind: 'point-map', pointMap: 'camera-positions'},
    labels: 'mask-labels',
    labelEncoding: labelSlots ? 'slot' : 'object-id',
    labelSlotObjectIds: labelSlots ? 'label-slot-ids' : undefined,
    inputComplete: 'source-complete',
    output
  });
  const {status, ...rowOutputs} = output;
  const rows = await runOperationGraph(device, {
    inputs: {
      'selected-ids': {format: 'uint32', values: fixture.objectIds},
      'frame-stamps': {format: 'uint32', values: fixture.frameStamps},
      'camera-positions': {format: 'float32x3', values: fixture.geometry.pointMap},
      'mask-labels': {
        format: 'uint32',
        values: labelSlots ? Uint32Array.of(0, GPU_BACKGROUND_LABEL, 0) : fixture.labels
      },
      ...(labelSlots
        ? {'label-slot-ids': {format: 'uint32' as const, values: Uint32Array.of(7, 7, 7)}}
        : {}),
      'source-complete': {format: 'uint32', values: Uint32Array.of(fixture.inputComplete)}
    },
    operations: [operation],
    outputs: [...Object.values(rowOutputs), status.complete]
  });
  expect(Array.from(rows[output.frameStamps])).toEqual(Array.from(fixture.frameStamps));
  expect(Array.from(rows[output.objectId])).toEqual([7, 7, 7]);
  expect(Array.from(rows[output.xyz])).toEqual([1, 2, 4, NaN, NaN, NaN, 3, -1, 5]);
  expect(Array.from(rows[output.velocity])).toEqual([NaN, NaN, NaN, NaN, NaN, NaN, 2, -3, 1]);
  expect(Array.from(rows[output.velocityValidity])).toEqual([0, 0, 1]);
  expect(Array.from(rows[output.validity])).toEqual([1, 0, 1]);
  expect(Array.from(rows[output.gap])).toEqual([0, 1, 0]);
  expect(Array.from(rows[output.occlusion])).toEqual([0, 0, 0]);
  expect(Array.from(rows[output.pointCount])).toEqual([1, 0, 1]);
  expect(Array.from(rows[status.complete])).toEqual([1]);
});

it('tracks stable IDs when objects exchange zero-based label slots', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSlottedLabelFixture();
  const {harness, buffers} = declareTracks(device, fixture);
  try {
    await harness.run();
    await expectTrajectories(buffers, fixture);
    expect(await readIntegers(buffers.objectId.buffer, BYTE_OFFSET)).toEqual([7, 7, 42, 42]);
    expect(await readIntegers(buffers.pointCount.buffer, BYTE_OFFSET)).toEqual([1, 1, 1, 1]);
    expect(await readFloats(buffers.xyz.buffer, BYTE_OFFSET)).toEqual([
      1, 3, 5, 3, 4, 6, 10, 2, 4, 13, 1, 8
    ]);
    expect(await readFloats(buffers.velocity.buffer, BYTE_OFFSET)).toEqual([
      NaN,
      NaN,
      NaN,
      1,
      0.5,
      0.5,
      NaN,
      NaN,
      NaN,
      1.5,
      -0.5,
      2
    ]);
  } finally {
    harness.destroy();
  }
});

it('excludes unmapped slots and out-of-range labels in slot mode', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    ...makeSlottedLabelFixture(),
    labels: Uint32Array.of(0, 1, 2, 0, 1, 7),
    labelSlotObjectIds: Uint32Array.of(42, 7, 7, 777)
  };
  const {harness, buffers} = declareTracks(device, fixture);
  try {
    await harness.run();
    await expectTrajectories(buffers, fixture);
    expect(await readIntegers(buffers.pointCount.buffer, BYTE_OFFSET)).toEqual([1, 1, 1, 0]);
  } finally {
    harness.destroy();
  }
});

it('differences all three pose translation components across a gap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    ...makeGapPointMapFixture(),
    cameraToWorld: {
      transform: Float32Array.of(
        1,
        0,
        0,
        11,
        0,
        1,
        0,
        -4,
        0,
        0,
        1,
        3,
        1,
        0,
        0,
        11,
        0,
        1,
        0,
        -4,
        0,
        0,
        1,
        3,
        1,
        0,
        0,
        12,
        0,
        1,
        0,
        -2,
        0,
        0,
        1,
        2
      )
    }
  };
  const {harness, buffers} = declareTracks(device, fixture);
  try {
    await harness.run();
    await expectTrajectories(buffers, fixture);
    expect((await readFloats(buffers.velocity.buffer, BYTE_OFFSET)).slice(6)).toEqual([3, -1, 0]);
    expect(await readIntegers(buffers.velocityValidity.buffer, BYTE_OFFSET)).toEqual([0, 0, 1]);
  } finally {
    harness.destroy();
  }
});

it('rounds the even median to the correct float32 word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: ObjectTracks3DReferenceInput = {
    width: 2,
    height: 1,
    frameStamps: packTrackFixtureStamps([0]),
    objectIds: Uint32Array.of(7),
    labels: Uint32Array.of(0, 0),
    geometry: {
      kind: 'point-map',
      pointMap: Float32Array.of(1 + 2 ** -23, 0, 2, 4 + 2 ** -21, 0, 2)
    }
  };
  const {harness, buffers} = declareTracks(device, fixture);
  try {
    await harness.run();
    expect(await readIntegers(buffers.xyz.buffer, BYTE_OFFSET)).toEqual([
      0x40200001, 0, 0x40000000
    ]);
  } finally {
    harness.destroy();
  }
});

it('excludes out-of-range depth calibration and accepts the minimum focal length', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: ObjectTracks3DReferenceInput = {
    width: 1,
    height: 1,
    frameStamps: packTrackFixtureStamps([0]),
    objectIds: Uint32Array.of(7),
    labels: Uint32Array.of(0),
    geometry: {
      kind: 'depth',
      depth: Float32Array.of(2 ** -120),
      intrinsics: Float32Array.of(2 ** -125, 1, -8, 0)
    },
    inputComplete: 1
  };
  const admitted: ObjectTracks3DReferenceInput = {
    ...fixture,
    geometry: {
      kind: 'depth',
      depth: Float32Array.of(2 ** -27),
      intrinsics: Float32Array.of(2 ** -32, 1, -8, 0)
    }
  };
  // This quotient fits in float32, so the case fails if the explicit lower bound is removed.
  const belowLimit: ObjectTracks3DReferenceInput = {
    ...fixture,
    geometry: {
      kind: 'depth',
      depth: Float32Array.of(2 ** -28),
      intrinsics: Float32Array.of(2 ** -33, 1, -8, 0)
    }
  };
  const outsidePrincipalLimit: ObjectTracks3DReferenceInput = {
    ...fixture,
    geometry: {
      kind: 'depth',
      depth: Float32Array.of(2 ** -24),
      intrinsics: Float32Array.of(1, 1, 2 ** 24 + 2, 0)
    }
  };
  const cases = [
    [fixture, NaN, 0],
    [belowLimit, NaN, 0],
    [outsidePrincipalLimit, NaN, 0],
    [admitted, 256, 1]
  ] as const;
  for (const [input, expectedX, expectedCount] of cases) {
    const {harness, buffers} = declareTracks(device, input);
    try {
      await harness.run();
      await expectTrajectories(buffers, input);
      expect((await readFloats(buffers.xyz.buffer, BYTE_OFFSET))[0]).toBe(expectedX);
      expect(await readIntegers(buffers.pointCount.buffer, BYTE_OFFSET)).toEqual([expectedCount]);
    } finally {
      harness.destroy();
    }
  }
});

it('keeps the even median and finite velocity in range for opposite float32 extremes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: ObjectTracks3DReferenceInput = {
    width: 2,
    height: 1,
    frameStamps: packTrackFixtureStamps([0, 4_000_000]),
    objectIds: Uint32Array.of(123),
    labels: Uint32Array.of(0, 0, 0, 0),
    geometry: {
      kind: 'point-map',
      pointMap: Float32Array.of(-3.2e38, 0, 2, -3e38, 0, 2, 3e38, 0, 2, 3.2e38, 0, 2)
    }
  };
  const {harness, buffers} = declareTracks(device, fixture);
  try {
    await harness.run();
    await expectTrajectories(buffers, fixture);
  } finally {
    harness.destroy();
  }
});

it('replays an absent pose-validity view with identity, zero rotation, and identity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const identity = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);
  const input: ObjectTracks3DReferenceInput = {
    width: 1,
    height: 1,
    frameStamps: packTrackFixtureStamps([0]),
    objectIds: Uint32Array.of(7),
    labels: Uint32Array.of(0),
    geometry: {kind: 'point-map', pointMap: Float32Array.of(1, 2, 3)},
    cameraToWorld: {transform: identity}
  };
  const {harness, buffers, poseBuffer} = declareTracks(device, input);
  try {
    for (const [transform, valid] of [
      [identity, 1],
      [new Float32Array(12), 0],
      [identity, 1]
    ] as const) {
      poseBuffer!.buffer.write(transform, BYTE_OFFSET);
      await harness.run();
      expect(await readFloats(buffers.xyz.buffer, BYTE_OFFSET)).toEqual(
        valid ? [1, 2, 3] : [NaN, NaN, NaN]
      );
      expect(await readIntegers(buffers.pointCount.buffer, BYTE_OFFSET)).toEqual([valid]);
      expect(await readIntegers(buffers.validity.buffer, BYTE_OFFSET)).toEqual([valid]);
      expect(await readIntegers(buffers.gap.buffer, BYTE_OFFSET)).toEqual([1 - valid]);
      expect(await readIntegers(buffers.complete.buffer, BYTE_OFFSET)).toEqual([1]);
    }
  } finally {
    harness.destroy();
  }
});

it('keeps a representable even world median and velocity when translation cancels the depth', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pose = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -1024];
  const input: ObjectTracks3DReferenceInput = {
    width: 2,
    height: 1,
    frameStamps: packTrackFixtureStamps([0, 1000]),
    objectIds: Uint32Array.of(7),
    labels: Uint32Array.of(0, 0, 0, 0),
    geometry: {
      kind: 'point-map',
      pointMap: Float32Array.of(-3, 4, 1024, 5, 2, 1024, -3, 4, 1024, 5, 2, 1024 + 2 ** -13)
    },
    cameraToWorld: {transform: Float32Array.of(...pose, ...pose)}
  };
  const {harness, buffers} = declareTracks(device, input);
  try {
    await harness.run();
    expect(await readFloats(buffers.xyz.buffer, BYTE_OFFSET)).toEqual([1, 3, 0, 1, 3, 2 ** -14]);
    const velocity = await readFloats(buffers.velocity.buffer, BYTE_OFFSET);
    expect(velocity.slice(0, 5)).toEqual([NaN, NaN, NaN, 0, 0]);
    // The displacement is exact. Four float32 rounding units cover time scaling and division.
    const expected = 2 ** -14 / 0.001;
    expect(Math.abs(velocity[5] - expected)).toBeLessThanOrEqual(4 * 2 ** -24 * expected);
    expect(await readIntegers(buffers.pointCount.buffer, BYTE_OFFSET)).toEqual([2, 2]);
    expect(await readIntegers(buffers.velocityValidity.buffer, BYTE_OFFSET)).toEqual([0, 1]);
  } finally {
    harness.destroy();
  }
});

it('connects edge-origin queries without moving a negative input into the top-left pixel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: ObjectTracks3DReferenceInput = {
    width: 1,
    height: 1,
    frameStamps: packTrackFixtureStamps([0]),
    objectIds: Uint32Array.of(7),
    geometry: {kind: 'point-map', pointMap: Float32Array.of(1, 2, 3)},
    pointTracks: {
      objectIds: Uint32Array.of(7),
      positions: Float32Array.of(0, 0.5),
      occlusion: Float32Array.of(-1),
      validity: Uint32Array.of(1)
    }
  };
  const {harness, buffers, querySource} = declareTracks(device, input, true);
  try {
    for (const [edge, valid] of [
      [-(2 ** -26), 0],
      [0, 1],
      [1, 0],
      [NaN, 0],
      [Infinity, 0],
      [0.75, 1]
    ]) {
      querySource!.buffer.write(Float32Array.of(edge, 0.5), BYTE_OFFSET);
      await harness.run();
      expect(await readIntegers(buffers.pointCount.buffer, BYTE_OFFSET)).toEqual([valid]);
      expect(await readIntegers(buffers.validity.buffer, BYTE_OFFSET)).toEqual([valid]);
      expect(await readIntegers(buffers.gap.buffer, BYTE_OFFSET)).toEqual([1 - valid]);
      expect(await readFloats(buffers.xyz.buffer, BYTE_OFFSET)).toEqual(
        valid ? [1, 2, 3] : [NaN, NaN, NaN]
      );
    }
  } finally {
    harness.destroy();
  }
});

it('replays seeded asymmetric trajectories with exact dyadic centroids and gap status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, expected} = makeSeededTrajectoryFixture();
  const {harness, buffers} = declareTracks(device, input);
  try {
    await harness.run();
    await expectTrajectories(buffers, input);
    // Signed permutation, translation and averaging of the small dyadic coordinates are exact.
    expect(await readFloats(buffers.xyz.buffer, BYTE_OFFSET)).toEqual(
      expected.flatMap(row => row.xyz)
    );
    expect(await readIntegers(buffers.pointCount.buffer, BYTE_OFFSET)).toEqual(
      expected.map(row => row.count)
    );
    const snapshot = () =>
      Promise.all(Object.values(buffers).map(output => readIntegers(output.buffer, BYTE_OFFSET)));
    const first = await snapshot();
    await harness.run();
    expect(await snapshot()).toEqual(first);
  } finally {
    harness.destroy();
  }
});

it('publishes seeded asymmetric pixel-centre pairs and never rounds a negative edge into bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeSpatialFixture(device);
  let seed = 0x07a3ef42;
  const next = (limit: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 16) % limit;
  };
  const edges = Float32Array.from(
    Array.from({length: 24}, () => [next(49) / 8, (next(33) + 5) / 16])
      .flat()
      .concat([0, -(2 ** -26), NaN, Infinity])
  );
  const positions = harness.view('float32', edges, BYTE_OFFSET);
  const centers = harness.view('float32', new Float32Array(edges.length).fill(-99), BYTE_OFFSET);
  try {
    harness.graph.add(
      new GPUPointTrackPixelCentres({
        positions: positions.view,
        output: centers.view
      })
    );
    await harness.run();
    const result = await readFloats(centers.buffer, BYTE_OFFSET);
    // The seeded dyadic values survive subtraction by a dyadic 0.5 without rounding.
    expect(result.slice(0, 49)).toEqual(
      Array.from(edges.slice(0, 49), coordinate => coordinate - 0.5)
    );
    expect(result[49]).toBe(-0.5 - 2 ** -24);
    expect(result.slice(50)).toEqual([NaN, Infinity]);
    const bits = await readIntegers(centers.buffer, BYTE_OFFSET);
    await harness.run();
    expect(await readIntegers(centers.buffer, BYTE_OFFSET)).toEqual(bits);
  } finally {
    harness.destroy();
  }
});

it('lowers the named depth operation against 24 closed-form asymmetric pinhole cases', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const count = 24;
  const depth = new Float32Array(count * 2);
  const labels = new Uint32Array(count * 2).fill(GPU_BACKGROUND_LABEL);
  const intrinsics = new Float32Array(count * 4);
  const xyz: number[] = [];
  const valid: number[] = [];
  for (let frame = 0; frame < count; frame++) {
    const column = frame % 2;
    const axial = 2 + ((frame * 11) % 25) / 4;
    const principalX = ((frame * 7) % 19) / 8;
    const principalY = -1 - ((frame * 13) % 15) / 8;
    const pixel = frame * 2 + column;
    const validDepth = frame % 6 > 2;
    depth[pixel] = validDepth ? axial : [NaN, Infinity, -1][frame % 6];
    labels[pixel] = 0;
    intrinsics.set([4, 2, principalX, principalY], frame * 4);
    xyz.push(
      ...(validDepth
        ? [(axial * (column - principalX)) / 4, (-axial * principalY) / 2, axial]
        : [NaN, NaN, NaN])
    );
    valid.push(Number(validDepth));
  }
  const stamps = packTrackFixtureStamps(Array.from({length: count}, (_, frame) => frame * 125_000));
  const output = {
    frameStamps: 'row-stamps',
    objectId: 'row-id',
    xyz: 'median',
    velocity: 'velocity',
    velocityValidity: 'velocity-valid',
    validity: 'valid',
    gap: 'gap',
    occlusion: 'occlusion',
    pointCount: 'counts',
    status: {complete: 'complete'}
  };
  const operation = new GPUObjectTracks3DOperation({
    grid: {width: 2, height: 1},
    frameCount: count,
    objectCount: 1,
    objectIds: 'ids',
    frameStamps: 'stamps',
    labels: 'labels',
    geometry: {kind: 'depth', depth: 'depth', intrinsics: 'intrinsics'},
    output
  });
  const {status, ...columns} = output;
  const rows = await runOperationGraph(device, {
    inputs: {
      ids: {format: 'uint32', values: Uint32Array.of(7)},
      stamps: {format: 'uint32', values: stamps},
      labels: {format: 'uint32', values: labels},
      depth: {format: 'float32', values: depth},
      intrinsics: {format: 'float32x4', values: intrinsics}
    },
    operations: [operation],
    outputs: [...Object.values(columns), status.complete]
  });
  // Both focal lengths are powers of two, and the small dyadic products are exact.
  expect(Array.from(rows[output.xyz])).toEqual(xyz);
  expect(Array.from(rows[output.pointCount])).toEqual(valid);
  expect(Array.from(rows[output.validity])).toEqual(valid);
  expect(Array.from(rows[output.gap])).toEqual(valid.map(value => 1 - value));
  expect(Array.from(rows[output.objectId])).toEqual(Array(count).fill(7));
  expect(Array.from(rows[output.frameStamps])).toEqual(Array.from(stamps));
  expect(Array.from(rows[output.occlusion])).toEqual(Array(count).fill(0));
  expect(Array.from(rows[status.complete])).toEqual([1]);
  const velocity = Array.from(rows[output.velocity]);
  const velocityValid = Array.from(rows[output.velocityValidity]);
  let previous = -1;
  for (let frame = 0; frame < count; frame++) {
    const actual = velocity.slice(frame * 3, frame * 3 + 3);
    if (!valid[frame] || previous < 0) {
      expect(velocityValid[frame]).toBe(0);
      expect(actual).toEqual([NaN, NaN, NaN]);
    } else {
      expect(velocityValid[frame]).toBe(1);
      for (let axis = 0; axis < 3; axis++) {
        const reference =
          (xyz[3 * frame + axis] - xyz[3 * previous + axis]) / ((frame - previous) / 8);
        // Displacements are exact. Four rounding units cover converting/scaling time and division.
        expect(Math.abs(actual[axis] - reference)).toBeLessThanOrEqual(
          4 * 2 ** -24 * Math.abs(reference)
        );
      }
    }
    if (valid[frame]) previous = frame;
  }
});

it('recovers exact velocity when a moving translation cancels a large local midpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const previous = 2 ** -15;
  const current = 2 ** -14;
  const input: ObjectTracks3DReferenceInput = {
    width: 2,
    height: 1,
    frameStamps: packTrackFixtureStamps([0, 1_000_000]),
    objectIds: Uint32Array.of(7),
    labels: Uint32Array.of(0, 0, 0, 0),
    geometry: {
      kind: 'point-map',
      pointMap: Float32Array.of(previous, 0, 4, previous, 0, 4, 1024, 0, 4, 1024 + 2 ** -13, 0, 4)
    },
    cameraToWorld: {
      transform: Float32Array.of(
        1,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
        0,
        1,
        0,
        0,
        -1024,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
        0
      )
    }
  };
  const {harness, buffers} = declareTracks(device, input);
  try {
    await harness.run();
    expect(await readFloats(buffers.xyz.buffer, BYTE_OFFSET)).toEqual([
      previous,
      0,
      4,
      current,
      0,
      4
    ]);
    expect(await readFloats(buffers.velocity.buffer, BYTE_OFFSET)).toEqual([
      NaN,
      NaN,
      NaN,
      current - previous,
      0,
      0
    ]);
    expect(await readIntegers(buffers.velocityValidity.buffer, BYTE_OFFSET)).toEqual([0, 1]);
  } finally {
    harness.destroy();
  }
});

it('preserves the committed velocity words for even medians at the same pose', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const clips = [
    [0.1, 0.1, 0.2, 1],
    [0.1, 0.3, 0.1, 0.8],
    [0.3, 0.6, 0.7, 1.2],
    [0.1, 0.1, 0.1, 0.2]
  ];
  const timestamps = clips.flatMap((_, index) => [
    index * 2_000_000,
    index * 2_000_000 + 1_000_000
  ]);
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  const input: ObjectTracks3DReferenceInput = {
    width: 2,
    height: 1,
    frameStamps: packTrackFixtureStamps(timestamps),
    objectIds: Uint32Array.of(7),
    labels: new Uint32Array(timestamps.length * 2),
    geometry: {
      kind: 'point-map',
      pointMap: Float32Array.from(clips.flatMap(clip => clip.flatMap(x => [x, 0, 4])))
    },
    cameraToWorld: {transform: Float32Array.from(timestamps.flatMap(() => identity))}
  };
  const {harness, buffers} = declareTracks(device, input);
  try {
    await harness.run();
    const rates = await readFloats(buffers.velocity.buffer, BYTE_OFFSET);
    const validity = await readIntegers(buffers.velocityValidity.buffer, BYTE_OFFSET);
    for (const [index, expected] of [0.5, 0.25, 0.5, 0.05000000447034836].entries()) {
      const targetFrame = 2 * index + 1;
      expect(rates[targetFrame * 3]).toBe(expected);
      expect(validity[targetFrame]).toBe(1);
    }
  } finally {
    harness.destroy();
  }
});
