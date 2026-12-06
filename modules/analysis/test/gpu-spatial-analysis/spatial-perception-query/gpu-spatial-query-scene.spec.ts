// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUVectorFormat} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {
  GPU_BACKGROUND_LABEL,
  packGPUFrameStamp
} from '../../../src/analysis-core/contracts/camera-geometry';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/index';
import {GPU_OBJECT_RELATION_FLAGS as RELATION} from '../../../src/pointcloud-analysis/object-relations/index';
import {GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS as CROSS_VIEW} from '../../../src/raster-analysis/cross-view-point-query/index';
import {createGPUQueryScene} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-spatial-query-scene';
import type {GPUQueryView} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-scene-ports';
import {
  readMolmoGrounding,
  type MolmoBox3D
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/molmo-grounding';
import type {SpatialQueryEndpoint} from '../../../src/gpu-spatial-analysis/spatial-perception-query/spatial-perception-tools';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUPointAttributeSample} from '../../../src/raster-analysis/point-attribute-sample/index';
import {createInputBuffer} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

const MEDIA_A = {kind: 'image', width: 2, height: 2, mediaIndex: 0} as const;
const MEDIA_B = {kind: 'image', width: 100, height: 50, mediaIndex: 1} as const;
const TEXT_VIDEO = {
  kind: 'video',
  width: 100,
  height: 50,
  mediaIndex: 2,
  timestampMicroseconds: 1_250_000
} as const;
const LATE_FRAME_INDEX = (1n << 53n) + 1n;

function fixtureBox(
  x: number,
  classId: number,
  slot: number,
  up: readonly [number, number, number] = [0, -1, 0],
  size: readonly [number, number, number] = [2, 2, 2]
): Uint32Array {
  // Axis-aligned 2 m boxes at z=3. The two centers are separated by 3 m on X,
  // so the solids' gap is 3 - 1 - 1 = 1 m. The fixture relation table stores this producer result.
  const box = new Uint32Array(BOX.strideWords);
  const geometry = new Float32Array(box.buffer);
  geometry.set([x, 0, 3], BOX.center);
  geometry.set(size, BOX.size);
  geometry.set(up, BOX.up);
  geometry[BOX.confidence] = 0.75;
  box[BOX.supportPixelCount] = 3;
  box[BOX.status] = GPU_OBJECT_BOX_STATUS.ok;
  box[BOX.classId] = classId;
  box[BOX.objectId] = slot;
  return box;
}

function createSceneFixture(device: Device) {
  const buffers: Buffer[] = [];
  const input = (...values: number[]) => {
    const buffer = createInputBuffer(device, Uint32Array.from(values));
    buffers.push(buffer);
    return buffer;
  };
  const floats = (...values: number[]) => {
    const buffer = createInputBuffer(device, Float32Array.from(values));
    buffers.push(buffer);
    return buffer;
  };
  const boxes = input(...fixtureBox(0, 9, 0), ...fixtureBox(3, 3, 1), ...fixtureBox(6, 9, 2));
  const identities = input(5, 0, 27, 1, 55, 2);
  const relationFlags = input(
    0,
    RELATION.valid | RELATION.left,
    0,
    RELATION.valid | RELATION.right | RELATION.nearestOfClass | RELATION.visible,
    0,
    0,
    0,
    0,
    0
  );
  const relationDistances = floats(NaN, 1, NaN, 1, NaN, NaN, NaN, NaN, NaN);
  const complete = input(1);
  const approximation = input(0);
  const sceneRequired = input(3);
  const relationComplete = input(1);
  const invalidRelationBoxes = input(0);
  const zero = input(0);
  const single = input(1);
  const labelRaster = input(GPU_BACKGROUND_LABEL, 1, GPU_BACKGROUND_LABEL, 1);

  // Packed XYZ in the distance frame. Row 2 at (0,1) differs from row 0 by (3,4,12).
  // Observing-camera Z is 2 m lower than the metric Z. Row 3 is invalid.
  const samplePositions = floats(1, 2, 3, 99, 99, 99, 4, 6, 15, 4, 6, 15);
  const sampleDepth = floats(1, 97, 13, NaN);
  const sampleNormals = floats(0, 0, -1, 1, 0, 0, 0, -1, 0, 0, -1, 0);
  const sampleValidity = input(1, 1, 1, 0);
  const sampleComplete = input(1);

  // Detector row 0 points to box row 1, whose persistent ID is 27, whose mask label is 1.
  const textCapacity = 300;
  const textPixels = floats(29.5, 39.5, 0, 0, ...new Array<number>((textCapacity - 1) * 4).fill(0));
  const textConfidence = floats(0.875, ...new Array<number>(textCapacity - 1).fill(0.25));
  const instance = input(0, ...new Array<number>(textCapacity - 1).fill(1));
  const detectorRows = input(1, 0);
  const textRequired = input(1);
  const textOverflow = input(0);

  const crossPixels = floats(29.5, 39.5);
  const crossLine = floats(0, 1, -39.5);
  const crossCode = input(CROSS_VIEW.unavailable);
  const crossComplete = input(1);
  const trackIds = input(5, 5, 27, 27);
  const trackStamps = input(
    ...packGPUFrameStamp({frameIndex: 0, timestampMicroseconds: 0}),
    ...packGPUFrameStamp({frameIndex: LATE_FRAME_INDEX, timestampMicroseconds: 500_000})
  );
  const trackPositions = floats(0, 0, 3, 0, 0, 3, 3, 0, 3, NaN, NaN, NaN);
  const velocity = floats(0, 0, 0, 0, 0, 0, 1, 0, 0, NaN, NaN, NaN);
  const trackValidity = input(1, 1, 1, 0);
  const trackOcclusion = input(0, 0, 0, 1);
  const trackPixels = floats(10, 10, 10, 10, 29.5, 39.5, NaN, NaN);
  let identityProjection = false;
  let classNames = new Map([
    [9, 'table'],
    [3, 'chair']
  ]);
  let boxTimestampMicroseconds: number | undefined;
  let certifyRelations = true;

  const query = createGPUQueryScene({
    device,
    bindScene(graph) {
      const view = <Format extends GPUVectorFormat>(id: string, buffer: Buffer, format: Format) =>
        importGraphBuffer(graph, id, buffer, format);
      const status = {complete: view('complete', complete, 'uint32')};
      const pointGrid = {
        positions: view('positions', samplePositions, 'float32x3'),
        depth: view('depth', sampleDepth, 'float32'),
        normals: view('normals', sampleNormals, 'float32x3'),
        validity: view('sample-validity', sampleValidity, 'uint32'),
        status: {complete: view('sample-complete', sampleComplete, 'uint32')}
      };
      const labelMedia =
        boxTimestampMicroseconds === undefined
          ? MEDIA_A
          : {
              kind: 'video' as const,
              width: 2,
              height: 2,
              mediaIndex: 3,
              timestampMicroseconds: boxTimestampMicroseconds
            };
      const views = new Map<string, GPUQueryView>([
        ['a', {media: labelMedia, metricFrame: 'camera-a', pointGrid}],
        ['b', {media: MEDIA_B, metricFrame: 'camera-b'}]
      ]);
      return {
        objects: {
          boxes: view('boxes', boxes, 'uint32'),
          identities: view('identities', identities, 'uint32x2'),
          metricFrame: 'camera-a',
          status: {
            ...status,
            approximation: view('box-approximation', approximation, 'uint32'),
            requiredCount: view('scene-required-count', sceneRequired, 'uint32')
          },
          classNames,
          camera:
            boxTimestampMicroseconds === undefined
              ? {media: MEDIA_A, intrinsics: [1, 1, 0.5, 0.5]}
              : {
                  media: {
                    kind: 'video',
                    width: 1600,
                    height: 1000,
                    mediaIndex: 2,
                    frameIndex: boxTimestampMicroseconds / 500_000,
                    timestampMicroseconds: boxTimestampMicroseconds
                  },
                  intrinsics: [1, 1, 799.5, 499.5]
                },
          labels: {
            pixels: view('labels', labelRaster, 'uint32'),
            media: labelMedia
          }
        },
        relations: {
          flags: view('relations', relationFlags, 'uint32'),
          distance: view('separations', relationDistances, 'float32'),
          status: {
            complete: certifyRelations
              ? view('relation-complete', relationComplete, 'uint32')
              : undefined,
            invalidCount: view('invalid-boxes', invalidRelationBoxes, 'uint32'),
            unresolvedCount: view('unresolved', zero, 'uint32')
          }
        },
        views,
        textPointing(text) {
          expect(text).toBe('chair');
          return {
            points: view('text-pixels', textPixels, 'float32x4'),
            confidence: view('confidence', textConfidence, 'float32'),
            instance: view('detector-instance', instance, 'uint32'),
            detectorObjectRows: view('detector-rows', detectorRows, 'uint32'),
            media: TEXT_VIDEO,
            status: {
              ...status,
              count: view('text-count', single, 'uint32'),
              requiredCount: view('text-required', textRequired, 'uint32'),
              overflow: view('text-overflow', textOverflow, 'uint32')
            }
          };
        },
        projectPoint(viewA, viewB, queryPixels) {
          if (!identityProjection) expect([viewA, viewB]).toEqual(['a', 'b']);
          return {
            pixels: identityProjection
              ? queryPixels
              : view('view-b-pixels', crossPixels, 'float32x2'),
            rowStatus: view('projection-status', crossCode, 'uint32'),
            epipolarLines: view('epipolar-line', crossLine, 'float32x3'),
            status: {complete: view('projection-complete', crossComplete, 'uint32')}
          };
        },
        tracks: {
          frame: 'scene',
          frameCount: 2,
          status,
          objectId: view('track-object-ids', trackIds, 'uint32'),
          frameStamps: view('track-frame-stamps', trackStamps, 'uint32x4'),
          xyz: view('track-positions', trackPositions, 'float32x3'),
          velocity: view('track-velocity', velocity, 'float32x3'),
          validity: view('track-validity', trackValidity, 'uint32'),
          velocityValidity: view('velocity-validity', trackValidity, 'uint32'),
          occlusion: view('track-occlusion', trackOcclusion, 'uint32'),
          projection: {
            pixels: view('track-pixels', trackPixels, 'float32x2'),
            media: {kind: 'video', width: 100, height: 50, mediaIndex: 2}
          }
        }
      };
    }
  });
  return {
    query,
    omitRelationCertificate() {
      certifyRelations = false;
    },
    failUnrelatedBox() {
      certifyRelations = true;
      const failedBox = fixtureBox(6, 9, 2);
      failedBox[BOX.status] = GPU_OBJECT_BOX_STATUS.tooFewPoints;
      boxes.write(failedBox, 2 * failedBox.byteLength);
      relationComplete.write(Uint32Array.of(0));
      invalidRelationBoxes.write(Uint32Array.of(1));
    },
    markObjectEndpointLoss() {
      complete.write(Uint32Array.of(0));
      approximation.write(Uint32Array.of(1));
    },
    markSamplerLoss() {
      sampleComplete.write(Uint32Array.of(0));
    },
    projectIdenticalViews() {
      identityProjection = true;
      crossCode.write(Uint32Array.of(CROSS_VIEW.visible));
    },
    useVideoBoxFrame(timestampMicroseconds: number) {
      boxTimestampMicroseconds = timestampMicroseconds;
      labelRaster.write(
        Uint32Array.of(GPU_BACKGROUND_LABEL, 1, GPU_BACKGROUND_LABEL, GPU_BACKGROUND_LABEL)
      );
      const box = fixtureBox(3, 3, 1, [0.9, -0.4, 0], [4, 2, 1]);
      box[BOX.flags] = GPU_OBJECT_BOX_FLAGS.approximation;
      boxes.write(box, box.byteLength);
    },
    useDuplicateClassNames(order: readonly number[]) {
      classNames = new Map(order.map(classId => [classId, 'chair']));
    },
    useHorizontalBaseline() {
      samplePositions.write(Float32Array.of(4, 2, 3), 3 * Float32Array.BYTES_PER_ELEMENT);
    },
    useMalformedOrientation(yaw: number, up: readonly [number, number, number]) {
      const box = fixtureBox(3, 3, 1, up, [1, 2, 3]);
      new Float32Array(box.buffer)[BOX.yaw] = yaw;
      boxes.write(box, box.byteLength);
    },
    markTextOverflow() {
      textRequired.write(Uint32Array.of(2));
      textOverflow.write(Uint32Array.of(1));
    },
    rejectCalibration() {
      crossCode.write(Uint32Array.of(CROSS_VIEW.invalidInput));
      crossComplete.write(Uint32Array.of(0));
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

const object = (objectId: number): SpatialQueryEndpoint => ({kind: 'object', objectId});
const point = (x: number, y: number): SpatialQueryEndpoint => ({
  kind: 'point',
  point: {x, y, view: 'a'}
});

it('gathers ordered relations and measures valid self, missing self and packed 3D point rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSceneFixture(device);
  const {query} = fixture;
  try {
    const relation = await query.dispatch({name: 'relate', arguments: {a: 27, b: 5}});
    expect(relation).toMatchObject({
      value: {distanceMeters: 1, relations: ['right', 'nearest-of-class', 'visible']},
      status: {complete: 1, unresolvedCount: 0}
    });
    const self = {
      name: 'measure',
      arguments: {a: object(27), b: object(27)}
    } as const;
    expect(await query.dispatch(self)).toMatchObject({
      value: {distanceMeters: 0},
      status: {complete: 1}
    });
    for (const [yaw, up] of [
      [NaN, [0, -1, 0]],
      [0, [0, 0, 0]],
      [0, [0.5, 0, 0]],
      [2, [0, -1, 0]],
      [Math.fround(Math.PI / 2), [0, -1, 0]]
    ] as const) {
      fixture.useMalformedOrientation(yaw, up);
      expect(await query.dispatch(self)).toMatchObject({
        value: {distanceMeters: null},
        status: {complete: 0}
      });
    }
    fixture.useMalformedOrientation(Math.fround(Math.PI / 2) - 2 ** -23, [0, -1, 0]);
    expect(await query.dispatch(self)).toMatchObject({
      value: {distanceMeters: 0},
      status: {complete: 1}
    });
    fixture.useMalformedOrientation(0, [0, -1, 0]);
    fixture.omitRelationCertificate();
    const uncertified = await query.dispatch({name: 'relate', arguments: {a: 27, b: 5}});
    expect(uncertified.value).toEqual({distanceMeters: 1, relations: ['right']});
    expect(uncertified.status.complete).toBeUndefined();
    fixture.failUnrelatedBox();
    expect(await query.dispatch({name: 'relate', arguments: {a: 27, b: 5}})).toMatchObject({
      value: {distanceMeters: 1, relations: ['right']},
      status: {complete: 0, invalidCount: 1}
    });
    const measure = async (a: SpatialQueryEndpoint, b: SpatialQueryEndpoint) =>
      (await query.dispatch({name: 'measure', arguments: {a, b}})).value;
    expect(await measure(object(5), object(27))).toMatchObject({
      kind: 'box-to-box',
      distanceMeters: 1
    });
    expect(await measure(object(27), object(27))).toMatchObject({
      kind: 'box-to-box',
      distanceMeters: 0
    });
    expect(await measure(object(900), object(900))).toMatchObject({
      kind: 'box-to-box',
      distanceMeters: null
    });
    const measured = await measure(point(0, 0), point(0, 1));
    expect(measured.distanceMeters).toBeCloseTo(13, 5);
    expect(measured.depthPoints?.map(sample => sample.depth)).toEqual([1, 13]);
    expect((await measure(point(0, 0), point(0.25, 0.75))).distanceMeters).toBeCloseTo(13, 5);
    expect(measured.normalPoints?.[1]).toMatchObject({nx: 0, ny: -1, nz: 0});
    fixture.useHorizontalBaseline();
    const justBelow = await measure(point(0, 0), point(0.5 - 2 ** -27, 0));
    expect(justBelow.distanceMeters).toBe(0);
    expect(justBelow.depthPoints?.[1].x).toBe(0.5 - 2 ** -27);
    const onBoundary = await measure(point(0, 0), point(0.5, 0));
    // A single nonzero component gives an exact norm of three metres.
    expect(onBoundary.distanceMeters).toBe(3);
    expect(onBoundary.depthPoints?.map(sample => sample.depth)).toEqual([1, 97]);
    expect((await measure(point(0, 1), point(0, 1))).distanceMeters).toBe(0);
    expect((await measure(point(0, 1), point(1, 1))).distanceMeters).toBeNull();
    expect(await measure(object(5), point(0, 0))).toMatchObject({kind: 'center-to-point'});
    expect((await measure(object(5), point(0, 0))).distanceMeters).toBeCloseTo(Math.sqrt(5), 5);
    fixture.markObjectEndpointLoss();
    const mixed = await query.dispatch({
      name: 'measure',
      arguments: {a: object(5), b: point(0, 0)}
    });
    expect(mixed.value.distanceMeters).toBeCloseTo(Math.sqrt(5), 5);
    expect(mixed.status).toMatchObject({complete: 0, approximation: 1});
    const missingCall = {
      name: 'measure',
      arguments: {a: point(0, 1), b: point(1, 1)}
    } as const;
    const ordinaryMissing = await query.dispatch(missingCall);
    expect(ordinaryMissing).toMatchObject({value: {distanceMeters: null}, status: {complete: 1}});
    fixture.markSamplerLoss();
    const missing = await query.dispatch(missingCall);
    expect(missing).toMatchObject({value: {distanceMeters: null}, status: {complete: 0}});
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('preserves projected coordinates for missing B depth and suppresses invalid calibration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSceneFixture(device);
  const call = {
    name: 'locateInView',
    arguments: {point: {x: 0, y: 1, view: 'a'}, viewB: 'b'}
  } as const;
  try {
    const doc = readMolmoGrounding(await fixture.query.dispatchGrounding(call));
    expect(doc.text).toContain('Correspondence: no-depth.');
    expect(doc.multi_modal).toMatchObject([
      {type: 'points', coordinates: [{mm_ix: 1, x: 30, y: 40, x_norm: 0.3, y_norm: 0.8}]}
    ]);
    const located = await fixture.query.dispatch(call);
    expect(located.value.point).toMatchObject({x: 29.5, y: 39.5, pixelOrigin: 'center'});
    expect(located.value.epipolarLine).toEqual([0, 1, -39.5]);
    fixture.projectIdenticalViews();
    const identityCall = {
      name: 'locateInView',
      arguments: {point: {x: 0, y: 0, view: 'a'}, viewB: 'b'}
    } as const;
    const identity = await fixture.query.dispatch(identityCall);
    expect(identity.value.point).toMatchObject({x: 0, y: 0});
    if (!identity.value.point) throw new Error('Identity fixture must project the first pixel');
    const {x, y} = identity.value.point;
    const roundTrip = await fixture.query.dispatch({
      name: 'locateInView',
      arguments: {point: {x, y, view: 'b'}, viewB: 'a'}
    });
    expect(roundTrip.value.point).toMatchObject({x: 0, y: 0});
    const identityExport = readMolmoGrounding(await fixture.query.dispatchGrounding(identityCall));
    expect(identityExport.multi_modal).toMatchObject([
      {type: 'points', coordinates: [{mm_ix: 1, x: 0.5, y: 0.5, x_norm: 0.005, y_norm: 0.01}]}
    ]);
    fixture.rejectCalibration();
    expect(await fixture.query.dispatch(call)).toMatchObject({
      value: {visibility: 'invalid', point: null, epipolarLine: undefined},
      status: {complete: 0}
    });
    const invalid = readMolmoGrounding(await fixture.query.dispatchGrounding(call));
    expect(invalid.text).toContain('Correspondence: invalid.');
    expect(invalid.multi_modal).toEqual([]);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('uses persistent identities across class and text selection, COCO masks and trajectory lookup', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSceneFixture(device);
  const {query} = fixture;
  try {
    expect((await query.dispatch({name: 'count', arguments: {class: 'chair'}})).value).toBe(1);
    expect((await query.dispatch({name: 'count', arguments: {class: 'missing'}})).value).toBe(0);
    const scene = await query.dispatch({name: 'describeScene', arguments: {}});
    expect(scene.value.objects.map(entry => entry.objectId)).toEqual([5, 27, 55]);
    expect(scene.status.requiredCount).toBe(3);
    const count = readMolmoGrounding(
      await query.dispatchGrounding({name: 'count', arguments: {class: 'chair'}})
    );
    expect(count.text).toBe('Object count: 1.');
    expect(count.spatial_query_status?.answer.requiredCount).toBeUndefined();
    const select = readMolmoGrounding(
      await query.dispatchGrounding({name: 'findObjects', arguments: {class: 'chair'}})
    );
    expect(select.text).not.toContain('Result incomplete.');
    expect(select.spatial_query_status?.answer.requiredCount).toBeUndefined();
    const textCall = {name: 'findObjects', arguments: {text: 'chair'}} as const;
    const pointed = await query.dispatch(textCall);
    expect(pointed.value.objects).toMatchObject([
      {objectId: 27, className: 'chair', confidence: 0.875}
    ]);
    const document = readMolmoGrounding(
      await query.dispatchGrounding(textCall, {includeMasks: true})
    );
    expect(document.multi_modal).toMatchObject([
      {
        type: 'video_points',
        coordinates: [{mm_ix: 2, object_id: 27, x_norm: 0.3, y_norm: 0.8, time: 1.25}]
      },
      {
        type: 'bounding_boxes_3d',
        coordinates: [{object_id: 27, center: [3, 0, 3], center_2d: [2, 1]}]
      },
      {type: 'segmentation', mm_ids: [0], masks: [{size: [2, 2], counts: '22'}]}
    ]);
    expect(document.text).not.toContain('Result incomplete.');
    expect(document.spatial_query_status?.answer.requiredCount).toBe(1);
    fixture.markTextOverflow();
    const incompleteText = readMolmoGrounding(await query.dispatchGrounding(textCall));
    expect(incompleteText.text).toContain('Result incomplete.');
    expect(incompleteText.spatial_query_status?.answer).toMatchObject({
      requiredCount: 2,
      overflow: 1
    });
    const track = await query.dispatch({
      name: 'track',
      arguments: {object: pointed.value.objects[0].objectId}
    });
    expect(track.value.samples).toMatchObject([
      {
        position: [3, 0, 3],
        velocity: [1, 0, 0],
        frameIndex: 0,
        timestampMicroseconds: 0,
        visibility: 'observed'
      },
      {
        position: null,
        velocity: null,
        frameIndex: LATE_FRAME_INDEX,
        timestampMicroseconds: 500_000,
        visibility: 'occluded'
      }
    ]);
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('publishes edge-origin box centers and preserves both timestamps from the same video', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSceneFixture(device);
  try {
    const timestamps = [0, 500_000];
    const boxes: MolmoBox3D[] = [];
    const frameGroundings = [];
    for (const timestampMicroseconds of timestamps) {
      fixture.useVideoBoxFrame(timestampMicroseconds);
      const native = await fixture.query.dispatch({
        name: 'findObjects',
        arguments: {class: 'chair'}
      });
      expect(native.value.objects[0]).toMatchObject({
        geometryFlags: GPU_OBJECT_BOX_FLAGS.approximation,
        box: {
          center_2d: [800.5, 499.5],
          frameIndex: timestampMicroseconds / 500_000,
          timestampMicroseconds
        }
      });
      expect(native.status.approximation).toBe(1);
      const document = readMolmoGrounding(
        await fixture.query.dispatchGrounding(
          {
            name: 'findObjects',
            arguments: {class: 'chair'}
          },
          {includeMasks: true}
        )
      );
      const element = document.multi_modal[0];
      const measurement = readMolmoGrounding(
        await fixture.query.dispatchGrounding({
          name: 'measure',
          arguments: {a: point(0, 0), b: point(0, 1)}
        })
      );
      frameGroundings.push({
        mask: document.multi_modal[1],
        measurement: measurement.multi_modal
      });
      if (element?.type !== 'bounding_boxes_3d') throw new Error('Fixture must export a 3D box');
      boxes.push(element.coordinates[0]);
    }
    expect(boxes.map(({time}) => time)).toEqual([0, 0.5]);
    for (const [frameIndex, {mask, measurement}] of frameGroundings.entries()) {
      const time = frameIndex / 2;
      expect(mask).toMatchObject({
        type: 'segmentation',
        mm_ids: [3],
        times: [time],
        masks: [{size: [2, 2], counts: '211'}]
      });
      expect(measurement).toMatchObject([
        {
          type: 'points_3d',
          coordinates: [
            {mm_ix: 3, depth: 1, time},
            {mm_ix: 3, depth: 13, time}
          ]
        },
        {
          type: 'points_normal',
          coordinates: [
            {mm_ix: 3, nx: 0, ny: 0, nz: -1, time},
            {mm_ix: 3, nx: 0, ny: -1, nz: 0, time}
          ]
        }
      ]);
    }
    for (const box of boxes) {
      // The optical-axis origin is (800,500) on the wire. X/Z = 1 adds one pixel.
      expect(box).toMatchObject({mm_ix: 2, object_id: 27, center_2d: [801, 500], size: [4, 2, 1]});
      // The stored X equals the v1 cutoff, and its normalized X exceeds it.
      // Seeding from camera X projects onto [0.4,0.9,0]. Seeding from Z would
      // instead make the heading column [0,0,1] and rotate the longer extent.
      expect(box.rotation[0][0]).toBeCloseTo(0.4 / Math.sqrt(0.97), 5);
      expect(box.rotation[1][0]).toBeCloseTo(0.9 / Math.sqrt(0.97), 5);
      expect(box.rotation[2][0]).toBeCloseTo(0, 6);
    }
  } finally {
    fixture.destroy();
  }
}, 30_000);

it('rejects a duplicate class catalog consistently before GPU selection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createSceneFixture(device);
  try {
    for (const order of [
      [3, 9],
      [9, 3]
    ]) {
      fixture.useDuplicateClassNames(order);
      for (const name of ['count', 'findObjects'] as const) {
        await expect(fixture.query.dispatch({name, arguments: {class: 'chair'}})).rejects.toThrow(
          /spatial-perception-query objects\.classNames.*unique.*chair/
        );
      }
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  'pointGrid',
  'samplePoints'
] as const)('measures the half-open pixel footprint through %s', async binding => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = createInputBuffer(device, Float32Array.of(0, 0, 2));
  const depth = createInputBuffer(device, Float32Array.of(2));
  const normals = createInputBuffer(device, Float32Array.of(0, 0, -1));
  const validity = createInputBuffer(device, Uint32Array.of(1));
  const grid = {width: 1, height: 1};
  try {
    const scene = createGPUQueryScene({
      device,
      bindScene(graph) {
        const pointGrid = {
          positions: importGraphBuffer(graph, 'positions', positions, 'float32x3'),
          depth: importGraphBuffer(graph, 'depth', depth, 'float32'),
          normals: importGraphBuffer(graph, 'normals', normals, 'float32x3'),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32')
        };
        const view: GPUQueryView = {
          media: {...grid, kind: 'image', mediaIndex: 0},
          metricFrame: 'camera metres',
          ...(binding === 'pointGrid'
            ? {pointGrid}
            : {
                samplePoints(points) {
                  const output = {
                    positions: createTransientView(
                      graph,
                      `${points.buffer.id}-position`,
                      'float32x3',
                      1
                    ),
                    depth: createTransientView(graph, `${points.buffer.id}-depth`, 'float32', 1),
                    normals: createTransientView(
                      graph,
                      `${points.buffer.id}-normal`,
                      'float32x3',
                      1
                    ),
                    validity: createTransientView(
                      graph,
                      `${points.buffer.id}-validity`,
                      'uint32',
                      1
                    )
                  };
                  graph.add(
                    new GPUPointAttributeSample({
                      id: `${points.buffer.id}-sampler`,
                      grid,
                      points,
                      pointMap: pointGrid.positions,
                      normals: pointGrid.normals,
                      validity: pointGrid.validity,
                      searchRadius: 1,
                      output
                    })
                  );
                  return output;
                }
              })
        };
        return {views: new Map([['a', view]])};
      }
    });
    for (const [x, expected] of [
      [0.5 - 2 ** -27, 0],
      [-0.5 - 2 ** -27, null]
    ] as const) {
      const measurement = await scene.dispatch({
        name: 'measure',
        arguments: {a: point(0, 0), b: point(x, 0)}
      });
      expect(measurement.value.distanceMeters).toBe(expected);
    }
  } finally {
    for (const buffer of [positions, depth, normals, validity]) buffer.destroy();
  }
});
