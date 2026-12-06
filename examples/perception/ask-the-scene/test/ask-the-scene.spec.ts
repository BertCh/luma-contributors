// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUImageObjectDetectionOutput,
  MobileSAMImageBands
} from '@luma-contributors/analysis/raster-analysis';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {ImageLoader} from '@loaders.gl/images/image';
import {expect, it} from 'vitest';
import {GPU_BACKGROUND_LABEL} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {GPU_OBJECT_BOX_FLAGS} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {BOX_LAYOUT} from '../src/object-scene';
import {formatSpatialPerceptionGrounding} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {getGPUTextPointingParameterValues} from '../../../../modules/analysis/src/raster-analysis/text-pointing/index';
import {requireTestDevice} from '../../../../modules/analysis/src/testing/require-test-device';
import {addFlorencePhotoPointing} from '../src/florence-pointing';
import {addSyntheticInput, runScene, type SceneInput} from '../src/pipeline';
import {addDetectorBands, addPhotoBands, addPhotoMasks, decodePhoto} from '../src/photo';
import type {PhotoWeights} from '../src/photo-weights';
import {addPointReferenceComparison} from '../src/point-reference-comparison';
import {addPhotoTextPointing, addTinyCLIPPhotoSearch} from '../src/text-search';
import {addRoomFrame} from '../src/room';
import {SceneBuffers, submitGraph} from '../src/scene-buffers';
import {
  FLORENCE_BOX_POINT,
  FLORENCE_MASK_POINT,
  FLORENCE_SOURCE_SHA256,
  FLORENCE_SOURCE_SIZE,
  loadEmptyPointReference,
  loadFlorenceReferenceMasks,
  makeCroppedFlorenceProposals
} from './florence-pointing-fixture';
import {FIXTURE_IMAGE_SIZE, intersectRoomOnCPU, ODD_WIDTH_MISS, PROBES} from './room-oracle';
import manifest from '../package.json';
import asymmetricPhoto from './asymmetric-photo.base64?raw';

it('renders GPU depth, normals, XYZ, validity and IDs matching a float64 slab oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    const frame = addRoomFrame(buffers, FIXTURE_IMAGE_SIZE);
    compiled = await buffers.graph.compileAsync();
    await submitGraph(device, compiled);
    const validity = new Uint32Array(await buffers.read(frame.validity));
    const labels = new Uint32Array(await buffers.read(frame.labels));
    const depths = new Float32Array(await buffers.read(frame.depth));
    const positions = new Float32Array(await buffers.read(frame.pointMap));
    const normals = new Float32Array(await buffers.read(frame.normals));
    const rgba = new Uint32Array(await buffers.read(frame.rgb));
    for (const {column, row} of PROBES) {
      const index = row * FIXTURE_IMAGE_SIZE.width + column;
      const result = intersectRoomOnCPU(FIXTURE_IMAGE_SIZE, column, row);
      expect(validity[index]).toBe(result ? 1 : 0);
      expect(labels[index]).toBe(result?.label ?? 0xffffffff);
      expect(depths[index]).toBeCloseTo(result?.depth ?? 0, 5);
      expect(rgba[index] >>> 24).toBe(result ? 255 : 0);
      expect(Array.from(normals.subarray(index * 3, index * 3 + 3))).toEqual(
        result?.normal ?? [0, 0, 0]
      );
      for (let axis = 0; axis < 3; axis++) {
        expect(positions[index * 3 + axis]).toBeCloseTo(result?.position[axis] ?? 0, 5);
      }
    }
    let seed = 0x1ca19eee;
    for (let probe = 0; probe < 32; probe++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const index = (seed >>> 8) % validity.length;
      const column = index % FIXTURE_IMAGE_SIZE.width;
      const row = Math.floor(index / FIXTURE_IMAGE_SIZE.width);
      const result = intersectRoomOnCPU(FIXTURE_IMAGE_SIZE, column, row);
      expect(validity[index]).toBe(Number(result !== undefined));
      expect(labels[index]).toBe(result?.label ?? GPU_BACKGROUND_LABEL);
      expect(Array.from(normals.subarray(index * 3, index * 3 + 3))).toEqual(
        result?.normal ?? [0, 0, 0]
      );
      // Ray components use about six f32 operations, followed by division and a product.
      // The positive camera depths are at most eight metres. Allow 32 unit roundoffs at 8 m.
      const bound = 32 * 8 * 2 ** -24;
      expect(Math.abs(depths[index] - (result?.depth ?? 0))).toBeLessThanOrEqual(bound);
      for (const axis of [0, 1, 2]) {
        expect(
          Math.abs(positions[index * 3 + axis] - (result?.position[axis] ?? 0))
        ).toBeLessThanOrEqual(bound);
      }
    }
    const table = rgba[35 * FIXTURE_IMAGE_SIZE.width + 48];
    const chair = rgba[47 * FIXTURE_IMAGE_SIZE.width + 13];
    expect(table & 255).toBeGreaterThan((table >>> 8) & 255);
    expect(chair & 255).toBeLessThan((chair >>> 8) & 255);
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('stretches a non-square photo to the RF-DETR grid with centre-correct RGB interpolation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    // Row zero is red/red/blue. Row one is green/green/green.
    const rgb = buffers.view(
      'packed-photo',
      'uint32',
      6,
      Uint32Array.of(0xff0000ff, 0xff0000ff, 0xffff0000, 0xff00ff00, 0xff00ff00, 0xff00ff00)
    );
    const [red, green, blue] = addDetectorBands(buffers, {width: 3, height: 2}, rgb);
    expect([red.id, green.id, blue.id]).toEqual([
      'detector-red',
      'detector-green',
      'detector-blue'
    ]);
    compiled = await buffers.graph.compileAsync();
    await submitGraph(device, compiled);
    const reds = new Float32Array(await buffers.read(red.storage.values));
    const greens = new Float32Array(await buffers.read(green.storage.values));
    const blues = new Float32Array(await buffers.read(blue.storage.values));
    expect(reds.length).toBe(384 * 384);
    expect([reds[0], greens[0], blues[0]]).toEqual([1, 0, 0]);
    expect([reds[383], greens[383], blues[383]]).toEqual([0, 0, 1]);
    const bottom = 383 * 384 + 383;
    expect([reds[bottom], greens[bottom], blues[bottom]]).toEqual([0, 1, 0]);
    const index = 191 * 384 + 255;
    const horizontal = (255.5 / 384) * 3 - 1.5;
    const vertical = (191.5 / 384) * 2 - 0.5;
    expect(reds[index]).toBeCloseTo((1 - horizontal) * (1 - vertical), 6);
    expect(blues[index]).toBeCloseTo(horizontal * (1 - vertical), 6);
    expect(greens[index]).toBeCloseTo(vertical, 6);

    const channelGrids = [
      [1, 1, 0, 0, 0, 0],
      [0, 0, 0, 1, 1, 1],
      [0, 0, 1, 0, 0, 0]
    ];
    let seed = 0x12470322;
    const probes = [0, 383, bottom, index];
    for (let probe = 0; probe < 24; probe++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      probes.push((seed >>> 8) % reds.length);
    }
    for (const cell of probes) {
      const x = ((cell % 384) + 0.5) / 128 - 0.5;
      const y = (Math.floor(cell / 384) + 0.5) / 192 - 0.5;
      const tent = (offset: number) => Math.max(0, 1 - Math.abs(offset));
      for (const [channel, actual] of [reds, greens, blues].entries()) {
        let expected = 0;
        for (let row = -1; row <= 2; row++) {
          for (let column = -1; column <= 3; column++) {
            const sample = Math.max(0, Math.min(1, row)) * 3 + Math.max(0, Math.min(2, column));
            expected += channelGrids[channel][sample] * tent(x - column) * tent(y - row);
          }
        }
        // Roundoff through scaled coordinates (magnitudes < 3) and three unit-range mixes.
        // Six coordinate errors and twelve interpolation errors fit under 32 unit roundoffs.
        expect(Math.abs(actual[cell] - expected)).toBeLessThanOrEqual(32 * 2 ** -24);
      }
    }
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('preserves decoded source dimensions and declares nine named raster bands', async () => {
  expect(ImageLoader.version).toBe(manifest.dependencies['@loaders.gl/images']);
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const canvas = new OffscreenCanvas(400, 200);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('Canvas2D is required for the photo fixture.');
  context.fillStyle = '#ff0000';
  context.fillRect(0, 0, 400, 200);
  const file = new File([await canvas.convertToBlob()], 'source.png', {type: 'image/png'});
  const controller = new AbortController();
  const photo = await decodePhoto(file, controller.signal);
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    expect(photo.originalSize).toEqual({width: 400, height: 200});
    expect([photo.bitmap.width, photo.bitmap.height]).toEqual([320, 160]);
    expect(photo.sha256).toMatch(/^[0-9a-f]{64}$/);
    const bands = addPhotoBands(buffers, photo.bitmap);
    const detector = addDetectorBands(buffers, {width: 320, height: 160}, bands.rgb);
    expect([...bands.normalized, ...bands.bytes, ...detector].map(band => band.id)).toEqual([
      'red-unit',
      'green-unit',
      'blue-unit',
      'red-byte',
      'green-byte',
      'blue-byte',
      'detector-red',
      'detector-green',
      'detector-blue'
    ]);
    compiled = await buffers.graph.compileAsync();
    await submitGraph(device, compiled);
    expect(new Float32Array(await buffers.read(bands.normalized[0].storage.values))[0]).toBe(1);
    expect(new Float32Array(await buffers.read(bands.bytes[0].storage.values))[0]).toBe(255);
  } finally {
    compiled?.destroy();
    buffers.destroy();
    photo.bitmap.close();
  }
});

function addCornerFixture(
  buffers: SceneBuffers,
  {liveObjectCount = 2, photo = false}: {liveObjectCount?: number; photo?: boolean} = {}
): SceneInput {
  const width = 8;
  const height = 8;
  const area = width * height;
  const labels = new Uint32Array(area).fill(0xffffffff);
  const validity = new Uint32Array(area);
  const points = new Float32Array(area * 3);
  // A is [-3,-1]x[0,2]x[2,4], B is [1,3]x[0,2]x[2,4].
  // Their centers are 4 m apart and their surface clearance is 2 m.
  for (let slot = 0; slot < liveObjectCount; slot++) {
    for (let corner = 0; corner < 8; corner++) {
      const pixel = (1 + slot * 2 + (corner >> 2)) * width + 1 + (corner & 3);
      labels[pixel] = slot;
      validity[pixel] = 1;
      // The third live detection has a mask and exactly coplanar depths. It cannot produce a box.
      points.set(
        [
          -3 + 4 * slot + 2 * (corner & 1) + (photo ? 2 : 0),
          (corner & 2) - (photo ? 1 : 0),
          slot === 2 ? 3 : 2 + 2 * (corner >> 2)
        ],
        pixel * 3
      );
    }
  }
  return {
    kind: photo ? 'photo' : 'synthetic',
    size: {width, height},
    originalSize: photo ? {width: 1600, height: 1000} : undefined,
    fieldOfView: photo
      ? buffers.view('fixture-field-of-view', 'float32x2', 1, Float32Array.of(90, 90))
      : undefined,
    approximation: photo
      ? buffers.view('fixture-approximation', 'uint32', 1, Uint32Array.of(1))
      : undefined,
    classes: ['Chair', 'Lamp'],
    nameObject: objectId => `Chair ${objectId + 1}`,
    liveObjectCount,
    // Spare rows deliberately have the live class, so counting the backing buffer is wrong.
    classIds: buffers.view('fixture-class', 'uint32', 8, new Uint32Array(8)),
    frame: {
      rgb: buffers.view('fixture-rgb', 'uint32', area, new Uint32Array(area).fill(0xff123456)),
      pointMap: buffers.view('fixture-points', 'float32x3', area, points),
      normals: buffers.view('fixture-normals', 'float32x3', area),
      depth: buffers.view('fixture-depth', 'float32', area),
      validity: buffers.view('fixture-validity', 'uint32', area, validity),
      labels: buffers.view('fixture-labels', 'uint32', area, labels)
    }
  };
}

it('decodes an asymmetric PNG into all source colour bands with the gray alpha matte', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bytes = Uint8Array.from(atob(asymmetricPhoto.trim()), character => character.charCodeAt(0));
  const photo = await decodePhoto(
    new File([bytes], 'fixture.png', {type: 'image/png'}),
    new AbortController().signal
  );
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    expect(photo.originalSize).toEqual({width: 3, height: 2});
    const bands = addPhotoBands(buffers, photo.bitmap);
    compiled = await buffers.graph.compileAsync();
    await submitGraph(device, compiled);
    const pixels = [
      [255, 0, 0],
      [13, 199, 71],
      [127.5, 127.5, 127.5],
      [8, 32, 241],
      [204, 11, 107],
      [114, 189, 74]
    ];
    for (const [channel, band] of bands.normalized.entries()) {
      const unit = new Float32Array(await buffers.read(band.storage.values));
      const bytes = new Float32Array(await buffers.read(bands.bytes[channel].storage.values));
      for (const [pixel, expected] of pixels.entries()) {
        // Allow three f32 ULP for 8-bit normalized conversion and one for byte scaling.
        expect(Math.abs(unit[pixel] - expected[channel] / 255)).toBeLessThanOrEqual(4 * 2 ** -24);
        expect(Math.abs(bytes[pixel] - expected[channel])).toBeLessThanOrEqual(4 * 2 ** -16);
      }
    }
  } finally {
    compiled?.destroy();
    photo.bitmap.close();
    buffers.destroy();
  }
});

it('publishes sparse class, order and box clearance answers from the resident graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runScene(device, addCornerFixture);
  try {
    expect(result.boxes.map(box => box.objectId)).toEqual([0, 1]);
    expect(result.boxes.map(box => box.supportPixelCount)).toEqual([8, 8]);
    expect(result.boxes[0].center).toEqual([-2, 1, 3]);
    expect(result.relationComplete).toBe(true);
    expect(
      result.captures.snapshots.find(capture => capture.id === 'relation-nearest-rows')?.values
        .length
    ).toBe(4);
    expect(await result.query.dispatch({name: 'count', arguments: {class: 'Chair'}})).toEqual({
      name: 'count',
      value: 2,
      status: {complete: 1}
    });
    expect(await result.query.dispatch({name: 'count', arguments: {class: 'Lamp'}})).toEqual({
      name: 'count',
      value: 0,
      status: {complete: 1}
    });
    const find = await result.query.dispatch({name: 'findObjects', arguments: {class: 'Chair'}});
    expect(find.name).toBe('findObjects');
    if (find.name === 'findObjects')
      expect(find.value.objects.map(object => object.objectId)).toEqual([0, 1]);

    const recorded = await result.query.dispatchRecorded({name: 'relate', arguments: {a: 0, b: 1}});
    expect(recorded.call).toEqual({name: 'relate', arguments: {a: 0, b: 1}});
    expect(recorded.record.parameters?.['sceneRunId']).toBe(result.record.runId);
    expect(
      recorded.record.graphs[0].nodes.some(node => node.id.includes('gather-ordered-relation'))
    ).toBe(true);
    const left = recorded.answer;
    const right = await result.query.dispatch({name: 'relate', arguments: {a: 1, b: 0}});
    expect(left).toMatchObject({
      name: 'relate',
      value: {relations: expect.arrayContaining(['left'])}
    });
    expect(right).toMatchObject({
      name: 'relate',
      value: {relations: expect.arrayContaining(['right'])}
    });
    if (left.name !== 'relate' || right.name !== 'relate')
      throw new Error('Expected relation results.');
    expect(left.value.relations).not.toContain('right');
    expect(right.value.relations).not.toContain('left');
    expect(left.value.relations).toContain('visible');
    expect(left.value.relations).toContain('nearest-of-class');
    const distance = await result.query.dispatch({
      name: 'measure',
      arguments: {
        a: {kind: 'object', objectId: 0},
        b: {kind: 'object', objectId: 1}
      }
    });
    expect(distance.name).toBe('measure');
    if (distance.name === 'measure') {
      expect(distance.value.kind).toBe('box-to-box');
      expect(distance.value.distanceMeters).toBeCloseTo(2, 5);
    }
    expect(result.record.graphs[0].nodes.length).toBeGreaterThan(3);
    const thumbnail = result.captures.snapshots.find(capture => capture.id === 'preview-0');
    expect(thumbnail?.values[0]).toBe(0xff123456);
    expect(thumbnail?.values[96 * 60 - 1]).toBe(0xff123456);
    const self = await result.query.dispatch({
      name: 'measure',
      arguments: {
        a: {kind: 'object', objectId: 0},
        b: {kind: 'object', objectId: 0}
      }
    });
    expect(self).toMatchObject({
      name: 'measure',
      value: {distanceMeters: 0},
      status: {complete: 1}
    });
  } finally {
    result.destroy();
  }
}, 30_000);

it('counts the room chairs through rendered instance labels and fitted boxes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runScene(device, buffers => addSyntheticInput(buffers, FIXTURE_IMAGE_SIZE));
  try {
    const count = await result.query.dispatch({name: 'count', arguments: {class: 'Chair'}});
    expect(count).toMatchObject({name: 'count', value: 2});
    const request = {name: 'count', arguments: {class: 'Chair'}};
    const pending = result.query.dispatchRecorded(request);
    request.arguments.class = 'Lamp';
    const execution = await pending;
    expect(execution.answer).toEqual({name: 'count', value: 2, status: {complete: 1}});
    expect(execution.call.arguments).toEqual({class: 'Chair'});
    expect(execution.record.parameters?.['arguments']).toBe('{"class":"Chair"}');
    request.arguments.class = 'Table';
    expect(execution.call.arguments).toEqual({class: 'Chair'});
    expect(await result.query.dispatch({name: 'count', arguments: {class: 'Lamp'}})).toEqual({
      name: 'count',
      value: 1,
      status: {complete: 1}
    });
    const lamp = await result.query.dispatch({name: 'findObjects', arguments: {class: 'Lamp'}});
    expect(lamp).toMatchObject({name: 'findObjects', value: {objects: [{objectId: 3}]}});
  } finally {
    result.destroy();
  }
}, 30_000);

it('counts zero chairs when the only room pixel sees an unlabelled wall', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  let readLabels: (() => Promise<ArrayBuffer>) | undefined;
  const scene = await runScene(device, buffers => {
    const input = addSyntheticInput(buffers, {width: 1, height: 1});
    readLabels = () => buffers.read(input.frame.labels);
    return {...input, retained: [input.frame.labels]};
  });
  try {
    expect(intersectRoomOnCPU({width: 1, height: 1}, 0, 0)).toMatchObject({
      depth: 8,
      label: GPU_BACKGROUND_LABEL,
      position: [0, 0.2, 8]
    });
    expect(new Uint32Array(await readLabels!())).toEqual(Uint32Array.of(GPU_BACKGROUND_LABEL));
    expect(await scene.query.dispatch({name: 'count', arguments: {class: 'Chair'}})).toEqual({
      name: 'count',
      value: 0,
      status: {complete: 1}
    });
  } finally {
    scene.destroy();
  }
}, 30_000);

it('keeps a coplanar detected object, projects source pixels, and withholds incomplete scene relations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runScene(device, buffers =>
    addCornerFixture(buffers, {liveObjectCount: 3, photo: true})
  );
  try {
    expect(result.boxes.map(box => box.objectId)).toEqual([0, 1]);
    expect(result.relationComplete).toBe(false);
    expect(await result.query.dispatch({name: 'count', arguments: {class: 'Chair'}})).toMatchObject(
      {name: 'count', value: 3, status: {complete: 1}}
    );
    const found = await result.query.dispatch({name: 'findObjects', arguments: {class: 'Chair'}});
    expect(found).toMatchObject({name: 'findObjects', status: {complete: 1, approximation: 1}});
    if (found.name !== 'findObjects') throw new Error('Expected findObjects.');
    expect(found.value.objects[0].box).toMatchObject({
      center_2d: [799.5, 499.5],
      pixelOrigin: 'center'
    });
    const grounded = formatSpatialPerceptionGrounding(found);
    expect(
      grounded.multi_modal.find(element => element.type === 'bounding_boxes_3d')
    ).toMatchObject({
      coordinates: [{center_2d: [800, 500]}]
    });
    expect(found.value.objects[2]).toMatchObject({
      objectId: 2,
      className: 'Chair',
      geometryStatus: 'degenerate'
    });
    expect(found.value.objects[2].box).toBeUndefined();

    const relation = await result.query.dispatch({name: 'relate', arguments: {a: 0, b: 1}});
    expect(relation).toMatchObject({
      name: 'relate',
      status: {complete: 0, invalidCount: 1, approximation: 1}
    });
    if (relation.name !== 'relate') throw new Error('Expected relate.');
    expect(relation.value.relations).toContain('left');
    expect(relation.value.relations).not.toContain('visible');
    expect(relation.value.relations).not.toContain('nearest-of-class');
    const local = await result.query.dispatch({
      name: 'measure',
      arguments: {
        a: {kind: 'object', objectId: 0},
        b: {kind: 'object', objectId: 1}
      }
    });
    expect(local).toMatchObject({name: 'measure', status: {complete: 1, approximation: 1}});
    if (local.name !== 'measure') throw new Error('Expected measure.');
    expect(local.value.distanceMeters).toBeCloseTo(2, 5);
  } finally {
    result.destroy();
  }
}, 30_000);

it('certifies zero live rows in eight slots and queries the catalog for a real zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = await runScene(device, buffers =>
    addCornerFixture(buffers, {liveObjectCount: 0, photo: true})
  );
  try {
    expect(scene.relationComplete).toBe(true);
    expect(scene.boxes).toEqual([]);
    expect(
      scene.captures.snapshots.find(capture => capture.id === 'relation-nearest-rows')
    ).toBeUndefined();
    expect(await scene.query.dispatch({name: 'count', arguments: {class: 'Lamp'}})).toMatchObject({
      name: 'count',
      value: 0,
      status: {complete: 1}
    });
    expect(
      await scene.query.dispatch({name: 'findObjects', arguments: {class: 'Chair'}})
    ).toMatchObject({name: 'findObjects', value: {objects: []}, status: {complete: 1}});
  } finally {
    scene.destroy();
  }
}, 30_000);

it('never declares MobileSAM or TinyCLIP inference for a zero-length detector prefix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    const size = {width: 2, height: 2};
    const detector: GPUImageObjectDetectionOutput = {
      boxes: buffers.view('empty-boxes', 'float32x4', 0),
      scores: buffers.view('empty-scores', 'float32', 0),
      classIds: buffers.view('empty-classes', 'uint32', 0),
      queryIds: buffers.view('empty-queries', 'uint32', 0),
      status: {
        ...buffers.status('empty-detector', 'count', 'invalidCount', 'overflow', 'requiredCount'),
        complete: buffers.view('detector-complete', 'uint32', 1, Uint32Array.of(1))
      }
    };
    const geometryComplete = buffers.view('moge-complete', 'uint32', 1, Uint32Array.of(1));
    const rgb = buffers.view('empty-photo-rgb', 'uint32', 4);
    const image = [] as unknown as MobileSAMImageBands;
    const emptyMasks = addPhotoMasks(buffers, size, image, {}, detector, geometryComplete, () => {
      throw new Error('An empty prefix must not initialize an encoder.');
    });
    expect(
      addTinyCLIPPhotoSearch(
        buffers,
        size,
        rgb,
        detector,
        {} as NonNullable<PhotoWeights['tinyclip']>
      )
    ).toBeUndefined();
    compiled = await buffers.graph.compileAsync();
    expect(compiled.preflight.nodes.map(node => node.id).sort()).toEqual([
      'photo-empty-geometry-certificate',
      'sam-initialize-labels'
    ]);
    for (const [detectorReady, geometryReady] of [
      [1, 0],
      [1, 1],
      [0, 1],
      [0, 0]
    ]) {
      buffers.buffer(detector.status.complete).write(Uint32Array.of(detectorReady));
      buffers.buffer(geometryComplete).write(Uint32Array.of(geometryReady));
      await submitGraph(device, compiled);
      expect(new Uint32Array(await buffers.read(emptyMasks.labels))).toEqual(
        new Uint32Array(4).fill(GPU_BACKGROUND_LABEL)
      );
      expect(new Uint32Array(await buffers.read(detector.status.count))[0]).toBe(0);
      expect(new Uint32Array(await buffers.read(detector.status.complete))[0]).toBe(detectorReady);
      expect(new Uint32Array(await buffers.read(emptyMasks.complete))[0]).toBe(
        detectorReady & geometryReady
      );
    }
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('keeps the zero photo count certified while withholding scene relations after geometry failure', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = await runScene(device, buffers => {
    const input = addCornerFixture(buffers, {liveObjectCount: 0, photo: true});
    const status = {
      ...buffers.status('empty-detector', 'count', 'requiredCount', 'overflow', 'invalidCount'),
      complete: buffers.view('empty-detector-complete', 'uint32', 1, Uint32Array.of(1))
    };
    const detector: GPUImageObjectDetectionOutput = {
      boxes: buffers.view('empty-boxes', 'float32x4', 0),
      scores: buffers.view('empty-scores', 'float32', 0),
      queryIds: buffers.view('empty-queries', 'uint32', 0),
      classIds: buffers.prefix(input.classIds, 0),
      status
    };
    const masks = addPhotoMasks(
      buffers,
      input.size,
      [] as unknown as MobileSAMImageBands,
      {},
      detector,
      buffers.view('failed-geometry', 'uint32', 1, Uint32Array.of(0))
    );
    return {
      ...input,
      frame: {...input.frame, labels: masks.labels},
      complete: masks.complete,
      objectStatus: {complete: status.complete}
    };
  });
  try {
    expect(scene.relationComplete).toBe(false);
    expect(scene.boxes).toEqual([]);
    expect(await scene.query.dispatch({name: 'count', arguments: {class: 'Chair'}})).toEqual({
      name: 'count',
      value: 0,
      status: {complete: 1}
    });
  } finally {
    scene.destroy();
  }
}, 30_000);

it('lets the first extreme finite mask score claim a pixel and preserves the earlier row on ties', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    const liveCount = buffers.view('live-count', 'uint32', 1, Uint32Array.of(2));
    const yes = buffers.view('successful-decode', 'uint32', 1, Uint32Array.of(1));
    const scores = [
      buffers.view('first-score', 'float32', 1, Float32Array.of(-3e38)),
      buffers.view('second-score', 'float32', 1, Float32Array.of(-3e38))
    ];
    const width = 26;
    let seed = 0x611298cf;
    const draw = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return [NaN, -Infinity, -1, 0, 1, 3][(seed >>> 16) % 6];
    };
    const maskSamples = [
      [1, -1],
      [1, 1]
    ].map(initial => Float32Array.from([...initial, ...Array.from({length: width - 2}, draw)]));
    const detector: GPUImageObjectDetectionOutput = {
      boxes: buffers.prefix(buffers.view('detector-capacity', 'float32x4', 8), 2),
      scores: buffers.view('detector-scores', 'float32', 2),
      classIds: buffers.view('detector-classes', 'uint32', 2),
      queryIds: buffers.view('detector-queries', 'uint32', 2),
      status: {
        count: liveCount,
        requiredCount: liveCount,
        complete: yes,
        ...buffers.status('detector', 'invalidCount', 'overflow')
      }
    };
    const logits = maskSamples.map((values, slot) =>
      buffers.view(`mask-logits-${slot}`, 'float32', width, values)
    );
    const declared: number[] = [];
    const masks = addPhotoMasks(
      buffers,
      {width, height: 1},
      [] as unknown as MobileSAMImageBands,
      {},
      detector,
      yes,
      () => ({
        encoded: yes,
        decode(slot) {
          declared.push(slot);
          return {decoded: yes, logits: logits[slot], score: scores[slot]};
        }
      })
    );
    expect(declared).toEqual([0, 1]);
    compiled = await buffers.graph.compileAsync();
    await submitGraph(device, compiled);
    const initialLabels = new Uint32Array(await buffers.read(masks.labels));
    expect(initialLabels.subarray(0, 2)).toEqual(Uint32Array.of(0, 1));
    expect(new Uint32Array(await buffers.read(masks.complete))[0]).toBe(1);
    for (const [first, second] of [
      [-3e38, -3e38],
      [2, 5],
      [8, -2],
      [NaN, 5],
      [Infinity, NaN]
    ]) {
      buffers.buffer(scores[0]).write(Float32Array.of(first));
      buffers.buffer(scores[1]).write(Float32Array.of(second));
      await submitGraph(device, compiled);
      const ranking = [first, second].map(Math.fround);
      const expected = Uint32Array.from(
        {length: width},
        (_, cell) =>
          [0, 1]
            .filter(slot => Number.isFinite(ranking[slot]) && maskSamples[slot][cell] > 0)
            .sort((a, b) => ranking[b] - ranking[a] || a - b)[0] ?? GPU_BACKGROUND_LABEL
      );
      expect(new Uint32Array(await buffers.read(masks.labels))).toEqual(expected);
      expect(new Uint32Array(await buffers.read(masks.complete))[0]).toBe(
        Number(ranking.every(Number.isFinite))
      );
      if (first === -3e38) expect(expected).toEqual(initialLabels);
    }
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('renders a miss at the odd-width center-column ray parallel to the side walls', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    const {size, column, row} = ODD_WIDTH_MISS;
    const frame = addRoomFrame(buffers, size);
    compiled = await buffers.graph.compileAsync();
    await submitGraph(device, compiled);
    const pixel = row * size.width + column;
    expect(new Uint32Array(await buffers.read(frame.validity))[pixel]).toBe(0);
    expect(new Float32Array(await buffers.read(frame.depth))[pixel]).toBe(0);
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('carries the selected detector row, pointing coordinates, and confidence into the text answer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const originalSize = {width: 12, height: 10};
  const scene = await runScene(device, buffers => {
    const input = addCornerFixture(buffers, {photo: true});
    return {
      ...input,
      originalSize,
      textSelection: queryBuffers => {
        const complete = queryBuffers.view('fixture-text-complete', 'uint32', 1, Uint32Array.of(1));
        const count = queryBuffers.view('fixture-detector-count', 'uint32', 1, Uint32Array.of(2));
        const settings = getGPUTextPointingParameterValues({
          minimumSimilarity: 0.25,
          confidenceMidpoint: 0.25,
          confidenceScale: 4,
          intersectionOverUnionThreshold: 0.5
        });
        return addPhotoTextPointing(
          queryBuffers,
          input.size,
          originalSize,
          {
            pixelBoxes: queryBuffers.view(
              'fixture-detection-boxes',
              'float32x4',
              2,
              Float32Array.of(0, 0, 2, 2, 2, 4, 6, 8)
            ),
            status: {complete, count}
          },
          {
            kind: 'tinyclip',
            embeddingWidth: 2,
            text: {
              embedding: queryBuffers.view(
                'fixture-text-embedding',
                'float32',
                2,
                Float32Array.of(1, 0)
              ),
              status: {complete}
            },
            imageEmbeddings: queryBuffers.view(
              'fixture-region-embeddings',
              'float32',
              4,
              Float32Array.of(0, 1, 1, 0)
            ),
            imageComplete: queryBuffers.view(
              'fixture-region-validity',
              'uint32',
              2,
              Uint32Array.of(1, 1)
            )
          },
          settings
        );
      }
    };
  });
  try {
    const {answer, record} = await scene.query.dispatchRecorded({
      name: 'findObjects',
      arguments: {text: 'chair'}
    });
    if (answer.name !== 'findObjects') throw new Error('Expected a text find result.');
    expect(answer.status.complete).toBe(1);
    expect(answer.value.objects).toHaveLength(1);
    const [match] = answer.value.objects;
    // The second crop is the only cosine match. Its center (3.5, 5.5) on the 8 × 8
    // analysis grid maps to (5.5, 7) in original integer-center coordinates.
    expect(match.objectId).toBe(1);
    expect(match.point).toMatchObject({
      mm_ix: 0,
      x: 5.5,
      y: 7,
      pixelOrigin: 'center',
      media: {kind: 'image', ...originalSize}
    });
    const grounded = formatSpatialPerceptionGrounding(answer);
    expect(grounded.multi_modal.find(element => element.type === 'points')).toMatchObject({
      coordinates: [{x: 6, y: 7.5, x_norm: 0.5, y_norm: 0.75}]
    });
    expect(match.confidence).toBeCloseTo(1 / (1 + Math.exp(-3)), 6);
    expect(record.graphs[0].nodes.some(node => node.id.includes('tinyclip-text-pointing'))).toBe(
      true
    );
  } finally {
    scene.destroy();
  }
}, 30_000);

it('scores cropped Florence compact points and publishes the same source pixels and scene identities', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scoreBuffers = new SceneBuffers(device, 'florence-score-results');
  const {width, height} = FLORENCE_SOURCE_SIZE;
  let scene: Awaited<ReturnType<typeof runScene>> | undefined;
  let ended = true;
  let publishedSize = FLORENCE_SOURCE_SIZE;
  let publishedSha256 = FLORENCE_SOURCE_SHA256;
  let proposalObjectRows = Uint32Array.of(GPU_BACKGROUND_LABEL, 1, 0);
  let proposalMaskRevision = 'fixture:lamp-and-chair-foreground-v1';
  let capacity = 3;
  try {
    const metrics = scoreBuffers.view('metrics', 'float32x3', 1);
    const pairCounts = scoreBuffers.view('pair-counts', 'uint32x3', 1);
    const complete = scoreBuffers.view('complete', 'uint32', 1);
    let reference = await loadFlorenceReferenceMasks();
    const chairMask = new Uint32Array(width * height);
    for (let row = 5; row <= 7; row++) {
      chairMask.fill(1, row * width + 7, row * width + 10);
    }
    const lampMask = new Uint32Array(width * height);
    lampMask[width + 1] = 1;
    scene = await runScene(device, buffers => ({
      ...addCornerFixture(buffers, {photo: true}),
      originalSize: FLORENCE_SOURCE_SIZE,
      sourceSha256: FLORENCE_SOURCE_SHA256,
      textSelection(queryBuffers, phrase) {
        const prediction = addFlorencePhotoPointing(queryBuffers, {
          sourceSize: FLORENCE_SOURCE_SIZE,
          sourceSha256: FLORENCE_SOURCE_SHA256,
          proposals: makeCroppedFlorenceProposals(ended),
          phrase,
          proposalObjectRows,
          proposalMasks: [
            {mask: queryBuffers.view('lamp-mask', 'uint32', lampMask.length, lampMask)},
            {mask: queryBuffers.view('chair-mask', 'uint32', chairMask.length, chairMask)}
          ],
          proposalMaskRevision,
          capacity
        });
        addPointReferenceComparison(queryBuffers, prediction, reference, {
          metrics: queryBuffers.borrow(scoreBuffers, 'point-metrics', metrics),
          pairCounts: queryBuffers.borrow(scoreBuffers, 'point-pair-counts', pairCounts),
          status: {complete: queryBuffers.borrow(scoreBuffers, 'point-score-complete', complete)}
        });
        return {...prediction, sourceSize: publishedSize, sourceSha256: publishedSha256};
      }
    }));

    const runIds: string[] = [];
    for (const certified of [1, 0]) {
      ended = certified === 1;
      scoreBuffers.buffer(metrics).write(Float32Array.of(NaN, NaN, NaN));
      scoreBuffers.buffer(pairCounts).write(Uint32Array.of(99, 99, 99));
      scoreBuffers.buffer(complete).write(Uint32Array.of(99));
      const {answer, record} = await scene.query.dispatchRecorded({
        name: 'findObjects',
        arguments: {text: 'chair'}
      });
      runIds.push(record.runId);
      if (answer.name !== 'findObjects') throw new Error('Expected a text find result.');
      expect(answer.status).toMatchObject({
        complete: certified,
        requiredCount: 2,
        unresolvedCount: 0
      });
      expect(answer.value.objects.map(object => object.objectId)).toEqual([1, 0]);
      const oraclePoints = [FLORENCE_MASK_POINT, FLORENCE_BOX_POINT];
      const grounded = formatSpatialPerceptionGrounding(answer);
      expect(grounded.spatial_query_status?.answer.complete).toBe(certified);
      const pointElements = grounded.multi_modal.filter(element => element.type === 'points');
      expect(pointElements).toHaveLength(2);
      for (const [index, [x, y]] of oraclePoints.entries()) {
        const object = answer.value.objects[index];
        expect(object.point).toMatchObject({
          mm_ix: 0,
          pixelOrigin: 'center',
          media: {kind: 'image', ...FLORENCE_SOURCE_SIZE}
        });
        expect(object.point?.x).toBeCloseTo(x, 5);
        expect(object.point?.y).toBeCloseTo(y, 5);
        expect(object.confidence).toBeUndefined();
        const [wire] = pointElements[index].coordinates;
        expect(wire.mm_ix).toBe(0);
        expect(wire.x).toBeCloseTo(x + 0.5, 5);
        expect(wire.y).toBeCloseTo(y + 0.5, 5);
        expect(wire.x_norm).toBeCloseTo((x + 0.5) / width, 6);
        expect(wire.y_norm).toBeCloseTo((y + 0.5) / height, 6);
      }
      expect(new Float32Array(await scoreBuffers.read(metrics))).toEqual(Float32Array.of(1, 1, 1));
      expect(new Uint32Array(await scoreBuffers.read(pairCounts))).toEqual(Uint32Array.of(2, 0, 0));
      expect(new Uint32Array(await scoreBuffers.read(complete))).toEqual(Uint32Array.of(certified));
      expect(
        record.graphs[0].nodes.some(
          node => node.id === 'ask-the-scene-point-reference-point-membership'
        )
      ).toBe(true);
    }
    expect(runIds[0]).not.toBe(runIds[1]);

    const call = {name: 'findObjects', arguments: {text: 'chair'}};
    proposalObjectRows = Uint32Array.of(GPU_BACKGROUND_LABEL, GPU_BACKGROUND_LABEL, 0);
    for (const endedNormally of [true, false]) {
      ended = endedNormally;
      scoreBuffers.buffer(complete).write(Uint32Array.of(99));
      const answer = await scene.query.dispatch(call);
      expect(answer).toMatchObject({
        value: {objects: [{objectId: 0}]},
        status: {complete: 0, unresolvedCount: 1}
      });
      // Only the second chair has an associated row. Its point hits (3,3), leaving the other mask unmatched.
      expect(new Uint32Array(await scoreBuffers.read(pairCounts))).toEqual(Uint32Array.of(1, 0, 1));
      expect(new Uint32Array(await scoreBuffers.read(complete))).toEqual(Uint32Array.of(0));
    }
    ended = true;
    proposalObjectRows = Uint32Array.of(GPU_BACKGROUND_LABEL, 0, 1);
    const swapped = await scene.query.dispatchRecorded(call);
    expect(swapped.answer).toMatchObject({value: {objects: [{objectId: 0}, {objectId: 1}]}});
    expect(swapped.record.runId).not.toBe(runIds[0]);
    expect(swapped.answer.status.complete).toBe(1);
    expect(new Uint32Array(await scoreBuffers.read(complete))).toEqual(Uint32Array.of(1));

    for (const slots of [2, 1, 0]) {
      capacity = slots;
      const result = await scene.query.dispatch(call);
      expect(result).toMatchObject({
        value: {objects: [{objectId: 0, point: {x: 8, y: 6}}, {objectId: 1}].slice(0, slots)},
        status: {complete: Number(slots === 2), overflow: Number(slots < 2)}
      });
      expect(new Uint32Array(await scoreBuffers.read(pairCounts))).toEqual(
        Uint32Array.of(slots, 0, 2 - slots)
      );
      expect(new Uint32Array(await scoreBuffers.read(complete))).toEqual(
        Uint32Array.of(Number(slots === 2))
      );
    }
    capacity = 3;

    // Both disjoint proposals remain live for scoring. Object publication keeps the first point.
    proposalObjectRows = Uint32Array.of(GPU_BACKGROUND_LABEL, 0, 0);
    scoreBuffers.buffer(pairCounts).write(Uint32Array.of(99, 99, 99));
    const {answer: duplicate, record: duplicateRecord} = await scene.query.dispatchRecorded(call);
    expect(duplicate).toMatchObject({
      value: {objects: [{objectId: 0, point: {x: 8, y: 6}}]},
      status: {complete: 1, requiredCount: 1, unresolvedCount: 0}
    });
    const deduplicated = formatSpatialPerceptionGrounding(duplicate);
    expect(deduplicated.text).toMatch(/^Returned 1 scene object\./);
    expect(deduplicated.text).not.toContain('Result incomplete.');
    expect(deduplicated.multi_modal.filter(element => element.type === 'points')).toHaveLength(1);
    expect(new Uint32Array(await scoreBuffers.read(pairCounts))).toEqual(Uint32Array.of(2, 0, 0));

    reference = await loadFlorenceReferenceMasks(true);
    const rescored = await scene.query.dispatchRecorded(call);
    expect(rescored.record.runId).not.toBe(duplicateRecord.runId);
    expect(new Uint32Array(await scoreBuffers.read(pairCounts))).toEqual(Uint32Array.of(1, 1, 1));
    chairMask.fill(0);
    for (let row = 5; row <= 7; row++) {
      chairMask.fill(1, row * width + 8, row * width + 11);
    }
    proposalMaskRevision = 'fixture:lamp-and-chair-foreground-v2';
    const maskChanged = await scene.query.dispatchRecorded(call);
    expect(maskChanged.record.runId).not.toBe(rescored.record.runId);
    expect(maskChanged.answer).toMatchObject({
      value: {objects: [{objectId: 0, point: {x: 9, y: 6}}]}
    });
    expect(new Uint32Array(await scoreBuffers.read(pairCounts))).toEqual(Uint32Array.of(2, 0, 0));

    publishedSize = {width, height: height - 1};
    await expect(scene.query.dispatch(call)).rejects.toThrow(
      'ask-the-scene-query textSelection.sourceSize must match the original media grid'
    );
    publishedSize = FLORENCE_SOURCE_SIZE;
    publishedSha256 = 'b'.repeat(64);
    await expect(scene.query.dispatch(call)).rejects.toThrow(
      'ask-the-scene-query textSelection.sourceSha256 must match the original photo digest'
    );
  } finally {
    scene?.destroy();
    scoreBuffers.destroy();
  }
}, 60_000);

it('suppresses overlapping Florence proposals after excluding an unassociated first row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scores = new SceneBuffers(device, 'overlapping-florence-results');
  const metrics = scores.view('metrics', 'float32x3', 1);
  const counts = scores.view('counts', 'uint32x3', 1);
  const complete = scores.view('complete', 'uint32', 1);
  let ended = true;
  let rows = Uint32Array.of(GPU_BACKGROUND_LABEL, 0);
  const reference = await loadFlorenceReferenceMasks(false, true);
  const scene = await runScene(device, buffers => {
    return {
      ...addCornerFixture(buffers, {photo: true}),
      originalSize: FLORENCE_SOURCE_SIZE,
      objectStatus: {
        complete: buffers.view('fixture-membership-complete', 'uint32', 1, Uint32Array.of(1))
      },
      textSelection(queryBuffers, phrase) {
        const {boxes, status} = makeCroppedFlorenceProposals(ended);
        const prediction = addFlorencePhotoPointing(queryBuffers, {
          sourceSize: FLORENCE_SOURCE_SIZE,
          sourceSha256: FLORENCE_SOURCE_SHA256,
          phrase,
          proposals: {boxes: [boxes[2], boxes[2]], status},
          proposalObjectRows: rows
        });
        addPointReferenceComparison(queryBuffers, prediction, reference, {
          metrics: queryBuffers.borrow(scores, 'point-metrics', metrics),
          pairCounts: queryBuffers.borrow(scores, 'point-counts', counts),
          status: {complete: queryBuffers.borrow(scores, 'point-certificate', complete)}
        });
        return prediction;
      }
    };
  });
  try {
    const answer = await scene.query.dispatch({name: 'findObjects', arguments: {text: 'chair'}});
    expect(answer).toMatchObject({
      value: {objects: [{objectId: 0}]},
      status: {complete: 0, requiredCount: 1, overflow: 0, unresolvedCount: 1}
    });
    if (answer.name !== 'findObjects') throw new Error('Expected a text find result.');
    const {point} = answer.value.objects[0];
    expect(point?.x).toBeCloseTo(FLORENCE_BOX_POINT[0], 5);
    expect(point?.y).toBeCloseTo(FLORENCE_BOX_POINT[1], 5);

    // NMS keeps a single point on the only mask. Both independent sources of incompleteness
    // must clear the score and query certificates without changing the numeric matches.
    for (const [streamEnded, associated, certified] of [
      [true, false, 0],
      [false, false, 0],
      [false, true, 0],
      [true, true, 1]
    ] as const) {
      ended = streamEnded;
      rows = Uint32Array.of(associated ? 0 : GPU_BACKGROUND_LABEL, 0);
      scores.buffer(complete).write(Uint32Array.of(0xdeadbeef));
      const result = await scene.query.dispatch({name: 'findObjects', arguments: {text: 'chair'}});
      expect(result.status.complete).toBe(certified);
      expect(new Uint32Array(await scores.read(counts))).toEqual(Uint32Array.of(1, 0, 0));
      expect(new Float32Array(await scores.read(metrics))).toEqual(Float32Array.of(1, 1, 1));
      expect(new Uint32Array(await scores.read(complete))).toEqual(Uint32Array.of(certified));
    }
  } finally {
    scene.destroy();
    scores.destroy();
  }
}, 30_000);

it('scores only observed Florence associations and handles a verified empty reference on the same query graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scores = new SceneBuffers(device, 'florence-association-results');
  const metrics = scores.view('metrics', 'float32x3', 1);
  const pairCounts = scores.view('counts', 'uint32x3', 1);
  const complete = scores.view('complete', 'uint32', 1);
  const data = makeCroppedFlorenceProposals();
  const normalReference = await loadFlorenceReferenceMasks(false, true);
  const emptyReference = await loadEmptyPointReference();
  let reference = normalReference;
  let proposalObjectRow = 0;
  let propose = true;
  try {
    // Both fixtures have support in row 0. The synthetic fixture has a second catalog
    // slot without any label pixels, so its GPU identity is the missing sentinel.
    for (const synthetic of [false, true]) {
      const scene = await runScene(device, buffers => ({
        ...addCornerFixture(buffers, {photo: !synthetic, liveObjectCount: 1}),
        liveObjectCount: synthetic ? 2 : 1,
        originalSize: FLORENCE_SOURCE_SIZE,
        sourceSha256: FLORENCE_SOURCE_SHA256,
        textSelection(queryBuffers, phrase) {
          const prediction = addFlorencePhotoPointing(queryBuffers, {
            sourceSize: FLORENCE_SOURCE_SIZE,
            sourceSha256: FLORENCE_SOURCE_SHA256,
            proposals: {boxes: propose ? [data.boxes[2]] : [], status: data.status},
            phrase,
            proposalObjectRows: propose ? Uint32Array.of(proposalObjectRow) : new Uint32Array()
          });
          addPointReferenceComparison(queryBuffers, prediction, reference, {
            metrics: queryBuffers.borrow(scores, 'point-metrics', metrics),
            pairCounts: queryBuffers.borrow(scores, 'point-counts', pairCounts),
            status: {complete: queryBuffers.borrow(scores, 'point-complete', complete)}
          });
          return prediction;
        }
      }));
      try {
        reference = normalReference;
        propose = true;
        for (const row of synthetic ? [1] : [0, 1, GPU_BACKGROUND_LABEL]) {
          proposalObjectRow = row;
          const answer = await scene.query.dispatch({
            name: 'findObjects',
            arguments: {text: 'chair'}
          });
          expect(answer).toMatchObject({
            value: {objects: row === 0 ? [{objectId: 0}] : []},
            status: {complete: Number(row === 0), unresolvedCount: Number(row !== 0)}
          });
          // The observed point is in the single reference pixel (3,3).
          const expected = row === 0 ? Uint32Array.of(1, 0, 0) : Uint32Array.of(0, 0, 1);
          expect(new Uint32Array(await scores.read(pairCounts))).toEqual(expected);
          expect(new Uint32Array(await scores.read(complete))).toEqual(
            Uint32Array.of(Number(row === 0))
          );
        }
        if (!synthetic) {
          reference = emptyReference;
          proposalObjectRow = 0;
          for (const hasPoint of [true, false]) {
            propose = hasPoint;
            const answer = await scene.query.dispatch({
              name: 'findObjects',
              arguments: {text: 'chair'}
            });
            expect(answer.status.complete).toBe(1);
            expect(new Uint32Array(await scores.read(pairCounts))).toEqual(
              Uint32Array.of(0, Number(hasPoint), 0)
            );
            expect(new Float32Array(await scores.read(metrics))).toEqual(
              hasPoint ? Float32Array.of(0, 0, 0) : Float32Array.of(1, 1, 1)
            );
            expect(new Uint32Array(await scores.read(complete))).toEqual(Uint32Array.of(1));
          }
        }
      } finally {
        scene.destroy();
      }
    }
  } finally {
    scores.destroy();
  }
}, 30_000);

it('counts a labelled chair without depth and keeps its 3D geometry unavailable', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {strideWords, flags, supportPixelCount} = BOX_LAYOUT;
  // The single labelled pixel is interior. Zero validity excludes it from the fit.
  const background = GPU_BACKGROUND_LABEL;
  const labels = Uint32Array.of(
    background,
    background,
    background,
    background,
    0,
    background,
    background,
    background,
    background
  );
  const scene = await runScene(device, buffers => ({
    kind: 'synthetic',
    size: {width: 3, height: 3},
    frame: {
      pointMap: buffers.view('points', 'float32x3', 9, new Float32Array(27)),
      labels: buffers.view('labels', 'uint32', 9, labels),
      depth: buffers.view('depth', 'float32', 9, new Float32Array(9)),
      normals: buffers.view('normals', 'float32x3', 9, new Float32Array(27)),
      rgb: buffers.view('rgb', 'uint32', 9, new Uint32Array(9)),
      validity: buffers.view('validity', 'uint32', 9, new Uint32Array(9))
    },
    classIds: buffers.view('classes', 'uint32', 2, Uint32Array.of(0, 1)),
    classes: {0: 'Chair', 1: 'Lamp'},
    nameObject: objectId => String(objectId)
  }));
  try {
    const fitted = scene.captures.snapshots.find(snapshot => snapshot.id === 'box-records')?.values;
    expect([fitted?.[supportPixelCount], fitted?.[strideWords + supportPixelCount]]).toEqual([
      0, 0
    ]);
    expect(Number(fitted?.[flags]) & GPU_OBJECT_BOX_FLAGS.occupied).toBe(
      GPU_OBJECT_BOX_FLAGS.occupied
    );
    expect(Number(fitted?.[strideWords + flags]) & GPU_OBJECT_BOX_FLAGS.occupied).toBe(0);
    expect(scene.boxes).toEqual([]);
    expect(await scene.query.dispatch({name: 'count', arguments: {class: 'Chair'}})).toMatchObject({
      value: 1,
      status: {complete: 1}
    });
    expect(await scene.query.dispatch({name: 'count', arguments: {class: 'Lamp'}})).toMatchObject({
      value: 0,
      status: {complete: 1}
    });
    const found = await scene.query.dispatch({name: 'findObjects', arguments: {class: 'Chair'}});
    if (found.name !== 'findObjects') throw new Error('Expected an object selection.');
    expect(found.value.objects.map(object => object.objectId)).toEqual([0]);
    expect(found.value.objects[0].geometryStatus).toBe('too-few-points');
    expect(found.value.objects[0].box).toBeUndefined();
  } finally {
    scene.destroy();
  }
}, 30_000);
