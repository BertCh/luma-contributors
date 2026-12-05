// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_BACKGROUND_LABEL,
  pixelCentreToEdge
} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  GPUObjectBoxes3D,
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS
} from '../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {getGPUPerceptionBoxRecordParameterValues} from '../../../modules/analysis/src/pointcloud-analysis/perception-metrics-adapters/index';
import {
  readFloat32,
  readUint32,
  requireTestDevice,
  submitGraph
} from '../../../modules/analysis/src/testing/index';
import {
  adaptMolmoBoxForAP3D,
  adaptObjectBoxForAP3D,
  createAP3DGravityFrame,
  packAP3DCameraToGravity
} from './src/ap3d-box-adapter';
import {addAP3DBoxComparison, GPU_AP3D_BOX_STATUS} from './src/gpu-ap3d-box-adapter';
import {loadMolmoReferenceAnswer, type MolmoReferenceEntry} from './src/reference-loader';
import {selectMolmoReferenceQuestion} from './src/reference-evaluation';

it('fits labeled points, adapts the resident v1 records and scores them against Molmo box rows', async () => {
  const frame = createAP3DGravityFrame([1, 0, 0], [1, 2, 3]);
  const cameraCenter = [7, -3, 7];
  const centerEdge = [pixelCentreToEdge(4), pixelCentreToEdge(2)];
  const dimensions = [4, 2, 1];
  const wire = {
    type: 'text',
    text: 'Synthetic cameras and perpendicular boxes',
    mediaOrder: ['synthetic-boxes'],
    multi_modal: [
      {
        type: 'bounding_boxes_3d',
        coordinates: [
          {
            mm_ix: 0,
            center_2d: centerEdge,
            center: cameraCenter,
            depth: 7,
            size: dimensions,
            rotation: [
              [0, 1, 0],
              [0, 0, 1],
              [1, 0, 0]
            ]
          },
          {
            mm_ix: 0,
            center_2d: centerEdge,
            center: cameraCenter,
            depth: 7,
            size: dimensions,
            rotation: [
              [0, 1, 0],
              [-1, 0, 0],
              [0, 0, 1]
            ]
          }
        ]
      }
    ]
  };
  const entry: MolmoReferenceEntry = {
    media: 'synthetic-boxes',
    kind: 'image',
    width: 10,
    height: 5,
    mediaOrder: wire.mediaOrder,
    sha256: '0'.repeat(64),
    answer: 'answers/000001.json',
    mediaLoadSeconds: 0,
    questions: [
      {
        capability: 'boxes_3d',
        expectedType: 'bounding_boxes_3d',
        promptTemplate: 'Find both boxes.',
        media: wire.mediaOrder,
        point: null,
        status: 'grounded',
        elementStart: 0,
        elementCount: 1,
        seconds: 0
      }
    ]
  };
  const document = await loadMolmoReferenceAnswer(
    new Blob([JSON.stringify(wire)], {type: 'application/json'}),
    entry
  );
  const question = selectMolmoReferenceQuestion(entry, document, 0);
  expect(question.complete).toBe(true);
  const element = question.elements[0];
  if (element?.type !== 'bounding_boxes_3d') throw new Error('fixture must supply Molmo box rows');
  const referenceRows = element.coordinates.map(box => {
    const adapted = adaptMolmoBoxForAP3D(box, frame);
    if (adapted.status !== 'usable') throw new Error(`synthetic reference is ${adapted.status}`);
    return adapted.box;
  });

  const width = 10;
  const height = 5;
  const objectCount = 2;
  const labels = new Uint32Array(width * height).fill(GPU_BACKGROUND_LABEL);
  const validity = new Uint32Array(labels.length);
  const points = new Float32Array(labels.length * 3);
  // Camera right is gravity +Z. For the first box, camera forward spans 4 m
  // and camera down spans 1 m. For the second box those horizontal spans swap.
  for (let object = 0; object < objectCount; object++) {
    for (let corner = 0; corner < 8; corner++) {
      const pixel = (object + 1) * width + corner + 1;
      labels[pixel] = object;
      validity[pixel] = 1;
      points.set(
        [
          cameraCenter[0] + (corner & 1 ? 1 : -1),
          cameraCenter[1] + (corner & 2 ? 1 : -1) * (object === 0 ? 0.5 : 2),
          cameraCenter[2] + (corner & 4 ? 1 : -1) * (object === 0 ? 2 : 0.5)
        ],
        pixel * 3
      );
    }
  }

  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function upload<Format extends 'uint32' | 'float32' | 'float32x3' | 'float32x4'>(
    id: string,
    format: Format,
    data: Uint32Array | Float32Array,
    length: number
  ) {
    const buffer = device.createBuffer({
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length})};
  }

  try {
    const words = objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords;
    const boxes = upload('fitter-boxes', 'uint32', new Uint32Array(words), words);
    const validityPort = upload('validity', 'uint32', validity, labels.length);
    graph.add(
      new GPUObjectBoxes3D({
        grid: {width, height},
        objectCount,
        up: frame.up,
        lowerPercentile: 0,
        upperPercentile: 1,
        labels: upload('labels', 'uint32', labels, labels.length).view,
        pointMap: upload('point-map', 'float32x3', points, labels.length).view,
        validity: validityPort.view,
        output: {boxes: boxes.view}
      })
    );
    const frameValues = getGPUPerceptionBoxRecordParameterValues(frame);
    const parameters = upload('scoring-frame', 'float32', frameValues, frameValues.length);
    const centerYaw = upload(
      'center-yaw',
      'float32x4',
      new Float32Array(4 * objectCount),
      objectCount
    );
    const size = upload('size', 'float32x3', new Float32Array(3 * objectCount), objectCount);
    const scores = upload('scores', 'float32', new Float32Array(objectCount), objectCount);
    const status = upload('adapter-status', 'uint32', new Uint32Array(objectCount), objectCount);
    const iou = upload('iou', 'float32', new Float32Array(4), 4);
    const averagePrecision = upload('ap3d', 'float32', new Float32Array(2), 2);
    addAP3DBoxComparison(graph, {
      boxes: boxes.view,
      parameters: parameters.view,
      prediction: {
        centerYaw: centerYaw.view,
        size: size.view,
        confidence: scores.view,
        validity: status.view
      },
      reference: {
        centerYaw: upload(
          'reference-centers',
          'float32x4',
          Float32Array.from(referenceRows.flatMap(box => [...box.centerYaw])),
          objectCount
        ).view,
        size: upload(
          'reference-sizes',
          'float32x3',
          Float32Array.from(referenceRows.flatMap(box => [...box.size])),
          objectCount
        ).view
      },
      thresholds: upload('thresholds', 'float32', Float32Array.of(0.5, 0.75), 2).view,
      output: {iou: iou.view, averagePrecision: averagePrecision.view}
    });
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readUint32(status.buffer)).toEqual([1, 1]);
    expect(await readFloat32(size.buffer)).toEqual([4, 1, 2, 4, 1, 2]);
    const centers = await readFloat32(centerYaw.buffer);
    expect(centers.slice(0, 3)).toEqual([4, 5, 6]);
    expect(centers.slice(4, 7)).toEqual([4, 5, 6]);
    const overlaps = await readFloat32(iou.buffer);
    // Perpendicular boxes intersect in a 1 × 1 footprint and 2 m of height.
    // Union volume is 8 + 8 − 2 = 14. The wrong vertical axis gives 1/3.
    [1, 1 / 7, 1 / 7, 1].forEach((value, pair) => expect(overlaps[pair]).toBeCloseTo(value, 5));
    expect(await readFloat32(averagePrecision.buffer)).toEqual([1, 1]);

    validity.fill(0, 2 * width + 1, 2 * width + 9);
    validityPort.buffer.write(validity);
    submitGraph(device, compiled, undefined);
    expect(await readUint32(status.buffer)).toEqual([1, 0]);
    const replayIoU = await readFloat32(iou.buffer);
    expect(replayIoU.slice(2).every(Number.isNaN)).toBe(true);
    expect(Number.isNaN((await readFloat32(scores.buffer))[1])).toBe(true);
    // Recall reaches 0.5, so samples 0 through 50 have unit precision.
    for (const value of await readFloat32(averagePrecision.buffer))
      expect(value).toBeCloseTo(51 / 101, 6);

    parameters.buffer.write(
      getGPUPerceptionBoxRecordParameterValues(createAP3DGravityFrame([0, -1, 0]))
    );
    submitGraph(device, compiled, undefined);
    expect(await readUint32(status.buffer)).toEqual([0, 0]);
    expect((await readFloat32(iou.buffer)).every(Number.isNaN)).toBe(true);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});

it('retains the legacy comparison ABI and scores antiparallel vertical axes as the same box', async () => {
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const records = new Uint32Array(layout.strideWords);
  const values = new Float32Array(records.buffer);
  records[layout.status] = GPU_OBJECT_BOX_STATUS.partial;
  values.set([0, 0, 2], layout.center);
  values.set([4, 2, 1], layout.size);
  values.set([0, 1, 0], layout.up);
  values[layout.confidence] = 0.75;
  const frame = createAP3DGravityFrame([0, -1, 0]);
  const cpu = adaptObjectBoxForAP3D(records, 0, frame);
  if (cpu.status !== 'usable')
    throw new Error('the antiparallel box must have a yaw-only representation');
  expect(cpu.box.centerYaw.map(value => value + 0)).toEqual([0, 2, 0, 0]);
  expect(cpu.box.size).toEqual([4, 1, 2]);

  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function upload<Format extends 'uint32' | 'float32' | 'float32x3' | 'float32x4'>(
    id: string,
    format: Format,
    data: Uint32Array | Float32Array,
    length = 1
  ) {
    const buffer = device.createBuffer({
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length})};
  }
  try {
    const pose = packAP3DCameraToGravity(frame);
    const centerYaw = upload('center-yaw', 'float32x4', new Float32Array(4));
    const size = upload('size', 'float32x3', new Float32Array(3));
    const scores = upload('scores', 'float32', new Float32Array(1));
    const status = upload('status', 'uint32', new Uint32Array(1));
    const iou = upload('iou', 'float32', new Float32Array(1));
    const ap = upload('ap', 'float32', new Float32Array(1));
    addAP3DBoxComparison(graph, {
      boxes: upload('boxes', 'uint32', records, records.length).view,
      cameraToGravity: upload('pose', 'float32', pose, pose.length).view,
      prediction: {
        centerYaw: centerYaw.view,
        size: size.view,
        scores: scores.view,
        status: status.view
      },
      reference: {
        centerYaw: upload('reference-center', 'float32x4', Float32Array.from(cpu.box.centerYaw))
          .view,
        size: upload('reference-size', 'float32x3', Float32Array.from(cpu.box.size)).view
      },
      thresholds: upload('thresholds', 'float32', Float32Array.of(0.75)).view,
      output: {iou: iou.view, averagePrecision: ap.view}
    });
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readUint32(status.buffer)).toEqual([GPU_AP3D_BOX_STATUS.partial]);
    expect((await readFloat32(centerYaw.buffer)).map(value => value + 0)).toEqual(
      cpu.box.centerYaw.map(value => value + 0)
    );
    expect(await readFloat32(size.buffer)).toEqual([...cpu.box.size]);
    expect(await readFloat32(scores.buffer)).toEqual([0.75]);
    expect(await readFloat32(iou.buffer)).toEqual([1]);
    expect(await readFloat32(ap.buffer)).toEqual([1]);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});
