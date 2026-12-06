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
import {GPUPerceptionMetrics} from '../../../modules/analysis/src/raster-analysis/perception-metrics/index';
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
import {SceneBuffers, submitGraph as submitSceneGraph} from '../ask-the-scene/src/scene-buffers';
import {loadMolmoReferenceAnswer, type MolmoReferenceEntry} from './src/reference-loader';
import {createObliqueOriginAP3DFixture} from './ap3d-box-fixture';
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
    const adapted = adaptMolmoBoxForAP3D(box, frame, 'parameters');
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

it('scores binary32-identical geometry at threshold one and overwrites AP for either empty route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new SceneBuffers(device, 'ap3d-pose-and-empty');
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
    // This positive control uses an origin exactly representable by the resident pose.
    const frame = createAP3DGravityFrame([0, -1, 0], [0, -1, 0]);
    const records = new Uint32Array(layout.strideWords);
    records[layout.status] = GPU_OBJECT_BOX_STATUS.ok;
    const fitted = new Float32Array(records.buffer);
    fitted.set([0, -2, 2], layout.center);
    fitted.set([0.125, 0.125, 0.125], layout.size);
    fitted.set([0, -1, 0], layout.up);
    fitted[layout.confidence] = 0.75;
    const sourceBox = {
      mm_ix: 0,
      depth: 2,
      center_2d: [1, 1],
      camera_center: [0, -2, 2],
      size: [0.125, 0.125, 0.125],
      rotation: [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
      ]
    } as const;
    const referenceBox = adaptMolmoBoxForAP3D(sourceBox, frame);
    if (referenceBox.status !== 'usable')
      throw new Error('Expected the reference cube to be usable.');
    const reference = {
      centerYaw: buffers.view(
        'reference-center',
        'float32x4',
        1,
        Float32Array.from(referenceBox.box.centerYaw)
      ),
      size: buffers.view('reference-size', 'float32x3', 1, Float32Array.from(referenceBox.box.size))
    };
    const pose = packAP3DCameraToGravity(frame);
    const cameraToGravity = buffers.view('camera-to-gravity', 'float32', pose.length, pose);
    const thresholds = buffers.view('threshold', 'float32', 1, Float32Array.of(1));
    const center = buffers.view('center', 'float32x4', 1);
    const iou = buffers.view('iou', 'float32', 1, Float32Array.of(-1));
    const ap = buffers.view('ap', 'float32', 1, Float32Array.of(-1));
    const scores = buffers.view('score', 'float32', 1);
    const predictedSize = buffers.view('size', 'float32x3', 1);
    addAP3DBoxComparison(buffers.graph, {
      id: 'identical',
      boxes: buffers.view('fitter-box', 'uint32', records.length, records),
      cameraToGravity,
      reference,
      thresholds,
      prediction: {
        centerYaw: center,
        size: predictedSize,
        scores,
        status: buffers.view('status', 'uint32', 1)
      },
      output: {iou, averagePrecision: ap}
    });
    // The packed pose is also the one obtained from this half-ULP origin.
    // Reuse the resident rows to pin the known precision edge at threshold one.
    const halfUlpFrame = createAP3DGravityFrame([0, -1, 0], [0, -(1 + 2 ** -24), 0]);
    expect(packAP3DCameraToGravity(halfUlpFrame)).toEqual(pose);
    const halfUlpReference = adaptMolmoBoxForAP3D(sourceBox, halfUlpFrame);
    if (halfUlpReference.status !== 'usable') throw new Error('Expected a usable reference.');
    expect(halfUlpReference.box.centerYaw).toEqual([0, 2, 1 - 2 ** -24, 0]);
    const halfUlpIoU = buffers.view('half-ulp-iou', 'float32', 1, Float32Array.of(-1));
    const halfUlpAP = buffers.view('half-ulp-ap', 'float32', 1, Float32Array.of(-1));
    buffers.graph.add(
      new GPUPerceptionMetrics({
        id: 'ap3d-half-ulp-reference',
        metric: 'boxes',
        prediction: {centerYaw: center, size: predictedSize},
        reference: {
          centerYaw: buffers.view(
            'half-ulp-center',
            'float32x4',
            1,
            Float32Array.from(halfUlpReference.box.centerYaw)
          ),
          size: reference.size
        },
        averagePrecision: {scores, thresholds},
        output: {iou: halfUlpIoU, averagePrecision: halfUlpAP}
      })
    );
    const noBoxes = buffers.view('no-boxes', 'uint32', 0);
    const emptyThresholds = buffers.view('empty-threshold', 'float32', 1, Float32Array.of(0.5));
    const emptyResults = [];
    for (const route of ['legacy', 'parameterized']) {
      const averagePrecision = buffers.view(`${route}-ap`, 'float32', 1, Float32Array.of(123));
      emptyResults.push(averagePrecision);
      const shared = {
        id: route,
        boxes: noBoxes,
        reference,
        thresholds: emptyThresholds,
        output: {iou: buffers.view(`${route}-iou`, 'float32', 0), averagePrecision}
      };
      const rows = {
        centerYaw: buffers.view(`${route}-center`, 'float32x4', 0),
        size: buffers.view(`${route}-size`, 'float32x3', 0)
      };
      if (route === 'legacy') {
        addAP3DBoxComparison(buffers.graph, {
          ...shared,
          cameraToGravity,
          prediction: {
            ...rows,
            scores: buffers.view('none-scores', 'float32', 0),
            status: buffers.view('none-status', 'uint32', 0)
          }
        });
      } else {
        const parameters = getGPUPerceptionBoxRecordParameterValues(frame);
        addAP3DBoxComparison(buffers.graph, {
          ...shared,
          parameters: buffers.view('parameters', 'float32', parameters.length, parameters),
          prediction: {
            ...rows,
            confidence: buffers.view('none-confidence', 'float32', 0),
            validity: buffers.view('none-validity', 'uint32', 0)
          }
        });
      }
    }
    compiled = await buffers.graph.compileAsync();
    await submitSceneGraph(device, compiled);
    // Every input and the expected signed-axis result is exactly representable after pose packing.
    expect(Array.from(new Float32Array(await buffers.read(center)), value => value + 0)).toEqual([
      0, 2, 1, 0
    ]);
    expect(Array.from(new Float32Array(await buffers.read(center)), value => value + 0)).toEqual(
      Array.from(new Float32Array(await buffers.read(reference.centerYaw)), value => value + 0)
    );
    expect(new Float32Array(await buffers.read(iou))).toEqual(Float32Array.of(1));
    expect(new Float32Array(await buffers.read(ap))).toEqual(Float32Array.of(1));
    const [shiftedIoU] = new Float32Array(await buffers.read(halfUlpIoU));
    // The coincident footprints cancel. For height 1/8 and gap 2^-24, overlap
    // divided by union is (h-gap)/(h+gap). Scaling and both lengths are exact
    // in f32. The first division may err by 2.5 ULP below one. Its residual is
    // computed with the exact split product, so correcting that quotient incurs
    // less than one ULP from dividing the small residual and rounding the sum.
    const gap = 2 ** -24;
    expect(Math.abs(shiftedIoU - (0.125 - gap) / (0.125 + gap))).toBeLessThanOrEqual(
      2.5 * 2 ** -24
    );
    expect(new Float32Array(await buffers.read(halfUlpAP))).toEqual(Float32Array.of(0));
    for (const result of emptyResults)
      expect(new Float32Array(await buffers.read(result))).toEqual(Float32Array.of(0));
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('scores identical small cubes at their oblique scoring origin on the parameterized route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    const {records, frame, reference} = createObliqueOriginAP3DFixture();
    const cpu = adaptMolmoBoxForAP3D(reference, frame, 'parameters');
    if (cpu.status !== 'usable') throw new Error('Expected a usable reference.');
    // All three binary32 center coordinates equal the packed origin, so every
    // component of the difference is exactly zero before any dot product.
    expect(cpu.box.centerYaw.slice(0, 3)).toEqual([0, 0, 0]);
    const parameters = getGPUPerceptionBoxRecordParameterValues(frame);
    const resident = buffers.view('resident-center', 'float32x4', 1);
    const iou = buffers.view('iou', 'float32', 1, Float32Array.of(-1));
    const averagePrecision = buffers.view('ap', 'float32', 1, Float32Array.of(-1));
    const validity = buffers.view('validity', 'uint32', 1, Uint32Array.of(0xdeadbeef));
    addAP3DBoxComparison(buffers.graph, {
      boxes: buffers.view('fit', 'uint32', records.length, records),
      parameters: buffers.view('parameters', 'float32', parameters.length, parameters),
      prediction: {
        centerYaw: resident,
        size: buffers.view('resident-size', 'float32x3', 1),
        confidence: buffers.view('confidence', 'float32', 1),
        validity
      },
      reference: {
        centerYaw: buffers.view(
          'reference-center',
          'float32x4',
          1,
          Float32Array.from(cpu.box.centerYaw)
        ),
        size: buffers.view('reference-size', 'float32x3', 1, Float32Array.from(cpu.box.size))
      },
      thresholds: buffers.view('threshold', 'float32', 1, Float32Array.of(1)),
      output: {iou, averagePrecision}
    });
    compiled = await buffers.graph.compileAsync();
    await submitSceneGraph(device, compiled);
    expect(new Uint32Array(await buffers.read(validity))).toEqual(Uint32Array.of(1));
    expect(
      Array.from(new Float32Array(await buffers.read(resident)).subarray(0, 3), value => value + 0)
    ).toEqual([0, 0, 0]);
    expect(new Float32Array(await buffers.read(iou))).toEqual(Float32Array.of(1));
    expect(new Float32Array(await buffers.read(averagePrecision))).toEqual(Float32Array.of(1));
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});
