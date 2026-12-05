// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPU_BACKGROUND_LABEL} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUObjectBoxes3D,
  GPU_OBJECT_BOX_RECORD_LAYOUT
} from '../../../src/pointcloud-analysis/object-boxes-3d/index';
import {
  getGPUPerceptionBoxRecordParameterValues,
  GPUPerceptionBoxRecordAdapter
} from '../../../src/pointcloud-analysis/perception-metrics-adapters/index';
import {
  computePerceptionHOTAOnCPU,
  GPUPerceptionLabelMaskStack,
  GPUPerceptionMetrics,
  MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO,
  type GPUPerceptionBoxRows,
  type GPUPerceptionDepthAlignment,
  type GPUPerceptionDepthBand
} from '../../../src/raster-analysis/perception-metrics/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  referenceAP3D,
  referenceBoxIoU,
  referenceCompactPoints,
  referenceDepth,
  referenceMasks,
  referenceNormals,
  referencePoints,
  type ReferenceBox
} from './perception-metrics-reference';

type Format = 'float32' | 'float32x3' | 'float32x4' | 'uint32' | 'uint32x3';
const GUARD = 0x44d311aa;
const WORD_BYTES = 4;

function createRig(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, {buffer: Buffer; format: Format; wordCount: number}>();
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function upload<StorageFormat extends Format>(
    name: string,
    format: StorageFormat,
    values: readonly number[]
  ): GraphDataView<StorageFormat> {
    const input = format.startsWith('float') ? Float32Array.from(values) : Uint32Array.from(values);
    const words = new Uint32Array(input.length + 2).fill(GUARD);
    words.set(new Uint32Array(input.buffer), 1);
    const buffer = device.createBuffer({
      data: words,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.set(name, {buffer, format, wordCount: input.length});
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const components = format.endsWith('x3') ? 3 : format.endsWith('x4') ? 4 : 1;
    return graph.createDataView(handle, {
      format,
      length: input.length / components,
      byteOffset: WORD_BYTES
    });
  }

  return {
    graph,
    upload,
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
    },
    async read(name: string): Promise<number[]> {
      const record = buffers.get(name);
      if (!record) throw new Error(`Missing test buffer ${name}`);
      const {buffer, format, wordCount} = record;
      const words = await readUint32(buffer);
      expect([words[0], words[wordCount + 1]], name).toEqual([GUARD, GUARD]);
      const data = format.startsWith('float') ? await readFloat32(buffer) : words;
      return data.slice(1, wordCount + 1);
    },
    write(name: string, values: Float32Array | Uint32Array) {
      const record = buffers.get(name);
      if (!record) throw new Error(`Missing test buffer ${name}`);
      record.buffer.write(values, WORD_BYTES);
    },
    destroy() {
      try {
        compiled?.destroy();
      } finally {
        for (const {buffer} of buffers.values()) buffer.destroy();
      }
    }
  };
}

type Rig = ReturnType<typeof createRig>;

function denseOutput(rig: Rig, id: string) {
  return {
    metrics: rig.upload(`${id}-metrics`, 'float32x4', [91, 92, 93, 94]),
    validCount: rig.upload(`${id}-count`, 'uint32', [97]),
    validity: rig.upload(`${id}-validity`, 'uint32', [98])
  };
}

function expectMetrics(actual: readonly number[], expected: readonly number[], tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(Number.isNaN(actual[index]), `entry ${index}`).toBe(true);
    } else {
      expect(Number.isFinite(actual[index]), `entry ${index}`).toBe(true);
      expect(Math.abs(actual[index] - expected[index]), `entry ${index}`).toBeLessThanOrEqual(
        tolerance
      );
    }
  }
}

it('evaluates depth with identity, median and least-squares alignment and clears stale validity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const fixtures = [
      {
        alignment: 'none',
        prediction: [1, 5, 4, 8, NaN, 7],
        reference: [2, 4, 5, 8, 4, 8],
        predictionValidity: [1, 1, 1, 0, 1, 1],
        referenceValidity: [1, 1, 1, 1, 1, 0]
      },
      ...(['median', 'least-squares'] as const).map(alignment => ({
        alignment,
        prediction: [1, 10, 2, 20, ...Array<number>(256).fill(1000)],
        reference: [8, 2, 4, 6, ...Array<number>(256).fill(2)],
        predictionValidity: [1, 1, 1, 1, ...Array<number>(256).fill(0)],
        referenceValidity: undefined
      }))
    ] satisfies {
      alignment: GPUPerceptionDepthAlignment;
      prediction: number[];
      reference: number[];
      predictionValidity: number[];
      referenceValidity?: number[];
    }[];
    for (const {
      alignment,
      prediction,
      reference,
      predictionValidity,
      referenceValidity
    } of fixtures) {
      const band = (
        name: string,
        values: number[],
        validity?: number[]
      ): GPUPerceptionDepthBand => ({
        id: name,
        format: 'float32',
        storage: {kind: 'buffer', values: rig.upload(name, 'float32', values)},
        validity: validity ? rig.upload(`${name}-validity`, 'uint32', validity) : undefined
      });
      rig.graph.add(
        new GPUPerceptionMetrics({
          id: alignment,
          metric: 'depth',
          alignment,
          prediction: band(`${alignment}-prediction`, prediction, predictionValidity),
          reference: band(`${alignment}-reference`, reference, referenceValidity),
          output: denseOutput(rig, alignment)
        })
      );
    }
    rig.submit();
    for (const {
      alignment,
      prediction,
      reference,
      predictionValidity,
      referenceValidity
    } of fixtures) {
      const expected = referenceDepth(
        prediction,
        reference,
        alignment,
        predictionValidity,
        referenceValidity
      );
      expectMetrics(await rig.read(`${alignment}-metrics`), expected.metrics, 2e-5);
      expect(await rig.read(`${alignment}-count`)).toEqual([expected.validCount]);
      expect(await rig.read(`${alignment}-validity`)).toEqual([1]);
    }

    expectMetrics([(await rig.read('median-metrics'))[3]], [1.15], 2e-6);
    rig.write('median-prediction-validity', new Uint32Array(260));
    rig.submit();
    expectMetrics(await rig.read('median-metrics'), [NaN, NaN, NaN, NaN], 0);
    expect(await rig.read('median-count')).toEqual([0]);
    expect(await rig.read('median-validity')).toEqual([0]);
  } finally {
    rig.destroy();
  }
});

it('publishes the finite depth median when one middle ratio overflows float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const large = 2 ** 127;
    const cases = [
      {id: 'overflowed-middle', predicted: [1, 0.5], expected: [1, large]},
      {id: 'ordered-overflow', predicted: [0.25, 1, 0.5, 1], expected: [large, 1, large, 3]}
    ];
    for (const {id, predicted, expected} of cases) {
      const band = (name: string, values: readonly number[]): GPUPerceptionDepthBand => ({
        id: name,
        format: 'float32',
        storage: {kind: 'buffer', values: rig.upload(name, 'float32', values)}
      });
      rig.graph.add(
        new GPUPerceptionMetrics({
          id,
          metric: 'depth',
          alignment: 'median',
          prediction: band(`${id}-prediction`, predicted),
          reference: band(`${id}-reference`, expected),
          output: denseOutput(rig, id)
        })
      );
    }
    rig.submit();
    for (const {id, predicted, expected} of cases) {
      const metrics = await rig.read(`${id}-metrics`);
      expect(metrics[3]).toBe(large);
      expect(metrics[3]).toBe(
        Math.fround(referenceDepth(predicted, expected, 'median').metrics[3])
      );
      expect(await rig.read(`${id}-count`)).toEqual([predicted.length]);
      expect(await rig.read(`${id}-validity`)).toEqual([1]);
    }
  } finally {
    rig.destroy();
  }
});

it('keeps the strict depth boundary in both directions without rounding a quotient', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const epsilon = 2 ** -23;
    const predicted = [1.25 + epsilon, 1 + epsilon, 1.25, 1];
    const expected = [1 + epsilon, 1.25 + epsilon, 1, 1.25];
    const band = (id: string, values: readonly number[]): GPUPerceptionDepthBand => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: rig.upload(id, 'float32', values)}
    });
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'depth-boundary',
        metric: 'depth',
        prediction: band('boundary-prediction', predicted),
        reference: band('boundary-reference', expected),
        output: denseOutput(rig, 'depth-boundary')
      })
    );
    rig.submit();
    const metrics = await rig.read('depth-boundary-metrics');
    expectMetrics(metrics, referenceDepth(predicted, expected).metrics, 2e-6);
    expect(metrics[2]).toBe(0.5);
    expect(await rig.read('depth-boundary-count')).toEqual([4]);
  } finally {
    rig.destroy();
  }
});

it('normalizes packed normals and reduces binary masks per instance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const normals = Array.from(
      new Float32Array([
        2,
        0,
        0,
        3 * Math.cos(Math.PI / 12),
        3 * Math.sin(Math.PI / 12),
        0,
        1e30 * Math.cos((25 * Math.PI) / 180),
        1e30 * Math.sin((25 * Math.PI) / 180),
        0,
        -7,
        0,
        0,
        0,
        4,
        0,
        0,
        0,
        0,
        1,
        0,
        0
      ])
    );
    const expectedNormals = [6, 0, 0, 4, 0, 0, 2, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, NaN, 0, 0];
    const normalValidity = [1, 1, 1, 1, 0, 1, 1];
    const expectedValidity = [1, 1, 1, 1, 1, 1, 1];
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'normals',
        metric: 'normals',
        missingPrediction: 'exclude',
        prediction: {
          values: rig.upload('normals-prediction', 'float32x3', normals),
          validity: rig.upload('normals-prediction-validity', 'uint32', normalValidity)
        },
        reference: {
          values: rig.upload('normals-reference', 'float32x3', expectedNormals),
          validity: rig.upload('normals-reference-validity', 'uint32', expectedValidity)
        },
        output: denseOutput(rig, 'normals')
      })
    );
    const predictionMasks = [1, 2, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0];
    const referenceMasksData = [0, 7, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0];
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'masks',
        metric: 'masks',
        cellCount: 4,
        prediction: rig.upload('masks-prediction', 'uint32', predictionMasks),
        reference: rig.upload('masks-reference', 'uint32', referenceMasksData),
        output: {iou: rig.upload('masks-iou', 'float32', [91, 92, 93])}
      })
    );

    rig.submit();
    const expected = referenceNormals(normals, expectedNormals, normalValidity, expectedValidity, {
      missingPrediction: 'exclude'
    });
    expectMetrics(await rig.read('normals-metrics'), expected.metrics, 2e-4);
    expect(await rig.read('normals-count')).toEqual([4]);
    expect(await rig.read('normals-validity')).toEqual([1]);
    expectMetrics(
      await rig.read('masks-iou'),
      referenceMasks(predictionMasks, referenceMasksData, 4),
      1e-6
    );

    rig.write('normals-reference-validity', new Uint32Array(7));
    rig.submit();
    expectMetrics(await rig.read('normals-metrics'), [NaN, NaN, NaN, NaN], 0);
    expect(await rig.read('normals-count')).toEqual([0]);
    expect(await rig.read('normals-validity')).toEqual([0]);
  } finally {
    rig.destroy();
  }
});

it('scores a normal refusal independently of the evaluation mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const rows = [1, 0, 0, 1, 0, 0, 1, 0, 0];
    const available = [1, 0, 1];
    const evaluated = [1, 1, 0];
    const prediction = {
      values: rig.upload('refusals-prediction', 'float32x3', rows),
      validity: rig.upload('refusals-availability', 'uint32', available)
    };
    const reference = {values: rig.upload('refusals-reference', 'float32x3', rows)};
    const mask = rig.upload('refusals-evaluation-mask', 'uint32', evaluated);
    for (const missingPrediction of ['penalize', 'exclude'] as const) {
      rig.graph.add(
        new GPUPerceptionMetrics({
          id: missingPrediction,
          metric: 'normals',
          prediction,
          reference,
          mask,
          missingPrediction: missingPrediction === 'penalize' ? undefined : missingPrediction,
          output: denseOutput(rig, missingPrediction)
        })
      );
    }
    rig.submit();
    const penalized = await rig.read('penalize-metrics');
    expectMetrics(penalized, [90, 0.5, 0.5, 0.5], 1e-6);
    expectMetrics(
      penalized,
      referenceNormals(rows, rows, available, undefined, {mask: evaluated}).metrics,
      1e-6
    );
    expect(await rig.read('penalize-count')).toEqual([2]);
    expect(await rig.read('penalize-validity')).toEqual([1]);
    expectMetrics(await rig.read('exclude-metrics'), [0, 1, 1, 1], 1e-6);
    expect(await rig.read('exclude-count')).toEqual([1]);
    expect(await rig.read('exclude-validity')).toEqual([1]);
  } finally {
    rig.destroy();
  }
});

it('greedily consumes each reference mask once and retains input order for equal signed-zero scores', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const prediction = [1.8, 0.3, 0.2, 0.4, 0.3, 0.9, 2, 0, 0.1, 0, 0, NaN];
    const masks = [1, 1, 0, 0, 1, 0, 0, 0];
    const addQuery = (
      id: string,
      points: readonly number[],
      references: readonly number[],
      width = 2,
      height = 2
    ) =>
      rig.graph.add(
        new GPUPerceptionMetrics({
          id,
          metric: 'points',
          width,
          height,
          coordinateConvention: 'pixel-edge',
          prediction: rig.upload(`${id}-predictions`, 'float32x3', points),
          reference: rig.upload(`${id}-references`, 'uint32', references),
          output: {
            metrics: rig.upload(`${id}-metrics`, 'float32x3', [91, 91, 91]),
            pairCounts: rig.upload(`${id}-counts`, 'uint32x3', [99, 99, 99])
          }
        })
      );
    addQuery('points', prediction, masks);
    addQuery('empty', [], []);
    addQuery('prediction-only', [0, 0, 1], []);
    addQuery('reference-only', [], masks);
    const secondRowPoints = [1.6, 1.2, 0.9, 1.6, 0.2, 0.8];
    const secondRowMask = [0, 0, 0, 0, 1, 0];
    addQuery('second-row', secondRowPoints, secondRowMask, 3, 2);
    const checkQuery = async (
      id: string,
      points: readonly number[],
      references: readonly number[],
      width = 2,
      height = 2
    ) => {
      const expected = referencePoints(points, references, width, height);
      expectMetrics(await rig.read(`${id}-metrics`), expected.metrics, 1e-6);
      expect(await rig.read(`${id}-counts`)).toEqual(expected.pairCounts);
    };

    rig.submit();
    await checkQuery('points', prediction, masks);
    await checkQuery('empty', [], []);
    await checkQuery('prediction-only', [0, 0, 1], []);
    await checkQuery('reference-only', [], masks);
    await checkQuery('second-row', secondRowPoints, secondRowMask, 3, 2);
    expect(await rig.read('second-row-counts')).toEqual([1, 1, 0]);
    const replay = [1.8, 0.3, -0, 0.4, 0.3, +0, -0.1, 0, -1, 0, 0, NaN];
    rig.write('points-predictions', Float32Array.from(replay));
    rig.submit();
    await checkQuery('points', replay, masks);
    expect(await rig.read('points-counts')).toEqual([2, 1, 0]);
  } finally {
    rig.destroy();
  }
});

it('scores only live compact pointing rows after a two-to-one replay at capacity 300', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const capacity = 300;
    const width = 3;
    const height = 2;
    const masks = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0];
    const references = rig.upload('compact-reference', 'uint32', masks);
    const scores = Array<number>(capacity).fill(NaN);
    scores[0] = 0.25;
    scores[1] = 0.95;
    scores[capacity - 1] = 0.9;
    const confidence = rig.upload('compact-confidence', 'float32', scores);
    const status = {
      count: rig.upload('compact-count', 'uint32', [2]),
      complete: rig.upload('compact-complete', 'uint32', [1]),
      requiredCount: rig.upload('compact-required', 'uint32', [2]),
      overflow: rig.upload('compact-overflow', 'uint32', [0])
    };
    const conventions = [
      {id: 'pixel-centre', first: [-0.5, 0, 0.9, 0.9], second: [0.5, 1, 0.1, 0.1]},
      {id: 'pixel-edge', first: [0.5, 0.5, 0.9, 0.9], second: [1, 1.5, 0.1, 0.1]}
    ] as const;
    const inputs = conventions.map(({id, first, second}) => {
      const points = Array<number>(4 * capacity).fill(0);
      points.splice(0, 8, ...first, ...second);
      points.splice(4 * (capacity - 1), 4, ...second);
      rig.graph.add(
        new GPUPerceptionMetrics({
          id,
          metric: 'points',
          width,
          height,
          reference: references,
          compactPrediction: {
            points: rig.upload(`${id}-points`, 'float32x4', points),
            confidence,
            coordinateConvention: id,
            status
          },
          output: {
            metrics: rig.upload(`${id}-metrics`, 'float32x3', [91, 92, 93]),
            pairCounts: rig.upload(`${id}-counts`, 'uint32x3', [97, 98, 99]),
            status: {complete: rig.upload(`${id}-complete`, 'uint32', [99])}
          }
        })
      );
      return {id, points};
    });
    const check = async (liveCount: number, pairCounts: number[], complete: number) => {
      for (const {id, points} of inputs) {
        const expected = referenceCompactPoints(
          points,
          scores,
          liveCount,
          masks,
          width,
          height,
          id
        );
        expectMetrics(await rig.read(`${id}-metrics`), expected.metrics, 1e-6);
        expect(await rig.read(`${id}-counts`)).toEqual(pairCounts);
        expect(await rig.read(`${id}-complete`)).toEqual([complete]);
      }
    };
    const setCount = (count: number, requiredCount = count) => {
      rig.write('compact-count', Uint32Array.of(count));
      rig.write('compact-required', Uint32Array.of(requiredCount));
    };

    rig.submit();
    await check(2, [2, 0, 0], 1);
    // As in the producer, old coordinates and confidence stay untouched outside the new prefix.
    setCount(1);
    rig.submit();
    await check(1, [1, 0, 1], 1);

    // All 300 declared live rows count, including unscored rows and the duplicate at row 299.
    setCount(capacity);
    rig.submit();
    await check(capacity, [2, 298, 0], 1);
    setCount(capacity + 1);
    rig.submit();
    await check(capacity + 1, [2, 298, 0], 0);

    setCount(1, 2);
    rig.write('compact-overflow', Uint32Array.of(1));
    rig.submit();
    await check(1, [1, 0, 1], 0);
    setCount(1);
    rig.write('compact-overflow', Uint32Array.of(0));
    rig.write('compact-complete', Uint32Array.of(0));
    rig.submit();
    await check(1, [1, 0, 1], 0);
  } finally {
    rig.destroy();
  }
});

function uploadBoxes(rig: Rig, id: string, boxes: readonly ReferenceBox[]): GPUPerceptionBoxRows {
  return {
    centerYaw: rig.upload(
      `${id}-center-yaw`,
      'float32x4',
      boxes.flatMap(box => [...box.centerYaw])
    ),
    size: rig.upload(
      `${id}-sizes`,
      'float32x3',
      boxes.flatMap(box => [...box.size])
    ),
    sceneIds: boxes.some(box => box.sceneId !== undefined)
      ? rig.upload(
          `${id}-scenes`,
          'uint32',
          boxes.map(box => box.sceneId ?? 0xffffffff)
        )
      : undefined
  };
}

it('clips rotated 3D boxes and computes 101-point score-ranked AP per IoU threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const cube: ReferenceBox = {centerYaw: [0, 0, 0, 0], size: [2, 2, 2]};
    const geometry: ReferenceBox[] = [
      {...cube, centerYaw: [0, 0, 0, Math.fround(Math.PI / 4)]},
      {...cube, centerYaw: [0, 0, 1, Math.fround(Math.PI / 4)]},
      {...cube, centerYaw: [2, 0, 0, 0]},
      {...cube, centerYaw: [0, 0, 2, 0]},
      {...cube, size: [1, 1, 1]},
      {...cube, size: [0, 1, 1]}
    ];
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'geometry',
        metric: 'boxes',
        prediction: uploadBoxes(rig, 'geometry-prediction', geometry),
        reference: uploadBoxes(rig, 'geometry-reference', [cube]),
        output: {
          iou: rig.upload(
            'geometry-iou',
            'float32',
            geometry.map(() => 91)
          )
        }
      })
    );
    const reference: ReferenceBox[] = [
      {...cube, sceneId: 1},
      {...cube, sceneId: 2},
      {...cube, sceneId: 2, size: [0, 2, 2]}
    ];
    const prediction: ReferenceBox[] = [
      {...cube, centerYaw: [0, 0, 1, 0], sceneId: 2},
      reference[0],
      {...cube, sceneId: 3},
      reference[0],
      {...cube, sceneId: 0xffffffff}
    ];
    const thresholds = Array.from(Float32Array.of(0.3, 0.5, 1));
    const scores = [0.6, 0.8, 0.95, 0.7, 1];
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'boxes',
        metric: 'boxes',
        prediction: uploadBoxes(rig, 'box-prediction', prediction),
        reference: uploadBoxes(rig, 'box-reference', reference),
        averagePrecision: {
          scores: rig.upload('box-scores', 'float32', scores),
          thresholds: rig.upload('box-thresholds', 'float32', thresholds)
        },
        output: {
          iou: rig.upload('box-iou', 'float32', Array<number>(15).fill(91)),
          averagePrecision: rig.upload('box-ap', 'float32', [91, 92, 93])
        }
      })
    );

    rig.submit();
    expectMetrics(
      await rig.read('geometry-iou'),
      geometry.map(box => referenceBoxIoU(box, cube)),
      3e-6
    );
    const pairIoUs = await rig.read('box-iou');
    expectMetrics(
      pairIoUs,
      prediction.flatMap(box => reference.map(expected => referenceBoxIoU(box, expected))),
      3e-6
    );
    expectMetrics(
      await rig.read('box-ap'),
      referenceAP3D(prediction, reference, scores, thresholds),
      2e-6
    );
    // Caller-side readback of the compact pair metric supplies a TrackEval similarity.
    const overlaps = [{referenceIds: [22], predictionIds: [5], similarities: [pairIoUs[1]]}];
    expect(computePerceptionHOTAOnCPU(overlaps, [0.3, 0.5]).hota).toBe(0.5);

    const replayThresholds = [0.125, NaN, 0];
    rig.write('box-thresholds', Float32Array.from(replayThresholds));
    rig.submit();
    expectMetrics(
      await rig.read('box-ap'),
      referenceAP3D(prediction, reference, scores, replayThresholds),
      2e-6
    );
  } finally {
    rig.destroy();
  }
});

it('resolves AP ties and precision envelopes, honors reference yaw and enforces the box aspect limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const cube = (x: number): ReferenceBox => ({centerYaw: [x, 0, 0, 0], size: [2, 2, 2]});
    const rectangle: ReferenceBox = {centerYaw: [0, 0, 0, 0], size: [4, 2, 1]};
    const rotated: ReferenceBox = {...rectangle, centerYaw: [0, 0, 0, Math.fround(Math.PI / 2)]};
    const thin: ReferenceBox = {centerYaw: [0, 0, 0, 0], size: [1e30, 1e-20, 1]};
    const atLimit: ReferenceBox = {
      ...thin,
      size: [MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO, 1, 1]
    };
    const elevate = (box: ReferenceBox): ReferenceBox => ({...box, centerYaw: [0, 0, 0.5, 0]});
    const cases = [
      {id: 'iou-tie', prediction: [cube(0), cube(-1)], reference: [cube(-1), cube(1)], expected: 1},
      {
        id: 'envelope',
        prediction: [cube(100), cube(0), cube(10)],
        reference: [cube(0), cube(10)],
        expected: 2 / 3
      },
      {id: 'reference-yaw', prediction: [rectangle], reference: [rotated], expected: 1},
      {id: 'over-aspect-limit', prediction: [thin], reference: [elevate(thin)], expected: NaN},
      {id: 'at-aspect-limit', prediction: [atLimit], reference: [elevate(atLimit)], expected: 1}
    ];
    const thresholds = [Math.fround(0.3)];
    const rankedScores = (count: number) => Array.from({length: count}, (_, rank) => 1 - rank / 4);
    for (const {id, prediction, reference} of cases) {
      rig.graph.add(
        new GPUPerceptionMetrics({
          id,
          metric: 'boxes',
          prediction: uploadBoxes(rig, `${id}-prediction`, prediction),
          reference: uploadBoxes(rig, `${id}-reference`, reference),
          averagePrecision: {
            scores: rig.upload(`${id}-scores`, 'float32', rankedScores(prediction.length)),
            thresholds: rig.upload(`${id}-thresholds`, 'float32', thresholds)
          },
          output: {
            iou: rig.upload(
              `${id}-iou`,
              'float32',
              Array<number>(prediction.length * reference.length).fill(91)
            ),
            averagePrecision: rig.upload(`${id}-ap`, 'float32', [99])
          }
        })
      );
    }
    rig.submit();
    for (const {id, prediction, reference, expected} of cases) {
      const actual = await rig.read(`${id}-ap`);
      expectMetrics(actual, [expected], 2e-6);
      expectMetrics(
        actual,
        referenceAP3D(prediction, reference, rankedScores(prediction.length), thresholds),
        2e-6
      );
    }
    expectMetrics(await rig.read('iou-tie-iou'), [1 / 3, 1 / 3, 1, 0], 2e-6);
    expectMetrics(await rig.read('reference-yaw-iou'), [1 / 3], 2e-6);
    expectMetrics(await rig.read('reference-yaw-iou'), [referenceBoxIoU(rectangle, rotated)], 2e-6);
    expectMetrics(await rig.read('over-aspect-limit-iou'), [NaN], 0);
    expectMetrics(await rig.read('at-aspect-limit-iou'), [1 / 3], 2e-6);
  } finally {
    rig.destroy();
  }
});

it('publishes zero AP for missing predictions and NaN for empty or invalid references', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const box: ReferenceBox = {centerYaw: [0, 0, 0, 0.4], size: [2, 2, 2]};
    const addAP = (id: string, prediction: ReferenceBox[], reference: ReferenceBox[]) =>
      rig.graph.add(
        new GPUPerceptionMetrics({
          id,
          metric: 'boxes',
          prediction: uploadBoxes(rig, `${id}-prediction`, prediction),
          reference: uploadBoxes(rig, `${id}-reference`, reference),
          averagePrecision: {
            scores: rig.upload(
              `${id}-scores`,
              'float32',
              prediction.map(() => 1)
            ),
            thresholds: rig.upload(`${id}-thresholds`, 'float32', [1])
          },
          output: {
            iou: rig.upload(
              `${id}-iou`,
              'float32',
              Array<number>(prediction.length * reference.length).fill(91)
            ),
            averagePrecision: rig.upload(`${id}-ap`, 'float32', [99])
          }
        })
      );
    addAP('no-prediction', [], [box]);
    addAP('no-reference', [box], []);
    addAP('invalid-reference', [box], [{...box, size: [-1, 2, 2]}]);
    addAP('identical-rotated', [box], [box]);

    rig.submit();
    expect(await rig.read('no-prediction-ap')).toEqual([0]);
    expectMetrics(await rig.read('no-reference-ap'), [NaN], 0);
    expectMetrics(await rig.read('invalid-reference-ap'), [NaN], 0);
    expectMetrics(await rig.read('invalid-reference-iou'), [NaN], 0);
    expect(await rig.read('identical-rotated-iou')).toEqual([1]);
    expect(await rig.read('identical-rotated-ap')).toEqual([1]);
  } finally {
    rig.destroy();
  }
});

it('expands slot labels for mask IoU and scores packed points at integer-centre boundaries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const predictionLabels = [GPU_BACKGROUND_LABEL, 0, 1];
    const referenceLabels = [0, 0, GPU_BACKGROUND_LABEL];
    const expand = (id: string, labels: number[]) => {
      const output = rig.upload(`${id}-planes`, 'uint32', Array<number>(6).fill(99));
      rig.graph.add(
        new GPUPerceptionLabelMaskStack({
          id,
          labels: rig.upload(`${id}-labels`, 'uint32', labels),
          objectCount: 2,
          output
        })
      );
      return output;
    };
    const prediction = expand('predicted-masks', predictionLabels);
    const reference = expand('reference-masks', referenceLabels);
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'slot-iou',
        metric: 'masks',
        cellCount: 3,
        prediction,
        reference,
        output: {iou: rig.upload('slot-iou', 'float32', [99, 99])}
      })
    );
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'centre-points',
        metric: 'points',
        width: 3,
        height: 1,
        reference: prediction,
        prediction: rig.upload('centre-points', 'float32x3', [
          0.5,
          0,
          0.6,
          1.5,
          0,
          0.5,
          0.5 - 2 ** -25,
          0,
          0.9
        ]),
        output: {
          metrics: rig.upload('centre-metrics', 'float32x3', [99, 99, 99]),
          pairCounts: rig.upload('centre-counts', 'uint32x3', [99, 99, 99])
        }
      })
    );
    rig.submit();
    expect(await rig.read('predicted-masks-planes')).toEqual([0, 1, 0, 0, 0, 1]);
    expect(await rig.read('slot-iou')).toEqual([0.5, 0]);
    expect(await rig.read('centre-counts')).toEqual([2, 1, 0]);
  } finally {
    rig.destroy();
  }
});

it('scores two fitted non-cubic v1 boxes through the GPU adapter and AP3D', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const grid = {width: 6, height: 4};
    const pointCount = grid.width * grid.height;
    const labels = Array<number>(pointCount).fill(GPU_BACKGROUND_LABEL);
    const pointMap = Array<number>(pointCount * 3).fill(0);
    const validity = Array<number>(pointCount).fill(0);
    let pixel = 1;
    for (const [object, halfX, halfZ] of [
      [0, 2, 0.5],
      [1, 0.5, 2]
    ]) {
      for (const signX of [-1, 1]) {
        for (const signY of [-1, 1]) {
          for (const signZ of [-1, 1]) {
            labels[pixel] = object;
            validity[pixel] = 1;
            pointMap[3 * pixel] = 9 + signX * halfX;
            pointMap[3 * pixel + 1] = 7 + signY;
            pointMap[3 * pixel + 2] = 12 + signZ * halfZ;
            pixel++;
          }
        }
      }
    }
    const boxes = rig.upload(
      'fitted-records',
      'uint32',
      Array<number>(2 * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords).fill(99)
    );
    rig.graph.add(
      new GPUObjectBoxes3D({
        grid,
        objectCount: 2,
        up: [0, -1, 0],
        lowerPercentile: 0,
        upperPercentile: 1,
        labels: rig.upload('fit-labels', 'uint32', labels),
        pointMap: rig.upload('fit-point-map', 'float32x3', pointMap),
        validity: rig.upload('fit-validity', 'uint32', validity),
        output: {boxes}
      })
    );
    const frame = {origin: [8, 4, 10], up: [0, -1, 0], horizontalX: [0, 0, 1]} as const;
    const parameters = rig.upload(
      'box-frame',
      'float32',
      Array.from(getGPUPerceptionBoxRecordParameterValues(frame))
    );
    const converted = {
      centerYaw: rig.upload('converted-centers', 'float32x4', Array<number>(8).fill(99)),
      size: rig.upload('converted-sizes', 'float32x3', Array<number>(6).fill(99)),
      confidence: rig.upload('converted-confidence', 'float32', [99, 99]),
      validity: rig.upload('converted-validity', 'uint32', [99, 99])
    };
    rig.graph.add(new GPUPerceptionBoxRecordAdapter({boxes, parameters, output: converted}));
    const singleRow = <RowFormat extends Format>(view: GraphDataView<RowFormat>, row: number) =>
      rig.graph.createDataView(view.buffer, {
        format: view.format,
        length: 1,
        byteOffset: view.byteOffset + row * view.byteStride
      });
    const boxRow = (row: number) => ({
      centerYaw: singleRow(converted.centerYaw, row),
      size: singleRow(converted.size, row)
    });
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'fitted-ap',
        metric: 'boxes',
        prediction: boxRow(0),
        reference: boxRow(1),
        averagePrecision: {
          scores: singleRow(converted.confidence, 0),
          thresholds: rig.upload('fitted-thresholds', 'float32', [0.1, 0.2])
        },
        output: {
          iou: rig.upload('fitted-iou', 'float32', [99]),
          averagePrecision: rig.upload('fitted-ap', 'float32', [99, 99])
        }
      })
    );
    rig.submit();
    expect(await rig.read('converted-validity')).toEqual([1, 1]);
    const centers = await rig.read('converted-centers');
    expectMetrics(centers.slice(0, 3), [2, -1, -3], 2e-5);
    expectMetrics(centers.slice(4, 7), [2, -1, -3], 2e-5);
    // The first fitter heading is camera +X. In the scoring frame that is -Y.
    expectMetrics([Math.cos(centers[3]), Math.sin(centers[3])], [0, -1], 2e-5);
    const sizes = await rig.read('converted-sizes');
    for (const sizeOffset of [0, 3]) {
      expectMetrics(
        sizes.slice(sizeOffset, sizeOffset + 2).sort((left, right) => left - right),
        [1, 4],
        2e-5
      );
      expectMetrics([sizes[sizeOffset + 2]], [2], 2e-5);
    }
    // Both boxes have volume 8. Their crossed 4-by-1 footprints overlap on area 1
    // at common height 2, giving intersection volume 2 and union volume 14.
    expectMetrics(await rig.read('fitted-iou'), [1 / 7], 3e-6);
    expect(await rig.read('fitted-ap')).toEqual([1, 0]);

    rig.write('box-frame', getGPUPerceptionBoxRecordParameterValues({...frame, up: [0, 1, 0]}));
    rig.submit();
    expect(await rig.read('converted-validity')).toEqual([0, 0]);
    expectMetrics(await rig.read('converted-confidence'), [NaN, NaN], 0);
    expectMetrics(await rig.read('fitted-ap'), [NaN, NaN], 0);
  } finally {
    rig.destroy();
  }
});
