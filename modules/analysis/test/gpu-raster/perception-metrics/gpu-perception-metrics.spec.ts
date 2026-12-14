// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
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
  GPUPerceptionMaskLabelStack,
  MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO,
  type GPUPerceptionBoxRows,
  type GPUPerceptionDepthAlignment,
  type GPUPerceptionDepthBand
} from '../../../src/raster-analysis/perception-metrics/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createMetricFixtureRandom,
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
    // Exponent changes are exact for the nonzero scaled operands here. Twelve
    // f32 roundoffs cover the residuals, divisions, squares, reductions and root.
    const tolerance = 12 * 2 ** -24;
    for (const {id, predicted, expected} of cases) {
      const metrics = await rig.read(`${id}-metrics`);
      expect(metrics[3]).toBe(large);
      expect(metrics[3]).toBe(
        Math.fround(referenceDepth(predicted, expected, 'median').metrics[3])
      );
      const scores =
        id === 'overflowed-middle'
          ? [large / 2, large * Math.sqrt(5 / 8), 0]
          : referenceDepth(predicted, expected, 'median').metrics.slice(0, 3);
      for (const [index, name] of ['AbsRel', 'RMSE'].entries()) {
        expect(
          Math.abs(metrics[index] / scores[index] - 1),
          `${id} ${name}: received ${metrics[index]}, expected ${scores[index]}`
        ).toBeLessThanOrEqual(tolerance);
      }
      expect(metrics[2]).toBe(scores[2]);
      expect(await rig.read(`${id}-count`)).toEqual([predicted.length]);
      expect(await rig.read(`${id}-validity`)).toEqual([1]);
    }
    // With both references equal to L, the middle ratios are L and 2L.
    // At their midpoint 3L/2 the absolute errors are L/2 and L/4, so
    // the large reference divisions now contribute all of AbsRel.
    rig.write('overflowed-middle-reference', Float32Array.of(large, large));
    rig.submit();
    const [relative, rmse, delta, scale] = await rig.read('overflowed-middle-metrics');
    expect(Math.abs(relative / (3 / 8) - 1), 'large-reference AbsRel').toBeLessThanOrEqual(
      tolerance
    );
    expect(
      Math.abs(rmse / (large * Math.sqrt(5 / 32)) - 1),
      'large-reference RMSE'
    ).toBeLessThanOrEqual(tolerance);
    expect(delta).toBe(0);
    expect(scale).toBe((3 / 2) * large);
    expect(await rig.read('overflowed-middle-count')).toEqual([2]);
    expect(await rig.read('overflowed-middle-validity')).toEqual([1]);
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

    // Overlap gives the first point both planes, but leaves just plane zero
    // for the second point. Unscored first point must go to the back of the queue.
    masks[4] = 1;
    masks[6] = 1;
    masks[10] = 0;
    rig.write('compact-reference', Uint32Array.from(masks));
    rig.write('compact-complete', Uint32Array.of(1));
    setCount(2);
    scores.splice(0, 2, 0.95, 0.25);
    rig.write('compact-confidence', Float32Array.from(scores));
    rig.submit();
    await check(2, [1, 1, 1], 1);
    scores[0] = NaN;
    rig.write('compact-confidence', Float32Array.from(scores));
    rig.submit();
    await check(2, [2, 0, 0], 1);
    setCount(0);
    rig.submit();
    await check(0, [0, 0, 2], 1);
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
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'one-boundary-point',
        metric: 'points',
        width: 2,
        height: 1,
        reference: rig.upload('one-boundary-mask', 'uint32', [0, 1]),
        prediction: rig.upload('one-boundary-input', 'float32x3', [0.5 - 2 ** -25, 0, 1]),
        output: {
          metrics: rig.upload('one-boundary-metrics', 'float32x3', [91, 91, 91]),
          pairCounts: rig.upload('one-boundary-counts', 'uint32x3', [91, 91, 91])
        }
      })
    );
    rig.submit();
    expect(await rig.read('predicted-masks-planes')).toEqual([0, 1, 0, 0, 0, 1]);
    expect(await rig.read('slot-iou')).toEqual([0.5, 0]);
    expect(await rig.read('centre-counts')).toEqual([2, 1, 0]);
    expect(await rig.read('one-boundary-counts')).toEqual([0, 1, 1]);
    expect(await rig.read('one-boundary-metrics')).toEqual([0, 0, 0]);
    rig.write('one-boundary-input', Float32Array.of(0.5, 0, 1));
    rig.submit();
    expect(await rig.read('one-boundary-counts')).toEqual([1, 0, 0]);
    expect(await rig.read('one-boundary-metrics')).toEqual([1, 1, 1]);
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

it('admits an exact AP3D hit and rejects the next float32 threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const reference: ReferenceBox = {
      centerYaw: [0, 0, 0, 0],
      size: [1, 1, 3]
    };
    const prediction: ReferenceBox = {...reference, centerYaw: [0, 0, 1, 0]};
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'inclusive-ap',
        metric: 'boxes',
        prediction: uploadBoxes(rig, 'inclusive-prediction', [prediction]),
        reference: uploadBoxes(rig, 'inclusive-reference', [reference]),
        averagePrecision: {
          scores: rig.upload('inclusive-scores', 'float32', [1]),
          thresholds: rig.upload('inclusive-thresholds', 'float32', [0.5, 0.5 + 2 ** -24])
        },
        output: {
          iou: rig.upload('inclusive-iou', 'float32', [91]),
          averagePrecision: rig.upload('inclusive-ap', 'float32', [91, 91])
        }
      })
    );
    rig.submit();
    // Intersection is 2 cubic metres and union is 4 cubic metres.
    expect(await rig.read('inclusive-iou')).toEqual([0.5]);
    expect(await rig.read('inclusive-ap')).toEqual([1, 0]);
    const separation = Math.fround(45 / 7);
    for (const fixture of [
      {
        predictionHeight: 15,
        referenceHeight: 15,
        separation,
        threshold: Math.fround(0.4),
        step: 2 ** -25
      },
      {predictionHeight: 5, referenceHeight: 4, separation: 1.5, threshold: 0.5, step: 2 ** -24}
    ]) {
      const sharedHeight =
        (fixture.predictionHeight + fixture.referenceHeight) / 2 - fixture.separation;
      const exactIoU =
        sharedHeight / (fixture.predictionHeight + fixture.referenceHeight - sharedHeight);
      expect(exactIoU).toBeGreaterThanOrEqual(fixture.threshold);
      expect(exactIoU).toBeLessThan(fixture.threshold + fixture.step);
      rig.write('inclusive-prediction-center-yaw', Float32Array.of(0, 0, fixture.separation, 0));
      rig.write('inclusive-prediction-sizes', Float32Array.of(1, 1, fixture.predictionHeight));
      rig.write('inclusive-reference-sizes', Float32Array.of(1, 1, fixture.referenceHeight));
      rig.write(
        'inclusive-thresholds',
        Float32Array.of(fixture.threshold, fixture.threshold + fixture.step)
      );
      rig.submit();
      expect(await rig.read('inclusive-ap'), `threshold ${fixture.threshold}`).toEqual([1, 0]);
      expect(await rig.read('inclusive-iou'), `threshold ${fixture.threshold}`).toEqual([
        Math.fround(exactIoU)
      ]);
    }
  } finally {
    rig.destroy();
  }
});

it('retains the volume of an offset contained box in either matrix order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const boxes: ReferenceBox[] = [
      {centerYaw: [0, 0, 0, 0], size: [2 ** 26, 2 ** 26, 1]},
      {centerYaw: [2 ** 24, 0, 0, 0], size: [1, 1, 1]}
    ];
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'contained-box',
        metric: 'boxes',
        prediction: uploadBoxes(rig, 'contained-prediction', boxes),
        reference: uploadBoxes(rig, 'contained-reference', boxes),
        output: {
          iou: rig.upload('contained-iou', 'float32', [91, 91, 91, 91])
        }
      })
    );
    for (const center of [2 ** 24, 2 ** 25 - 16]) {
      rig.write('contained-prediction-center-yaw', Float32Array.of(0, 0, 0, 0, center, 0, 0, 0));
      rig.write('contained-reference-center-yaw', Float32Array.of(0, 0, 0, 0, center, 0, 0, 0));
      rig.submit();
      const values = await rig.read('contained-iou');
      expect([values[0], values[3]]).toEqual([1, 1]);
      // Unit intersection and a 2^52 union. Allow four binary32 roundoffs for area and division.
      const expected = 2 ** -52;
      for (const value of values.slice(1, 3)) {
        expect(value).toBeGreaterThan(0);
        expect(Math.abs(value / expected - 1)).toBeLessThanOrEqual(4 * 2 ** -24);
      }
    }
  } finally {
    rig.destroy();
  }
});

it('distinguishes packed normals on opposite sides of the strict 30 degree threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const predictions = [1, 0.5773502588272095, 0, 5, 2.886751413345337, 0];
    expect(
      [0, 3].map(offset => 3 * predictions[offset + 1] ** 2 < predictions[offset] ** 2)
    ).toEqual([true, false]);
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'strict-normals',
        metric: 'normals',
        prediction: {
          values: rig.upload('strict-prediction', 'float32x3', predictions)
        },
        reference: {
          values: rig.upload('strict-reference', 'float32x3', [1, 0, 0, 1, 0, 0])
        },
        output: denseOutput(rig, 'strict-normals')
      })
    );
    rig.submit();
    const metrics = await rig.read('strict-normals-metrics');
    expect(metrics.slice(1)).toEqual([0, 0, 0.5]);
    expect(await rig.read('strict-normals-count')).toEqual([2]);
    expect(await rig.read('strict-normals-validity')).toEqual([1]);
    for (const {prediction, cutoff, index} of [
      {
        prediction: [4, 0.7956494688987732, 0, 5, 0.9945618510246277, 0],
        cutoff: Math.PI / 16,
        index: 1
      },
      {
        prediction: [4, 1.656854271888733, 0, 5, 2.0710678100585938, 0],
        cutoff: Math.PI / 8,
        index: 2
      }
    ]) {
      const packed = Float32Array.from(prediction);
      const hits = [0, 3].filter(offset => packed[offset + 1] / packed[offset] < Math.tan(cutoff));
      expect(hits).toHaveLength(1);
      rig.write('strict-prediction', packed);
      rig.submit();
      expect(
        (await rig.read('strict-normals-metrics'))[index],
        `cutoff ${(cutoff * 180) / Math.PI}°`
      ).toBe(0.5);
      expect(await rig.read('strict-normals-count')).toEqual([2]);
      expect(await rig.read('strict-normals-validity')).toEqual([1]);
    }
  } finally {
    rig.destroy();
  }
});

it('fits least squares when independent normalization would erase both cross products', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const band = (id: string, values: readonly number[]): GPUPerceptionDepthBand => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: rig.upload(id, 'float32', values)}
    });
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'cross-scale',
        metric: 'depth',
        alignment: 'least-squares',
        prediction: band('cross-scale-prediction', [2 ** 50, 2 ** -110]),
        reference: band('cross-scale-reference', [2 ** -70, 2 ** 90]),
        output: denseOutput(rig, 'cross-scale')
      })
    );
    rig.submit();
    const [relative, rmse, delta, scale] = await rig.read('cross-scale-metrics');
    // Both products equal 2^-20 and the larger squared prediction is 2^100.
    expect(scale).toBe(2 ** -119);
    expect(relative).toBe(1);
    expect(delta).toBe(0);
    // Both absolute residuals round to their leading power of two. The smaller
    // normalized square rounds to zero, leaving a divide, square root and multiply.
    expect(Math.abs(rmse / (2 ** 90 / Math.SQRT2) - 1)).toBeLessThanOrEqual(5 * 2 ** -24);
    expect(await rig.read('cross-scale-count')).toEqual([2]);
    expect(await rig.read('cross-scale-validity')).toEqual([1]);
  } finally {
    rig.destroy();
  }
});

it('claims the last reference lane only once and clears the claim on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const references = new Array<number>(256).fill(0);
    references[255] = 1;
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'last-plane',
        metric: 'points',
        width: 1,
        height: 1,
        prediction: rig.upload('last-plane-predictions', 'float32x3', [0, 0, 0.9, 0, 0, 0.1]),
        reference: rig.upload('last-plane-references', 'uint32', references),
        output: {
          metrics: rig.upload('last-plane-metrics', 'float32x3', [91, 91, 91]),
          pairCounts: rig.upload('last-plane-counts', 'uint32x3', [91, 91, 91])
        }
      })
    );
    rig.submit();
    expect(await rig.read('last-plane-counts')).toEqual([1, 1, 255]);
    const [precision, recall, f1] = await rig.read('last-plane-metrics');
    expect([precision, recall]).toEqual([0.5, 1 / 256]);
    // One binary32 division, with up to 2.5 ULP error under WGSL.
    expect(Math.abs(f1 - 2 / 258)).toBeLessThanOrEqual(3 * 2 ** -31);
    rig.write('last-plane-references', new Uint32Array(256));
    rig.submit();
    expect(await rig.read('last-plane-counts')).toEqual([0, 2, 256]);
    expect(await rig.read('last-plane-metrics')).toEqual([0, 0, 0]);
  } finally {
    rig.destroy();
  }
});

it('replays a three-frame mask clip against a per-pixel exhaustive label oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const cellCount = 24;
    const objectCount = 256;
    const slots = [255, 2, 0];
    const random = createMetricFixtureRandom(0x51c55421);
    const foregroundValues = [NaN, Infinity, -Infinity, -1, 0, 2 ** -149, 2 ** -126, 0.5, 1, 1, 2];
    const examples = (frame: number) =>
      slots.map((slot, mask) => ({
        slot,
        name: `frame-${frame}-mask-${mask}`,
        logits: Float32Array.from(
          {length: cellCount},
          () => foregroundValues[Math.floor(random() * foregroundValues.length)]
        ),
        complete: 1
      }));
    const scenes = [examples(0), [], examples(2)];
    // Distinguish the inclusive smallest normal, the low-slot tie and the last slot.
    scenes[0][0].logits.set([2, 0.5, 2 ** -126]);
    scenes[0][1].logits.set([2, NaN, 0]);
    scenes[0][2].logits.set([0, 0.5, 2 ** -149]);
    const labels = rig.upload(
      'clip-labels',
      'uint32',
      Array<number>(cellCount * scenes.length).fill(99)
    );
    const inputComplete = rig.upload('clip-input-complete', 'uint32', [1]);
    rig.graph.add(
      new GPUPerceptionMaskLabelStack({
        id: 'clip',
        cellCount,
        objectCount,
        inputComplete,
        frames: scenes.map(masks =>
          masks.map(({slot, name, logits}) => ({
            slot,
            maskLogits: rig.upload(name, 'float32', Array.from(logits)),
            complete: rig.upload(`${name}-complete`, 'uint32', [1])
          }))
        ),
        output: {
          labels,
          status: {complete: rig.upload('clip-complete', 'uint32', [99])}
        }
      })
    );
    rig.graph.add(
      new GPUPerceptionLabelMaskStack({
        id: 'expand-clip',
        labels,
        objectCount,
        output: rig.upload(
          'clip-planes',
          'uint32',
          Array<number>(labels.length * objectCount).fill(99)
        )
      })
    );
    const compare = async (complete: number) => {
      const expected = scenes.flatMap(masks =>
        Array.from({length: cellCount}, (_, pixel) => {
          const usable = masks.filter(
            mask =>
              mask.complete === 1 &&
              Number.isFinite(mask.logits[pixel]) &&
              mask.logits[pixel] >= 2 ** -126
          );
          usable.sort(
            (left, right) => right.logits[pixel] - left.logits[pixel] || left.slot - right.slot
          );
          return usable[0]?.slot ?? GPU_BACKGROUND_LABEL;
        })
      );
      const expectedPlanes = Array.from({length: objectCount}, (_, slot) =>
        expected.map(label => Number(label === slot))
      ).flat();
      const actual = await Promise.all([
        rig.read('clip-labels'),
        rig.read('clip-planes'),
        rig.read('clip-complete')
      ]);
      expect(actual).toEqual([expected, expectedPlanes, [complete]]);
      return actual;
    };
    rig.submit();
    const first = await compare(1);
    expect(first[0].slice(0, 3)).toEqual([2, 0, 255]);
    expect(first[0].slice(cellCount, 2 * cellCount)).toEqual(
      Array<number>(cellCount).fill(GPU_BACKGROUND_LABEL)
    );

    const changed = scenes[0][1];
    changed.complete = 2;
    rig.write(`${changed.name}-complete`, Uint32Array.of(2));
    rig.submit();
    expect((await compare(0))[0][0]).toBe(255);

    const last = scenes[2][0];
    const previous = last.logits.slice();
    last.logits.fill(0);
    rig.write(last.name, last.logits);
    rig.write('clip-input-complete', Uint32Array.of(0));
    rig.submit();
    await compare(0);

    changed.complete = 1;
    rig.write(`${changed.name}-complete`, Uint32Array.of(1));
    last.logits.set(previous);
    rig.write(last.name, last.logits);
    rig.write('clip-input-complete', Uint32Array.of(1));
    rig.submit();
    expect(await compare(1)).toEqual(first);
  } finally {
    rig.destroy();
  }
});

it('compares packed rotated box pairs and binary mask IoU against independent float64 geometry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const random = createMetricFixtureRandom(0x449fa120);
    const boxes = (shift: number): ReferenceBox[] =>
      Array.from({length: 5}, () => ({
        centerYaw: [random() + shift, random() * 1.3, random() * 1.1, random() * 2 - 1].map(
          Math.fround
        ) as [number, number, number, number],
        size: [1.8 + random(), 0.8 + random(), 0.6 + random()].map(Math.fround) as [
          number,
          number,
          number
        ]
      }));
    const predictions = boxes(0.2);
    const references = boxes(-0.3);
    const matrix = predictions.flatMap(first =>
      references.map(second => referenceBoxIoU(first, second))
    );
    const ordered = [0, ...[...matrix].sort((first, second) => first - second), 1];
    const thresholds = ordered
      .slice(1)
      .flatMap((upper, index) =>
        upper - ordered[index] > 0.0002 ? [Math.fround((ordered[index] + upper) / 2)] : []
      );
    expect(thresholds.length).toBeGreaterThanOrEqual(20);
    const scores = predictions.map(() => Math.fround(random()));
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'seeded-boxes',
        metric: 'boxes',
        prediction: uploadBoxes(rig, 'seeded-prediction-boxes', predictions),
        reference: uploadBoxes(rig, 'seeded-reference-boxes', references),
        averagePrecision: {
          scores: rig.upload('seeded-box-scores', 'float32', scores),
          thresholds: rig.upload('seeded-box-thresholds', 'float32', thresholds)
        },
        output: {
          iou: rig.upload('seeded-box-iou', 'float32', Array<number>(25).fill(91)),
          averagePrecision: rig.upload(
            'seeded-box-ap',
            'float32',
            thresholds.map(() => 91)
          )
        }
      })
    );
    const cellCount = 7;
    const maskRows = () => Array.from({length: cellCount * 24}, () => (random() < 0.55 ? 0 : 7));
    const predictionMasks = maskRows();
    const referenceMasksRows = maskRows();
    predictionMasks.fill(0, 0, 7);
    referenceMasksRows.fill(0, 0, 7);
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'seeded-masks',
        metric: 'masks',
        cellCount,
        prediction: rig.upload('seeded-mask-prediction', 'uint32', predictionMasks),
        reference: rig.upload('seeded-mask-reference', 'uint32', referenceMasksRows),
        output: {
          iou: rig.upload('seeded-mask-iou', 'float32', Array<number>(24).fill(91))
        }
      })
    );
    rig.submit();
    // On these unit-scale, well-conditioned rectangles, allow 128 binary32 unit
    // roundoffs for trigonometry, clipping and area accumulation over up to eight vertices.
    expectMetrics(await rig.read('seeded-box-iou'), matrix, 128 * 2 ** -24);
    // The precision envelope sums at most 101 terms in [0,1]. Budget one
    // unit roundoff per addition and the remaining divisions after normalization.
    expectMetrics(
      await rig.read('seeded-box-ap'),
      referenceAP3D(predictions, references, scores, thresholds),
      110 * 2 ** -24
    );
    // Counts are exact integers through seven. WGSL division allows 2.5 ULP.
    expectMetrics(
      await rig.read('seeded-mask-iou'),
      referenceMasks(predictionMasks, referenceMasksRows, cellCount),
      5 * 2 ** -24
    );
  } finally {
    rig.destroy();
  }
});

it('matches float64 depth, normals and point scores across 24 seeded replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const rowCount = 6;
    const predictionDepth = rig.upload(
      'replay-depth-prediction',
      'float32',
      Array<number>(rowCount).fill(0)
    );
    const referenceDepthValues = rig.upload(
      'replay-depth-reference',
      'float32',
      Array<number>(rowCount).fill(0)
    );
    const validity = rig.upload(
      'replay-prediction-validity',
      'uint32',
      Array<number>(rowCount).fill(0)
    );
    const band = (
      values: GraphDataView<'float32'>,
      available?: GraphDataView<'uint32'>
    ): GPUPerceptionDepthBand => ({
      id: 'plane',
      format: 'float32',
      storage: {kind: 'buffer', values},
      validity: available
    });
    const alignments = ['none', 'median', 'least-squares'] as const;
    for (const alignment of alignments) {
      rig.graph.add(
        new GPUPerceptionMetrics({
          id: alignment,
          metric: 'depth',
          alignment,
          prediction: band(predictionDepth, validity),
          reference: band(referenceDepthValues),
          output: denseOutput(rig, alignment)
        })
      );
    }
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'replay-normal',
        metric: 'normals',
        prediction: {
          values: rig.upload(
            'replay-prediction-normals',
            'float32x3',
            Array<number>(3 * rowCount).fill(0)
          ),
          validity
        },
        reference: {
          values: rig.upload(
            'replay-reference-normals',
            'float32x3',
            Array<number>(3 * rowCount).fill(0)
          )
        },
        output: denseOutput(rig, 'replay-normal')
      })
    );
    const pointWidth = 3;
    const pointHeight = 2;
    const pointPrediction = rig.upload(
      'replay-point-prediction',
      'float32x3',
      Array<number>(15).fill(0)
    );
    const pointMasks = rig.upload('replay-point-masks', 'uint32', Array<number>(18).fill(0));
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'replay-point',
        metric: 'points',
        coordinateConvention: 'pixel-edge',
        width: pointWidth,
        height: pointHeight,
        prediction: pointPrediction,
        reference: pointMasks,
        output: {
          metrics: rig.upload('replay-point-metrics', 'float32x3', [91, 91, 91]),
          pairCounts: rig.upload('replay-point-counts', 'uint32x3', [91, 91, 91])
        }
      })
    );
    const random = createMetricFixtureRandom(0x9077bd5c);
    const pointRandom = createMetricFixtureRandom(0x6e5d2ea7);
    const cases = Array.from({length: 24}, (_, trial) => {
      const predicted = Float32Array.from({length: rowCount}, () => 0.5 + 3.5 * random());
      const factors = [0.41, 0.72, 0.99, 1.37, 1.89, 2.2];
      const expected = Float32Array.from(
        predicted,
        (value, index) => value * factors[(index + trial) % rowCount]
      );
      const available = Uint32Array.from({length: rowCount}, (_, index) =>
        Number(index < trial % 7)
      );
      const vector = () => Float32Array.from({length: 3 * rowCount}, () => 4 * random() - 2);
      const normalPrediction = vector();
      const normalReference = vector();
      if (trial > 1) {
        predicted[trial % rowCount] = [NaN, Infinity, -1, 0][trial % 4];
        normalPrediction[(trial % rowCount) * 3] = [NaN, Infinity, -1, 0][trial % 4];
      }
      return {
        predicted,
        expected,
        available,
        normalPrediction,
        normalReference,
        points: Float32Array.from(
          Array.from({length: 5}, (_, row) => [
            Math.floor(pointRandom() * 10) * 0.5 - 0.5,
            Math.floor(pointRandom() * 7) * 0.5 - 0.5,
            (trial + row) % 7 === 0 ? NaN : pointRandom()
          ]).flat()
        ),
        pointReferences: Uint32Array.from({length: 18}, () => Number(pointRandom() > 0.65))
      };
    });
    const replay = async ({
      predicted,
      expected,
      available,
      normalPrediction,
      normalReference,
      points,
      pointReferences
    }: (typeof cases)[number]) => {
      rig.write('replay-depth-prediction', predicted);
      rig.write('replay-depth-reference', expected);
      rig.write('replay-prediction-validity', available);
      rig.write('replay-prediction-normals', normalPrediction);
      rig.write('replay-reference-normals', normalReference);
      rig.write('replay-point-prediction', points);
      rig.write('replay-point-masks', pointReferences);
      rig.submit();
      const expectedOutputs = [
        ...alignments.map(id => ({
          id,
          reference: referenceDepth(
            Array.from(predicted),
            Array.from(expected),
            id,
            Array.from(available)
          )
        })),
        {
          id: 'replay-normal',
          reference: referenceNormals(
            Array.from(normalPrediction),
            Array.from(normalReference),
            Array.from(available)
          )
        }
      ];
      const pointResult = referencePoints(
        Array.from(points),
        Array.from(pointReferences),
        pointWidth,
        pointHeight
      );
      const [pointMetrics, pointCounts] = await Promise.all([
        rig.read('replay-point-metrics'),
        rig.read('replay-point-counts')
      ]);
      // Exact TP/FP/FN counts and one division per score (WGSL allows 2.5 ULP).
      expect(pointCounts).toEqual(pointResult.pairCounts);
      expectMetrics(pointMetrics, pointResult.metrics, 5 * 2 ** -24);
      const denseResults = await Promise.all(
        expectedOutputs.map(async ({id, reference}) => {
          const [metrics, count, valid] = await Promise.all([
            rig.read(`${id}-metrics`),
            rig.read(`${id}-count`),
            rig.read(`${id}-validity`)
          ]);
          expect(count).toEqual([reference.validCount]);
          expect(valid).toEqual([Number(reference.validCount > 0)]);
          if (!reference.validCount) {
            expect(metrics.every(Number.isNaN)).toBe(true);
          } else if (id === 'replay-normal') {
            // The input range is small and the normal length is rescaled. Allow
            // 32 f32 roundoffs of a half turn for dot, cross, atan2 and reduction.
            expectMetrics(metrics.slice(0, 1), reference.metrics.slice(0, 1), 32 * 2 ** -24 * 180);
            expectMetrics(metrics.slice(1), reference.metrics.slice(1), 5 * 2 ** -24);
          } else {
            // At most six terms per reduction. Allow 48 roundoffs across the fit,
            // residual, ratio and summary, with RMSE and scale bounded by 16 here.
            expectMetrics(metrics, reference.metrics, 48 * 2 ** -24 * 16);
            expectMetrics(metrics.slice(2, 3), reference.metrics.slice(2, 3), 5 * 2 ** -24);
          }
          return [metrics, count, valid];
        })
      );
      return {denseResults, pointMetrics, pointCounts};
    };
    const first = await replay(cases[5]);
    for (const scene of cases) await replay(scene);
    expect(await replay(cases[5])).toEqual(first);
  } finally {
    rig.destroy();
  }
}, 30_000);

it('keeps a unit least-squares fit at a depth of 2^127', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device);
  try {
    const band = (id: string): GPUPerceptionDepthBand => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: rig.upload(id, 'float32', [2 ** 127])}
    });
    rig.graph.add(
      new GPUPerceptionMetrics({
        id: 'unit-fit',
        metric: 'depth',
        alignment: 'least-squares',
        prediction: band('unit-prediction'),
        reference: band('unit-reference'),
        output: denseOutput(rig, 'unit-fit')
      })
    );
    rig.submit();
    expect(await rig.read('unit-fit-metrics')).toEqual([0, 0, 1, 1]);
    expect(await rig.read('unit-fit-count')).toEqual([1]);
    expect(await rig.read('unit-fit-validity')).toEqual([1]);
  } finally {
    rig.destroy();
  }
});
