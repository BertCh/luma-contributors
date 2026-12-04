// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUClassificationAgreement} from '../../../src/dataframe-analysis/classification-agreement/index';
import {
  getGPUBinaryExtentAgreementParameterValues,
  getGPUObjectAgreementParameterValues,
  GPUBinaryExtentAgreement,
  GPUObjectAgreement,
  GPU_BINARY_EXTENT_AGREEMENT_MAXIMUM_CELL_MASS
} from '../../../src/gpu-spatial-analysis/object-agreement/index';
import {GPUPredictionReconciliation} from '../../../src/gpu-spatial-analysis/prediction-reconciliation/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createReconciliationProps} from '../prediction-reconciliation/prediction-reconciliation-fixture';
import {
  BINARY_AGREEMENT_LABELS,
  computeBinaryExtentOracle,
  computeObjectAgreementOracle,
  computePairIoU,
  OBJECT_AGREEMENT_CASES,
  OBJECT_AGREEMENT_SCENE,
  type ObjectAgreementScene
} from './object-agreement-oracle';

const GUARD = 979;
const TOLERANCE = 2e-6;
const WORDS_PER_ROW = {
  uint32: 1,
  uint32x2: 2,
  uint32x3: 3,
  float32: 1,
  float32x2: 2,
  float32x3: 3
};
type TestFormat = keyof typeof WORDS_PER_ROW;
type Score = ReturnType<typeof computeObjectAgreementOracle>;

const WITHHELD: Score = {counts: [0, 0, 0], metrics: [NaN, NaN], complete: 0};

function createTestGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];

  function allocate<Format extends TestFormat>(
    format: Format,
    length: number,
    values?: Float32Array | Uint32Array
  ) {
    const words = length * WORDS_PER_ROW[format];
    const isFloat = format.startsWith('float32');
    // Empty views start immediately after the one-word prefix.
    const allocationWords = words === 0 ? 1 : words + 2;
    const allocation = isFloat
      ? new Float32Array(allocationWords)
      : new Uint32Array(allocationWords);
    allocation.fill(GUARD);
    if (values) allocation.set(values, 1);
    const buffer = device.createBuffer({
      data: allocation,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const imported = importGraphBuffer(graph, `score-test-${buffers.length}`, buffer, format);
    const view = graph.createDataView(imported.buffer, {format, length, byteOffset: 4});
    return {
      view,
      buffer,
      write(newValues: Float32Array | Uint32Array) {
        expect(newValues.length).toBe(words);
        allocation.set(newValues, 1);
        buffer.write(allocation);
      }
    };
  }

  function destroy() {
    for (const buffer of buffers) buffer.destroy();
  }

  function createObjectOutput() {
    const counts = allocate('uint32x3', 1);
    const metrics = allocate('float32x2', 1);
    const complete = allocate('uint32', 1);
    return {
      output: {counts: counts.view, metrics: metrics.view, status: {complete: complete.view}},
      async compare(expected: Score) {
        expect(await readUint32(counts.buffer)).toEqual([GUARD, ...expected.counts, GUARD]);
        expect(await readUint32(complete.buffer)).toEqual([GUARD, expected.complete, GUARD]);
        await compareMetrics(metrics.buffer, expected.metrics);
      }
    };
  }

  return {graph, allocate, destroy, createObjectOutput};
}

async function compareMetrics(buffer: Buffer, expected: readonly number[]) {
  const actual = await readFloat32(buffer);
  expect(actual).toHaveLength(expected.length + 2);
  expect(actual[0]).toBe(GUARD);
  expect(actual.at(-1)).toBe(GUARD);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index + 1], `metric ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index + 1]), `metric ${index}`).toBe(true);
      expect(Math.abs(actual[index + 1] - value), `metric ${index}`).toBeLessThanOrEqual(TOLERANCE);
    }
  }
}

function thresholdValues(threshold: number) {
  return getGPUObjectAgreementParameterValues({intersectionOverUnionThreshold: threshold});
}

it('reduces a fixed match capacity across two workgroups and clears stale replay results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, destroy, createObjectOutput} = createTestGraph(device);
  const capacity = 260;
  try {
    const matches = allocate('uint32', capacity);
    const validity = allocate('uint32', capacity);
    const overlap = allocate('float32x3', capacity);
    const summary = allocate('uint32x3', 1);
    const complete = allocate('uint32', 1);
    const parameters = allocate('float32', 1);
    const {output, compare} = createObjectOutput();
    graph.add(
      new GPUObjectAgreement({
        reconciliation: {
          prediction: {matchRows: matches.view, validity: validity.view, metrics: overlap.view},
          summary: {counts: summary.view},
          status: {complete: complete.view}
        },
        parameters: parameters.view,
        output
      })
    );
    const compiled = graph.compile();
    try {
      function upload(scene: ObjectAgreementScene, threshold = 0.5) {
        // Inactive slots contain plausible matches. Only the validity port masks them.
        const matchRows = new Uint32Array(capacity).fill(0);
        matchRows.fill(0xffffffff, 0, scene.prediction.length);
        const metrics = new Float32Array(capacity * 3).fill(1);
        for (const [predictionRow, referenceRow] of scene.pairs) {
          matchRows[predictionRow] = referenceRow;
          metrics[predictionRow * 3 + 2] = computePairIoU(
            scene.prediction[predictionRow],
            scene.reference[referenceRow]
          );
        }
        const mask = new Uint32Array(capacity).fill(1, 0, scene.prediction.length);
        matches.write(matchRows);
        validity.write(mask);
        overlap.write(metrics);
        summary.write(
          Uint32Array.of(
            scene.pairs.length,
            scene.reference.length - scene.pairs.length,
            scene.prediction.length - scene.pairs.length
          )
        );
        parameters.write(thresholdValues(threshold));
        complete.write(Uint32Array.of(1));
        return metrics;
      }

      const lastGroup: ObjectAgreementScene = {
        prediction: Array.from({length: capacity}, (_, row) => [row, row + 1] as const),
        reference: [
          [0, 1],
          [259, 260]
        ],
        pairs: [
          [0, 0],
          [259, 1]
        ]
      };
      for (const scene of [lastGroup, ...OBJECT_AGREEMENT_CASES.map(fixture => fixture.scene)]) {
        upload(scene);
        submitGraph(device, compiled);
        await compare(computeObjectAgreementOracle(scene, scene.prediction.length, 0.5));
      }
      const scene = OBJECT_AGREEMENT_SCENE;
      async function replayCertified(threshold = 0.5) {
        const metrics = upload(scene, threshold);
        submitGraph(graph.device, compiled);
        await compare(computeObjectAgreementOracle(scene, scene.prediction.length, threshold));
        return metrics;
      }

      await replayCertified(0.75);
      complete.write(Uint32Array.of(0));
      submitGraph(device, compiled);
      await compare(WITHHELD);

      await replayCertified();
      summary.write(Uint32Array.of(3, 2, 2)); // The readable match list still contains four matches.
      submitGraph(device, compiled);
      await compare(WITHHELD);

      const metrics = await replayCertified();
      metrics[2] = NaN;
      overlap.write(metrics);
      submitGraph(device, compiled);
      await compare(WITHHELD);

      await replayCertified();
      parameters.write(Float32Array.of(Infinity));
      submitGraph(device, compiled);
      await compare(WITHHELD);

      parameters.write(thresholdValues(0.5));
      submitGraph(device, compiled);
      await compare(computeObjectAgreementOracle(scene, scene.prediction.length, 0.5));
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});

it('scores empty prediction views at the end of their buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, destroy, createObjectOutput} = createTestGraph(device);
  try {
    const {output, compare} = createObjectOutput();
    const summary = allocate('uint32x3', 1, Uint32Array.of(0, 1, 0));
    graph.add(
      new GPUObjectAgreement({
        reconciliation: {
          prediction: {
            matchRows: allocate('uint32', 0).view,
            metrics: allocate('float32x3', 0).view,
            validity: allocate('uint32', 0).view
          },
          summary: {counts: summary.view},
          status: {complete: allocate('uint32', 1, Uint32Array.of(1)).view}
        },
        parameters: allocate('float32', 1, thresholdValues(0.5)).view,
        output
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      await compare({counts: [0, 0, 1], metrics: [0, 0], complete: 1});
      summary.write(Uint32Array.of(0, 0, 0));
      submitGraph(device, compiled);
      await compare({counts: [0, 0, 0], metrics: [0, NaN], complete: 1});
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});

it('scores the live reconciliation outputs in the same command graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, destroy, createObjectOutput} = createTestGraph(device);
  const scene = OBJECT_AGREEMENT_SCENE;
  try {
    const count = allocate('uint32', 1, Uint32Array.of(scene.prediction.length));
    const props = createReconciliationProps(
      {
        prediction: scene.prediction.map(([first, end]) => [first, 0, end, 1]),
        reference: scene.reference.map(([first, end]) => [first, 0, end, 1]),
        predictionForReference: scene.reference.map(
          (_, row) => scene.pairs.find(([, referenceRow]) => referenceRow === row)?.[0]
        )
      },
      (_name, format, length, values) => allocate(format, length, values).view,
      (_name, format, length) => allocate(format, length).view
    );
    graph.add(new GPUPredictionReconciliation({...props, predictionCount: count.view}));
    const {output, compare} = createObjectOutput();
    graph.add(
      new GPUObjectAgreement({
        reconciliation: props.output,
        parameters: allocate('float32', 1, thresholdValues(0.5)).view,
        output
      })
    );
    const compiled = graph.compile();
    try {
      for (const live of [6, 2, 0, 7, 6]) {
        count.write(Uint32Array.of(live));
        submitGraph(device, compiled);
        await compare(
          live > scene.prediction.length ? WITHHELD : computeObjectAgreementOracle(scene, live, 0.5)
        );
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});

it('switches the binary event class on replay and propagates agreement incompleteness', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, destroy} = createTestGraph(device);
  try {
    const {reference, prediction, weights} = BINARY_AGREEMENT_LABELS;
    const rowCount = reference.length;
    const referenceLabels = allocate('uint32', rowCount, Uint32Array.from(reference));
    const predictedLabels = allocate('uint32', rowCount, Uint32Array.from(prediction));
    const mask = allocate('uint32', rowCount, new Uint32Array(rowCount).fill(1));
    const agreement = {
      confusionMatrix: allocate('float32', 4).view,
      support: allocate('float32', 2).view,
      precision: allocate('float32', 2).view,
      recall: allocate('float32', 2).view,
      f1: allocate('float32', 2).view,
      intersectionOverUnion: allocate('float32', 2).view,
      validity: allocate('uint32', 2).view,
      overallAccuracy: allocate('float32', 1).view,
      kappa: allocate('float32', 1).view,
      status: {
        complete: allocate('uint32', 1).view,
        invalidCount: allocate('uint32', 1).view,
        validCount: allocate('uint32', 1).view,
        code: allocate('uint32', 1).view
      }
    };
    graph.add(
      new GPUClassificationAgreement({
        columns: {
          referenceLabels: {values: referenceLabels.view},
          predictedLabels: {values: predictedLabels.view}
        },
        mask: mask.view,
        weights: allocate('float32', rowCount, Float32Array.from(weights)).view,
        classOrder: [9, 4],
        output: agreement
      })
    );
    const metrics = allocate('float32x2', 1);
    const complete = allocate('uint32', 1);
    const eventClass = allocate('uint32', 1);
    graph.add(
      new GPUBinaryExtentAgreement({
        uint32Parameters: eventClass.view,
        agreement,
        output: {metrics: metrics.view, status: {complete: complete.view}}
      })
    );
    const compiled = graph.compile();
    try {
      const allRows = [1, 1, 1, 1, 1, 1, 1];
      const frames = [
        {positiveClassIndex: 0, rows: allRows, complete: 1},
        {positiveClassIndex: 1, rows: allRows, complete: 1},
        {positiveClassIndex: 0, rows: allRows, complete: 1},
        // Event predicted without observations, background only, then no eligible cells.
        {positiveClassIndex: 0, rows: [0, 0, 0, 0, 1, 0, 0], complete: 1},
        {positiveClassIndex: 0, rows: [0, 0, 0, 0, 0, 1, 0], complete: 1},
        {positiveClassIndex: 0, rows: [0, 0, 0, 0, 0, 0, 0], complete: 1},
        {positiveClassIndex: 0, rows: allRows, complete: 1},
        {positiveClassIndex: 0, rows: allRows, complete: 0}
      ];
      for (const frame of frames) {
        mask.write(Uint32Array.from(frame.rows));
        eventClass.write(
          getGPUBinaryExtentAgreementParameterValues({
            positiveClassIndex: frame.positiveClassIndex
          })
        );
        if (!frame.complete) {
          predictedLabels.write(Uint32Array.of(99, ...prediction.slice(1)));
        }
        submitGraph(device, compiled);
        const expected = frame.complete
          ? computeBinaryExtentOracle(
              reference,
              prediction,
              frame.positiveClassIndex === 0 ? 9 : 4,
              weights.map((weight, index) => weight * frame.rows[index])
            )
          : [NaN, NaN];
        await compareMetrics(metrics.buffer, expected);
        expect(await readUint32(complete.buffer)).toEqual([GUARD, frame.complete, GUARD]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});

it('withholds invalid binary parameters and malformed certified tables on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, destroy} = createTestGraph(device);
  try {
    const sourceComplete = allocate('uint32', 1, Uint32Array.of(1));
    const confusionMatrix = allocate('float32', 4);
    const eventClass = allocate('uint32', 1);
    const metrics = allocate('float32x2', 1);
    const complete = allocate('uint32', 1);
    graph.add(
      new GPUBinaryExtentAgreement({
        uint32Parameters: eventClass.view,
        agreement: {confusionMatrix: confusionMatrix.view, status: {complete: sourceComplete.view}},
        output: {metrics: metrics.view, status: {complete: complete.view}}
      })
    );
    const compiled = graph.compile();
    try {
      const maximum = 2 ** 56;
      expect(GPU_BINARY_EXTENT_AGREEMENT_MAXIMUM_CELL_MASS).toBe(maximum);
      const firstAboveMaximum = maximum + 2 ** 33;
      const extreme = 2 ** 127;
      const acceptedCells = [maximum, maximum, 0, 0];
      // The malformed background cell does not participate in either score, but must be checked.
      const invalidFrames = [
        {index: 2, cells: acceptedCells},
        {index: 0, cells: [1, 1, 0, -1]},
        {index: 0, cells: [1, 1, 0, NaN]},
        {index: 0, cells: [1, 1, 0, Infinity]},
        {index: 0, cells: [firstAboveMaximum, 1, 0, 0]},
        {index: 0, cells: [extreme, extreme, 0, 0]}
      ];
      for (const frame of invalidFrames) {
        eventClass.write(Uint32Array.of(0));
        confusionMatrix.write(Float32Array.from(acceptedCells));
        submitGraph(device, compiled);
        await compareMetrics(metrics.buffer, [0.5, 0.5]);
        expect(await readUint32(complete.buffer)).toEqual([GUARD, 1, GUARD]);

        eventClass.write(Uint32Array.of(frame.index));
        confusionMatrix.write(Float32Array.from(frame.cells));
        submitGraph(device, compiled);
        await compareMetrics(metrics.buffer, [NaN, NaN]);
        expect(await readUint32(complete.buffer)).toEqual([GUARD, 0, GUARD]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});
