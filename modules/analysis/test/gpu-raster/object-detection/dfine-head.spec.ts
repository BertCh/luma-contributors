// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getDFineObjectDetectionHeadWeightLayout} from '../../../src/raster-analysis/object-detection/dfine/dfine-head-parameters';
import {GPUDFineObjectDetectionHead} from '../../../src/raster-analysis/object-detection/dfine/gpu-d-fine-object-detection-head';
import {GPUDFineObjectDetectionHeadOperation} from '../../../src/raster-analysis/object-detection/dfine/gpu-d-fine-object-detection-head-operation';
import {getGPUImageObjectDetectionParameterValues} from '../../../src/raster-analysis/object-detection/object-detection-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {
  DFINE_COLLAPSED_WORLD_GRID,
  DFINE_TEST_GRID,
  makeDFineHeadInputs,
  makeDFineHeadWeights,
  makeSaturatedDFineHeadInputs,
  referenceDFineHead
} from './dfine-head-reference';

const CLASS_COUNT = 2;
const STATUS_NAMES = ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'] as const;

function expectDetections(
  expected: ReturnType<typeof referenceDFineHead>,
  boxes: ArrayLike<number>,
  scores: ArrayLike<number>,
  classIds: ArrayLike<number>,
  queryIds: ArrayLike<number>,
  pixelBoxes: ArrayLike<number>
) {
  for (const [index, row] of expected.rows.entries()) {
    expect(classIds[index]).toBe(row.classId);
    expect(queryIds[index]).toBe(row.queryId);
    expect(Number.isFinite(scores[index])).toBe(true);
    expect(Math.abs(scores[index] - row.score)).toBeLessThan(2e-5);
    if (!row.box || !row.pixelBox) throw new Error('Expected clipped box coordinates');
    for (const [component, value] of row.box.entries()) {
      const actual = boxes[index * 4 + component];
      expect(Number.isFinite(actual)).toBe(true);
      // Absolute tolerance in the grid's native units, after the affine's 640-pixel scaling.
      expect(Math.abs(actual - value)).toBeLessThan(0.002);
    }
    for (const [component, value] of row.pixelBox.entries()) {
      const actual = pixelBoxes[index * 4 + component];
      expect(Number.isFinite(actual)).toBe(true);
      expect(Math.abs(actual - value)).toBeLessThan(0.001);
    }
  }
}

it('matches D-FINE-N reference on packed tensors and replays invalid, empty, and top-300 frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const model = 'nano';
  const hiddenWidth = 128;
  const capacity = 2;
  const maximumBufferBytes = 80_000;
  const layout = getDFineObjectDetectionHeadWeightLayout({
    model,
    classCount: CLASS_COUNT,
    maximumBufferBytes
  });
  const inputs = makeDFineHeadInputs(hiddenWidth);
  const weights = makeDFineHeadWeights(layout, hiddenWidth, inputs);
  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function bind<Format extends 'float32' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number,
    buffer: Buffer
  ) {
    owned.push(buffer);
    const handle = graph.importBuffer(
      {id: `dfine-test-buffer-${owned.length}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length})};
  }
  const input = (values: Float32Array) =>
    bind('float32', values.length, createInputBuffer(device, values));
  const output = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) =>
    bind(format, length, createOutputBuffer(device, format === 'float32x4' ? 4 * length : length));

  try {
    const queryBuffers = inputs.decoderQueries.map(input);
    const weightBuffers = weights.map(input);
    const references = input(inputs.referenceBoxes);
    const parameters = input(getGPUImageObjectDetectionParameterValues(DFINE_TEST_GRID));
    const boxes = output('float32x4', capacity);
    const pixelBoxes = output('float32x4', capacity);
    const scores = output('float32', capacity);
    const classIds = output('uint32', capacity);
    const queryIds = output('uint32', capacity);
    const status = {
      count: output('uint32', 1),
      requiredCount: output('uint32', 1),
      overflow: output('uint32', 1),
      invalidCount: output('uint32', 1),
      complete: output('uint32', 1)
    };
    graph.add(
      new GPUDFineObjectDetectionHead({
        device,
        model,
        grid: DFINE_TEST_GRID,
        classCount: CLASS_COUNT,
        decoderQueries: queryBuffers.map(query => query.view),
        referenceBoxes: references.view,
        weights: {buffers: weightBuffers.map(weight => weight.view), maximumBufferBytes},
        parameters: parameters.view,
        output: {
          boxes: boxes.view,
          pixelBoxes: pixelBoxes.view,
          scores: scores.view,
          classIds: classIds.view,
          queryIds: queryIds.view,
          status: {
            count: status.count.view,
            requiredCount: status.requiredCount.view,
            overflow: status.overflow.view,
            invalidCount: status.invalidCount.view,
            complete: status.complete.view
          }
        }
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    const compareFrame = async (threshold: number, grid = DFINE_TEST_GRID) => {
      const parameterValues = getGPUImageObjectDetectionParameterValues(grid);
      // Write the frame word directly to test bad GPU-side parameters as well as packed values.
      parameterValues[0] = threshold;
      parameters.buffer.write(parameterValues);
      submitGraph(device, compiledGraph, undefined);
      const expected = referenceDFineHead(inputs, hiddenWidth, grid, threshold, capacity);
      const result = await Promise.all([
        readFloat32(boxes.buffer),
        readFloat32(scores.buffer),
        readUint32(classIds.buffer),
        readUint32(queryIds.buffer),
        readFloat32(pixelBoxes.buffer),
        ...STATUS_NAMES.map(name => readUint32(status[name].buffer))
      ]);
      const [boxWords, scoreWords, classes, queries, pixelWords, ...statusWords] = result;
      const statusValues = statusWords.flat();
      expect(statusValues).toEqual(STATUS_NAMES.map(name => expected.status[name]));
      expectDetections(expected, boxWords, scoreWords, classes, queries, pixelWords);
      return {columns: [boxWords, scoreWords, classes, queries, pixelWords], statusValues};
    };

    const initial = await compareFrame(0.5);
    expect(initial.statusValues).toEqual([2, 3, 1, 0, 0]);
    const collapsed = await compareFrame(0.5, DFINE_COLLAPSED_WORLD_GRID);
    expect(collapsed.statusValues).toEqual([0, 0, 0, 299, 0]);
    expect(collapsed.columns).toEqual(initial.columns);
    inputs.referenceBoxes[0] = 1.25;
    references.buffer.write(inputs.referenceBoxes);
    const invalid = await compareFrame(0.5);
    expect(invalid.statusValues).toEqual([2, 2, 0, 1, 0]);
    expect(invalid.columns[3]).toEqual([299, 299]);
    const empty = await compareFrame(1);
    expect(empty.statusValues).toEqual([0, 0, 0, 1, 0]);
    expect(empty.columns).toEqual(invalid.columns);

    inputs.referenceBoxes[0] = 0.5;
    references.buffer.write(inputs.referenceBoxes);
    expect((await compareFrame(Number.NaN)).statusValues).toEqual([0, 0, 0, 0, 0]);
    expect((await compareFrame(0.9)).statusValues).toEqual([2, 2, 0, 0, 1]);

    const scoreBias = layout.tensors['dec_score_head.2.bias'];
    const setScoreBias = (value: number) => {
      inputs.scoreBiases[0] = value;
      weights[scoreBias.buffer][scoreBias.offset] = value;
      weightBuffers[scoreBias.buffer].buffer.write(weights[scoreBias.buffer]);
    };
    const originalBias = inputs.scoreBiases[0];
    setScoreBias(Number.NaN);
    expect((await compareFrame(0.9)).statusValues).toEqual([0, 0, 0, 0, 0]);
    setScoreBias(originalBias);
    expect((await compareFrame(0.9)).statusValues).toEqual([2, 2, 0, 0, 1]);

    for (let queryIndex = 0; queryIndex < 300; queryIndex++) {
      inputs.decoderQueries[2][(queryIndex + 1) * hiddenWidth - 1] = 3;
    }
    // Give query 299 the strongest class-one score while keeping it below every class-zero
    // score. A cleared invalid-query score would promote this usable box into the prefix.
    inputs.decoderQueries[2][300 * hiddenWidth - 1] = 4.95;
    queryBuffers[2].buffer.write(inputs.decoderQueries[2]);
    // All 300 class-zero pairs rank above every class-one pair. One class-zero box is
    // fully outside the image. Its removal must not promote a class-one pair into the prefix.
    expect((await compareFrame(0.5)).statusValues).toEqual([2, 299, 1, 0, 0]);
    // A finite out-of-domain anchor must also consume its ranked slot.
    inputs.referenceBoxes[0] = 1.25;
    references.buffer.write(inputs.referenceBoxes);
    expect((await compareFrame(0.5)).statusValues).toEqual([2, 298, 1, 1, 0]);
  } finally {
    compiled?.destroy();
    for (const buffer of owned) buffer.destroy();
  }
});

it.each([
  {caseName: 'two classes from one query', saturated: false, capacity: 4, threshold: 0.5},
  {
    caseName: 'float32 score ties at capacity one',
    saturated: true,
    capacity: 1,
    threshold: 0.9999999
  }
])('lowers the D-FINE-S operation for $caseName', async ({saturated, capacity, threshold}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const model = 'small';
  const hiddenWidth = 256;
  const maximumBufferBytes = 350_000;
  const grid = {...DFINE_TEST_GRID, pixelInterpretation: 'area'} as const;
  const layout = getDFineObjectDetectionHeadWeightLayout({
    model,
    classCount: CLASS_COUNT,
    maximumBufferBytes
  });
  const fixture = saturated
    ? makeSaturatedDFineHeadInputs(hiddenWidth)
    : makeDFineHeadInputs(hiddenWidth);
  const queryNames = ['queryLayerZero', 'queryLayerOne', 'queryLayerTwo'];
  const weights = makeDFineHeadWeights(layout, hiddenWidth, fixture);
  const weightNames = weights.map((_, index) => `shard-${index}`);
  const inputs: Record<string, OperationGraphInput> = {
    referenceBoxes: {format: 'float32', values: fixture.referenceBoxes},
    parameters: {
      format: 'float32',
      values: getGPUImageObjectDetectionParameterValues(grid, threshold)
    }
  };
  queryNames.forEach((name, index) => {
    inputs[name] = {format: 'float32', values: fixture.decoderQueries[index]};
  });
  weightNames.forEach((name, index) => {
    inputs[name] = {format: 'float32', values: weights[index]};
  });
  const operation = new GPUDFineObjectDetectionHeadOperation({
    device,
    model,
    grid,
    classCount: CLASS_COUNT,
    decoderQueries: queryNames,
    referenceBoxes: 'referenceBoxes',
    parameters: 'parameters',
    weights: {buffers: weightNames, maximumBufferBytes},
    outputCapacity: capacity,
    output: {
      boxes: 'boxes',
      pixelBoxes: 'tile-pixels',
      scores: 'scores',
      classIds: 'classIds',
      queryIds: 'queryIds',
      status: {
        count: 'count',
        requiredCount: 'requiredCount',
        overflow: 'overflow',
        invalidCount: 'invalidCount',
        complete: 'complete'
      }
    }
  });
  const result = await runOperationGraph(device, {
    inputs,
    operations: [operation],
    outputs: ['boxes', 'scores', 'classIds', 'queryIds', 'tile-pixels', ...STATUS_NAMES]
  });
  const expected = referenceDFineHead(fixture, hiddenWidth, grid, threshold, capacity);
  expect(STATUS_NAMES.map(name => result[name][0])).toEqual(
    saturated ? [1, 2, 1, 0, 0] : [3, 3, 0, 0, 1]
  );
  expectDetections(
    expected,
    result['boxes'],
    result['scores'],
    result['classIds'],
    result['queryIds'],
    result['tile-pixels']
  );
  if (saturated) {
    expect(Array.from(result['queryIds'])).toEqual([0]);
    expect(Array.from(result['classIds'])).toEqual([0]);
    expect(Array.from(result['scores'])).toEqual([1]);
  }
});
