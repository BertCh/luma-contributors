// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createCloudStepNode} from '../../../src/raster-analysis/cloud-mask/cloud-mask-kernels';
import type {CloudStep, CloudTensor} from '../../../src/raster-analysis/cloud-mask/cloud-mask-plan';
import {GPURasterCloudMask} from '../../../src/raster-analysis/cloud-mask/gpu-raster-cloud-mask';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createCloudFixture} from './cloud-mask-fixture';
import {
  classifyCloudSceneOnCPU,
  crossCovarianceOnCPU,
  MISSING_PIXEL,
  normalizeCloudBandOnCPU,
  PARTIALLY_MISSING_PIXEL,
  SCENE_WIDTH,
  TILE_WIDTH
} from './cloud-mask-oracle';

it('runs the V4 RegNet U-Net on overlapping red, green and NIR tiles and matches a sparse CPU oracle', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const {graph, props, scene, outputs, writeWeight, destroy} = createCloudFixture(device, true);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const mask = new GPURasterCloudMask(props);
    graph.add(mask);
    compiled = graph.compile();
    submitGraph(device, compiled);
    const [
      probabilities,
      labels,
      validity,
      weightSum,
      complete,
      approximation,
      tileCount,
      batchCount,
      limitedBatchCount
    ] = await Promise.all([
      readFloat32(outputs.probabilities.buffer),
      readUint32(outputs.labels.buffer),
      readUint32(outputs.validity.buffer),
      readFloat32(outputs.weightSum.buffer),
      readUint32(outputs.complete.buffer),
      readUint32(outputs.approximation.buffer),
      readUint32(outputs.tileCount.buffer),
      readUint32(outputs.batchCount.buffer),
      readUint32(outputs.budgetLimitedBatchCount.buffer)
    ]);
    const expected = classifyCloudSceneOnCPU(scene);
    expect(complete).toEqual([1]);
    expect(approximation).toEqual([1]);
    expect(tileCount).toEqual([2]);
    expect(batchCount).toEqual([1]);
    expect(limitedBatchCount).toEqual([0]);
    expect(mask.window.outputGrid.affine).toEqual(props.grid.affine);
    expect(labels).toEqual(Array.from(expected.labels));
    expect(validity).toEqual(Array.from(expected.validity));
    expect(validity[MISSING_PIXEL]).toBe(0);
    expect(validity[PARTIALLY_MISSING_PIXEL]).toBe(1);
    const pixelCount = labels.length;
    let probabilityError = 0;
    let weightError = 0;
    for (let index = 0; index < pixelCount; index++) {
      weightError = Math.max(weightError, Math.abs(weightSum[index] - expected.weightSum[index]));
      let sum = 0;
      for (let channel = 0; channel < 4; channel++) {
        const address = channel * pixelCount + index;
        const actual = probabilities[address];
        if (index === MISSING_PIXEL) {
          expect(actual).toBeNaN();
        } else {
          sum += actual;
          probabilityError = Math.max(
            probabilityError,
            Math.abs(actual - expected.probabilities[address])
          );
        }
      }
      if (index !== MISSING_PIXEL) probabilityError = Math.max(probabilityError, Math.abs(sum - 1));
    }
    expect(probabilityError).toBeLessThan(3e-5);
    expect(weightError).toBeLessThan(1e-6);

    // Make clear-minus-cloud margins +1 and -12 at the same seam pixel. The
    // repository's 1 : 1/9 taper yields a cloud logit of +0.3. The upstream
    // 1 : 1/16 taper yields a negative cloud logit and picks the first (clear) class.
    const seamColumn = 16;
    const leftRed = Array.from({length: TILE_WIDTH * props.grid.height}, (_, index) => {
      const rasterIndex = Math.floor(index / TILE_WIDTH) * SCENE_WIDTH + (index % TILE_WIDTH);
      return scene.redValidity[rasterIndex] ? scene.red[rasterIndex] : NaN;
    });
    const seamActivation = normalizeCloudBandOnCPU(leftRed)[seamColumn];
    expect(seamActivation).toBeGreaterThan(0);
    writeWeight('segmentation_head.0', 'zero-layer');
    writeWeight('segmentation_head.0', -13 / seamActivation, 16 * 9 + 4);
    writeWeight('segmentation_head.0', 12, 4 * 16 * 9 + 1);
    submitGraph(device, compiled);
    const seamLabels = await readUint32(outputs.labels.buffer);
    const seamProbabilities = await readFloat32(outputs.probabilities.buffer);
    expect(seamLabels[seamColumn]).toBe(1);
    expect(seamProbabilities[pixelCount + seamColumn] / seamProbabilities[seamColumn]).toBeCloseTo(
      Math.exp(0.3),
      3
    );

    // Replay after changing previously valid weights. The old certificate must fall in
    // the first command, and remain zero across separate submissions on either side of softmax.
    writeWeight('segmentation_head.0', 'zero-layer');
    const execution = compiled.createExecution(
      {maximumInvocationCount: Number.MAX_SAFE_INTEGER, maximumNodeCount: 1},
      {publicationPolicy: 'progressive'}
    );
    const submitNext = () => {
      const encoder = device.createCommandEncoder();
      const step = execution.encodeNext(encoder, {parameters: undefined});
      device.submit(encoder.finish());
      return step;
    };
    submitNext();
    expect(await readUint32(outputs.complete.buffer)).toEqual([0]);
    const prefix = device.createCommandEncoder();
    for (let step = 1; step < execution.plan.stepCount - 2; step++) {
      execution.encodeNext(prefix, {parameters: undefined});
    }
    device.submit(prefix.finish());
    function firstPixel(values: readonly number[]) {
      return [0, 1, 2, 3].map(channel => values[channel * pixelCount]);
    }
    expect(firstPixel(await readFloat32(outputs.probabilities.buffer))).toEqual([0, 0, 0, 0]);
    expect(await readUint32(outputs.complete.buffer)).toEqual([0]);
    expect(submitNext().publications).toEqual([]);
    expect(firstPixel(await readFloat32(outputs.probabilities.buffer))).toEqual([
      0.25, 0.25, 0.25, 0.25
    ]);
    expect(await readUint32(outputs.complete.buffer)).toEqual([0]);
    expect(submitNext().publications.map(publication => publication.completeness)).toEqual([
      'complete'
    ]);
    expect(await readUint32(outputs.complete.buffer)).toEqual([1]);

    // conv3 has an identity epilogue. Later ReLU hides the -Infinity in its output unless
    // the tile consumes the layer certificate. The zero head would otherwise publish uniform probabilities.
    writeWeight('encoder.model.s1.b1.conv3.conv', -Infinity, 48 * 48);
    submitGraph(device, compiled);
    expect(await readUint32(outputs.complete.buffer)).toEqual([1]);
    expect((await readUint32(outputs.validity.buffer)).every(value => value === 0)).toBe(true);
    expect((await readFloat32(outputs.probabilities.buffer)).every(Number.isNaN)).toBe(true);
  } finally {
    compiled?.destroy();
    destroy();
  }
}, 60_000);

it('runs two-head EdgeNeXt covariance with a partial final workgroup and signed correlations', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const graph = new GPUCommandGraph(device);
  const width = 67;
  const sequence = (makeValue: (index: number) => number) =>
    Array.from({length: width}, (_, index) => makeValue(index));
  const queries = [
    sequence(index => (index % 3) - 1),
    sequence(() => 0),
    sequence(index => (index % 7) - 3),
    sequence(index => (index === 66 ? -8 : 0))
  ];
  const keys = [
    sequence(index => index % 5),
    sequence(index => 1 - (index % 3)),
    sequence(index => (index === 66 ? 4 : 0)),
    sequence(index => (index % 7) - 3)
  ];
  const values = [
    sequence(index => index / 8),
    sequence(index => 1 - index / 16),
    sequence(index => index % 7),
    sequence(index => -index % 7)
  ];
  const temperature = [0.5, 2];
  const inputBuffer = createInputBuffer(
    device,
    Float32Array.from([...queries, ...keys, ...values].flat())
  );
  const temperatureBuffer = createInputBuffer(device, new Float32Array(temperature));
  const outputBuffer = createOutputBuffer(device, 4 * width);
  const statusBuffer = createOutputBuffer(device, 1);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    statusBuffer.write(Uint32Array.of(1));
    const source = importGraphBuffer(graph, 'query-key-value', inputBuffer, 'float32');
    const weight = importGraphBuffer(graph, 'temperature', temperatureBuffer, 'float32');
    const result = importGraphBuffer(graph, 'result', outputBuffer, 'float32');
    const status = importGraphBuffer(graph, 'tile-complete', statusBuffer, 'uint32');
    const unusedValidity = createTransientView(graph, 'unused-validity', 'uint32', 1);
    const stages = [
      createTransientView(graph, 'two-partials', 'float32', 48),
      createTransientView(graph, 'eight-moments', 'float32', 24),
      createTransientView(graph, 'eight-attention-weights', 'float32', 8)
    ];
    function tensor(index: number, width: number, height: number, channels: number): CloudTensor {
      return {index, width, height, channels, length: width * height * channels};
    }
    const queryKeyValue = tensor(-1, width, 1, 12);
    const partial = tensor(0, 2, 3, 8);
    const moments = tensor(1, 1, 3, 8);
    const attention = tensor(2, 2, 1, 4);
    const attended = tensor(3, width, 1, 4);
    const steps: CloudStep[] = [
      {
        kernel: {kind: 'covariance-moments', first: true, sourceArea: width, headWidth: 2},
        inputs: [queryKeyValue],
        output: partial
      },
      {
        kernel: {kind: 'covariance-moments', first: false, sourceArea: 2, headWidth: 2},
        inputs: [partial],
        output: moments
      },
      {kernel: {kind: 'covariance-softmax', headWidth: 2}, inputs: [moments], output: attention},
      {
        kernel: {kind: 'covariance-apply', headWidth: 2},
        inputs: [queryKeyValue, attention],
        output: attended
      }
    ];
    for (const [index, step] of steps.entries()) {
      const inputs = step.inputs.map(input => (input.index === -1 ? source : stages[input.index]));
      graph.add(
        createCloudStepNode(
          graph,
          `covariance-${index}`,
          step,
          inputs,
          stages[index] ?? result,
          unusedValidity,
          undefined,
          index === 2 ? weight : undefined,
          index === 2 ? status : undefined
        )
      );
    }
    compiled = graph.compile();
    submitGraph(device, compiled);
    const actual = await readFloat32(outputBuffer);
    const expected = crossCovarianceOnCPU(queries, keys, values, temperature);
    expect(await readUint32(statusBuffer)).toEqual([1]);
    expect(actual).toHaveLength(expected.length);
    expect(
      Math.max(...actual.map((value, index) => Math.abs(value - expected[index])))
    ).toBeLessThan(2e-5);

    // One nonzero position has mathematical Q/K similarities +1 and -1 but f32
    // moment products overflow. The tile must carry failure evidence across the pass.
    const extreme = new Float32Array(12 * width);
    extreme[0] = 1e20;
    extreme[4 * width] = 1e20;
    extreme[5 * width] = -1e20;
    inputBuffer.write(extreme);
    statusBuffer.write(Uint32Array.of(1));
    submitGraph(device, compiled);
    expect(await readUint32(statusBuffer)).toEqual([0]);
  } finally {
    compiled?.destroy();
    for (const buffer of [inputBuffer, temperatureBuffer, outputBuffer, statusBuffer])
      buffer.destroy();
  }
});
