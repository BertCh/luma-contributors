// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPURasterEmbeddingChangeClassifier,
  GPURasterEmbeddingChangeClassifierOperation,
  getGPURasterEmbeddingChangeClassifierLayout
} from '../../../src/raster-analysis/embedding-change-classifier/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {
  aggregateChangeZonesOnCPU,
  classifyCosineOtsuOnCPU,
  classifyEmbeddingsOnCPU,
  embeddingChangeWeightRangeCases
} from './embedding-change-classifier-reference';

async function getHarness() {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  return createRasterTimeSeriesHarness(device);
}

function makePixelOutputs(harness: Awaited<ReturnType<typeof getHarness>>, pixelCount: number) {
  return {
    changeProbability: harness.output('probability', 'float32', pixelCount),
    labels: harness.output('labels', 'uint32', pixelCount),
    validity: harness.output('validity', 'uint32', pixelCount),
    status: {
      complete: harness.output('complete', 'uint32', 1),
      approximation: harness.output('approximation', 'uint32', 1)
    }
  };
}

function expectFloats(actual: readonly number[], expected: readonly number[], tolerance = 2e-6) {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `element ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `element ${index}`).toBeLessThanOrEqual(tolerance);
    }
  });
}

function expectPixels(
  actual: Record<string, number[]>,
  expected: ReturnType<typeof classifyEmbeddingsOnCPU>['pixels']
) {
  expectFloats(
    actual['probability'],
    expected.map(pixel => pixel.changeProbability)
  );
  expect(actual['labels']).toEqual(expected.map(pixel => pixel.label));
  expect(actual['validity']).toEqual(expected.map(pixel => pixel.validity));
}

it.each(embeddingChangeWeightRangeCases)('$name', async fixture => {
  const harness = await getHarness();
  const {embeddings, parameters} = fixture;
  const actual = await harness.run(
    new GPURasterEmbeddingChangeClassifier({
      pixelCount: 2,
      dimensions: embeddings.dimensions,
      before: harness.floats(embeddings.before),
      after: harness.floats(embeddings.after),
      model: {
        kind: 'weights',
        classNames: ['unchanged', 'changed'],
        parameters: harness.floats(parameters)
      },
      output: makePixelOutputs(harness, 2)
    })
  );
  const oracle = classifyEmbeddingsOnCPU(embeddings, {kind: 'weights', classCount: 2, parameters});
  expectPixels(actual, oracle.pixels);
  expectFloats(actual['probability'], fixture.probability);
  expect(actual['labels']).toEqual(fixture.labels);
  expect(actual['validity']).toEqual(fixture.validity);
  expect(actual['complete']).toEqual([fixture.complete]);
});

it('uses time direction, the second band, and separate absolute difference and product blocks', async () => {
  const harness = await getHarness();
  const embeddings = {
    dimensions: 2,
    before: [2, -1, -1, 1, -1, 0, 2, -1, 2, -1, NaN, 1],
    after: [-1, 1, 2, -1, -1, 0, -1, 1, -1, 1, 2, 0],
    beforeMask: [1, 1, 1, 0, 2, 1],
    afterMask: [1, 2, 1, 1, 0, 1]
  };
  const parameters = [
    // For each feature, a weight for unchanged, construction and flooding.
    0, 1, 0, 0, 0, 0, 0, -2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 1, 0, -2
  ];
  // Row 0 logits are [1, 0, 1] and row 1 logits are [1, -9, -1].
  // Row 2 logits are [1, 3, -2]. The unchanged class wins the first row's tie.
  const expected = classifyEmbeddingsOnCPU(embeddings, {
    kind: 'weights',
    classCount: 3,
    parameters
  });
  expect(expected.pixels.map(pixel => pixel.label)).toEqual([
    0, 0, 1, 0xffffffff, 0xffffffff, 0xffffffff
  ]);
  expect(expected.pixels[0].changeProbability).toBeCloseTo((1 + Math.E) / (1 + 2 * Math.E), 12);
  const actual = await harness.run(
    new GPURasterEmbeddingChangeClassifier({
      pixelCount: 6,
      dimensions: embeddings.dimensions,
      before: harness.floats(embeddings.before),
      after: harness.floats(embeddings.after),
      beforeMask: harness.integers(embeddings.beforeMask),
      afterMask: harness.integers(embeddings.afterMask),
      model: {
        kind: 'weights',
        classNames: ['unchanged', 'construction', 'flooding'],
        parameters: harness.floats(parameters)
      },
      output: makePixelOutputs(harness, 6)
    })
  );
  expectPixels(actual, expected.pixels);
  expect(actual['complete']).toEqual([1]);
  expect(actual['approximation']).toEqual([0]);
});

it('evaluates the optional ReLU followed by a linear class head', async () => {
  const harness = await getHarness();
  const embeddings = {dimensions: 1, before: [0, 2, 0, -2], after: [2, 0, 0, 2]};
  // Hidden preactivations: before-after and |before-after|-1.
  // Final logits: [0, 2*hidden[0]-hidden[1], 2*hidden[1]-hidden[0]].
  const parameters = [1, 0, -1, 0, 0, 1, 0, 0, 0, -1, 0, 2, -1, 0, -1, 2, 0, 0, 0];
  const actual = await harness.run(
    new GPURasterEmbeddingChangeClassifier({
      pixelCount: 4,
      dimensions: 1,
      before: harness.floats(embeddings.before),
      after: harness.floats(embeddings.after),
      model: {
        kind: 'weights',
        classNames: ['unchanged', 'deforestation', 'urban expansion'],
        hiddenWidth: 2,
        parameters: harness.floats(parameters)
      },
      output: makePixelOutputs(harness, 4)
    })
  );
  expectPixels(
    actual,
    classifyEmbeddingsOnCPU(embeddings, {
      kind: 'weights',
      classCount: 3,
      parameters,
      hiddenWidth: 2
    }).pixels
  );
  expect(actual['labels']).toEqual([2, 1, 0, 2]);
  expect(actual['complete']).toEqual([1]);
});

it('fits the linear head, ignores invalid examples, and aggregates valid predictions by object', async () => {
  const harness = await getHarness();
  const embeddings = {
    dimensions: 1,
    before: [0, 0, 1, -1, 1, 0, NaN, 32_769],
    after: [0, 0, 1, 1, 0, 0.5, 1, 0],
    beforeMask: [1, 0, 1, 1, 1, 1, 1, 1]
  };
  const pixelRows = [0, 1, 2, 3, 4, 2, 5, 6, 7, 10];
  const trainingLabels = [0, 2, 1, 2, 1, 1, 0xffffffff, 1, 0, 2];
  const zoneRaster = [0, 0, 1, 1, 1, 0xffffffff, 2, 2];
  const expected = classifyEmbeddingsOnCPU(embeddings, {
    kind: 'fit',
    classCount: 3,
    pixelRows,
    labels: trainingLabels
  });
  const expectedZones = aggregateChangeZonesOnCPU(expected.pixels, zoneRaster, 3);
  const layout = getGPURasterEmbeddingChangeClassifierLayout(1, 3);
  const actual = await harness.run(
    new GPURasterEmbeddingChangeClassifier({
      pixelCount: 8,
      dimensions: 1,
      before: harness.floats(embeddings.before),
      after: harness.floats(embeddings.after),
      beforeMask: harness.integers(embeddings.beforeMask),
      model: {
        kind: 'fit',
        classNames: ['unchanged', 'construction', 'flooding'],
        pixelRows: harness.integers(pixelRows),
        labels: harness.integers(trainingLabels)
      },
      zones: {zoneCount: 3, zoneRaster: harness.integers(zoneRaster)},
      output: {
        ...makePixelOutputs(harness, 8),
        fittedParameters: harness.output('fitted', 'float32', layout.parameterCount),
        zones: {
          mean: harness.output('zoneMean', 'float32', 3),
          validCount: harness.output('zoneCount', 'uint32', 3)
        }
      }
    })
  );
  expectPixels(actual, expected.pixels);
  expect(actual['complete']).toEqual([expected.complete]);
  expect(actual['approximation']).toEqual([0]);
  // Centroids are [0,0,0,0], [1,2/3,1/3,2/3], [-1,1,2,-1]. The reference is zero here.
  expectFloats(actual['fitted'], [0, 1, -1, 0, 2 / 3, 1, 0, 1 / 3, 2, 0, 2 / 3, -1, 0, -1, -3.5]);
  expectFloats(actual['zoneMean'], expectedZones.mean);
  expect(actual['zoneCount']).toEqual([1, 3, 0]);
  expect(actual['zoneCount']).toEqual(expectedZones.validCount);
});

it('keeps one-unit logit differences with a large shared product term, including when weights are reused', async () => {
  const harness = await getHarness();
  const embeddings = {dimensions: 1, before: [128, 129], after: [129, 128]};
  const before = harness.floats(embeddings.before);
  const after = harness.floats(embeddings.after);
  const classNames = ['unchanged', 'changed'];
  const fitted = harness.output('fitted', 'float32', 10);
  const common = {pixelCount: 2, dimensions: 1, before, after};
  const actual = await harness.run([
    new GPURasterEmbeddingChangeClassifier({
      ...common,
      model: {
        kind: 'fit',
        classNames,
        pixelRows: harness.integers([0, 1]),
        labels: harness.integers([0, 1])
      },
      output: {...makePixelOutputs(harness, 2), fittedParameters: fitted}
    }),
    new GPURasterEmbeddingChangeClassifier({
      ...common,
      id: 'reuse-fitted-change',
      model: {kind: 'weights', classNames, parameters: fitted},
      output: {
        changeProbability: harness.output('reuseProbability', 'float32', 2),
        labels: harness.output('reuseLabels', 'uint32', 2),
        validity: harness.output('reuseValidity', 'uint32', 2),
        status: {
          complete: harness.output('reuseComplete', 'uint32', 1),
          approximation: harness.output('reuseApproximation', 'uint32', 1)
        }
      }
    })
  ]);
  const oracle = classifyEmbeddingsOnCPU(embeddings, {
    kind: 'fit',
    classCount: 2,
    pixelRows: [0, 1],
    labels: [0, 1]
  });
  // The two centroids have equal norms, and only their first two components differ.
  expectFloats(actual['fitted'], [0, 1, 0, -1, 0, 0, 0, 0, 0, 0]);
  expectFloats(actual['probability'], [1 / (1 + Math.E), 1 / (1 + Math.exp(-1))]);
  expectPixels(actual, oracle.pixels);
  expect(actual['labels']).toEqual([0, 1]);
  expect(actual['complete']).toEqual([1]);
  expectFloats(actual['reuseProbability'], actual['probability']);
  expect(actual['reuseLabels']).toEqual([0, 1]);
  expect(actual['reuseValidity']).toEqual([1, 1]);
  expect(actual['reuseComplete']).toEqual([1]);
  expect(actual['reuseApproximation']).toEqual([0]);
});

it('retains a unit residual between cancelling large products in either training row order', async () => {
  const harness = await getHarness();
  const before = harness.floats([4096, 1, 4096, 0]);
  const after = harness.floats([4096, 1, -4096, 0]);
  const ordering = [
    [0, 1, 2, 3],
    [0, 2, 1, 3]
  ];
  const actual = await harness.run(
    ordering.map(
      (pixelRows, index) =>
        new GPURasterEmbeddingChangeClassifier({
          id: `ordered-fit-${index}`,
          pixelCount: 4,
          dimensions: 1,
          before,
          after,
          model: {
            kind: 'fit',
            classNames: ['unchanged', 'changed'],
            pixelRows: harness.integers(pixelRows),
            labels: harness.integers([0, 0, 0, 1])
          },
          output: {
            changeProbability: harness.output(`probability${index}`, 'float32', 4),
            labels: harness.output(`labels${index}`, 'uint32', 4),
            validity: harness.output(`validity${index}`, 'uint32', 4),
            fittedParameters: harness.output(`fitted${index}`, 'float32', 10),
            status: {
              complete: harness.output(`complete${index}`, 'uint32', 1),
              approximation: harness.output(`approximation${index}`, 'uint32', 1)
            }
          }
        })
    )
  );
  // Class zero averages (2^24 + 1 - 2^24) / 3. Class one's coefficient is relative to that mean.
  for (const index of [0, 1]) {
    const parameters = actual[`fitted${index}`];
    expectFloats([parameters[6], parameters[7]], [0, -1 / 3], 5e-8);
    expect(actual[`complete${index}`]).toEqual([1]);
  }
  expect(actual['fitted0']).toEqual(actual['fitted1']);
});

it.each([
  {
    name: 'empty bins between populated bins and masks on both dates',
    before: [1, 0, 2, 0, 0, 0, 1, 0, 1, 0, 1, 0, NaN, 0],
    after: [5, 0, 1, 0, 1, 0, -1, 0, -1, 0, 1, 0, 0, 1],
    beforeMask: [1, 1, 1, 1, 0, 1, 1],
    afterMask: [1, 1, 1, 1, 1, 0, 1],
    threshold: 1 / 256,
    labels: [0, 0, 1, 1, 0xffffffff, 0xffffffff, 0xffffffff]
  },
  {
    name: 'one occupied bin above zero',
    before: [1, 0, 0, 0],
    after: [0, 1, 1, 0],
    beforeMask: [1, 1],
    afterMask: [1, 1],
    threshold: 0,
    labels: [0, 0]
  },
  {
    name: 'three occupied bins with a strictly better second split',
    before: [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    after: [1, 0, 0, 1, -1, 0, -1, 0, -1, 0, -1, 0],
    beforeMask: [1, 1, 1, 1, 1, 1],
    afterMask: [1, 1, 1, 1, 1, 1],
    threshold: 129 / 256,
    labels: [0, 0, 1, 1, 1, 1]
  },
  {
    name: 'one valid half score and a masked pixel whose stored score is zero',
    before: [1, 0, 1, 0],
    after: [0, 1, -1, 0],
    beforeMask: [1, 0],
    afterMask: [1, 1],
    threshold: 0,
    labels: [0, 0xffffffff]
  },
  {
    name: 'no valid pairs',
    before: [1, 0, 0, 0],
    after: [0, 1, 1, 0],
    beforeMask: [0, 1],
    afterMask: [1, 0],
    threshold: 0,
    labels: [0xffffffff, 0xffffffff]
  }
])('matches the cosine-Otsu oracle with $name', async fixture => {
  const harness = await getHarness();
  const pixelCount = fixture.labels.length;
  const expected = classifyCosineOtsuOnCPU({...fixture, dimensions: 2});
  const actual = await harness.run(
    new GPURasterEmbeddingChangeClassifier({
      pixelCount,
      dimensions: 2,
      before: harness.floats(fixture.before),
      after: harness.floats(fixture.after),
      beforeMask: harness.integers(fixture.beforeMask),
      afterMask: harness.integers(fixture.afterMask),
      model: {kind: 'cosine-otsu'},
      output: {
        ...makePixelOutputs(harness, pixelCount),
        threshold: harness.output('threshold', 'float32', 1)
      }
    })
  );
  expectPixels(actual, expected.pixels);
  expect(actual['threshold']).toEqual([fixture.threshold]);
  expect(actual['threshold']).toEqual([expected.threshold]);
  expect(actual['labels']).toEqual(fixture.labels);
  expect(actual['complete']).toEqual([1]);
  expect(actual['approximation']).toEqual([1]);
});

it('compares rare occupied bins at the cosine pixel limit without losing their weighted moments', async () => {
  const harness = await getHarness();
  const pixelCount = 65_536;
  const before = new Float32Array(2 * pixelCount);
  const after = new Float32Array(2 * pixelCount);
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    before[2 * pixel] = 1;
    after[2 * pixel + 1] = 1;
  }
  // The last two pixels have scores at the centers of bins 129 and 131.
  for (const [index, cosine] of [-3 / 256, -7 / 256].entries()) {
    const pixel = pixelCount - 2 + index;
    after[2 * pixel] = cosine;
    after[2 * pixel + 1] = Math.sqrt(1 - cosine ** 2);
  }
  const actual = await harness.run(
    new GPURasterEmbeddingChangeClassifier({
      pixelCount,
      dimensions: 2,
      before: harness.floats(before),
      after: harness.floats(after),
      model: {kind: 'cosine-otsu'},
      output: {
        ...makePixelOutputs(harness, pixelCount),
        threshold: harness.output('threshold', 'float32', 1)
      }
    })
  );
  expect(actual['threshold']).toEqual([130 / 256]);
  expect(actual['complete']).toEqual([1]);
  expect(actual['labels'].slice(-3)).toEqual([0, 0, 1]);
  expectFloats(actual['probability'].slice(-3), [0.5, 129.5 / 256, 131.5 / 256]);
});

it('replays the same fit graph and overwrites fitted parameters, labels and status when a class disappears', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: ReturnType<typeof createInputBuffer>[] = [];
  let serial = 0;
  const makeView = <Format extends 'uint32' | 'float32'>(
    format: Format,
    length: number,
    values?: Uint32Array | Float32Array
  ) => {
    const buffer = values
      ? createInputBuffer(device, values)
      : createOutputBuffer(device, length + 1);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: `replay-${serial++}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    // Exercise offset addressing for all bindings, including the model's label gathers and status outputs.
    return {buffer, view: graph.createDataView(handle, {format, length, byteOffset: 4})};
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const before = makeView('float32', 2, Float32Array.of(99, 0, 1));
    const after = makeView('float32', 2, Float32Array.of(99, 0, -1));
    const pixelRows = makeView('uint32', 2, Uint32Array.of(99, 0, 1));
    const trainingLabels = makeView('uint32', 2, Uint32Array.of(99, 0, 1));
    const probability = makeView('float32', 2);
    const labels = makeView('uint32', 2);
    const validity = makeView('uint32', 2);
    const complete = makeView('uint32', 1);
    const approximation = makeView('uint32', 1);
    const fitted = makeView('float32', 10);
    graph.add(
      new GPURasterEmbeddingChangeClassifier({
        pixelCount: 2,
        dimensions: 1,
        before: before.view,
        after: after.view,
        model: {
          kind: 'fit',
          classNames: ['unchanged', 'changed'],
          pixelRows: pixelRows.view,
          labels: trainingLabels.view
        },
        output: {
          changeProbability: probability.view,
          labels: labels.view,
          validity: validity.view,
          fittedParameters: fitted.view,
          status: {complete: complete.view, approximation: approximation.view}
        }
      })
    );
    compiled = graph.compile();
    for (const [submission, trainingClass] of [1, 0, 1].entries()) {
      trainingLabels.buffer.write(Uint32Array.of(trainingClass), 8);
      const prefix = 93 + submission;
      approximation.buffer.write(Uint32Array.of(prefix, 71 + submission));
      submitGraph(device, compiled);
      expect(await readUint32(complete.buffer)).toEqual([0, trainingClass]);
      expect(await readUint32(approximation.buffer)).toEqual([prefix, 0]);
      expect((await readUint32(labels.buffer)).slice(1)).toEqual(
        trainingClass ? [0, 1] : [0xffffffff, 0xffffffff]
      );
      expect((await readUint32(validity.buffer)).slice(1)).toEqual(trainingClass ? [1, 1] : [0, 0]);
      expectFloats(
        (await readFloat32(fitted.buffer)).slice(1),
        trainingClass ? [0, 1, 0, -1, 0, 2, 0, -1, 0, -3.5] : new Array<number>(10).fill(NaN)
      );
      expectFloats(
        (await readFloat32(probability.buffer)).slice(1),
        trainingClass ? [1 / (1 + Math.exp(3.5)), 1 / (1 + Math.exp(-3.5))] : [NaN, NaN]
      );
    }
  } finally {
    compiled?.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});

it('lowers the named command operation with the same missing-pixel and threshold semantics', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const results = await runOperationGraph(device, {
    inputs: {
      before: {format: 'float32', values: Float32Array.of(1, 1, 0)},
      after: {format: 'float32', values: Float32Array.of(1, -1, 1)},
      mask: {format: 'uint32', values: Uint32Array.of(1, 1, 0)}
    },
    operations: [
      new GPURasterEmbeddingChangeClassifierOperation({
        pixelCount: 3,
        dimensions: 1,
        before: 'before',
        after: 'after',
        afterMask: 'mask',
        model: {kind: 'cosine-otsu'},
        output: {
          changeProbability: 'probability',
          labels: 'labels',
          validity: 'validity',
          threshold: 'threshold',
          status: {complete: 'complete', approximation: 'approximation'}
        }
      })
    ],
    outputs: ['probability', 'labels', 'validity', 'threshold', 'complete', 'approximation']
  });
  expectFloats(Array.from(results['probability']), [0, 1, NaN]);
  expect(Array.from(results['labels'])).toEqual([0, 1, 0xffffffff]);
  expect(Array.from(results['validity'])).toEqual([1, 1, 0]);
  expect(Array.from(results['threshold'])).toEqual([1 / 256]);
  expect(Array.from(results['complete'])).toEqual([1]);
  expect(Array.from(results['approximation'])).toEqual([1]);
});
