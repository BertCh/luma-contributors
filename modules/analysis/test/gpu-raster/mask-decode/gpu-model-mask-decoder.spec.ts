// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {makeGPURasterBand} from '../../../src/analysis-core/contracts/raster-band';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUModelTensorOutput} from '../../../src/raster-analysis/model-tensor/gpu-model-tensor-output';
import {
  GPUModelMaskDecoder,
  getGPUModelMaskDecoderParameterValues
} from '../../../src/raster-analysis/model-tensor/mask-decode/index';
import {getGPUModelTensorGeometry} from '../../../src/raster-analysis/model-tensor/model-tensor-parameters';
import {GPURasterPredictionConfidence} from '../../../src/raster-analysis/prediction-confidence/gpu-raster-prediction-confidence';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {ROTATED_GRID} from '../model-tensor/model-tensor-fixtures';
import {
  decodeMaskOnCPU,
  makeLogitModel,
  makeMidpointTieScene,
  makeTranslatedMaskScene,
  UNKNOWN
} from './mask-decode-oracle';

type DecodedMaskReadback = {
  classIds: number[];
  validity: number[];
  topClassIds: number[];
  topProbabilities: number[];
  complete: number;
};

function makeFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  function allocate<Format extends 'float32' | 'uint32'>(
    format: Format,
    data: number | Float32Array | Uint32Array
  ) {
    const length = typeof data === 'number' ? data : data.length;
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    if (typeof data !== 'number') buffer.write(data);
    return {
      buffer,
      view: importGraphBuffer(graph, `port-${buffers.length}`, buffer, format, length)
    };
  }
  function destinations(cellCount: number, topK: number) {
    const classIds = allocate('uint32', cellCount);
    const validity = allocate('uint32', cellCount);
    const topClassIds = allocate('uint32', cellCount * topK);
    const topProbabilities = allocate('float32', cellCount * topK);
    const complete = allocate('uint32', 1);
    return {
      output: {
        classIds: classIds.view,
        validity: validity.view,
        topClassIds: topClassIds.view,
        topProbabilities: topProbabilities.view,
        status: {complete: complete.view}
      },
      async read(): Promise<DecodedMaskReadback> {
        return {
          classIds: await readUint32(classIds.buffer),
          validity: await readUint32(validity.buffer),
          topClassIds: await readUint32(topClassIds.buffer),
          topProbabilities: await readFloat32(topProbabilities.buffer),
          complete: (await readUint32(complete.buffer))[0]
        };
      }
    };
  }
  return {
    graph,
    allocate,
    destinations,
    submit: () => {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
    },
    destroy: () => {
      try {
        compiled?.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

function expectDecoded(
  actual: DecodedMaskReadback,
  expected: ReturnType<typeof decodeMaskOnCPU>
): void {
  expect(actual.classIds).toEqual([...expected.classIds]);
  expect(actual.validity).toEqual([...expected.validity]);
  expect(actual.topClassIds).toEqual([...expected.topClassIds]);
  expect(actual.complete).toBe(expected.complete);
  expect(actual.topProbabilities).toHaveLength(expected.topProbabilities.length);
  for (const [index, probability] of actual.topProbabilities.entries()) {
    const reference = expected.topProbabilities[index];
    if (Number.isNaN(reference)) {
      expect(probability, `rank word ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(probability), `rank word ${index}`).toBe(true);
      expect(Math.abs(probability - reference), `rank word ${index}`).toBeLessThanOrEqual(2e-6);
    }
  }
}

it('decodes translated, upsampled logits and rewrites labels, ranks and completeness on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  const {graph, allocate} = fixture;
  let parameterBuffer: GPUParameterBuffer<'float32'> | undefined;
  try {
    const scene = makeTranslatedMaskScene();
    const geometry = getGPUModelTensorGeometry(scene.sourceGrid, scene.model, scene.modelSize);
    const predictionWords = new Uint32Array(scene.predictions.slice().buffer);
    predictionWords[0] = 0x7fc01234; // Distinct quiet NaN payload in a cropped tap.
    const predictions = allocate('float32', predictionWords);
    const predictionValidity = allocate('uint32', scene.predictionValidity);
    const predictionComplete = allocate('uint32', new Uint32Array([1]));
    parameterBuffer = new GPUParameterBuffer(device, {
      id: 'mask-threshold',
      format: 'float32',
      length: 1,
      values: getGPUModelMaskDecoderParameterValues()
    });
    const decoded = fixture.destinations(14, scene.topK);
    const certificateOnly = fixture.destinations(14, scene.topK);
    const incumbentClasses = allocate('uint32', 14);
    const approximation = allocate('uint32', new Uint32Array([1]));
    const common = {
      device,
      model: scene.model,
      geometry,
      predictions: predictions.view,
      inputValidity: allocate('uint32', scene.inputValidity).view,
      predictionValidity: predictionValidity.view,
      sourceValidity: allocate('uint32', scene.sourceValidity).view,
      predictionStatus: {complete: predictionComplete.view}
    };
    const predictionStatus = {...common.predictionStatus, approximation: approximation.view};
    const parameters = parameterBuffer.importToGraph(graph);
    const decoder = new GPUModelMaskDecoder({
      ...common,
      predictionStatus,
      topK: scene.topK,
      parameters,
      output: decoded.output
    });
    graph.add(decoder);
    graph.add(
      new GPUModelMaskDecoder({
        ...common,
        id: 'mask-certificate-only',
        topK: scene.topK,
        parameters,
        output: certificateOnly.output
      })
    );
    graph.add(
      new GPUModelTensorOutput({
        ...common,
        output: {
          classIds: incumbentClasses.view,
          validity: allocate('uint32', 14).view,
          status: {complete: allocate('uint32', 1).view}
        }
      })
    );
    expect(decoder.geometry.sourceGrid).toEqual(scene.sourceGrid);
    expect(decoder.geometry.predictionCropOrigin).toEqual([1, 0]);
    expect(decoder.classIdBand.storage.values).toBe(decoded.output.classIds);
    expect(decoder.classIdBand.validity).toBe(decoded.output.validity);
    expect(decoder.classIdBand.noDataValue).toBe(UNKNOWN);

    fixture.submit();
    const first = await decoded.read();
    expectDecoded(first, decodeMaskOnCPU(scene));
    expect(await certificateOnly.read()).toEqual(first);
    expect(first.classIds.slice(0, 7)).toEqual([1, 0, 0, 0, 2, UNKNOWN, UNKNOWN]);
    expect(first.classIds).toEqual(await readUint32(incumbentClasses.buffer));

    parameterBuffer.write(getGPUModelMaskDecoderParameterValues({confidenceThreshold: 0.6}));
    fixture.submit();
    const thresholded = await decoded.read();
    expectDecoded(thresholded, decodeMaskOnCPU({...scene, confidenceThreshold: 0.6}));
    expect(thresholded.classIds[1]).toBe(UNKNOWN);
    expect(thresholded.topClassIds).toEqual(first.topClassIds);
    expect(thresholded.topProbabilities).toEqual(first.topProbabilities);

    // An invalid neighbor contributes only when it has positive interpolation weight.
    const maskedTaps = new Uint32Array([1, 1, 0, 1, 1]);
    predictionValidity.buffer.write(maskedTaps);
    fixture.submit();
    const masked = await decoded.read();
    expectDecoded(
      masked,
      decodeMaskOnCPU({...scene, predictionValidity: maskedTaps, confidenceThreshold: 0.6})
    );
    expect(masked.classIds.slice(0, 7)).toEqual([
      1,
      UNKNOWN,
      UNKNOWN,
      UNKNOWN,
      2,
      UNKNOWN,
      UNKNOWN
    ]);

    predictionValidity.buffer.write(scene.predictionValidity);
    predictionComplete.buffer.write(new Uint32Array([2]));
    fixture.submit();
    const incomplete = await decoded.read();
    expectDecoded(
      incomplete,
      decodeMaskOnCPU({...scene, predictionComplete: 2, confidenceThreshold: 0.6})
    );
    expect(await certificateOnly.read()).toEqual(incomplete);
    predictionComplete.buffer.write(new Uint32Array([1]));
    fixture.submit();
    expectDecoded(await decoded.read(), decodeMaskOnCPU({...scene, confidenceThreshold: 0.6}));

    parameterBuffer.buffer.write(new Float32Array([NaN]));
    fixture.submit();
    expectDecoded(await decoded.read(), decodeMaskOnCPU({...scene, confidenceThreshold: NaN}));
    parameterBuffer.write(getGPUModelMaskDecoderParameterValues());
    fixture.submit();
    expectDecoded(await decoded.read(), decodeMaskOnCPU(scene));
    expect(await readUint32(predictions.buffer)).toEqual([...predictionWords]);
  } finally {
    try {
      fixture.destroy();
    } finally {
      parameterBuffer?.destroy();
    }
  }
});

it('ranks NHWC logits whose probabilities collapse and accepts exact threshold equality', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  const {graph, allocate} = fixture;
  try {
    const model = makeLogitModel('NHWC');
    const sourceGrid = {...ROTATED_GRID, width: 2, pixelInterpretation: 'point'} as const;
    const sourceSize = [2, 2] as const;
    const geometry = getGPUModelTensorGeometry(sourceGrid, model);
    const predictions = new Float32Array([
      3e38,
      -3e38,
      -2e38,
      0,
      0,
      -1000,
      -5,
      -4,
      -3,
      3,
      Infinity,
      7
    ]);
    const inputValidity = new Uint32Array([1, 1, 1, 1]);
    const decoded = fixture.destinations(4, 3);
    graph.add(
      new GPUModelMaskDecoder({
        device,
        model,
        geometry,
        method: 'nearest',
        topK: 3,
        predictions: allocate('float32', predictions).view,
        inputValidity: allocate('uint32', inputValidity).view,
        parameters: allocate(
          'float32',
          getGPUModelMaskDecoderParameterValues({confidenceThreshold: 0.5})
        ).view,
        output: decoded.output
      })
    );
    fixture.submit();
    const actual = await decoded.read();
    expectDecoded(
      actual,
      decodeMaskOnCPU({
        model,
        sourceSize,
        modelSize: sourceSize,
        predictions,
        inputValidity,
        method: 'nearest',
        topK: 3,
        confidenceThreshold: 0.5
      })
    );
    expect(actual.classIds).toEqual([0, 0, 2, UNKNOWN]);
    expect(actual.topClassIds).toEqual([0, 0, 2, UNKNOWN, 2, 1, 1, UNKNOWN, 1, 2, 0, UNKNOWN]);
    expect(actual.topProbabilities[1]).toBe(0.5);
    expect(actual.topProbabilities[4]).toBe(0);
    expect(actual.topProbabilities[8]).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('retains small softmax terms for decoding and preserves the legacy confidence word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  const {graph, allocate} = fixture;
  try {
    const model = makeLogitModel(
      'NHWC',
      'float32',
      Array.from({length: 32}, (_, index) => `class${index}`)
    );
    const sourceSize = [2, 1] as const;
    const sourceGrid = {...ROTATED_GRID, width: 2, height: 1};
    const predictions = new Float32Array(64).fill(-17);
    for (const index of [0, 1, 32, 63]) predictions[index] = 0;
    const inputValidity = new Uint32Array([1, 1]);
    const legacyProbability = allocate('float32', 2);
    const legacyBands = Array.from({length: 32}, (_, classIndex) =>
      makeGPURasterBand(
        allocate(
          'float32',
          new Float32Array([predictions[classIndex], predictions[32 + classIndex]])
        ).view,
        sourceGrid,
        {id: `class${classIndex}`}
      )
    );
    graph.add(
      new GPURasterPredictionConfidence({
        grid: sourceGrid,
        input: [legacyBands],
        inputKind: 'logit',
        output: {
          argmaxClass: allocate('uint32', 2).view,
          maximumProbability: legacyProbability.view,
          margin: allocate('float32', 2).view,
          normalizedEntropy: allocate('float32', 2).view,
          validity: allocate('uint32', 2).view
        }
      })
    );
    const decoded = fixture.destinations(2, 2);
    graph.add(
      new GPUModelMaskDecoder({
        device,
        model,
        geometry: getGPUModelTensorGeometry(sourceGrid, model),
        predictions: allocate('float32', predictions).view,
        inputValidity: allocate('uint32', inputValidity).view,
        parameters: allocate('float32', new Float32Array([0.5])).view,
        topK: 2,
        output: decoded.output
      })
    );
    fixture.submit();
    const actual = await decoded.read();
    expectDecoded(
      actual,
      decodeMaskOnCPU({
        model,
        sourceSize,
        modelSize: sourceSize,
        predictions,
        inputValidity,
        topK: 2,
        confidenceThreshold: 0.5
      })
    );
    const expectedProbability = Math.fround(1 / (2 + 30 * Math.exp(-17)));
    // The first row adds the tied class before any small terms in the legacy sum.
    expect((await readUint32(legacyProbability.buffer))[0]).toBe(0x3f000000);
    expect(actual.classIds).toEqual([UNKNOWN, UNKNOWN]);
    expect(actual.validity).toEqual([0, 0]);
    expect(actual.topClassIds).toEqual([0, 0, 1, 31]);
    for (const probability of actual.topProbabilities) {
      expect(probability).toBeLessThan(0.5);
      expect(Math.abs(probability - expectedProbability)).toBeLessThanOrEqual(2 ** -24);
    }
  } finally {
    fixture.destroy();
  }
});

it('agrees with the tensor output argmax at a midpoint rounded to a tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  const {graph, allocate} = fixture;
  try {
    const scene = makeMidpointTieScene();
    const decoded = fixture.destinations(3, 2);
    const legacyClasses = allocate('uint32', 3);
    const legacyLogits = allocate('float32', 6);
    const inputs = {
      device,
      model: scene.model,
      geometry: getGPUModelTensorGeometry(scene.sourceGrid, scene.model, scene.modelSize),
      predictions: allocate('float32', scene.predictions).view,
      inputValidity: allocate('uint32', scene.inputValidity).view
    };
    graph.add(new GPUModelMaskDecoder({...inputs, topK: scene.topK, output: decoded.output}));
    graph.add(
      new GPUModelTensorOutput({
        ...inputs,
        output: {
          classIds: legacyClasses.view,
          values: legacyLogits.view,
          validity: allocate('uint32', 3).view,
          status: {complete: allocate('uint32', 1).view}
        }
      })
    );
    fixture.submit();
    const actual = await decoded.read();
    expectDecoded(actual, decodeMaskOnCPU(scene));
    expect(actual.classIds).toEqual([0, 0, 1]);
    expect(actual.classIds).toEqual(await readUint32(legacyClasses.buffer));
    expect([actual.topClassIds[1], actual.topClassIds[4]]).toEqual([0, 1]);
    const mappedLogits = await readFloat32(legacyLogits.buffer);
    expect([mappedLogits[1], mappedLogits[4]]).toEqual([1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('distinguishes nearest and bilinear on a vertically resized grid and tests tap validity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  const {graph, allocate} = fixture;
  try {
    const model = makeLogitModel('NHWC', 'float32', ['first', 'second']);
    const sourceGrid = {...ROTATED_GRID, width: 1, height: 4};
    const sourceSize = [1, 4] as const;
    const modelSize = [1, 2] as const;
    const predictions = new Float32Array([2, 0, 0, 8]);
    const inputValidity = new Uint32Array([1, 1]);
    const predictionValidity = allocate('uint32', new Uint32Array([1, 1]));
    const inputs = {
      device,
      model,
      geometry: getGPUModelTensorGeometry(sourceGrid, model, modelSize),
      predictions: allocate('float32', predictions).view,
      inputValidity: allocate('uint32', inputValidity).view,
      predictionValidity: predictionValidity.view
    };
    const reference = {model, sourceSize, modelSize, predictions, inputValidity, topK: 1};
    const methods = ['nearest', 'bilinear'] as const;
    const outputs = methods.map(method => {
      const {output, read} = fixture.destinations(4, 1);
      graph.add(new GPUModelMaskDecoder({...inputs, id: `vertical-${method}`, method, output}));
      return read;
    });
    fixture.submit();
    const [nearest, bilinear] = await Promise.all(outputs.map(read => read()));
    expectDecoded(nearest, decodeMaskOnCPU({...reference, method: 'nearest'}));
    expectDecoded(bilinear, decodeMaskOnCPU({...reference, method: 'bilinear'}));
    // Source row 1 lands at model row 1/4. Nearest takes [2, 0]; bilinear gets [1.5, 2].
    expect(nearest.classIds).toEqual([0, 0, 1, 1]);
    expect(bilinear.classIds).toEqual([0, 1, 1, 1]);

    const mask = new Uint32Array([1, 0]);
    predictionValidity.buffer.write(mask);
    fixture.submit();
    const [maskedNearest, maskedBilinear] = await Promise.all(outputs.map(read => read()));
    expectDecoded(
      maskedNearest,
      decodeMaskOnCPU({...reference, method: 'nearest', predictionValidity: mask})
    );
    expectDecoded(
      maskedBilinear,
      decodeMaskOnCPU({...reference, method: 'bilinear', predictionValidity: mask})
    );
    expect(maskedNearest.classIds[1]).toBe(0);
    expect(maskedBilinear.classIds[1]).toBe(UNKNOWN);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {method: 'bilinear', value: 2 ** 125},
  {method: 'nearest', value: (2 - 2 ** -23) * 2 ** 127}
] as const)('decodes a constant large field within the $method range', async ({method, value}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  const {graph, allocate} = fixture;
  try {
    const model = makeLogitModel('NCHW', 'float32', ['only']);
    const sourceGrid = {...ROTATED_GRID, width: 9, height: 9};
    const modelSize = [5, 5] as const;
    const decoded = fixture.destinations(81, 1);
    graph.add(
      new GPUModelMaskDecoder({
        device,
        model,
        method,
        geometry: getGPUModelTensorGeometry(sourceGrid, model, modelSize),
        predictions: allocate('float32', new Float32Array(25).fill(value)).view,
        inputValidity: allocate('uint32', new Uint32Array(25).fill(1)).view,
        output: decoded.output
      })
    );
    fixture.submit();
    const actual = await decoded.read();
    // Includes source pixel (1, 1), which samples (1/3, 1/3) in bilinear mode.
    expect(actual.classIds).toEqual(Array(81).fill(0));
    expect(actual.validity).toEqual(Array(81).fill(1));
    expect(actual.topClassIds).toEqual(Array(81).fill(0));
    expect(actual.topProbabilities).toEqual(Array(81).fill(1));
    expect(actual.complete).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('uses the existing packed binary16 word layout on odd logit counts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  const {graph, allocate} = fixture;
  try {
    const model = makeLogitModel('NHWC', 'float16');
    const sourceGrid = {...ROTATED_GRID, width: 1, height: 1};
    const sourceSize = [1, 1] as const;
    const geometry = getGPUModelTensorGeometry(sourceGrid, model);
    const words = new Uint32Array([0x42003c00, 0x7e004000]); // 1, 3, 2, unused NaN padding.
    const predictions = allocate('uint32', words);
    const inputValidity = new Uint32Array([1]);
    const decoded = fixture.destinations(1, 1);
    const props = {
      device,
      model,
      geometry,
      predictions: predictions.view,
      inputValidity: allocate('uint32', inputValidity).view,
      output: decoded.output
    };
    if (!device.features.has('shader-f16')) {
      expect(() => new GPUModelMaskDecoder(props)).toThrow(
        'model-mask-decoder model.output.dtype float16 requires device feature shader-f16'
      );
      return;
    }
    graph.add(new GPUModelMaskDecoder(props));
    fixture.submit();
    expectDecoded(
      await decoded.read(),
      decodeMaskOnCPU({
        model,
        sourceSize,
        modelSize: sourceSize,
        predictions: [1, 3, 2],
        inputValidity,
        topK: 1
      })
    );
    expect(await readUint32(predictions.buffer)).toEqual([...words]);
  } finally {
    fixture.destroy();
  }
});
