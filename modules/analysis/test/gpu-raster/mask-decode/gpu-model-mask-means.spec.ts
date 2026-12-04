// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUModelMaskDecoder,
  getGPUModelMaskDecoderParameterValues
} from '../../../src/raster-analysis/model-tensor/mask-decode/index';
import {createMaskMeanLogitNodes} from '../../../src/raster-analysis/model-tensor/mask-decode/mask-mean-logits';
import {getGPUModelTensorGeometry} from '../../../src/raster-analysis/model-tensor/model-tensor-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {ROTATED_GRID} from '../model-tensor/model-tensor-fixtures';
import {makeLogitModel, UNKNOWN} from './mask-decode-oracle';
import {
  decodeMaskMeansOnCPU,
  getMaskMeanLogitsOnCPU,
  makeMaskMeanBoundaryScene,
  makeMaskMeanScene,
  makeMaskMeanThresholdScene
} from './mask-mean-oracle';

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
      view: importGraphBuffer(graph, `mean-port-${buffers.length}`, buffer, format, length)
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
      read: async () => ({
        classIds: await readUint32(classIds.buffer),
        validity: await readUint32(validity.buffer),
        topClassIds: await readUint32(topClassIds.buffer),
        topProbabilities: await readFloat32(topProbabilities.buffer),
        complete: (await readUint32(complete.buffer))[0]
      }),
      probabilityWords: () => readUint32(topProbabilities.buffer)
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

it.each([
  'NCHW',
  'NHWC'
] as const)('decodes %s class-mean scores through the affine mapping and replays missing data', async layout => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, destinations, submit, destroy} = makeFixture(device);
  try {
    const scene = makeMaskMeanScene(layout);
    const {model, dimensions} = scene;
    const geometry = getGPUModelTensorGeometry(scene.sourceGrid, model, scene.modelSize);
    const predictionComplete = allocate('uint32', new Uint32Array([1]));
    const threshold = allocate('float32', getGPUModelMaskDecoderParameterValues(scene));
    const embeddings = allocate('float32', scene.embeddings);
    const classMeans = allocate('float32', scene.classMeans);
    const classMeanValidity = allocate('uint32', scene.classMeanValidity);
    const decoded = destinations(14, scene.topK);
    const explicit = destinations(14, scene.topK);
    const allMeans = new Uint32Array([1, 1, 1, 1]);
    const explicitLogits = Float32Array.from(
      getMaskMeanLogitsOnCPU({...scene, classMeanValidity: allMeans}).predictions
    );
    const predictions = allocate('float32', explicitLogits);
    const common = {
      device,
      model,
      geometry,
      inputValidity: allocate('uint32', scene.inputValidity).view,
      predictionValidity: allocate('uint32', scene.predictionValidity).view,
      sourceValidity: allocate('uint32', scene.sourceValidity).view,
      predictionStatus: {complete: predictionComplete.view},
      topK: scene.topK,
      parameters: threshold.view
    };
    const decoder = new GPUModelMaskDecoder({
      ...common,
      nearestClassMean: {
        dimensions,
        embeddings: embeddings.view,
        classMeans: classMeans.view,
        classMeanValidity: classMeanValidity.view
      },
      output: decoded.output
    });
    graph.add(decoder);
    graph.add(
      new GPUModelMaskDecoder({
        ...common,
        id: 'explicit-mask-logits',
        predictions: predictions.view,
        output: explicit.output
      })
    );
    expect(decoder.geometry.sourceGrid).toEqual(scene.sourceGrid);
    expect(decoder.classNames).toEqual(['left', 'absent', 'right', 'other']);
    async function compare(options: Parameters<typeof decodeMaskMeansOnCPU>[0]) {
      submit();
      const expected = decodeMaskMeansOnCPU(options);
      const actual = await decoded.read();
      expect(actual.classIds).toEqual([...expected.classIds]);
      expect(actual.validity).toEqual([...expected.validity]);
      expect(actual.topClassIds).toEqual([...expected.topClassIds]);
      expect(actual.complete).toBe(expected.complete);
      actual.topProbabilities.forEach((probability, slot) => {
        const reference = expected.topProbabilities[slot];
        if (Number.isNaN(reference)) {
          expect(probability).toBeNaN();
        } else {
          expect(Number.isFinite(probability)).toBe(true);
          expect(Math.abs(probability - reference)).toBeLessThanOrEqual(2e-6);
        }
      });
      return actual;
    }

    const initial = await compare(scene);
    expect(initial.classIds[1]).toBe(UNKNOWN);
    expect([initial.topClassIds[1], initial.topClassIds[15]]).toEqual([0, 2]);
    expect(initial.topClassIds[43]).toBe(UNKNOWN);

    // Removing the threshold accepts the tie winner while keeping the ranks and probabilities.
    threshold.buffer.write(getGPUModelMaskDecoderParameterValues());
    const unthresholded = await compare({...scene, confidenceThreshold: 0});
    expect(unthresholded.classIds[1]).toBe(0);
    expect(unthresholded.topProbabilities).toEqual(initial.topProbabilities);

    // All classes available: the exactly representable distance logits and explicit input
    // exercise the same decoder path and yield the same output words.
    classMeanValidity.buffer.write(allMeans);
    const fullSchema = {...scene, classMeanValidity: allMeans, confidenceThreshold: 0};
    const actual = await compare(fullSchema);
    expect(actual).toEqual(await explicit.read());
    expect(await decoded.probabilityWords()).toEqual(await explicit.probabilityWords());
    expect(await readUint32(predictions.buffer)).toEqual([
      ...new Uint32Array(explicitLogits.buffer)
    ]);

    // A nonfinite mean is missing even when its validity flag is set. Remaining class IDs
    // keep their original indices and the former rank-four contents are cleared on replay.
    const nonfiniteMeans = new Float32Array([0, 0, 1, 0, 2, 0, NaN, 2]);
    classMeans.buffer.write(nonfiniteMeans);
    await compare({...fullSchema, classMeans: nonfiniteMeans});
    classMeans.buffer.write(scene.classMeans);

    // Admitted components can still yield a score over the distance ceiling.
    const wideEmbeddings = scene.embeddings.slice();
    wideEmbeddings.set([2 ** 62, 1.125 * 2 ** 62], 6);
    embeddings.buffer.write(wideEmbeddings);
    const overLimit = await compare({...fullSchema, embeddings: wideEmbeddings});
    expect(overLimit.classIds[4]).toBe(UNKNOWN);

    embeddings.buffer.write(scene.embeddings);

    // A present prototype that would overflow the distance invalidates cells even
    // though other means have usable distances. Masking it restores ordinary results.
    const wideMeans = new Float32Array([0, 0, 1, 0, 2, 0, 3e38, 0]);
    classMeanValidity.buffer.write(allMeans);
    classMeans.buffer.write(wideMeans);
    const overflowed = await compare({...fullSchema, classMeans: wideMeans});
    expect(overflowed.classIds[0]).toBe(UNKNOWN);
    const maskedWideMean = new Uint32Array([1, 1, 1, 0]);
    classMeanValidity.buffer.write(maskedWideMean);
    const masked = await compare({
      ...fullSchema,
      classMeans: wideMeans,
      classMeanValidity: maskedWideMean
    });
    expect(masked.classIds[0]).toBe(0);
    classMeans.buffer.write(scene.classMeans);
    classMeanValidity.buffer.write(allMeans);

    expect((await compare(fullSchema)).classIds[0]).toBe(0);
    const noMeans = new Uint32Array(4);
    classMeanValidity.buffer.write(noMeans);
    expect((await compare({...fullSchema, classMeanValidity: noMeans})).complete).toBe(1);
    classMeanValidity.buffer.write(allMeans);
    predictionComplete.buffer.write(new Uint32Array([0]));
    await compare({...fullSchema, predictionComplete: 0});
    predictionComplete.buffer.write(new Uint32Array([1]));
    expect((await compare(fullSchema)).classIds[0]).toBe(0);
    predictionComplete.buffer.write(new Uint32Array([2]));
    await compare({...fullSchema, predictionComplete: 2});
    predictionComplete.buffer.write(new Uint32Array([1]));
    await compare(fullSchema);
  } finally {
    destroy();
  }
});

it('preserves the direct-logit confidence word when the class-mean route meets the threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, destinations, submit, destroy} = makeFixture(device);
  try {
    const scene = makeMaskMeanThresholdScene();
    const {model, dimensions, confidenceThreshold} = scene;
    const predictions = new Float32Array([0, -16.25]);
    const meanResult = destinations(1, 1);
    const explicitResult = destinations(1, 1);
    const parameters = allocate('float32', new Float32Array([confidenceThreshold]));
    const common = {
      device,
      model,
      geometry: getGPUModelTensorGeometry(scene.sourceGrid, model),
      inputValidity: allocate('uint32', scene.inputValidity).view,
      parameters: parameters.view
    };
    graph.add(
      new GPUModelMaskDecoder({
        ...common,
        nearestClassMean: {
          dimensions,
          embeddings: allocate('float32', scene.embeddings).view,
          classMeans: allocate('float32', scene.classMeans).view
        },
        output: meanResult.output
      })
    );
    graph.add(
      new GPUModelMaskDecoder({
        ...common,
        id: 'inclusive-explicit-logits',
        predictions: allocate('float32', predictions).view,
        output: explicitResult.output
      })
    );
    const meanReference = decodeMaskMeansOnCPU(scene);
    const inclusive = {
      classIds: [0],
      validity: [1],
      topClassIds: [0],
      topProbabilities: [...meanReference.topProbabilities],
      complete: 1
    };
    const directLogits = {
      ...inclusive,
      classIds: [UNKNOWN],
      validity: [0],
      topProbabilities: [1 - 2 ** -23]
    };
    submit();
    expect(await meanResult.read()).toEqual(inclusive);
    expect(await meanResult.probabilityWords()).toEqual([0x3f7fffff]);
    expect(await explicitResult.read()).toEqual(directLogits);
    expect(await explicitResult.probabilityWords()).toEqual([0x3f7ffffe]);
    parameters.buffer.write(new Float32Array([1]));
    submit();
    expect(await meanResult.read()).toEqual({...inclusive, classIds: [UNKNOWN], validity: [0]});
    expect(await explicitResult.read()).toEqual(directLogits);
  } finally {
    destroy();
  }
});

it('admits exact and rounded-equal distance scores at the float32 ceiling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, destinations, submit, destroy} = makeFixture(device);
  try {
    const scene = makeMaskMeanBoundaryScene();
    const result = destinations(3, 1);
    graph.add(
      new GPUModelMaskDecoder({
        device,
        model: scene.model,
        geometry: getGPUModelTensorGeometry(scene.sourceGrid, scene.model),
        inputValidity: allocate('uint32', scene.inputValidity).view,
        nearestClassMean: {
          dimensions: scene.dimensions,
          embeddings: allocate('float32', scene.embeddings).view,
          classMeans: allocate('float32', scene.classMeans).view
        },
        output: result.output
      })
    );
    submit();
    const expected = decodeMaskMeansOnCPU(scene);
    expect(await result.read()).toEqual({
      classIds: [...expected.classIds],
      validity: [1, 1, 0],
      topClassIds: [0, 0, UNKNOWN],
      topProbabilities: [1, 1, NaN],
      complete: 1
    });
  } finally {
    destroy();
  }
});

it('retains a class that wins only after interpolation when topK is one', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, destinations, submit, destroy} = makeFixture(device);
  try {
    const sourceGrid = {...ROTATED_GRID, width: 3, height: 1};
    const model = makeLogitModel('NHWC', 'float32', ['left', 'middle', 'right']);
    const scene = {
      model,
      sourceSize: [3, 1] as const,
      modelSize: [2, 1] as const,
      dimensions: 1,
      embeddings: new Float32Array([0, 2]),
      classMeans: new Float32Array([0, 1, 2]),
      inputValidity: new Uint32Array([1, 1]),
      topK: 1
    };
    const result = destinations(3, 1);
    graph.add(
      new GPUModelMaskDecoder({
        device,
        model,
        geometry: getGPUModelTensorGeometry(sourceGrid, model, scene.modelSize),
        inputValidity: allocate('uint32', scene.inputValidity).view,
        topK: 1,
        nearestClassMean: {
          dimensions: scene.dimensions,
          embeddings: allocate('float32', scene.embeddings).view,
          classMeans: allocate('float32', scene.classMeans).view
        },
        output: result.output
      })
    );
    submit();
    const actual = await result.read();
    const expected = decodeMaskMeansOnCPU(scene);
    expect(actual.classIds).toEqual([0, 1, 2]);
    expect(actual.topClassIds).toEqual([...expected.topClassIds]);
    expect(actual.validity).toEqual([1, 1, 1]);
    expect(actual.complete).toBe(1);
    expect(actual.topProbabilities[1]).toBeCloseTo(Math.E / (Math.E + 2), 6);
    actual.topProbabilities.forEach((value, cell) => {
      expect(Math.abs(value - expected.topProbabilities[cell])).toBeLessThanOrEqual(2e-6);
    });
  } finally {
    destroy();
  }
});

it.each([
  'NCHW',
  'NHWC'
] as const)('writes the negative squared-distance words to the %s tensor before mapping', async layout => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, allocate, submit, destroy} = makeFixture(device);
  try {
    const model = makeLogitModel(layout, 'float32', ['first', 'second']);
    const geometry = getGPUModelTensorGeometry({...ROTATED_GRID, width: 2, height: 1}, model);
    const {predictions, nodes} = createMaskMeanLogitNodes(graph, 'raw-mean-scores', geometry, 2, {
      layout,
      nearestClassMean: {
        dimensions: 2,
        embeddings: allocate('float32', new Float32Array([1, 3, 4, 2])).view,
        classMeans: allocate('float32', new Float32Array([0, 2, 2, 0])).view
      }
    });
    for (const node of nodes) graph.add(node);
    const logitWords = allocate('uint32', 4);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'read-raw-mean-logit-words',
        operation: 'test-mask-mean-logits',
        invocationCount: 4,
        bindings: [
          getWGSLKernelBinding('predictions', predictions),
          getWGSLKernelBinding('logitWords', logitWords.view, 'read_write')
        ],
        body: /* wgsl */ `
logitWords[logitWordsOffset + index] = bitcast<u32>(predictions[predictionsOffset + index]);`
      })
    );
    submit();
    // Per-cell scores are [-2, -10] and [-16, -8]. The latter arrives from the
    // similarity search in the reverse class order.
    const expected = new Float32Array(layout === 'NHWC' ? [-2, -10, -16, -8] : [-2, -16, -10, -8]);
    expect(await readUint32(logitWords.buffer)).toEqual([...new Uint32Array(expected.buffer)]);
  } finally {
    destroy();
  }
});
