// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUModelMaskDecoder,
  type GPUModelMaskDecoderNearestClassMeanProps
} from '../../../src/raster-analysis/model-tensor/mask-decode/gpu-model-mask-decoder';
import {getMaskDecodeKernel} from '../../../src/raster-analysis/model-tensor/mask-decode/mask-decode-kernels';
import {getGPUModelTensorGeometry} from '../../../src/raster-analysis/model-tensor/model-tensor-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {UNKNOWN} from './mask-decode-oracle';
import {
  decodeMaskMeansOnCPU,
  getMaskMeanLogitsOnCPU,
  makeMaskMeanBoundaryScene,
  makeMaskMeanScene,
  makeMaskMeanThresholdScene
} from './mask-mean-oracle';

function makeFixture() {
  const scene = makeMaskMeanScene();
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {maxBindingsPerBindGroup: 16, maxBindGroups: 4});
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `means-port-${viewCount++}`, format, length);
  const props: GPUModelMaskDecoderNearestClassMeanProps = {
    device,
    model: scene.model,
    geometry: getGPUModelTensorGeometry(scene.sourceGrid, scene.model, scene.modelSize),
    nearestClassMean: {
      dimensions: scene.dimensions,
      embeddings: view('float32', 10),
      classMeans: view('float32', 8),
      classMeanValidity: view('uint32', 4)
    },
    inputValidity: view('uint32', 14),
    topK: 4,
    output: {
      classIds: view('uint32', 14),
      validity: view('uint32', 14),
      topClassIds: view('uint32', 56),
      topProbabilities: view('float32', 56),
      status: {complete: view('uint32', 1)}
    }
  };
  return {graph, props, view};
}

it('validates the scoring route, packed shapes, graph ownership and input aliases', () => {
  const {props, view, graph} = makeFixture();
  const {nearestClassMean} = props;
  const other = makeFixture();
  const cases: [Partial<typeof nearestClassMean>, string][] = [
    [{dimensions: 0}, 'dimensions must be an integer in [1, 1024]'],
    [{dimensions: 2.5}, 'dimensions must be an integer in [1, 1024]'],
    [{dimensions: 1025}, 'dimensions must be an integer in [1, 1024]'],
    [
      {embeddings: view('uint32', 10) as never},
      'embeddings must be packed, uint32-aligned float32'
    ],
    [{embeddings: view('float32', 9)}, 'embeddings must have 10 rows'],
    [{classMeans: view('uint32', 8) as never}, 'classMeans must be packed, uint32-aligned float32'],
    [{classMeans: view('float32', 7)}, 'classMeans must have 8 rows'],
    [
      {classMeanValidity: view('float32', 4) as never},
      'classMeanValidity must be packed, uint32-aligned uint32'
    ],
    [{classMeanValidity: view('uint32', 3)}, 'classMeanValidity must have 4 rows'],
    [
      {embeddings: other.view('float32', 10)},
      'embeddings must belong to the graph of output.classIds'
    ]
  ];
  for (const [patch, message] of cases) {
    expect(
      () => new GPUModelMaskDecoder({...props, nearestClassMean: {...nearestClassMean, ...patch}})
    ).toThrow(`model-mask-decoder nearestClassMean.${message}`);
  }
  expect(() => new GPUModelMaskDecoder({...props, nearestClassMean: null!})).toThrow(
    'model-mask-decoder nearestClassMean must supply embeddings, classMeans and dimensions'
  );
  expect(() => new GPUModelMaskDecoder({...props, nearestClassMean: undefined!})).toThrow(
    'model-mask-decoder predictions must supply the logit view when nearestClassMean is omitted'
  );
  expect(
    () => new GPUModelMaskDecoder({...props, predictions: view('float32', 20) as never})
  ).toThrow('model-mask-decoder predictions must be omitted with nearestClassMean');
  const alias = graph.createDataView(props.output.classIds.buffer, {
    format: 'uint32',
    length: 4
  });
  expect(
    () =>
      new GPUModelMaskDecoder({
        ...props,
        nearestClassMean: {...nearestClassMean, classMeanValidity: alias}
      })
  ).toThrow('model-mask-decoder outputs must not share buffers with inputs');
});

it('requires a float32 logit schema and preflights the upstream search binding count', () => {
  const {props} = makeFixture();
  const {output} = props.model;
  if (output.kind !== 'logit') throw new Error('The mask mean fixture requires a logit schema');
  const model: typeof props.model = {...props.model, output: {...output, dtype: 'float16'}};
  const features = vi.spyOn(props.device.features, 'has').mockReturnValue(true);
  try {
    expect(() => new GPUModelMaskDecoder({...props, model})).toThrow(
      'model-mask-decoder model.output.dtype must be float32 with nearestClassMean'
    );
  } finally {
    features.mockRestore();
  }
  Object.assign(props.device.limits, {maxStorageBuffersPerShaderStage: 6});
  expect(() => new GPUModelMaskDecoder(props)).toThrow(
    'model-mask-decoder storage buffer count must be at most 6'
  );
});

it('captures the input shape and supplies checked row masks before searching for scores', () => {
  const {props, graph} = makeFixture();
  const decoder = new GPUModelMaskDecoder(props);
  props.nearestClassMean.dimensions = 3;
  const nodes = decoder.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(decoder.estimatedCommandNodeCount);
  const preflight = nodes[0];
  expect(preflight.id).toBe('model-mask-decoder-check-class-mean-components');
  const querySetup = nodes.find(node => node.id.includes('-initialize-query-tile-'));
  const meanSetup = nodes.find(node => node.id.includes('-prepare-dataset-tile-'));
  const readsBuffer = (name: string) =>
    expect.objectContaining({
      usage: 'storage-read',
      buffer: expect.objectContaining({
        buffer: expect.objectContaining({id: `model-mask-decoder-internal-class-mean-${name}`})
      })
    });
  expect(querySetup?.resources).toContainEqual(readsBuffer('query-validity'));
  expect(meanSetup?.resources).toContainEqual(readsBuffer('mean-validity'));
  const localNodes = nodes.slice(-3);
  expect(localNodes.map(node => node.id)).toEqual([
    'model-mask-decoder-scatter-class-mean-logits',
    'model-mask-decoder-map-logits',
    'model-mask-decoder-decode-mask'
  ]);
  const sources = getParsedKernelSources([preflight, ...localNodes]);
  expect(sources.get(preflight.id)).toContain('const DIMENSIONS = 2u');
  expect(sources.get(preflight.id)).toContain('largestComponent <= maximumComponentBits');
  expect(sources.get(preflight.id)).toContain('u32(available && !withinRange)');
  expect(sources.get(localNodes[0].id)).toContain('classIndex * 5u + cell');
  expect(sources.get(localNodes[0].id)).toContain('resultCount == candidateCount');
  expect(sources.get(localNodes[0].id)).toContain('unsafeMeans[unsafeMeansOffset + classIndex]');
  expect(sources.get(localNodes[1].id)).toContain('sampleModelBilinear(horizontal, vertical');
  expect(sources.get(localNodes[2].id)).toContain('rank = retainedCount');
});

it('derives the class-mean threshold word from binary64 and keeps the direct-logit normalization', () => {
  const scene = makeMaskMeanThresholdScene();
  const tail = Math.exp(-16.25);
  expect(Math.fround(1 / Math.fround(1 + tail))).toBe(1 - 2 ** -23);
  expect(Math.fround(1 / (1 + tail))).toBe(scene.confidenceThreshold);
  const reference = decodeMaskMeansOnCPU(scene);
  expect(reference.classIds[0]).toBe(0);
  expect(reference.validity[0]).toBe(1);
  expect(reference.topProbabilities[0]).toBe(scene.confidenceThreshold);
  const directLogits = getMaskDecodeKernel(1, 2, 1, true, false);
  expect(directLogits.body).toContain(
    'let normalized = memberProbability(prediction.values[classIndex], prediction.exponentialTail);'
  );
  expect(directLogits.declarations).not.toContain('fn maskClassProbability');
  const classMeans = getMaskDecodeKernel(1, 2, 1, true, false, true);
  expect(classMeans.body).toContain('let probability = maskClassProbability(');
  expect(classMeans.declarations).toContain('getAdditionRoundingError(1.0, tail, denominator)');
});

it('uses the accumulated float32 word to admit distances at the ceiling', () => {
  const scene = makeMaskMeanBoundaryScene();
  const exactButAbove = 2 ** 125 + 2 ** 100;
  expect(exactButAbove).toBeGreaterThan(2 ** 125);
  expect(Math.fround(exactButAbove)).toBe(2 ** 125);
  const logits = getMaskMeanLogitsOnCPU(scene);
  expect(logits.predictions[0]).toBe(-(2 ** 125));
  expect(logits.predictions[1]).toBe(-exactButAbove);
  expect(logits.predictions[2]).toBeNaN();
  expect([...decodeMaskMeansOnCPU(scene).classIds]).toEqual([0, 0, UNKNOWN]);
});

it('derives negative squared distances, in-between ties, and unknown ranks by hand', () => {
  const scene = makeMaskMeanScene();
  const logits = getMaskMeanLogitsOnCPU({...scene, model: makeMaskMeanScene('NHWC').model});
  expect(logits.classIndices).toEqual([0, 2, 3]);
  expect([...logits.predictions.slice(3, 12)].map(score => score + 0)).toEqual([
    0, -4, -4, -5, -1, -5, -4, -8, 0
  ]);
  const reference = decodeMaskMeansOnCPU(scene);
  expect([...reference.classIds.slice(0, 7)]).toEqual([0, UNKNOWN, 2, 3, 3, UNKNOWN, UNKNOWN]);
  expect([1, 15, 29, 43].map(slot => reference.topClassIds[slot])).toEqual([0, 2, 3, UNKNOWN]);
  expect(reference.topProbabilities[1]).toBe(Math.fround(1 / (2 + Math.exp(-2))));
  expect(reference.topProbabilities[29]).toBe(Math.fround(Math.exp(-2) / (2 + Math.exp(-2))));
  expect(reference.topProbabilities[43]).toBeNaN();
  expect(reference.complete).toBe(1);

  const empty = decodeMaskMeansOnCPU({...scene, classMeanValidity: new Uint32Array(4)});
  expect([...empty.classIds]).toEqual(Array(14).fill(UNKNOWN));
  expect(empty.complete).toBe(1);
  expect(decodeMaskMeansOnCPU({...scene, predictionComplete: 0}).complete).toBe(0);
});
