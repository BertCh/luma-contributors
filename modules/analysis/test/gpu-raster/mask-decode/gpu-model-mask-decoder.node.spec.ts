// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getGPUModelTensorGeometry} from '../../../src/raster-analysis/model-tensor/model-tensor-parameters';
import {
  GPUModelMaskDecoder,
  GPU_MODEL_MASK_UNKNOWN_LABEL,
  getGPUModelMaskDecoderParameterValues,
  type GPUModelMaskDecoderProps
} from '../../../src/raster-analysis/model-tensor/mask-decode/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {makeModel, ROTATED_GRID} from '../model-tensor/model-tensor-fixtures';
import {
  decodeMaskOnCPU,
  makeLogitModel,
  makeMidpointTieScene,
  makeTranslatedMaskScene,
  UNKNOWN
} from './mask-decode-oracle';

function makeFixture(model = makeLogitModel()) {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {maxBindingsPerBindGroup: 16, maxBindGroups: 4});
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `port-${viewCount++}`, format, length);
  const geometry = getGPUModelTensorGeometry(ROTATED_GRID, model);
  const props: GPUModelMaskDecoderProps = {
    device,
    model,
    geometry,
    predictions: view(
      model.output.dtype === 'float32' ? 'float32' : 'uint32',
      geometry.predictionWordCount
    ),
    inputValidity: view('uint32', geometry.tensorGrid.width * geometry.tensorGrid.height),
    predictionValidity: view('uint32', geometry.predictionSize[0] * geometry.predictionSize[1]),
    sourceValidity: view('uint32', 6),
    predictionStatus: {complete: view('uint32', 1)},
    parameters: view('float32', 1),
    topK: 2,
    output: {
      classIds: view('uint32', 6),
      validity: view('uint32', 6),
      topClassIds: view('uint32', 12),
      topProbabilities: view('float32', 12),
      status: {complete: view('uint32', 1)}
    }
  };
  return {graph, props, view};
}

it('uses the model-mask-decoder ID and names the schema, interpolation and rank limits', () => {
  const {props} = makeFixture();
  const nonLogit = makeFixture(makeModel()).props;
  expect(() => new GPUModelMaskDecoder(nonLogit)).toThrow(
    'model-mask-decoder model.output.kind must be logit'
  );
  const manyClasses = makeFixture(
    makeLogitModel(
      'NCHW',
      'float32',
      Array.from({length: 33}, (_, index) => `class${index}`)
    )
  ).props;
  expect(() => new GPUModelMaskDecoder(manyClasses)).toThrow(
    'model-mask-decoder model.output.classNames count must be an integer in [1, 32]'
  );
  for (const topK of [0, 1.5, 4, NaN]) {
    expect(() => new GPUModelMaskDecoder({...props, topK})).toThrow(
      'model-mask-decoder topK must be an integer in [1, 3]'
    );
  }
  expect(() => new GPUModelMaskDecoder({...props, method: 'cubic' as never})).toThrow(
    'model-mask-decoder method must be nearest or bilinear'
  );
  expect(() => new GPUModelMaskDecoder({...props, geometry: undefined!})).toThrow(
    'model-mask-decoder geometry must supply sourceGrid and modelSize'
  );
  expect(() => new GPUModelMaskDecoder({...props, output: undefined!})).toThrow(
    'model-mask-decoder output must supply classIds, validity, ranked views and status.complete'
  );
  expect(
    () => new GPUModelMaskDecoder({...props, output: {...props.output, status: undefined!}})
  ).toThrow('model-mask-decoder output.status must supply complete');
  expect(() => new GPUModelMaskDecoder({...props, predictionStatus: null!})).toThrow(
    'model-mask-decoder predictionStatus must supply complete'
  );
});

it('refuses wrong formats, lengths, graph ownership and aliases', () => {
  const {props, view} = makeFixture();
  const cases: readonly [Partial<GPUModelMaskDecoderProps>, string][] = [
    [{predictions: view('uint32', 18)}, 'predictions must be packed, uint32-aligned float32'],
    [{predictions: view('float32', 17)}, 'predictions must have 18 rows'],
    [{inputValidity: view('uint32', 5)}, 'inputValidity must have 6 rows'],
    [{predictionValidity: view('uint32', 5)}, 'predictionValidity must have 6 rows'],
    [{sourceValidity: view('uint32', 5)}, 'sourceValidity must have 6 rows'],
    [
      {predictionStatus: {complete: view('uint32', 2)}},
      'predictionStatus.complete must have 1 rows'
    ],
    [{parameters: view('float32', 2)}, 'parameters must have 1 rows'],
    [{output: {...props.output, classIds: view('uint32', 5)}}, 'output.classIds must have 6 rows'],
    [{output: {...props.output, validity: view('uint32', 5)}}, 'output.validity must have 6 rows'],
    [
      {output: {...props.output, topClassIds: view('uint32', 6)}},
      'output.topClassIds must have 12 rows'
    ],
    [
      {output: {...props.output, topProbabilities: view('float32', 6)}},
      'output.topProbabilities must have 12 rows'
    ],
    [
      {output: {...props.output, status: {complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    ],
    [
      {output: {...props.output, classIds: props.inputValidity}},
      'outputs must not share buffers with inputs'
    ]
  ];
  for (const [patch, message] of cases) {
    expect(() => new GPUModelMaskDecoder({...props, ...patch})).toThrow(
      `model-mask-decoder ${message}`
    );
  }
  expect(
    () =>
      new GPUModelMaskDecoder({
        ...props,
        output: {...props.output, validity: props.output.classIds}
      })
  ).toThrow(/^model-mask-decoder .*aligned binding byte ranges must not overlap/);
  const unsupportedStatus = {...props.output.status, overflow: view('uint32', 1)};
  expect(
    () => new GPUModelMaskDecoder({...props, output: {...props.output, status: unsupportedStatus}})
  ).toThrow(/^model-mask-decoder output\.status\.overflow/);
  const {view: otherView, graph: otherGraph} = makeFixture();
  expect(() => new GPUModelMaskDecoder({...props, predictions: otherView('float32', 18)})).toThrow(
    'model-mask-decoder predictions must belong to the graph of output.classIds'
  );
  const contributor = new GPUModelMaskDecoder(props);
  expect(() => contributor.getCommandNodes(otherGraph)).toThrow(
    'model-mask-decoder graph must match the graph of the caller views'
  );
});

it('refuses the maximal binding layout on a device with fewer than eight bindings', () => {
  const {props} = makeFixture();
  Object.assign(props.device.limits, {maxStorageBuffersPerShaderStage: 7});
  expect(() => new GPUModelMaskDecoder(props)).toThrow(
    'model-mask-decoder storage buffer count must be at most 7'
  );
});

it('packs an inclusive float32 confidence threshold and refuses malformed values', () => {
  expect([...getGPUModelMaskDecoderParameterValues()]).toEqual([0]);
  expect([...getGPUModelMaskDecoderParameterValues({confidenceThreshold: 1})]).toEqual([1]);
  expect([...getGPUModelMaskDecoderParameterValues({confidenceThreshold: 0.7})]).toEqual([
    Math.fround(0.7)
  ]);
  for (const confidenceThreshold of [-0.1, 1.01, NaN, Infinity]) {
    expect(() => getGPUModelMaskDecoderParameterValues({confidenceThreshold})).toThrow(
      /^model-mask-decoder confidenceThreshold must be a finite number in \[0, 1\]/
    );
  }
});

it('declares bounded cell kernels and snapshots compile-time fields and writable destinations', () => {
  const {graph, props, view} = makeFixture();
  recordWGSLKernelNodes(graph);
  const originalClasses = props.output.classIds;
  const originalPredictionComplete = props.predictionStatus!.complete;
  const approximation = view('uint32', 1);
  const predictionStatus = {complete: originalPredictionComplete, approximation};
  props.predictionStatus = predictionStatus;
  const contributor = new GPUModelMaskDecoder(props);
  props.topK = 1;
  props.method = 'nearest';
  props.output.classIds = view('uint32', 5);
  props.predictionStatus!.complete = view('uint32', 2);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  for (const node of nodes) {
    const record = getWGSLKernelNodeRecord(graph, node.id);
    expect(record?.bindings.find(binding => binding.name === 'predictionComplete')?.view).toBe(
      originalPredictionComplete
    );
    expect(record?.bindings.some(binding => binding.view === approximation)).toBe(false);
  }
  expect(contributor.classIdBand.storage.values).toBe(originalClasses);
  expect(contributor.classIdBand.noDataValue).toBe(GPU_MODEL_MASK_UNKNOWN_LABEL);
  expect(contributor.geometry.sourceGrid).toEqual(ROTATED_GRID);
  const sources = getParsedKernelSources(nodes);
  const mapping = sources.get('model-mask-decoder-map-logits')!;
  const decoding = sources.get('model-mask-decoder-decode-mask')!;
  expect(mapping).toContain('sampleModelBilinear(horizontal, vertical');
  expect(mapping).not.toContain('denominator +=');
  expect(decoding).toContain('const RANK_COUNT = 2u');
  expect(decoding).toContain('probability >= threshold');
  expect(decoding).toContain('predictionComplete[predictionCompleteOffset] == 1u');
  for (const {source} of sources.getConfigurations('model-mask-decoder-decode-mask')) {
    expect(getStorageBindingCount(source)).toBe(8);
  }
});

it('adds a decoder whose caller uses the old scratch names for input and output', () => {
  const {graph, props} = makeFixture();
  recordWGSLKernelNodes(graph);
  const validity = createTransientView(graph, 'model-mask-decoder-mapped-validity', 'uint32', 6);
  const predictions = createTransientView(graph, 'model-mask-decoder-mapped-logits', 'float32', 18);
  const contributor = new GPUModelMaskDecoder({
    ...props,
    predictions,
    output: {...props.output, validity}
  });
  expect(() => graph.add(contributor)).not.toThrow();
  const mapping = getWGSLKernelNodeRecord(graph, 'model-mask-decoder-map-logits');
  expect(mapping?.bindings.find(binding => binding.name === 'pixelValidity')?.view).toBe(validity);
  expect(mapping?.bindings.find(binding => binding.name === 'rasterValues')?.view.buffer.id).toBe(
    'model-mask-decoder-internal-mapped-logits'
  );
});

it('rounds a halfway interpolated score before resolving the class-index tie', () => {
  const result = decodeMaskOnCPU(makeMidpointTieScene());
  expect(result.classIds[1]).toBe(0);
  expect([result.topClassIds[1], result.topClassIds[4]]).toEqual([0, 1]);
  expect([result.topProbabilities[1], result.topProbabilities[4]]).toEqual([0.5, 0.5]);
});

it('matches hand-computed winners, runner-ups, threshold rejection and NaN propagation', () => {
  const scene = makeTranslatedMaskScene();
  const result = decodeMaskOnCPU({...scene, confidenceThreshold: 0.6});
  expect([...result.classIds]).toEqual([
    1,
    UNKNOWN,
    0,
    UNKNOWN,
    2,
    UNKNOWN,
    UNKNOWN,
    UNKNOWN,
    UNKNOWN,
    UNKNOWN,
    UNKNOWN,
    2,
    UNKNOWN,
    UNKNOWN
  ]);
  expect([...result.topClassIds].slice(0, 7)).toEqual([1, 0, 0, 0, 2, UNKNOWN, UNKNOWN]);
  expect([...result.topClassIds].slice(14, 21)).toEqual([0, 1, 1, 2, 0, UNKNOWN, UNKNOWN]);
  expect(result.topProbabilities[0]).toBeCloseTo(1 / (1 + 2 * Math.exp(-4)), 7);
  expect(result.topProbabilities[1]).toBeCloseTo(1 / (2 + Math.exp(-2)), 7);
  expect(result.topProbabilities[15]).toBe(result.topProbabilities[1]);
  expect(result.topProbabilities[19]).toBeNaN();
  expect(result.complete).toBe(1);
  expect(decodeMaskOnCPU({...scene, predictionComplete: 2}).complete).toBe(0);
});
