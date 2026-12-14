// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUAnalysisModelCapability} from '../../../src/gpu-spatial-analysis/ontology/model-catalog/index';
import type {GPUModelCapability} from '../../../src/raster-analysis/model-tensor/model-capability';

export const COMPOSITION_GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [2, 1, 100, -1, 3, 200],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: 'local'}
};

export const COMPOSITION_RED = [2, 3, 4, 5, 6, 7] as const;
export const COMPOSITION_NEAR_INFRARED = [6, 0, 8, 2, 4, 10] as const;
export const COMPOSITION_WEIGHTS = [3, -1, 2, 4, -1, 0.5] as const;
export const COMPOSITION_LAYERS = [{width: 2}] as const;

/** Checks the catalog's base dense ports against views at the handoff, before construction. */
export function checkCompositionPorts(
  record: GPUAnalysisModelCapability,
  model: GPUModelCapability,
  views: {
    inputs: Pick<GraphDataView, 'format' | 'length'>;
    predictions: Pick<GraphDataView, 'format' | 'length'>;
    complete: Pick<GraphDataView, 'format' | 'length'>;
  }
): void {
  const [width, height] = model.input.tileSize;
  if (
    model.input.layout !== 'NHWC' ||
    model.output.layout !== 'NHWC' ||
    model.output.kind !== 'regression' ||
    model.output.outputStride !== 1
  ) {
    throw new Error(
      'Model composition requires contiguous NHWC inputs and same-grid NHWC regression predictions'
    );
  }
  const pixelCount = width * height;
  const contracts = [
    {
      port: 'inputs',
      ports: record.input,
      view: views.inputs,
      dtype: model.input.dtype,
      length: pixelCount * model.input.bands.length,
      shape: '[batch row, input channel]',
      layout: model.input.layout
    },
    {
      port: 'predictions',
      ports: record.output,
      view: views.predictions,
      dtype: model.output.dtype,
      length: pixelCount * model.output.bandNames.length,
      shape: '[batch row, output channel]',
      layout: model.output.layout
    },
    {
      port: 'status.complete',
      ports: record.output,
      view: views.complete,
      dtype: 'uint32',
      length: 1
    }
  ];
  for (const {port, ports, view, dtype, length, shape, layout} of contracts) {
    const declared = ports.find(candidate => candidate.port === port);
    if (
      !declared ||
      declared.optional ||
      declared.dtype !== dtype ||
      declared.dtype !== view.format ||
      view.length !== length ||
      (declared.layout !== undefined && declared.layout !== layout) ||
      (shape !== undefined && declared.shape !== shape)
    ) {
      throw new Error(
        `Model composition requires compatible ${port} with ${length} ${dtype} values`
      );
    }
  }
}

/** Profile of one caller-configured dense network. The adapter describes the test checkpoint. */
export function makeCompositionModel(record: GPUAnalysisModelCapability): GPUModelCapability {
  return {
    id: 'two-band-linear-fixture',
    task: record.task,
    input: {
      bands: [
        {name: 'nearInfrared', normalization: {kind: 'mean-std', mean: 2, standardDeviation: 2}},
        {name: 'red', normalization: {kind: 'mean-std', mean: 3, standardDeviation: 2}}
      ],
      layout: 'NHWC',
      dtype: 'float32',
      tileSize: [3, 2],
      paddingMultiple: 1,
      padding: 'zero',
      receptiveField: [1, 1],
      recommendedHalo: [0, 0]
    },
    output: {
      kind: 'regression',
      layout: 'NHWC',
      dtype: 'float32',
      outputStride: 1,
      bandNames: ['first', 'second']
    },
    weights: {format: 'safetensors'},
    license: 'MIT',
    estimateMemory: ([width, height]) => ({
      weightsBytes: COMPOSITION_WEIGHTS.length * Float32Array.BYTES_PER_ELEMENT,
      // Forward-only identity activation: one two-channel float32 matrix product per cell.
      peakActivationBytes: width * height * 2 * Float32Array.BYTES_PER_ELEMENT
    })
  };
}

/** Closed form on the original pixel rows. The output is two contiguous raster bands. */
export function evaluateCompositionOnCPU(
  redBand: readonly number[],
  nearInfraredBand: readonly number[]
): number[] {
  const firstBand = redBand.map(
    (red, index) => 3 * (nearInfraredBand[index] / 2 - 1) + 2 * (red - 1) - 1
  );
  const secondBand = redBand.map(
    (red, index) => -(nearInfraredBand[index] / 2 - 1) + 4 * (red - 1) + 0.5
  );
  return [...firstBand, ...secondBand];
}
