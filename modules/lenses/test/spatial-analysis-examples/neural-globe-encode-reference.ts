// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUAdamStepParameterValues} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURepresentationErrorReportParameterValues,
  GPURasterNeuralTileCodec,
  initializeGPURasterNeuralField
} from '@luma-contributors/analysis/raster-analysis';
import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUVectorFormat} from '@luma.gl/graph/gpu-data';
import {expect} from 'vitest';
import {
  createGraphBufferImporter,
  submitGraph
} from '../../../../examples/deck/spatial-analysis-shared/graph-buffers';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-shared/resources';

/** Encode one demo slice with fresh optimizer state and a caller-selected packed predecessor. */
export async function encodeNeuralGlobeReference(
  device: Device,
  source: Float32Array,
  predecessor: Uint32Array
): Promise<Uint32Array> {
  const resources = new SpatialAnalysisResources(device, 'neural-globe-encode-reference');
  try {
    const grid = {
      width: 48,
      height: 24,
      affine: [7, 0, -168, 0, -6, 72],
      pixelInterpretation: 'area'
    } as const;
    const model = {
      bandCount: 1,
      hiddenWidths: [],
      encoding: {kind: 'fourier', frequencyCount: 3}
    } as const;
    const initialized = initializeGPURasterNeuralField(model, {seed: [41, 9]});
    const graph = new GPUCommandGraph<undefined>(device);
    const importBuffer = createGraphBufferImporter(graph);
    const buffer = <Format extends GPUVectorFormat>(
      name: string,
      format: Format,
      data: number | Float32Array | Uint32Array
    ) => {
      const storage = resources.createBuffer(name, data);
      return {storage, view: importBuffer(storage, format)};
    };
    const word = (name: string) => buffer(name, 'uint32', 4).view;
    const table = (name: string, rows: number) => ({
      metrics: buffer(`${name}-metrics`, 'float32x4', 16 * rows).view,
      counts: buffer(`${name}-counts`, 'uint32x4', 16 * rows).view,
      diagnostics: buffer(`${name}-diagnostics`, 'uint32x4', 16 * rows).view
    });
    const outputModels = buffer('encoded-models', 'uint32', 24);
    const complete = buffer('complete', 'uint32', 4);
    graph.add(
      new GPURasterNeuralTileCodec({
        mode: 'encode',
        grid,
        model,
        tileSize: 24,
        haloSize: 3,
        batchSize: 648,
        maximumIterations: 16,
        denseControls: buffer('controls', 'float32', initialized.denseControls).view,
        frequencies: buffer('basis', 'float32', Float32Array.of(0.5, 0, 0, 0.5, 0.5, 0.5)).view,
        initialWeights: buffer('initial-weights', 'float32', initialized.initialWeights).view,
        minibatchParameters: buffer('minibatch', 'uint32', initialized.minibatchParameters).view,
        adamParameters: buffer(
          'adam',
          'float32',
          getGPUAdamStepParameterValues({learningRate: 0.055})
        ).view,
        errorParameters: buffer(
          'error',
          'float32',
          getGPURepresentationErrorReportParameterValues({dataRange: 2, tolerance: 0.05})
        ).view,
        warmStart: {
          kind: 'previous',
          models: buffer('explicit-predecessor', 'uint32', predecessor).view
        },
        band: {
          id: 'source',
          format: 'float32',
          storage: {kind: 'buffer', values: buffer('values', 'float32', source).view},
          validity: buffer('source-validity', 'uint32', new Uint32Array(1152).fill(1)).view
        },
        output: {
          encoded: {
            models: outputModels.view,
            validity: buffer('encoded-mask', 'uint32', 144).view
          },
          reconstruction: {
            values: buffer('reconstructed', 'float32', 4608).view,
            validity: buffer('reconstructed-validity', 'uint32', 4608).view
          },
          error: {
            tiles: table('tiles', 2),
            global: table('global', 1),
            status: {
              complete: word('error-complete'),
              validity: word('error-validity'),
              invalidCount: word('error-invalid')
            }
          },
          status: {
            complete: complete.view,
            approximation: word('approximation'),
            iterationCount: word('iterations'),
            iterationLimitReached: word('iteration-limit'),
            converged: word('converged'),
            invalidCount: word('invalid')
          }
        }
      })
    );
    submitGraph(device, resources.track(await graph.compileAsync()));
    const status = await complete.storage.readAsync();
    expect(
      new DataView(status.buffer, status.byteOffset, status.byteLength).getUint32(0, true)
    ).toBe(1);
    const bytes = await outputModels.storage.readAsync();
    return new Uint32Array(bytes.buffer, bytes.byteOffset, 6);
  } finally {
    resources.destroy();
  }
}
