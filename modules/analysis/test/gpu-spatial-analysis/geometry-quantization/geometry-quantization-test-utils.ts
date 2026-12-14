// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUGeometryQuantizationOutput} from '../../../src/gpu-spatial-analysis/geometry-quantization/index';

export type CodecViewFormat = 'uint32' | 'float32' | 'float32x2' | 'float32x4';

export type CreateCodecView = <Format extends CodecViewFormat>(
  name: string,
  format: Format,
  length: number
) => GraphDataView<Format>;

export function createCodecOutput(
  view: CreateCodecView,
  vertexCount: number,
  partCount: number,
  featureCount: number,
  levelBits: readonly number[]
): GPUGeometryQuantizationOutput {
  return {
    validity: view('validity', 'uint32', featureCount),
    sourceFeatureRows: view('sourceFeatureRows', 'uint32', featureCount),
    status: {
      invalidCount: view('invalidCount', 'uint32', 1),
      complete: view('complete', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1),
      iterationCount: view('iterationCount', 'uint32', 1),
      converged: view('converged', 'uint32', 1),
      iterationLimitReached: view('iterationLimitReached', 'uint32', 1)
    },
    levels: levelBits.map((bits, index) => ({
      bits,
      words: view(`words-${index}`, 'uint32', 2 * vertexCount),
      wordOffsets: view(`wordOffsets-${index}`, 'uint32', featureCount + 1),
      byteCounts: view(`byteCounts-${index}`, 'uint32', featureCount),
      positions: view(`positions-${index}`, 'float32x2', vertexCount),
      partOffsets: view(`partOffsets-${index}`, 'uint32', partCount + 1),
      errors: view(`errors-${index}`, 'float32x4', featureCount)
    }))
  };
}
