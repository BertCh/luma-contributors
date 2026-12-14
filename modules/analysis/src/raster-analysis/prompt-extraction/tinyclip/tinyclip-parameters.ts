// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

export const TINYCLIP_ENCODER_ID = 'tinyclip-encoder';
export const TINYCLIP_SELECTION_ID = 'tinyclip-detection-selection';

// Encloses ViT-8M/16 Text-3M while bounding tensor sizes and the fixed transformer schedule.
export const TINYCLIP_LIMITS = Object.freeze({
  maximumContextLength: 77,
  maximumVocabularySize: 49408,
  maximumImageSize: 224,
  maximumPatchSize: 32,
  maximumPatchCount: 196,
  maximumWidth: 512,
  maximumHeadCount: 16,
  maximumHiddenWidth: 2048,
  maximumEmbeddingWidth: 512,
  maximumLayerCount: 12,
  /** Sufficient bound for finite anchor subtraction in the shared float32 LayerNorm. */
  maximumLayerNormOperandMagnitude: (2 - 2 ** -23) * 2 ** 126
});

export const TINYCLIP_WORKGROUP_SIZE = 64;

export function validateTinyCLIPView<Format extends 'float32' | 'float32x4' | 'uint32'>(
  id: string,
  path: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}

/** Packs an inclusive cutoff on the rounded float32 dot product of the unit embeddings. */
export function getGPUTinyCLIPSelectionParameterValues(minimumSimilarity: number): Float32Array {
  validateFiniteNumber(TINYCLIP_SELECTION_ID, 'minimumSimilarity', minimumSimilarity, -1, 1);
  return Float32Array.of(minimumSimilarity);
}
