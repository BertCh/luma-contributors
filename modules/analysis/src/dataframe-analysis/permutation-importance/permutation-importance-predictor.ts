// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Compile-time dataset shape passed to a predictor during construction. */
export type GPUPermutationImportancePredictionShape = Readonly<{
  id: string;
  rowCount: number;
  featureCount: number;
}>;

/** One graph prediction request. The ID is unique to this baseline or permutation trial. */
export type GPUPermutationImportancePrediction = GPUPermutationImportancePredictionShape &
  Readonly<{
    /** Packed column-major values indexed as featureIndex * rowCount + rowIndex. */
    features: GraphDataView<'float32'>;
    /** Write every row on every submission. Write NaN for an invalid prediction. */
    predictions: GraphDataView<'float32'>;
  }>;

/**
 * Adapter for an already fitted model. Every invocation must compute the same row-aligned
 * prediction function against its supplied features, without changing model or feature views.
 * Return at least one command node in execution order, using the request ID to name graph scratch
 * and nodes. The importance contributor schedules the returned nodes after validating the adapter.
 * Keep model shape and view identities fixed while an importance contributor uses this adapter.
 */
export interface GPUPermutationImportancePredictor {
  /** Upper bound on nodes returned for one prediction, including any composed operations. */
  readonly estimatedCommandNodeCount: number;
  /** All additional read-only model buffers, for binding and output-alias validation. */
  readonly inputViews?: Readonly<Record<string, GraphDataView>>;
  validateShape?(shape: GPUPermutationImportancePredictionShape): void;
  /** Optional model-specific scratch preflight, before the contributor allocates graph resources. */
  validateDevice?<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    shape: GPUPermutationImportancePredictionShape
  ): void;
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    prediction: GPUPermutationImportancePrediction
  ): readonly GPUCommandNode<Parameters>[];
}

export function validatePermutationImportanceView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'uint32' | 'float32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, length);
}
