// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getGraphOutputViews,
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {getGPUSpatialWeightsLossAndCompletenessViews} from '../../spatial-weights/gpu-chunked-spatial-weights';
import {validateSpatialStatisticsBindings} from '../../spatial-weights/spatial-statistics-bindings';
import {
  validateGPUSpatialWeights,
  type GPUSpatialWeights
} from '../../spatial-weights/spatial-weights';
import {validateCategoricalCompleteness} from '../categorical-association-contract';
import {
  GPU_CATEGORICAL_INFERENCE_MAXIMUM_CATEGORIES,
  GPU_CATEGORICAL_INFERENCE_MAXIMUM_PERMUTATIONS,
  GPU_CATEGORICAL_INFERENCE_PARAMETER_LENGTH
} from './categorical-inference-parameters';

export type CategoricalInferenceInputs = {
  weights: GPUSpatialWeights;
  categories: GraphDataView<'uint32'>;
  categoryCount: number;
  permutationCount: number;
  parameters: GraphDataView<'uint32'>;
};

function getInputViews(props: CategoricalInferenceInputs) {
  const {weights, categories, parameters} = props;
  return [categories, parameters, ...getGraphOutputViews(weights)];
}

export function validateCategoricalInferenceInputs(
  id: string,
  props: CategoricalInferenceInputs,
  maximumRows: number
): number {
  validateRequirement(id, !('chunks' in props.weights), 'weights must be a single packed CSR');
  const rowCount = validateGPUSpatialWeights(id, props.weights);
  validateCategoricalCompleteness(id, props.weights);
  validateCapacity(id, 'weights row count', rowCount, 1, maximumRows);
  validateCapacity(
    id,
    'categoryCount',
    props.categoryCount,
    1,
    GPU_CATEGORICAL_INFERENCE_MAXIMUM_CATEGORIES
  );
  validateCapacity(
    id,
    'permutationCount',
    props.permutationCount,
    1,
    GPU_CATEGORICAL_INFERENCE_MAXIMUM_PERMUTATIONS
  );
  validateSinglePackedView(props.categories, ['uint32'], `${id} categories`);
  validateViewLength(id, 'categories', props.categories, rowCount);
  validateSinglePackedView(props.parameters, ['uint32'], `${id} parameters`);
  validateViewLength(
    id,
    'parameters',
    props.parameters,
    GPU_CATEGORICAL_INFERENCE_PARAMETER_LENGTH
  );
  return rowCount;
}

export function validateCategoricalInferenceOutputs(
  id: string,
  props: CategoricalInferenceInputs,
  outputs: Readonly<
    Record<string, readonly [GraphDataView | undefined, 'float32' | 'uint32', number]>
  >
): void {
  for (const [name, [view, format, length]] of Object.entries(outputs)) {
    if (!view) continue;
    validateSinglePackedView(view, [format], `${id} ${name}`);
    validateViewLength(id, name, view, length);
  }
  const views = Object.fromEntries(Object.entries(outputs).map(([name, [view]]) => [name, view]));
  validateDisjointWritableViews(id, views, {separateDispatches: true});
  validateGraphOutputsDisjointFromInputs(id, views, getInputViews(props));
}

export function preflightCategoricalInference<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: CategoricalInferenceInputs & {output: object},
  outputViews: readonly (GraphDataView | undefined)[],
  scratch: Record<string, number>
): void {
  validateSpatialStatisticsBindings(graph, id, props, scratch);
  validateGraphViewsBelongToGraph(id, graph, [...getInputViews(props), ...outputViews]);
}

/** Verifies the live CSR envelope before any shader accesses the slot arrays. */
export function createCategoricalInputState<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  weights: GPUSpatialWeights,
  rowCount: number
) {
  const {loss, complete} = getGPUSpatialWeightsLossAndCompletenessViews(weights, id);
  const checks = [
    ...loss.map(view => ({view, comparison: '!='})),
    ...complete.map(view => ({view, comparison: '=='}))
  ];
  const inputState = createTransientView(graph, `${id}-input-state`, 'uint32', 1);
  const node = createWGSLKernelNode(graph, {
    id: `${id}-inspect-csr`,
    operation,
    variant: 'inspect-csr',
    // contract-allow: single-invocation — at most 64 rows and 64 inspected slots per row.
    invocationCount: 1,
    bindings: [
      {name: 'inputState', view: inputState, type: 'u32', access: 'read_write'},
      {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'},
      {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read'},
      ...checks.map(
        ({view}, index) =>
          ({
            name: `loss${index}`,
            view,
            type: 'u32',
            access: 'read'
          }) as const
      )
    ],
    body: `const rows = ${rowCount}u;
  var incomplete = offsets[offsetsOffset] != 0u
    ${checks.map(({comparison}, index) => `|| loss${index}[loss${index}Offset] ${comparison} 0u`).join(' ')};
  if (!incomplete) {
    for (var row = 0u; row < rows; row++) {
      let first = offsets[offsetsOffset + row];
      let last = offsets[offsetsOffset + row + 1u];
      if (first > last || last > ${weights.neighbors.length}u || last - first > rows) {
        incomplete = true;
        break;
      }
      var previous = 0xffffffffu;
      for (var slot = first; slot < last; slot++) {
        let neighbor = neighbors[neighborsOffset + slot];
        if (neighbor >= rows || (previous != 0xffffffffu && neighbor <= previous)) {
          incomplete = true;
          break;
        }
        previous = neighbor;
      }
    }
  }
  inputState[inputStateOffset] = select(0u, 1u, incomplete);`
  });
  return {inputState, node};
}
