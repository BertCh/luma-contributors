// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  snapshotWeightsDescription,
  snapshotWeightsFields
} from '../../spatial-weights/weights-construction-snapshot';
import {
  createCategoricalInputState,
  preflightCategoricalInference,
  validateCategoricalInferenceInputs,
  validateCategoricalInferenceOutputs,
  type CategoricalInferenceInputs
} from './categorical-inference-inputs';
import {
  COLOCATION_QUOTIENT_INFERENCE_ID,
  GPU_COLOCATION_INFERENCE_MAXIMUM_ROWS
} from './categorical-inference-parameters';
import {
  getColocationDrawWGSL,
  getColocationGlobalScoreStride,
  getColocationTailWGSL
} from './colocation-inference-wgsl';

export type GPUColocationQuotientInferenceOutput = {
  /** Inclusive doubled-minimum-tail p-values. Entry a * categoryCount + b tests a toward b. */
  globalPValues?: GraphDataView<'float32'>;
  /** Entry row * categoryCount + b tests that row toward b, holding its category fixed. */
  localPValues?: GraphDataView<'float32'>;
  /** Optional global denominator evidence, excluding draws with no linked focal row of a. */
  globalValidPermutationCounts?: GraphDataView<'uint32'>;
};

export type GPUColocationQuotientInferenceProps = CategoricalInferenceInputs & {
  id?: string;
  output: GPUColocationQuotientInferenceOutput;
};

/**
 * Reference-tier inference for the weighted quotient of GPUColocationQuotient. At most 64 rows,
 * eight categories and 255 draws. Global draws relabel all categorized positions. Local draws
 * hold the focal category fixed and relabel all other categorized positions. Missing positions
 * and label frequencies are fixed; every draw is a uniform shuffle without replacement.
 *
 * Both tests report min(1, 2 * (min(inclusive tails) + 1) / (valid draws + 1)).
 * The fixed positive chance denominator cancels. Global means accumulate float32 row shares
 * on the same 96-bit grid as the observed quotient and compare with exact, four-word cross
 * products. Local comparisons use float32 weighted
 * shares. Undefined quotients, zero valid draws and incomplete input yield NaN p-values.
 *
 * Compile-time: view shapes, category and permutation counts, which scopes/outputs exist.
 * Per-frame: category, CSR and status contents and the two random key words.
 */
export class GPUColocationQuotientInference implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUColocationQuotientInferenceProps;
  private readonly rowCount: number;

  constructor(input: GPUColocationQuotientInferenceProps) {
    const captured = snapshotWeightsFields(input, [
      'id',
      'weights',
      'categories',
      'categoryCount',
      'permutationCount',
      'parameters',
      'output'
    ]);
    const output = snapshotWeightsFields(captured.output, [
      'globalPValues',
      'localPValues',
      'globalValidPermutationCounts'
    ]);
    const props = Object.freeze({
      ...captured,
      weights: snapshotWeightsDescription(captured.weights),
      output
    });
    const id = props.id ?? COLOCATION_QUOTIENT_INFERENCE_ID;
    this.id = id;
    this.props = props;
    this.rowCount = validateCategoricalInferenceInputs(
      id,
      props,
      GPU_COLOCATION_INFERENCE_MAXIMUM_ROWS
    );
    validateRequirement(
      id,
      Boolean(output.globalPValues || output.localPValues),
      'output must supply at least one of globalPValues and localPValues'
    );
    validateRequirement(
      id,
      !output.globalValidPermutationCounts || Boolean(output.globalPValues),
      'output.globalValidPermutationCounts requires output.globalPValues'
    );
    validateCategoricalInferenceOutputs(id, props, {
      'output.globalPValues': [output.globalPValues, 'float32', props.categoryCount ** 2],
      'output.localPValues': [output.localPValues, 'float32', this.rowCount * props.categoryCount],
      'output.globalValidPermutationCounts': [
        output.globalValidPermutationCounts,
        'uint32',
        props.categoryCount ** 2
      ]
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, rowCount} = this;
    const {categoryCount, permutationCount, weights, output} = props;
    const drawCount = permutationCount + 1;
    const localLength = rowCount * drawCount * categoryCount;
    const globalLength = drawCount * getColocationGlobalScoreStride(categoryCount);
    const pairCount = categoryCount ** 2;
    preflightCategoricalInference(graph, id, props, Object.values(output), {
      'global permutation scores': output.globalPValues ? globalLength * 4 : 0,
      'local permutation scores': output.localPValues ? localLength * 4 : 0,
      'global permutation tails': output.globalPValues ? pairCount * 8 : 0
    });
    const {inputState, node} = createCategoricalInputState(
      graph,
      id,
      COLOCATION_QUOTIENT_INFERENCE_ID,
      weights,
      rowCount
    );
    const nodes: GPUCommandNode<Parameters>[] = [node];
    const inputStateBinding = {
      name: 'inputState',
      view: inputState,
      type: 'u32',
      access: 'read'
    } as const;
    const categoriesBinding = {
      name: 'categories',
      view: props.categories,
      type: 'u32',
      access: 'read'
    } as const;
    for (const scope of ['global', 'local'] as const) {
      const pValues = scope === 'global' ? output.globalPValues : output.localPValues;
      if (!pValues) continue;
      const global = scope === 'global';
      const scores = createTransientView(
        graph,
        `${id}-${scope}-scores`,
        'uint32',
        global ? globalLength : localLength
      );
      const result = global
        ? createTransientView(graph, `${id}-global-tails`, 'uint32', pairCount * 2)
        : pValues;
      const scoresBinding = {name: 'scores', view: scores, type: 'u32', access: 'read'} as const;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-${scope}-draws`,
          operation: COLOCATION_QUOTIENT_INFERENCE_ID,
          variant: `${scope}-draws`,
          invocationCount: global ? drawCount : rowCount * drawCount,
          bindings: [
            inputStateBinding,
            categoriesBinding,
            {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
            {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'},
            {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read'},
            {name: 'weights', view: weights.weights, type: 'f32', access: 'read'},
            {...scoresBinding, access: 'read_write'}
          ],
          ...getColocationDrawWGSL(rowCount, categoryCount, permutationCount, scope)
        }),
        createWGSLKernelNode(graph, {
          id: `${id}-${scope}-tails`,
          operation: COLOCATION_QUOTIENT_INFERENCE_ID,
          variant: `${scope}-tails`,
          invocationCount: global ? pairCount : rowCount * categoryCount,
          bindings: [
            inputStateBinding,
            categoriesBinding,
            scoresBinding,
            {name: 'result', view: result, type: global ? 'u32' : 'f32', access: 'read_write'}
          ],
          ...getColocationTailWGSL(rowCount, categoryCount, permutationCount, scope)
        })
      );
      if (global) {
        for (const [name, view, type, expression] of [
          ['p-values', pValues, 'f32', 'bitcast<f32>(packed[packedOffset + 2u * index])'],
          [
            'valid-draws',
            output.globalValidPermutationCounts,
            'u32',
            'packed[packedOffset + 2u * index + 1u]'
          ]
        ] as const) {
          if (!view) continue;
          nodes.push(
            createWGSLKernelNode(graph, {
              id: `${id}-global-${name}`,
              operation: COLOCATION_QUOTIENT_INFERENCE_ID,
              variant: `publish-global-${name}`,
              invocationCount: pairCount,
              bindings: [
                {name: 'packed', view: result, type: 'u32', access: 'read'},
                {name: 'output', view, type, access: 'read_write'}
              ],
              body: `output[outputOffset + index] = ${expression};`
            })
          );
        }
      }
    }
    return nodes;
  }
}
