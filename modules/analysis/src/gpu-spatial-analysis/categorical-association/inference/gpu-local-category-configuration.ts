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
  GPU_LOCAL_CONFIGURATION_MAXIMUM_ROWS,
  LOCAL_CATEGORY_CONFIGURATION_ID
} from './categorical-inference-parameters';
import {getLocalCategoryConfigurationWGSL} from './local-category-configuration-wgsl';

export type GPULocalCategoryConfigurationOutput = {
  /** Row-major unordered join counts. Pair (a,b), a <= b, is at b * (b + 1) / 2 + a. */
  joinCounts: GraphDataView<'uint32'>;
  /** Same stride as joinCounts. NaN in a structurally impossible pair or an invalid window. */
  joinPValues: GraphDataView<'float32'>;
  /** One Pearson discrepancy per row using the exact conditional expected join counts. */
  chiSquare?: GraphDataView<'float32'>;
  /** One upper-tail Monte Carlo p-value per row for the Pearson discrepancy. */
  pValues: GraphDataView<'float32'>;
  /** One per row, 1 when the induced window has a valid focal category and an eligible edge. */
  validity?: GraphDataView<'uint32'>;
};

export type GPULocalCategoryConfigurationProps = CategoricalInferenceInputs & {
  id?: string;
  output: GPULocalCategoryConfigurationOutput;
};

/**
 * Reference-tier local join-count configuration (LICD) for at most 32 rows, eight categories
 * and 255 draws. The window is the focal row plus its valid positive-weight outgoing neighbors.
 * Inside the window it counts each positive-weight undirected edge once, including edges between
 * neighbors. Permutation keeps the full window's category histogram fixed and reassigns its labels
 * uniformly without replacement, including the focal position. The pairwise p-values use
 * twice the smaller inclusive add-one tail, clamped to one. The Pearson statistic is tested
 * against its permutation distribution. Empty/invalid windows or incomplete weights publish
 * zero counts, zero validity and NaN floating results.
 *
 * Compile-time: view shapes, category and permutation counts and which outputs exist.
 * Per-frame: categories, topology, weight/status words and the [seed, scenario] parameters.
 */
export class GPULocalCategoryConfiguration implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPULocalCategoryConfigurationProps;
  private readonly rowCount: number;

  constructor(input: GPULocalCategoryConfigurationProps) {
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
      'joinCounts',
      'joinPValues',
      'chiSquare',
      'pValues',
      'validity'
    ]);
    const props = Object.freeze({
      ...captured,
      weights: snapshotWeightsDescription(captured.weights),
      output
    });
    const id = props.id ?? LOCAL_CATEGORY_CONFIGURATION_ID;
    this.id = id;
    this.props = props;
    this.rowCount = validateCategoricalInferenceInputs(
      id,
      props,
      GPU_LOCAL_CONFIGURATION_MAXIMUM_ROWS
    );
    validateRequirement(
      id,
      Boolean(output.joinCounts && output.joinPValues && output.pValues),
      'output must supply joinCounts, joinPValues and pValues'
    );
    const pairs = (props.categoryCount * (props.categoryCount + 1)) / 2;
    validateCategoricalInferenceOutputs(id, props, {
      'output.joinCounts': [output.joinCounts, 'uint32', this.rowCount * pairs],
      'output.joinPValues': [output.joinPValues, 'float32', this.rowCount * pairs],
      'output.chiSquare': [output.chiSquare, 'float32', this.rowCount],
      'output.pValues': [output.pValues, 'float32', this.rowCount],
      'output.validity': [output.validity, 'uint32', this.rowCount]
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, rowCount} = this;
    const {categoryCount, permutationCount, weights, output} = props;
    const pairs = (categoryCount * (categoryCount + 1)) / 2;
    const stride = 2 * pairs + 3;
    preflightCategoricalInference(graph, id, props, Object.values(output), {
      'configuration state': rowCount * stride * 4
    });
    const {inputState, node} = createCategoricalInputState(
      graph,
      id,
      LOCAL_CATEGORY_CONFIGURATION_ID,
      weights,
      rowCount
    );
    const state = createTransientView(
      graph,
      `${id}-configuration-state`,
      'uint32',
      rowCount * stride
    );
    const nodes: GPUCommandNode<Parameters>[] = [
      node,
      createWGSLKernelNode(graph, {
        id: `${id}-configuration`,
        operation: LOCAL_CATEGORY_CONFIGURATION_ID,
        variant: 'conditional-join-counts',
        invocationCount: rowCount,
        bindings: [
          {name: 'inputState', view: inputState, type: 'u32', access: 'read'},
          {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'},
          {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read'},
          {name: 'weights', view: weights.weights, type: 'f32', access: 'read'},
          {name: 'categories', view: props.categories, type: 'u32', access: 'read'},
          {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
          {name: 'state', view: state, type: 'u32', access: 'read_write'}
        ],
        ...getLocalCategoryConfigurationWGSL(rowCount, categoryCount, permutationCount)
      })
    ];
    const outputs = [
      ['join-counts', output.joinCounts, 'u32', pairs, 0],
      ['join-p-values', output.joinPValues, 'f32', pairs, pairs],
      ['chi-square', output.chiSquare, 'f32', 1, 2 * pairs],
      ['p-values', output.pValues, 'f32', 1, 2 * pairs + 1],
      ['validity', output.validity, 'u32', 1, 2 * pairs + 2]
    ] as const;
    for (const [name, view, type, width, offset] of outputs) {
      if (!view) continue;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-${name}`,
          operation: LOCAL_CATEGORY_CONFIGURATION_ID,
          variant: `publish-${name}`,
          invocationCount: rowCount * width,
          bindings: [
            {name: 'state', view: state, type: 'u32', access: 'read'},
            {name: 'result', view, type, access: 'read_write'}
          ],
          body: `let row = index / ${width}u;
  let word = state[stateOffset + row * ${stride}u + ${offset}u + index % ${width}u];
  result[resultOffset + index] = ${type === 'f32' ? 'bitcast<f32>(word)' : 'word'};`
        })
      );
    }
    return nodes;
  }
}
