// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {getCoreDefaultBuffer} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getPermutationChangeTermCount,
  PERMUTATION_SCORE_WORKGROUP_SIZE,
  REGRESSION_CHANGE_REDUCTION_NODE_COUNT
} from './permutation-importance-kernels';
import {getPermutationImportanceNodes} from './permutation-importance-nodes';
import {
  GPU_PERMUTATION_IMPORTANCE_MAXIMUM_FEATURE_COUNT,
  GPU_PERMUTATION_IMPORTANCE_MAXIMUM_REPEAT_COUNT,
  GPU_PERMUTATION_IMPORTANCE_MAXIMUM_ROW_COUNT,
  GPU_PERMUTATION_IMPORTANCE_MAXIMUM_WORK,
  PERMUTATION_IMPORTANCE_ID,
  type GPUPermutationImportanceMetric
} from './permutation-importance-parameters';
import {
  type GPUPermutationImportancePredictor,
  validatePermutationImportanceView
} from './permutation-importance-predictor';

export type GPUPermutationImportanceOutput = {
  /** A single unpermuted loss: MSE, MAE or 1 - accuracy. NaN when unusable. */
  baselineScore: GraphDataView<'float32'>;
  /** Mean score increase per feature in input feature order. May be negative. */
  mean: GraphDataView<'float32'>;
  /** Population standard deviation of score increases per feature, divisor repeatCount. */
  standardDeviation: GraphDataView<'float32'>;
  /** 1 where baseline and all repeats are usable; otherwise 0 and both statistics are NaN. */
  validity: GraphDataView<'uint32'>;
  status: {
    /** 1 when the baseline and every requested feature result are usable. */
    complete: GPUStatusScalar;
  };
};

export type GPUPermutationImportanceProps = {
  id?: string;
  rowCount: number;
  featureCount: number;
  repeatCount: number;
  metric: GPUPermutationImportanceMetric;
  /** Packed column-major float32, with featureIndex * rowCount + rowIndex. */
  features: GraphDataView<'float32'>;
  /** Packed regression values or integer class indices encoded exactly as float32. */
  targets: GraphDataView<'float32'>;
  /** Optional packed uint32 block IDs. Missing IDs (0xffffffff) leave those rows fixed. */
  blockIds?: GraphDataView<'uint32'>;
  /** Packed uint32 [seedLow, seedHigh]. */
  parameters: GraphDataView<'uint32'>;
  predictor: GPUPermutationImportancePredictor;
  output: GPUPermutationImportanceOutput;
};

// The published sort emits one pass for at most 256 packed rows, and uses radix plus scans above
// that. Its radix passes and nested scans stay within this allowance at the input row cap.
const SINGLE_PASS_PRIMITIVE_ROW_COUNT = 256;
const RADIX_SORT_NODE_ALLOWANCE = 128;
// Packed reductions with at most 256 rows use one reduction pass and one publication pass.
const SMALL_REDUCTION_NODE_COUNT = 2;
const REDUCTION_NODE_ALLOWANCE = 5;

const CONSTRUCTION_FIELDS = [
  'id',
  'rowCount',
  'featureCount',
  'repeatCount',
  'metric',
  'features',
  'targets',
  'blockIds',
  'parameters',
  'predictor',
  'output'
] as const;
const OUTPUT_FIELDS = ['baselineScore', 'mean', 'standardDeviation', 'validity', 'status'] as const;

/**
 * Measures model reliance by replacing one feature at a time with a deterministic Philox-key
 * permutation and re-evaluating every row. Stable key collisions keep source order. With block
 * IDs, both destination order and shuffled source order are grouped by the same IDs.
 *
 * Compile-time: row, feature and repeat counts, metric, predictor topology, and presence of blockIds.
 * Per-frame: feature, target, block ID, seed and model buffer contents. Samples always use the same
 * rows for baseline and permuted scoring. A nonfinite prediction, target or loss invalidates that
 * score; accuracy also requires uint class indices in [0, 16777215].
 *
 * Row losses are scaled before reduction. Regression importance reduces signed loss terms and
 * their rounding corrections together in fixed point before converting back to float32. Terms
 * smaller than the data-derived fixed-point unit can round away.
 * Permuted loss minus baseline loss is scikit-learn's baseline score
 * minus permuted score with a higher-is-better scorer (negative MSE, negative MAE, or accuracy).
 * Standard deviation uses divisor repeatCount. The work cap covers permuted row evaluations;
 * model inference cost and sort work are additional, and declared command nodes have a separate cap.
 *
 * Near float32 limits, scaling can underflow small squared residuals or reject a representable
 * mean near the largest finite float32. An MSE that reduces to zero with a nonzero residual and a
 * subnormal or zero scaled square is reported through NaN scores and cleared validity.
 */
export class GPUPermutationImportance implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUPermutationImportanceProps>;
  private readonly inputViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputViews: Readonly<Record<string, GraphDataView>>;

  constructor(input: GPUPermutationImportanceProps) {
    const {
      output: declaredOutput,
      predictor: declaredPredictor,
      ...fields
    } = captureConstructionFields(input, CONSTRUCTION_FIELDS);
    const id = fields.id ?? PERMUTATION_IMPORTANCE_ID;
    this.id = id;
    validateRequirement(
      id,
      declaredOutput != null,
      'output must contain baselineScore, mean, standardDeviation, validity and status'
    );
    const {status: declaredStatus, ...outputFields} = captureConstructionFields(
      declaredOutput,
      OUTPUT_FIELDS
    );
    validateRequirement(id, declaredStatus != null, 'output.status must contain complete');
    const output = Object.freeze({
      ...outputFields,
      status: captureWritableStatusFields(id, declaredStatus, ['complete'])
    });
    const getCommandNodes = declaredPredictor?.getCommandNodes;
    validateRequirement(
      id,
      typeof getCommandNodes === 'function',
      'predictor.getCommandNodes must be a function'
    );
    const predictor = Object.freeze({
      estimatedCommandNodeCount: declaredPredictor.estimatedCommandNodeCount,
      inputViews: Object.freeze({...declaredPredictor.inputViews}),
      validateShape: declaredPredictor.validateShape?.bind(declaredPredictor),
      validateDevice: declaredPredictor.validateDevice?.bind(declaredPredictor),
      getCommandNodes: getCommandNodes.bind(declaredPredictor)
    });
    this.props = Object.freeze({...fields, output, predictor});
    const {rowCount, featureCount, repeatCount, metric, features, targets, blockIds, parameters} =
      this.props;
    validateCapacity(id, 'rowCount', rowCount, 1, GPU_PERMUTATION_IMPORTANCE_MAXIMUM_ROW_COUNT);
    validateCapacity(
      id,
      'featureCount',
      featureCount,
      1,
      GPU_PERMUTATION_IMPORTANCE_MAXIMUM_FEATURE_COUNT
    );
    validateCapacity(
      id,
      'repeatCount',
      repeatCount,
      1,
      GPU_PERMUTATION_IMPORTANCE_MAXIMUM_REPEAT_COUNT
    );
    validateMaximumCount(
      id,
      'rowCount * featureCount * repeatCount work',
      rowCount * featureCount * repeatCount,
      GPU_PERMUTATION_IMPORTANCE_MAXIMUM_WORK
    );
    validateRequirement(
      id,
      metric === 'mse' || metric === 'mae' || metric === 'accuracy',
      'metric must be mse, mae or accuracy'
    );
    validateCapacity(
      id,
      'predictor.estimatedCommandNodeCount',
      predictor.estimatedCommandNodeCount
    );

    const reductionNodeAllowance =
      rowCount <= SINGLE_PASS_PRIMITIVE_ROW_COUNT
        ? SMALL_REDUCTION_NODE_COUNT
        : REDUCTION_NODE_ALLOWANCE;
    const sortNodeAllowance =
      rowCount <= SINGLE_PASS_PRIMITIVE_ROW_COUNT ? 1 : RADIX_SORT_NODE_ALLOWANCE;
    const baselineScoreAllowance =
      predictor.estimatedCommandNodeCount + 2 + 2 * reductionNodeAllowance;
    const trialScoreAllowance =
      baselineScoreAllowance +
      (metric === 'accuracy' ? reductionNodeAllowance : REGRESSION_CHANGE_REDUCTION_NODE_COUNT);
    const perturbationAllowance = 2 + sortNodeAllowance + (blockIds ? 1 + sortNodeAllowance : 0);
    this.estimatedCommandNodeCount =
      2 +
      (blockIds ? sortNodeAllowance : 0) +
      baselineScoreAllowance +
      featureCount * repeatCount * (perturbationAllowance + trialScoreAllowance) +
      (featureCount - 1) +
      1 +
      SMALL_REDUCTION_NODE_COUNT;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validatePermutationImportanceView(id, 'features', features, 'float32', rowCount * featureCount);
    validatePermutationImportanceView(id, 'targets', targets, 'float32', rowCount);
    if (blockIds !== undefined) {
      validatePermutationImportanceView(id, 'blockIds', blockIds, 'uint32', rowCount);
    }
    validatePermutationImportanceView(id, 'parameters', parameters, 'uint32', 2);
    validatePermutationImportanceView(
      id,
      'output.baselineScore',
      output.baselineScore,
      'float32',
      1
    );
    validatePermutationImportanceView(id, 'output.mean', output.mean, 'float32', featureCount);
    validatePermutationImportanceView(
      id,
      'output.standardDeviation',
      output.standardDeviation,
      'float32',
      featureCount
    );
    validatePermutationImportanceView(
      id,
      'output.validity',
      output.validity,
      'uint32',
      featureCount
    );
    validatePermutationImportanceView(
      id,
      'output.status.complete',
      output.status.complete,
      'uint32',
      1
    );
    predictor.validateShape?.({id, rowCount, featureCount});
    this.inputViews = {
      features,
      targets,
      blockIds,
      parameters,
      ...Object.fromEntries(
        Object.entries(predictor.inputViews).map(([name, view]) => [`predictor.${name}`, view])
      )
    };
    this.outputViews = {
      'output.baselineScore': output.baselineScore,
      'output.mean': output.mean,
      'output.standardDeviation': output.standardDeviation,
      'output.validity': output.validity,
      'output.status.complete': output.status.complete
    };
    validateDisjointWritableViews(id, this.outputViews);
    // The graph accepts disjoint views of one writable import, but rejects two active import
    // handles resolving to the same GPU buffer regardless of the views' aligned ranges.
    const importedOutputs = new Map<object, {name: string; handle: GraphDataView['buffer']}>();
    for (const [name, view] of Object.entries(this.outputViews)) {
      const handle = view.buffer;
      if (!handle.defaultBuffer) continue;
      const buffer = getCoreDefaultBuffer(handle.defaultBuffer);
      const physicalHandle = buffer.handle;
      const physicalBuffer =
        (typeof physicalHandle === 'object' && physicalHandle !== null) ||
        typeof physicalHandle === 'function'
          ? physicalHandle
          : buffer;
      const previous = importedOutputs.get(physicalBuffer);
      if (previous) {
        validateRequirement(
          id,
          previous.handle === handle,
          `${name} and ${previous.name} must use one graph handle for their shared default buffer`
        );
      } else {
        importedOutputs.set(physicalBuffer, {name, handle});
      }
    }
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.inputViews);
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.status.complete': output.status.complete},
      {'output.validity': output.validity}
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {rowCount, featureCount, repeatCount, predictor, metric} = props;
    validateGraphChunkBindingRanges(graph, id, {...this.inputViews, ...this.outputViews});
    const {limits} = graph.device;
    validateMaximumCount(
      id,
      'storage bindings',
      metric === 'accuracy' ? 6 : 7,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'workgroupSize',
      PERMUTATION_SCORE_WORKGROUP_SIZE,
      Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup)
    );
    for (const [name, elementCount] of [
      ['permuted features scratch', rowCount * featureCount],
      ['sort and scoring row scratch', rowCount],
      ['score change terms scratch', rowCount * getPermutationChangeTermCount(metric)],
      ['trial changes scratch', 1 + featureCount * repeatCount]
    ] as const) {
      const byteLength = elementCount * Float32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce rowCount, featureCount or repeatCount'
      );
      validateMaximumCount(id, `${name} bytes`, byteLength, graph.device.limits.maxBufferSize);
    }
    predictor.validateDevice?.(graph, {id, rowCount, featureCount});
    return getPermutationImportanceNodes(graph, id, props);
  }
}
