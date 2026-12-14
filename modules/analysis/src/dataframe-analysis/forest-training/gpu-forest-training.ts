// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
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
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  GPU_FOREST_INFERENCE_NODE_STRIDE,
  GPU_FOREST_INFERENCE_TREE_STRIDE,
  getGPUForestInferenceParameterLength,
  type GPUForestInferenceModelShape
} from '../forest-inference/forest-inference-parameters';
import {
  FOREST_TRAINING_CANDIDATE_STRIDE,
  FOREST_TRAINING_DRAW_STRIDE,
  FOREST_TRAINING_ID,
  FOREST_TRAINING_PARAMETER_LENGTH,
  FOREST_TRAINING_PROGRESS_LENGTH,
  FOREST_TRAINING_WORKGROUP_SIZE,
  GPU_FOREST_TRAINING_MAXIMUM_BIN_COUNT,
  GPU_FOREST_TRAINING_MAXIMUM_BOOTSTRAP_ROW_COUNT,
  GPU_FOREST_TRAINING_MAXIMUM_DEPTH,
  GPU_FOREST_TRAINING_MAXIMUM_FEATURE_COUNT,
  GPU_FOREST_TRAINING_MAXIMUM_HISTOGRAM_WORD_COUNT,
  GPU_FOREST_TRAINING_MAXIMUM_OUTPUT_COUNT,
  GPU_FOREST_TRAINING_MAXIMUM_ROW_COUNT,
  GPU_FOREST_TRAINING_MAXIMUM_TREE_COUNT,
  getForestTrainingLevels
} from './forest-training-parameters';
import {getForestTrainingCommandNodes} from './forest-training-nodes';

export type GPUForestTrainingOutput = {
  /** Six inference words per node slot, including unused slots. */
  nodes: GraphDataView<'uint32'>;
  /** Four inference words per tree. A tree with a rejected draw has an empty node range. */
  trees: GraphDataView<'uint32'>;
  /** Node-major class probabilities, outputCount per node slot. */
  leafValues: GraphDataView<'float32'>;
  /** Inference parameters: one logistic multiplier and outputCount base scores. */
  parameters: GraphDataView<'float32'>;
  /**
   * complete certifies a fit on all requested draws at the configured depth. invalidCount counts
   * rejected draws (including repeated draws of a bad row) and malformed bin-edge rows. Both views contain one uint32.
   */
  status: Required<GPUCompletenessStatusPort & GPUInvalidStatusPort>;
};

export type GPUForestTrainingProps = {
  id?: string;
  rowCount: number;
  featureCount: number;
  binCount: number;
  /** Number of classes. Labels are zero-based indices. */
  outputCount: number;
  treeCount: number;
  /** Number of draws per tree. Repeated rows have repeated weight. */
  bootstrapRowCount: number;
  /** Maximum split depth, counting the root as depth zero. */
  maximumDepth: number;
  /** Packed feature-major uint32 bins; codes >= binCount belong to the missing bin. */
  featureBins: GraphDataView<'uint32'>;
  /** Optional finite, increasing lower-inclusive boundaries, feature-major with binCount - 1 per feature. */
  binEdges?: GraphDataView<'float32'>;
  /** One uint32 label per row. A draw with label >= outputCount is rejected. */
  labels: GraphDataView<'uint32'>;
  /** Packed tree-major draw rows. Supply exactly one of bootstrapRows and parameters. */
  bootstrapRows?: GraphDataView<'uint32'>;
  /** Two uint32 Philox key words. Supply exactly one of bootstrapRows and parameters. */
  parameters?: GraphDataView<'uint32'>;
  output: GPUForestTrainingOutput;
};

/**
 * Bounded classification forest on caller-binned features. Each tree uses all features and an
 * independent, with-replacement sample. Splits maximize exact weighted Gini decrease, breaking
 * ties by feature index, bin index and missing-right before missing-left. Zero gain stops the tree.
 *
 * Compile-time: id, dimensions, maximumDepth and declared view shapes. Per-frame: featureBins,
 * labels, and either bootstrapRows or the seed parameters. All output views are rewritten.
 *
 * Pass model, nodes, trees, leafValues and output.parameters to GPUForestInference. Score the
 * same bin IDs as float32 values and encode missing bins as NaN when binEdges is omitted.
 * Supplying binEdges publishes raw-feature thresholds instead. A rejected draw makes the fit
 * incomplete and empties its tree's node range so inference invalidates dependent predictions.
 */
export class GPUForestTraining implements GPUCommandNodeProducer {
  readonly id: string;
  readonly model: Readonly<GPUForestInferenceModelShape>;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUForestTrainingProps>;
  private readonly inputViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputViews: Readonly<Record<string, GraphDataView>>;
  private readonly histogramWordCount: number;

  constructor(input: GPUForestTrainingProps) {
    const fields = captureConstructionFields(input, [
      'id',
      'rowCount',
      'featureCount',
      'binCount',
      'outputCount',
      'treeCount',
      'bootstrapRowCount',
      'maximumDepth',
      'featureBins',
      'binEdges',
      'labels',
      'bootstrapRows',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? FOREST_TRAINING_ID;
    this.id = id;
    const {
      rowCount,
      featureCount,
      binCount,
      outputCount,
      treeCount,
      bootstrapRowCount,
      maximumDepth
    } = fields;
    validateCapacity(id, 'rowCount', rowCount, 1, GPU_FOREST_TRAINING_MAXIMUM_ROW_COUNT);
    validateCapacity(
      id,
      'featureCount',
      featureCount,
      1,
      GPU_FOREST_TRAINING_MAXIMUM_FEATURE_COUNT
    );
    validateCapacity(id, 'binCount', binCount, 1, GPU_FOREST_TRAINING_MAXIMUM_BIN_COUNT);
    validateCapacity(id, 'outputCount', outputCount, 1, GPU_FOREST_TRAINING_MAXIMUM_OUTPUT_COUNT);
    validateCapacity(id, 'treeCount', treeCount, 1, GPU_FOREST_TRAINING_MAXIMUM_TREE_COUNT);
    validateCapacity(
      id,
      'bootstrapRowCount',
      bootstrapRowCount,
      1,
      GPU_FOREST_TRAINING_MAXIMUM_BOOTSTRAP_ROW_COUNT
    );
    validateCapacity(id, 'maximumDepth', maximumDepth, 0, GPU_FOREST_TRAINING_MAXIMUM_DEPTH);
    validateRequirement(
      id,
      (fields.bootstrapRows !== undefined) !== (fields.parameters !== undefined),
      'provide exactly one of bootstrapRows and parameters'
    );
    const nodeCount = treeCount * (2 ** (maximumDepth + 1) - 1);
    this.model = Object.freeze({
      featureCount,
      treeCount,
      nodeCount,
      outputCount,
      maximumDepth,
      task: 'classification',
      transform: 'identity'
    });
    const levels = getForestTrainingLevels(fields);
    this.histogramWordCount = Math.max(...levels.map(level => level.histogramWordCount));
    validateMaximumCount(
      id,
      'treeCount, maximumDepth, featureCount, binCount and outputCount histogram words',
      this.histogramWordCount,
      GPU_FOREST_TRAINING_MAXIMUM_HISTOGRAM_WORD_COUNT
    );
    // Initialize, prepare draws, six nodes per split level, three at the final depth, publish.
    this.estimatedCommandNodeCount = 6 + 6 * maximumDepth + (fields.binEdges === undefined ? 0 : 2);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateRequirement(
      id,
      fields.output != null,
      'output must provide nodes, trees, leafValues, parameters and status'
    );
    const outputFields = captureConstructionFields(fields.output, [
      'nodes',
      'trees',
      'leafValues',
      'parameters',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      'output.status must provide complete and invalidCount'
    );
    const status = captureWritableStatusFields(id, outputFields.status, [
      'complete',
      'invalidCount'
    ]);
    const output = Object.freeze({...outputFields, status});
    this.props = Object.freeze({...fields, output});

    for (const [name, view, format, length] of [
      ['featureBins', fields.featureBins, 'uint32', rowCount * featureCount],
      ...(fields.binEdges !== undefined
        ? [['binEdges', fields.binEdges, 'float32', featureCount * (binCount - 1)] as const]
        : []),
      ['labels', fields.labels, 'uint32', rowCount],
      ...(fields.bootstrapRows !== undefined
        ? [
            [
              'bootstrapRows',
              fields.bootstrapRows,
              'uint32',
              treeCount * bootstrapRowCount
            ] as const
          ]
        : [
            ['parameters', fields.parameters!, 'uint32', FOREST_TRAINING_PARAMETER_LENGTH] as const
          ]),
      ['output.nodes', output.nodes, 'uint32', nodeCount * GPU_FOREST_INFERENCE_NODE_STRIDE],
      ['output.trees', output.trees, 'uint32', treeCount * GPU_FOREST_INFERENCE_TREE_STRIDE],
      ['output.leafValues', output.leafValues, 'float32', nodeCount * outputCount],
      [
        'output.parameters',
        output.parameters,
        'float32',
        getGPUForestInferenceParameterLength(outputCount)
      ],
      ['output.status.complete', status.complete, 'uint32', 1],
      ['output.status.invalidCount', status.invalidCount, 'uint32', 1]
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, length);
    }
    this.inputViews = {
      featureBins: fields.featureBins,
      binEdges: fields.binEdges,
      labels: fields.labels,
      bootstrapRows: fields.bootstrapRows,
      parameters: fields.parameters
    };
    this.outputViews = {
      'output.nodes': output.nodes,
      'output.trees': output.trees,
      'output.leafValues': output.leafValues,
      'output.parameters': output.parameters,
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount
    };
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.inputViews);
    validateDisjointWritableViews(id, this.outputViews, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {
        'output.nodes': output.nodes,
        'output.trees': output.trees,
        'output.leafValues': output.leafValues
      },
      {strictAlignedBindings: true}
    );
    validateDisjointWritableViews(
      id,
      {
        'output.parameters': output.parameters,
        'output.status.complete': status.complete,
        'output.status.invalidCount': status.invalidCount
      },
      {strictAlignedBindings: true}
    );
    validateWritableImportHandles(id, this.outputViews, this.inputViews);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, model, histogramWordCount} = this;
    const {limits} = graph.device;
    const drawCount = props.treeCount * props.bootstrapRowCount;
    // At depth zero the candidate binding is unused. Other fits allocate only the largest
    // nonterminal frontier, half as wide as the terminal frontier.
    const candidateCount =
      props.maximumDepth === 0
        ? 0
        : props.treeCount * 2 ** (props.maximumDepth - 1) * props.featureCount;
    validateGraphChunkBindingRanges(graph, id, {...this.inputViews, ...this.outputViews});
    validateMaximumCount(
      id,
      'storage bindings per kernel',
      5,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'workgroupSize',
      FOREST_TRAINING_WORKGROUP_SIZE,
      limits.maxComputeWorkgroupSizeX
    );
    validateMaximumCount(
      id,
      'workgroupSize',
      FOREST_TRAINING_WORKGROUP_SIZE,
      limits.maxComputeInvocationsPerWorkgroup
    );
    const invocationCount = Math.max(
      histogramWordCount,
      drawCount * (props.maximumDepth === 0 ? 1 : props.featureCount),
      model.nodeCount
    );
    validateMaximumCount(
      id,
      'workgroups per dispatch',
      Math.ceil(invocationCount / FOREST_TRAINING_WORKGROUP_SIZE),
      limits.maxComputeWorkgroupsPerDimension ** 3
    );
    for (const [name, length] of [
      ['histogram scratch', histogramWordCount],
      ['draw scratch', drawCount * FOREST_TRAINING_DRAW_STRIDE],
      ['split candidate scratch', candidateCount * FOREST_TRAINING_CANDIDATE_STRIDE],
      ['progress scratch', FOREST_TRAINING_PROGRESS_LENGTH],
      ['dispatch gate scratch', 3 * (4 + 4 * props.maximumDepth)]
    ] as const) {
      const byteLength = length * Uint32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce treeCount, maximumDepth, featureCount, binCount, outputCount or bootstrapRowCount'
      );
      validateMaximumCount(id, `${name} byteLength`, byteLength, limits.maxBufferSize);
    }
    return getForestTrainingCommandNodes(graph, id, props, model, {
      drawCount,
      candidateCount,
      histogramWordCount
    });
  }
}
