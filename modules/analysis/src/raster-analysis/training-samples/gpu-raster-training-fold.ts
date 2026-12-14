// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterTrainingSamplesOutput} from './gpu-raster-training-samples';
import {
  MAXIMUM_TRAINING_SAMPLE_BLOCK_COUNT,
  MAXIMUM_TRAINING_SAMPLE_CELL_COUNT,
  MAXIMUM_TRAINING_SAMPLE_FEATURE_WORD_COUNT,
  MAXIMUM_TRAINING_SAMPLE_FOLD_COUNT,
  MISSING_TRAINING_SAMPLE_ID
} from './training-samples-parameters';

const OPERATION = 'GPURasterTrainingFold';
/** The forest consumer uses at most 32 bins and 32 feature columns. */
const MAXIMUM_FOREST_BIN_COUNT = 32;
const MAXIMUM_FOREST_FEATURE_COUNT = 32;
/** Bounds the total work of the per-output-word boundary comparisons. */
const MAXIMUM_FOLD_BIN_COMPARISONS = 2 ** 26;

type WordView = GraphDataView<'uint32'>;
type SampleColumns = Pick<GPURasterTrainingSamplesOutput, 'blockIds' | 'validity' | 'labels'>;

export type GPURasterTrainingFoldOutput = {
  /** One for a sampled row admitted by the block training mask, zero otherwise. */
  validity: WordView;
  /** Class per admitted row, 0xffffffff for all excluded rows. */
  labels: WordView;
  /** Present with binning. Packed [feature, sample row] uint32 codes. */
  featureBins?: WordView;
};

export type GPURasterTrainingFoldProps = {
  id?: string;
  samples: SampleColumns;
  /** Fold-major [holdout fold, block]; for example GPUSpatialCrossValidation.output.training. */
  blockTraining: WordView;
  /** Determines the block stride together with blockTraining.length. */
  foldCount: number;
  /** One uint32 holdout fold index. An out-of-range value excludes all rows. */
  heldOutFold: WordView;
  binning?: {
    /** Packed [sample row, feature] float32 rows from the sampler. */
    features: GraphDataView<'float32'>;
    /** Packed [feature, binCount - 1] float32 boundaries fitted using the selected training fold. */
    boundaries: GraphDataView<'float32'>;
    /** 2–32 numeric bins, with code binCount reserved for missing or excluded features. */
    binCount: number;
  };
  output: GPURasterTrainingFoldOutput;
};

/**
 * Projects the design's authoritative block training mask onto sampled rows. Optional forest
 * binning writes feature-major codes directly. The bin code counts boundaries at or below the
 * feature value, with both zero signs treated as equal. A nonfinite value or boundary uses the
 * missing bin. Duplicate boundaries leave empty bins.
 *
 * Compile-time: fold count, view shapes and binning presence and count. Per-frame: view contents,
 * including the held-out fold and its matching boundaries. The caller fits the boundaries and
 * selects forest bootstrap draws from rows with output.validity equal to one.
 */
export class GPURasterTrainingFold implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: Readonly<GPURasterTrainingFoldProps>;
  private readonly blockCount: number;
  private readonly featureCount: number;
  private readonly ports: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(input: GPURasterTrainingFoldProps) {
    const fields = captureConstructionFields(input, [
      'id',
      'samples',
      'blockTraining',
      'foldCount',
      'heldOutFold',
      'binning',
      'output'
    ]);
    const id = fields.id ?? 'raster-training-fold';
    const identity = {id, contributor: OPERATION};
    validateRequirement(id, Boolean(fields.samples), 'samples must supply row-aligned table views');
    validateRequirement(id, Boolean(fields.output), 'output must supply row-aligned table views');
    const samples = captureConstructionFields(fields.samples, ['blockIds', 'validity', 'labels']);
    const output = captureConstructionFields(fields.output, ['validity', 'labels', 'featureBins']);
    const binning = fields.binning
      ? captureConstructionFields(fields.binning, ['features', 'boundaries', 'binCount'])
      : undefined;
    validateRequirement(
      id,
      Boolean(binning) === (output.featureBins !== undefined),
      'output.featureBins and binning must be supplied together'
    );

    validateSinglePackedView(samples.validity, ['uint32'], identity, 'samples.validity');
    const rowCount = samples.validity.length;
    validateCapacity(
      id,
      'samples.validity.length',
      rowCount,
      1,
      MAXIMUM_TRAINING_SAMPLE_CELL_COUNT
    );
    validateCapacity(id, 'foldCount', fields.foldCount, 2, MAXIMUM_TRAINING_SAMPLE_FOLD_COUNT);
    validateSinglePackedView(fields.blockTraining, ['uint32'], identity, 'blockTraining');
    const blockCount = fields.blockTraining.length / fields.foldCount;
    validateCapacity(
      id,
      'blockTraining.length / foldCount',
      blockCount,
      1,
      MAXIMUM_TRAINING_SAMPLE_BLOCK_COUNT
    );

    const inputs: Record<string, GraphDataView> = {
      'samples.blockIds': samples.blockIds,
      'samples.validity': samples.validity,
      'samples.labels': samples.labels,
      blockTraining: fields.blockTraining,
      heldOutFold: fields.heldOutFold
    };
    const outputs: Record<string, GraphDataView | undefined> = {
      'output.validity': output.validity,
      'output.labels': output.labels,
      'output.featureBins': output.featureBins
    };
    for (const [name, view, length] of [
      ['samples.blockIds', samples.blockIds, rowCount],
      ['samples.labels', samples.labels, rowCount],
      ['heldOutFold', fields.heldOutFold, 1],
      ['output.validity', output.validity, rowCount],
      ['output.labels', output.labels, rowCount]
    ] as const) {
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, length);
    }

    let featureCount = 0;
    if (binning && output.featureBins !== undefined) {
      validateCapacity(id, 'binning.binCount', binning.binCount, 2, MAXIMUM_FOREST_BIN_COUNT);
      validateSinglePackedView(binning.features, ['float32'], identity, 'binning.features');
      featureCount = binning.features.length / rowCount;
      validateCapacity(
        id,
        'binning.features.length / sample rows',
        featureCount,
        1,
        MAXIMUM_FOREST_FEATURE_COUNT
      );
      const featureWords = rowCount * featureCount;
      const boundaryCount = binning.binCount - 1;
      validateMaximumCount(
        id,
        'binning.features word count',
        featureWords,
        MAXIMUM_TRAINING_SAMPLE_FEATURE_WORD_COUNT
      );
      validateMaximumCount(
        id,
        'binning feature and boundary comparisons',
        featureWords * boundaryCount,
        MAXIMUM_FOLD_BIN_COMPARISONS
      );
      validateSinglePackedView(binning.boundaries, ['float32'], identity, 'binning.boundaries');
      validateViewLength(
        id,
        'binning.boundaries',
        binning.boundaries,
        featureCount * boundaryCount
      );
      validateSinglePackedView(output.featureBins, ['uint32'], identity, 'output.featureBins');
      validateViewLength(id, 'output.featureBins', output.featureBins, featureWords);
      inputs['binning.features'] = binning.features;
      inputs['binning.boundaries'] = binning.boundaries;
    }

    const ports = {...inputs, ...outputs};
    for (const [name, view] of Object.entries(ports)) {
      if (view) {
        validateRequirement(
          id,
          (view.buffer.usage & Buffer.STORAGE) !== 0,
          `${name} buffer usage must include Buffer.STORAGE`
        );
      }
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {'output.validity': output.validity, 'output.labels': output.labels},
      {strictAlignedBindings: true}
    );
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.featureBins': output.featureBins},
      {'output.validity': output.validity}
    );
    this.id = id;
    this.props = Object.freeze({...fields, samples, output, binning});
    this.ports = Object.freeze(ports);
    this.blockCount = blockCount;
    this.featureCount = featureCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, ports, blockCount, featureCount} = this;
    const {samples, output, blockTraining, foldCount, heldOutFold, binning} = props;
    const rowCount = samples.validity.length;
    validateGraphViewsBelongToGraph(id, graph, Object.values(ports));
    validateGraphChunkBindingRanges(graph, id, ports);
    const missing = `${MISSING_TRAINING_SAMPLE_ID}u`;
    const nodes = [
      createWGSLKernelNode(graph, {
        id: `${id}-gather-training-mask`,
        operation: OPERATION,
        variant: 'gather-training-mask',
        invocationCount: rowCount,
        bindings: [
          {name: 'sampleBlocks', view: samples.blockIds, type: 'u32', access: 'read'},
          {name: 'sampleValidity', view: samples.validity, type: 'u32', access: 'read'},
          {name: 'sampleLabels', view: samples.labels, type: 'u32', access: 'read'},
          {name: 'blockTraining', view: blockTraining, type: 'u32', access: 'read'},
          {name: 'heldOutFold', view: heldOutFold, type: 'u32', access: 'read'},
          {name: 'outputValidity', view: output.validity, type: 'u32', access: 'read_write'},
          {name: 'outputLabels', view: output.labels, type: 'u32', access: 'read_write'}
        ],
        body: /* wgsl */ `
let blockId = sampleBlocks[sampleBlocksOffset + index];
let label = sampleLabels[sampleLabelsOffset + index];
let fold = heldOutFold[heldOutFoldOffset];
var keep = false;
if (sampleValidity[sampleValidityOffset + index] != 0u && label != ${missing} &&
    blockId < ${blockCount}u && fold < ${foldCount}u) {
  keep = blockTraining[blockTrainingOffset + fold * ${blockCount}u + blockId] != 0u;
}
outputValidity[outputValidityOffset + index] = u32(keep);
outputLabels[outputLabelsOffset + index] = select(${missing}, label, keep);`
      })
    ];
    if (binning && output.featureBins) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-forest-feature-bins`,
          operation: OPERATION,
          variant: 'forest-feature-bins',
          invocationCount: rowCount * featureCount,
          bindings: [
            {name: 'features', view: binning.features, type: 'u32', access: 'read'},
            {name: 'boundaries', view: binning.boundaries, type: 'u32', access: 'read'},
            {name: 'rowValidity', view: output.validity, type: 'u32', access: 'read'},
            {name: 'featureBins', view: output.featureBins, type: 'u32', access: 'read_write'}
          ],
          declarations: /* wgsl */ `
${IS_FINITE_VALUE_BITS_WGSL}
${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
const BOUNDARY_COUNT: u32 = ${binning.binCount - 1}u;
const MISSING_BIN: u32 = ${binning.binCount}u;`,
          body: /* wgsl */ `
let featureIndex = index / ${rowCount}u;
let rowIndex = index % ${rowCount}u;
featureBins[featureBinsOffset + index] = MISSING_BIN;
if (rowValidity[rowValidityOffset + rowIndex] == 0u) {
  return;
}
let value = features[featuresOffset + rowIndex * ${featureCount}u + featureIndex];
if (!isFiniteValueBits(value)) {
  return;
}
let orderedValue = getZeroNormalizedOrderedKeyFromBits(value);
let boundaryStart = boundariesOffset + featureIndex * BOUNDARY_COUNT;
var bin = 0u;
// contract-allow: single-invocation Construction allows at most 31 boundaries per forest feature.
for (var boundaryIndex = 0u; boundaryIndex < BOUNDARY_COUNT; boundaryIndex++) {
  let boundary = boundaries[boundaryStart + boundaryIndex];
  if (!isFiniteValueBits(boundary)) {
    return;
  }
  bin += u32(orderedValue >= getZeroNormalizedOrderedKeyFromBits(boundary));
}
featureBins[featureBinsOffset + index] = bin;`
        })
      );
    }
    return nodes;
  }
}
