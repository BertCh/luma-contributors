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
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  snapshotRasterGrid,
  validateRasterGrid
} from '../../analysis-core/graph-support/raster-grid-metadata';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getTrainingSamplesNodes} from './training-samples-nodes';
import {
  GPU_RASTER_TRAINING_SAMPLES_PARAMETER_LENGTH,
  MAXIMUM_TRAINING_SAMPLE_BAND_COUNT,
  MAXIMUM_TRAINING_SAMPLE_BLOCK_COUNT,
  MAXIMUM_TRAINING_SAMPLE_CELL_COUNT,
  MAXIMUM_TRAINING_SAMPLE_CLASS_COUNT,
  MAXIMUM_TRAINING_SAMPLE_FEATURE_WORD_COUNT,
  MAXIMUM_TRAINING_SAMPLE_FOLD_COUNT,
  MAXIMUM_TRAINING_SAMPLE_PATCH_RADIUS,
  RASTER_TRAINING_SAMPLES_ID,
  RASTER_TRAINING_SAMPLES_OPERATION,
  TRAINING_SAMPLE_SCAN_NODE_ALLOWANCE,
  TRAINING_SAMPLE_SORT_NODE_ALLOWANCE
} from './training-samples-parameters';

type WordView = GraphDataView<'uint32'>;

const STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'complete'] as const;
/** Packed upstream scan and radix passes, including the one-row sort copy, use 256 threads. */
const TRAINING_SAMPLE_PRIMITIVE_WORKGROUP_SIZE = 256;

export type GPURasterTrainingSamplesOutput = {
  /** Row-major source cell indices. Padding is 0xffffffff. Length supplies table capacity. */
  ids: WordView;
  /** Zero-based center labels. Padding is 0xffffffff. */
  labels: WordView;
  /** Source block lookup index per selected row. Padding is 0xffffffff. */
  blockIds: WordView;
  /** Zero-based test fold per selected row. Padding is 0xffffffff. */
  foldIds: WordView;
  /** One for a selected row and zero for padding, usable as the downstream row mask. */
  validity: WordView;
  /** Packed float32 [sample row, patch row, patch column, feature band]. Zero-filled padding. */
  features: GraphDataView<'float32'>;
  /** Eligible centers before quota and capacity, in [fold, class] order. */
  classCounts: WordView;
  /**
   * requiredCount is the exact sum of min(eligible count, quota) over all fold-class groups.
   * count is clamped to ids.length. overflow signals that capacity dropped a selected row.
   * complete certifies publication of the entire up-to-quota result, including an empty result.
   */
  status: Required<
    Pick<GPUCompactOutput['status'] & GPUCompletenessStatusPort, (typeof STATUS_FIELDS)[number]>
  >;
};

export type GPURasterTrainingSamplesProps = {
  id?: string;
  /** Shared grid for the label, block IDs and all feature bands. */
  grid: GPURasterMetadata;
  /** Prepared uint32 classes in [0, classCount), with optional validity. */
  labelBand: GPURasterBufferBand<'uint32'>;
  /** Prepared float32 buffer bands in feature order, with optional per-band validity. */
  featureBands: readonly GPURasterBufferBand<'float32'>[];
  /** One block lookup index per raster cell. Missing or out-of-range indices exclude the cell. */
  blockIds: WordView;
  /**
   * One fold per dense block index, for example GPUSpatialCrossValidation's output.folds with one
   * representative per block in lookup order. Missing or out-of-range folds exclude their blocks.
   */
  blockFolds: WordView;
  classCount: number;
  foldCount: number;
  /** Square patch radius in raster cells. Zero selects individual cells. Defaults to zero. */
  patchRadius?: number;
  /** Packed uint32 parameters from getGPURasterTrainingSamplesParameterValues. */
  parameters: WordView;
  output: GPURasterTrainingSamplesOutput;
};

export type TrainingSamplesShape = {
  readonly cellCount: number;
  readonly patchWidth: number;
  readonly patchCellCount: number;
  readonly groupCount: number;
};

const OUTPUT_FIELDS = [
  'ids',
  'labels',
  'blockIds',
  'foldIds',
  'validity',
  'features',
  'classCounts'
] as const;

type ValidationIdentity = {id: string; contributor: typeof RASTER_TRAINING_SAMPLES_OPERATION};

function captureBand(
  identity: ValidationIdentity,
  path: string,
  band: GPURasterBufferBand<'uint32'>
): Readonly<GPURasterBufferBand<'uint32'>>;
function captureBand(
  identity: ValidationIdentity,
  path: string,
  band: GPURasterBufferBand<'float32'>
): Readonly<GPURasterBufferBand<'float32'>>;
function captureBand(
  identity: ValidationIdentity,
  path: string,
  band: GPURasterBufferBand<'uint32' | 'float32'>
) {
  validateRequirement(identity, Boolean(band), `${path} must supply a prepared buffer band`);
  const {storage, ...fields} = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(identity, storage?.kind === 'buffer', `${path}.storage.kind must be buffer`);
  const {values} = captureConstructionFields(storage, ['values']);
  return Object.freeze({...fields, storage: Object.freeze({kind: 'buffer' as const, values})});
}

function validatePackedPort(
  identity: ValidationIdentity,
  path: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length?: number
): void {
  validateSinglePackedView(view, [format], identity, path);
  if (length !== undefined) validateViewLength(identity, path, view, length);
  validateRequirement(
    identity,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${path} buffer usage must include Buffer.STORAGE`
  );
}

function validateBand(
  identity: ValidationIdentity,
  path: string,
  band: GPURasterBufferBand<'uint32' | 'float32'>,
  format: 'float32' | 'uint32',
  cellCount: number
): void {
  validateRequirement(identity, band.format === format, `${path}.format must be ${format}`);
  validateRequirement(
    identity,
    (band.scale ?? 1) === 1 && (band.offset ?? 0) === 0 && band.noDataValue === undefined,
    `${path} must have identity scale/offset (1/0) and encode no-data in validity`
  );
  validatePackedPort(identity, `${path}.storage.values`, band.storage.values, format, cellCount);
  if (band.validity !== undefined) {
    validatePackedPort(identity, `${path}.validity`, band.validity, 'uint32', cellCount);
  }
}

function getInputViews(
  props: GPURasterTrainingSamplesProps
): Record<string, GraphDataView | undefined> {
  const views: Record<string, GraphDataView | undefined> = {
    blockIds: props.blockIds,
    blockFolds: props.blockFolds,
    parameters: props.parameters,
    'labelBand.storage.values': props.labelBand.storage.values,
    'labelBand.validity': props.labelBand.validity
  };
  for (const [bandIndex, band] of props.featureBands.entries()) {
    views[`featureBands[${bandIndex}].storage.values`] = band.storage.values;
    views[`featureBands[${bandIndex}].validity`] = band.validity;
  }
  return views;
}

function getOutputViews(output: GPURasterTrainingSamplesOutput): Record<string, GraphDataView> {
  return Object.fromEntries([
    ...OUTPUT_FIELDS.map(field => [`output.${field}`, output[field]] as const),
    ...STATUS_FIELDS.map(field => [`output.status.${field}`, output.status[field]] as const)
  ]);
}

/**
 * Extracts a reproducible, capped stratified sample without replacement in each spatial fold.
 * Patches must fit in the raster and every footprint cell must belong to the center's block and
 * have valid finite features in every band. Only the center must have a valid declared class.
 * Thus distinct folds cannot share a source feature cell, even for arbitrary raster block shapes.
 *
 * Each fold-class group takes up to the same requested quota. Scarcity leaves smaller groups;
 * unused quota is never redistributed. The compact table is ordered by fold, class, unsigned
 * counter-random priority, then source index. A short capacity keeps the prefix in that order.
 * For cross-validation, use the design's published training mask for each held-out fold.
 *
 * Compile-time: grid, view shapes, classCount, foldCount, patchRadius, band order and validity
 * presence. Per-frame: all view contents, including block assignments and the seed, scenario and
 * quota words. No distances are computed. Raster rows follow the shared input lattice.
 */
export class GPURasterTrainingSamples implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  /** Flattened feature columns per sample, including all patch cells and bands. */
  readonly featureCount: number;
  private readonly props: Readonly<GPURasterTrainingSamplesProps>;
  private readonly shape: TrainingSamplesShape;

  constructor(inputProps: GPURasterTrainingSamplesProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'labelBand',
      'featureBands',
      'blockIds',
      'blockFolds',
      'classCount',
      'foldCount',
      'patchRadius',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? RASTER_TRAINING_SAMPLES_ID;
    const identity: ValidationIdentity = {id, contributor: RASTER_TRAINING_SAMPLES_OPERATION};
    validateRequirement(identity, Boolean(fields.grid), 'grid must supply dimensions and affine');
    const gridFields = captureConstructionFields(fields.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    validateRequirement(
      identity,
      Array.isArray(gridFields.affine),
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(
      identity,
      'grid cell count',
      cellCount,
      MAXIMUM_TRAINING_SAMPLE_CELL_COUNT
    );
    validateRequirement(
      identity,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    const patchRadius = fields.patchRadius ?? 0;
    validateCapacity(identity, 'patchRadius', patchRadius, 0, MAXIMUM_TRAINING_SAMPLE_PATCH_RADIUS);
    validateCapacity(
      identity,
      'classCount',
      fields.classCount,
      1,
      MAXIMUM_TRAINING_SAMPLE_CLASS_COUNT
    );
    validateCapacity(
      identity,
      'foldCount',
      fields.foldCount,
      2,
      MAXIMUM_TRAINING_SAMPLE_FOLD_COUNT
    );
    const groupCount = fields.foldCount * fields.classCount;
    validateRequirement(
      identity,
      Array.isArray(fields.featureBands),
      'featureBands must be an array of packed float32 bands'
    );
    const bandCount = fields.featureBands.length;
    validateCapacity(
      identity,
      'featureBands.length',
      bandCount,
      1,
      MAXIMUM_TRAINING_SAMPLE_BAND_COUNT
    );
    const labelBand = captureBand(identity, 'labelBand', fields.labelBand);
    const featureBands = Object.freeze(
      Array.from({length: bandCount}, (_, index) =>
        captureBand(identity, `featureBands[${index}]`, fields.featureBands[index])
      )
    );
    validateBand(identity, 'labelBand', labelBand, 'uint32', cellCount);
    for (const [bandIndex, band] of featureBands.entries()) {
      validateBand(identity, `featureBands[${bandIndex}]`, band, 'float32', cellCount);
    }
    validatePackedPort(identity, 'blockIds', fields.blockIds, 'uint32', cellCount);
    validatePackedPort(identity, 'blockFolds', fields.blockFolds, 'uint32');
    validateCapacity(
      identity,
      'blockFolds.length',
      fields.blockFolds.length,
      1,
      MAXIMUM_TRAINING_SAMPLE_BLOCK_COUNT
    );
    validatePackedPort(
      identity,
      'parameters',
      fields.parameters,
      'uint32',
      GPU_RASTER_TRAINING_SAMPLES_PARAMETER_LENGTH
    );

    validateRequirement(
      identity,
      Boolean(fields.output),
      'output must supply caller-owned table views and status'
    );
    const outputFields = captureConstructionFields(fields.output, [
      ...OUTPUT_FIELDS,
      'status'
    ] as const);
    validateRequirement(
      identity,
      Boolean(outputFields.status),
      'output.status must supply four uint32 scalars'
    );
    const status = captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    validatePackedPort(identity, 'output.ids', output.ids, 'uint32');
    const capacity = output.ids.length;
    validateCapacity(identity, 'output.ids.length', capacity, 1, cellCount);
    const patchWidth = 2 * patchRadius + 1;
    const patchCellCount = patchWidth * patchWidth;
    const featureCount = patchCellCount * bandCount;
    const featureWordCount = capacity * featureCount;
    validateMaximumCount(
      identity,
      'output.features word count',
      featureWordCount,
      MAXIMUM_TRAINING_SAMPLE_FEATURE_WORD_COUNT
    );
    validatePackedPort(identity, 'output.features', output.features, 'float32', featureWordCount);
    validatePackedPort(identity, 'output.classCounts', output.classCounts, 'uint32', groupCount);
    for (const field of ['labels', 'blockIds', 'foldIds', 'validity'] as const) {
      validatePackedPort(identity, `output.${field}`, output[field], 'uint32', capacity);
    }
    for (const field of STATUS_FIELDS) {
      validatePackedPort(identity, `output.status.${field}`, status[field], 'uint32', 1);
    }

    const props = Object.freeze({...fields, grid, patchRadius, labelBand, featureBands, output});
    const outputs = getOutputViews(output);
    const inputs = getInputViews(props);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {
        'output.ids': output.ids,
        'output.labels': output.labels,
        'output.foldIds': output.foldIds,
        'output.validity': output.validity
      },
      {strictAlignedBindings: true}
    );
    validateDisjointWritableViews(
      id,
      Object.fromEntries(STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]])),
      {strictAlignedBindings: true}
    );
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.blockIds': output.blockIds, 'output.features': output.features},
      {'output.ids': output.ids}
    );
    this.estimatedCommandNodeCount =
      8 +
      2 * bandCount +
      2 * TRAINING_SAMPLE_SORT_NODE_ALLOWANCE +
      TRAINING_SAMPLE_SCAN_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.props = props;
    this.featureCount = featureCount;
    this.shape = Object.freeze({cellCount, patchWidth, patchCellCount, groupCount});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, shape} = this;
    const ports = {...getInputViews(props), ...getOutputViews(props.output)};
    validateGraphViewsBelongToGraph(id, graph, Object.values(ports));
    validateGraphChunkBindingRanges(graph, id, ports);
    // The published packed radix sort uses at most 16 histogram words per 256 source cells,
    // including a partial group. The one-row sort takes the copy path.
    const histogramWords =
      shape.cellCount > 1
        ? 16 * Math.ceil(shape.cellCount / TRAINING_SAMPLE_PRIMITIVE_WORKGROUP_SIZE)
        : 0;
    const largestScratch = Math.max(shape.cellCount, shape.groupCount + 1, histogramWords);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'training sample sort and group scratch',
      largestScratch * Uint32Array.BYTES_PER_ELEMENT,
      'use a smaller raster or fewer fold-class groups'
    );
    validateCapacity(
      id,
      'device.maxStorageBuffersPerShaderStage',
      graph.device.limits.maxStorageBuffersPerShaderStage,
      7
    );
    for (const name of ['maxComputeWorkgroupSizeX', 'maxComputeInvocationsPerWorkgroup'] as const) {
      validateRequirement(
        id,
        graph.device.limits[name] >= TRAINING_SAMPLE_PRIMITIVE_WORKGROUP_SIZE,
        `device.limits.${name} must be at least ${TRAINING_SAMPLE_PRIMITIVE_WORKGROUP_SIZE}`
      );
    }
    return getTrainingSamplesNodes(graph, id, props, shape);
  }
}
