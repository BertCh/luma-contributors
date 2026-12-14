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
  GPURasterBand,
  GPURasterMetadata,
  GPURasterScalarFormat
} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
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
import {
  createClassificationAgreementNodes,
  type ClassificationAgreementLabelSource
} from './classification-agreement-kernels';
import {
  CLASSIFICATION_AGREEMENT_SORT_NODE_ALLOWANCE,
  GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_CLASS_COUNT,
  GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT
} from './classification-agreement-parameters';

const LABEL_FORMATS = ['uint32', 'sint32', 'float32'] as const;
const MISSING_UNSIGNED_LABEL = 0xffffffff;
const MINIMUM_SIGNED_LABEL = -0x80000000;
const MAXIMUM_SIGNED_LABEL = 0x7fffffff;
/** Largest storage binding count of the class and overall publication passes. */
const MAXIMUM_KERNEL_BINDING_COUNT = 8;
/** Histogram, sort and segmented reduction use 256-thread workgroups. */
const PRIMITIVE_WORKGROUP_SIZE = 256;

export type GPUClassificationAgreementLabelColumn = {
  /** A packed scalar column of integer class labels in any supported storage format. */
  values: GraphDataView<GPURasterScalarFormat>;
  /** Zero excludes this row before the label or weight is checked. */
  mask?: GraphDataView<'uint32'>;
};

export type GPUClassificationAgreementStatus = Required<
  GPUCompletenessStatusPort & GPUInvalidStatusPort
> & {
  /** Number of selected pairs with two declared labels and positive weight. */
  validCount: GPUStatusScalar;
  /** One of GPU_CLASSIFICATION_AGREEMENT_STATUS. Invalid rows are counted independently. */
  code: GPUStatusScalar;
};

export type GPUClassificationAgreementOutput = {
  /** Class-order square matrix, reference rows and prediction columns. */
  confusionMatrix: GraphDataView<'float32'>;
  /** Sum of the reference row for each class, in class order. */
  support: GraphDataView<'float32'>;
  precision: GraphDataView<'float32'>;
  recall: GraphDataView<'float32'>;
  f1: GraphDataView<'float32'>;
  intersectionOverUnion: GraphDataView<'float32'>;
  /** Per-class bit flags from GPU_CLASSIFICATION_AGREEMENT_VALIDITY. Undefined scores are zero. */
  validity: GraphDataView<'uint32'>;
  /** One float32 scalar. Zero for empty input, NaN for a nonfinite total. */
  overallAccuracy: GraphDataView<'float32'>;
  /** One float32 scalar. Zero if undefined, NaN for a nonfinite total. */
  kappa: GraphDataView<'float32'>;
  /**
   * complete is 1 when all eligible pairs contributed and total mass is finite.
   * invalidCount counts selected pairs rejected for undeclared labels or malformed weights.
   */
  status: GPUClassificationAgreementStatus;
};

export type GPUClassificationAgreementProps = {
  id?: string;
  /** Unique integer label identities in the requested output order. */
  classOrder: readonly number[];
  /** Optional additional row filter shared by both inputs. */
  mask?: GraphDataView<'uint32'>;
  /** Float32 sample weights. Positive weights must be in [2^-32, 2^32]. Zero excludes the pair. */
  weights?: GraphDataView<'float32'>;
  output: GPUClassificationAgreementOutput;
} & (
  | {
      columns: {
        referenceLabels: GPUClassificationAgreementLabelColumn;
        predictedLabels: GPUClassificationAgreementLabelColumn;
      };
      rasterPair?: never;
    }
  | {
      columns?: never;
      rasterPair: {
        referenceBand: GPURasterBand;
        predictedBand: GPURasterBand;
        /** Shared grid for two already co-registered row-major buffer bands. */
        grid: GPURasterMetadata;
      };
    }
);

const STATUS_FIELDS = ['validCount', 'invalidCount', 'complete', 'code'] as const;
const OUTPUT_FIELDS = [
  'confusionMatrix',
  'support',
  'precision',
  'recall',
  'f1',
  'intersectionOverUnion',
  'validity',
  'overallAccuracy',
  'kappa',
  'status'
] as const;

/**
 * Computes ordinary (optionally sample-weighted) classification agreement on paired GPU rows.
 * Class IDs are shared identities: there is no matching or relabeling of the two axes.
 *
 * Compile-time: class order, label formats, row count, optional views, and raster metadata.
 * Per-frame: the contents of label, mask, validity and weight views.
 * Return class IDs are available on the frozen classOrder snapshot. Every output is caller-owned.
 *
 * Masks, band nodata, float NaN labels and the uint32 missing-label sentinel exclude pairs.
 * Selected pairs with undeclared labels or weights outside the documented range are excluded and
 * counted in invalidCount. The other rows still produce scores and complete is cleared.
 * Empty input and degenerate kappa have explicit codes. The positive weight bounds protect totals
 * and nonzero chance terms from overflow and underflow. Omitted weights represent unit mass.
 */
export class GPUClassificationAgreement implements GPUCommandNodeProducer {
  readonly id: string;
  readonly classOrder: readonly number[];
  readonly output: Readonly<GPUClassificationAgreementOutput>;
  readonly estimatedCommandNodeCount: number;
  private readonly reference: ClassificationAgreementLabelSource;
  private readonly prediction: ClassificationAgreementLabelSource;
  private readonly mask?: GraphDataView<'uint32'>;
  private readonly weights?: GraphDataView<'float32'>;
  private readonly inputViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputViews: Readonly<Record<string, GraphDataView>>;

  constructor(inputProps: GPUClassificationAgreementProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'classOrder',
      'columns',
      'rasterPair',
      'mask',
      'weights',
      'output'
    ]);
    const id = props.id ?? 'classification-agreement';
    this.id = id;

    validateRequirement(id, Array.isArray(props.classOrder), 'classOrder must be an array');
    const classCount = props.classOrder.length;
    validateCapacity(
      id,
      'classOrder.length',
      classCount,
      1,
      GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_CLASS_COUNT
    );
    const classOrder = Array.from({length: classCount}, (_, classIndex) => {
      const label = props.classOrder[classIndex];
      return label === 0 ? 0 : label;
    });
    const seenLabels = new Set<number>();
    for (const [classIndex, label] of classOrder.entries()) {
      validateCapacity(
        id,
        `classOrder[${classIndex}]`,
        label,
        MINIMUM_SIGNED_LABEL,
        MISSING_UNSIGNED_LABEL - 1
      );
      validateRequirement(
        id,
        !seenLabels.has(label),
        `classOrder[${classIndex}] must be a unique class label`
      );
      seenLabels.add(label);
    }
    this.classOrder = Object.freeze(classOrder);

    const {columns, rasterPair, mask, weights} = props;
    const pairRequirement = 'exactly one of columns and rasterPair is required';
    let referencePath: string;
    let predictionPath: string;
    let expectedRowCount: number | undefined;
    if (columns) {
      validateRequirement(id, !rasterPair, pairRequirement);
      const pair = captureConstructionFields(columns, ['referenceLabels', 'predictedLabels']);
      referencePath = 'columns.referenceLabels';
      predictionPath = 'columns.predictedLabels';
      this.reference = captureColumn(id, referencePath, pair.referenceLabels);
      this.prediction = captureColumn(id, predictionPath, pair.predictedLabels);
    } else {
      validateRequirement(id, Boolean(rasterPair) && rasterPair !== undefined, pairRequirement);
      const pair = captureConstructionFields(rasterPair, [
        'referenceBand',
        'predictedBand',
        'grid'
      ]);
      referencePath = 'rasterPair.referenceBand';
      predictionPath = 'rasterPair.predictedBand';
      validateRequirement(id, Boolean(pair.grid?.affine), 'rasterPair.grid must include an affine');
      expectedRowCount = validateRasterGrid(id, snapshotRasterGrid(pair.grid));
      this.reference = captureBand(id, referencePath, pair.referenceBand);
      this.prediction = captureBand(id, predictionPath, pair.predictedBand);
    }
    const rowCount = expectedRowCount ?? this.reference.values.length;
    validateCapacity(id, 'rowCount', rowCount, 0, GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT);
    validateViewLength(id, `${referencePath}.values`, this.reference.values, rowCount);
    validateViewLength(id, `${predictionPath}.values`, this.prediction.values, rowCount);
    const referenceMaskPath = `${referencePath}.${columns ? 'mask' : 'validity'}`;
    const predictionMaskPath = `${predictionPath}.${columns ? 'mask' : 'validity'}`;
    for (const [path, view] of [
      [referenceMaskPath, this.reference.mask],
      [predictionMaskPath, this.prediction.mask],
      ['mask', mask]
    ] as const) {
      if (view !== undefined) validatePackedRows(id, path, view, 'uint32', rowCount);
    }
    if (weights !== undefined) validatePackedRows(id, 'weights', weights, 'float32', rowCount);
    this.mask = mask;
    this.weights = weights;
    this.inputViews = {
      [`${referencePath}.values`]: this.reference.values,
      [`${predictionPath}.values`]: this.prediction.values,
      [referenceMaskPath]: this.reference.mask,
      [predictionMaskPath]: this.prediction.mask,
      mask,
      weights
    };

    validateRequirement(
      id,
      Boolean(props.output),
      'output must supply the caller-owned result views'
    );
    const {status, ...output} = captureConstructionFields(props.output, OUTPUT_FIELDS);
    validateRequirement(
      id,
      Boolean(status),
      'output.status must supply the caller-owned status views'
    );
    const capturedStatus = captureWritableStatusFields(id, status, STATUS_FIELDS);
    const outputViews: Record<string, GraphDataView> = {};
    const classScoreViews: Record<string, GraphDataView> = {};
    const overallScoreViews: Record<string, GraphDataView> = {};
    for (const name of OUTPUT_FIELDS) {
      if (name === 'status') continue;
      const overallScore = name === 'overallAccuracy' || name === 'kappa';
      const length =
        name === 'confusionMatrix' ? classOrder.length ** 2 : overallScore ? 1 : classOrder.length;
      const path = `output.${name}`;
      validatePackedRows(
        id,
        path,
        output[name],
        name === 'validity' ? 'uint32' : 'float32',
        length
      );
      outputViews[path] = output[name];
      if (overallScore) {
        overallScoreViews[path] = output[name];
      } else if (name !== 'confusionMatrix') {
        classScoreViews[path] = output[name];
      }
    }
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validatePackedRows(id, path, capturedStatus[name], 'uint32', 1);
      outputViews[path] = capturedStatus[name];
      overallScoreViews[path] = capturedStatus[name];
    }
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    validateGraphOutputsDisjointFromInputs(id, outputViews, this.inputViews);
    validateDisjointWritableViews(id, classScoreViews, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, overallScoreViews, {strictAlignedBindings: true});
    validateWritableBuffersDisjointFromReadOnly(id, classScoreViews, {
      'output.confusionMatrix': output.confusionMatrix
    });
    this.output = Object.freeze({...output, status: capturedStatus});
    this.outputViews = outputViews;

    this.estimatedCommandNodeCount =
      rowCount === 0 ? 3 : weights ? CLASSIFICATION_AGREEMENT_SORT_NODE_ALLOWANCE + 5 : 6;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, classOrder, reference, prediction, mask, weights, output} = this;
    const rowCount = reference.values.length;
    const matrixSize = classOrder.length ** 2;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.inputViews));
    validateGraphChunkBindingRanges(
      graph,
      id,
      rowCount ? {...this.inputViews, ...this.outputViews} : this.outputViews
    );
    const {limits} = graph.device;
    validateMaximumCount(
      id,
      'kernel storage bindings',
      MAXIMUM_KERNEL_BINDING_COUNT,
      limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    if (rowCount > 0) {
      validateMaximumCount(
        id,
        'primitive workgroup size',
        PRIMITIVE_WORKGROUP_SIZE,
        limits.maxComputeWorkgroupSizeX,
        'maxComputeWorkgroupSizeX'
      );
      validateMaximumCount(
        id,
        'primitive workgroup size',
        PRIMITIVE_WORKGROUP_SIZE,
        limits.maxComputeInvocationsPerWorkgroup,
        'maxComputeInvocationsPerWorkgroup'
      );
    }
    for (const [name, byteLength] of [
      ['class marginals', classOrder.length * 16],
      ['encoded rows', rowCount * 4],
      ['pair-bin evidence', rowCount ? (matrixSize + 2) * 4 : 0]
    ] as const) {
      if (byteLength === 0) continue;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce the input row count or class count'
      );
      validateMaximumCount(
        id,
        `${name} byteLength`,
        byteLength,
        limits.maxBufferSize,
        'maxBufferSize'
      );
    }
    return createClassificationAgreementNodes(graph, {
      id,
      classOrder,
      reference,
      prediction,
      mask,
      weights,
      output
    });
  }
}

function validatePackedRows(
  id: string,
  path: string,
  view: GraphDataView,
  format: GPURasterScalarFormat,
  rowCount: number
): void {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, rowCount);
}

function captureColumn(
  id: string,
  path: string,
  column: GPUClassificationAgreementLabelColumn
): ClassificationAgreementLabelSource {
  validateRequirement(id, Boolean(column), `${path} must supply a label column`);
  const {values, mask} = captureConstructionFields(column, ['values', 'mask']);
  validateSinglePackedView(values, LABEL_FORMATS, `${id} ${path}.values`, id);
  return {values, mask};
}

function captureBand(
  id: string,
  path: string,
  band: GPURasterBand
): ClassificationAgreementLabelSource {
  validateRequirement(id, Boolean(band), `${path} must supply a raster band`);
  const {
    id: bandId,
    format,
    scale,
    offset,
    noDataValue,
    storage,
    validity
  } = captureConstructionFields(band, [
    'id',
    'format',
    'scale',
    'offset',
    'noDataValue',
    'storage',
    'validity'
  ]);
  validateRequirement(
    id,
    typeof bandId === 'string' && bandId.length > 0,
    `${path}.id must be a nonempty band identifier`
  );
  validateRequirement(id, storage?.kind === 'buffer', `${path}.storage must be a packed buffer`);
  validateRequirement(
    id,
    LABEL_FORMATS.includes(format),
    `${path}.format must be uint32, sint32 or float32`
  );
  validateRequirement(
    id,
    (scale ?? 1) === 1 && (offset ?? 0) === 0,
    `${path} scale and offset must be identity (1 and 0)`
  );
  const values = storage.values;
  validateSinglePackedView(values, [format], `${id} ${path}.values`, id);
  if (noDataValue === undefined) return {values, mask: validity};
  if (format === 'float32') {
    validateRequirement(
      id,
      typeof noDataValue === 'number' &&
        (Number.isNaN(noDataValue) || Number.isFinite(Math.fround(noDataValue))),
      `${path}.noDataValue must round to finite float32 or be NaN`
    );
  } else {
    validateCapacity(
      id,
      `${path}.noDataValue`,
      noDataValue,
      format === 'uint32' ? 0 : MINIMUM_SIGNED_LABEL,
      format === 'uint32' ? MISSING_UNSIGNED_LABEL : MAXIMUM_SIGNED_LABEL
    );
  }
  return {values, mask: validity, noDataValue};
}
