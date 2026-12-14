// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import type {GPUDenseNetworkLayout} from '../../analysis-core/dense-network/index';
import {GPU_ADAM_STEP_PARAMETER_LENGTH} from '../../analysis-core/kernels/adam-step-parameters';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateFittingView} from '../../analysis-core/kernels/fitting-utils';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRasterGrid} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {getEmbeddingHeadFitNodes} from './embedding-head-fit-nodes';
import {getEmbeddingHeadInferenceNodes} from './embedding-head-inference-nodes';
import {
  getEmbeddingHeadFitBudget,
  getEmbeddingHeadInferenceBudget,
  MAXIMUM_RASTER_EMBEDDING_HEAD_ITERATIONS,
  MAXIMUM_RASTER_EMBEDDING_HEAD_LABEL_COUNT,
  MAXIMUM_RASTER_EMBEDDING_HEAD_PIXEL_COUNT,
  planRasterEmbeddingHead,
  RASTER_EMBEDDING_HEAD_ID,
  type GPURasterEmbeddingHeadModel,
  type RasterEmbeddingHeadPlan
} from './embedding-head-parameters';

type FloatView = GraphDataView<'float32'>;
type WordView = GraphDataView<'uint32'>;
type HeadOutputStatus = Required<GPUCompletenessStatusPort>;
type FitOutputStatus = Required<
  GPUCompletenessStatusPort & GPUInvalidStatusPort & GPUIterationStatusPort
>;

const FIT_STATUS_FIELDS = [
  'complete',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

/** Float32 bands in zero-based class order, and one uint32 argmax raster. */
export type GPURasterEmbeddingHeadClassificationOutput = {
  probabilities: readonly FloatView[];
  /** Lowest index wins an exact float32 tie. Invalid pixels are 0xffffffff. */
  labels: WordView;
  validity: WordView;
  /** One when the model satisfies the numerical limits and any supplied fit certificate is one. */
  status: HeadOutputStatus;
};

/** Independent float32 regression bands in model channel order. */
export type GPURasterEmbeddingHeadRegressionOutput = {
  values: readonly FloatView[];
  validity: WordView;
  /** One when the weights are finite and any supplied fit certificate is one. */
  status: HeadOutputStatus;
};

export type GPURasterEmbeddingHeadInferenceOutput =
  | GPURasterEmbeddingHeadClassificationOutput
  | GPURasterEmbeddingHeadRegressionOutput;

export type GPURasterEmbeddingHeadFitOutput = {
  /** Flat weights and biases in the shared dense-network layout. Use when status.complete is one. */
  weights: FloatView;
  /** maximumIterations + 1 values; unused entries are NaN. Index zero is the initial loss. */
  lossHistory: FloatView;
  /**
   * complete certifies a usable fitted iterate and finite objective, even at the iteration limit.
   * invalidCount counts excluded label rows. iterationCount counts issued Adam updates.
   */
  status: FitOutputStatus;
};

export type GPURasterEmbeddingHeadOutput =
  | GPURasterEmbeddingHeadInferenceOutput
  | GPURasterEmbeddingHeadFitOutput;

type CommonProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Interleaved float32 [row, column, dimension] encoder output. */
  vectors: FloatView;
  /** One uint32 per cell; zero masks the entire embedding. */
  validity?: WordView;
};

export type GPURasterEmbeddingHeadInferenceProps = CommonProps & {
  mode: 'inference';
  weights: FloatView;
  /** Optional status.complete from an upstream fit. A word other than one suppresses all bands. */
  fitComplete?: WordView;
} & (
    | {
        model: Extract<GPURasterEmbeddingHeadModel, {kind: 'classification'}>;
        output: GPURasterEmbeddingHeadClassificationOutput;
      }
    | {
        model: Extract<GPURasterEmbeddingHeadModel, {kind: 'regression'}>;
        output: GPURasterEmbeddingHeadRegressionOutput;
      }
  );

export type GPURasterEmbeddingHeadFitProps = CommonProps & {
  mode: 'fit';
  /** One packed raster index per labelled observation. Repeated indices are repeated observations. */
  pixelRows: WordView;
  /** Initial model, copied into output.weights on every execution. */
  initialWeights: FloatView;
  /** Float32 controls packed by getGPUAdamStepParameterValues. */
  adamParameters: FloatView;
  maximumIterations: number;
  output: GPURasterEmbeddingHeadFitOutput;
} & (
    | {
        model: Extract<GPURasterEmbeddingHeadModel, {kind: 'classification'}>;
        /** Zero-based class index per labelled observation. */
        targets: WordView;
      }
    | {
        model: Extract<GPURasterEmbeddingHeadModel, {kind: 'regression'}>;
        /** Float32 targets in [label row, output channel] order. */
        targets: FloatView;
      }
  );

export type GPURasterEmbeddingHeadProps =
  | GPURasterEmbeddingHeadInferenceProps
  | GPURasterEmbeddingHeadFitProps;

type CommonSnapshot = Readonly<Pick<CommonProps, 'vectors' | 'validity'>>;
export type EmbeddingHeadInferenceSnapshot = CommonSnapshot &
  Readonly<{
    weights: FloatView;
    fitComplete?: WordView;
    validityOutput: WordView;
    completeOutput: WordView;
    labels?: WordView;
    bands: readonly FloatView[];
  }>;

export type EmbeddingHeadFitSnapshot = CommonSnapshot &
  Readonly<
    Pick<
      GPURasterEmbeddingHeadFitProps,
      'pixelRows' | 'targets' | 'initialWeights' | 'adamParameters' | 'maximumIterations' | 'output'
    >
  >;
type HeadSnapshot =
  | {mode: 'inference'; props: EmbeddingHeadInferenceSnapshot}
  | {mode: 'fit'; props: EmbeddingHeadFitSnapshot};

/**
 * Predicts per-pixel semantic classes or continuous raster bands with a linear head or an MLP
 * with up to two ReLU layers. Fit mode runs full-batch Adam on sparse labelled pixel rows.
 *
 * Linear classifiers accept features, weights and biases with magnitude at most 2^56.
 * Out-of-range features invalidate those pixels. Out-of-range coefficients clear the certificate.
 * All modes require forward values and the derivatives used by Adam to stay in the float32 range.
 *
 * Compile-time: mode, raster grid, head shape, view layouts, label count and iteration budget.
 * Per-frame: all view contents, including weights, embeddings, labels, validity and optimizer
 * controls. All work stays in the graph and all published views belong to the caller.
 */
export class GPURasterEmbeddingHead implements GPUCommandNodeProducer {
  readonly id: string;
  readonly grid: Readonly<GPURasterMetadata>;
  /** A borrowed raster with the original grid, available in inference mode. */
  readonly raster?: GPURaster;
  readonly layout: GPUDenseNetworkLayout;
  readonly estimatedCommandNodeCount: number;
  private readonly snapshot: HeadSnapshot;
  private readonly plan: RasterEmbeddingHeadPlan;
  private readonly pixelCount: number;
  private readonly largestScratchWords: number;
  private readonly maximumGatedWorkgroupCount: number;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(input: GPURasterEmbeddingHeadProps) {
    const {
      mode,
      grid,
      vectors,
      validity,
      model,
      output,
      id = RASTER_EMBEDDING_HEAD_ID
    } = captureConstructionFields(input, [
      'mode',
      'grid',
      'vectors',
      'validity',
      'model',
      'output',
      'id'
    ]);
    this.id = id;
    validateRequirement(
      id,
      mode === 'inference' || mode === 'fit',
      'mode must be inference or fit'
    );
    validateRequirement(id, Boolean(grid), 'grid must supply dimensions and affine');
    const gridFields = captureConstructionFields(grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine),
      'grid.affine must contain six finite coefficients'
    );
    validateRequirement(
      id,
      gridFields.levelZeroOrigin === undefined || Array.isArray(gridFields.levelZeroOrigin),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    this.grid = snapshotRasterGrid(gridFields);
    this.pixelCount = validateRasterGrid(id, this.grid);
    validateMaximumCount(
      id,
      'grid pixel count',
      this.pixelCount,
      MAXIMUM_RASTER_EMBEDDING_HEAD_PIXEL_COUNT
    );
    const [columnX, rowX, , columnY, rowY] = this.grid.affine;
    const determinant = columnX * rowY - rowX * columnY;
    validateRequirement(
      id,
      Number.isFinite(determinant) && determinant !== 0,
      'grid.affine must be invertible'
    );
    validateRequirement(
      id,
      this.grid.pixelInterpretation === 'area' || this.grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    validateRequirement(
      id,
      this.grid.level === undefined ||
        (Number.isSafeInteger(this.grid.level) && this.grid.level >= 0),
      'grid.level must be a non-negative integer'
    );
    validateRequirement(
      id,
      this.grid.levelZeroOrigin === undefined ||
        (this.grid.levelZeroOrigin.length === 2 &&
          this.grid.levelZeroOrigin.every(Number.isFinite)),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    const {pixelCount} = this;
    const plan = planRasterEmbeddingHead(id, model);
    const {kind, layout} = plan;
    this.plan = plan;
    this.layout = layout;
    const inputs: Record<string, GraphDataView | undefined> = {vectors, validity};
    const outputs: Record<string, GraphDataView> = {};
    validateFittingView(id, 'vectors', vectors, 'float32', pixelCount * layout.inputWidth);
    if (validity !== undefined) validateFittingView(id, 'validity', validity, 'uint32', pixelCount);
    const status = output?.status;
    validateRequirement(
      id,
      status !== null && typeof status === 'object',
      'output.status must supply the declared uint32 scalars'
    );

    if (mode === 'inference') {
      const {weights, fitComplete} = captureConstructionFields(
        input as GPURasterEmbeddingHeadInferenceProps,
        ['weights', 'fitComplete']
      );
      const inferenceOutput = output as GPURasterEmbeddingHeadInferenceOutput;
      const {validity: validityOutput} = captureConstructionFields(inferenceOutput, ['validity']);
      const {complete: completeOutput} = captureWritableStatusFields(id, status, ['complete']);
      const bandName = kind === 'classification' ? 'probabilities' : 'values';
      const sourceBands =
        kind === 'classification'
          ? (inferenceOutput as GPURasterEmbeddingHeadClassificationOutput).probabilities
          : (inferenceOutput as GPURasterEmbeddingHeadRegressionOutput).values;
      const labels =
        kind === 'classification'
          ? (inferenceOutput as GPURasterEmbeddingHeadClassificationOutput).labels
          : undefined;
      const bands: readonly FloatView[] | undefined = Array.isArray(sourceBands)
        ? Object.freeze(Array.from(sourceBands))
        : undefined;
      validateRequirement(
        id,
        bands !== undefined && bands.length === layout.outputWidth,
        `output.${bandName} must contain ${layout.outputWidth} band views`
      );
      validateFittingView(id, 'weights', weights, 'float32', layout.parameterCount);
      if (fitComplete !== undefined)
        validateFittingView(id, 'fitComplete', fitComplete, 'uint32', 1);
      validateFittingView(id, 'output.validity', validityOutput, 'uint32', pixelCount);
      validateFittingView(id, 'output.status.complete', completeOutput, 'uint32', 1);
      if (kind === 'classification') {
        validateRequirement(id, labels !== undefined, 'output.labels must be a uint32 view');
        validateFittingView(id, 'output.labels', labels, 'uint32', pixelCount);
        outputs['output.labels'] = labels;
      }
      const bandOutputs: Record<string, FloatView> = {};
      const rasterBands: GPURasterBand[] = bands.map((values, index): GPURasterBand<'float32'> => {
        const name = `output.${bandName}[${index}]`;
        validateFittingView(id, name, values, 'float32', pixelCount);
        bandOutputs[name] = values;
        return Object.freeze({
          id: kind === 'classification' ? `probability-${index}` : `regression-${index}`,
          format: 'float32',
          storage: Object.freeze({kind: 'buffer', values}),
          validity: validityOutput
        });
      });
      if (labels) {
        rasterBands.push(
          Object.freeze({
            id: 'labels',
            format: 'uint32',
            storage: Object.freeze({kind: 'buffer', values: labels}),
            validity: validityOutput
          })
        );
      }
      Object.assign(inputs, {weights, fitComplete});
      Object.assign(outputs, bandOutputs, {
        'output.validity': validityOutput,
        'output.status.complete': completeOutput
      });
      // Publication reads the shared validity and model certificate in other dispatches.
      validateGraphOutputsDisjointFromInputs(id, bandOutputs, {'output.validity': validityOutput});
      validateGraphOutputsDisjointFromInputs(
        id,
        {'output.validity': validityOutput, 'output.labels': labels},
        {
          'output.status.complete': completeOutput
        }
      );
      this.raster = new GPURaster({
        id: `${id}-raster`,
        metadata: this.grid,
        bands: Object.freeze(rasterBands)
      });
      this.snapshot = {
        mode,
        props: {
          vectors,
          validity,
          weights,
          fitComplete,
          validityOutput,
          completeOutput,
          labels,
          bands
        }
      };
    } else {
      const {pixelRows, targets, initialWeights, adamParameters, maximumIterations} =
        captureConstructionFields(input as GPURasterEmbeddingHeadFitProps, [
          'pixelRows',
          'targets',
          'initialWeights',
          'adamParameters',
          'maximumIterations'
        ]);
      const {weights, lossHistory} = captureConstructionFields(
        output as GPURasterEmbeddingHeadFitOutput,
        ['weights', 'lossHistory']
      );
      const fitStatus = captureWritableStatusFields(
        id,
        status as FitOutputStatus,
        FIT_STATUS_FIELDS
      );
      validateCapacity(
        id,
        'maximumIterations',
        maximumIterations,
        0,
        MAXIMUM_RASTER_EMBEDDING_HEAD_ITERATIONS
      );
      const rowCount = pixelRows?.length ?? 0;
      validateCapacity(
        id,
        'pixelRows.length',
        rowCount,
        1,
        MAXIMUM_RASTER_EMBEDDING_HEAD_LABEL_COUNT
      );
      validateFittingView(id, 'pixelRows', pixelRows, 'uint32', rowCount);
      validateFittingView(
        id,
        'targets',
        targets,
        kind === 'classification' ? 'uint32' : 'float32',
        kind === 'classification' ? rowCount : rowCount * layout.outputWidth
      );
      validateFittingView(id, 'initialWeights', initialWeights, 'float32', layout.parameterCount);
      validateFittingView(
        id,
        'adamParameters',
        adamParameters,
        'float32',
        GPU_ADAM_STEP_PARAMETER_LENGTH
      );
      validateFittingView(id, 'output.weights', weights, 'float32', layout.parameterCount);
      validateFittingView(id, 'output.lossHistory', lossHistory, 'float32', maximumIterations + 1);
      for (const name of FIT_STATUS_FIELDS) {
        const view = fitStatus[name];
        validateFittingView(id, `output.status.${name}`, view, 'uint32', 1);
        outputs[`output.status.${name}`] = view;
      }
      validateGraphOutputsDisjointFromInputs(
        id,
        {'output.weights': weights},
        {
          'output.status.iterationCount': fitStatus.iterationCount
        }
      );
      Object.assign(inputs, {pixelRows, targets, initialWeights, adamParameters});
      Object.assign(outputs, {'output.weights': weights, 'output.lossHistory': lossHistory});
      this.snapshot = {
        mode,
        props: {
          vectors,
          validity,
          pixelRows,
          targets,
          initialWeights,
          adamParameters,
          maximumIterations,
          output: {weights, lossHistory, status: fitStatus}
        }
      };
    }
    validateDisjointWritableViews(id, outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    this.views = {...inputs, ...outputs};
    const budget =
      this.snapshot.mode === 'inference'
        ? getEmbeddingHeadInferenceBudget(id, plan, pixelCount)
        : getEmbeddingHeadFitBudget(
            id,
            plan,
            this.snapshot.props.pixelRows.length,
            this.snapshot.props.maximumIterations
          );
    this.largestScratchWords = budget.largestScratchWords;
    this.maximumGatedWorkgroupCount = budget.maximumGatedWorkgroupCount;
    this.estimatedCommandNodeCount = budget.estimatedCommandNodeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, pixelCount, plan, snapshot} = this;
    validateGraphChunkBindingRanges(graph, id, this.views);
    const {limits} = graph.device;
    for (const [name, view] of Object.entries(this.views)) {
      if (view)
        validateMaximumCount(
          id,
          `${name} buffer byteLength`,
          view.buffer.byteLength,
          limits.maxBufferSize
        );
    }
    const fitting = snapshot.mode === 'fit';
    const largestScratchBytes = this.largestScratchWords * 4;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'embedding head scratch',
      largestScratchBytes,
      'reduce the raster tile, label count or layer width'
    );
    validateMaximumCount(
      id,
      'scratch buffer byteLength',
      largestScratchBytes,
      limits.maxBufferSize
    );
    validateCapacity(
      id,
      'maxComputeWorkgroupSizeX',
      limits.maxComputeWorkgroupSizeX,
      256,
      0xffffffff
    );
    validateCapacity(
      id,
      'maxComputeInvocationsPerWorkgroup',
      limits.maxComputeInvocationsPerWorkgroup,
      256,
      0xffffffff
    );
    validateCapacity(
      id,
      'maxStorageBuffersPerShaderStage',
      limits.maxStorageBuffersPerShaderStage,
      fitting ? 8 : plan.kind === 'classification' ? 7 : 5,
      0xffffffff
    );
    validateCapacity(
      id,
      'maxComputeWorkgroupSizeY',
      limits.maxComputeWorkgroupSizeY,
      16,
      0xffffffff
    );
    // Fit also uses the published reduction's three 256-word workgroup arrays.
    validateCapacity(
      id,
      'maxComputeWorkgroupStorageSize',
      limits.maxComputeWorkgroupStorageSize,
      fitting ? 3072 : 2048,
      0xffffffff
    );
    if (fitting) {
      validateMaximumCount(
        id,
        'fit gated workgroup count',
        this.maximumGatedWorkgroupCount,
        limits.maxComputeWorkgroupsPerDimension
      );
    }
    return snapshot.mode === 'inference'
      ? getEmbeddingHeadInferenceNodes(graph, id, plan, pixelCount, snapshot.props)
      : getEmbeddingHeadFitNodes(graph, id, plan, pixelCount, snapshot.props);
  }
}
