// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUDatumKey,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import type {GPUTemporalContext} from '../../analysis-core/contracts/temporal-context';
import {GPU_ADAM_STEP_PARAMETER_LENGTH} from '../../analysis-core/kernels/adam-step-parameters';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPU_FITTING_MAXIMUM_BINDING_BYTES,
  GPU_FITTING_MAXIMUM_WORK,
  validateFittingView
} from '../../analysis-core/kernels/fitting-utils';
import {GPU_FITTING_MINIBATCH_ORDER_SORT_NODE_ALLOWANCE} from '../../analysis-core/kernels/gpu-fitting-minibatch-order';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {snapshotRasterBand, validateRasterBand} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {getRasterNeuralFieldDecodeNodes, getRasterNeuralFieldFitNodes} from './neural-field-nodes';
import {
  needsNeuralFieldBandConversion,
  NEURAL_FIELD_GRID_PARAMETER_LENGTH,
  NEURAL_FIELD_MAXIMUM_BATCH_SIZE,
  NEURAL_FIELD_MAXIMUM_ITERATIONS,
  packNeuralFieldSphereGrid,
  RASTER_NEURAL_FIELD_ID,
  planRasterNeuralField,
  validateNeuralFieldGrid,
  type GPURasterNeuralFieldCoordinateFrame,
  type GPURasterNeuralFieldLayout,
  type GPURasterNeuralFieldModel
} from './neural-field-parameters';
import {
  snapshotNeuralFieldFrames,
  snapshotNeuralFieldTemporalContext,
  validateNeuralFieldTimeView,
  type GPURasterNeuralFieldFrames
} from './neural-field-time-parameters';

type FloatView = GraphDataView<'float32'>;
type WordView = GraphDataView<'uint32'>;
type TimeView = GraphDataView<'uint32x2'>;

const DECODE_STATUS_KEYS = ['complete', 'approximation'] as const;
const FIT_STATUS_KEYS = [
  ...DECODE_STATUS_KEYS,
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount'
] as const;
/** Allows compaction with a hierarchical scan over up to 2^20 cells. */
const COMPACTION_NODE_ALLOWANCE = 32;
/** Published radius-zero raster neighborhood uses an 8 by 8 workgroup. */
const BAND_CONVERSION_WORKGROUP_SIDE = 8;
/** Limits conservative logical transient allocation of the complete unrolled graph. */
const MAXIMUM_LOGICAL_SCRATCH_BYTES = 512 * 1024 * 1024;
/** GPUDenseNetwork's per-evaluation scratch ceiling before lifetime reuse. */
const MAXIMUM_DENSE_DECODE_SCRATCH_BYTES = 256 * 1024 * 1024;

export type GPURasterNeuralFieldDecodeOutput = {
  /** Packed row-major cells, with band as the fastest-changing index. NaN when incomplete. */
  values: FloatView;
  status: Required<GPUCompletenessStatusPort & GPUApproximationStatusPort>;
};

export type GPURasterNeuralFieldFitOutput = {
  /** Flat float32 model weights and biases. Publishable when status.complete is one. */
  weights: FloatView;
  /** maximumIterations + 1 float32s. Unwritten history slots are reset to NaN on every fit. */
  lossHistory: FloatView;
  /** Required for aligned frames. Two Int64 rows storing the first and last observation times. */
  timeNormalization?: TimeView;
  /**
   * complete certifies finite loss and model at the accepted iterate. invalidCount is one for
   * an unusable fit, including a malformed observation time axis, and zero otherwise.
   * NoData observations are intentional exclusions.
   */
  status: Required<
    GPUIterationStatusPort &
      GPUInvalidStatusPort &
      GPUCompletenessStatusPort &
      GPUApproximationStatusPort
  >;
};

export type GPURasterNeuralFieldOutput =
  | GPURasterNeuralFieldFitOutput
  | GPURasterNeuralFieldDecodeOutput;

type NeuralFieldCommonProps = {
  id?: string;
  grid: GPURasterMetadata;
  spatialContext?: GPUSpatialContext;
  model: GPURasterNeuralFieldModel;
  /** Six floats from the grid packer for the model's coordinate frame. */
  gridParameters: FloatView;
  /** Dense controls from initializeGPURasterNeuralField. Keep the same controls when decoding. */
  denseControls: FloatView;
  /** Fourier basis from initializeGPURasterNeuralField. Omit for SIREN. */
  frequencies?: FloatView;
};

export type GPURasterNeuralFieldFitProps = NeuralFieldCommonProps & {
  mode: 'fit';
  /** Source bands in model order. Joint validity includes finite calibrated values in every band. */
  bands: readonly GPURasterBufferBand<'float32'>[];
  frames?: never;
  /** Seeded initializer, copied into output.weights on every replay. */
  initialWeights: FloatView;
  /** Three uint32s [seedLow, seedHigh, epoch], from initializeGPURasterNeuralField. */
  minibatchParameters: WordView;
  /** Use getGPUAdamStepParameterValues. Plateau tolerance applies to full batches. */
  adamParameters: FloatView;
  batchSize: number;
  maximumIterations: number;
  output: GPURasterNeuralFieldFitOutput;
};

export type GPURasterNeuralFieldTemporalFitProps = Omit<
  GPURasterNeuralFieldFitProps,
  'bands' | 'frames' | 'output'
> & {
  bands?: never;
  frames: GPURasterNeuralFieldFrames;
  output: GPURasterNeuralFieldFitOutput & {timeNormalization: TimeView};
};

export type GPURasterNeuralFieldDecodeProps = NeuralFieldCommonProps & {
  mode: 'decode';
  weights: FloatView;
  /** Optional input certificate, for example fit's output.status.complete. Zero suppresses values. */
  fitComplete?: WordView;
  /** Required for aligned frames. One Int64 time row in the fitted temporal context. */
  queryTime?: TimeView;
  /** Required for aligned frames. Use the view from the fitted descriptor. */
  timeNormalization?: TimeView;
  /** Required for aligned frames. Use the fitted context for the query and normalization. */
  temporalContext?: GPUTemporalContext;
  output: GPURasterNeuralFieldDecodeOutput;
};

export type GPURasterNeuralFieldProps =
  | GPURasterNeuralFieldFitProps
  | GPURasterNeuralFieldTemporalFitProps
  | GPURasterNeuralFieldDecodeProps;

/** Host descriptor retaining caller-owned GPU views and the model frame for decode or storage. */
export type GPURasterNeuralFieldFittedModel = Readonly<
  Pick<
    GPURasterNeuralFieldDecodeProps,
    'weights' | 'denseControls' | 'frequencies' | 'timeNormalization' | 'temporalContext'
  > & {
    model: GPURasterNeuralFieldModel & {
      readonly coordinateFrame: GPURasterNeuralFieldCoordinateFrame;
    };
    fitComplete: WordView;
    /** Planar fits include the training grid. Persist it as the planar decode packer's reference. */
    trainingGrid?: Readonly<GPURasterMetadata>;
  }
>;

export type GPURasterNeuralFieldCompression = Readonly<{
  cellCount: number;
  sourceValueCount: number;
  parameterCount: number;
  storedParameterCount: number;
  /** Float32 source samples divided by float32 weights, biases and fixed Fourier coefficients. */
  ratio: number;
}>;

type NeuralFieldPlan = ReturnType<typeof planRasterNeuralField>;
export type NeuralFieldFitSnapshot = Omit<GPURasterNeuralFieldFitProps, 'frames'> & {
  frames?: GPURasterNeuralFieldFrames;
};
type NeuralFieldShape = Readonly<{
  plan: NeuralFieldPlan;
  cellCount: number;
}>;

/**
 * Fits a small coordinate network on jointly valid raster cells or decodes a fitted
 * network at the centers of a caller's grid. SIREN also supports the WGS84 unit sphere.
 * Aligned frames append time in units of the fitted interval to either spatial frame.
 * Approximation is one for both modes. A valid budget exit retains the latest model and
 * sets iterationLimitReached. Decode may extrapolate outside the training extent.
 *
 * Compile-time: mode, model (including coordinate frame), spatial context, grid and band
 * metadata, temporal context, batch size, iteration budget and port layouts. Per-frame: all
 * buffer contents, including the grid transform, input values, validity, model data, times,
 * minibatch seed and optimizer controls.
 * Each fit starts from initialWeights with zero moments and a fresh loss history.
 */
export class GPURasterNeuralField implements GPUCommandNodeProducer {
  readonly id: string;
  readonly layout: GPURasterNeuralFieldLayout;
  readonly estimatedCommandNodeCount: number;
  readonly compression?: GPURasterNeuralFieldCompression;
  /** Available on fit instances. Persist the model, training grid or temporal context when supplied,
   * and bytes of the descriptor's GPU views. */
  readonly fittedModel?: GPURasterNeuralFieldFittedModel;
  private readonly props: Readonly<NeuralFieldFitSnapshot | GPURasterNeuralFieldDecodeProps>;
  private readonly shape: NeuralFieldShape;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly largestScratchWords: number;

  constructor(input: GPURasterNeuralFieldProps) {
    const common = captureConstructionFields(input, [
      'id',
      'mode',
      'grid',
      'model',
      'spatialContext',
      'gridParameters',
      'denseControls',
      'frequencies'
    ]);
    const id = common.id ?? RASTER_NEURAL_FIELD_ID;
    this.id = id;
    validateRequirement(
      id,
      common.mode === 'fit' || common.mode === 'decode',
      'mode must be fit or decode'
    );
    const plan = planRasterNeuralField(id, common.model, true);
    const {layout, bandCount, layers, denseLayout, coordinateFrame, temporal} = plan;
    const unitSphere = coordinateFrame === 'unit-sphere';
    const spatialContext = unitSphere
      ? resolveGPUSpatialContext(
          id,
          common.spatialContext ?? GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
          GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT
        )
      : resolveGPUSpatialContext(id, common.spatialContext, {
          coordinateSpaces: ['planar'],
          metrics: ['native', 'none']
        });
    validateRequirement(id, Boolean(common.grid), 'grid must supply dimensions and an affine');
    const capturedGrid = captureConstructionFields(common.grid, [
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
      Array.isArray(capturedGrid.affine),
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(capturedGrid);
    const cellCount = validateNeuralFieldGrid(id, grid);
    if (unitSphere) {
      validateRequirement(
        id,
        spatialContext.datum === undefined || getGPUDatumKey(spatialContext.datum) === 'EPSG:4326',
        'spatialContext.datum must identify WGS84 for a unit-sphere coordinateFrame'
      );
      packNeuralFieldSphereGrid(id, grid);
    }
    this.layout = layout;
    this.shape = {cellCount, plan};
    const shared = {
      id,
      grid,
      spatialContext,
      model: plan.model,
      gridParameters: common.gridParameters,
      denseControls: common.denseControls,
      frequencies: common.frequencies
    };
    const inputs: Record<string, GraphDataView | undefined> = {
      gridParameters: shared.gridParameters,
      denseControls: shared.denseControls,
      frequencies: shared.frequencies
    };
    validateFittingView(
      id,
      'gridParameters',
      shared.gridParameters,
      'float32',
      NEURAL_FIELD_GRID_PARAMETER_LENGTH
    );
    validateFittingView(id, 'denseControls', shared.denseControls, 'float32', layout.controlCount);
    validateRequirement(
      id,
      Boolean(shared.frequencies) === Boolean(layout.frequencyValueCount),
      'frequencies is required for fourier and must be omitted for siren'
    );
    if (shared.frequencies)
      validateFittingView(
        id,
        'frequencies',
        shared.frequencies,
        'float32',
        layout.frequencyValueCount
      );
    const outputs: Record<string, GraphDataView> = {};
    const multiplyAccumulatesPerRow = denseLayout.layers.reduce(
      (total, layer) => total + layer.inputWidth * layer.width,
      0
    );
    let rowCount: number;
    let rounds = 1;
    let evaluations = 1;
    let largestScratchWords = 2 * cellCount;
    let preparatoryScratchWords = 0;

    if (common.mode === 'fit') {
      const fitInput = input as GPURasterNeuralFieldFitProps | GPURasterNeuralFieldTemporalFitProps;
      const fit = captureConstructionFields(fitInput, [
        'bands',
        'frames',
        'initialWeights',
        'minibatchParameters',
        'adamParameters',
        'batchSize',
        'maximumIterations',
        'output'
      ]);
      const {batchSize, maximumIterations} = fit;
      const frames = temporal
        ? snapshotNeuralFieldFrames(id, fit.frames, cellCount, bandCount)
        : undefined;
      validateRequirement(
        id,
        temporal ? fit.bands === undefined : fit.frames === undefined,
        temporal
          ? 'bands must be omitted for model.temporalLayout aligned-frames'
          : 'frames must be omitted unless model.temporalLayout is aligned-frames'
      );
      const observationCount = frames ? cellCount * frames.observationTimes.length : cellCount;
      if (frames) {
        inputs['frames.values'] = frames.values;
        inputs['frames.mask'] = frames.mask;
        inputs['frames.observationTimes'] = frames.observationTimes;
        largestScratchWords = 2 * observationCount;
      }
      validateCapacity(
        id,
        'batchSize',
        batchSize,
        1,
        Math.min(observationCount, NEURAL_FIELD_MAXIMUM_BATCH_SIZE)
      );
      validateCapacity(
        id,
        'maximumIterations',
        maximumIterations,
        1,
        NEURAL_FIELD_MAXIMUM_ITERATIONS
      );
      validateRequirement(
        id,
        temporal || (Array.isArray(fit.bands) && fit.bands.length === bandCount),
        `bands must contain ${bandCount} raster bands`
      );
      const bands = Array.from(fit.bands ?? [], (band, index) => {
        const name = `bands[${index}]`;
        validateRequirement(id, Boolean(band?.storage), `${name} must be a float32 buffer band`);
        const captured = snapshotRasterBand(band);
        validateRequirement(
          id,
          captured.format === 'float32' && captured.storage.kind === 'buffer',
          `${name} must be a float32 buffer band`
        );
        validateRasterBand(captured, grid, `${id} ${name}`);
        validateFittingView(
          id,
          `${name}.storage.values`,
          captured.storage.values,
          'float32',
          cellCount
        );
        if (captured.validity)
          validateFittingView(id, `${name}.validity`, captured.validity, 'uint32', cellCount);
        if (captured.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, captured.scale);
        if (captured.offset !== undefined)
          validateFiniteNumber(id, `${name}.offset`, captured.offset);
        if (captured.noDataValue !== undefined && !Number.isNaN(captured.noDataValue)) {
          validateFiniteNumber(id, `${name}.noDataValue`, captured.noDataValue);
        }
        inputs[`${name}.storage.values`] = captured.storage.values;
        inputs[`${name}.validity`] = captured.validity;
        return Object.freeze({...captured, format: captured.format, storage: captured.storage});
      });
      validateFittingView(
        id,
        'initialWeights',
        fit.initialWeights,
        'float32',
        layout.parameterCount
      );
      validateFittingView(id, 'minibatchParameters', fit.minibatchParameters, 'uint32', 3);
      validateFittingView(
        id,
        'adamParameters',
        fit.adamParameters,
        'float32',
        GPU_ADAM_STEP_PARAMETER_LENGTH
      );
      inputs['initialWeights'] = fit.initialWeights;
      inputs['minibatchParameters'] = fit.minibatchParameters;
      inputs['adamParameters'] = fit.adamParameters;

      validateRequirement(
        id,
        Boolean(fit.output),
        'output must supply weights, lossHistory and status'
      );
      const portFields = captureConstructionFields(fit.output, [
        'weights',
        'lossHistory',
        'timeNormalization',
        'status'
      ]);
      validateStatusKeys(id, portFields.status, FIT_STATUS_KEYS);
      const output = Object.freeze({
        ...portFields,
        status: captureWritableStatusFields(id, portFields.status, FIT_STATUS_KEYS)
      });
      validateFittingView(id, 'output.weights', output.weights, 'float32', layout.parameterCount);
      validateFittingView(
        id,
        'output.lossHistory',
        output.lossHistory,
        'float32',
        maximumIterations + 1
      );
      outputs['output.weights'] = output.weights;
      outputs['output.lossHistory'] = output.lossHistory;
      if (frames) {
        validateNeuralFieldTimeView(id, 'output.timeNormalization', output.timeNormalization, 2);
        outputs['output.timeNormalization'] = output.timeNormalization;
      } else {
        validateRequirement(
          id,
          output.timeNormalization === undefined,
          'output.timeNormalization must be omitted unless model.temporalLayout is aligned-frames'
        );
      }
      for (const key of FIT_STATUS_KEYS) outputs[`output.status.${key}`] = output.status[key];
      this.props = Object.freeze({
        ...shared,
        ...fit,
        mode: 'fit',
        bands: Object.freeze(bands),
        frames,
        output
      });
      this.fittedModel = Object.freeze({
        model: Object.freeze({...plan.model, coordinateFrame}),
        weights: output.weights,
        fitComplete: output.status.complete,
        denseControls: shared.denseControls,
        frequencies: shared.frequencies,
        ...(unitSphere ? {} : {trainingGrid: grid}),
        ...(frames
          ? {timeNormalization: output.timeNormalization, temporalContext: frames.temporalContext}
          : {})
      });
      this.compression = Object.freeze({
        cellCount,
        sourceValueCount: observationCount * bandCount,
        parameterCount: layout.parameterCount,
        storedParameterCount: layout.storedParameterCount,
        ratio: (observationCount * bandCount) / layout.storedParameterCount
      });
      rowCount = batchSize;
      rounds = maximumIterations + 1;
      // Forward for the masked residual, then forward and two matrix products for the adjoint.
      evaluations = 4;
      const gradientTileCount = Math.ceil(batchSize / 256);
      const roundNodeAllowance = 28 + bandCount + 14 * layers.length;
      const dispatchBankWords = 3 * (roundNodeAllowance + 1) * Math.ceil(rounds / 2);
      largestScratchWords = Math.max(
        largestScratchWords,
        gradientTileCount * layout.parameterCount,
        dispatchBankWords
      );
      preparatoryScratchWords =
        observationCount * (12 + 2 * bandCount) +
        5 * layout.parameterCount +
        2 * dispatchBankWords +
        (frames ? frames.observationTimes.length + 1 : 0);
      this.estimatedCommandNodeCount =
        32 +
        3 * bandCount +
        GPU_FITTING_MINIBATCH_ORDER_SORT_NODE_ALLOWANCE +
        COMPACTION_NODE_ALLOWANCE +
        rounds * roundNodeAllowance +
        (temporal ? 2 : 0);
    } else {
      const decode = captureConstructionFields(input as GPURasterNeuralFieldDecodeProps, [
        'weights',
        'fitComplete',
        'queryTime',
        'timeNormalization',
        'temporalContext',
        'output'
      ]);
      let temporalContext: GPUTemporalContext | undefined;
      if (temporal) {
        validateNeuralFieldTimeView(id, 'queryTime', decode.queryTime, 1);
        validateNeuralFieldTimeView(id, 'timeNormalization', decode.timeNormalization, 2);
        temporalContext = snapshotNeuralFieldTemporalContext(
          id,
          'temporalContext',
          decode.temporalContext
        );
        inputs['queryTime'] = decode.queryTime;
        inputs['timeNormalization'] = decode.timeNormalization;
      } else {
        validateRequirement(
          id,
          decode.queryTime === undefined &&
            decode.timeNormalization === undefined &&
            decode.temporalContext === undefined,
          'queryTime, timeNormalization and temporalContext must be omitted unless model.temporalLayout is aligned-frames'
        );
      }
      validateFittingView(id, 'weights', decode.weights, 'float32', layout.parameterCount);
      if (decode.fitComplete)
        validateFittingView(id, 'fitComplete', decode.fitComplete, 'uint32', 1);
      inputs['weights'] = decode.weights;
      inputs['fitComplete'] = decode.fitComplete;
      validateRequirement(id, Boolean(decode.output), 'output must supply values and status');
      const portFields = captureConstructionFields(decode.output, ['values', 'status']);
      validateStatusKeys(id, portFields.status, DECODE_STATUS_KEYS);
      const output = Object.freeze({
        ...portFields,
        status: captureWritableStatusFields(id, portFields.status, DECODE_STATUS_KEYS)
      });
      validateFittingView(id, 'output.values', output.values, 'float32', cellCount * bandCount);
      outputs['output.values'] = output.values;
      for (const key of DECODE_STATUS_KEYS) outputs[`output.status.${key}`] = output.status[key];
      this.props = Object.freeze({...shared, ...decode, mode: 'decode', temporalContext, output});
      if (temporal) preparatoryScratchWords = 2;
      rowCount = cellCount;
      this.estimatedCommandNodeCount =
        10 + 2 * layers.length + Number(unitSphere) + 2 * Number(temporal);
    }
    for (const [name, view] of Object.entries(outputs)) {
      if (name.startsWith('output.status.')) validateFittingView(id, name, view, 'uint32', 1);
    }
    validateDisjointWritableViews(id, outputs);
    const writableBuffers = new Set<unknown>();
    for (const [name, view] of Object.entries(outputs)) {
      const buffer = getGraphViewBufferIdentity(view);
      validateRequirement(
        id,
        !writableBuffers.has(buffer),
        `${name} must use a distinct writable buffer`
      );
      writableBuffers.add(buffer);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    this.views = {...inputs, ...outputs};
    const activationWidths = layers.reduce((sum, layer) => sum + layer.width, 0);
    if (common.mode === 'decode') {
      // One product buffer per layer, plus activations of all but the final layer.
      validateMaximumCount(
        id,
        'dense decode scratch byteLength',
        4 * cellCount * (2 * activationWidths - bandCount),
        MAXIMUM_DENSE_DECODE_SCRATCH_BYTES
      );
    }
    const maximumWidth = Math.max(layout.featureCount, ...layers.map(layer => layer.width));
    this.largestScratchWords = Math.max(
      largestScratchWords,
      rowCount * (temporal ? Math.max(maximumWidth, plan.coordinateWidth) : maximumWidth)
    );
    validateMaximumCount(
      id,
      'scratch binding byteLength',
      4 * this.largestScratchWords,
      GPU_FITTING_MAXIMUM_BINDING_BYTES
    );
    const auxiliaryPerRow =
      8 + 2 * layout.featureCount + 8 * bandCount + (temporal ? plan.coordinateWidth : 0);
    // The tree over gradient tiles allocates fewer than twice the number of leaf terms.
    const gradientScratch =
      evaluations === 4 ? (2 * Math.ceil(rowCount / 256) + 3) * layout.parameterCount : 0;
    const scratchWords =
      preparatoryScratchWords +
      rounds *
        (rowCount * (auxiliaryPerRow + (evaluations === 4 ? 12 : 2) * activationWidths) +
          gradientScratch +
          256);
    validateMaximumCount(
      id,
      'logical scratch byteLength',
      4 * scratchWords,
      MAXIMUM_LOGICAL_SCRATCH_BYTES
    );
    validateMaximumCount(
      id,
      'multiplyAccumulateCount',
      rowCount *
        rounds *
        (evaluations * multiplyAccumulatesPerRow + (temporal ? 6 : 4) * plan.frequencyCount),
      GPU_FITTING_MAXIMUM_WORK
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, shape} = this;
    validateGraphChunkBindingRanges(graph, id, this.views);
    const {limits} = graph.device;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'neural field scratch',
      4 * this.largestScratchWords,
      'reduce grid, model or batch size'
    );
    validateMaximumCount(
      id,
      'scratch buffer byteLength',
      4 * this.largestScratchWords,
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
      'maxComputeWorkgroupSizeY',
      limits.maxComputeWorkgroupSizeY,
      16,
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
      'maxComputeWorkgroupStorageSize',
      limits.maxComputeWorkgroupStorageSize,
      2048,
      0xffffffff
    );
    validateCapacity(
      id,
      'maxStorageBuffersPerShaderStage',
      limits.maxStorageBuffersPerShaderStage,
      props.mode === 'fit' ? 8 : 5,
      0xffffffff
    );
    if (props.mode === 'fit') {
      // Single-dispatch training passes are gated with their exact one-dimensional workgroup count.
      validateCapacity(
        id,
        'maxComputeWorkgroupsPerDimension',
        limits.maxComputeWorkgroupsPerDimension,
        65535,
        0xffffffff
      );
      if (props.bands.some(needsNeuralFieldBandConversion)) {
        for (const axis of ['width', 'height'] as const) {
          validateMaximumCount(
            id,
            `grid.${axis} raster band conversion workgroups`,
            Math.ceil(props.grid[axis] / BAND_CONVERSION_WORKGROUP_SIDE),
            limits.maxComputeWorkgroupsPerDimension
          );
        }
      }
      return getRasterNeuralFieldFitNodes(graph, id, props, shape.plan, shape.cellCount);
    }
    return getRasterNeuralFieldDecodeNodes(graph, id, props, shape.plan, shape.cellCount);
  }
}

function validateStatusKeys(id: string, status: object, allowed: readonly string[]): void {
  // Preserve the public record's enumerable-key check. The shared capture checks destinations
  // declared on non-enumerable or inherited properties and detects writes during capture.
  validateRequirement(id, Boolean(status), `output.status must supply ${allowed.join(', ')}`);
  validateRequirement(
    id,
    Object.keys(status).every(key => allowed.includes(key)),
    `output.status supports only ${allowed.join(', ')}`
  );
}
