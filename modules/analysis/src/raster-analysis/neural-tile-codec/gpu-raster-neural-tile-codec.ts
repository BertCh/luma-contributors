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
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import {GPU_ADAM_STEP_PARAMETER_LENGTH} from '../../analysis-core/kernels/adam-step-parameters';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateFittingView} from '../../analysis-core/kernels/fitting-utils';
import {GPU_FITTING_MINIBATCH_ORDER_SORT_NODE_ALLOWANCE} from '../../analysis-core/kernels/gpu-fitting-minibatch-order';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPURasterNeuralFieldModel} from '../neural-field/index';
import {NEURAL_FIELD_MAXIMUM_BATCH_SIZE} from '../neural-field/neural-field-parameters';
import {snapshotRasterBand, validateRasterBand} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {
  GPURepresentationErrorReport,
  type GPURepresentationErrorReportOutput
} from '../representation-error/index';
import {REPRESENTATION_ERROR_PARTIAL_WORD_COUNT} from '../representation-error/representation-error-kernels';
import {REPRESENTATION_ERROR_WORKGROUP_SIZE} from '../representation-error/representation-error-parameters';
import {getNeuralCodecDecodeNodes, getNeuralCodecEncodeNodes} from './neural-tile-codec-nodes';
import {
  getNeuralCodecWindow,
  NEURAL_TILE_CODEC_ID,
  NEURAL_TILE_CODEC_MAXIMUM_ITERATIONS,
  NEURAL_TILE_CODEC_TIME_PARAMETER_LENGTH,
  planNeuralTileCodec,
  resizeNeuralCodecGrid,
  validateNeuralCodecFitWindows,
  type GPURasterNeuralTileCodecLayout,
  type NeuralTileCodecPlan
} from './neural-tile-codec-parameters';

type FloatView = GraphDataView<'float32'>;
type WordView = GraphDataView<'uint32'>;
type ViewMap = Record<string, GraphDataView | undefined>;
const DECODE_STATUS_FIELDS = ['complete', 'approximation'] as const;
const ENCODE_STATUS_FIELDS = [
  ...DECODE_STATUS_FIELDS,
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount'
] as const;
/** With the maximum layer widths, this keeps each decoded tile within dense scratch limits. */
const MAXIMUM_DECODE_WINDOW_CELL_COUNT = 2 ** 18;
/** Three hierarchical maxima for training validity, warm-start validity and parameter magnitude. */
const TILE_REDUCTION_NODE_ALLOWANCE = 24;
/** Permits both published reduction strategies for up to 262,144 decode cells per tile. */
const DECODE_REDUCTION_NODE_ALLOWANCE = 8;

type DecodeStatus = Required<GPUCompletenessStatusPort & GPUApproximationStatusPort>;
type EncodeStatus = DecodeStatus & Required<GPUIterationStatusPort & GPUInvalidStatusPort>;

export type GPURasterNeuralTileCodecEncodedSlice = {
  /** Row-major tiles. Each has a float32 magnitude header followed by four signed bytes per word. */
  models: WordView;
  /** One bit per input cell in row-major order, low bit first. Final padding bits are zero. */
  validity: WordView;
};

export type GPURasterNeuralTileCodecRaster = {
  /** Packed row-major float32 predictions; NaN when validity is zero. */
  values: FloatView;
  /** One uint32 per output cell. */
  validity: WordView;
};

export type GPURasterNeuralTileCodecEncodeOutput = {
  encoded: GPURasterNeuralTileCodecEncodedSlice;
  /** Quantized and halo-blended reconstruction on the original grid, in calibrated source units. */
  reconstruction: GPURasterNeuralTileCodecRaster;
  error: GPURepresentationErrorReportOutput;
  /**
   * iterationCount is the maximum updates performed by any tile. converged requires all nonempty
   * fits to have converged and at least one nonempty fit. iterationLimitReached marks any exhausted
   * usable tile. invalidCount counts unusable nonempty fits. complete requires no failed fit,
   * a full validity-preserving reconstruction, and a complete error report. approximation is one.
   */
  status: EncodeStatus;
};

export type GPURasterNeuralTileCodecDecodeOutput = GPURasterNeuralTileCodecRaster & {
  /** complete certifies the requested decode including classified NoData. approximation is one. */
  status: DecodeStatus;
};

export type GPURasterNeuralTileCodecOutput =
  | GPURasterNeuralTileCodecEncodeOutput
  | GPURasterNeuralTileCodecDecodeOutput;

type CodecCommonProps = {
  id?: string;
  /** Training footprint, with a finite invertible planar affine. */
  grid: GPURasterMetadata;
  spatialContext?: GPUSpatialContext;
  model: GPURasterNeuralFieldModel;
  tileSize: number;
  haloSize?: number;
  /** Keep the same dense controls and Fourier basis for encoding, warm starts and decoding. */
  denseControls: FloatView;
  frequencies?: FloatView;
};

export type GPURasterNeuralTileCodecEncodeProps = CodecCommonProps & {
  mode: 'encode';
  band: GPURasterBufferBand<'float32'>;
  initialWeights: FloatView;
  /** Three uint32 words from initializeGPURasterNeuralField. */
  minibatchParameters: WordView;
  /** Float32 words from getGPUAdamStepParameterValues. */
  adamParameters: FloatView;
  /** Clipped to the size of an edge tile's training window. Defaults to 4096. */
  batchSize?: number;
  maximumIterations: number;
  /** Omit for cold starts. The previous slice must use the same layout and shared model inputs. */
  warmStart?: {kind: 'neighbor'} | {kind: 'previous'; models: WordView};
  /** Float32 words from getGPURepresentationErrorReportParameterValues. */
  errorParameters: FloatView;
  output: GPURasterNeuralTileCodecEncodeOutput;
};

export type GPURasterNeuralTileCodecDecodeProps = CodecCommonProps & {
  mode: 'decode';
  /** When temporal is present, this is the earlier slice. */
  encoded: GPURasterNeuralTileCodecEncodedSlice;
  /** Output dimensions on the same footprint. Defaults to the source dimensions. */
  resolution?: Pick<GPURasterMetadata, 'width' | 'height'>;
  temporal?: {
    upper: GPURasterNeuralTileCodecEncodedSlice;
    /** Relative float32 ticks [lowerTime, upperTime, time]. */
    parameters: FloatView;
    temporalContext: GPUTemporalContext;
  };
  output: GPURasterNeuralTileCodecDecodeOutput;
};

export type GPURasterNeuralTileCodecProps =
  | GPURasterNeuralTileCodecEncodeProps
  | GPURasterNeuralTileCodecDecodeProps;

/**
 * Fits single-band planar coordinate networks on overlapping tiles, stores signed int8 parameters,
 * and decodes at a caller-selected resolution on the training footprint. Interpolation between
 * two time slices is linear on reconstructed values. Missing cells remain missing.
 *
 * Compile-time: grid, context, tile and model topology, mode, batch and iteration bounds, warm
 * start selection, resolution, and view layouts. Per-frame: values, validity, all model data,
 * optimizer and minibatch parameters, error settings and time parameters.
 */
export class GPURasterNeuralTileCodec implements GPUCommandNodeProducer {
  readonly id: string;
  readonly layout: GPURasterNeuralTileCodecLayout;
  readonly outputGrid: Readonly<GPURasterMetadata>;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPURasterNeuralTileCodecProps>;
  private readonly plan: NeuralTileCodecPlan;
  private readonly views: Readonly<ViewMap>;
  private readonly report?: GPURepresentationErrorReport;
  private readonly largestScratchByteLength: number;

  constructor(input: GPURasterNeuralTileCodecProps) {
    const common = captureConstructionFields(input, [
      'id',
      'mode',
      'grid',
      'spatialContext',
      'model',
      'tileSize',
      'haloSize',
      'denseControls',
      'frequencies'
    ]);
    const id = common.id ?? NEURAL_TILE_CODEC_ID;
    this.id = id;
    validateRequirement(
      id,
      common.mode === 'encode' || common.mode === 'decode',
      'mode must be encode or decode'
    );
    const spatialContext = resolveGPUSpatialContext(id, common.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native', 'none']
    });
    validateRequirement(id, Boolean(common.grid), 'grid must supply dimensions and an affine');
    const gridFields = captureConstructionFields(common.grid, [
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
      'grid.affine must contain six finite values'
    );
    const origin = gridFields.levelZeroOrigin;
    validateRequirement(
      id,
      origin === undefined ||
        (Array.isArray(origin) && origin.length === 2 && origin.every(Number.isFinite)),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    const grid = snapshotRasterGrid(gridFields);
    const {tileSize, haloSize = 1} = common;
    const plan = planNeuralTileCodec(id, grid, common.model, tileSize, haloSize);
    const {layout, field, cellCount, tiles} = plan;
    this.plan = plan;
    this.layout = layout;
    const shared = {...common, id, grid, tileSize, haloSize, spatialContext, model: field.model};
    validateFittingView(
      id,
      'denseControls',
      shared.denseControls,
      'float32',
      layout.denseControlCount
    );
    validateRequirement(
      id,
      Boolean(shared.frequencies) === Boolean(layout.frequencyValueCount),
      'frequencies is required for fourier and must be omitted for siren'
    );
    if (shared.frequencies) {
      validateFittingView(
        id,
        'frequencies',
        shared.frequencies,
        'float32',
        layout.frequencyValueCount
      );
    }
    const inputs: ViewMap = {denseControls: shared.denseControls, frequencies: shared.frequencies};
    const outputs: Record<string, GraphDataView> = {};
    let fitScratchWords = 0;
    if (common.mode === 'encode') {
      const encode = captureConstructionFields(input as GPURasterNeuralTileCodecEncodeProps, [
        'band',
        'initialWeights',
        'minibatchParameters',
        'adamParameters',
        'batchSize',
        'maximumIterations',
        'warmStart',
        'errorParameters',
        'output'
      ]);
      const {maximumIterations, batchSize = NEURAL_FIELD_MAXIMUM_BATCH_SIZE} = encode;
      validateCapacity(
        id,
        'maximumIterations',
        maximumIterations,
        1,
        NEURAL_TILE_CODEC_MAXIMUM_ITERATIONS
      );
      validateCapacity(id, 'batchSize', batchSize, 1, NEURAL_FIELD_MAXIMUM_BATCH_SIZE);
      validateRequirement(id, Boolean(encode.band), 'band must be a float32 buffer band');
      const bandFields = captureConstructionFields(encode.band, [
        'id',
        'format',
        'storage',
        'validity',
        'noDataValue',
        'scale',
        'offset'
      ]);
      validateRequirement(id, Boolean(bandFields.storage), 'band must be a float32 buffer band');
      const capturedBand = snapshotRasterBand(bandFields);
      validateRequirement(
        id,
        capturedBand.format === 'float32' && capturedBand.storage.kind === 'buffer',
        'band must be a float32 buffer band'
      );
      const band = Object.freeze({
        ...capturedBand,
        format: capturedBand.format,
        storage: capturedBand.storage
      });
      validateRasterBand(band, grid, `${id} band`);
      validateFittingView(id, 'band.storage.values', band.storage.values, 'float32', cellCount);
      if (band.validity)
        validateFittingView(id, 'band.validity', band.validity, 'uint32', cellCount);
      if (band.scale !== undefined) validateFiniteNumber(id, 'band.scale', band.scale);
      if (band.offset !== undefined) validateFiniteNumber(id, 'band.offset', band.offset);
      if (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue)) {
        validateFiniteNumber(id, 'band.noDataValue', band.noDataValue);
      }
      validateFittingView(
        id,
        'initialWeights',
        encode.initialWeights,
        'float32',
        layout.parameterCount
      );
      validateFittingView(id, 'minibatchParameters', encode.minibatchParameters, 'uint32', 3);
      validateFittingView(
        id,
        'adamParameters',
        encode.adamParameters,
        'float32',
        GPU_ADAM_STEP_PARAMETER_LENGTH
      );
      const warmStart = snapshotWarmStart(id, encode.warmStart, layout);
      Object.assign(inputs, {
        'band.storage.values': band.storage.values,
        'band.validity': band.validity,
        initialWeights: encode.initialWeights,
        minibatchParameters: encode.minibatchParameters,
        adamParameters: encode.adamParameters,
        errorParameters: encode.errorParameters,
        'warmStart.models': warmStart?.kind === 'previous' ? warmStart.models : undefined
      });
      validateRequirement(
        id,
        Boolean(encode.output),
        'output must supply encoded, reconstruction, error and status'
      );
      const ports = captureConstructionFields(encode.output, [
        'encoded',
        'reconstruction',
        'error',
        'status'
      ]);
      const encoded = snapshotEncoded(id, 'output.encoded', ports.encoded, layout);
      const reconstruction = snapshotRaster(
        id,
        'output.reconstruction',
        ports.reconstruction,
        cellCount
      );
      const status = snapshotStatus(id, ports.status, ENCODE_STATUS_FIELDS);
      const error = snapshotError(id, ports.error);
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {
          'output.reconstruction.values': reconstruction.values,
          'output.reconstruction.validity': reconstruction.validity
        },
        {'output.encoded.validity': encoded.validity}
      );
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {
          'output.status.complete': status.complete,
          'output.status.approximation': status.approximation
        },
        {
          'output.error.status.complete': error.status.complete,
          'output.error.global.counts': error.global.counts
        }
      );
      this.report = new GPURepresentationErrorReport({
        // The report compares co-registered cells strictly by index. Its pixel grid shares the
        // original shape and order, including on affines whose determinant needs exact products.
        id: `${id} error report`,
        grid: {
          width: grid.width,
          height: grid.height,
          affine: [1, 0, 0, 0, 1, 0],
          pixelInterpretation: 'area'
        },
        tileSize,
        reference: band,
        parameters: encode.errorParameters,
        reconstructed: {
          id: `${id}-reconstruction`,
          format: 'float32',
          validity: reconstruction.validity,
          storage: {kind: 'buffer', values: reconstruction.values}
        },
        output: error
      });
      Object.assign(outputs, {
        'output.encoded.models': encoded.models,
        'output.encoded.validity': encoded.validity,
        'output.reconstruction.values': reconstruction.values,
        'output.reconstruction.validity': reconstruction.validity,
        ...getErrorViews(error)
      });
      for (const name of ENCODE_STATUS_FIELDS) outputs[`output.status.${name}`] = status[name];
      const output = Object.freeze({encoded, reconstruction, status, error});
      this.props = Object.freeze({
        ...shared,
        ...encode,
        mode: 'encode',
        band,
        batchSize,
        warmStart,
        output
      });
      this.outputGrid = grid;
      // Neural-field fit allowance, plus crop, warm start, parameters, reductions and publication.
      const fitNodeAllowance =
        32 +
        3 +
        GPU_FITTING_MINIBATCH_ORDER_SORT_NODE_ALLOWANCE +
        32 +
        (maximumIterations + 1) * (29 + 14 * field.layers.length);
      this.estimatedCommandNodeCount =
        8 +
        this.report.estimatedCommandNodeCount +
        tiles.length *
          (fitNodeAllowance +
            TILE_REDUCTION_NODE_ALLOWANCE +
            8 +
            getDecodeTileNodeAllowance(field.layers.length));
      fitScratchWords = Math.max(
        validateNeuralCodecFitWindows(id, plan, batchSize, maximumIterations),
        layout.tileCount * REPRESENTATION_ERROR_PARTIAL_WORD_COUNT
      );
    } else {
      const decode = captureConstructionFields(input as GPURasterNeuralTileCodecDecodeProps, [
        'encoded',
        'resolution',
        'temporal',
        'output'
      ]);
      const resolution =
        decode.resolution && captureConstructionFields(decode.resolution, ['width', 'height']);
      const resized = resolution
        ? resizeNeuralCodecGrid(id, grid, resolution.width, resolution.height)
        : grid;
      this.outputGrid = resized === grid ? grid : snapshotRasterGrid(resized);
      const encoded = snapshotEncoded(id, 'encoded', decode.encoded, layout);
      const temporal = snapshotTemporal(id, decode.temporal, layout);
      const decodeSliceCount = temporal ? 2 : 1;
      Object.assign(inputs, {
        'encoded.models': encoded.models,
        'encoded.validity': encoded.validity,
        'temporal.upper.models': temporal?.upper.models,
        'temporal.upper.validity': temporal?.upper.validity,
        'temporal.parameters': temporal?.parameters
      });
      const raster = snapshotRaster(
        id,
        'output',
        decode.output,
        this.outputGrid.width * this.outputGrid.height
      );
      const status = snapshotStatus(id, decode.output.status, DECODE_STATUS_FIELDS);
      outputs['output.values'] = raster.values;
      outputs['output.validity'] = raster.validity;
      for (const name of DECODE_STATUS_FIELDS) outputs[`output.status.${name}`] = status[name];
      const output = Object.freeze({...raster, status});
      this.props = Object.freeze({
        ...shared,
        ...decode,
        mode: 'decode',
        encoded,
        resolution,
        temporal,
        output
      });
      this.estimatedCommandNodeCount =
        5 + decodeSliceCount * (3 + tiles.length * getDecodeTileNodeAllowance(field.layers.length));
    }
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateDisjointWritableViews(id, outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    this.views = {...inputs, ...outputs};
    const maximumWindowCells = Math.max(
      ...tiles.map(tile => {
        const window = getNeuralCodecWindow(tile.halo, grid, this.outputGrid);
        return window.width * window.height;
      })
    );
    validateMaximumCount(
      id,
      'resolution cells per halo window',
      maximumWindowCells,
      MAXIMUM_DECODE_WINDOW_CELL_COUNT
    );
    const maximumWidth = Math.max(field.layout.featureCount, ...field.model.hiddenWidths, 2);
    this.largestScratchByteLength =
      4 *
      Math.max(
        2 * this.outputGrid.width * this.outputGrid.height,
        maximumWindowCells * maximumWidth,
        fitScratchWords
      );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, plan, report} = this;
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
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'largest scratch binding',
      this.largestScratchByteLength,
      'reduce resolution, tileSize, batchSize or model width'
    );
    validateMaximumCount(
      id,
      'largest scratch buffer byteLength',
      this.largestScratchByteLength,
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
      'maxStorageBuffersPerShaderStage',
      limits.maxStorageBuffersPerShaderStage,
      props.mode === 'encode' ? 8 : 6,
      0xffffffff
    );
    validateCapacity(
      id,
      'maxComputeWorkgroupStorageSize',
      limits.maxComputeWorkgroupStorageSize,
      props.mode === 'encode'
        ? Math.max(
            2048,
            4 * REPRESENTATION_ERROR_PARTIAL_WORD_COUNT * REPRESENTATION_ERROR_WORKGROUP_SIZE
          )
        : 2048,
      0xffffffff
    );
    if (props.mode === 'encode') {
      validateCapacity(
        id,
        'maxComputeWorkgroupsPerDimension',
        limits.maxComputeWorkgroupsPerDimension,
        65535,
        0xffffffff
      );
      return getNeuralCodecEncodeNodes(graph, id, props, plan, report!);
    }
    return getNeuralCodecDecodeNodes(graph, id, props, plan, this.outputGrid);
  }
}

function getDecodeTileNodeAllowance(layerCount: number): number {
  // Six codec passes, the requested-cell reduction and 2 + 2 * layerCount for dense evaluation.
  return 8 + DECODE_REDUCTION_NODE_ALLOWANCE + 2 * layerCount;
}

function snapshotStatus<const Fields extends readonly (keyof EncodeStatus)[]>(
  id: string,
  status: Record<Fields[number], WordView>,
  fields: Fields & (number extends Fields['length'] ? never : unknown)
) {
  validateRequirement(
    id,
    Boolean(status) && typeof status === 'object',
    `output.status must supply ${fields.join(', ')}`
  );
  const captured = captureWritableStatusFields<Record<Fields[number], WordView>, Fields>(
    id,
    status,
    fields
  );
  const fieldNames: readonly Fields[number][] = fields;
  for (const field of fieldNames)
    validateFittingView(id, `output.status.${field}`, captured[field], 'uint32', 1);
  return captured;
}

function snapshotEncoded(
  id: string,
  name: string,
  slice: GPURasterNeuralTileCodecEncodedSlice,
  layout: GPURasterNeuralTileCodecLayout
) {
  validateRequirement(id, Boolean(slice), `${name} must supply models and validity`);
  const encoded = captureConstructionFields(slice, ['models', 'validity']);
  validateFittingView(id, `${name}.models`, encoded.models, 'uint32', layout.modelWordCount);
  validateFittingView(id, `${name}.validity`, encoded.validity, 'uint32', layout.validityWordCount);
  return encoded;
}

function snapshotRaster(
  id: string,
  name: string,
  raster: GPURasterNeuralTileCodecRaster,
  cellCount: number
) {
  validateRequirement(id, Boolean(raster), `${name} must supply values and validity`);
  const captured = captureConstructionFields(raster, ['values', 'validity']);
  validateFittingView(id, `${name}.values`, captured.values, 'float32', cellCount);
  validateFittingView(id, `${name}.validity`, captured.validity, 'uint32', cellCount);
  return captured;
}

function snapshotWarmStart(
  id: string,
  warmStart: GPURasterNeuralTileCodecEncodeProps['warmStart'],
  layout: GPURasterNeuralTileCodecLayout
) {
  if (warmStart === undefined) return undefined;
  const kind = warmStart?.kind;
  validateRequirement(
    id,
    kind === 'neighbor' || kind === 'previous',
    'warmStart.kind must be neighbor or previous'
  );
  if (kind === 'neighbor') return Object.freeze({kind});
  const models = (warmStart as Extract<NonNullable<typeof warmStart>, {kind: 'previous'}>).models;
  validateFittingView(id, 'warmStart.models', models, 'uint32', layout.modelWordCount);
  return Object.freeze({kind, models});
}

function snapshotTemporal(
  id: string,
  temporal: GPURasterNeuralTileCodecDecodeProps['temporal'],
  layout: GPURasterNeuralTileCodecLayout
) {
  if (temporal === undefined) return undefined;
  validateRequirement(
    id,
    Boolean(temporal),
    'temporal must supply upper, parameters and temporalContext'
  );
  const {upper, parameters, temporalContext} = captureConstructionFields(temporal, [
    'upper',
    'parameters',
    'temporalContext'
  ]);
  validateRequirement(
    id,
    Boolean(temporalContext),
    'temporal.temporalContext must describe float32-relative times'
  );
  const context = captureConstructionFields(temporalContext, [
    'encoding',
    'epoch',
    'unit',
    'timeZone',
    'axis'
  ]);
  const axis =
    context.axis?.kind === 'regular'
      ? Object.freeze({
          kind: 'regular' as const,
          step:
            typeof context.axis.step === 'object'
              ? Object.freeze({...context.axis.step})
              : context.axis.step
        })
      : context.axis && captureConstructionFields(context.axis, ['kind']);
  const resolved = resolveGPUTemporalContext(id, Object.freeze({...context, axis}), {
    encodings: ['float32-relative']
  });
  validateFittingView(
    id,
    'temporal.parameters',
    parameters,
    'float32',
    NEURAL_TILE_CODEC_TIME_PARAMETER_LENGTH
  );
  return Object.freeze({
    upper: snapshotEncoded(id, 'temporal.upper', upper, layout),
    parameters,
    temporalContext: resolved
  });
}

function snapshotError(
  id: string,
  error: GPURepresentationErrorReportOutput
): GPURepresentationErrorReportOutput {
  validateRequirement(id, Boolean(error), 'output.error must supply tiles, global and status');
  const {tiles, global, status} = captureConstructionFields(error, ['tiles', 'global', 'status']);
  validateRequirement(
    id,
    Boolean(tiles && global && status),
    'output.error must supply tiles, global and status'
  );
  return Object.freeze({
    tiles: captureConstructionFields(tiles, ['metrics', 'counts', 'diagnostics']),
    global: captureConstructionFields(global, ['metrics', 'counts', 'diagnostics']),
    status: captureWritableStatusFields(
      id,
      status,
      ['complete', 'validity', 'invalidCount'],
      'output.error.status'
    )
  });
}

function getErrorViews(error: GPURepresentationErrorReportOutput): Record<string, GraphDataView> {
  return {
    'output.error.tiles.metrics': error.tiles.metrics,
    'output.error.tiles.counts': error.tiles.counts,
    'output.error.tiles.diagnostics': error.tiles.diagnostics,
    'output.error.global.metrics': error.global.metrics,
    'output.error.global.counts': error.global.counts,
    'output.error.global.diagnostics': error.global.diagnostics,
    'output.error.status.complete': error.status.complete,
    'output.error.status.validity': error.status.validity,
    'output.error.status.invalidCount': error.status.invalidCount
  };
}
