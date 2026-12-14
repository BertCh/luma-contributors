// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphBufferHandle as GraphBufferHandle
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  getCoreDefaultBuffer,
  getGraphViewBufferIdentity
} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPU_MAXIMUM_COMMAND_NODE_COUNT,
  captureGraphCommandNodes,
  isGraphDataView,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createTileBlendNode,
  createTileFinalizeNode,
  createTileInputNode,
  createTilePredictionResetNode,
  createTileStatusNode,
  TILED_INFERENCE_OPERATION
} from './tiled-inference-kernels';
import {
  MAXIMUM_TILED_INFERENCE_CHANNEL_COUNT,
  MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT,
  planGPUTiledInference,
  TILED_INFERENCE_DYNAMIC_CALIBRATION_LENGTH,
  TILED_INFERENCE_ID,
  type GPUTiledInferenceBlend,
  type GPUTiledInferenceBounds,
  type GPUTiledInferencePlan,
  type GPUTiledInferencePlanProps,
  type GPUTiledInferenceTile,
  type GPUTiledInferenceWindow
} from './tiled-inference-parameters';

const WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;
/** Limit scratch handles per slot to bound allocation metadata for each model. */
const MAXIMUM_MODEL_SCRATCH_BUFFER_COUNT = 256;
const TILE_BUFFER_USAGE = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;
const SCRATCH_BUFFER_USAGE = TILE_BUFFER_USAGE | Buffer.INDIRECT;
/** A failed declaration leaves unused handles registered, so a retry reserves fresh slot IDs. */
const slotReservations = new WeakMap<object, Map<string, number>>();
const BLEND_MODES = ['none', 'linear', 'cosine', 'gaussian'] as const;
const STATUS_FIELDS = [
  'tileCount',
  'batchCount',
  'budgetLimitedBatchCount',
  'complete',
  'approximation'
] as const;

export type GPUTiledInferenceModelTile = {
  /** Unique graph prefix for this invocation. */
  readonly id: string;
  readonly tile: GPUTiledInferenceTile;
  readonly inputChannelCount: number;
  readonly predictionChannelCount: number;
  /** Packed float32 [1, inputChannelCount, tileHeight, tileWidth], read-only. */
  readonly input: GraphDataView<'float32'>;
  /** Same shape and order as input. A zero denotes a sample that was filled with zero. */
  readonly validity: GraphDataView<'uint32'>;
  /** Packed float32 [1, predictionChannelCount, tileHeight, tileWidth], reset to NaN per tile. */
  readonly prediction: GraphDataView<'float32'>;
  /** One buffer per model.scratchByteLengths entry. Scratch contents are unspecified on entry. */
  readonly scratch: readonly GraphDataView<'uint32'>[];
};

export type GPUTiledInferenceModel = {
  predictionChannelCount: number;
  /** Radius in source pixels enclosing all input dependencies of one returned prediction. */
  receptiveFieldRadius: number;
  /** Required tile-origin multiples in source columns and rows, measured from the raster origin. */
  tileOriginAlignment?: readonly [columns: number, rows: number];
  /** Set for models whose tiled predictions are approximate even with aligned origins and halo. */
  approximateTiling?: boolean;
  /** Upper bound on the number of compute or copy command nodes added for one tile. */
  maximumCommandNodeCount: number;
  /** Sizes of reusable per-slot scratch buffers in positive multiples of four bytes. */
  scratchByteLengths?: readonly number[];
  /**
   * Synchronously add the tile's commands via graph.add. Use the provided scratch for all
   * mutable intermediate GPU buffers. Imported model buffers such as weights may be read.
   * Predictions must be on the input lattice. Leave missing predictions as NaN.
   */
  addTileToGraph<Parameters>(
    this: void,
    graph: GPUCommandGraph<Parameters>,
    tile: GPUTiledInferenceModelTile
  ): void;
};

/** Caller-owned single uint32 scalars, written after every recorded batch. */
export type GPUTiledInferenceStatus = {
  /** Number of tiles processed for the output window so far. */
  tileCount: GPUStatusScalar;
  /** Number of logical batches that have completed their stitching commands. */
  batchCount: GPUStatusScalar;
  /** Extra batches required by the tile byte budget. Zero when everything fits one batch. */
  budgetLimitedBatchCount: GPUStatusScalar;
  /** One once the complete window mosaic and validity have been published. */
  complete: GPUStatusScalar;
  /** One for insufficient halo, a misaligned tile origin, or adapter-declared approximate tiling. */
  approximation: GPUStatusScalar;
};

export type GPUTiledInferenceOutput = {
  /** Packed channel-major mosaic, with one float32 plane per prediction channel. */
  values: GraphDataView<'float32'>;
  /** Sum of weights from the finite predictions included at each cell. */
  weightSum: GraphDataView<'float32'>;
  /** One when at least one eligible prediction had finite values for every channel. */
  validity: GraphDataView<'uint32'>;
  /** Optional zero-based argmax over channels. Ties take the first. Invalid cells use 0xffffffff. */
  labels?: GraphDataView<'uint32'>;
  status: GPUTiledInferenceStatus;
};

export type GPUTiledInferenceInputBand = GPURasterBufferBand<'float32'> & {
  /** Packed float32 scale and offset, optionally followed by raw nodata and its enable flag. */
  calibration?: GraphDataView<'float32'>;
};

export type GPUTiledInferenceProps = Omit<GPUTiledInferencePlanProps, 'receptiveFieldRadius'> & {
  /**
   * Packed float32 bands over plan.getWindow(outputBounds).inputGrid. Plan with the model radius.
   * Raw nodata, masked, and nonfinite values are supplied to the model as zero after calibration.
   */
  input: readonly GPUTiledInferenceInputBand[];
  /** Half-open output window on the full raster. Defaults to the full raster. */
  outputBounds?: GPUTiledInferenceBounds;
  /** Taper over context-safe halo pixels. Defaults to cosine. */
  blend?: GPUTiledInferenceBlend;
  /** Budget for tile inputs, tile validity, predictions, adapter scratch and window correction. */
  maximumTileBatchByteLength: number;
  /**
   * For windows spanning multiple graphs, use one contributor per partition in index order.
   * Import the same physical mosaic, weight, status and correction buffers in each graph.
   */
  graphPartition?: {index: number; correction: GraphDataView<'float32'>};
  model: GPUTiledInferenceModel;
  output: GPUTiledInferenceOutput;
};

/**
 * Runs a same-lattice dense model on ordered overlapping raster tiles and assembles one mosaic
 * window. Every window uses the global tile lattice, including when the input comes from an
 * out-of-core raster. The window metadata retains the source affine and row order.
 *
 * Each graph owns bounded reusable batch slots. Input, output and persistent model buffers are
 * caller-owned. Submit progressive executions for one submission per batch on a dedicated graph,
 * or encode each graph as one submission. Oversized windows use consecutive graph partitions.
 * The final completion flag covers the normalized window, including any marked nodata cells.
 *
 * Compile-time: grid metadata, outputBounds, tile dimensions, halo, blend, byte budget, model
 * configuration, band metadata, view shapes and optional view presence. Per-frame: view contents
 * and imported model buffer contents. Replay whole executions in order on one queue.
 */
export class GPUTiledInference implements GPUCommandNodeProducer {
  readonly id: string;
  readonly plan: GPUTiledInferencePlan;
  readonly window: GPUTiledInferenceWindow;
  /** Bytes charged to the budget for a reusable tile slot. */
  readonly tileByteLength: number;
  /** Bytes charged once per window for the rounding correction. */
  readonly correctionByteLength: number;
  readonly tilesPerBatch: number;
  readonly batchCount: number;
  /** Number of graphs needed to complete the window within the command limit. */
  readonly graphPartitionCount: number;
  /** Command node upper bound for this graph partition. */
  readonly estimatedCommandNodeCount: number;

  private readonly input: readonly GPUTiledInferenceInputBand[];
  private readonly output: GPUTiledInferenceOutput;
  private readonly model: GPUTiledInferenceModel;
  private readonly scratchByteLengths: readonly number[];
  private readonly inputTileLength: number;
  private readonly predictionTileLength: number;
  private readonly halo: number;
  private readonly blend: GPUTiledInferenceBlend;
  private readonly rasterWidth: number;
  private readonly rasterHeight: number;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly graphPartitionIndex: number;
  private readonly correction: GraphDataView<'float32'> | undefined;
  private readonly firstBatch: number;
  private readonly endBatch: number;
  private readonly byteLimitedTilesPerBatch: number;

  constructor(inputProps: GPUTiledInferenceProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'tileWidth',
      'tileHeight',
      'halo',
      'input',
      'outputBounds',
      'blend',
      'maximumTileBatchByteLength',
      'graphPartition',
      'model',
      'output'
    ]);
    const id = props.id ?? TILED_INFERENCE_ID;
    const blend = props.blend ?? 'cosine';
    validateRequirement(
      id,
      BLEND_MODES.includes(blend),
      'blend must be none, linear, cosine or gaussian'
    );

    validateRequirement(
      id,
      Array.isArray(props.input),
      'input must be an array of packed float32 raster bands'
    );
    validateCapacity(
      id,
      'input.length',
      props.input.length,
      1,
      MAXIMUM_TILED_INFERENCE_CHANNEL_COUNT
    );
    validateRequirement(id, Boolean(props.model), 'model must supply a tile adapter');
    const model = captureConstructionFields(props.model, [
      'predictionChannelCount',
      'receptiveFieldRadius',
      'tileOriginAlignment',
      'approximateTiling',
      'maximumCommandNodeCount',
      'scratchByteLengths',
      'addTileToGraph'
    ]);
    validateCapacity(
      id,
      'model.predictionChannelCount',
      model.predictionChannelCount,
      1,
      MAXIMUM_TILED_INFERENCE_CHANNEL_COUNT
    );
    validateCapacity(
      id,
      'model.receptiveFieldRadius',
      model.receptiveFieldRadius,
      0,
      MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT
    );
    const alignment = model.tileOriginAlignment ?? [1, 1];
    validateRequirement(
      id,
      Array.isArray(alignment) && alignment.length === 2,
      'model.tileOriginAlignment must contain two positive integer multiples'
    );
    const [alignColumns, alignRows] = alignment;
    validateCapacity(
      id,
      'model.tileOriginAlignment[0]',
      alignColumns,
      1,
      MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT
    );
    validateCapacity(
      id,
      'model.tileOriginAlignment[1]',
      alignRows,
      1,
      MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT
    );
    validateRequirement(
      id,
      model.approximateTiling === undefined || typeof model.approximateTiling === 'boolean',
      'model.approximateTiling must be boolean'
    );
    const plan = planGPUTiledInference({
      ...props,
      receptiveFieldRadius: model.receptiveFieldRadius
    });
    const window = plan.getWindow(props.outputBounds);
    validateCapacity(
      id,
      'model.maximumCommandNodeCount',
      model.maximumCommandNodeCount,
      1,
      GPU_MAXIMUM_COMMAND_NODE_COUNT
    );
    validateRequirement(
      id,
      typeof model.addTileToGraph === 'function',
      'model.addTileToGraph must be a function'
    );
    const suppliedScratch = model.scratchByteLengths ?? [];
    validateRequirement(
      id,
      Array.isArray(suppliedScratch),
      'model.scratchByteLengths must be an array of buffer sizes'
    );
    validateCapacity(
      id,
      'model.scratchByteLengths.length',
      suppliedScratch.length,
      0,
      MAXIMUM_MODEL_SCRATCH_BUFFER_COUNT
    );
    const scratchByteLengths = Object.freeze(Array.from(suppliedScratch));
    for (const [index, byteLength] of scratchByteLengths.entries()) {
      validateCapacity(
        id,
        `model.scratchByteLengths[${index}]`,
        byteLength,
        WORD_BYTES,
        MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT * WORD_BYTES
      );
      validateRequirement(
        id,
        byteLength % WORD_BYTES === 0,
        `model.scratchByteLengths[${index}] must be a multiple of four bytes`
      );
    }

    const tileCellCount = plan.tileWidth * plan.tileHeight;
    const inputTileLength = tileCellCount * props.input.length;
    const predictionTileLength = tileCellCount * model.predictionChannelCount;
    const sourceCellCount = window.inputGrid.width * window.inputGrid.height;
    const destinationCellCount = window.outputGrid.width * window.outputGrid.height;
    const predictionLength = destinationCellCount * model.predictionChannelCount;
    for (const [name, count] of Object.entries({
      'input tile element count': inputTileLength,
      'prediction tile element count': predictionTileLength,
      'input window cell count': sourceCellCount,
      'output window prediction element count': predictionLength
    })) {
      validateCapacity(id, name, count, 1, MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT);
    }

    const correctionByteLength = predictionLength * WORD_BYTES;
    const tileByteLength =
      (2 * inputTileLength + predictionTileLength) * WORD_BYTES +
      scratchByteLengths.reduce((total, bytes) => total + bytes, 0);
    validateCapacity(
      id,
      'maximumTileBatchByteLength',
      props.maximumTileBatchByteLength,
      tileByteLength + correctionByteLength,
      Number.MAX_SAFE_INTEGER
    );
    const byteLimitedTilesPerBatch = Math.floor(
      (props.maximumTileBatchByteLength - correctionByteLength) / tileByteLength
    );
    // Leave room for a checkpoint and the window's reset and finalize in each graph.
    const commandsPerTile = props.input.length + 2 + model.maximumCommandNodeCount;
    validateCommandNodeBudget(
      `${id} model.maximumCommandNodeCount (one tile)`,
      commandsPerTile + 3
    );
    const tilesPerBatch = Math.min(
      window.tileCount,
      byteLimitedTilesPerBatch,
      Math.floor((GPU_MAXIMUM_COMMAND_NODE_COUNT - 3) / commandsPerTile)
    );
    const batchCount = Math.ceil(window.tileCount / tilesPerBatch);
    const batchesPerGraph = Math.floor(
      (GPU_MAXIMUM_COMMAND_NODE_COUNT - 2) / (tilesPerBatch * commandsPerTile + 1)
    );
    const graphPartitionCount = Math.ceil(batchCount / batchesPerGraph);
    const graphPartitionIndex = props.graphPartition?.index ?? 0;
    validateCapacity(id, 'graphPartition.index', graphPartitionIndex, 0, graphPartitionCount - 1);
    const firstBatch = graphPartitionIndex * batchesPerGraph;
    const endBatch = Math.min(batchCount, firstBatch + batchesPerGraph);
    const partitionBatchCount = endBatch - firstBatch;
    const partitionTileCount =
      Math.min(window.tileCount, endBatch * tilesPerBatch) - firstBatch * tilesPerBatch;
    const estimatedCommandNodeCount =
      Number(firstBatch === 0) +
      Number(endBatch === batchCount) +
      partitionBatchCount +
      partitionTileCount * commandsPerTile;

    const input = Array.from(props.input, (band, index) => {
      const name = `input[${index}]`;
      validateRequirement(id, Boolean(band), `${name} must supply a float32 raster band`);
      const {
        id: bandId,
        format,
        storage,
        validity,
        scale,
        offset,
        noDataValue,
        calibration
      } = captureConstructionFields(band, [
        'id',
        'format',
        'storage',
        'validity',
        'scale',
        'offset',
        'noDataValue',
        'calibration'
      ]);
      validateRequirement(
        id,
        format === 'float32' && storage?.kind === 'buffer',
        `${name} must be a buffer-backed float32 raster band`
      );
      const {values} = captureConstructionFields(storage, ['values']);
      validatePort(id, `${name}.storage.values`, values, 'float32', sourceCellCount);
      if (validity !== undefined)
        validatePort(id, `${name}.validity`, validity, 'uint32', sourceCellCount);
      if (calibration !== undefined) {
        validateRequirement(
          id,
          isGraphDataView(calibration) &&
            (calibration.length === 2 ||
              calibration.length === TILED_INFERENCE_DYNAMIC_CALIBRATION_LENGTH),
          `${name}.calibration must have 2 or 4 rows`
        );
        validatePort(id, `${name}.calibration`, calibration, 'float32', calibration.length);
      }
      if (scale !== undefined) validateFiniteNumber(id, `${name}.scale`, scale);
      if (offset !== undefined) validateFiniteNumber(id, `${name}.offset`, offset);
      if (noDataValue !== undefined && !Number.isNaN(noDataValue)) {
        validateFiniteNumber(id, `${name}.noDataValue`, noDataValue);
      }
      return {
        id: bandId,
        format,
        storage: {kind: 'buffer' as const, values},
        validity,
        scale,
        offset,
        noDataValue,
        calibration
      };
    });

    validateRequirement(
      id,
      Boolean(props.output),
      'output must supply caller-owned mosaic and status views'
    );
    const outputFields = captureConstructionFields(props.output, [
      'values',
      'weightSum',
      'validity',
      'labels',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(outputFields.status),
      'output.status must supply the five named scalar views'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const output = {...outputFields, status};
    validatePort(id, 'output.values', output.values, 'float32', predictionLength);
    validatePort(id, 'output.weightSum', output.weightSum, 'float32', destinationCellCount);
    validatePort(id, 'output.validity', output.validity, 'uint32', destinationCellCount);
    if (output.labels !== undefined)
      validatePort(id, 'output.labels', output.labels, 'uint32', destinationCellCount);
    for (const name of STATUS_FIELDS)
      validatePort(id, `output.status.${name}`, status[name], 'uint32', 1);
    const correction = props.graphPartition?.correction;
    if (props.graphPartition !== undefined)
      validatePort(id, 'graphPartition.correction', correction!, 'float32', predictionLength);
    if (graphPartitionCount > 1 && correction) {
      for (const [name, view] of Object.entries({
        'graphPartition.correction': correction,
        'output.values': output.values,
        'output.weightSum': output.weightSum,
        'output.status.approximation': status.approximation
      })) {
        validateRequirement(
          id,
          !view.buffer.transient,
          `${name} must be imported across partitions`
        );
      }
    }

    const inputViews = Object.fromEntries(
      input.flatMap((band, index) => [
        [`input[${index}].storage.values`, band.storage.values],
        [`input[${index}].validity`, band.validity],
        [`input[${index}].calibration`, band.calibration]
      ])
    );
    const outputViews = {
      'output.values': output.values,
      'output.weightSum': output.weightSum,
      'output.validity': output.validity,
      'output.labels': output.labels,
      'graphPartition.correction': correction,
      ...Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]]))
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    const outputBuffers = new Map<ReturnType<typeof getGraphViewBufferIdentity>, string>();
    for (const [name, view] of Object.entries(outputViews)) {
      if (!view) continue;
      const identity = getGraphViewBufferIdentity(view);
      const previous = outputBuffers.get(identity);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a distinct buffer from ${previous}`
      );
      outputBuffers.set(identity, name);
    }

    this.id = id;
    this.plan = plan;
    this.window = window;
    this.tileByteLength = tileByteLength;
    this.correctionByteLength = correctionByteLength;
    this.tilesPerBatch = tilesPerBatch;
    this.batchCount = batchCount;
    this.graphPartitionCount = graphPartitionCount;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.input = input;
    this.output = output;
    this.model = {...model, scratchByteLengths, tileOriginAlignment: [alignColumns, alignRows]};
    this.scratchByteLengths = scratchByteLengths;
    this.inputTileLength = inputTileLength;
    this.predictionTileLength = predictionTileLength;
    this.halo = props.halo;
    this.blend = blend;
    this.rasterWidth = plan.grid.width;
    this.rasterHeight = plan.grid.height;
    this.views = {...inputViews, ...outputViews};
    this.outputViews = outputViews;
    this.graphPartitionIndex = graphPartitionIndex;
    this.correction = correction;
    this.firstBatch = firstBatch;
    this.endBatch = endBatch;
    this.byteLimitedTilesPerBatch = byteLimitedTilesPerBatch;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, input, output, model, plan, window} = this;
    validateRequirement(
      id,
      this.graphPartitionCount === 1 || this.correction !== undefined,
      `graphPartition is required for this window's ${this.graphPartitionCount} command graphs`
    );
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(graph, id, this.views);
    for (const [name, byteLength] of [
      ['tile input', this.inputTileLength * WORD_BYTES],
      ['tile validity', this.inputTileLength * WORD_BYTES],
      ['tile prediction', this.predictionTileLength * WORD_BYTES],
      ['window correction', this.correctionByteLength],
      ...this.scratchByteLengths.map(
        (bytes, index) => [`model.scratchByteLengths[${index}]`, bytes] as const
      )
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce tile dimensions, output window dimensions or model scratch'
      );
      validateCapacity(
        id,
        `${name} byteLength (device.limits.maxBufferSize)`,
        byteLength,
        1,
        graph.device.limits.maxBufferSize
      );
    }
    validateCapacity(
      id,
      'batch status storage binding count',
      STATUS_FIELDS.length,
      1,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    const outputBuffers = new Map(
      Object.entries(this.outputViews).flatMap(([name, view]) =>
        view ? [[getGraphViewBufferIdentity(view), name] as const] : []
      )
    );
    let reservations = slotReservations.get(graph);
    if (!reservations) {
      reservations = new Map();
      slotReservations.set(graph, reservations);
    }
    const reservation = reservations.get(id) ?? 0;
    reservations.set(id, reservation + 1);
    const reservationSuffix = reservation === 0 ? '' : `-retry-${reservation}`;
    const correction =
      this.correction ??
      createTransientView(
        graph,
        `${id}-correction${reservationSuffix}`,
        'float32',
        this.correctionByteLength / WORD_BYTES,
        TILE_BUFFER_USAGE
      );
    const slotCount = Math.min(
      this.tilesPerBatch,
      window.tileCount - this.firstBatch * this.tilesPerBatch
    );
    const slots = Array.from({length: slotCount}, (_, index) => {
      const prefix = `${id}-slot-${index}${reservationSuffix}`;
      return {
        input: createTransientView(
          graph,
          `${prefix}-input`,
          'float32',
          this.inputTileLength,
          TILE_BUFFER_USAGE
        ),
        validity: createTransientView(
          graph,
          `${prefix}-validity`,
          'uint32',
          this.inputTileLength,
          TILE_BUFFER_USAGE
        ),
        prediction: createTransientView(
          graph,
          `${prefix}-prediction`,
          'float32',
          this.predictionTileLength,
          TILE_BUFFER_USAGE
        ),
        scratch: Object.freeze(
          this.scratchByteLengths.map((bytes, scratchIndex) =>
            createTransientView(
              graph,
              `${prefix}-scratch-${scratchIndex}`,
              'uint32',
              bytes / WORD_BYTES,
              SCRATCH_BUFFER_USAGE
            )
          )
        )
      };
    });
    const guard = plan.contextGuard;
    const [alignColumns, alignRows] = model.tileOriginAlignment ?? [1, 1];
    let approximation =
      (guard < model.receptiveFieldRadius || model.approximateTiling === true) &&
      (plan.tileColumns > 1 || plan.tileRows > 1);
    const nodes: GPUCommandNode<Parameters>[] = [];
    let previousBatch: string | undefined;
    if (this.firstBatch === 0) {
      const reset = createFillNode(graph, {
        id: `${id}-reset-weight-sum`,
        operation: TILED_INFERENCE_OPERATION,
        view: output.weightSum,
        type: 'f32',
        value: '0.0'
      });
      nodes.push(reset);
      previousBatch = reset.id;
    }
    const [firstColumn, firstRow, lastColumn] = window.tileBounds;
    const columnCount = lastColumn - firstColumn;
    for (let batch = this.firstBatch; batch < this.endBatch; batch++) {
      const first = batch * this.tilesPerBatch;
      const end = Math.min(first + this.tilesPerBatch, window.tileCount);
      let previousStitch = previousBatch;
      for (let ordinal = first; ordinal < end; ordinal++) {
        const column = firstColumn + (ordinal % columnCount);
        const row = firstRow + Math.floor(ordinal / columnCount);
        const tile = plan.getTile(row * plan.tileColumns + column);
        approximation ||= tile.bounds[0] % alignColumns !== 0 || tile.bounds[1] % alignRows !== 0;
        const tileId = `${id}-tile-${tile.index}`;
        const slot = slots[ordinal - first];
        const extract = input.map((band, channel) =>
          createTileInputNode(
            graph,
            `${tileId}-extract-${channel}`,
            band,
            slot.input,
            slot.validity,
            channel,
            tile,
            window
          )
        );
        const clear = createTilePredictionResetNode(
          graph,
          `${tileId}-reset-prediction`,
          slot.prediction
        );
        if (previousBatch !== undefined) {
          for (const node of [...extract, clear]) node.dependsOn = [previousBatch];
        }
        const modelTile = Object.freeze({
          ...slot,
          id: tileId,
          tile,
          inputChannelCount: input.length,
          predictionChannelCount: model.predictionChannelCount
        });
        const {addTileToGraph} = model;
        const modelNodes = captureGraphCommandNodes(graph, () => addTileToGraph(graph, modelTile));
        validateCapacity(
          id,
          `model.addTileToGraph command node count for tile ${tile.index}`,
          modelNodes.length,
          1,
          model.maximumCommandNodeCount
        );
        validateModelNodes(id, modelNodes, modelTile, outputBuffers);
        const extractIds = [...extract.map(node => node.id), clear.id];
        for (const node of modelNodes) node.dependsOn = [...(node.dependsOn ?? []), ...extractIds];
        const stitch = createTileBlendNode(
          graph,
          `${tileId}-stitch`,
          slot.prediction,
          output,
          correction,
          model.predictionChannelCount,
          tile,
          window,
          this.halo,
          guard,
          this.blend,
          this.rasterWidth,
          this.rasterHeight
        );
        stitch.dependsOn = modelNodes.map(node => node.id);
        if (previousStitch !== undefined) stitch.dependsOn.unshift(previousStitch);
        nodes.push(...extract, clear, ...modelNodes, stitch);
        previousStitch = stitch.id;
      }
      const complete = batch + 1 === this.batchCount;
      if (complete) {
        const finalize = createTileFinalizeNode(
          graph,
          `${id}-finalize`,
          output,
          correction,
          window.outputGrid.width * window.outputGrid.height,
          model.predictionChannelCount
        );
        finalize.dependsOn = [previousStitch!];
        nodes.push(finalize);
        previousStitch = finalize.id;
      }
      const checkpoint = createTileStatusNode(
        graph,
        `${id}-batch-${batch}`,
        output.status,
        end,
        batch + 1,
        Math.ceil(end / this.byteLimitedTilesPerBatch) - 1,
        complete,
        approximation,
        this.graphPartitionIndex > 0
      );
      checkpoint.dependsOn = [previousStitch!];
      checkpoint.publication = {id: checkpoint.id, completeness: complete ? 'complete' : 'partial'};
      nodes.push(checkpoint);
      previousBatch = checkpoint.id;
    }
    const nodeIds = new Set<string>();
    for (const node of nodes) {
      validateRequirement(
        id,
        !nodeIds.has(node.id),
        `duplicate expanded command node ID "${node.id}"`
      );
      nodeIds.add(node.id);
    }
    return nodes;
  }
}

function validatePort(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateViewLength(id, name, view, length);
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
}

function validateModelNodes<Parameters>(
  id: string,
  nodes: readonly GPUCommandNode<Parameters>[],
  tile: GPUTiledInferenceModelTile,
  outputBuffers: ReadonlyMap<GraphBufferHandle | Buffer, string>
): void {
  const writable = new Set([tile.prediction.buffer, ...tile.scratch.map(view => view.buffer)]);
  function validateResource(handle: GraphBufferHandle, readOnly: boolean): void {
    validateRequirement(
      id,
      handle.graph === tile.input.buffer.graph,
      `model.addTileToGraph buffer ${handle.id} must belong to the target graph`
    );
    const identity = handle.defaultBuffer ? getCoreDefaultBuffer(handle.defaultBuffer) : handle;
    const outputName = outputBuffers.get(identity);
    validateRequirement(
      id,
      outputName === undefined,
      `model.addTileToGraph buffer ${handle.id} must not alias ${outputName}`
    );
    validateRequirement(
      id,
      writable.has(handle) ||
        (readOnly &&
          (!handle.transient || handle === tile.input.buffer || handle === tile.validity.buffer)),
      `model.addTileToGraph buffer ${handle.id} must be the read-only tile input or validity, a read-only import, or supplied prediction or scratch`
    );
  }
  for (const node of nodes) {
    validateRequirement(
      id,
      node.type !== 'render' && !node.publication,
      `model.addTileToGraph node ${node.id} must be compute or copy without a publication boundary`
    );
    for (const resource of node.resources ?? []) {
      validateRequirement(
        id,
        'buffer' in resource,
        `model.addTileToGraph node ${node.id} must use only buffer resources`
      );
      const handle = isGraphDataView(resource.buffer) ? resource.buffer.buffer : resource.buffer;
      const readOnly =
        resource.usage === 'storage-read' ||
        resource.usage === 'uniform' ||
        resource.usage === 'copy-source' ||
        resource.usage === 'indirect';
      validateResource(handle, readOnly);
    }
    for (const handle of node.retainedBuffers ?? []) validateResource(handle, true);
    if (node.condition?.source === 'gpu') {
      const {buffer, byteOffset = 0} = node.condition;
      validateResource(buffer, true);
      validateRequirement(
        id,
        (buffer.usage & Buffer.INDIRECT) !== 0,
        `model.addTileToGraph buffer ${buffer.id} for node.condition must include Buffer.INDIRECT`
      );
      validateCapacity(
        id,
        `model.addTileToGraph ${node.id} node.condition.byteOffset`,
        byteOffset,
        0,
        buffer.byteLength - 3 * WORD_BYTES
      );
      validateRequirement(
        id,
        byteOffset % WORD_BYTES === 0,
        `model.addTileToGraph ${node.id} node.condition.byteOffset must be a multiple of four bytes`
      );
    }
  }
}
