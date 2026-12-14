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
import {
  GPURasterTextureToBuffer,
  type GPURasterBand,
  type GPURasterMetadata,
  type GPURasterTextureBand
} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  captureGraphCommandNodes,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterTextureBand
} from '../raster-band-utils';
import {validateRasterAlgebraInput} from '../raster-algebra/raster-algebra-input';
import {validateRasterAlgebraView} from '../raster-algebra/raster-algebra-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  createRepresentationErrorMergeNode,
  createRepresentationErrorPublishNode,
  createRepresentationErrorTileNode,
  REPRESENTATION_ERROR_PARTIAL_WORD_COUNT,
  type RepresentationErrorBandViews
} from './representation-error-kernels';
import {
  getRepresentationErrorTileLayout,
  GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH,
  MAXIMUM_REPRESENTATION_ERROR_FLOAT,
  REPRESENTATION_ERROR_REPORT_ID,
  REPRESENTATION_ERROR_WORKGROUP_SIZE
} from './representation-error-parameters';

const OPERATION = {contributor: 'GPURepresentationErrorReport'} as const;
// The published raster texture gather use an 8 x 8 workgroup and a single 2D dispatch.
const TEXTURE_GATHER_WORKGROUP_SIDE = 8;
// Packed storage bindings may start up to 63 words before the first logical element.
const MAXIMUM_REPRESENTATION_ERROR_CELL_COUNT = 0xffffffff - 63;

/** Three packed columns, with one row per tile or one row for the global summary. */
export type GPURepresentationErrorReportTable = {
  /**
   * [maximum absolute error, RMSE, PSNR in dB, mean bias (reconstructed minus reference)].
   * All four values are NaN when diagnostics.validity is zero. A valid zero-error row has
   * zero maximum error, RMSE and bias, and +Infinity PSNR.
   */
  metrics: GraphDataView<'float32x4'>;
  /**
   * [paired valid cells, both nodata, reference valid only, reconstructed valid only].
   * The four counts partition all cells of the clipped tile or grid.
   */
  counts: GraphDataView<'uint32x4'>;
  /**
   * [aboveToleranceCount, psnrInfinite, validity, numericFailureCount].
   * The count is strictly above the tolerance (zero for an invalid tolerance). The flags are
   * 0 or 1. Numeric failures are paired cells with overflowing or nonzero subnormal float32 error.
   */
  diagnostics: GraphDataView<'uint32x4'>;
};

/** Exactly one uint32 row per field. Each field is rewritten every encoding. */
export type GPURepresentationErrorReportStatus = Required<
  Pick<GPUCompletenessStatusPort & GPUInvalidStatusPort, 'complete' | 'invalidCount'>
> & {
  /** 1 if the complete global report has at least one paired valid cell. */
  validity: GPUStatusScalar;
  /** 1 if both settings are usable and every paired error is zero or finite normal float32. Nodata is classified. */
  complete: GPUStatusScalar;
  /** Number of cells without two valid samples, plus paired numeric failures. */
  invalidCount: GPUStatusScalar;
};

/** Caller-owned packed views. Output binding ranges must be disjoint, on buffers separate from inputs. */
export type GPURepresentationErrorReportOutput = {
  /** Exactly ceil(width / tileSize) * ceil(height / tileSize) rows, in row-major tile order. */
  tiles: GPURepresentationErrorReportTable;
  /** Exactly one row computed across all cells, weighted by paired cell count. */
  global: GPURepresentationErrorReportTable;
  status: GPURepresentationErrorReportStatus;
};

export type GPURepresentationErrorReportProps = {
  id?: string;
  /** Shared, co-registered grid. There is no resampling or spatial weighting. */
  grid: GPURasterMetadata;
  /** Packed buffer or single-layer texture band with optional uint32 validity. */
  reference: GPURasterBand;
  /** Packed buffer or single-layer texture band with optional uint32 validity. */
  reconstructed: GPURasterBand;
  /** Square tile side in cells, from 1 to 64. Right and bottom tiles clip to the grid. */
  tileSize: number;
  /** Two float32 words from getGPURepresentationErrorReportParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPURepresentationErrorReportOutput;
};

/**
 * Measures reconstruction errors on a common grid. A fixed workgroup tree reduces each tile and
 * a fixed hierarchy merges adjacent tile partials for cell-weighted global statistics.
 *
 * Compile-time: grid, tileSize, band metadata and all view shapes/presence.
 * Per-frame: raster values, validity masks and the tolerance and data range in parameters.
 * Preserves native samples and float32 calibration coefficients through exact differencing.
 * Mean bias uses an exact signed sum; RMSE and PSNR use scaled float32 arithmetic.
 */
export class GPURepresentationErrorReport implements GPUCommandNodeProducer {
  readonly id: string;
  readonly tileColumnCount: number;
  readonly tileRowCount: number;
  readonly tileCount: number;
  /** One tile pass, two publication passes, one pass per merge level, and conversions as needed. */
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<Omit<GPURepresentationErrorReportProps, 'id'>>;
  private readonly inputs: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputs: Readonly<Record<string, GraphDataView>>;
  private readonly mergeRowCounts: readonly number[];

  constructor(props: GPURepresentationErrorReportProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'reference',
      'reconstructed',
      'tileSize',
      'parameters',
      'output'
    ]);
    this.id = captured.id ?? REPRESENTATION_ERROR_REPORT_ID;
    const id = this.id;
    const {parameters, tileSize} = captured;
    const grid = snapshotRepresentationErrorGrid(id, captured.grid);
    const cellCount = grid.width * grid.height;
    ({
      tileColumnCount: this.tileColumnCount,
      tileRowCount: this.tileRowCount,
      tileCount: this.tileCount
    } = getRepresentationErrorTileLayout(id, grid.width, grid.height, tileSize));

    const reference = snapshotRepresentationErrorBand(id, 'reference', captured.reference);
    const reconstructed = snapshotRepresentationErrorBand(
      id,
      'reconstructed',
      captured.reconstructed
    );
    const output = snapshotReportOutput(id, captured.output);
    this.props = Object.freeze({grid, reference, reconstructed, tileSize, parameters, output});

    for (const [name, band] of [
      ['reference', reference],
      ['reconstructed', reconstructed]
    ] as const) {
      if (band.storage.kind === 'buffer') {
        validateRepresentationErrorBandMetadata(id, name, band);
        validateRasterBand(band, grid, `${id} ${name}`);
        validateSinglePackedView(
          band.storage.values,
          [band.format],
          `${id} ${name}.storage.values`
        );
        validateRasterAlgebraView(id, `${name}.validity`, band.validity, 'uint32', cellCount);
        validateRequirement(
          id,
          !band.validity || band.validity.buffer.graph === band.storage.values.buffer.graph,
          `${name}.validity must belong to the same graph as ${name}.storage`
        );
        validateViewLength(id, `${name}.storage.values`, band.storage.values, cellCount);
      } else {
        validateRasterAlgebraInput(id, name, band, grid);
        validateRasterTextureBand(`${id} ${name}`, band, grid);
      }
      if (band.validity) validateViewLength(id, `${name}.validity`, band.validity, cellCount);
    }
    validateReportView(
      id,
      'parameters',
      parameters,
      'float32',
      GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH
    );
    validateReportTable(id, 'output.tiles', output.tiles, this.tileCount);
    validateReportTable(id, 'output.global', output.global, 1);
    for (const name of ['validity', 'complete', 'invalidCount'] as const) {
      validateReportView(id, `output.status.${name}`, output.status[name], 'uint32', 1);
    }

    this.inputs = Object.freeze({
      'reference.storage.values':
        reference.storage.kind === 'buffer' ? reference.storage.values : undefined,
      'reference.validity': reference.validity,
      'reconstructed.storage.values':
        reconstructed.storage.kind === 'buffer' ? reconstructed.storage.values : undefined,
      'reconstructed.validity': reconstructed.validity,
      parameters
    });
    this.outputs = Object.freeze({
      'output.tiles.metrics': output.tiles.metrics,
      'output.tiles.counts': output.tiles.counts,
      'output.tiles.diagnostics': output.tiles.diagnostics,
      'output.global.metrics': output.global.metrics,
      'output.global.counts': output.global.counts,
      'output.global.diagnostics': output.global.diagnostics,
      'output.status.validity': output.status.validity,
      'output.status.complete': output.status.complete,
      'output.status.invalidCount': output.status.invalidCount
    });
    validateGraphOutputsDisjointFromInputs(id, this.outputs, this.inputs);
    validateDisjointWritableViews(id, this.outputs);

    const mergeRowCounts: number[] = [];
    for (
      let inputCount = this.tileCount;
      inputCount > 1;
      inputCount = Math.ceil(inputCount / REPRESENTATION_ERROR_WORKGROUP_SIZE)
    ) {
      mergeRowCounts.push(Math.ceil(inputCount / REPRESENTATION_ERROR_WORKGROUP_SIZE));
    }
    this.mergeRowCounts = Object.freeze(mergeRowCounts);
    this.estimatedCommandNodeCount =
      3 +
      mergeRowCounts.length +
      Number(reference.storage.kind === 'texture') +
      Number(reconstructed.storage.kind === 'texture');
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, tileCount, tileColumnCount} = this;
    const {grid, tileSize, parameters, output} = this.props;
    this.preflight(graph);

    const reference = resolveBand(graph, `${id}-reference`, this.props.reference, grid);
    const reconstructed = resolveBand(graph, `${id}-reconstructed`, this.props.reconstructed, grid);
    const tilePartials = createTransientView(
      graph,
      `${id}-tile-partial-rows`,
      'uint32',
      tileCount * REPRESENTATION_ERROR_PARTIAL_WORD_COUNT
    );
    const nodes: GPUCommandNode<Parameters>[] = [
      ...reference.nodes,
      ...reconstructed.nodes,
      createRepresentationErrorTileNode(
        graph,
        id,
        {width: grid.width, height: grid.height, tileSize, tileColumnCount, tileCount},
        reference.band,
        reconstructed.band,
        parameters,
        tilePartials
      ),
      createRepresentationErrorPublishNode(
        graph,
        id,
        tileCount,
        tilePartials,
        parameters,
        output.tiles
      )
    ];
    let inputPartials = tilePartials;
    let inputCount = tileCount;
    for (const [level, rowCount] of this.mergeRowCounts.entries()) {
      const nextPartials = createTransientView(
        graph,
        `${id}-merged-partial-rows-${level}`,
        'uint32',
        rowCount * REPRESENTATION_ERROR_PARTIAL_WORD_COUNT
      );
      nodes.push(
        createRepresentationErrorMergeNode(
          graph,
          id,
          level,
          inputCount,
          inputPartials,
          nextPartials
        )
      );
      inputPartials = nextPartials;
      inputCount = rowCount;
    }
    nodes.push(
      createRepresentationErrorPublishNode(
        graph,
        id,
        1,
        inputPartials,
        parameters,
        output.global,
        output.status
      )
    );
    return nodes;
  }

  private preflight<Parameters>(graph: GPUCommandGraph<Parameters>): void {
    const {id, tileCount} = this;
    const {grid, reference, reconstructed} = this.props;
    const {limits} = graph.device;
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(this.inputs),
      ...Object.values(this.outputs)
    ]);
    for (const band of [reference, reconstructed])
      validateRasterBandBelongsToGraph(id, graph, band, []);
    // The tile pass is the largest dispatch. Its bindings are checked below before allocation.
    preflightWGSLKernelNode(graph, {
      id,
      operation: id,
      bindings: [],
      invocationCount: tileCount * REPRESENTATION_ERROR_WORKGROUP_SIZE,
      workgroupSize: REPRESENTATION_ERROR_WORKGROUP_SIZE
    });
    validateMaximumCount(
      id,
      'workgroup partial bytes',
      REPRESENTATION_ERROR_WORKGROUP_SIZE * REPRESENTATION_ERROR_PARTIAL_WORD_COUNT * 4,
      limits.maxComputeWorkgroupStorageSize,
      'maxComputeWorkgroupStorageSize'
    );
    validateMaximumCount(
      id,
      'global publication storage bindings',
      8,
      limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    const needsConversion =
      reference.storage.kind === 'texture' || reconstructed.storage.kind === 'texture';
    if (needsConversion) {
      validateMaximumCount(
        id,
        'band conversion grid.width workgroups',
        Math.ceil(grid.width / TEXTURE_GATHER_WORKGROUP_SIDE),
        limits.maxComputeWorkgroupsPerDimension,
        'maxComputeWorkgroupsPerDimension'
      );
      validateMaximumCount(
        id,
        'band conversion grid.height workgroups',
        Math.ceil(grid.height / TEXTURE_GATHER_WORKGROUP_SIDE),
        limits.maxComputeWorkgroupsPerDimension,
        'maxComputeWorkgroupsPerDimension'
      );
      validateMaximumCount(
        id,
        'band conversion workgroup height',
        TEXTURE_GATHER_WORKGROUP_SIDE,
        limits.maxComputeWorkgroupSizeY,
        'maxComputeWorkgroupSizeY'
      );
    }
    validateRasterStorageBindings(
      graph,
      id,
      [...Object.values(this.inputs), ...Object.values(this.outputs)],
      {
        'tile partials':
          tileCount * REPRESENTATION_ERROR_PARTIAL_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT,
        'native texture band plane': needsConversion
          ? grid.width * grid.height * Float32Array.BYTES_PER_ELEMENT
          : 0
      }
    );
  }
}

export function snapshotRepresentationErrorGrid(id: string, grid: GPURasterMetadata) {
  validateRequirement(id, Boolean(grid), 'grid must be raster metadata');
  const captured = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(id, Array.isArray(captured.affine), 'grid affine must be six finite values');
  const origin = captured.levelZeroOrigin;
  validateRequirement(
    id,
    origin === undefined ||
      (Array.isArray(origin) && origin.length === 2 && origin.every(Number.isFinite)),
    'grid.levelZeroOrigin must contain two finite coordinates'
  );
  const snapshot = snapshotRasterGrid(captured);
  validateRasterGrid(id, snapshot);
  const [columnScale, rowShear, , columnShear, rowScale] = snapshot.affine;
  const determinant = columnScale * rowScale - rowShear * columnShear;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must be invertible'
  );
  if (snapshot.level !== undefined) {
    validateCapacity(id, 'grid.level', snapshot.level, 0, Number.MAX_SAFE_INTEGER);
  }
  validateMaximumCount(
    id,
    'grid cell count',
    snapshot.width * snapshot.height,
    MAXIMUM_REPRESENTATION_ERROR_CELL_COUNT
  );
  validateRequirement(
    id,
    snapshot.pixelInterpretation === 'area' || snapshot.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  return snapshot;
}

function snapshotRepresentationErrorBand(id: string, name: string, band: GPURasterBand) {
  validateRequirement(id, Boolean(band), `${name} must be a raster band`);
  // Capture the band fields together, retaining the caller's discriminated format/storage pair.
  const captured = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]) as GPURasterBand;
  validateRequirement(
    id,
    Boolean(captured.storage),
    `${name}.storage must be a raster buffer or texture`
  );
  const snapshot = snapshotRasterBand(captured);
  const {storage} = snapshot;
  validateRequirement(
    id,
    (storage.kind === 'buffer' && Boolean(storage.values)) ||
      (storage.kind === 'texture' && Boolean(storage.view)),
    `${name}.storage must supply a buffer values view or texture view`
  );
  return snapshot;
}

/** Checks metadata for buffer bands before their graph views are needed. @internal */
export function validateRepresentationErrorBandMetadata(
  id: string,
  name: string,
  band: Pick<GPURasterBand, 'format' | 'noDataValue' | 'scale' | 'offset'>
): void {
  const {format, noDataValue, scale = 1, offset = 0} = band;
  validateRequirement(
    id,
    format === 'float32' || format === 'uint32' || format === 'sint32',
    `${name}.format must be float32, uint32 or sint32`
  );
  const maximum = MAXIMUM_REPRESENTATION_ERROR_FLOAT;
  validateFiniteNumber(id, `${name}.scale`, scale, -maximum, maximum);
  validateFiniteNumber(id, `${name}.offset`, offset, -maximum, maximum);
  if (noDataValue === undefined) return;
  if (format === 'float32') {
    if (!Number.isNaN(noDataValue)) {
      validateFiniteNumber(id, `${name}.noDataValue`, noDataValue, -maximum, maximum);
    }
  } else {
    validateCapacity(
      id,
      `${name}.noDataValue`,
      noDataValue,
      format === 'uint32' ? 0 : -(2 ** 31),
      format === 'uint32' ? 2 ** 32 - 1 : 2 ** 31 - 1
    );
  }
}

function snapshotReportOutput(id: string, output: GPURepresentationErrorReportOutput) {
  validateRequirement(id, Boolean(output), 'output must supply tiles, global and status');
  const {tiles, global, status} = captureConstructionFields(output, ['tiles', 'global', 'status']);
  validateRequirement(
    id,
    Boolean(tiles),
    'output.tiles must supply metrics, counts and diagnostics'
  );
  validateRequirement(
    id,
    Boolean(global),
    'output.global must supply metrics, counts and diagnostics'
  );
  return Object.freeze({
    tiles: captureConstructionFields(tiles, ['metrics', 'counts', 'diagnostics']),
    global: captureConstructionFields(global, ['metrics', 'counts', 'diagnostics']),
    status: captureRepresentationErrorStatus(id, status)
  });
}

const REPORT_STATUS_FIELDS = ['validity', 'complete', 'invalidCount'] as const;

/** Checks all requested words before reading any status getters. @internal */
export function captureRepresentationErrorStatus<Value>(
  id: string,
  status: Record<(typeof REPORT_STATUS_FIELDS)[number], Value>
) {
  validateRequirement(
    id,
    Boolean(status),
    'output.status must supply validity, complete and invalidCount'
  );
  for (
    let owner: object | null = status;
    owner && owner !== Object.prototype;
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const field of Reflect.ownKeys(owner)) {
      if (owner !== status && field === 'constructor') continue;
      validateRequirement(
        id,
        REPORT_STATUS_FIELDS.some(allowed => field === allowed),
        `output.status.${String(field)} is unsupported; expected validity, complete and invalidCount`
      );
    }
  }
  return captureConstructionFields(status, REPORT_STATUS_FIELDS);
}

function validateReportTable(
  id: string,
  name: string,
  table: GPURepresentationErrorReportTable,
  length: number
) {
  validateReportView(id, `${name}.metrics`, table.metrics, 'float32x4', length);
  validateReportView(id, `${name}.counts`, table.counts, 'uint32x4', length);
  validateReportView(id, `${name}.diagnostics`, table.diagnostics, 'uint32x4', length);
}

function validateReportView<Format extends 'float32' | 'uint32' | 'float32x4' | 'uint32x4'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): void {
  validateSinglePackedView(view, [format], {id, ...OPERATION}, name);
  validateViewLength(id, name, view, length);
}

function resolveBand<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GPURasterBand,
  grid: GPURasterMetadata
): {band: RepresentationErrorBandViews; nodes: readonly GPUCommandNode<Parameters>[]} {
  const {format, noDataValue, scale, offset, validity, storage} = input;
  const metadata = {format, noDataValue, scale, offset};
  if (storage.kind === 'buffer') {
    return {band: {...metadata, values: storage.values, validity}, nodes: []};
  }
  // Gather native words. Calibration and raw nodata comparison belong to the paired error kernel.
  const cellCount = grid.width * grid.height;
  const values = createTransientView(graph, `${id}-native-values`, format, cellCount);
  const outputValidity = createTransientView(graph, `${id}-native-validity`, 'uint32', cellCount);
  const nodes = captureGraphCommandNodes(graph, () =>
    new GPURasterTextureToBuffer({
      id: `${id}-native-texture`,
      input: {...input, noDataValue: undefined} as GPURasterTextureBand,
      output: values,
      outputValidity,
      applyCalibration: false
    }).addToGraph(graph)
  );
  return {band: {...metadata, values, validity: outputValidity}, nodes};
}
