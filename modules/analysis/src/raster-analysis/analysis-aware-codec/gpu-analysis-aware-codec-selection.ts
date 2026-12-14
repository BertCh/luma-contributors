// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  isGraphDataView,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {resolveRasterBlockCodecLayout} from '../block-codec/block-codec-parameters';
import {GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS} from '../block-compressed-statistics/index';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {
  planAnalysisAwareCodecCandidate,
  snapshotAnalysisAwareCodecBand,
  type AnalysisAwareCodecCandidatePlan
} from './analysis-aware-codec-candidates';
import {getAnalysisAwareCodecNodes} from './analysis-aware-codec-nodes';
import {
  ANALYSIS_AWARE_CODEC_COMPRESSED_FOCAL_NODE_COUNT,
  ANALYSIS_AWARE_CODEC_ID,
  ANALYSIS_AWARE_CODEC_REDUCTION_NODE_ALLOWANCE,
  ANALYSIS_AWARE_CODEC_SCORE_WORD_COUNT,
  GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_CANDIDATE_COUNT,
  GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_CELL_COUNT,
  GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_ROW_COUNT,
  GPU_ANALYSIS_AWARE_CODEC_PARAMETER_LENGTH
} from './analysis-aware-codec-parameters';

type WordView = GraphDataView<'uint32'>;
type FloatView = GraphDataView<'float32'>;

/** A fixed, identically ordered downstream result for one invocation of the raster task. */
export type GPUAnalysisAwareCodecTaskResult = {
  /** Nonzero marks a present result row. Nonfinite statistics and 0xffffffff labels are missing. */
  validity: WordView;
  /** Must be written to 1 when the complete result was produced, even if every row is missing. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
} & ({kind: 'statistic'; values: FloatView} | {kind: 'classification'; values: WordView});

export type GPUAnalysisAwareCodecTask = {
  kind: GPUAnalysisAwareCodecTaskResult['kind'];
  /** Same fixed result row count and semantic row identities for every call. */
  rowCount: number;
  /** Upper bound on command nodes returned by one call. */
  estimatedCommandNodeCount: number;
  /** Additional packed, fixed-width read-only graph views such as task parameters and zones. */
  inputs?: Readonly<Record<string, GraphDataView>>;
  /** Set when the adapter issues buffer copies from raster values or validity. */
  copyRaster?: boolean;
  /**
   * Optional half-open scoring rectangle in grid-local cell coordinates. The adapter must
   * still write one result per full-grid cell in row-major order. A column equal to grid.width
   * or row equal to grid.height requires zero extent on that axis. A zero width or height gives
   * an empty comparison.
   * The full rectangle identifies a fixed set of task rows for the lifetime of the graph.
   * Changing its origin, even at the same extent, requires graph redeclaration.
   */
  core?: Readonly<{column: number; row: number; width: number; height: number}>;
  /**
   * Evaluate BC4 candidates by reading compressed blocks directly. The adapter must evaluate
   * the same statistic over clipped square windows with radius 0–8 pixels. Windows skip invalid
   * and nonfinite cells and are missing only when empty, including at missing centers. Supply one
   * statistic row per grid cell in row-major order. Windows read the full grid, including halo
   * cells, even when scoring only core centers. The dense adapter must preserve binary32 extrema,
   * including subnormal values.
   * It still evaluates the source and caller-supplied decoded bands. Each BC4 candidate must
   * supply its own status.complete. Omit this option to decode BC4 before calling the adapter.
   */
  compressedFocal?: {radius: number; statistic: 'minimum' | 'maximum'};
  /**
   * Return fresh nodes writing all of result on each submission. Use the supplied ID as the
   * resource and node ID prefix. The task must honor band's validity and nonfinite raster values,
   * account for any incomplete stage in result.status.complete, and preserve row identity.
   * The callback runs during declaration with the captured task as its receiver. The invocation
   * ID has a dedicated scratch prefix. Result destinations support storage writes and copies.
   */
  getCommandNodes: <Parameters>(
    this: Readonly<GPUAnalysisAwareCodecTask>,
    graph: GPUCommandGraph<Parameters>,
    invocation: {
      id: string;
      grid: Readonly<GPURasterMetadata>;
      band: Readonly<GPURasterBufferBand<'float32'>>;
      inputs: Readonly<Record<string, GraphDataView>>;
      result: GPUAnalysisAwareCodecTaskResult;
    }
  ) => readonly GPUCommandNode<Parameters>[];
};

export type GPUAnalysisAwareCodecCandidate =
  | {
      kind: 'bc4';
      /**
       * Required for task.compressedFocal. Write 1 only when the dense task on this candidate's
       * decoded band would produce a complete result for this submission. A fixed 1 is valid for
       * an adapter that always completes. This certificate gates scoring on either BC4 route.
       */
      status?: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
    }
  | {
      kind: 'decoded';
      /** A caller-composed lossy round trip from the same source raster and grid. */
      band: GPURasterBufferBand<'float32'>;
      /** Total encoded payload in bytes, including required decoder data. */
      encodedByteLength: number;
      /** The upstream codec must publish 1 each time the round trip is complete. */
      status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
    }
  | {kind: 'uncompressed'};

export type GPUAnalysisAwareCodecSelectionOutput = {
  /** One row per candidate in input order. Additional capacity is untouched. */
  table: {
    /** Storage payload in bytes, excluding grid and container metadata. */
    encodedByteLength: WordView;
    /** Largest absolute statistic difference or classification disagreement fraction. NaN when unscorable. */
    error: FloatView;
    /** Scored rows present in at least one task result. Zero when a required completion certificate fails. */
    count: WordView;
    /** One when both task results are complete, any candidate certificate passes and the union is nonempty. */
    validity: WordView;
    /** One when the exact measured error is at or below the valid binary32 tolerance. */
    withinTolerance: WordView;
  };
  /** Index in candidates, or 0xffffffff when no measured candidate passes. */
  selectedCandidateIndex: WordView;
  status: Required<
    Pick<GPUCompletenessStatusPort & GPUApproximationStatusPort, 'complete' | 'approximation'>
  > & {
    /** One when a measured candidate passes, even if another candidate could not be scored. */
    validity: WordView;
  };
};

export type GPUAnalysisAwareCodecSelectionProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Identity-calibrated packed float32, with exactly width * height rows per raster view. */
  band: GPURasterBufferBand<'float32'>;
  task: GPUAnalysisAwareCodecTask;
  candidates: readonly GPUAnalysisAwareCodecCandidate[];
  /** One float32 tolerance from getGPUAnalysisAwareCodecParameterValues. */
  parameters: FloatView;
  output: GPUAnalysisAwareCodecSelectionOutput;
};

const STATUS_FIELDS = ['complete', 'validity', 'approximation'] as const;
const TABLE_FIELDS = [
  'encodedByteLength',
  'error',
  'count',
  'validity',
  'withinTolerance'
] as const;

/**
 * Measures the downstream effect of BC4-style and caller-composed codec round trips. Chooses the smallest
 * payload that meets the inclusive tolerance, breaking equal byte counts by candidate order.
 * Both-missing task rows are excluded. A one-sided missing statistic has infinite error;
 * a one-sided missing classification is one disagreement. Empty or incomplete comparisons
 * are unscorable. complete certifies that every candidate was scored and tolerance is valid.
 * approximation is one when the selected setting is a lossy codec.
 *
 * Error feasibility uses exact differences and counts. The reported error is rounded to float32.
 * An optional task core restricts which result rows are scored. Task evaluation and candidate
 * payload accounting retain the full raster footprint.
 * Compile-time: candidate order and payload sizes, grid, task (including the optional core,
 * compressed focal radius and statistic), and view layouts.
 * Per-frame: tolerance, band, candidate data and certificates, and adapter input contents.
 * Exception to the per-frame parameter rule: the core origin is part of the captured task row
 * mapping shared with the adapter. A tile graph captures one core origin at construction.
 */
export class GPUAnalysisAwareCodecSelection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly grid: Readonly<GPURasterMetadata>;
  private readonly band: GPURasterBufferBand<'float32'>;
  private readonly task: GPUAnalysisAwareCodecTask;
  private readonly parameters: FloatView;
  private readonly output: GPUAnalysisAwareCodecSelectionOutput;
  private readonly candidates: readonly AnalysisAwareCodecCandidatePlan[];
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly largestScratchByteLength: number;

  constructor(input: GPUAnalysisAwareCodecSelectionProps) {
    const props = captureConstructionFields(input, [
      'id',
      'grid',
      'band',
      'task',
      'candidates',
      'parameters',
      'output'
    ]);
    const id = props.id ?? ANALYSIS_AWARE_CODEC_ID;
    this.id = id;
    validateRequirement(
      id,
      Boolean(props.grid),
      'grid must supply dimensions, affine and pixel interpretation'
    );
    const gridFields = captureConstructionFields(props.grid, [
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
      origin === undefined || (Array.isArray(origin) && origin.length === 2),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    const grid = snapshotRasterGrid(gridFields);
    const layout = resolveRasterBlockCodecLayout(id, grid.width, grid.height);
    validateMaximumCount(
      id,
      'grid cell count',
      layout.cellCount,
      GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_CELL_COUNT
    );
    validateRequirement(
      id,
      grid.affine.length === 6 && grid.affine.every(Number.isFinite),
      'grid.affine must contain six finite values'
    );
    const [columnX, rowX, , columnY, rowY] = grid.affine;
    const determinant = columnX * rowY - rowX * columnY;
    validateRequirement(
      id,
      Number.isFinite(determinant) && determinant !== 0,
      'grid.affine must be invertible'
    );
    validateRequirement(
      id,
      grid.levelZeroOrigin === undefined || grid.levelZeroOrigin.every(Number.isFinite),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    if (grid.level !== undefined)
      validateCapacity(id, 'grid.level', grid.level, 0, Number.MAX_SAFE_INTEGER);
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    this.grid = grid;

    validateRequirement(
      id,
      Boolean(props.task),
      'task must supply a result kind, row count, node bound and adapter'
    );
    const task = captureConstructionFields(props.task, [
      'kind',
      'rowCount',
      'estimatedCommandNodeCount',
      'inputs',
      'copyRaster',
      'core',
      'compressedFocal',
      'getCommandNodes'
    ]);
    validateRequirement(
      id,
      task.kind === 'statistic' || task.kind === 'classification',
      'task.kind must be statistic or classification'
    );
    validateCapacity(
      id,
      'task.rowCount',
      task.rowCount,
      1,
      GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_ROW_COUNT
    );
    validateCapacity(id, 'task.estimatedCommandNodeCount', task.estimatedCommandNodeCount);
    validateRequirement(
      id,
      typeof task.getCommandNodes === 'function',
      'task.getCommandNodes must be a function'
    );
    validateRequirement(
      id,
      task.copyRaster === undefined || typeof task.copyRaster === 'boolean',
      'task.copyRaster must be boolean when supplied'
    );
    let core: GPUAnalysisAwareCodecTask['core'];
    if (task.core !== undefined) {
      validateRequirement(
        id,
        task.core !== null && typeof task.core === 'object' && !Array.isArray(task.core),
        'task.core must supply column, row, width and height within the grid'
      );
      core = captureConstructionFields(task.core, ['column', 'row', 'width', 'height']);
      validateCapacity(id, 'task.core.column', core.column, 0, grid.width);
      validateCapacity(id, 'task.core.row', core.row, 0, grid.height);
      validateCapacity(id, 'task.core.width', core.width, 0, grid.width - core.column);
      validateCapacity(id, 'task.core.height', core.height, 0, grid.height - core.row);
      validateRequirement(
        id,
        task.rowCount === layout.cellCount,
        `task.rowCount must be ${layout.cellCount} for task.core (one row per grid cell)`
      );
    }
    const focalOptions = task.compressedFocal;
    let compressedFocal: GPUAnalysisAwareCodecTask['compressedFocal'];
    if (focalOptions !== undefined) {
      validateRequirement(
        id,
        focalOptions !== null && typeof focalOptions === 'object' && !Array.isArray(focalOptions),
        'task.compressedFocal must supply radius and statistic'
      );
      compressedFocal = captureConstructionFields(focalOptions, ['radius', 'statistic']);
      validateRequirement(
        id,
        task.kind === 'statistic',
        'task.kind must be statistic for task.compressedFocal'
      );
      validateRequirement(
        id,
        task.rowCount === layout.cellCount,
        `task.rowCount must be ${layout.cellCount} for task.compressedFocal (one row per grid cell)`
      );
      validateCapacity(
        id,
        'task.compressedFocal.radius',
        compressedFocal.radius,
        0,
        GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS
      );
      validateRequirement(
        id,
        compressedFocal.statistic === 'minimum' || compressedFocal.statistic === 'maximum',
        'task.compressedFocal.statistic must be minimum or maximum'
      );
    }
    const copyRaster = task.copyRaster === true;
    const band = snapshotAnalysisAwareCodecBand(
      id,
      'band',
      props.band,
      layout.cellCount,
      copyRaster
    );
    this.band = band;
    const taskInputs = Object.freeze({...task.inputs});
    const inputs: Record<string, GraphDataView | undefined> = {
      'band.storage.values': band.storage.values,
      'band.validity': band.validity,
      parameters: props.parameters
    };
    for (const [name, view] of Object.entries(taskInputs)) {
      const path = `task.inputs.${name}`;
      validateTaskInputView(id, path, view);
      inputs[path] = view;
    }
    this.task = Object.freeze({
      ...task,
      inputs: taskInputs,
      ...(core === undefined ? {} : {core}),
      ...(compressedFocal === undefined ? {} : {compressedFocal})
    });

    validateCodecView(
      id,
      'parameters',
      props.parameters,
      'float32',
      GPU_ANALYSIS_AWARE_CODEC_PARAMETER_LENGTH,
      true
    );
    this.parameters = props.parameters;
    validateRequirement(id, Array.isArray(props.candidates), 'candidates must be an array');
    const candidateCount = props.candidates.length;
    validateCapacity(
      id,
      'candidates.length',
      candidateCount,
      1,
      GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_CANDIDATE_COUNT
    );
    const candidates = Array.from({length: candidateCount}, (_, index) => props.candidates[index]);

    validateRequirement(
      id,
      Boolean(props.output),
      'output must supply table, selectedCandidateIndex and status destinations'
    );
    const output = captureConstructionFields(props.output, [
      'table',
      'selectedCandidateIndex',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(output.table),
      'output.table must supply all candidate report views'
    );
    validateRequirement(
      id,
      Boolean(output.status) && typeof output.status === 'object',
      'output.status must supply complete, validity and approximation'
    );
    validateStatusFields(
      id,
      output.status,
      STATUS_FIELDS,
      field =>
        `output.status.${String(field)} has no writer; use complete, validity and approximation`
    );
    const table = captureConstructionFields(output.table, TABLE_FIELDS);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    const outputs: Record<string, GraphDataView | undefined> = {
      'output.selectedCandidateIndex': output.selectedCandidateIndex
    };
    validateCodecView(
      id,
      'output.selectedCandidateIndex',
      output.selectedCandidateIndex,
      'uint32',
      1,
      true
    );
    for (const field of TABLE_FIELDS) {
      const name = `output.table.${field}`;
      validateCodecView(
        id,
        name,
        table[field],
        field === 'error' ? 'float32' : 'uint32',
        candidates.length
      );
      outputs[name] = table[field];
    }
    for (const field of STATUS_FIELDS) {
      const name = `output.status.${field}`;
      validateCodecView(id, name, status[field], 'uint32', 1, true);
      outputs[name] = status[field];
    }
    this.output = Object.freeze({...output, table, status});

    this.candidates = candidates.map((candidate, index) =>
      planAnalysisAwareCodecCandidate({
        id,
        index,
        candidate,
        layout,
        inputs,
        copyRaster,
        requiresBlockComplete: compressedFocal !== undefined,
        hasSourceValidity: band.validity !== undefined
      })
    );
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    this.views = {...inputs, ...outputs};
    const reductionCount = task.kind === 'statistic' ? 3 : 2;
    const comparisonNodes = 2 + reductionCount * ANALYSIS_AWARE_CODEC_REDUCTION_NODE_ALLOWANCE;
    this.estimatedCommandNodeCount =
      2 +
      task.estimatedCommandNodeCount +
      this.candidates.reduce((count, candidate) => {
        if (candidate.kind === 'uncompressed') return count + comparisonNodes;
        if (candidate.kind === 'bc4' && compressedFocal !== undefined) {
          return count + comparisonNodes + ANALYSIS_AWARE_CODEC_COMPRESSED_FOCAL_NODE_COUNT;
        }
        const codecNodes = candidate.kind === 'bc4' ? 2 : 0;
        return count + comparisonNodes + task.estimatedCommandNodeCount + codecNodes;
      }, 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.largestScratchByteLength =
      4 *
      Math.max(
        task.rowCount,
        this.candidates.some(candidate => candidate.kind === 'bc4')
          ? layout.compressedWordCount
          : 0,
        this.candidates.some(candidate => candidate.kind === 'bc4') ? layout.cellCount : 0,
        ANALYSIS_AWARE_CODEC_SCORE_WORD_COUNT * candidates.length
      );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, grid, band, task, parameters, output, candidates, largestScratchByteLength} = this;
    validateGraphChunkBindingRanges(graph, id, this.views);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'largest selection scratch binding',
      largestScratchByteLength,
      'reduce raster dimensions or task.rowCount'
    );
    validateMaximumCount(
      id,
      'largest selection scratch buffer byteLength',
      largestScratchByteLength,
      graph.device.limits.maxBufferSize
    );
    const {limits} = graph.device;
    validateCapacity(id, 'maxComputeWorkgroupSizeX', limits.maxComputeWorkgroupSizeX, 256);
    validateCapacity(
      id,
      'maxComputeInvocationsPerWorkgroup',
      limits.maxComputeInvocationsPerWorkgroup,
      256
    );
    validateCapacity(
      id,
      'maxComputeWorkgroupStorageSize',
      limits.maxComputeWorkgroupStorageSize,
      3 * 256 * 4
    );
    validateCapacity(
      id,
      'maxStorageBuffersPerShaderStage',
      limits.maxStorageBuffersPerShaderStage,
      task.kind === 'statistic' ? 8 : 7
    );
    const nodes = getAnalysisAwareCodecNodes(graph, {
      id,
      grid,
      band,
      task,
      parameters,
      output,
      candidates
    });
    validateMaximumCount(
      id,
      'declared command node count',
      nodes.length,
      this.estimatedCommandNodeCount
    );
    return nodes;
  }
}

/** The adapter interprets the format. The selector checks its declared packed layout. */
function validateTaskInputView(id: string, path: string, view: unknown): void {
  validateRequirement(id, isGraphDataView(view), `${path} must be a graph data view`);
  let format: ReturnType<typeof getGPUVectorFormatInfo>;
  try {
    format = getGPUVectorFormatInfo(view.format);
  } catch {
    return validateRequirement(id, false, `${path}.format must be a supported GPU vector format`);
  }
  validateRequirement(
    id,
    !format.vertexList &&
      !format.valueList &&
      view.rowByteLength === format.byteLength &&
      view.byteStride === format.byteLength &&
      view.byteOffset % Uint32Array.BYTES_PER_ELEMENT === 0,
    `${path} must be a packed, uint32-aligned, fixed-width GPU data view`
  );
}

function validateCodecView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number,
  exact = false
): void {
  validateSinglePackedView(
    view,
    [format],
    {id, contributor: 'GPUAnalysisAwareCodecSelection'},
    name
  );
  if (exact) validateViewLength(id, name, view, length);
  else validateCapacity(id, `${name} length`, view.length, length);
}
