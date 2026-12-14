// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_POINT_LABEL_POSITIONS,
  type GPUPointLabelPlacementProps,
  type GPUPointLabelPosition
} from '../label-placement/gpu-point-label-placement';
import {
  GPU_POINT_LABEL_PLACEMENT_DEFAULT_CELL_OCCUPANCY,
  GPU_POINT_LABEL_PLACEMENT_DEFAULT_GRID_SIZE,
  GPU_POINT_LABEL_PLACEMENT_DEFAULT_ROUNDS,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_CELL_OCCUPANCY,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_GRID_SIZE,
  GRID_INDEX_NODE_ALLOWANCE,
  REDUCTION_NODE_ALLOWANCE
} from '../label-placement/label-placement-limits';
import {getTemporalLabelPlacementNodes} from './temporal-label-placement-nodes';
import {
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_ITERATIONS,
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT,
  GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH
} from './temporal-label-placement-parameters';

const STATUS_FIELDS = [
  'count',
  'unresolvedCount',
  'invalidCount',
  'candidateOverflow',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'complete',
  'validity',
  'appearanceCount',
  'disappearanceCount'
] as const;

type ExtraStatusField = 'validity' | 'appearanceCount' | 'disappearanceCount';

/** All status fields are caller-owned one-row uint32 views. */
export type GPUTemporalLabelPlacementStatus = Required<
  Pick<GPUBoundedResultStatusPort, Exclude<(typeof STATUS_FIELDS)[number], ExtraStatusField>>
> & {
  /** One when the frame parameters and obstacle boxes can be used. */
  validity: GraphDataView<'uint32'>;
  /** Number of labels newly admitted by the placement policy. */
  appearanceCount: GraphDataView<'uint32'>;
  /** Number of previously admitted labels released by the placement policy. */
  disappearanceCount: GraphDataView<'uint32'>;
};

/** One output row per stable feature slot. */
export type GPUTemporalLabelPlacementOutput = {
  /** Index into GPU_POINT_LABEL_POSITIONS, or GPU_POINT_LABEL_NOT_PLACED. */
  chosenPositions: GraphDataView<'uint32'>;
  /** Drawable [minX, minY, maxX, maxY] footprint, or four NaNs if suppressed. */
  boxes: GraphDataView<'float32x4'>;
  /** Animation opacity in [0, 1]. Draw it only where validity is one. */
  opacity: GraphDataView<'float32'>;
  /** One when a positive-opacity, collision-free, visible footprint is available for drawing. */
  validity: GraphDataView<'uint32'>;
  /**
   * count counts drawable rows. invalidCount includes malformed eligible feature rows and
   * malformed obstacle boxes. unresolvedCount counts the union of deferred transitions and
   * unsettled rows. iterationCount includes fresh placement and each temporal pass that runs.
   * complete certifies both placement stages and admission changes, accounting for capacity,
   * invalid inputs, precision loss and deferred changes. Animation may still be in progress.
   */
  status: GPUTemporalLabelPlacementStatus;
};

export type GPUTemporalLabelPlacementProps = Pick<
  GPUPointLabelPlacementProps,
  | 'id'
  | 'anchors'
  | 'labelSizes'
  | 'mask'
  | 'obstacleBoxes'
  | 'spatialContext'
  | 'gridSize'
  | 'maximumCellOccupancy'
  | 'candidatePositions'
> & {
  /** Larger tiers win. Usable values are integers from 0 through 255. */
  priorityTiers: GraphDataView<'uint32'>;
  /**
   * Optional visibility fraction in [0, 1] per feature, e.g. from a caller's depth test.
   * A masked row or a row with an invalid fraction is suppressed and loses its visibility latch.
   */
  visibilityFractions?: GraphDataView<'float32'>;
  /** Frame-varying, packed values from getGPUTemporalLabelPlacementParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Priority-round budget per pass, including fresh, temporal and fade placement. Defaults to 32. */
  maximumIterations?: number;
  /**
   * Imported caller-owned read/write storage. Initialize all four uint32 words to zero per row
   * before first use or when reassigning a slot. The words hold compass index plus one (zero
   * means missing), admission, opacity in units of 2^-24, and the visibility latch. Preserve stable
   * row-to-feature identity and the same storage between ordered frame submissions.
   */
  state: GraphDataView<'uint32x4'>;
  output: GPUTemporalLabelPlacementOutput;
};

const INPUT_FIELDS = [
  'anchors',
  'labelSizes',
  'priorityTiers',
  'mask',
  'obstacleBoxes',
  'visibilityFractions',
  'parameters'
] as const;

type TemporalInputs = Readonly<Pick<GPUTemporalLabelPlacementProps, (typeof INPUT_FIELDS)[number]>>;

function validateView<Format extends GraphDataView['format']>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length?: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  if (length !== undefined) validateViewLength(id, name, view, length);
}

/**
 * Places axis-aligned labels in native screen pixels (x right, y down). Uses the point-label
 * contributor for fresh positions, then tries an incumbent's previous compass position at its
 * current anchor, the fresh position, and remaining configured positions. Higher tiers lead
 * proposals. Inside a tier, incumbents outrank newcomers and ascending stable slot breaks ties.
 *
 * A replacement commits when its layout fits both budgets. A shortlist limits the newcomers
 * before checking departures. If that layout exceeds the departure budget or remains unsettled,
 * a protected layout gives incumbents precedence. An admitted label that loses its placement can
 * fade using its historical side. Rendering clips occluded, masked or overlapping footprints
 * immediately. An unusable frame freezes state and emits no drawable rows.
 *
 * Per-frame: all input view contents, including parameters and the carried state.
 * Compile-time: id, screen spatialContext, view identities and lengths, optional inputs,
 * candidatePositions, gridSize, maximumCellOccupancy, maximumIterations, and output view layout.
 */
export class GPUTemporalLabelPlacement implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly inputs: TemporalInputs;
  private readonly output: Readonly<GPUTemporalLabelPlacementOutput>;
  private readonly state: GraphDataView<'uint32x4'>;
  private readonly candidatePositions: readonly GPUPointLabelPosition[];
  private readonly gridSize: number;
  private readonly maximumCellOccupancy: number;
  private readonly maximumIterations: number;

  constructor(props: GPUTemporalLabelPlacementProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'candidatePositions',
      'gridSize',
      'maximumCellOccupancy',
      'maximumIterations',
      'state',
      'output'
    ]);
    this.inputs = captureConstructionFields(props, INPUT_FIELDS);
    const id = snapshot.id ?? 'temporal-label-placement';
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, snapshot.spatialContext);
    validateRequirement(
      id,
      this.spatialContext.coordinateSpace === 'planar' &&
        this.spatialContext.metric === 'native' &&
        this.spatialContext.frame === undefined &&
        this.spatialContext.units !== 'meters' &&
        this.spatialContext.units !== 'kilometers',
      'spatialContext must be native and unframed for screen pixels'
    );
    const suppliedPositions = snapshot.candidatePositions;
    validateRequirement(
      id,
      suppliedPositions === undefined || Array.isArray(suppliedPositions),
      'candidatePositions must be an ordered array of positions'
    );
    this.candidatePositions = Object.freeze([...(suppliedPositions ?? GPU_POINT_LABEL_POSITIONS)]);
    validateCapacity(
      id,
      'candidatePositions length',
      this.candidatePositions.length,
      1,
      GPU_POINT_LABEL_POSITIONS.length
    );
    validateRequirement(
      id,
      this.candidatePositions.every(position => GPU_POINT_LABEL_POSITIONS.includes(position)) &&
        new Set(this.candidatePositions).size === this.candidatePositions.length,
      `candidatePositions must be a unique ordered subset of ${GPU_POINT_LABEL_POSITIONS.join(', ')}`
    );

    this.gridSize = snapshot.gridSize ?? GPU_POINT_LABEL_PLACEMENT_DEFAULT_GRID_SIZE;
    validateCapacity(id, 'gridSize', this.gridSize, 1, GPU_POINT_LABEL_PLACEMENT_MAXIMUM_GRID_SIZE);
    this.maximumCellOccupancy =
      snapshot.maximumCellOccupancy ?? GPU_POINT_LABEL_PLACEMENT_DEFAULT_CELL_OCCUPANCY;
    validateCapacity(
      id,
      'maximumCellOccupancy',
      this.maximumCellOccupancy,
      1,
      GPU_POINT_LABEL_PLACEMENT_MAXIMUM_CELL_OCCUPANCY
    );
    this.maximumIterations = snapshot.maximumIterations ?? GPU_POINT_LABEL_PLACEMENT_DEFAULT_ROUNDS;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_ITERATIONS
    );

    const {
      anchors,
      labelSizes,
      priorityTiers,
      mask,
      obstacleBoxes,
      visibilityFractions,
      parameters
    } = this.inputs;
    validateView(id, 'anchors', anchors, 'float32x2');
    const rowCount = anchors.length;
    validateCapacity(
      id,
      'anchors length',
      rowCount,
      0,
      GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT
    );
    validateView(id, 'labelSizes', labelSizes, 'float32x2', rowCount);
    validateView(id, 'priorityTiers', priorityTiers, 'uint32', rowCount);
    if (mask !== undefined) validateView(id, 'mask', mask, 'uint32', rowCount);
    if (obstacleBoxes !== undefined) {
      validateView(id, 'obstacleBoxes', obstacleBoxes, 'float32x4');
      validateCapacity(
        id,
        'obstacleBoxes length',
        obstacleBoxes.length,
        0,
        GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT
      );
    }
    if (visibilityFractions !== undefined) {
      validateView(id, 'visibilityFractions', visibilityFractions, 'float32', rowCount);
    }
    validateView(
      id,
      'parameters',
      parameters,
      'float32',
      GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH
    );
    validateView(id, 'state', snapshot.state, 'uint32x4', rowCount);
    validateRequirement(
      id,
      !snapshot.state.buffer.transient,
      'state must be a caller-owned imported buffer'
    );
    this.state = snapshot.state;

    validateRequirement(
      id,
      typeof snapshot.output === 'object' && snapshot.output !== null,
      'output must be an object with chosenPositions, boxes, opacity, validity and status'
    );
    const output = captureConstructionFields(snapshot.output, [
      'chosenPositions',
      'boxes',
      'opacity',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      typeof output.status === 'object' && output.status !== null,
      'output.status must be an object with the named uint32 scalar views'
    );
    this.output = Object.freeze({
      ...output,
      status: captureWritableStatusFields(id, output.status, STATUS_FIELDS)
    });
    validateView(id, 'output.chosenPositions', output.chosenPositions, 'uint32', rowCount);
    validateView(id, 'output.boxes', output.boxes, 'float32x4', rowCount);
    validateView(id, 'output.opacity', output.opacity, 'float32', rowCount);
    validateView(id, 'output.validity', output.validity, 'uint32', rowCount);
    for (const name of STATUS_FIELDS) {
      validateView(id, `output.status.${name}`, this.output.status[name], 'uint32', 1);
    }
    const writable = this.getWritableViews();
    validateGraphOutputsDisjointFromInputs(id, writable, this.inputs);
    const outputBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(writable)) {
      const buffer = getGraphViewBufferIdentity(view);
      validateRequirement(
        id,
        !outputBuffers.has(buffer),
        `${name} must use a distinct writable buffer from ${outputBuffers.get(buffer)}`
      );
      outputBuffers.set(buffer, name);
    }

    // Two packed indices, fixed reductions, two radix sorts (including scans), and one
    // reduction and three kernels per round in each of at most five passes.
    const sortNodeAllowance = 256;
    const localNodeAllowance = 80;
    this.estimatedCommandNodeCount =
      2 * sortNodeAllowance +
      localNodeAllowance +
      2 * GRID_INDEX_NODE_ALLOWANCE +
      (20 + 5 * this.maximumIterations) * REDUCTION_NODE_ALLOWANCE +
      15 * this.maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      inputs,
      output,
      state,
      spatialContext,
      gridSize,
      maximumCellOccupancy,
      maximumIterations
    } = this;
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...this.getWritableViews()});
    const labelCount = inputs.anchors.length;
    const obstacleCount = inputs.obstacleBoxes?.length ?? 0;
    const scratchByteLengths = {
      'fresh candidate boxes':
        Math.max(1, labelCount * this.candidatePositions.length + obstacleCount) * 16,
      'temporal candidate boxes':
        Math.max(1, labelCount * this.candidatePositions.length + obstacleCount) * 16,
      'temporal row records': Math.max(1, labelCount) * 16,
      'grid cell offsets': (gridSize * gridSize + 1) * 4
    };
    for (const [name, byteLength] of Object.entries(scratchByteLengths)) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce the label or obstacle count, candidatePositions or gridSize'
      );
      validateCapacity(
        id,
        `${name} buffer byteLength`,
        byteLength,
        0,
        graph.device.limits.maxBufferSize
      );
    }
    return getTemporalLabelPlacementNodes(graph, {
      id,
      inputs,
      output,
      state,
      spatialContext,
      candidatePositions: this.candidatePositions,
      gridSize,
      maximumCellOccupancy,
      maximumIterations
    });
  }

  private getWritableViews(): Record<string, GraphDataView> {
    return {
      state: this.state,
      'output.chosenPositions': this.output.chosenPositions,
      'output.boxes': this.output.boxes,
      'output.opacity': this.output.opacity,
      'output.validity': this.output.validity,
      ...Object.fromEntries(
        STATUS_FIELDS.map(name => [`output.status.${name}`, this.output.status[name]])
      )
    };
  }
}
