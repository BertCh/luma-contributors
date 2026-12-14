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
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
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
  GPU_POINT_LABEL_PLACEMENT_DEFAULT_CELL_OCCUPANCY,
  GPU_POINT_LABEL_PLACEMENT_DEFAULT_GRID_SIZE,
  GPU_POINT_LABEL_PLACEMENT_DEFAULT_ROUNDS,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_CELL_OCCUPANCY,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_GRID_SIZE,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_ROUNDS,
  GRID_INDEX_NODE_ALLOWANCE,
  REDUCTION_NODE_ALLOWANCE
} from './label-placement-limits';
import {getPointLabelPlacementNodes} from './label-placement-nodes';
import {GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH} from './label-placement-parameters';

/** Output indices and default preference, from most to least preferred. */
export const GPU_POINT_LABEL_POSITIONS = Object.freeze([
  'upper-right',
  'lower-right',
  'upper-left',
  'lower-left',
  'right',
  'left',
  'above',
  'below'
] as const);

/** One of the eight positions around a point feature. */
export type GPUPointLabelPosition = (typeof GPU_POINT_LABEL_POSITIONS)[number];

/** Written to chosenPositions for every unplaced, masked, or invalid label. */
export const GPU_POINT_LABEL_NOT_PLACED = 0xffffffff;

const REQUIRED_STATUS_FIELDS = [
  'count',
  'unplacedCount',
  'unresolvedCount',
  'invalidCount',
  'validity',
  'candidateOverflow',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete'
] as const;
const STATUS_FIELDS = [...REQUIRED_STATUS_FIELDS, 'approximation'] as const;
const UNSUPPORTED_STATUS_FIELDS = [
  'overflow',
  'requiredCount',
  'uncertainCount'
] as const satisfies readonly (keyof GPUBoundedResultStatusPort)[];

/** All fields are caller-owned one-row uint32 views. */
export type GPUPointLabelPlacementStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    Exclude<(typeof REQUIRED_STATUS_FIELDS)[number], 'unplacedCount' | 'validity'>
  >
> & {
  /** Number of input label rows without a chosen position, including masked and invalid rows. */
  unplacedCount: GraphDataView<'uint32'>;
  /** One when the encoded parameters and all obstacle boxes are usable. */
  validity: GraphDataView<'uint32'>;
  /** One if any position needed outward rounding or could not be safely encoded. */
  approximation?: GraphDataView<'uint32'>;
};

/** Caller-owned outputs of {@link GPUPointLabelPlacement}, in input row order. */
export type GPUPointLabelPlacementOutput = {
  /** Index into GPU_POINT_LABEL_POSITIONS, or GPU_POINT_LABEL_NOT_PLACED. */
  chosenPositions: GraphDataView<'uint32'>;
  /** [minX, minY, maxX, maxY] in the input frame; four NaNs for each unplaced row. */
  boxes: GraphDataView<'float32x4'>;
  /**
   * count is the number placed. invalidCount counts rejected label and obstacle rows.
   * unresolvedCount counts labels still pending. candidateOverflow indicates excess grid occupancy.
   * Iteration status covers discrete priority rounds. complete certifies the greedy result and
   * its collision/maximality guarantees for eligible positions, accounting for capacity, budget,
   * input validity and representability.
   */
  status: GPUPointLabelPlacementStatus;
};

/** Properties for {@link GPUPointLabelPlacement}. */
export type GPUPointLabelPlacementProps = {
  id?: string;
  /** 'screen' uses x-right/y-down pixels; 'map' uses x-right/y-up planar map units. */
  coordinateUnits: 'screen' | 'map';
  /** Planar only. Use a native unframed context for screen pixels. */
  spatialContext?: GPUSpatialContext;
  /** One x/y point per feature. */
  anchors: GraphDataView<'float32x2'>;
  /** Width and height in the anchor coordinate units; both must be positive and fit in a cell. */
  labelSizes: GraphDataView<'float32x2'>;
  /** Larger finite values win; equal values are ordered by ascending input row. */
  priorities: GraphDataView<'float32'>;
  /** Optional input row selection; nonzero keeps the label. */
  mask?: GraphDataView<'uint32'>;
  /** Optional [minX, minY, maxX, maxY] obstacles, with positive area and each dimension at most one cell side. */
  obstacleBoxes?: GraphDataView<'float32x4'>;
  /** Packed values written by getGPUPointLabelPlacementParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Ordered, unique subset of GPU_POINT_LABEL_POSITIONS; defaults to all eight. */
  candidatePositions?: readonly GPUPointLabelPosition[];
  /** Number of cells per axis. Defaults to 64. */
  gridSize?: number;
  /** Largest permitted number of indexed boxes in one cell. Defaults to 128. */
  maximumCellOccupancy?: number;
  /** Maximum number of priority rounds to execute. Defaults to 32. Zero publishes pending labels. */
  maximumIterations?: number;
  output: GPUPointLabelPlacementOutput;
};

const INPUT_FIELDS = [
  'anchors',
  'labelSizes',
  'priorities',
  'mask',
  'obstacleBoxes',
  'parameters'
] as const;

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
 * Places one axis-aligned label box per point using deterministic parallel priority rounds.
 * Strict interior overlap is forbidden; edges may touch. An optional force step preserves
 * the selected compass side and gap, collision freedom and the higher-priority conflicts
 * that justify rejecting each unplaced label.
 *
 * Per-frame: contents of anchors, labelSizes, priorities, mask, obstacleBoxes and parameters.
 * Compile-time: id, coordinateUnits, spatialContext, all view identities and lengths, optional
 * port presence, candidatePositions, gridSize, maximumCellOccupancy and maximumIterations.
 */
export class GPUPointLabelPlacement implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly inputs: Readonly<
    Pick<GPUPointLabelPlacementProps, (typeof INPUT_FIELDS)[number]>
  >;
  private readonly output: Readonly<GPUPointLabelPlacementOutput>;
  private readonly candidateIndices: readonly number[];
  private readonly verticalSign: number;
  private readonly gridSize: number;
  private readonly maximumCellOccupancy: number;
  private readonly maximumIterations: number;

  constructor(props: GPUPointLabelPlacementProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'coordinateUnits',
      'spatialContext',
      'candidatePositions',
      'gridSize',
      'maximumCellOccupancy',
      'maximumIterations',
      'output'
    ]);
    this.inputs = captureConstructionFields(props, INPUT_FIELDS);
    const id = snapshot.id ?? 'point-label-placement';
    this.id = id;
    validateRequirement(
      id,
      snapshot.candidatePositions === undefined || Array.isArray(snapshot.candidatePositions),
      'candidatePositions must be an ordered array of positions'
    );
    const candidates =
      snapshot.candidatePositions === undefined
        ? GPU_POINT_LABEL_POSITIONS
        : Object.freeze([...snapshot.candidatePositions]);
    validateRequirement(
      id,
      snapshot.output != null,
      'output must contain boxes, chosenPositions and status'
    );
    const output = captureConstructionFields(snapshot.output, [
      'chosenPositions',
      'boxes',
      'status'
    ]);
    validateRequirement(
      id,
      output.status != null,
      'output.status must contain the named uint32 scalar views'
    );
    const suppliedStatusNames = new Set([
      ...Object.getOwnPropertyNames(output.status),
      ...UNSUPPORTED_STATUS_FIELDS.filter(name => name in output.status)
    ]);
    for (const name of suppliedStatusNames) {
      validateRequirement(
        id,
        STATUS_FIELDS.some(field => field === name),
        `output.status.${name} is unsupported; accepted fields are ${STATUS_FIELDS.join(', ')}`
      );
    }
    this.output = Object.freeze({
      ...output,
      status: captureConstructionFields(output.status, STATUS_FIELDS)
    });
    validateRequirement(
      id,
      snapshot.coordinateUnits === 'screen' || snapshot.coordinateUnits === 'map',
      "coordinateUnits must be 'screen' or 'map'"
    );
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, snapshot.spatialContext);
    validateRequirement(
      id,
      snapshot.coordinateUnits === 'map' ||
        (this.spatialContext.frame === undefined &&
          this.spatialContext.units !== 'meters' &&
          this.spatialContext.units !== 'kilometers'),
      'spatialContext must be native and unframed for screen coordinateUnits'
    );
    this.verticalSign = snapshot.coordinateUnits === 'screen' ? -1 : 1;
    validateCapacity(
      id,
      'candidatePositions length',
      candidates.length,
      1,
      GPU_POINT_LABEL_POSITIONS.length
    );
    this.candidateIndices = Object.freeze(
      candidates.map(candidate => GPU_POINT_LABEL_POSITIONS.indexOf(candidate))
    );
    validateRequirement(
      id,
      this.candidateIndices.every(index => index >= 0) &&
        new Set(this.candidateIndices).size === candidates.length,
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
      GPU_POINT_LABEL_PLACEMENT_MAXIMUM_ROUNDS
    );

    const {anchors, labelSizes, priorities, mask, obstacleBoxes, parameters} = this.inputs;
    validateView(id, 'anchors', anchors, 'float32x2');
    const labelCount = anchors.length;
    validateCapacity(
      id,
      'anchors length',
      labelCount,
      0,
      GPU_POINT_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT
    );
    validateView(id, 'labelSizes', labelSizes, 'float32x2', labelCount);
    validateView(id, 'priorities', priorities, 'float32', labelCount);
    if (mask !== undefined) validateView(id, 'mask', mask, 'uint32', labelCount);
    if (obstacleBoxes !== undefined) {
      validateView(id, 'obstacleBoxes', obstacleBoxes, 'float32x4');
      validateCapacity(
        id,
        'obstacleBoxes length',
        obstacleBoxes.length,
        0,
        GPU_POINT_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT
      );
    }
    validateView(
      id,
      'parameters',
      parameters,
      'float32',
      GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH
    );
    validateView(id, 'output.chosenPositions', output.chosenPositions, 'uint32', labelCount);
    validateView(id, 'output.boxes', output.boxes, 'float32x4', labelCount);
    for (const name of REQUIRED_STATUS_FIELDS)
      validateView(id, `output.status.${name}`, this.output.status[name], 'uint32', 1);
    const approximation = this.output.status.approximation;
    if (approximation !== undefined) {
      validateView(id, 'output.status.approximation', approximation, 'uint32', 1);
    }
    const outputViews = this.getOutputViews();
    validateGraphOutputsDisjointFromInputs(id, outputViews, this.inputs);
    const outputBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(outputViews)) {
      const buffer = getGraphViewBufferIdentity(view);
      validateRequirement(
        id,
        !outputBuffers.has(buffer),
        `${name} must use a distinct output buffer from ${outputBuffers.get(buffer)}`
      );
      outputBuffers.set(buffer, name);
    }

    // Includes obstacle retirement, precision publication and the optional refinement dispatches.
    const fixedLocalNodeAllowance = 16;
    const fixedReductions = 6;
    this.estimatedCommandNodeCount =
      fixedLocalNodeAllowance +
      GRID_INDEX_NODE_ALLOWANCE +
      fixedReductions * REDUCTION_NODE_ALLOWANCE +
      this.maximumIterations * (3 + REDUCTION_NODE_ALLOWANCE);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      inputs,
      output,
      gridSize,
      maximumCellOccupancy,
      maximumIterations,
      candidateIndices,
      verticalSign
    } = this;
    const labelCount = inputs.anchors.length;
    const obstacleCount = inputs.obstacleBoxes?.length ?? 0;
    const boxCount = labelCount * candidateIndices.length + obstacleCount;
    const cellCount = gridSize * gridSize;
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...this.getOutputViews()});
    const scratchByteLengths = {
      'candidate and obstacle boxes': Math.max(1, boxCount) * 16,
      'grid positions': Math.max(1, boxCount) * 8,
      'grid IDs and ranks': Math.max(1, boxCount) * 4,
      'grid cell offsets': (cellCount + 1) * 4,
      'refinement proposals': Math.max(1, labelCount) * 16
    };
    for (const [name, byteLength] of Object.entries(scratchByteLengths)) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce input row counts or gridSize'
      );
      validateCapacity(
        id,
        `${name} buffer byteLength`,
        byteLength,
        0,
        graph.device.limits.maxBufferSize
      );
    }
    return getPointLabelPlacementNodes(graph, {
      id,
      inputs,
      output,
      gridSize,
      maximumCellOccupancy,
      maximumIterations,
      candidateIndices,
      verticalSign
    });
  }

  private getOutputViews(): Record<string, GraphDataView> {
    return {
      'output.chosenPositions': this.output.chosenPositions,
      'output.boxes': this.output.boxes,
      ...Object.fromEntries(
        REQUIRED_STATUS_FIELDS.map(name => [`output.status.${name}`, this.output.status[name]])
      ),
      ...(this.output.status.approximation
        ? {'output.status.approximation': this.output.status.approximation}
        : {})
    };
  }
}
