// luma.gl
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
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getRasterBandViews} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {getCrowdAgentStateStride} from './crowd-simulation-kernels';
import {
  CROWD_FIXED_COMMAND_NODE_COUNT,
  CROWD_STEP_COMMAND_NODE_COUNT,
  getCrowdSimulationNodes
} from './crowd-simulation-nodes';
import {
  CROWD_INDEX_COMMAND_NODE_ALLOWANCE,
  CROWD_SIMULATION_ID,
  getCrowdGridAffine,
  validateCrowdDestinationCount,
  validateCrowdGridCRS,
  type CrowdGridAffine,
  GPU_CROWD_SIMULATION_MAXIMUM_AGENT_COUNT,
  GPU_CROWD_SIMULATION_MAXIMUM_STEPS,
  GPU_CROWD_SIMULATION_PARAMETER_LENGTH
} from './crowd-simulation-parameters';

/** Named caller-owned scalar uint32 outputs, overwritten on each encoding. */
export type GPUCrowdSimulationStatus = Required<
  GPUApproximationStatusPort &
    GPUCandidateStatusPort &
    GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
> & {
  /** Steps executed before the horizon or the last live agent's arrival. */
  stepCount: GraphDataView<'uint32'>;
};

export type GPUCrowdSimulationOutput = {
  /** Agent positions and velocities in input row order and the input planar frame. */
  positions: GraphDataView<'float32x2'>;
  velocities: GraphDataView<'float32x2'>;
  /** Agent validity. Invalid rows have NaN positions and velocities. */
  validity: GraphDataView<'uint32'>;
  /** One for an agent that reached its goal at initialization or within the horizon. */
  arrived: GraphDataView<'uint32'>;
  /** Number of unique valid agents that arrived, including those already within tolerance. */
  arrivalCount: GraphDataView<'uint32'>;
  density: {
    /** Final non-arrived agents per square native unit, in grid affine row order. */
    values: GraphDataView<'float32'>;
    /** One where any supplied destination can traverse. Closed cells have NaN density. */
    validity: GraphDataView<'uint32'>;
  };
  status: GPUCrowdSimulationStatus;
};

/** Packed navigation for explicit destination selection, with one whole grid per destination. */
export type CrowdNavigationStack<Value, Row> = {
  kind: 'destination-stack';
  /** Number of fields (1–16), up to 4,194,304 total cells. */
  count: number;
  /** One uint32 field row per agent. Rows outside [0, count) invalidate the agent. */
  agentDestinationRows: Row;
  /** Nonnegative, unscaled float32 costs, in destination order then affine cell order. */
  values: Value;
  /** Optional uint32 flags in the same order as values. Zero or a nonfinite cost closes a cell. */
  validity?: Row;
};

export type GPUCrowdSimulationProps = {
  id?: string;
  /** Affine of the shared, planar, axis-aligned square-cell raster grid. */
  grid: GPURasterMetadata;
  /** Native planar distances and areas from the affine. */
  cellSizeMode?: 'uniform';
  /** Planar native metric. Positions, goals, velocities and the affine share a coordinate frame. */
  spatialContext?: GPUSpatialContext;
  positions: GraphDataView<'float32x2'>;
  velocities: GraphDataView<'float32x2'>;
  goals: GraphDataView<'float32x2'>;
  /** An identity-calibrated shared raster band or a packed stack of destination-specific costs. */
  navigation:
    | GPURasterBufferBand<'float32'>
    | CrowdNavigationStack<GraphDataView<'float32'>, GraphDataView<'uint32'>>;
  /** Nonzero traversable, zero blocked. Use identity calibration and zero for no-data. */
  passability: GPURasterBufferBand<'uint32'>;
  /** Float32 record from getGPUCrowdSimulationParameterValues, in a GPUParameterBuffer. */
  parameters: GraphDataView<'float32'>;
  /** Upper time horizon in steps, including zero for initial-state diagnostics. */
  maximumSteps: number;
  output: GPUCrowdSimulationOutput;
};

/** Validated kernel ports in a common packed layout. @internal */
export type CrowdSimulationNodeProps = Omit<GPUCrowdSimulationProps, 'navigation'> & {
  navigation: {
    values: GraphDataView<'float32'>;
    validity?: GraphDataView<'uint32'>;
  };
  destinations?: Pick<
    CrowdNavigationStack<GraphDataView<'float32'>, GraphDataView<'uint32'>>,
    'count' | 'agentDestinationRows'
  >;
};

export const CROWD_STATUS_KEYS = [
  'stepCount',
  'invalidCount',
  'unresolvedCount',
  'candidateOverflow',
  'complete',
  'approximation'
] as const;

/**
 * Evolves point pedestrians over shared or destination-specific travel-time or cost fields.
 * The steepest downhill difference along each raster axis supplies steering. A linear speed-density
 * diagram and local repulsion constrain movement, and a swept wall test and axis fallback keep
 * paths in open cells.
 * Once an agent reaches its goal it stops, and it is removed from neighbor queries and density.
 * All live agents share occupancy and neighbor queries, regardless of destination. The selected
 * field governs cell traversability for an agent, together with the common passability band.
 * The GPU skips movement and indexing once no live agents remain.
 *
 * Per-frame: every input view's contents. Compile-time: view shapes and bindings, band metadata,
 * destination count, grid shape, affine and coordinate model, and the maximumSteps horizon.
 * Each encoding starts from its supplied positions and velocities, with fresh arrival counts
 * and diagnostics. Output buffers belong to the caller and must be distinct from inputs and
 * one another.
 *
 * `invalidCount` counts rejected agents, `unresolvedCount` counts valid agents still moving or
 * waiting at the end, and `candidateOverflow` records any visited bucket that exceeded the force
 * budget. `complete` certifies the fixed-horizon result for all input agents without crowd
 * candidate loss, regardless of whether they arrived. `approximation` is one for a valid parameter
 * record because the discrete force model approximates pedestrian dynamics. Collision-free agent
 * trajectories are outside this model's guarantees. Wall tests apply to agent centers.
 */
export class GPUCrowdSimulation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<CrowdSimulationNodeProps>;
  private readonly affine: CrowdGridAffine;

  constructor(props: GPUCrowdSimulationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'spatialContext',
      'positions',
      'velocities',
      'goals',
      'navigation',
      'passability',
      'parameters',
      'maximumSteps',
      'output'
    ]);
    const id = captured.id ?? CROWD_SIMULATION_ID;
    this.id = id;
    const {grid, affine} = captureCrowdGrid(id, captured.grid);
    const spatialContext = validateCrowdOptions(id, captured);
    validateCrowdGridCRS(id, grid, spatialContext.frame);
    this.affine = affine;
    const {positions, velocities, goals, parameters} = captured;
    validateSinglePackedView(positions, ['float32x2'], `${id} positions`, id);
    const agentCount = positions.length;
    validateCrowdAgentCount(id, agentCount);
    validateCrowdView(id, 'velocities', velocities, 'float32x2', agentCount);
    validateCrowdView(id, 'goals', goals, 'float32x2', agentCount);
    validateCrowdView(
      id,
      'parameters',
      parameters,
      'float32',
      GPU_CROWD_SIMULATION_PARAMETER_LENGTH
    );
    const cellCount = grid.width * grid.height;
    const inputNavigation = captured.navigation;
    let navigation: CrowdSimulationNodeProps['navigation'];
    let destinations: CrowdSimulationNodeProps['destinations'] = undefined;
    if (inputNavigation && typeof inputNavigation === 'object' && 'kind' in inputNavigation) {
      const stack = captureCrowdNavigationStack(id, inputNavigation, cellCount);
      const navigationCellCount = cellCount * stack.count;
      validateCrowdView(
        id,
        'navigation.agentDestinationRows',
        stack.agentDestinationRows,
        'uint32',
        agentCount
      );
      validateCrowdView(id, 'navigation.values', stack.values, 'float32', navigationCellCount);
      if (stack.validity !== undefined) {
        validateCrowdView(id, 'navigation.validity', stack.validity, 'uint32', navigationCellCount);
      }
      navigation = {values: stack.values, validity: stack.validity};
      destinations = {count: stack.count, agentDestinationRows: stack.agentDestinationRows};
    } else {
      const band = captureCrowdBand(id, 'navigation', inputNavigation, 'float32', cellCount);
      navigation = {values: band.storage.values, validity: band.validity};
    }
    const passability = captureCrowdBand(
      id,
      'passability',
      captured.passability,
      'uint32',
      cellCount
    );

    validateRequirement(
      id,
      captured.output != null,
      'output must supply agent, density and status views'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'positions',
      'velocities',
      'validity',
      'arrived',
      'arrivalCount',
      'density',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.density != null,
      'output.density must supply values and validity'
    );
    const density = captureConstructionFields(outputFields.density, ['values', 'validity']);
    validateCrowdStatus(id, outputFields.status);
    const status = captureConstructionFields(outputFields.status, CROWD_STATUS_KEYS);
    const output = {...outputFields, density, status};
    validateCrowdView(id, 'output.positions', output.positions, 'float32x2', agentCount);
    validateCrowdView(id, 'output.velocities', output.velocities, 'float32x2', agentCount);
    validateCrowdView(id, 'output.validity', output.validity, 'uint32', agentCount);
    validateCrowdView(id, 'output.arrived', output.arrived, 'uint32', agentCount);
    validateCrowdView(id, 'output.arrivalCount', output.arrivalCount, 'uint32', 1);
    validateCrowdView(id, 'output.density.values', density.values, 'float32', cellCount);
    validateCrowdView(id, 'output.density.validity', density.validity, 'uint32', cellCount);
    for (const name of CROWD_STATUS_KEYS) {
      validateCrowdView(id, `output.status.${name}`, status[name], 'uint32', 1);
    }
    this.props = {
      grid,
      positions,
      velocities,
      goals,
      parameters,
      navigation,
      destinations,
      passability,
      output,
      maximumSteps: captured.maximumSteps
    };
    const usedBuffers = new Map<object, string>();
    for (const view of getCrowdInputViews(this.props)) {
      usedBuffers.set(getGraphViewBufferIdentity(view), 'an input');
    }
    for (const [name, view] of Object.entries(getCrowdOutputViews(output))) {
      const identity = getGraphViewBufferIdentity(view);
      const previous = usedBuffers.get(identity);
      validateRequirement(
        id,
        previous === undefined,
        `output.${name} must use a distinct buffer from ${previous}`
      );
      usedBuffers.set(identity, `output.${name}`);
    }
    const stepCount = agentCount === 0 ? 0 : captured.maximumSteps;
    this.estimatedCommandNodeCount =
      CROWD_FIXED_COMMAND_NODE_COUNT +
      stepCount * (CROWD_INDEX_COMMAND_NODE_ALLOWANCE + CROWD_STEP_COMMAND_NODE_COUNT);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const agentCount = props.positions.length;
    const cellCount = props.grid.width * props.grid.height;
    const destinationCount = props.destinations?.count ?? 1;
    const views = [
      ...getCrowdInputViews(props),
      ...Object.values(getCrowdOutputViews(props.output))
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(
      graph,
      id,
      views.filter(view => view.length > 0),
      {
        'agent state':
          agentCount * getCrowdAgentStateStride(destinationCount) * Float32Array.BYTES_PER_ELEMENT,
        navigation: cellCount * destinationCount * Float32Array.BYTES_PER_ELEMENT,
        occupancy: cellCount * Uint32Array.BYTES_PER_ELEMENT,
        'grid index offsets':
          agentCount > 0 && props.maximumSteps > 0
            ? (cellCount + 1) * Uint32Array.BYTES_PER_ELEMENT
            : 0
      }
    );
    return getCrowdSimulationNodes(graph, id, props, this.affine);
  }
}

/** Captures the destination stack layout shared by both graph forms. @internal */
export function captureCrowdNavigationStack<Value, Row>(
  id: string,
  navigation: CrowdNavigationStack<Value, Row>,
  cellCount: number
): Readonly<CrowdNavigationStack<Value, Row>> {
  const captured = captureConstructionFields(navigation, [
    'kind',
    'count',
    'agentDestinationRows',
    'values',
    'validity'
  ]);
  validateRequirement(
    id,
    captured.kind === 'destination-stack',
    "navigation.kind must be 'destination-stack' for a packed destination stack"
  );
  validateCrowdDestinationCount(id, captured.count, cellCount);
  return captured;
}

/** Captures the declared grid fields before inspecting the affine. @internal */
export function captureCrowdGrid(
  id: string,
  grid: GPURasterMetadata
): {grid: GPURasterMetadata; affine: CrowdGridAffine} {
  validateRequirement(id, grid != null, 'grid must supply raster metadata');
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
    'grid.affine must contain six finite values'
  );
  const snapshot = snapshotRasterGrid(gridFields);
  return {grid: snapshot, affine: getCrowdGridAffine(id, snapshot)};
}

/** Validates values shared by both graph forms. @internal */
export function validateCrowdOptions(
  id: string,
  props: Pick<GPUCrowdSimulationProps, 'maximumSteps' | 'cellSizeMode' | 'spatialContext'>
): GPUSpatialContext {
  validateCapacity(id, 'maximumSteps', props.maximumSteps, 0, GPU_CROWD_SIMULATION_MAXIMUM_STEPS);
  validateRequirement(
    id,
    (props.cellSizeMode ?? 'uniform') === 'uniform',
    "cellSizeMode must be 'uniform' for planar ground distances"
  );
  return resolveGPUSpatialContext(`${id} spatialContext`, props.spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['native'],
    measure: 'distance'
  });
}

/** Validates the row count shared by all agent views. @internal */
export function validateCrowdAgentCount(id: string, count: number): void {
  validateCapacity(
    id,
    'agent count (positions.length)',
    count,
    0,
    GPU_CROWD_SIMULATION_MAXIMUM_AGENT_COUNT
  );
}

/** Rejects unsupported writable fields before reading status view identities. @internal */
export function validateCrowdStatus(id: string, status: object): void {
  validateRequirement(
    id,
    status != null,
    'output.status must supply the six uint32 status scalars'
  );
  validateStatusFields(
    id,
    status,
    CROWD_STATUS_KEYS,
    () => `output.status accepts only ${CROWD_STATUS_KEYS.join(', ')}`
  );
}

type CrowdBandFormat = 'float32' | 'uint32';

/** Validates calibration and no-data conventions for either port representation. @internal */
export function validateCrowdBandMetadata(
  id: string,
  name: string,
  band: {id: string; format: string; scale?: number; offset?: number; noDataValue?: number},
  format: CrowdBandFormat
): void {
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    `${name}.id must be nonempty`
  );
  validateRequirement(id, band.format === format, `${name}.format must be ${format}`);
  validateRequirement(
    id,
    (band.scale ?? 1) === 1 && (band.offset ?? 0) === 0,
    `${name} must use identity calibration (scale 1 and offset 0)`
  );
  validateRequirement(
    id,
    band.noDataValue === undefined ||
      (format === 'float32' ? Number.isNaN(band.noDataValue) : band.noDataValue === 0),
    `${name}.noDataValue must be absent or ${format === 'float32' ? 'NaN' : 'zero'}`
  );
}

function captureCrowdBand<Format extends CrowdBandFormat>(
  id: string,
  name: string,
  band: GPURasterBufferBand<Format>,
  format: Format,
  cellCount: number
): GPURasterBufferBand<Format> {
  validateRequirement(id, band != null, `${name} must supply a ${format} buffer band`);
  const captured = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateCrowdBandMetadata(id, name, captured, format);
  const storage =
    captured.storage && captureConstructionFields(captured.storage, ['kind', 'values']);
  validateRequirement(
    id,
    storage?.kind === 'buffer',
    `${name}.storage must use ${format} buffer storage`
  );
  validateCrowdView(id, `${name}.storage.values`, storage.values, format, cellCount);
  if (captured.validity !== undefined) {
    validateCrowdView(id, `${name}.validity`, captured.validity, 'uint32', cellCount);
  }
  // Format and storage.values have both been checked against the same format above.
  return {...captured, storage} as GPURasterBufferBand<Format>;
}

function validateCrowdView(
  id: string,
  name: string,
  view: GraphDataView,
  format: CrowdBandFormat | 'float32x2',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}

function getCrowdInputViews(props: CrowdSimulationNodeProps): GraphDataView[] {
  return [
    props.positions,
    props.velocities,
    props.goals,
    props.parameters,
    ...(props.destinations ? [props.destinations.agentDestinationRows] : []),
    props.navigation.values,
    ...(props.navigation.validity ? [props.navigation.validity] : []),
    ...getRasterBandViews(props.passability)
  ];
}

function getCrowdOutputViews(output: GPUCrowdSimulationOutput): Record<string, GraphDataView> {
  return {
    positions: output.positions,
    velocities: output.velocities,
    validity: output.validity,
    arrived: output.arrived,
    arrivalCount: output.arrivalCount,
    'density.values': output.density.values,
    'density.validity': output.density.validity,
    ...Object.fromEntries(CROWD_STATUS_KEYS.map(name => [`status.${name}`, output.status[name]]))
  };
}
