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
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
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
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {snapshotPersistenceGrid} from '../scalar-field-persistence/gpu-scalar-field-persistence';
import {GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT} from '../scalar-field-persistence/scalar-field-persistence-parameters';
import {getCleanupComponentNodeCount} from './segmentation-topology-cleanup-components';
import {getSegmentationTopologyCleanupNodes} from './segmentation-topology-cleanup-nodes';
import {
  DEFAULT_CLEANUP_ITERATIONS,
  GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH,
  MAXIMUM_CLEANUP_ITERATIONS,
  SEGMENTATION_TOPOLOGY_CLEANUP_ID,
  snapshotForbiddenAdjacencies,
  type GPUSegmentationTopologyAdjacency
} from './segmentation-topology-cleanup-parameters';

export const CLEANUP_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete'
] as const;

/** The dual filtration uses the existing persistence cap, including the one-cell halo. */
export const GPU_SEGMENTATION_TOPOLOGY_CLEANUP_MAXIMUM_PADDED_CELL_COUNT =
  GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT;

// Covers both persistence graphs at the inherited grid cap (each under 2,304 nodes).
const PERSISTENCE_COMMAND_NODE_ALLOWANCE = 4608;
const CLEANUP_FIXED_NODE_ALLOWANCE = 40;

/** One packed uint32 per flag or count. */
export type GPUSegmentationTopologyCleanupStatus = Required<
  GPUCompletenessStatusPort & GPUIterationStatusPort
>;

/** Caller-owned planes with the input grid's dimensions and row order. */
export type GPUSegmentationTopologyCleanupOutput = {
  /** Foreground class, zero for background, or 0xffffffff for missing. */
  classes: GraphDataView<'uint32'>;
  /** Original instance ID, zero for background, or 0xffffffff for missing. */
  instanceIds: GraphDataView<'uint32'>;
  /** One where the input observation participated, including valid background. */
  validity: GraphDataView<'uint32'>;
  status: GPUSegmentationTopologyCleanupStatus;
};

export type GPUSegmentationTopologyCleanupProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Buffer-backed float32 foreground probability. Samples must be zero or normal in [0, 1]. */
  probability: GPURasterBufferBand<'float32'>;
  /** Foreground class proposals, one packed uint32 per cell. Zero and 0xffffffff are missing proposals. */
  classes: GraphDataView<'uint32'>;
  /** Instance proposals, one packed uint32 per cell. Foreground IDs are in [1, instanceCount]. */
  instanceIds: GraphDataView<'uint32'>;
  /** Upper bound on instance IDs and length of the per-instance scratch, 1 through grid cell count. */
  instanceCount: number;
  /** At most 32 named, unordered foreground class pairs. */
  forbiddenAdjacencies?: readonly GPUSegmentationTopologyAdjacency[];
  /** Budget for each of the four component solvers, 1–64. Defaults to 32. */
  maximumIterations?: number;
  /** Two per-frame float32 words, packed by getGPUSegmentationTopologyCleanupParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUSegmentationTopologyCleanupOutput;
};

/**
 * Cleans a single raster segmentation by foreground and dual-background H0 persistence.
 *
 * Per-frame: contents of the probability and validity band views, both proposal views and
 * parameters. Compile-time: id, grid, identity band calibration and nodata, instanceCount,
 * maximumIterations, forbiddenAdjacencies, optional validity presence and all view layouts.
 *
 * The foreground cut is inclusive, uses four neighbors, and requires a valid class and instance
 * proposal. Finite persistence strictly below the cutoff cancels an initial cut component;
 * essential components survive. Nodata and malformed foreground proposals are barriers.
 *
 * Each forbidden four-edge contact clears its lower-probability endpoint to neutral background.
 * Equal scores clear the larger row-major index. Edges are evaluated against the same snapshot.
 * Each instance then keeps its largest four-connected piece, with ties going to the smallest
 * row-major root.
 *
 * Background persistence is evaluated on the pruned mask with eight neighbors and an exterior
 * halo. Removed foreground samples enter at the greatest supported level below the cut, or
 * at the negative minimum normal value for a zero cut. Holes touching missing cells are
 * preserved. Each four-connected piece of a short-lived hole takes both labels from its
 * earliest surviving four-edge donor whose class is permitted along the entire piece boundary.
 *
 * Status.complete certifies the final mask, including compatible fills for every eligible hole.
 * Status.converged covers the component solvers; iterationCount is their greatest executed
 * round count. A failed foreground solve leaves the original cut for adjacency and instance
 * cleanup. An exhausted instance solve leaves the adjacency result. An exhausted background
 * or repair solve leaves the pruned mask. A missing compatible donor clears complete.
 * Invalid parameters yield all missing cells and execute zero component rounds.
 */
export class GPUSegmentationTopologyCleanup implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Required<GPUSegmentationTopologyCleanupProps>;
  private readonly paddedGrid: GPURasterMetadata;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(inputProps: GPUSegmentationTopologyCleanupProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'probability',
      'classes',
      'instanceIds',
      'instanceCount',
      'forbiddenAdjacencies',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = props.id ?? SEGMENTATION_TOPOLOGY_CLEANUP_ID;
    const {grid, cellCount, paddedGrid, instanceCount, maximumIterations, forbiddenAdjacencies} =
      snapshotCleanupShape(id, props);
    const probability = snapshotCleanupProbability(id, props.probability);

    validateRequirement(
      id,
      props.output != null && typeof props.output === 'object',
      'output must provide classes, instanceIds, validity and status'
    );
    const output = captureConstructionFields(props.output, [
      'classes',
      'instanceIds',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status != null && typeof output.status === 'object',
      'output.status must provide iterationCount, converged, iterationLimitReached and complete'
    );
    const status = captureWritableStatusFields(id, output.status, CLEANUP_STATUS_FIELDS);
    const inputs = {
      'probability.storage.values': probability.storage.values,
      'probability.validity': probability.validity,
      classes: props.classes,
      instanceIds: props.instanceIds,
      parameters: props.parameters
    };
    const outputs = {
      'output.classes': output.classes,
      'output.instanceIds': output.instanceIds,
      'output.validity': output.validity,
      'output.status.iterationCount': status.iterationCount,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached,
      'output.status.complete': status.complete
    };
    for (const [path, view, format, length] of [
      ['probability.storage.values', probability.storage.values, 'float32', cellCount],
      ...(probability.validity === undefined
        ? []
        : [['probability.validity', probability.validity, 'uint32', cellCount] as const]),
      ['classes', props.classes, 'uint32', cellCount],
      ['instanceIds', props.instanceIds, 'uint32', cellCount],
      [
        'parameters',
        props.parameters,
        'float32',
        GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH
      ],
      ...Object.entries(outputs).map(
        ([path, view]) =>
          [path, view, 'uint32', path.startsWith('output.status.') ? 1 : cellCount] as const
      )
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${path}`, id);
      validateViewLength(id, path, view, length);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateRasterWritableDispatches(id, [], Object.values(outputs), [
      {inputs: [], outputs: [output.classes, output.instanceIds]},
      {inputs: [], outputs: Object.values(status)}
    ]);

    this.id = id;
    this.props = {
      ...props,
      id,
      grid,
      probability,
      instanceCount,
      maximumIterations,
      forbiddenAdjacencies,
      output: {...output, status}
    };
    this.paddedGrid = paddedGrid;
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    this.estimatedCommandNodeCount =
      PERSISTENCE_COMMAND_NODE_ALLOWANCE +
      CLEANUP_FIXED_NODE_ALLOWANCE +
      4 * getCleanupComponentNodeCount(maximumIterations);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, paddedGrid, views} = this;
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
    const {limits} = graph.device;
    validateMaximumCount(
      id,
      'storage bindings per shader stage',
      8,
      limits.maxStorageBuffersPerShaderStage
    );
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= 256 && limits.maxComputeInvocationsPerWorkgroup >= 256,
      'device must support a 256-thread linear workgroup'
    );
    const paddedCellCount = paddedGrid.width * paddedGrid.height;
    validateRasterStorageBindings(graph, id, views, {
      // Five tree nodes per padded cell, each with two uint32 children.
      'padded persistence merge tree': paddedCellCount * 5 * 2 * Uint32Array.BYTES_PER_ELEMENT,
      'instance selection': props.instanceCount * Uint32Array.BYTES_PER_ELEMENT
    });
    return getSegmentationTopologyCleanupNodes(graph, props, paddedGrid);
  }
}

/** Validates shape and snapshots rule metadata without requiring GPU views. @internal */
export function snapshotCleanupShape(
  id: string,
  props: Pick<
    GPUSegmentationTopologyCleanupProps,
    'grid' | 'instanceCount' | 'maximumIterations' | 'forbiddenAdjacencies'
  >
) {
  validateRequirement(
    id,
    props.grid != null && typeof props.grid === 'object',
    'grid must be raster metadata'
  );
  const metadata = captureConstructionFields(props.grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'level',
    'levelZeroOrigin'
  ]);
  const {pixelInterpretation, level, levelZeroOrigin} = metadata;
  validateRequirement(
    id,
    pixelInterpretation === 'area' || pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  if (level !== undefined) validateCapacity(id, 'grid.level', level, 0, Number.MAX_SAFE_INTEGER);
  validateRequirement(
    id,
    levelZeroOrigin === undefined ||
      (Array.isArray(levelZeroOrigin) &&
        levelZeroOrigin.length === 2 &&
        Array.from(levelZeroOrigin).every(Number.isFinite)),
    'grid.levelZeroOrigin must contain two finite coordinates'
  );
  const {grid, cellCount} = snapshotPersistenceGrid(id, metadata);
  const paddedGrid: GPURasterMetadata = {
    width: grid.width + 2,
    height: grid.height + 2,
    // This synthetic lattice is only used for index adjacency. Published planes use grid.
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  validateCapacity(
    id,
    '(grid.width + 2) * (grid.height + 2)',
    paddedGrid.width * paddedGrid.height,
    1,
    GPU_SEGMENTATION_TOPOLOGY_CLEANUP_MAXIMUM_PADDED_CELL_COUNT
  );
  const instanceCount = props.instanceCount;
  validateCapacity(id, 'instanceCount', instanceCount, 1, cellCount);
  const maximumIterations = props.maximumIterations ?? DEFAULT_CLEANUP_ITERATIONS;
  validateCapacity(id, 'maximumIterations', maximumIterations, 1, MAXIMUM_CLEANUP_ITERATIONS);
  return {
    grid,
    paddedGrid,
    cellCount,
    instanceCount,
    maximumIterations,
    forbiddenAdjacencies: snapshotForbiddenAdjacencies(id, props.forbiddenAdjacencies)
  };
}

/** Captures normalized probability metadata for both public forms. @internal */
export function snapshotCleanupProbability<Value, Validity>(
  id: string,
  band: Pick<
    GPURasterBufferBand<'float32'>,
    'id' | 'format' | 'scale' | 'offset' | 'noDataValue'
  > & {
    storage: {kind: 'buffer'; values: Value};
    validity?: Validity;
  }
) {
  validateRequirement(
    id,
    band != null && typeof band === 'object',
    'probability must be a raster band'
  );
  const captured = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    typeof captured.id === 'string' && captured.id.length > 0,
    'probability.id must be nonempty'
  );
  validateRequirement(id, captured.format === 'float32', 'probability.format must be float32');
  validateRequirement(
    id,
    captured.storage?.kind === 'buffer',
    'probability.storage.kind must be buffer'
  );
  validateRequirement(
    id,
    (captured.scale ?? 1) === 1 && (captured.offset ?? 0) === 0,
    'probability.scale and probability.offset must be 1 and 0'
  );
  if (captured.noDataValue !== undefined && !Number.isNaN(captured.noDataValue)) {
    validateFiniteNumber(id, 'probability.noDataValue', captured.noDataValue);
  }
  return {
    ...captured,
    storage: captureConstructionFields(captured.storage, ['kind', 'values'])
  };
}
