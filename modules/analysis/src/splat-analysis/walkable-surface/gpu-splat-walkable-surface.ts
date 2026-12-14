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
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  COMPONENT_WORKGROUP_SIZE,
  DEFAULT_COMPONENT_ITERATIONS,
  getComponentFlattenPassCount,
  MAXIMUM_COMPONENT_ITERATIONS
} from '../../analysis-core/kernels/raster-component-forest';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from '../operations/splat-scene';
import {getSplatWalkableSurfaceNodes} from './splat-walkable-surface-nodes';
import {
  GPU_SPLAT_WALKABLE_SURFACE_LATTICE_PARAMETER_LENGTH,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_CAPSULES,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_COLLISION_PAIRS,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_REACH_CELLS,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_SCENE_ROWS,
  GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH,
  packSplatWalkableLattice,
  packSplatWalkableSurfaceParameters,
  PREPARED_SPLAT_WORD_COUNT,
  snapshotSplatWalkableGrid,
  SPLAT_WALKABLE_SURFACE_ID,
  validateSplatWalkableGridShape,
  WALKABLE_VOXEL_WORD_COUNT,
  type GPUSplatWalkableSurfaceSettings
} from './splat-walkable-surface-parameters';

const STATUS_FIELDS = [
  'invalidCount',
  'unresolvedCount',
  'candidateOverflow',
  'approximation',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete'
] as const;
const COLLISION_STATUS_FIELDS = ['invalidCount', 'unresolvedCount', 'complete'] as const;
const OUTPUT_FIELDS = ['occupancy', 'elevation', 'slowness', 'validity', 'regionLabels'] as const;

// Up to 11 raster stages, three hierarchical reductions at up to eight nodes each,
// and one parameter upload for the affine plus one for optional fallback frame settings.
const RASTER_COMMAND_ALLOWANCE = 37;
// Up to eight capsule stages including the segmented max and two eight-node scalar reductions.
const COLLISION_COMMAND_ALLOWANCE = 24;

export type GPUSplatWalkableSurfaceStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>
>;

export type GPUSplatWalkableSurfaceCollisionStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof COLLISION_STATUS_FIELDS)[number]>
>;

/** Packed upright capsules in the same local meter frame as the scene. */
export type GPUSplatWalkableSurfaceCapsules = {
  /** Explicit opt-in to a bounded exhaustive test over all splat/capsule pairs. */
  search: 'exhaustive';
  /** Midpoints of the vertical centerline segments. */
  positions: GraphDataView<'float32x3'>;
  /** Positive sphere radii, in meters. */
  radii: GraphDataView<'float32'>;
  /** Half-lengths of the centerline segments in meters, zero for a sphere. */
  halfLengths: GraphDataView<'float32'>;
};

export type GPUSplatWalkableSurfaceCollisionOutput = {
  /** One for a collision or an unresolved decision. Zero for an invalid pose. Consult validity. */
  collides: GraphDataView<'uint32'>;
  /** One for an eligible query with a resolved decision against every eligible scene row. */
  validity: GraphDataView<'uint32'>;
  /** Invalid query rows, unresolved otherwise-valid query rows, and their completeness flag. */
  status: GPUSplatWalkableSurfaceCollisionStatus;
};

/** Caller-owned packed raster fields, optional query results and one-row status views. */
export type GPUSplatWalkableSurfaceOutput = {
  /** 0 or 1, at column + width * (row + height * layer), low to high. */
  occupancy: GraphDataView<'uint32'>;
  /** Selected floor height in meters, or NaN where validity is zero. */
  elevation: GraphDataView<'float32'>;
  /** Flat slowness divided by the selected upward normal's Z cosine, or NaN on a barrier. */
  slowness: GraphDataView<'float32'>;
  /** One for a walkable cell. Use directly as the validity of the slowness raster band. */
  validity: GraphDataView<'uint32'>;
  /** Four-connected minimum-cell labels, or 0xffffffff for barriers. */
  regionLabels: GraphDataView<'uint32'>;
  collisions?: GPUSplatWalkableSurfaceCollisionOutput;
  /**
   * invalidCount counts malformed unmasked splats. unresolvedCount counts eligible splats
   * outside the supported numeric domain. candidateOverflow flags clipped horizontal reach.
   * approximation is one for the sampled raster model. Iteration words describe region
   * labelling. complete covers the raster and any requested capsule decisions.
   */
  status: GPUSplatWalkableSurfaceStatus;
};

export type GPUSplatWalkableSurfaceProps = GPUSplatWalkableSurfaceSettings & {
  id?: string;
  scene: GPUSplatScene;
  /** Axis-aligned raster with signed pixel strides, in a local Cartesian meter frame. */
  grid: GPURasterMetadata;
  /** Elevation of the lower boundary of layer zero, in meters. */
  minimumElevation: number;
  /** Thickness of each horizontal layer, in meters. */
  layerHeight: number;
  layerCount: number;
  /** Overrides frame settings. Upload words from getGPUSplatWalkableSurfaceParameterValues. */
  parameters?: GraphDataView<'float32'>;
  /**
   * Overrides affine and vertical lattice values. Upload words from
   * getGPUSplatWalkableSurfaceLatticeParameterValues. Dimensions and layer count stay fixed.
   */
  latticeParameters?: GraphDataView<'float32'>;
  /** Native planar meters with +Z up. Defaults to that convention. */
  spatialContext?: GPUSpatialContext;
  /** Maximum horizontal reach in pixel centers from a splat's nearest pixel. Defaults to 8. */
  maximumReachCells?: number;
  /** Region solver budget, 1–1024, default 32. */
  maximumIterations?: number;
  capsules?: GPUSplatWalkableSurfaceCapsules;
  output: GPUSplatWalkableSurfaceOutput;
};

export type SplatWalkableSurfacePlan = {
  id: string;
  scene: GPUSplatScene;
  grid: GPURasterMetadata;
  latticeValues: Float32Array | GraphDataView<'float32'>;
  regionInput: GPURasterBufferBand<'uint32'>;
  frameValues: Float32Array | GraphDataView<'float32'>;
  cellCount: number;
  layerCount: number;
  maximumReachCells: number;
  maximumIterations: number;
  capsules?: GPUSplatWalkableSurfaceCapsules;
  output: GPUSplatWalkableSurfaceOutput;
};

/**
 * Slices sigma-level Gaussian ellipsoids along vertical lines through the raster's pixel centers.
 * The resulting intervals mark intersected height layers. In each occupied layer the highest
 * endpoint supplies the surface normal and the first occupied bottom above it bounds headroom.
 * The lowest eligible upward floor in each column wins. If an axial neighbor also has a selected
 * floor and their heights differ by more than maximumStepHeight, both columns become barriers.
 * Four-connected components and the slowness raster use that same mask.
 *
 * This is a sampled 2.5D model. Headroom bounds and cosine are quantized to 16 bits within each
 * layer. Floor elevations and step comparisons use the full float32 surface heights.
 * Thin obstacles between column centers can be missed, and separate floors within the same layer
 * collapse to one top. An explicit floor elevation range can select one deck per submission.
 * Supply a calibrated and floater-filtered scene, using scene.mask to exclude unwanted rows.
 * Missing headroom beyond the top of the grid is treated as blocked. A scene row with a numerical
 * or reach failure withholds the navigable floor and slowness rasters for that frame; the partial
 * sampled occupancy remains available. The region labels can be partial on solver budget exit.
 *
 * Optional collision queries use the original ellipsoids and the vertical segment swept by a
 * Euclidean sphere. They cover the full eligible scene, including geometry outside the raster.
 * Numerical ambiguity conservatively marks a collision and clears the query's validity.
 *
 * Compile-time: id, spatialContext, raster dimensions, layerCount, metadata for the connected
 * component pass, maximumReachCells, maximumIterations, capsule search mode, and port
 * identities/shapes. Per-frame: scene and capsule contents, threshold parameters and lattice
 * parameters. When replaying a different affine, downstream raster consumers need its matching
 * metadata or parameter values.
 */
export class GPUSplatWalkableSurface implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: SplatWalkableSurfacePlan;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUSplatWalkableSurfaceProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'scene',
      'grid',
      'minimumElevation',
      'layerHeight',
      'layerCount',
      'parameters',
      'latticeParameters',
      'spatialContext',
      'maximumReachCells',
      'maximumIterations',
      'capsules',
      'output',
      'sigmaLevel',
      'minimumOpacity',
      'maximumSlopeDegrees',
      'maximumStepHeight',
      'minimumHeadroom',
      'flatSlowness',
      'minimumFloorElevation',
      'maximumFloorElevation'
    ]);
    const id = captured.id ?? SPLAT_WALKABLE_SURFACE_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      captured.spatialContext ?? {coordinateSpace: 'planar', metric: 'native', units: 'meters'},
      {coordinateSpaces: ['planar'], metrics: ['native'], units: ['meters'], measure: 'distance'}
    );
    validateRequirement(
      id,
      this.spatialContext.units === 'meters',
      'spatialContext.units must be meters'
    );
    const grid = snapshotSplatWalkableGrid(id, captured.grid);
    const {minimumElevation, layerHeight, layerCount, parameters, latticeParameters} = captured;
    const cellCount = validateSplatWalkableGridShape(id, grid, layerCount);
    const fallbackLattice = packSplatWalkableLattice(
      id,
      grid,
      minimumElevation,
      layerHeight,
      layerCount
    );
    if (latticeParameters !== undefined) {
      validatePackedRows(
        id,
        'latticeParameters',
        latticeParameters,
        'float32',
        GPU_SPLAT_WALKABLE_SURFACE_LATTICE_PARAMETER_LENGTH
      );
    }
    const maximumIterations = captured.maximumIterations ?? DEFAULT_COMPONENT_ITERATIONS;
    const maximumReachCells =
      captured.maximumReachCells ?? GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_REACH_CELLS;
    validateCapacity(id, 'maximumIterations', maximumIterations, 1, MAXIMUM_COMPONENT_ITERATIONS);
    validateCapacity(
      id,
      'maximumReachCells',
      maximumReachCells,
      1,
      GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_REACH_CELLS
    );
    const fallbackFrame = packSplatWalkableSurfaceParameters(id, captured);
    if (parameters !== undefined) {
      validatePackedRows(
        id,
        'parameters',
        parameters,
        'float32',
        GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH
      );
    }

    validateRequirement(id, captured.scene != null, 'scene must contain packed Gaussian columns');
    const scene = snapshotSplatScene(captured.scene);
    const sceneCount = validateSplatScene(id, scene);
    validateMaximumCount(
      id,
      'scene row count',
      sceneCount,
      GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_SCENE_ROWS
    );
    const sources: Record<string, GraphDataView | undefined> = {
      'scene.positions': scene.positions,
      'scene.scales': scene.scales,
      'scene.rotations': scene.rotations,
      'scene.opacities': scene.opacities,
      'scene.mask': scene.mask,
      parameters,
      latticeParameters
    };

    validateRequirement(
      id,
      captured.output != null,
      'output must contain packed raster views and status'
    );
    const outputFields = captureConstructionFields(captured.output, [
      ...OUTPUT_FIELDS,
      'status',
      'collisions'
    ] as const);
    validateRequirement(
      id,
      outputFields.status != null,
      'output.status must contain one-row uint32 views'
    );
    validateSplatWritableStatus(id, outputFields.status, STATUS_FIELDS);
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const destinations: Record<string, GraphDataView> = {};
    for (const name of OUTPUT_FIELDS) {
      const format = name === 'elevation' || name === 'slowness' ? 'float32' : 'uint32';
      const length = name === 'occupancy' ? cellCount * layerCount : cellCount;
      const path = `output.${name}`;
      validatePackedRows(id, path, outputFields[name], format, length);
      destinations[path] = outputFields[name];
    }
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validatePackedRows(id, path, status[name], 'uint32', 1);
      destinations[path] = status[name];
    }

    const capsules =
      captured.capsules &&
      captureConstructionFields(captured.capsules, ['search', 'positions', 'radii', 'halfLengths']);
    validateRequirement(
      id,
      Boolean(capsules) === Boolean(outputFields.collisions),
      'capsules and output.collisions must be supplied together'
    );
    let collisions: GPUSplatWalkableSurfaceCollisionOutput | undefined;
    if (capsules && outputFields.collisions) {
      validateRequirement(
        id,
        capsules.search === 'exhaustive',
        "capsules.search must be 'exhaustive'"
      );
      validateSinglePackedView(capsules.positions, ['float32x3'], `${id} capsules.positions`);
      const capsuleCount = capsules.positions.length;
      validateMaximumCount(
        id,
        'capsules row count',
        capsuleCount,
        GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_CAPSULES
      );
      validateMaximumCount(
        id,
        'scene row count * capsules row count',
        sceneCount * capsuleCount,
        GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_COLLISION_PAIRS
      );
      validatePackedRows(id, 'capsules.radii', capsules.radii, 'float32', capsuleCount);
      validatePackedRows(id, 'capsules.halfLengths', capsules.halfLengths, 'float32', capsuleCount);
      sources['capsules.positions'] = capsules.positions;
      sources['capsules.radii'] = capsules.radii;
      sources['capsules.halfLengths'] = capsules.halfLengths;
      const views = captureConstructionFields(outputFields.collisions, [
        'collides',
        'validity',
        'status'
      ]);
      validateRequirement(
        id,
        views.status !== null && typeof views.status === 'object',
        'output.collisions.status must contain one-row uint32 views'
      );
      validateStatusFields(
        id,
        views.status,
        COLLISION_STATUS_FIELDS,
        name =>
          `output.collisions.status.${String(name)} is unsupported; accepted fields are ${COLLISION_STATUS_FIELDS.join(', ')}`
      );
      const collisionStatus = captureWritableStatusFields(
        id,
        views.status,
        COLLISION_STATUS_FIELDS,
        'output.collisions.status'
      );
      for (const name of ['collides', 'validity'] as const) {
        const path = `output.collisions.${name}`;
        validatePackedRows(id, path, views[name], 'uint32', capsuleCount);
        destinations[path] = views[name];
      }
      for (const name of COLLISION_STATUS_FIELDS) {
        const path = `output.collisions.status.${name}`;
        validatePackedRows(id, path, collisionStatus[name], 'uint32', 1);
        destinations[path] = collisionStatus[name];
      }
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {'output.collisions.status.complete': collisionStatus.complete},
        {
          'output.collisions.status.invalidCount': collisionStatus.invalidCount,
          'output.collisions.status.unresolvedCount': collisionStatus.unresolvedCount
        }
      );
      collisions = {...views, status: collisionStatus};
    }
    validateGraphOutputsDisjointFromInputs(id, destinations, {
      ...sources,
      'scene.colors': scene.colors,
      'scene.semanticIds': scene.semanticIds
    });
    validateDisjointWritableViews(id, destinations);
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.regionLabels': outputFields.regionLabels,
        'output.status.converged': status.converged,
        'output.status.iterationCount': status.iterationCount,
        'output.status.iterationLimitReached': status.iterationLimitReached
      },
      {'output.validity': outputFields.validity}
    );
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.status.complete': status.complete,
        'output.status.approximation': status.approximation
      },
      {
        'output.status.converged': status.converged,
        'output.collisions.status.complete': collisions?.status.complete
      }
    );
    // The delegated solver reads converged while publishing both of these destinations.
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.status.iterationCount': status.iterationCount,
        'output.status.iterationLimitReached': status.iterationLimitReached
      },
      {'output.status.converged': status.converged}
    );
    const regionInput: GPURasterBufferBand<'uint32'> = {
      id: 'walkability',
      format: 'uint32',
      storage: {kind: 'buffer', values: outputFields.validity},
      noDataValue: 0
    };
    // Validate the exact metadata and band passed to the delegate before graph declaration.
    new GPURaster({id: `${id} grid`, metadata: grid, bands: [regionInput]});
    this.bindingViews = {...sources, ...destinations};
    this.estimatedCommandNodeCount =
      RASTER_COMMAND_ALLOWANCE +
      5 +
      4 * maximumIterations +
      getComponentFlattenPassCount(cellCount) +
      (capsules ? COLLISION_COMMAND_ALLOWANCE : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.plan = {
      id,
      scene,
      grid,
      latticeValues: latticeParameters ?? fallbackLattice,
      regionInput,
      frameValues: parameters ?? fallbackFrame,
      cellCount,
      layerCount,
      maximumReachCells,
      maximumIterations,
      capsules,
      output: {...outputFields, status, collisions}
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, scene, cellCount, layerCount, capsules} = this.plan;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.bindingViews));
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    const {device} = graph;
    const {limits} = device;
    validateRequirement(id, device.type === 'webgpu', 'device must support WebGPU');
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= COMPONENT_WORKGROUP_SIZE &&
        limits.maxComputeInvocationsPerWorkgroup >= COMPONENT_WORKGROUP_SIZE,
      'device must support 256-thread linear workgroups'
    );
    validateMaximumCount(
      id,
      'storage bindings per shader stage',
      7,
      limits.maxStorageBuffersPerShaderStage
    );
    const capsuleCount = capsules?.positions.length ?? 0;
    for (const [name, words] of [
      ['voxel accumulator', WALKABLE_VOXEL_WORD_COUNT * cellCount * layerCount],
      ['prepared scene', PREPARED_SPLAT_WORD_COUNT * scene.positions.length],
      ['component neighbors', 2 * cellCount],
      ['component gate', 6],
      ['capsule pairs', scene.positions.length * capsuleCount],
      ['capsule segment offsets', capsuleCount + 1],
      ['grid parameters', GPU_SPLAT_WALKABLE_SURFACE_LATTICE_PARAMETER_LENGTH],
      ['frame parameters', GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH]
    ] as const) {
      const bytes = words * Uint32Array.BYTES_PER_ELEMENT;
      validateMaximumCount(id, `${name} allocation byteLength`, bytes, limits.maxBufferSize);
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        bytes,
        'reduce the grid, scene or query batch'
      );
    }
    return getSplatWalkableSurfaceNodes(graph, this.plan);
  }
}

function validatePackedRows(
  id: string,
  name: string,
  view: GraphDataView | undefined,
  format: 'uint32' | 'float32',
  length: number
): void {
  validateRequirement(id, view != null, `${name} must be one packed ${format} view`);
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, length);
}
