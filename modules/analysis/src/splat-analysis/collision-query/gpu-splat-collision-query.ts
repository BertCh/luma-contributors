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
import type {
  GPUInvalidStatusPort,
  GPUOverflowStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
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
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from '../operations/splat-scene';
import {SPLAT_COLLISION_INDEX_RESULT_WORDS} from './splat-collision-index-kernels';
import {SPLAT_COLLISION_SHAPE_BYTE_LENGTH} from './splat-collision-query-kernels';
import {getSplatCollisionQueryNodes} from './splat-collision-query-nodes';
import {
  getGPUSplatCollisionQueryParameterValues,
  getSplatCollisionIndexLayout,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_INDEX_TASKS,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS,
  GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH,
  SPLAT_COLLISION_INDEX_STORAGE_BINDINGS,
  SPLAT_COLLISION_QUERY_ID,
  type GPUSplatCollisionQuerySettings
} from './splat-collision-query-parameters';

export {GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS};
/** Caps the exhaustive test and keeps each pair scratch column at or below 4 MiB. */
export const GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS = 1_048_576;

const STATUS_FIELDS = ['invalidCount', 'unresolvedCount', 'overflow'] as const;
const OUTPUT_FIELDS = [
  'collides',
  'collisionCount',
  'nearestMargin',
  'nearestSourceIds',
  'validity',
  'status'
] as const;
// Ten setup, test, segmented and publication nodes, plus at most four nodes per global reduction.
const MAXIMUM_REDUCTION_NODES = 4;
const MAXIMUM_COMMAND_NODES = 10 + 3 * MAXIMUM_REDUCTION_NODES;

/** Packed query ellipsoids in the same local Cartesian frame as the splats. */
export type GPUSplatCollisionPoses = {
  /** XYZ centres. */
  positions: GraphDataView<'float32x3'>;
  /** Positive semi-axis lengths, in scene units. */
  radii: GraphDataView<'float32x3'>;
  /** Local-to-scene quaternions in [w, x, y, z] order; normalized in the kernel. */
  rotations: GraphDataView<'float32x4'>;
};

/** Caller-owned one-row uint32 diagnostics. */
export type GPUSplatCollisionQueryStatus = Required<
  Pick<
    GPUInvalidStatusPort & GPUUncertaintyStatusPort & GPUOverflowStatusPort,
    (typeof STATUS_FIELDS)[number]
  >
>;

/** Caller-owned scalar columns, in query order. */
export type GPUSplatCollisionQueryOutput = {
  /** One when any resolved pair collides, including contact within the tolerance. */
  collides: GraphDataView<'uint32'>;
  /** Resolved collisions per pose, capped at maximumCollisionCount. A lower bound if unresolved. */
  collisionCount: GraphDataView<'uint32'>;
  /** Minimum signed contact margin; +Infinity for no eligible splats, NaN for an unusable row. */
  nearestMargin: GraphDataView<'float32'>;
  /**
   * Optional ID of the splat with the smallest computed contact score. Scores below the normal
   * float32 range compare as zero. Equal scores choose the lowest scene row.
   * Writes 0xffffffff for invalid poses or if no eligible splat exists.
   */
  nearestSourceIds?: GraphDataView<'uint32'>;
  /** One for a usable pose, valid parameters and no unresolved pair. Zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Invalid input rows, unresolved eligible pairs, and whether any resolved count was capped. */
  status: GPUSplatCollisionQueryStatus;
};

/** Scene, poses and destinations for one collision query batch. */
export type GPUSplatCollisionQueryProps = GPUSplatCollisionQuerySettings & {
  /** Graph node ID and validation prefix. */
  id?: string;
  /** Test every eligible pair or prune certified irrelevant branches of a scene BVH. */
  search: 'exhaustive' | 'indexed';
  scene: GPUSplatScene;
  queries: GPUSplatCollisionPoses;
  /** Packed scene IDs for nearestSourceIds, or omitted to publish scene rows. 0xffffffff is missing. */
  sourceIds?: GraphDataView<'uint32'>;
  /** Local Cartesian frame with native linear units. */
  spatialContext?: GPUSpatialContext;
  /** Optional two-word float32 view overriding sigmaLevel and maximumCollisionCount on replay. */
  parameters?: GraphDataView<'float32'>;
  output: GPUSplatCollisionQueryOutput;
};

/**
 * Evaluates the Gilitschenski–Hanebeck ellipsoid contact condition used by Splat-Nav.
 * For positive shape matrices A and B and centre difference d, the pair margin is
 * max over s in [0,1] of s(1-s) dᵀ[(1-s)A+sB]⁻¹d, minus one. Negative indicates overlap,
 * zero indicates tangency, and a positive value indicates separation. The margin is
 * dimensionless; the nearest margin is the minimum over eligible splats. Counts use
 * margin <= GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE (1e-4), including tangency.
 *
 * Per-frame values are the input contents, sigmaLevel and maximumCollisionCount. The numeric
 * props initialize graph-owned parameters when no caller-owned view is supplied. Compile-time
 * fields are id, search, spatialContext, and view identities and layouts. Each input and output
 * is one packed view. Status scalars can share a buffer at disjoint offsets. For a nonempty batch,
 * nearestSourceIds and validity use separate buffers.
 *
 * The exhaustive search declares one invocation per pair and publishes results using segmented
 * reductions. Indexed search refits a scene BVH on replay and walks bounded subtrees in
 * parallel. It skips branches only when every pair is a resolved miss and its score exceeds
 * a score already found for the pose. Other pairs use the same contact test as exhaustive
 * search. Pruning is certified for centre magnitudes through 2^30 and effective radii between
 * 2^-20 and 2^30 with a largest-to-smallest radius ratio of at most four (including a radius
 * rounding allowance). Other inputs use the same narrow-phase precision rules at affected leaves.
 * Spatially ordered scene rows improve pruning.
 * Neither search has an intermediate candidate capacity. Opacity is checked as part of scene
 * validity, but it does not weight or filter collision. The mask excludes rows before validation.
 * Invalid scene rows are excluded and counted once. Invalid queries are counted once and write
 * zero collision outputs, zero validity and NaN margin. An invalid runtime sigma or cap makes
 * every query unusable and each otherwise eligible pair unresolved. With a numerical failure
 * the query's collision outputs still reflect resolved pairs, validity is zero and the margin
 * is NaN.
 *
 * The golden-section search runs up to 32 rounds and contracts the ideal interval to about 2.1e-7.
 * Two spheres use the closed form based on the sum of their radii.
 * Scaled arithmetic starts from the original float32 words. It supports subnormal centres
 * and raw displacement beyond float32 range. Rebase before storing if world coordinates
 * would lose detail at input quantization. Effective radii must lie in the positive normal
 * float32 range, and the smallest normalized radius must be at least 2^-16 of the largest.
 * A score beyond the finite float32 range is unresolved. The contact decision bounds error
 * from rotation, polynomial evaluation, the search interval, and centre conversion. A pair
 * is unresolved when the polynomial cannot be bounded reliably or the resulting interval
 * includes the contact threshold.
 */
export class GPUSplatCollisionQuery implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly spatialContext: GPUSpatialContext;
  private readonly shape: {sceneCount: number; queryCount: number};
  private readonly scene: GPUSplatScene;
  private readonly queries: GPUSplatCollisionPoses;
  private readonly output: GPUSplatCollisionQueryOutput;
  private readonly search: GPUSplatCollisionQueryProps['search'];
  private readonly sourceIds: GraphDataView<'uint32'> | undefined;
  private readonly parameterValues: GraphDataView<'float32'> | Float32Array;
  private readonly bindingViews: Record<string, GraphDataView | undefined>;
  private readonly inactiveViews: readonly (GraphDataView | undefined)[];

  constructor(props: GPUSplatCollisionQueryProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'search',
      'scene',
      'queries',
      'sourceIds',
      'spatialContext',
      'sigmaLevel',
      'parameters',
      'maximumCollisionCount',
      'output'
    ]);
    const id = fields.id ?? SPLAT_COLLISION_QUERY_ID;
    this.id = id;
    const {search, sourceIds} = fields;
    validateRequirement(
      id,
      search === 'exhaustive' || search === 'indexed',
      "search must be 'exhaustive' or 'indexed'"
    );
    this.spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });

    validateRequirement(id, fields.scene != null, 'scene must be given');
    const scene = snapshotSplatScene(fields.scene);
    const sceneCount = validateSplatScene(id, scene);
    validateRequirement(id, fields.queries != null, 'queries must be given');
    const queries = captureConstructionFields(fields.queries, ['positions', 'radii', 'rotations']);
    validateSinglePackedView(queries.positions, ['float32x3'], `${id} queries.positions`, id);
    const queryCount = queries.positions.length;
    const queryLayouts = [
      ['queries.radii', queries.radii, 'float32x3'],
      ['queries.rotations', queries.rotations, 'float32x4']
    ] as const;
    for (const [name, view, format] of queryLayouts) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, queryCount);
    }
    for (const [name, count] of [
      ['scene.positions.length', sceneCount],
      ['queries.positions.length', queryCount]
    ] as const) {
      validateCapacity(
        id,
        name,
        count,
        0,
        GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS,
        'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS'
      );
    }
    const indexLayout = getSplatCollisionIndexLayout(sceneCount);
    if (search === 'exhaustive') {
      validateCapacity(
        id,
        'queries.positions.length * scene.positions.length',
        queryCount * sceneCount,
        0,
        GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS,
        'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS'
      );
    } else {
      validateCapacity(
        id,
        'queries.positions.length * scene subtree count',
        sceneCount > 0 ? queryCount * indexLayout.subtreeCount : 0,
        0,
        GPU_SPLAT_COLLISION_QUERY_MAXIMUM_INDEX_TASKS,
        'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_INDEX_TASKS'
      );
    }
    if (sourceIds !== undefined) {
      validateSinglePackedView(sourceIds, ['uint32'], `${id} sourceIds`, id);
      validateViewLength(id, 'sourceIds', sourceIds, sceneCount);
    }
    const {parameters} = fields;
    const defaults = getGPUSplatCollisionQueryParameterValues(fields, id);
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH);
    }
    this.parameterValues = parameters ?? defaults;

    validateRequirement(id, fields.output != null, 'output must be given');
    const destinations = captureConstructionFields(fields.output, OUTPUT_FIELDS);
    validateSplatWritableStatus(id, destinations.status, STATUS_FIELDS);
    const status = captureConstructionFields(destinations.status, STATUS_FIELDS);
    const output = Object.freeze({...destinations, status});
    const layouts = [
      ['output.collides', output.collides, 'uint32', queryCount],
      ['output.collisionCount', output.collisionCount, 'uint32', queryCount],
      ['output.nearestMargin', output.nearestMargin, 'float32', queryCount],
      ...(output.nearestSourceIds !== undefined
        ? [['output.nearestSourceIds', output.nearestSourceIds, 'uint32', queryCount] as const]
        : []),
      ['output.validity', output.validity, 'uint32', queryCount],
      ...STATUS_FIELDS.map(name => [`output.status.${name}`, status[name], 'uint32', 1] as const)
    ] as const;
    for (const [name, view, format, length] of layouts) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    const outputs = Object.fromEntries(layouts.map(([name, view]) => [name, view]));
    const sceneInputs = {
      'scene.positions': scene.positions,
      'scene.scales': scene.scales,
      'scene.rotations': scene.rotations,
      'scene.opacities': scene.opacities,
      'scene.mask': scene.mask
    };
    const queryInputs = {
      'queries.positions': queries.positions,
      'queries.radii': queries.radii,
      'queries.rotations': queries.rotations,
      parameters
    };
    const inputs = {...sceneInputs, ...queryInputs, sourceIds};
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      ...inputs,
      'scene.colors': scene.colors,
      'scene.semanticIds': scene.semanticIds
    });
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, {
      'output.nearestMargin': output.nearestMargin,
      'output.validity': output.validity
    });
    validateDisjointWritableViews(id, {
      'output.collides': output.collides,
      'output.collisionCount': output.collisionCount
    });
    if (sceneCount > 0 && queryCount > 0) {
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {'output.nearestSourceIds': output.nearestSourceIds},
        {'output.validity': output.validity}
      );
    }
    // Status is always written. Empty pose batches skip pose outputs and empty scene
    // batches fill nearestSourceIds without reading any scene IDs.
    this.bindingViews = {
      ...(sceneCount > 0 ? sceneInputs : {}),
      ...(queryCount > 0 ? queryInputs : {}),
      ...(sceneCount > 0 && queryCount > 0 && output.nearestSourceIds ? {sourceIds} : {}),
      ...(queryCount > 0
        ? outputs
        : Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]])))
    };
    this.inactiveViews = [
      scene.colors,
      scene.semanticIds,
      ...Object.entries({...inputs, ...outputs})
        .filter(([name]) => !Object.hasOwn(this.bindingViews, name))
        .map(([, view]) => view)
    ];
    this.scene = scene;
    this.queries = queries;
    this.output = output;
    this.search = search;
    this.sourceIds = sourceIds;
    this.shape = Object.freeze({sceneCount, queryCount});
    // Two public BVH refits (at most one pass per level each), bounds, seed, walk and unpack.
    const indexNodes =
      search === 'indexed' && sceneCount > 0 && queryCount > 0
        ? 2 * (indexLayout.depth + 1) + 4
        : 0;
    this.estimatedCommandNodeCount =
      MAXIMUM_COMMAND_NODES + indexNodes + (output.nearestSourceIds ? 3 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {sceneCount, queryCount} = this.shape;
    const id = this.id;
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    validateGraphViewsBelongToGraph(id, graph, this.inactiveViews);
    const indexed = this.search === 'indexed';
    if (indexed && sceneCount > 0 && queryCount > 0) {
      validateMaximumCount(
        id,
        'indexed search storage bindings',
        SPLAT_COLLISION_INDEX_STORAGE_BINDINGS,
        graph.device.limits.maxStorageBuffersPerShaderStage,
        'maxStorageBuffersPerShaderStage'
      );
    }
    const {leafCapacity, subtreeCount} = getSplatCollisionIndexLayout(sceneCount);
    const partCount = sceneCount > 0 ? queryCount * (indexed ? subtreeCount : sceneCount) : 0;
    const scratchBindings = [
      ['prepared scene', sceneCount * SPLAT_COLLISION_SHAPE_BYTE_LENGTH],
      ['prepared queries', queryCount * SPLAT_COLLISION_SHAPE_BYTE_LENGTH],
      ['invalid row flags', (sceneCount + queryCount) * 4],
      [indexed ? 'subtree reduction columns' : 'pair reduction columns', partCount * 4],
      ['segment offsets', partCount > 0 ? (queryCount + 1) * 4 : 0],
      ...(indexed && partCount > 0
        ? ([
            ['BVH source bounds', sceneCount * 12],
            ['BVH node bounds', (2 * leafCapacity - 1) * 12],
            [
              'indexed walk results and seed',
              (SPLAT_COLLISION_INDEX_RESULT_WORDS * partCount + queryCount) * 4
            ]
          ] as const)
        : [])
    ] as const;
    for (const [name, byteLength] of scratchBindings) {
      if (byteLength > 0) {
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          name,
          byteLength,
          'use a smaller batch'
        );
      }
    }
    return getSplatCollisionQueryNodes(
      graph,
      id,
      this.shape,
      this.scene,
      this.queries,
      this.output,
      this.parameterValues,
      this.search,
      this.sourceIds
    );
  }
}
