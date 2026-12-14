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
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUUncertaintyStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {SPLAT_COLLISION_SHAPE_BYTE_LENGTH} from '../../collision-query/splat-collision-query-kernels';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from '../../operations/splat-scene';
import {CORRIDOR_CANDIDATE_WORDS} from './splat-clearance-corridor-kernels';
import {getSplatClearanceCorridorNodes} from './splat-clearance-corridor-nodes';
import {
  getGPUSplatClearanceCorridorParameterValues,
  GPU_SPLAT_CLEARANCE_CORRIDOR_CLEARANCE_LEVEL_COUNT,
  GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_COLLISION_PAIRS,
  GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_WAYPOINTS,
  GPU_SPLAT_CLEARANCE_CORRIDOR_PARAMETER_LENGTH,
  SPLAT_CLEARANCE_CORRIDOR_ID,
  type GPUSplatClearanceCorridorSettings
} from './splat-clearance-corridor-parameters';

const ROW_FIELDS = [
  'positions',
  'radii',
  'clearance',
  'validity',
  'obstacleIds',
  'rowStatus'
] as const;
const STATUS_FIELDS = ['count', 'complete', 'invalidCount', 'unresolvedCount'] as const;
// Thirteen setup, pair/segmented, classification and publication nodes, plus three global reductions.
const MAXIMUM_COMMAND_NODES = 13 + 3 * 4;

/** Caller-owned one-row uint32 status words. */
export type GPUSplatClearanceCorridorStatus = Required<
  Pick<
    GPUCardinalityPort &
      GPUCompletenessStatusPort &
      GPUInvalidStatusPort &
      GPUUncertaintyStatusPort,
    (typeof STATUS_FIELDS)[number]
  >
>;

/** Caller-owned fixed-size section columns and scalar diagnostics. */
export type GPUSplatClearanceCorridorOutput = {
  /** XYZ centres of the certified spheres. NaN outside the connected prefix. */
  positions: GraphDataView<'float32x3'>;
  /** Tested sphere radius in meters, including the section extent and a rounding guard. */
  radii: GraphDataView<'float32'>;
  /** Certified minimum distance to the selected confidence ellipsoids along the section, in meters. */
  clearance: GraphDataView<'float32'>;
  /** One for a sphere in the connected prefix. Geometry and clearance are NaN when zero. */
  validity: GraphDataView<'uint32'>;
  /** Lowest contacting source row at the first rejected level, otherwise the lowest unresolved row or 0xffffffff. */
  obstacleIds: GraphDataView<'uint32'>;
  /** Section codes, including the reason a higher level stopped. See GPU_SPLAT_CLEARANCE_CORRIDOR_ROW_STATUS. */
  rowStatus: GraphDataView<'uint32'>;
  /** First section without a minimum-clearance certificate, or 0xffffffff when all sections qualify. */
  firstBlockedOrUnresolvedSection: GraphDataView<'uint32'>;
  /** Prefix length, full-path certificate, invalid scene/waypoint rows, and unresolved minimum-clearance sections. */
  status: GPUSplatClearanceCorridorStatus;
};

export type GPUSplatClearanceCorridorProps = GPUSplatClearanceCorridorSettings & {
  /** Graph node ID and validation prefix. */
  id?: string;
  /** Explicitly requests one contact test per sphere and eligible scene row. */
  search: 'exhaustive';
  scene: GPUSplatScene;
  /** Ordered XYZ waypoints in local Cartesian meters. Consecutive points define a section. */
  path: GraphDataView<'float32x3'>;
  /** Planar/native distance in meters, with +Z up by the walkable-surface convention. */
  spatialContext?: GPUSpatialContext;
  /** Optional three-word float32 view replacing the settings on each submission. */
  parameters?: GraphDataView<'float32'>;
  output: GPUSplatClearanceCorridorOutput;
};

/**
 * Certifies a connected prefix of spheres around a supplied polyline in local meters. For each
 * section a sphere encloses the clearance-radius neighbourhood of both endpoints and hence the
 * swept sphere along the whole segment. Consecutive spheres contain a ball at the shared waypoint.
 * The result uses the last consecutive clear level out of five levels from minimumClearance to
 * maximumClearance. It supplies a lower bound on clearance throughout each certified section.
 * Long sections can require large spheres. A blocked sphere proves contact under the collision
 * query's tolerance for that sphere. Subdividing the path can give tighter envelopes.
 *
 * The exhaustive test uses the collision query's sphere–ellipsoid contact predicate and numerical
 * bounds, including the 2^-16 minimum-to-maximum effective radius ratio and finite float32
 * contact-score range. These bounds apply to the tested sphere radius including its rounding
 * guard. As in that query, opacity is validated and the scene mask controls eligibility.
 * An unmasked invalid scene row disallows certification, as does an unresolved contact unless
 * there is a resolved blocker at the same level. In that case the resolved blocker takes priority.
 * The two diagnostic columns describe every section, including locally clear sections after a gap.
 *
 * Per-frame: path and scene contents, sigmaLevel, minimumClearance and maximumClearance via the
 * parameter view. Compile-time: id, search, spatialContext, view identities and lengths. Every
 * section column has exactly path.length - 1 rows. The geometry prefix needs no compaction or
 * capacity truncation. Waypoint coordinates must be finite and within ±65536 meters on each axis.
 */
export class GPUSplatClearanceCorridor implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount = MAXIMUM_COMMAND_NODES;
  private readonly scene: GPUSplatScene;
  private readonly path: GraphDataView<'float32x3'>;
  private readonly output: GPUSplatClearanceCorridorOutput;
  private readonly parameters: GraphDataView<'float32'> | Float32Array;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly inactiveViews: readonly (GraphDataView | undefined)[];

  constructor(props: GPUSplatClearanceCorridorProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'search',
      'scene',
      'path',
      'spatialContext',
      'parameters',
      'output',
      'sigmaLevel',
      'minimumClearance',
      'maximumClearance'
    ]);
    const id = fields.id ?? SPLAT_CLEARANCE_CORRIDOR_ID;
    this.id = id;
    validateRequirement(id, fields.search === 'exhaustive', "search must be 'exhaustive'");
    this.spatialContext = resolveGPUSpatialContext(
      id,
      fields.spatialContext ?? {coordinateSpace: 'planar', metric: 'native', units: 'meters'},
      {coordinateSpaces: ['planar'], metrics: ['native'], units: ['meters'], measure: 'distance'}
    );
    validateRequirement(
      id,
      this.spatialContext.units === 'meters',
      'spatialContext.units must be meters'
    );

    validateRequirement(
      id,
      fields.scene != null && typeof fields.scene === 'object',
      'scene must be given as an object'
    );
    const scene = snapshotSplatScene(fields.scene);
    const sceneCount = validateSplatScene(id, scene);
    const {path, parameters} = fields;
    validateSinglePackedView(path, ['float32x3'], `${id} path`, id);
    validateCapacity(
      id,
      'path.length',
      path.length,
      2,
      GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_WAYPOINTS,
      'GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_WAYPOINTS'
    );
    const sectionCount = path.length - 1;
    validateCapacity(
      id,
      '(path.length - 1) * clearance level count * scene.positions.length',
      sectionCount * GPU_SPLAT_CLEARANCE_CORRIDOR_CLEARANCE_LEVEL_COUNT * sceneCount,
      0,
      GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_COLLISION_PAIRS,
      'GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_COLLISION_PAIRS'
    );

    const defaults = getGPUSplatClearanceCorridorParameterValues(fields, id);
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
      validateViewLength(
        id,
        'parameters',
        parameters,
        GPU_SPLAT_CLEARANCE_CORRIDOR_PARAMETER_LENGTH
      );
    }

    validateRequirement(
      id,
      fields.output != null && typeof fields.output === 'object',
      'output must be given as an object'
    );
    const destinations = captureConstructionFields(fields.output, [
      ...ROW_FIELDS,
      'firstBlockedOrUnresolvedSection',
      'status'
    ]);
    validateSplatWritableStatus(id, destinations.status, STATUS_FIELDS);
    const status = captureWritableStatusFields(id, destinations.status, STATUS_FIELDS);
    const output = {...destinations, status};
    const layouts = [
      ['output.positions', output.positions, 'float32x3', sectionCount],
      ['output.radii', output.radii, 'float32', sectionCount],
      ['output.clearance', output.clearance, 'float32', sectionCount],
      ['output.validity', output.validity, 'uint32', sectionCount],
      ['output.obstacleIds', output.obstacleIds, 'uint32', sectionCount],
      ['output.rowStatus', output.rowStatus, 'uint32', sectionCount],
      [
        'output.firstBlockedOrUnresolvedSection',
        output.firstBlockedOrUnresolvedSection,
        'uint32',
        1
      ],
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
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      path,
      parameters,
      ...sceneInputs,
      'scene.colors': scene.colors,
      'scene.semanticIds': scene.semanticIds
    });
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, {
      'output.positions': output.positions,
      'output.radii': output.radii,
      'output.clearance': output.clearance,
      'output.validity': output.validity
    });
    validateDisjointWritableViews(id, {
      'output.obstacleIds': output.obstacleIds,
      'output.rowStatus': output.rowStatus
    });
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.bindingViews = {path, parameters, ...(sceneCount > 0 ? sceneInputs : {}), ...outputs};
    this.inactiveViews = [
      scene.colors,
      scene.semanticIds,
      ...(sceneCount === 0 ? Object.values(sceneInputs) : [])
    ];
    this.path = path;
    this.scene = scene;
    this.parameters = parameters ?? defaults;
    this.output = output;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, scene, path} = this;
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    validateGraphViewsBelongToGraph(id, graph, this.inactiveViews);
    const sceneCount = scene.positions.length;
    const candidateCount = (path.length - 1) * GPU_SPLAT_CLEARANCE_CORRIDOR_CLEARANCE_LEVEL_COUNT;
    const scratchBindings = [
      ['prepared scene', sceneCount * SPLAT_COLLISION_SHAPE_BYTE_LENGTH],
      ['pair evidence', sceneCount * candidateCount * 4],
      ['prepared candidates', candidateCount * CORRIDOR_CANDIDATE_WORDS * 4],
      ['invalid input flags', (sceneCount + path.length) * 4]
    ] as const;
    // The candidate binding also bounds the smaller offsets, choices and section flag bindings.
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
    return getSplatClearanceCorridorNodes(graph, id, scene, path, this.output, this.parameters);
  }
}
