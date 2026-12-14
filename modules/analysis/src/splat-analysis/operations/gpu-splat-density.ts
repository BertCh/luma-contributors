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
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  GPU_NEIGHBORHOOD_RADIUS_PARAMETER_WORD,
  GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT,
  GPU_NEIGHBORHOOD_STATUS_TRUNCATED,
  type GPUNeighborhoodResult
} from '../../analysis-core/contracts/neighborhoods';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCandidateStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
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
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {SPLAT_DENSITY_WGSL} from './splat-density-wgsl';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA} from './splat-limits';
import {
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  type GPUSplatNeighborsPort
} from './splat-neighbors-port';
import {snapshotSplatNeighborsPort} from './splat-overlap-neighbor-snapshot';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const DENSITY_ID = 'gpu-splat-density';
const SCENE_WORDS = 12;
const RESULT_FIELDS = [
  'fieldDensities',
  'neighborDensities',
  'supportCounts',
  'kthDistances',
  'kthDensities',
  'rowStatus',
  'eligibleNeighborDensities'
] as const;
const STATUS_FIELDS = ['candidateOverflow', 'invalidCount'] as const;
const MAXIMUM_REDUCTION_NODES = 4;

/** Largest scene, keeping each 64-slot neighbor binding at or below 128 MiB. */
export const GPU_SPLAT_DENSITY_MAXIMUM_ROWS = 524288;
/** Float32 words for radius, neighborCount, minimumAlpha and the includeSelf switch, in that order. */
export const GPU_SPLAT_DENSITY_PARAMETER_LENGTH = 4;

/** Bits in each density row's status word. A zero word indicates no reported issue. */
export const GPU_SPLAT_DENSITY_FLAGS = Object.freeze({
  /** The unmasked query row failed Gaussian validation. */
  INVALID: 1,
  /** The query row was excluded by the scene mask. */
  MASKED: 2,
  /** The geometric neighbor count exceeds the retained list capacity. */
  TRUNCATED: 4,
  /** Fewer than neighborCount usable neighbors are retained. Both kth outputs are zero. */
  KTH_MISSING: 8,
  /** The kth neighbor and query have the same coordinates. Both kth outputs are zero. */
  KTH_ZERO_DISTANCE: 16,
  /** The supplied per-frame parameter words are outside their accepted ranges. */
  INVALID_PARAMETERS: 32,
  /** The neighborhood producer reported an invalid query or incomplete spatial support. */
  NEIGHBORHOOD_INCOMPLETE: 64,
  /** A zero stored squared distance between distinct centres could not be recovered as a
   * positive normal float32 distance. Both kth outputs are zero. */
  KTH_DISTANCE_UNRESOLVED: 128
} as const);

/** Per-frame settings for the density estimates. */
export type GPUSplatDensitySettings = {
  /** Radius in scene units. Pass the same radius used to build the neighbor lists. */
  radius: number;
  /** One-based rank in the usable retained list, from 1 to capacity. Defaults to 1. */
  neighborCount?: number;
  /** A neighbor counts toward support when its field term is at least this value in [0, 1].
   * Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Add the query splat's opacity to its field density. Defaults to false. */
  includeSelf?: boolean;
};

/** Packs density settings for a GPUParameterBuffer, validating neighborCount against the neighbor capacity.
 * Use `radius: 'neighbors'` when passing a producer's `outputNeighbors` to density. The reserved
 * radius word is zero and the producer's radius is used on every execution.
 */
export function getGPUSplatDensityParameterValues(
  settings: Omit<GPUSplatDensitySettings, 'radius'> & {radius: number | 'neighbors'},
  capacity: number
): Float32Array {
  validateCapacity(
    DENSITY_ID,
    'neighbors.capacity',
    capacity,
    1,
    GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
    'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'
  );
  const {radius} = settings;
  const encodedRadius = radius === 'neighbors' ? 0 : getDensityRadius(DENSITY_ID, radius);
  return packDensityParameters(DENSITY_ID, settings, capacity, encodedRadius);
}

function packDensityParameters(
  id: string,
  {
    neighborCount = 1,
    minimumAlpha = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    includeSelf = false
  }: Omit<GPUSplatDensitySettings, 'radius'>,
  capacity: number,
  encodedRadius: number
): Float32Array {
  validateCapacity(id, 'neighborCount', neighborCount, 1, capacity, 'neighbors.capacity');
  validateFiniteNumber(id, 'minimumAlpha', minimumAlpha, 0, 1);
  validateRequirement(id, typeof includeSelf === 'boolean', 'includeSelf must be a boolean');
  return new Float32Array([encodedRadius, neighborCount, minimumAlpha, Number(includeSelf)]);
}

function getDensityRadius(id: string, radius: number): number {
  validateFiniteNumber(id, 'radius', radius);
  const encodedRadius = Math.fround(radius);
  const squaredRadius = Math.fround(encodedRadius ** 2);
  validateRequirement(
    id,
    encodedRadius > 0 && squaredRadius > 0 && Number.isFinite(squaredRadius),
    'radius must be positive with a finite nonzero float32 square'
  );
  return encodedRadius;
}

/** Required one-row uint32 diagnostics, rewritten every run. */
export type GPUSplatDensityStatus = Required<
  Pick<GPUCandidateStatusPort, 'candidateOverflow'> & Pick<GPUInvalidStatusPort, 'invalidCount'>
>;

/**
 * Scene-row-aligned Gaussian field and evidence. When passing a density result to
 * GPUSplatOutlierDetection, use the same scene, mask and lists, and set includeSelf to false
 * for every frame. INVALID, MASKED, TRUNCATED, INVALID_PARAMETERS and NEIGHBORHOOD_INCOMPLETE
 * mark unusable field evidence. The kth flags apply only to the distance products.
 */
export type GPUSplatDensityPort = {
  /** Opacity-weighted Gaussian field from the retained neighbors, plus optional self opacity. */
  fieldDensities: GraphDataView<'float32'>;
  /** Bitwise combination of GPU_SPLAT_DENSITY_FLAGS: 1 invalid, 2 masked, 4 truncated,
   * 8 kth missing, 16 kth coincident, 32 invalid parameters, 64 incomplete neighborhood,
   * 128 unresolved kth distance. */
  rowStatus: GraphDataView<'uint32'>;
};

/** Packed caller-owned density columns in scene row order and scalar diagnostics. */
export type GPUSplatDensityOutput = GPUSplatDensityPort & {
  /** Reported geometric neighbor count divided by the search sphere volume. */
  neighborDensities: GraphDataView<'float32'>;
  /** Optional usable retained neighbor count divided by the search sphere volume. A lower
   * bound if TRUNCATED or NEIGHBORHOOD_INCOMPLETE is set. */
  eligibleNeighborDensities?: GraphDataView<'float32'>;
  /** Usable retained neighbors whose individual field term reaches minimumAlpha. */
  supportCounts: GraphDataView<'uint32'>;
  /** Optional kth usable neighbor distance. Zero for missing, coincident or unresolved neighbors. */
  kthDistances?: GraphDataView<'float32'>;
  /** Optional kth-neighbor density, computed as k divided by the sphere volume at kth distance.
   * Zero for missing, coincident or unresolved neighbors. */
  kthDensities?: GraphDataView<'float32'>;
  /** candidateOverflow is one for any truncated list or reported incomplete neighborhood.
   * invalidCount counts unmasked invalid query Gaussians. */
  status: GPUSplatDensityStatus;
};

/** Scene, neighbor and output views, with either per-frame parameters or literal settings. */
export type GPUSplatDensityProps = {
  /** Prefix for graph node IDs and validation errors. */
  id?: string;
  /** Packed Gaussian scene columns in one local Cartesian frame. */
  scene: GPUSplatScene;
  /** Nearest-first scene row lists with optional coverage evidence. Kth outputs require squaredDistances. */
  neighbors: GPUSplatNeighborsPort;
  /** Native planar coordinates in linear scene units. */
  spatialContext?: GPUSpatialContext;
  /** Caller-owned density outputs and status. */
  output: GPUSplatDensityOutput;
} & (
  | (GPUSplatDensitySettings & {parameters?: undefined})
  | (Partial<GPUSplatDensitySettings> & {
      neighbors: GPUNeighborhoodResult;
      parameters?: undefined;
    })
  | (Partial<GPUSplatDensitySettings> & {
      /** Packed per-frame parameters. Overrides any supplied literal settings. */
      parameters: GraphDataView<'float32'>;
    })
);

/**
 * Measures how well other Gaussians support each splat in a local Cartesian scene. At centre
 * mu_i the field is sum_j opacity_j exp(-0.5 (mu_i - mu_j)^T Sigma_j^-1 (mu_i - mu_j)),
 * accumulated in retained list order with a rounding residual to preserve weak terms.
 * GPUSplatToVoxelGrid uses the same individual Gaussian term
 * with a Mahalanobis support cutoff. At a common sample location the sums agree when self
 * inclusion, the radius and retained capacity, and voxel support select the same Gaussians.
 * Use a voxel grid or GPUSplatCrossSection for field samples away from centres.
 * Optional self opacity affects the field only. The support count applies minimumAlpha to
 * individual terms; smaller terms still contribute to the field.
 *
 * The geometric density is counts[i] / (4π radius^3 / 3), including unretained neighbors and
 * any geometric neighbors with masked or invalid Gaussian columns. Its count can be partial
 * if coverage is incomplete. The optional eligibleNeighborDensities uses the count of usable
 * retained neighbors in the same sphere. It is exact for complete lists and a lower bound when
 * candidates are missing. The optional kth outputs
 * report d_k and k / (4π d_k^3 / 3), using the kth usable retained neighbor with a finite
 * nonnegative squared distance. The geometric list must use the supplied radius and be nearest
 * first. When passing a producer's `outputNeighbors`, its radius takes precedence over density
 * settings, including on replay. Masked and invalid neighbors make no field, support or kth contribution.
 *
 * Per-frame: contents of the scene and neighbor views, and radius, neighborCount, minimumAlpha and
 * includeSelf in parameters. Compile-time: id, spatialContext, port shapes, optional views,
 * neighbors.capacity, and fixed initial settings when parameters is absent. Both routes
 * supply the same parameter words to the shader. All views are single and packed. Outputs
 * use separate buffers disjoint from inputs.
 * GPU_SPLAT_DENSITY_MAXIMUM_ROWS (524288) keeps each maximum-capacity neighbor binding within
 * 128 MiB. GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY (64) bounds each invocation's list walk.
 * GPU_SPLAT_DENSITY_PARAMETER_LENGTH (4) fixes the packed parameter layout. neighborCount is an integer
 * in [1, neighbors.capacity], minimumAlpha is in [0, 1], and radius must be positive with a
 * finite nonzero float32 square.
 *
 * Every output is rewritten on each run. Masked or invalid queries and invalid runtime settings
 * produce zeros and their row flags. Fewer than neighborCount usable retained neighbors sets KTH_MISSING and
 * fills both kth outputs with zero. Coincident centres set KTH_ZERO_DISTANCE. A zero stored
 * square between distinct centres is recovered from the positions, or sets KTH_DISTANCE_UNRESOLVED
 * and leaves both kth outputs zero if the recomputed distance is outside the positive normal
 * float32 range. TRUNCATED indicates geometric list truncation. An optional producer
 * status marks invalid queries or incomplete spatial support as NEIGHBORHOOD_INCOMPLETE.
 * Either condition sets scalar candidateOverflow, even on excluded rows. For usable queries
 * the returned field, support count and eligible neighbor density are lower bounds for the
 * full radius list when candidates are missing. Scalar invalidCount counts unmasked invalid
 * scene rows. Kth flags are produced only when a kth output is present.
 *
 * Results use float32 outputs, with extra precision for thin-axis projection. Volumetric
 * densities above the finite float32 range saturate and subnormal values may round to zero.
 * Use GPUSplatTransform to move scene centres near a local
 * origin before analysis. This operation consumes prebuilt lists without reading scene colors
 * or semantic IDs. It does no rendering.
 */
export class GPUSplatDensity implements GPUCommandNodeProducer {
  /** ID used for graph commands and validation messages. */
  readonly id: string;
  /** Upper bound on the number of graph commands, including both reductions. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved linear local scene context. */
  readonly spatialContext: GPUSpatialContext;

  private readonly scene: Readonly<GPUSplatScene>;
  private readonly neighbors: Readonly<GPUSplatNeighborsPort>;
  private readonly output: Readonly<GPUSplatDensityOutput>;
  private readonly rowCount: number;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly literalParameters?: Float32Array;
  private readonly neighborhoodRadius?: GPUNeighborhoodResult['radius'];
  private readonly useKth: boolean;

  /** Snapshots and validates the scene, neighbor and result layouts. */
  constructor(props: GPUSplatDensityProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'scene',
      'neighbors',
      'output',
      'parameters',
      'radius',
      'neighborCount',
      'minimumAlpha',
      'includeSelf'
    ]);
    const id = fields.id ?? DENSITY_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(id, fields.scene != null, 'scene must be given');
    this.scene = snapshotSplatScene(fields.scene);
    validateCapacity(
      id,
      'scene.positions.length',
      this.scene.positions?.length,
      0,
      GPU_SPLAT_DENSITY_MAXIMUM_ROWS,
      'GPU_SPLAT_DENSITY_MAXIMUM_ROWS'
    );
    this.rowCount = validateSplatScene(id, this.scene);
    validateRequirement(id, fields.output != null, 'output must be given');
    const output = captureConstructionFields(fields.output, [...RESULT_FIELDS, 'status']);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    this.output = Object.freeze({
      ...output,
      status: Object.freeze(captureConstructionFields(output.status, STATUS_FIELDS))
    });
    this.useKth = Boolean(output.kthDistances || output.kthDensities);
    this.neighbors = snapshotSplatNeighborsPort(id, fields.neighbors, this.rowCount, {
      scenePositions: this.scene.positions,
      squaredDistances: this.useKth
    });
    const searchRadius = this.neighbors.radius;
    const radiusView = typeof searchRadius === 'object' ? searchRadius : undefined;
    this.parameters = fields.parameters;
    if (this.parameters) {
      validateSinglePackedView(this.parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', this.parameters, GPU_SPLAT_DENSITY_PARAMETER_LENGTH);
      if (typeof searchRadius === 'number') {
        this.neighborhoodRadius = getDensityRadius(id, searchRadius);
      }
    } else {
      let encodedRadius = 0;
      if (!radiusView) {
        const radius = typeof searchRadius === 'number' ? searchRadius : fields.radius;
        validateRequirement(id, radius !== undefined, 'radius must be given without parameters');
        encodedRadius = getDensityRadius(id, radius);
      }
      this.literalParameters = packDensityParameters(
        id,
        fields,
        this.neighbors.capacity,
        encodedRadius
      );
    }
    if (radiusView) {
      validateSinglePackedView(radiusView, ['float32'], `${id} neighbors.radius`);
      validateCapacity(
        id,
        'neighbors.radius.length',
        radiusView.length,
        GPU_NEIGHBORHOOD_RADIUS_PARAMETER_WORD + 1
      );
      this.neighborhoodRadius = radiusView;
    }

    const outputViews = this.getOutputViews();
    const writtenBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(outputViews)) {
      if (
        view === undefined &&
        (name === 'output.kthDistances' ||
          name === 'output.kthDensities' ||
          name === 'output.eligibleNeighborDensities')
      )
        continue;
      validateRequirement(id, view != null, `${name} must be given`);
      const isStatus = name.startsWith('output.status.');
      const isUnsigned = isStatus || name === 'output.rowStatus' || name === 'output.supportCounts';
      validateSinglePackedView(view, [isUnsigned ? 'uint32' : 'float32'], `${id} ${name}`);
      validateViewLength(id, name, view, isStatus ? 1 : this.rowCount);
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const otherOutput = writtenBuffers.get(buffer);
      validateRequirement(
        id,
        otherOutput === undefined,
        `${name} must not share a buffer with ${otherOutput}`
      );
      writtenBuffers.set(buffer, name);
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, {
      ...this.getInputViews(),
      'scene.colors': this.scene.colors,
      'scene.semanticIds': this.scene.semanticIds
    });
    // 524288 rows need at most three 256-way reduction levels and a final publish.
    this.estimatedCommandNodeCount = this.rowCount
      ? 3 +
        2 * MAXIMUM_REDUCTION_NODES +
        Number(!this.parameters) +
        Number(this.neighborhoodRadius !== undefined)
      : 2;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares the per-row list walk, result publication and scalar reductions. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, rowCount, output, useKth} = this;
    const {positions, scales, rotations, opacities, mask} = this.scene;
    const {
      indices,
      counts,
      squaredDistances,
      capacity,
      status: neighborhoodStatus
    } = this.neighbors;
    const inputViews = this.getInputViews();
    const outputViews = this.getOutputViews();
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(inputViews),
      ...Object.values(outputViews),
      this.scene.colors,
      this.scene.semanticIds
    ]);
    if (rowCount === 0) {
      validateGraphChunkBindingRanges(graph, id, output.status);
      return STATUS_FIELDS.map(name =>
        createFillNode(graph, {
          id: `${id}-clear-${name}`,
          operation: id,
          view: output.status[name],
          type: 'u32',
          value: '0u'
        })
      );
    }
    validateGraphChunkBindingRanges(graph, id, {
      ...inputViews,
      'neighbors.squaredDistances': useKth ? squaredDistances : undefined,
      ...outputViews
    });
    const resultWords = RESULT_FIELDS.length - Number(!output.eligibleNeighborDensities);
    for (const [name, words] of [
      ['packed scene scratch', SCENE_WORDS],
      ['packed density scratch', resultWords],
      ['status flag scratch', 1]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        rowCount * words * Uint32Array.BYTES_PER_ELEMENT,
        'use a smaller packed scene'
      );
    }
    if (!this.parameters || this.neighborhoodRadius !== undefined) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'initial parameters',
        GPU_SPLAT_DENSITY_PARAMETER_LENGTH * Float32Array.BYTES_PER_ELEMENT,
        'use a device with a storage binding for density parameters'
      );
    }
    const {parameters: densityParameters, nodes: parameterNodes} =
      createSpatialStatisticsParameterNodes(
        graph,
        `${id}-initial-parameters`,
        this.parameters ?? this.literalParameters!
      );
    let parameters = densityParameters;
    if (this.neighborhoodRadius !== undefined) {
      // Resolve radius before the walk, which can already use eight storage bindings.
      parameters = createTransientView(
        graph,
        `${id}-resolved-parameters`,
        'float32',
        GPU_SPLAT_DENSITY_PARAMETER_LENGTH
      );
      const radiusView =
        typeof this.neighborhoodRadius === 'number' ? undefined : this.neighborhoodRadius;
      const radius =
        typeof this.neighborhoodRadius === 'number'
          ? getWGSLFloatLiteral(this.neighborhoodRadius)
          : `neighborhood[neighborhoodOffset + ${GPU_NEIGHBORHOOD_RADIUS_PARAMETER_WORD}u]`;
      parameterNodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-resolve-radius`,
          operation: id,
          invocationCount: GPU_SPLAT_DENSITY_PARAMETER_LENGTH,
          bindings: [
            getWGSLKernelBinding('settings', densityParameters),
            ...(radiusView ? [getWGSLKernelBinding('neighborhood', radiusView)] : []),
            getWGSLKernelBinding('resolved', parameters, 'read_write')
          ],
          body: `resolved[resolvedOffset + index] = select(settings[settingsOffset + index], ${radius}, index == 0u);`
        })
      );
    }
    const packedScene = createTransientView(
      graph,
      `${id}-packed-scene`,
      'uint32',
      rowCount * SCENE_WORDS
    );
    const packedResults = createTransientView(
      graph,
      `${id}-packed-results`,
      'uint32',
      rowCount * resultWords
    );
    const overflowFlags = createTransientView(graph, `${id}-overflow-flags`, 'uint32', rowCount);
    const invalidFlags = createTransientView(graph, `${id}-invalid-flags`, 'uint32', rowCount);
    const flags = GPU_SPLAT_DENSITY_FLAGS;
    const excludedRows = flags.INVALID | flags.MASKED;
    const incompleteRows = flags.TRUNCATED | flags.NEIGHBORHOOD_INCOMPLETE;
    const outputFields = RESULT_FIELDS.flatMap((name, word) => {
      const view = output[name];
      return view ? [{name, word, view}] : [];
    });
    return [
      ...parameterNodes,
      createWGSLKernelNode(graph, {
        id: `${id}-pack-scene`,
        operation: id,
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('positions', positions),
          getWGSLKernelBinding('scales', scales),
          getWGSLKernelBinding('rotations', rotations),
          getWGSLKernelBinding('opacities', opacities),
          ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
          ...(neighborhoodStatus
            ? [getWGSLKernelBinding('neighborhoodStatus', neighborhoodStatus)]
            : []),
          getWGSLKernelBinding('packedScene', packedScene, 'read_write')
        ],
        declarations: SPLAT_COVARIANCE_WGSL,
        body: /* wgsl */ `
          let positionIndex = positionsOffset + 3u * index;
          let scaleIndex = scalesOffset + 3u * index;
          let rotationIndex = rotationsOffset + 4u * index;
          let position = vec3f(positions[positionIndex], positions[positionIndex + 1u],
            positions[positionIndex + 2u]);
          let scale = vec3f(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
          let rotation = vec4f(rotations[rotationIndex], rotations[rotationIndex + 1u],
            rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);
          let opacity = opacities[opacitiesOffset + index];
          let masked = ${mask ? 'mask[maskOffset + index] == 0u' : 'false'};
          let invalid = !masked && !isSplatRowValid(position, scale, rotation, opacity);
          let neighborhood = ${
            neighborhoodStatus ? 'neighborhoodStatus[neighborhoodStatusOffset + index]' : '0u'
          };
          let base = packedSceneOffset + ${SCENE_WORDS}u * index;
          packedScene[base] = select(0u, ${flags.INVALID}u, invalid) |
            select(0u, ${flags.MASKED}u, masked) |
            select(0u, ${flags.TRUNCATED}u, (neighborhood & ${GPU_NEIGHBORHOOD_STATUS_TRUNCATED}u) != 0u) |
            select(0u, ${flags.NEIGHBORHOOD_INCOMPLETE}u, (neighborhood & ${GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT}u) != 0u);
          packedScene[base + 1u] = bitcast<u32>(position.x);
          packedScene[base + 2u] = bitcast<u32>(position.y);
          packedScene[base + 3u] = bitcast<u32>(position.z);
          packedScene[base + 4u] = bitcast<u32>(scale.x);
          packedScene[base + 5u] = bitcast<u32>(scale.y);
          packedScene[base + 6u] = bitcast<u32>(scale.z);
          packedScene[base + 7u] = bitcast<u32>(rotation.x);
          packedScene[base + 8u] = bitcast<u32>(rotation.y);
          packedScene[base + 9u] = bitcast<u32>(rotation.z);
          packedScene[base + 10u] = bitcast<u32>(rotation.w);
          packedScene[base + 11u] = bitcast<u32>(opacity);
        `
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-walk`,
        operation: id,
        // contract-allow: single-invocation: the density route walks one query's retained list,
        // bounded at construction by GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64.
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('packedScene', packedScene),
          getWGSLKernelBinding('indices', indices),
          getWGSLKernelBinding('counts', counts),
          ...(useKth && squaredDistances
            ? [getWGSLKernelBinding('squaredDistances', squaredDistances)]
            : []),
          getWGSLKernelBinding('parameters', parameters),
          getWGSLKernelBinding('packedResults', packedResults, 'read_write'),
          getWGSLKernelBinding('overflowFlags', overflowFlags, 'read_write'),
          getWGSLKernelBinding('invalidFlags', invalidFlags, 'read_write')
        ],
        declarations:
          SPLAT_COVARIANCE_WGSL +
          SPLAT_DENSITY_WGSL +
          /* wgsl */ `
          const NEIGHBOR_CAPACITY = ${capacity}u;
          fn readPackedPosition(base: u32) -> vec3f {
            return vec3f(bitcast<f32>(packedScene[base + 1u]),
              bitcast<f32>(packedScene[base + 2u]), bitcast<f32>(packedScene[base + 3u]));
          }
        `,
        body: /* wgsl */ `
          let queryBase = packedSceneOffset + ${SCENE_WORDS}u * index;
          let count = counts[countsOffset + index];
          let truncated = count > NEIGHBOR_CAPACITY;
          let inputFlags = packedScene[queryBase];
          var rowFlags = inputFlags | select(0u, ${flags.TRUNCATED}u, truncated);
          var fieldDensity = vec2f(0.0);
          var neighborDensity = 0.0;
          var supportCount = 0u;
          var kthDistance = 0.0;
          var kthDensity = 0.0;
          ${output.eligibleNeighborDensities ? 'var eligibleDensity = 0.0;' : ''}
          if ((inputFlags & ${excludedRows}u) == 0u) {
            let radius = parameters[parametersOffset];
            let rank = parameters[parametersOffset + 1u];
            let minimumAlphaWord = bitcast<u32>(parameters[parametersOffset + 2u]);
            let selfSwitch = parameters[parametersOffset + 3u];
            // These are the positive f32 radii whose square rounds to a finite, nonzero f32.
            let validRadius: bool = radius > 0x1p-75f && radius < 0x1p64f;
            let validRank = isSplatFinite(rank) && rank >= 1.0 &&
              rank <= f32(NEIGHBOR_CAPACITY) && rank == floor(rank);
            if (!isSplatFinite(radius) || !validRadius || !validRank ||
                (minimumAlphaWord > 0x3f800000u && minimumAlphaWord != 0x80000000u) ||
                !isSplatFinite(selfSwitch) ||
                (selfSwitch != 0.0 && selfSwitch != 1.0)) {
              rowFlags |= ${flags.INVALID_PARAMETERS}u;
            } else {
              let position = readPackedPosition(queryBase);
              let listBase = index * NEIGHBOR_CAPACITY;
              let retained = min(count, NEIGHBOR_CAPACITY);
              ${useKth ? 'var usableRank = 0u;' : ''}
              ${output.eligibleNeighborDensities ? 'var eligibleCount = 0u;' : ''}
              for (var slot = 0u; slot < retained; slot++) {
                let neighbor = indices[indicesOffset + listBase + slot];
                if (neighbor == index || neighbor >= ${rowCount}u) { continue; }
                let neighborBase = packedSceneOffset + ${SCENE_WORDS}u * neighbor;
                if ((packedScene[neighborBase] & ${excludedRows}u) != 0u) { continue; }
                ${output.eligibleNeighborDensities ? 'eligibleCount += 1u;' : ''}
                let scale = vec3f(bitcast<f32>(packedScene[neighborBase + 4u]),
                  bitcast<f32>(packedScene[neighborBase + 5u]), bitcast<f32>(packedScene[neighborBase + 6u]));
                let rotation = vec4f(bitcast<f32>(packedScene[neighborBase + 7u]),
                  bitcast<f32>(packedScene[neighborBase + 8u]), bitcast<f32>(packedScene[neighborBase + 9u]),
                  bitcast<f32>(packedScene[neighborBase + 10u]));
                let opacity = bitcast<f32>(packedScene[neighborBase + 11u]);
                let center = readPackedPosition(neighborBase);
                let squaredOffset = getSplatDensitySquaredOffset(position, center, scale, rotation);
                let contribution = opacity * exp(-0.5 * squaredOffset);
                fieldDensity = addSplatDensityWide(fieldDensity, vec2f(contribution, 0.0));
                supportCount += u32(getSplatDensitySupports(
                  squaredOffset, bitcast<u32>(opacity), minimumAlphaWord,
                  areSplatDensityCentersCoincident(position, center)));
                ${
                  useKth
                    ? /* wgsl */ `
                  let distanceWord = bitcast<u32>(squaredDistances[squaredDistancesOffset + listBase + slot]);
                  if (distanceWord < 0x7f800000u || distanceWord == 0x80000000u) {
                    usableRank += 1u;
                    if (usableRank == u32(rank)) {
                      kthDistance = getSplatDensityNeighborDistance(
                        distanceWord & 0x7fffffffu, position, center);
                      if (kthDistance > 0.0) {
                        kthDensity = getSplatBallDensity(usableRank, kthDistance);
                      } else {
                        rowFlags |= select(${flags.KTH_DISTANCE_UNRESOLVED}u,
                          ${flags.KTH_ZERO_DISTANCE}u, areSplatDensityCentersCoincident(position, center));
                      }
                    }
                  }
                `
                    : ''
                }
              }
              if (selfSwitch == 1.0) {
                let selfOpacity = bitcast<f32>(packedScene[queryBase + 11u]);
                fieldDensity = addSplatDensityWide(fieldDensity, vec2f(selfOpacity, 0.0));
              }
              neighborDensity = getSplatBallDensity(count, radius);
              ${output.eligibleNeighborDensities ? 'eligibleDensity = getSplatBallDensity(eligibleCount, radius);' : ''}
              ${useKth ? `if (usableRank < u32(rank)) { rowFlags |= ${flags.KTH_MISSING}u; }` : ''}
            }
          }
          let resultBase = packedResultsOffset + ${resultWords}u * index;
          packedResults[resultBase] = bitcast<u32>(fieldDensity.x + fieldDensity.y);
          packedResults[resultBase + 1u] = bitcast<u32>(neighborDensity);
          packedResults[resultBase + 2u] = supportCount;
          packedResults[resultBase + 3u] = bitcast<u32>(kthDistance);
          packedResults[resultBase + 4u] = bitcast<u32>(kthDensity);
          packedResults[resultBase + 5u] = rowFlags;
          ${output.eligibleNeighborDensities ? 'packedResults[resultBase + 6u] = bitcast<u32>(eligibleDensity);' : ''}
          overflowFlags[overflowFlagsOffset + index] = u32((rowFlags & ${incompleteRows}u) != 0u);
          invalidFlags[invalidFlagsOffset + index] = u32((inputFlags & ${flags.INVALID}u) != 0u);
        `
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: id,
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('packedResults', packedResults),
          ...outputFields.map(({name, view}) => getWGSLKernelBinding(name, view, 'read_write'))
        ],
        body: /* wgsl */ `
          let base = packedResultsOffset + ${resultWords}u * index;
          ${outputFields
            .map(({name, word, view}) => {
              const value = `packedResults[base + ${word}u]`;
              return `${name}[${name}Offset + index] = ${view.format === 'float32' ? `bitcast<f32>(${value})` : value};`;
            })
            .join('\n')}
        `
      }),
      ...new GPUReduction({
        id: `${id}-candidate-overflow`,
        input: overflowFlags,
        output: output.status.candidateOverflow,
        operation: 'max'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-invalid-count`,
        input: invalidFlags,
        output: output.status.invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    ];
  }

  private getInputViews() {
    const {scene, neighbors, parameters, neighborhoodRadius} = this;
    return {
      'scene.positions': scene.positions,
      'scene.scales': scene.scales,
      'scene.rotations': scene.rotations,
      'scene.opacities': scene.opacities,
      'scene.mask': scene.mask,
      'neighbors.indices': neighbors.indices,
      'neighbors.counts': neighbors.counts,
      'neighbors.squaredDistances': neighbors.squaredDistances,
      'neighbors.status': neighbors.status,
      'neighbors.radius': typeof neighborhoodRadius === 'number' ? undefined : neighborhoodRadius,
      parameters
    };
  }

  private getOutputViews() {
    const {output} = this;
    return {
      'output.fieldDensities': output.fieldDensities,
      'output.neighborDensities': output.neighborDensities,
      'output.eligibleNeighborDensities': output.eligibleNeighborDensities,
      'output.supportCounts': output.supportCounts,
      'output.kthDistances': output.kthDistances,
      'output.kthDensities': output.kthDensities,
      'output.rowStatus': output.rowStatus,
      'output.status.candidateOverflow': output.status.candidateOverflow,
      'output.status.invalidCount': output.status.invalidCount
    };
  }
}
