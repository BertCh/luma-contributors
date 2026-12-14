// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCandidateStatusPort, GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';
import {
  getSplatLiDARRayCount,
  GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH,
  SPLAT_LIDAR_IDENTIFIER,
  SPLAT_LIDAR_PARAMETER_WORD,
  type GPUSplatLiDARPatternProps
} from './splat-lidar-parameters';
import {getSplatLiDARHooks, getSplatLiDARRayGeneration} from './splat-lidar-wgsl';
import type {GPUSplatRayGridPort} from './splat-ray-grid-port';
import {
  getSplatRayWalkNodes,
  prepareSplatRayWalk,
  type SplatRayWalkPlan
} from './splat-ray-walk-nodes';
import {validateSplatWritableStatus, type GPUSplatScene} from './splat-scene';

export {
  getGPUSplatLiDARRayCount,
  getGPUSplatSimulateLiDARParameterValues,
  getSplatLiDARRayOnCPU,
  GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH,
  type GPUSplatLiDARPatternProps,
  type GPUSplatLiDARSettings,
  type SplatLiDARRay,
  type SplatLiDARRaySettings
} from './splat-lidar-parameters';

/** Bound on the published unsigned reduction's levels and final publication. */
const LIDAR_REDUCTION_NODE_ALLOWANCE = 8;
const STATUS_FIELDS = ['firstReturnCount', 'candidateOverflow'] as const;
const OUTPUT_FORMATS = {
  ranges: 'float32',
  positions: 'float32x3',
  intensities: 'float32',
  returnCounts: 'uint32',
  validity: 'uint32',
  sourceRows: 'uint32',
  lastRanges: 'float32',
  lastPositions: 'float32x3',
  lastSourceRows: 'uint32'
} as const;

/** Scalar destinations, both rewritten each run. */
export type GPUSplatSimulateLiDARStatus = Required<GPUCandidateStatusPort> & {
  /** Number of valid first returns across the full beam array. */
  firstReturnCount: GPUStatusScalar;
};

/** One caller-owned row per beam, preserving beam indices even for misses. */
export type GPUSplatSimulateLiDAROutput = {
  /** Measured first-return range in scene units, or NaN when invalid. */
  ranges: GraphDataView<'float32'>;
  /** Scene-space first-return position, or three NaNs when invalid. */
  positions: GraphDataView<'float32x3'>;
  /** First-return proxy intensity evaluated at the geometric range, or NaN when invalid. */
  intensities: GraphDataView<'float32'>;
  /** Number of geometrically separated layers, saturated at 255. Zero for invalid rays or dropout. */
  returnCounts: GraphDataView<'uint32'>;
  /** One when a first return exists and passes the range gate, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Optional scene row selected for the first return, or 0xffffffff when absent. */
  sourceRows?: GraphDataView<'uint32'>;
  /** Last eligible response range, or NaN when absent. Independent of the first-return threshold. */
  lastRanges?: GraphDataView<'float32'>;
  /** Scene-space last-return position, or three NaNs when absent. */
  lastPositions?: GraphDataView<'float32x3'>;
  /** Optional scene row selected for the last return, or 0xffffffff when absent. */
  lastSourceRows?: GraphDataView<'uint32'>;
  /** Count of valid first returns and aggregated loss from the grid or the walk. */
  status: GPUSplatSimulateLiDARStatus;
};

/** Scanner layout, packed frame settings, scene and caller-owned destinations. */
export type GPUSplatSimulateLiDARProps = GPUSplatLiDARPatternProps & {
  /** Contributor and graph node ID prefix. */
  id?: string;
  /** Local planar scene context with a common length unit on all axes. */
  spatialContext?: GPUSpatialContext;
  /** Packed Gaussian scene indexed by rayGrid. */
  scene: GPUSplatScene;
  /** Current support-box grid for the same scene, including any supplied loss diagnostics. */
  rayGrid: GPUSplatRayGridPort;
  /** Float32 view from {@link getGPUSplatSimulateLiDARParameterValues}, for the chosen pattern. */
  parameters: GraphDataView<'float32'>;
  /** Enables stochastic range error and dropout. Defaults to false. */
  noise?: boolean;
  /** Maximum visited grid cells per ray. Defaults to 1024. */
  maximumRayCells?: number;
  /** Maximum entries read from one cell's row list. Defaults to 256. */
  maximumCellSplats?: number;
  /** Maximum sorted responses retained per cell, nearest first. Defaults to 32. */
  maximumCellResponses?: number;
  /** Packed destinations on distinct buffers, disjoint from all inputs. */
  output: GPUSplatSimulateLiDAROutput;
};

type ConstructionProps = GPUSplatSimulateLiDARProps &
  Partial<{
    channelCount: number;
    azimuthStepCount: number;
    width: number;
    height: number;
    directions: GraphDataView<'float32x3'>;
  }>;

type LiDARPatternField<Pattern extends GPUSplatLiDARPatternProps> = Pattern extends unknown
  ? keyof Pattern
  : never;

/**
 * Simulates a LiDAR survey of a Gaussian scene using float32 geometry and compositing.
 * In sensor coordinates x points forward, y left and z up. Spinning orders beams by
 * azimuth step then elevation channel, starting at the given azimuth and minimum elevation.
 * Raster uses pinhole pixel centres, with row zero at the top and column zero at the left.
 * Directions are normalized in the kernel. The column-major pose maps sensor to scene.
 *
 * For unit direction d, origin o, and inverse covariance P, a splat centred at mu
 * responds at t* = dᵀP(mu - o) / (dᵀPd), with alpha = min(0.99, opacity exp(-m²/2))
 * where m² is the squared Mahalanobis distance there. The shared walk composites accepted
 * in-gate peaks in ascending distance, ties by row. The first return is the first peak where
 * 1 - T (1 - alpha) reaches firstSurfaceOpacity. The 0.5 default matches first-surface
 * GPUSplatRaycast. LiDAR uses that crossing to decide that the scanner records an
 * observation, so it has no separate minimumOpacity gate (Raycast defaults that gate
 * to 1 / 255). The last is the final peak with
 * T alpha >= lastReturnMinimumWeight before T < 1e-4 or the gate ends. The first return
 * adds positive weight. A response of weight zero can qualify for last return and layers
 * when minimumAlpha and the applicable minimum weight are zero. A gap strictly
 * greater than layerGap between consecutive peaks meeting layerMinimumWeight starts a layer.
 * Point positions are o + range d. Intensity is an uncalibrated proxy
 * opacityRow * abs(dot(d, shortestAxis)), optionally multiplied by
 * (referenceRange / geometricRange)^2. The falloff proxy is zero at zero or subnormal
 * range and saturates at the largest finite float32.
 *
 * Per-frame: contents of scene, rayGrid and directions views, the packed pose, angles,
 * gate, alpha/weight/layer thresholds, falloff, reference range, noise spread, dropout and seed,
 * and the written output bytes. Noise uses one Philox block per beam and seed, with independent
 * Gaussian errors for first and last ranges and a shared Bernoulli dropout. Both reported
 * ranges must still pass the gate. With noise off, ranges are geometric peak distances.
 * Compile-time: id, spatialContext, pattern, channelCount/azimuthStepCount or width/height
 * or directions length, noise, scene/grid and parameter view identities and shapes, chosen
 * outputs, maximumRayCells, maximumCellSplats and maximumCellResponses.
 *
 * GPU_SPLAT_MAXIMUM_RAY_COUNT (2,097,152) bounds beam indexing and result storage. Each scan
 * axis and their product respect this bound. GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS (2,097,152)
 * bounds packed scene storage. GPU_SPLAT_MAXIMUM_RAY_CELLS (24,576) bounds the grid traversal,
 * GPU_SPLAT_MAXIMUM_CELL_SPLATS (4,096) the cell prefix, and GPU_SPLAT_MAXIMUM_CELL_RESPONSES
 * (128) the ordered per-thread response storage. The grid port's voxel limits bound axis size
 * (8,192) and cell count (33,554,432). The fixed layer-count saturation at 255 bounds the
 * survey diagnostic. Packed views and scratch must fit the device's storage-binding budget.
 * Use validateSplatRayGridQueryCompatibility to check the allocated scene row count
 * before building a grid for the scanner.
 *
 * Masked or invalid scene rows contribute nothing. Invalid directions, misses and rejected or
 * dropped first returns publish validity zero and NaN first-return floats. The layer count
 * remains geometric even if no first return reaches the opacity threshold. A last observation
 * can exist independently. Requested source-row columns identify each returned point's splat
 * and use 0xffffffff for a missing observation. Status firstReturnCount sums first-return
 * validity across the full beam array.
 * Status candidateOverflow is one when grid overflow or a supplied candidateOverflow or
 * unresolvedCount is nonzero, a supplied complete is zero, or the walk detects candidate loss
 * or an inconclusive layer gap or generated point gate.
 * The flag qualifies both the reported observations and their count. Both status words are
 * rewritten on every run, including scans with zero beams.
 *
 * Use a local Cartesian scene close to its origin, rebasing distant coordinates with
 * GPUSplatTransform. General point positions use rounded ranges. For noiseless axial hits on a
 * sphere, the distance residual corrects positions that rounding moves outside its axial support.
 * Layer counts use rounded distances and flag loss when the recovered gap changes the decision.
 * Normalization can shift an oblique generated beam's hit past either inclusive range bound,
 * even for a nonzero-width gate. Only single-distance gates flag this loss through candidateOverflow.
 * Use supplied scene-frame directions with an identity rotation for exact range-boundary tests.
 * The result preserves beam order and is a synthetic sample of splat
 * responses without radiometric calibration, motion within a scan, or point compaction.
 */
export class GPUSplatSimulateLiDAR implements GPUCommandNodeProducer {
  /** Contributor and graph node ID prefix. */
  readonly id: string;
  /** Resolved planar Cartesian scene context. */
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound on declared nodes including the valid-return reduction. */
  readonly estimatedCommandNodeCount: number;

  private readonly plan: SplatRayWalkPlan;
  private readonly firstReturnCount: GraphDataView<'uint32'>;
  private readonly firstReturnCountReduction: GPUReduction<'uint32'>;

  /** Validates and snapshots the scan shape and packed ports. */
  constructor(props: GPUSplatSimulateLiDARProps) {
    const constructionProps: ConstructionProps = props;
    const captured = captureConstructionFields(constructionProps, [
      'id',
      'spatialContext',
      'scene',
      'rayGrid',
      'pattern',
      'channelCount',
      'azimuthStepCount',
      'width',
      'height',
      'directions',
      'parameters',
      'noise',
      'maximumRayCells',
      'maximumCellSplats',
      'maximumCellResponses',
      'output'
    ]);
    const {parameters} = captured;
    const id = captured.id ?? SPLAT_LIDAR_IDENTIFIER;
    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, captured.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );
    // Check that the tuple includes the keys from every branch before restoring their correlation.
    type CapturedPattern = Pick<typeof captured, LiDARPatternField<GPUSplatLiDARPatternProps>>;
    const pattern = captured as CapturedPattern & Readonly<GPUSplatLiDARPatternProps>;
    const rayCount = getSplatLiDARRayCount(id, pattern);
    if (pattern.pattern === 'directions') {
      validateSinglePackedView(pattern.directions, ['float32x3'], `${id} directions`);
    }
    validateRequirement(id, parameters != null, 'parameters must be given');
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    validateViewLength(id, 'parameters', parameters, GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH);
    validateRequirement(
      id,
      captured.noise === undefined || typeof captured.noise === 'boolean',
      'noise must be a boolean'
    );
    const noise = captured.noise ?? false;

    validateRequirement(id, captured.output != null, 'output must be given');
    const output = captureConstructionFields(captured.output, [
      'ranges',
      'positions',
      'intensities',
      'returnCounts',
      'validity',
      'sourceRows',
      'lastRanges',
      'lastPositions',
      'lastSourceRows',
      'status'
    ]);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    for (const name of STATUS_FIELDS) {
      const view = status[name];
      validateRequirement(id, view != null, `output.status.${name} must be given`);
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }
    const outputViews = {
      ranges: output.ranges,
      positions: output.positions,
      intensities: output.intensities,
      returnCounts: output.returnCounts,
      validity: output.validity,
      ...(output.sourceRows !== undefined ? {sourceRows: output.sourceRows} : {}),
      ...(output.lastRanges !== undefined ? {lastRanges: output.lastRanges} : {}),
      ...(output.lastPositions !== undefined ? {lastPositions: output.lastPositions} : {}),
      ...(output.lastSourceRows !== undefined ? {lastSourceRows: output.lastSourceRows} : {})
    };
    for (const [name, view] of Object.entries(outputViews)) {
      validateRequirement(id, view != null, `output.${name} must be given`);
      validateSinglePackedView(
        view,
        [OUTPUT_FORMATS[name as keyof typeof OUTPUT_FORMATS]],
        `${id} output.${name}`
      );
      validateViewLength(id, `output.${name}`, view, rayCount);
    }
    const noisePurpose = noise ? PHILOX_PURPOSES.splatSimulateLiDAR.id : undefined;
    this.plan = prepareSplatRayWalk({
      id,
      operation: 'GPUSplatSimulateLiDAR',
      scene: captured.scene,
      rayGrid: captured.rayGrid,
      dispatch: {
        kind: 'generated',
        rayCount,
        generate: getSplatLiDARRayGeneration(pattern, noise)
      },
      walk: 'ordered',
      parameters,
      minimumAlpha: {parameterIndex: SPLAT_LIDAR_PARAMETER_WORD.minimumAlpha},
      includeZeroAlphaResponses: true,
      inputs: pattern.pattern === 'directions' ? {directions: pattern.directions} : undefined,
      outputs: outputViews,
      candidateOverflow: status.candidateOverflow,
      maximumRayCells: captured.maximumRayCells,
      maximumCellSplats: captured.maximumCellSplats,
      maximumCellResponses: captured.maximumCellResponses,
      ...getSplatLiDARHooks(output, noisePurpose)
    });
    const {scene, rayGrid, inputs} = this.plan;
    validateGraphOutputsDisjointFromInputs(
      id,
      {'output.status.firstReturnCount': status.firstReturnCount},
      {
        ...Object.fromEntries(Object.entries(scene).map(([name, view]) => [`scene.${name}`, view])),
        ...inputs,
        parameters,
        cellOffsets: rayGrid.cellOffsets,
        sceneRows: rayGrid.sceneRows,
        gridParameters: rayGrid.parameters,
        ...Object.fromEntries(
          Object.entries(rayGrid.status).map(([name, view]) => [`rayGrid.status.${name}`, view])
        ),
        ...outputViews,
        'output.status.candidateOverflow': status.candidateOverflow
      }
    );

    this.firstReturnCount = status.firstReturnCount;
    this.firstReturnCountReduction = new GPUReduction({
      id: `${id}-valid-return-count`,
      input: output.validity,
      output: status.firstReturnCount,
      operation: 'sum'
    });
    this.estimatedCommandNodeCount =
      this.plan.estimatedCommandNodeCount + (rayCount === 0 ? 1 : LIDAR_REDUCTION_NODE_ALLOWANCE);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares the shared ordered walk and sums valid first-return rows. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, {
      'output.status.firstReturnCount': this.firstReturnCount
    });
    return [
      ...getSplatRayWalkNodes(graph, this.plan),
      ...this.firstReturnCountReduction.getCommandNodes(graph)
    ];
  }
}
