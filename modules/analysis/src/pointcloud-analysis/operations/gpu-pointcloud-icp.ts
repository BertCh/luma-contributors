// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import {createTransientView, GPUSort} from '@luma.gl/graph/gpu-core';
import {
  validateCommandNodeBudget,
  validateGraphPorts,
  validateOption,
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  getPlaneMomentsSource,
  getPlaneSolveSource,
  POINT_CLOUD_PLANE_ICP_BLOCK_WORDS
} from './pointcloud-plane-icp';
import {
  createPointCloudGridIndex,
  validatePointCloudSearchGrid,
  validatePointCloudGridIndexBindings,
  type PointCloudGrid
} from './pointcloud-grid-index';
import {
  getPointCloudKernelNodes,
  validatePointCloudPackedViews,
  validatePointCloudScratchBindings
} from './pointcloud-kernel-nodes';
import {
  GPU_POINT_CLOUD_MAXIMUM_ICP_ITERATIONS,
  GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK
} from './pointcloud-limits';
import {
  getPointCloudAbsoluteTransform,
  getPointCloudLocalTransform
} from './pointcloud-local-origin';
import {POINT_CLOUD_ICP_CORRESPONDENCE_WGSL} from './pointcloud-icp-correspondence-wgsl';

import {
  getPointCloudRuntimeKernelNodes,
  validatePointCloudDispatchParameterBindings
} from './pointcloud-chunk-kernel-nodes';
import {
  getPointCloudICPMergeSource,
  POINT_CLOUD_ICP_MERGE_BLOCK_COUNT
} from './pointcloud-icp-reduction';
import {
  getPointCloudICPCoarseLayout,
  getPointCloudICPCoarseNodes,
  POINT_CLOUD_ICP_COARSE_NODE_ALLOWANCE
} from './pointcloud-icp-coarse';
import {
  POINT_CLOUD_ICP_HORN_MATRIX_WGSL,
  POINT_CLOUD_ICP_HORN_ROTATION_WGSL
} from './pointcloud-icp-horn-wgsl';
import {
  getPointCloudICPTrimCheckpointNodes,
  getPointCloudICPTrimGatedNodes,
  POINT_CLOUD_ICP_TRIM_SORT_NODE_ALLOWANCE,
  POINT_CLOUD_ICP_TRIM_SORT_WORKGROUP_SIZE
} from './pointcloud-icp-trim';

// A public grid sort/build uses fewer than 512 nodes at uint32 lengths.
const POINT_CLOUD_ICP_INDEX_NODE_ALLOWANCE = 512;
// Solver/reducer slots include three common words, two settings and up to seven offsets.
const POINT_CLOUD_ICP_MAXIMUM_DISPATCH_WORD_COUNT = 12;

// Float32 history counts represent every integer up to 2^24. This cap applies only to trimming.
const POINT_CLOUD_ICP_MAXIMUM_TRIMMED_SOURCE_COUNT = 0x1000000;

/** Six scalar settings followed by the local column-major 4x4 initial transform. */
export const GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH = 22;

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';

export type GPUPointCloudICPSettings = {
  /** Positive inclusive correspondence distance with a finite, nonzero float32 square. */
  maximumDistance: number;
  /** Nonnegative translation-step tolerance; default 1e-5. */
  translationTolerance?: number;
  /** Nonnegative rotation-column-change tolerance; default 1e-5. */
  rotationTolerance?: number;
  /** Positive finite float32 scale; default 1. Only Tukey also requires a finite nonzero square. */
  robustScale?: number;
  /** Match the contributor's compile-time robust.method; default tukey preserves earlier validation. */
  robustMethod?: 'huber' | 'tukey';
  /** Absolute column-major rigid initial transform; default identity. */
  initialTransform?: readonly number[];
};

/**
 * Pack per-frame ICP thresholds and the initial transform for a caller-owned GPUParameterBuffer.
 * @param settings Per-frame distance, robust scale, convergence tolerances and initial transform.
 * @param origin The contributor's compile-time local origin, when present.
 */
export function getGPUPointCloudICPParameterValues(
  settings: GPUPointCloudICPSettings,
  origin?: readonly [number, number, number]
): Float32Array {
  const identifier = 'gpu-pointcloud-icp';
  validateFiniteNumber(identifier, 'maximumDistance', settings.maximumDistance);
  validateRequirement(
    identifier,
    Math.fround(settings.maximumDistance) > 0 &&
      Math.fround(settings.maximumDistance ** 2) > 0 &&
      Number.isFinite(Math.fround(settings.maximumDistance ** 2)),
    'maximumDistance must be positive with a finite nonzero float32 square'
  );
  validateFiniteNumber(
    identifier,
    'translationTolerance',
    settings.translationTolerance ?? 1e-5,
    0
  );
  validateFiniteNumber(identifier, 'rotationTolerance', settings.rotationTolerance ?? 1e-5, 0);
  const robustScale = settings.robustScale ?? 1;
  validateFiniteNumber(identifier, 'robustScale', robustScale);
  validateRequirement(identifier, Math.fround(robustScale) > 0, 'robustScale must be positive');
  const robustMethod = settings.robustMethod ?? 'tukey';
  validateRequirement(
    identifier,
    robustMethod === 'huber' || robustMethod === 'tukey',
    "robustMethod must be 'huber' or 'tukey'"
  );
  const robustScaleSquared = robustScale ** 2;
  const hasFiniteNonzeroSquare =
    Math.fround(robustScaleSquared) > 0 && Number.isFinite(Math.fround(robustScaleSquared));
  if (robustMethod === 'tukey') {
    validateRequirement(
      identifier,
      hasFiniteNonzeroSquare,
      'robustScale must have a finite nonzero float32 square for the tukey method'
    );
  }
  const initialTransform = getPointCloudICPInitialTransform(identifier, {
    initialTransform: capturePointCloudICPInitialTransform(settings.initialTransform),
    origin
  });
  return new Float32Array([
    settings.maximumDistance,
    settings.maximumDistance ** 2,
    robustScale,
    // Huber only reads the unsquared scale. Keep its unused square slot finite and nonzero.
    hasFiniteNonzeroSquare ? robustScaleSquared : 1,
    settings.translationTolerance ?? 1e-5,
    settings.rotationTolerance ?? 1e-5,
    ...initialTransform
  ]);
}

export type GPUPointCloudICPOutput = {
  /** Column-major 4x4 rigid transform. */
  transform: GraphDataView<'float32'>;
  /**
   * One vec3 per iteration: pre-update inlier count, RMSE, translation step length.
   * Frozen rounds repeat their count and residual with a zero step. A rejected trimmed
   * update reports a zero step.
   */
  history: GraphDataView<'float32x3'>;
  /** Final-transform correspondence flags in original source order. */
  inlierMask: GraphDataView<'uint32'>;
  /**
   * One row holding a status code (a value, not a bit set), published after the last iteration:
   * `GPU_POINT_CLOUD_ICP_STATUS_CONVERGED` (0) both steps fell below their tolerances,
   * `..._ITERATION_LIMIT` (1) the iteration budget ran out first (the transform is still the last
   * iterate), `..._INSUFFICIENT_MATCHES` (2) fewer than three inlier matches (six under point-to-plane)
   * or fewer than requested by overlapRatio,
   * `..._DEGENERATE` (3) the solution is not unique (the two largest eigenvalues of the Horn matrix
   * agree to 1e-6, or a pivot of the point-to-plane normal matrix, scaled to a unit diagonal, is at
   * or below 1e-5), `..._EIGENSOLVE_EXHAUSTED` (4) the point-to-point Jacobi eigensolve did not
   * converge within eight cyclic sweeps (48 pair rotations). After a code of 2, 3 or 4 the transform is the
   * last good iterate.
   */
  status: GraphDataView<'uint32'>;
  /** Optional diagnostics for the global initializer. Required when globalAlignment is true. */
  globalAlignment?: {
    status: {
      /** One uint32 row. One when globalAlignment is enabled, zero otherwise. */
      approximation: GraphDataView<'uint32'>;
    };
  };
};

export type GPUPointCloudICPProps = {
  /** Per-frame thresholds and initial transform; overrides constructor numeric settings. */
  parameters?: GraphDataView<'float32'>;
  id?: string;
  source: GraphDataView<'float32x3'>;
  target: GraphDataView<'float32x3'>;
  /**
   * Float64 origin that `source`, `target` and `targetGrid` were made relative to on the CPU (see
   * `makePointCloudLocalPositions`). Absolute float32 positions lose millimetres beyond ~1e5 m;
   * with an origin the GPU runs in the local frame, `initialTransform` stays absolute, and the
   * published `transform` is local: convert it with {@link GPUPointCloudICP.getAbsoluteTransform}.
   */
  origin?: readonly [number, number, number];
  /** Column-major rigid transform, source to target frame (absolute when `origin` is set). Defaults to identity. */
  initialTransform?: readonly number[];
  maximumDistance: number;
  /**
   * Exact static target index, rebuilt each encoding. Target points outside this extent are excluded explicitly.
   * Required above `GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK` source-target pairs: without it every
   * source point scans every target point and the constructor refuses larger inputs.
   */
  targetGrid?: PointCloudGrid;
  /**
   * Default point-to-point. Point-to-plane requires finite target normals and a full-rank
   * six-parameter system. Its Gauss-Newton moments are taken about the centroid of the matched
   * source points and the system is scaled to a unit diagonal, so the rank test does not depend on
   * the coordinate unit or on the distance from the origin.
   */
  metric?: 'point-to-point' | 'point-to-plane';
  targetNormals?: GraphDataView<'float32x3'>;
  /** Iteratively reweighted rigid least squares; scale is in coordinate units. Default is unweighted. */
  robust?: {method: 'huber' | 'tukey'; scale: number};
  /**
   * Optional fixed source overlap in (0, 1]. Fit the closest ceil(source.length × overlapRatio)
   * pairs each round. Requires unweighted point-to-point ICP and at least that many eligible
   * pairs inside maximumDistance. The ratio sets the compile-time fit range.
   */
  overlapRatio?: number;
  /**
   * Try a bounded, descriptor-free PCA and four-point initial alignment. The caller-provided
   * initial pose remains a candidate. Requires output.globalAlignment.status.approximation.
   * PCA uses coordinates scaled by the largest absolute sample coordinate. Use origin-relative
   * positions when a shared offset makes the normalized second scatter eigenvalue at most 1e-30.
   */
  globalAlignment?: boolean;
  /** Compile-time iteration budget, 1–100; default 20. */
  maximumIterations?: number;
  translationTolerance?: number;
  rotationTolerance?: number;
  /** Caller-owned result views; their contents are written by the graph. */
  output: GPUPointCloudICPOutput;
};

/** `GPUPointCloudICP` status code: converged within both tolerances. */
export const GPU_POINT_CLOUD_ICP_STATUS_CONVERGED = 0;
/** `GPUPointCloudICP` status code: the iteration budget was exhausted. */
export const GPU_POINT_CLOUD_ICP_STATUS_ITERATION_LIMIT = 1;
/** `GPUPointCloudICP` status code: fewer than the fit's required inlier matches. */
export const GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES = 2;
/** `GPUPointCloudICP` status code: degenerate (non-unique) rotation. */
export const GPU_POINT_CLOUD_ICP_STATUS_DEGENERATE = 3;
/** `GPUPointCloudICP` status code: the eigensolve did not converge. */
export const GPU_POINT_CLOUD_ICP_STATUS_EIGENSOLVE_EXHAUSTED = 4;

const IDENTITY_TRANSFORM = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

function capturePointCloudICPInitialTransform(
  initialTransform?: readonly number[]
): readonly number[] | undefined {
  if (initialTransform == null) return undefined;
  // Materialize missing indices so every() validates all 16 words, including the translation.
  return Object.freeze(
    initialTransform.length === 16
      ? Array.from({length: 16}, (_, index) =>
          Object.hasOwn(initialTransform, index) ? initialTransform[index] : NaN
        )
      : []
  );
}

function getPointCloudICPInitialTransform(
  identifier: string,
  props: Pick<GPUPointCloudICPProps, 'initialTransform' | 'origin'>
): readonly number[] {
  const initial = props.initialTransform ?? IDENTITY_TRANSFORM;
  validateRequirement(
    identifier,
    initial.length === 16 &&
      initial.every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value))),
    'initialTransform must hold 16 finite float32 numbers'
  );
  validateRequirement(
    identifier,
    initial[3] === 0 && initial[7] === 0 && initial[11] === 0 && initial[15] === 1,
    'initialTransform must be a column-major rigid transform with bottom row 0, 0, 0, 1'
  );
  // Initial rotation must be orthonormal and proper, not a scaling/reflection matrix.
  for (let first = 0; first < 3; first++)
    for (let second = 0; second < 3; second++) {
      let product = 0;
      for (let axis = 0; axis < 3; axis++)
        product += initial[first * 4 + axis] * initial[second * 4 + axis];
      validateRequirement(
        identifier,
        Math.abs(product - Number(first === second)) < 1e-4,
        'initialTransform rotation must be orthonormal'
      );
    }
  const determinant =
    initial[0] * (initial[5] * initial[10] - initial[9] * initial[6]) -
    initial[4] * (initial[1] * initial[10] - initial[9] * initial[2]) +
    initial[8] * (initial[1] * initial[6] - initial[5] * initial[2]);
  validateRequirement(
    identifier,
    determinant > 0,
    'initialTransform rotation must not be a reflection'
  );
  if (props.origin) {
    validateRequirement(
      identifier,
      props.origin.every(Number.isFinite),
      'origin must hold finite numbers'
    );
  }
  const localInitialTransform = props.origin
    ? getPointCloudLocalTransform(initial, props.origin)
    : initial;
  validateRequirement(
    identifier,
    localInitialTransform.every(value => Number.isFinite(Math.fround(value))),
    'initialTransform in the local frame must hold 16 finite float32 values'
  );
  return localInitialTransform;
}

const CONSTRUCTION_FIELDS = [
  'parameters',
  'id',
  'source',
  'target',
  'origin',
  'initialTransform',
  'maximumDistance',
  'targetGrid',
  'metric',
  'targetNormals',
  'robust',
  'overlapRatio',
  'globalAlignment',
  'maximumIterations',
  'translationTolerance',
  'rotationTolerance',
  'output'
] as const satisfies readonly (keyof GPUPointCloudICPProps)[];
const OUTPUT_FIELDS = [
  'transform',
  'history',
  'inlierMask',
  'status',
  'globalAlignment'
] as const satisfies readonly (keyof GPUPointCloudICPProps['output'])[];

type GPUPointCloudICPSnapshot = Readonly<
  Pick<GPUPointCloudICPProps, Exclude<(typeof CONSTRUCTION_FIELDS)[number], 'output'>> & {
    output: Readonly<Pick<GPUPointCloudICPProps['output'], (typeof OUTPUT_FIELDS)[number]>>;
  }
>;

/**
 * Bounded GPU iterative closest point registration with point-to-point and point-to-plane metrics and distance rejection.
 * Per-frame: input contents and parameters (maximumDistance, robust scale, convergence tolerances
 * and initialTransform). Compile-time: maximumIterations, metric, robust
 * method, targetGrid, overlapRatio, globalAlignment, origin and view shapes.
 * Centered block moments merge through a fixed-order, bounded 256-way tree;
 * floating-point rounding may differ from a serial sum. Without parameters, numeric props
 * retain their constructor-time behavior. The total iteration budget is 1–100, default 20.
 */
export class GPUPointCloudICP implements GPUCommandNodeProducer {
  readonly props: GPUPointCloudICPSnapshot;
  readonly id: string;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  /** Initial transform in the local frame of `origin` (identity origin when omitted). */
  private readonly localInitialTransform: readonly number[];
  private readonly trimmedPointCount: number | undefined;
  constructor(inputProps: GPUPointCloudICPProps) {
    const captured = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    this.id = captured.id ?? 'gpu-pointcloud-icp';
    const grid =
      captured.targetGrid &&
      captureConstructionFields(captured.targetGrid, ['origin', 'cellSize', 'dimensions']);
    const output = captured.output && captureConstructionFields(captured.output, OUTPUT_FIELDS);
    const alignmentOutput = output?.globalAlignment;
    validateRequirement(
      this.id,
      alignmentOutput === undefined ||
        (alignmentOutput !== null &&
          typeof alignmentOutput === 'object' &&
          !Array.isArray(alignmentOutput)),
      'output.globalAlignment must be a status container object'
    );
    const statusContainer =
      alignmentOutput && captureConstructionFields(alignmentOutput, ['status']).status;
    validateRequirement(
      this.id,
      statusContainer === undefined ||
        (statusContainer !== null &&
          typeof statusContainer === 'object' &&
          !Array.isArray(statusContainer)),
      'output.globalAlignment.status must be a status object'
    );
    const alignmentStatus =
      statusContainer &&
      captureWritableStatusFields(
        this.id,
        statusContainer,
        ['approximation'],
        'output.globalAlignment.status'
      );
    const props = Object.freeze({
      ...captured,
      ...(grid && {
        targetGrid: Object.freeze({
          ...grid,
          origin: Array.isArray(grid.origin)
            ? (Object.freeze(grid.origin.slice()) as PointCloudGrid['origin'])
            : grid.origin,
          dimensions: Array.isArray(grid.dimensions)
            ? (Object.freeze(grid.dimensions.slice()) as PointCloudGrid['dimensions'])
            : grid.dimensions
        })
      }),
      ...(captured.origin && {origin: Object.freeze([...captured.origin] as const)}),
      ...(captured.initialTransform != null && {
        initialTransform: capturePointCloudICPInitialTransform(captured.initialTransform)
      }),
      ...(captured.robust &&
        typeof captured.robust === 'object' && {
          robust: captureConstructionFields(captured.robust, ['method', 'scale'])
        }),
      output:
        output &&
        Object.freeze({
          transform: output.transform,
          history: output.history,
          inlierMask: output.inlierMask,
          status: output.status,
          ...(alignmentStatus && {
            globalAlignment: Object.freeze({status: alignmentStatus})
          })
        })
    });
    validateRequirement(
      this.id,
      props.globalAlignment === undefined || typeof props.globalAlignment === 'boolean',
      'globalAlignment must be a boolean'
    );
    validateGraphPorts(this.id, props, {
      source: {required: true, viewType: 'data', formats: ['float32x3']},
      target: {required: true, viewType: 'data', formats: ['float32x3']},
      targetNormals: {required: false, viewType: 'data', formats: ['float32x3']},
      parameters: {required: false, viewType: 'data', formats: ['float32']},
      'output.transform': {required: true, viewType: 'data', formats: ['float32']},
      'output.history': {required: true, viewType: 'data', formats: ['float32x3']},
      'output.inlierMask': {required: true, viewType: 'data', formats: ['uint32']},
      'output.status': {required: true, viewType: 'data', formats: ['uint32']},
      'output.globalAlignment.status.approximation': {
        required: props.globalAlignment === true || alignmentOutput !== undefined,
        viewType: 'data',
        formats: ['uint32']
      }
    });
    this.props = props;
    const approximation = props.output.globalAlignment?.status.approximation;
    validatePointCloudPackedViews(
      this.id,
      {
        source: props.source,
        target: props.target,
        targetNormals: props.metric === 'point-to-plane' ? props.targetNormals : undefined,
        parameters: props.parameters
      },
      {
        transform: props.output.transform,
        history: props.output.history,
        inlierMask: props.output.inlierMask,
        status: props.output.status,
        approximation
      },
      [
        {outputs: {transform: props.output.transform, status: props.output.status, approximation}},
        {inputs: {parameters: props.parameters}, outputs: {history: props.output.history}},
        {
          inputs: {
            targetNormals: props.metric === 'point-to-plane' ? props.targetNormals : undefined
          },
          outputs: {inlierMask: props.output.inlierMask}
        }
      ]
    );
    this.maximumIterations = props.maximumIterations ?? 20;
    validateCapacity(
      this.id,
      'maximumIterations',
      this.maximumIterations,
      1,
      GPU_POINT_CLOUD_MAXIMUM_ICP_ITERATIONS
    );
    if (props.overlapRatio !== undefined) {
      validateRequirement(
        this.id,
        Number.isFinite(props.overlapRatio) && props.overlapRatio > 0 && props.overlapRatio <= 1,
        'overlapRatio must be in (0, 1]'
      );
      validateRequirement(
        this.id,
        props.metric === undefined || props.metric === 'point-to-point',
        "overlapRatio requires metric 'point-to-point'"
      );
      validateRequirement(
        this.id,
        props.robust === undefined,
        'overlapRatio requires robust to be omitted'
      );
      validateMaximumCount(
        this.id,
        'source.length for overlapRatio',
        props.source.length,
        POINT_CLOUD_ICP_MAXIMUM_TRIMMED_SOURCE_COUNT
      );
    }
    this.trimmedPointCount =
      props.overlapRatio === undefined
        ? undefined
        : Math.ceil(props.source.length * props.overlapRatio);
    let partialCount = Math.ceil(
      (this.trimmedPointCount ?? props.source.length) / POINT_CLOUD_ICP_MERGE_BLOCK_COUNT
    );
    let mergeLevels = 0;
    while (partialCount > 1) {
      partialCount = Math.ceil(partialCount / POINT_CLOUD_ICP_MERGE_BLOCK_COUNT);
      mergeLevels++;
    }
    this.estimatedCommandNodeCount =
      4 +
      this.maximumIterations * (4 + mergeLevels * 2) +
      (props.targetGrid ? POINT_CLOUD_ICP_INDEX_NODE_ALLOWANCE : 0) +
      (this.trimmedPointCount !== undefined && props.source.length > 0
        ? 7 +
          2 * (this.maximumIterations + 1 + mergeLevels) +
          (this.maximumIterations + 2) * POINT_CLOUD_ICP_TRIM_SORT_NODE_ALLOWANCE
        : 0) +
      (props.globalAlignment ? POINT_CLOUD_ICP_COARSE_NODE_ALLOWANCE : 0);
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
    validateFiniteNumber(this.id, 'maximumDistance', props.maximumDistance);
    validateRequirement(
      this.id,
      props.maximumDistance > 0 &&
        Math.fround(props.maximumDistance ** 2) > 0 &&
        Number.isFinite(Math.fround(props.maximumDistance ** 2)),
      'maximumDistance must be positive with a finite nonzero float32 square'
    );
    validateFiniteNumber(this.id, 'translationTolerance', props.translationTolerance ?? 1e-5, 0);
    validateFiniteNumber(this.id, 'rotationTolerance', props.rotationTolerance ?? 1e-5, 0);
    validateViewLength(this.id, 'transform', props.output.transform, 16);
    validateViewLength(this.id, 'history', props.output.history, this.maximumIterations);
    validateViewLength(this.id, 'inlierMask', props.output.inlierMask, props.source.length);
    validateViewLength(this.id, 'status', props.output.status, 1);
    if (approximation) {
      validateViewLength(this.id, 'output.globalAlignment.status.approximation', approximation, 1);
    }
    validateOption(this.id, 'metric', props.metric ?? 'point-to-point', [
      'point-to-point',
      'point-to-plane'
    ]);
    if (props.metric === 'point-to-plane') {
      validateRequirement(
        this.id,
        props.targetNormals?.length === props.target.length,
        'targetNormals must hold one row per target point for the point-to-plane metric'
      );
    }
    if (props.robust) {
      validateOption(this.id, 'robust.method', props.robust.method, ['huber', 'tukey']);
      validateFiniteNumber(this.id, 'robust.scale', props.robust.scale);
      validateRequirement(
        this.id,
        Math.fround(props.robust.scale) > 0,
        'robust.scale must be positive'
      );
      if (props.robust.method === 'tukey') {
        // Tukey weights divide by the squared scale in float32.
        validateRequirement(
          this.id,
          Math.fround(props.robust.scale ** 2) > 0 &&
            Number.isFinite(Math.fround(props.robust.scale ** 2)),
          'robust.scale must have a finite nonzero float32 square for the tukey method'
        );
      }
    }
    this.localInitialTransform = getPointCloudICPInitialTransform(this.id, props);
    if (props.parameters) {
      validateViewLength(
        this.id,
        'parameters',
        props.parameters,
        GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH
      );
    }
    if (props.targetGrid) {
      validatePointCloudSearchGrid(this.id, 'targetGrid', props.targetGrid);
    } else {
      // Brute force is never the silent default at scale (contributor contract rule 3).
      validateRequirement(
        this.id,
        props.source.length * props.target.length <= GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK,
        `source x target is ${props.source.length * props.target.length}, above the ${GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK} limit of a search without an index; pass targetGrid`
      );
    }
  }
  /** Converts a published local-frame `transform` readback to the absolute frame of `origin`. */
  getAbsoluteTransform(localTransform: ArrayLike<number>): number[] {
    return this.props.origin
      ? getPointCloudAbsoluteTransform(localTransform, this.props.origin)
      : Array.from(localTransform);
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      source,
      target,
      parameters,
      output: {transform, history, inlierMask, status}
    } = this.props;
    const approximation = this.props.output.globalAlignment?.status.approximation;
    const trim = this.trimmedPointCount !== undefined && source.length > 0;
    const fitPointCount = this.trimmedPointCount ?? source.length;
    const minimumFitCount = Math.max(3, this.trimmedPointCount ?? 3);
    const blockCount = Math.ceil(fitPointCount / 256);
    const coarseLayout =
      this.props.globalAlignment && source.length >= 3 && target.length >= 3
        ? getPointCloudICPCoarseLayout(source.length, target.length)
        : undefined;
    validateGraphChunkBindingRanges(graph, this.id, {
      source,
      target,
      transform,
      history,
      inlierMask,
      status,
      approximation,
      parameters,
      targetNormals: this.props.metric === 'point-to-plane' ? this.props.targetNormals : undefined
    });
    validatePointCloudScratchBindings(graph, this.id, {
      'ICP matches': source.length * 12,
      'ICP weights and match IDs': source.length * 4,
      'ICP block moments':
        blockCount *
        (this.props.metric === 'point-to-plane' ? POINT_CLOUD_PLANE_ICP_BLOCK_WORDS : 18) *
        4,
      'ICP state': 17 * 4,
      ...(trim && {
        'ICP trim keys and rows': source.length * 4,
        'ICP trim sort histogram':
          Math.ceil(source.length / POINT_CLOUD_ICP_TRIM_SORT_WORKGROUP_SIZE) * 16 * 4,
        'ICP trim indirect dispatch slots': (POINT_CLOUD_ICP_TRIM_SORT_NODE_ALLOWANCE + 4) * 12
      }),
      ...(coarseLayout && {
        'ICP coarse source samples': coarseLayout.sourceSampleCount * 12,
        'ICP coarse target samples': coarseLayout.targetSampleCount * 12,
        'ICP coarse target sample rows': coarseLayout.targetSampleCount * 4,
        'ICP coarse PCA frames': 8 * 12,
        'ICP coarse hypothesis scores and IDs': coarseLayout.hypothesisCount * 4
      })
    });
    if (this.props.targetGrid)
      validatePointCloudGridIndexBindings(graph, this.id, target, this.props.targetGrid.dimensions);
    validatePointCloudDispatchParameterBindings(
      graph,
      this.id,
      POINT_CLOUD_ICP_MAXIMUM_DISPATCH_WORD_COUNT,
      1
    );
    const states = [0, 1].map(value =>
      createTransientView(graph, `${this.id}-state-${value}`, 'float32', 17)
    );
    const matches = createTransientView(graph, `${this.id}-matches`, 'float32x3', source.length);
    const pointToPlane = this.props.metric === 'point-to-plane';
    const matchIds = pointToPlane
      ? createTransientView(graph, `${this.id}-match-ids`, 'uint32', source.length)
      : undefined;
    const ranking = trim
      ? {
          residualKeys: createTransientView(
            graph,
            `${this.id}-residual-keys`,
            'uint32',
            source.length
          ),
          sourceRows: createTransientView(graph, `${this.id}-source-rows`, 'uint32', source.length),
          rankedKeys: createTransientView(graph, `${this.id}-ranked-keys`, 'uint32', source.length),
          rankedRows: createTransientView(graph, `${this.id}-ranked-rows`, 'uint32', source.length)
        }
      : undefined;
    const trimState = ranking
      ? {
          progress: createTransientView(graph, `${this.id}-trim-progress`, 'uint32', 2),
          acceptedState: createTransientView(graph, `${this.id}-trim-accepted`, 'float32', 17),
          frozenHistory: createTransientView(
            graph,
            `${this.id}-trim-frozen-history`,
            'float32x3',
            1
          )
        }
      : undefined;
    const weights = ranking
      ? undefined
      : createTransientView(graph, `${this.id}-weights`, 'float32', source.length);
    const moments = createTransientView(
      graph,
      `${this.id}-moments`,
      'float32',
      blockCount * (pointToPlane ? POINT_CLOUD_PLANE_ICP_BLOCK_WORDS : 18)
    );
    const momentLevels = [moments];
    const mergeCounts: number[] = [];
    let partialCount = blockCount;
    while (partialCount > 1) {
      mergeCounts.push(partialCount);
      partialCount = Math.ceil(partialCount / POINT_CLOUD_ICP_MERGE_BLOCK_COUNT);
      momentLevels.push(
        createTransientView(
          graph,
          `${this.id}-moment-level-${momentLevels.length}`,
          'float32',
          partialCount * (pointToPlane ? POINT_CLOUD_PLANE_ICP_BLOCK_WORDS : 18)
        )
      );
    }
    const rootMoments = momentLevels.at(-1)!;
    const initial = this.localInitialTransform;
    const initialState = coarseLayout
      ? createTransientView(graph, `${this.id}-caller-state`, 'float32', 17)
      : states[0];
    const nodes = getPointCloudKernelNodes(graph, {
      id: `${this.id}-initialize`,
      length: 1,
      inputs: parameters ? {parameters} : {},
      outputs: {state: initialState},
      body: parameters
        ? 'for (var entry = 0u; entry < 16u; entry++) { writeState(entry, readParameters(entry + 6u)); } writeState(16u, 1.0);'
        : `${initial.map((value, index) => `writeState(${index}u, ${Math.fround(value)});`).join('\n')} writeState(16u, 1.0);`
    });
    const loadTransform = `let rotation = mat3x3f(vec3f(readState(0u),readState(1u),readState(2u)), vec3f(readState(4u),readState(5u),readState(6u)), vec3f(readState(8u),readState(9u),readState(10u)));
let translation = vec3f(readState(12u),readState(13u),readState(14u));`;
    const indexed = this.props.targetGrid
      ? createPointCloudGridIndex(graph, `${this.id}-target-index`, target, this.props.targetGrid)
      : undefined;
    if (indexed) nodes.push(...indexed.nodes);
    const maximumDistance = parameters
      ? 'readParameters(0u)'
      : getWGSLFloatLiteral(this.props.maximumDistance);
    const maximumDistanceSquared = parameters
      ? 'readParameters(1u)'
      : getWGSLFloatLiteral(this.props.maximumDistance ** 2);
    const robust = this.props.robust;
    const weightExpression = !robust
      ? '1.0'
      : robust.method === 'huber'
        ? `min(1.0,getScaledQuotient(${parameters ? 'readParameters(2u)' : Math.fround(robust.scale)},max(sqrt(distanceSquared),1e-30),1.0,0))`
        : `pow(max(0.0,1.0-getScaledQuotient(distanceSquared,${parameters ? 'readParameters(3u)' : Math.fround(robust.scale ** 2)},1.0,0)),2.0)`;
    if (coarseLayout) {
      nodes.push(
        ...getPointCloudICPCoarseNodes(graph, {
          id: `${this.id}-coarse`,
          source,
          targetPositions: target,
          initialState,
          state: states[0],
          parameters,
          maximumDistance,
          maximumDistanceSquared,
          weightExpression,
          targetNormals: pointToPlane ? this.props.targetNormals : undefined,
          targetIndex: indexed && {sortedIndices: indexed.sortedIndices, offsets: indexed.offsets}
        })
      );
    }
    if (ranking && trimState) {
      nodes.push(
        ...getPointCloudKernelNodes(graph, {
          id: `${this.id}-source-rows`,
          length: source.length,
          inputs: {},
          outputs: {sourceRows: ranking.sourceRows, progress: trimState.progress},
          body: 'writeSourceRows(index, index); if (index == 0u) { writeProgress(0u, 1u); writeProgress(1u, 0u); }'
        })
      );
    }
    let candidateStart = `for (var candidate=0u;candidate<${target.length}u;candidate++){`;
    let candidateEnd = '}';
    if (indexed && this.props.targetGrid) {
      const grid = this.props.targetGrid;
      // Clamp in floating point before integer conversion; large radius/cell ratios and
      // queries outside the grid must not overflow signed cell coordinates.
      candidateStart = `let displacement=position-vec3f(${grid.origin.map(getWGSLFloatLiteral).join(',')});
let lower=vec3i(clamp(floor(getPointCloudQuotient3(displacement-vec3f(maximumDistance),${getWGSLFloatLiteral(grid.cellSize)}))-vec3f(1.0),vec3f(0.0),vec3f(${grid.dimensions.join(',')})));
let upper=vec3i(clamp(floor(getPointCloudQuotient3(displacement+vec3f(maximumDistance),${getWGSLFloatLiteral(grid.cellSize)}))+vec3f(1.0),vec3f(-1.0),vec3f(${grid.dimensions.map(value => value - 1).join(',')})));
for(var depth=lower.z;depth<=upper.z;depth++){for(var row=lower.y;row<=upper.y;row++){for(var column=lower.x;column<=upper.x;column++){
let cell=(u32(depth)*${grid.dimensions[1]}u+u32(row))*${grid.dimensions[0]}u+u32(column);
for(var slot=readOffsets(cell);slot<readOffsets(cell+1u);slot++){let candidate=readSortedIndices(slot);`;
      candidateEnd = '}}}}';
    }
    const writeCorrespondence = ranking
      ? 'writeResidualKeys(index, select(0xffffffffu, bitcast<u32>(distanceSquared) & 0x7fffffffu, nearestId != 0xffffffffu));'
      : `let weight=select(0.0,${weightExpression},nearestId!=0xffffffffu);
writeWeights(index,weight);`;
    const momentLoopStart = ranking
      ? `for(var rank=index*256u;rank<min((index+1u)*256u,${fitPointCount}u);rank++){
 if(readRankedKeys(rank)==0xffffffffu){break;}
 let point=readRankedRows(rank);let weight=1.0;count++;`
      : `for(var point=index*256u;point<min((index+1u)*256u,${source.length}u);point++){
 let weight=readWeights(point);if(weight<=0.0){continue;}count++;`;
    const correspondence = (iteration: number | 'rollback', state: GraphDataView<'float32'>) => {
      const matchNodes = getPointCloudKernelNodes(graph, {
        id: `${this.id}-match-${iteration}`,
        length: source.length,
        inputs: {
          source,
          ...(parameters ? {parameters} : {}),
          targetPositions: target,
          state,
          ...(indexed ? {sortedIndices: indexed.sortedIndices, offsets: indexed.offsets} : {})
        },
        // Derive matched plane positions from their IDs in the moments pass. Point-to-point
        // masks are published once at the end. Both paths fit eight bindings with an index and
        // runtime parameters.
        outputs: {
          ...(ranking ? {residualKeys: ranking.residualKeys} : {weights: weights!}),
          ...(matchIds ? {matchIds} : {matches})
        },
        declarations: POINT_CLOUD_ICP_CORRESPONDENCE_WGSL,
        body: `${loadTransform}
let position = rotation * readSource(index) + translation;
let maximumDistance = ${maximumDistance};
let maximumDistanceSquared = ${maximumDistanceSquared};
var nearest=vec3f(0.0);var nearestId=0xffffffffu;var distanceSquared=maximumDistanceSquared;
if(all((bitcast<vec3u>(position) & vec3u(0x7f800000u)) != vec3u(0x7f800000u))){
 ${candidateStart}
 let point = readTargetPositions(candidate);
 let difference = point - position;
 if (!all((bitcast<vec3u>(difference) & vec3u(0x7fffffffu)) < vec3u(0x7f800000u))) { continue; }
 let distance = dot(difference, difference);
 if (!isPointCloudICPPairWithinCutoff(point, position, distance, maximumDistance, maximumDistanceSquared)) { continue; }
 if (!isPreferredPointCloudICPPair(point, position, distance, candidate, nearest, distanceSquared, nearestId)) { continue; }
 nearestId = candidate; nearest = point; distanceSquared = distance;
 ${candidateEnd}
}
${writeCorrespondence}${matchIds ? 'writeMatchIds(index,nearestId);' : 'writeMatches(index,nearest);'}`
      });
      if (ranking) {
        // Stable equal-residual ties retain the ascending source row order of sourceRows.
        matchNodes.push(
          ...new GPUSort({
            id: `${this.id}-trim-${iteration}`,
            keys: ranking.residualKeys,
            values: ranking.sourceRows,
            outputKeys: ranking.rankedKeys,
            outputValues: ranking.rankedRows,
            algorithm:
              source.length <= POINT_CLOUD_ICP_TRIM_SORT_WORKGROUP_SIZE ? 'bitonic' : 'radix'
          }).getCommandNodes(graph)
        );
      }
      return matchNodes;
    };
    const evaluation = (iteration: number) => {
      const proposal = states[iteration % 2];
      const work = correspondence(iteration, proposal);
      work.push(
        ...getPointCloudKernelNodes(graph, {
          id: `${this.id}-moments-${iteration}`,
          length: blockCount,
          inputs: {
            source,
            ...(pointToPlane ? {targetPositions: target} : {matches}),
            ...(ranking
              ? {rankedKeys: ranking.rankedKeys, rankedRows: ranking.rankedRows}
              : {weights: weights!}),
            state: proposal,
            ...(matchIds ? {matchIds, targetNormals: this.props.targetNormals!} : {})
          },
          outputs: {moments},
          declarations: pointToPlane
            ? 'fn readMatches(row: u32) -> vec3f { return readTargetPositions(readMatchIds(row)); }'
            : undefined,
          body: pointToPlane
            ? getPlaneMomentsSource(loadTransform, source.length)
            : `${loadTransform}
var count=0u;var weightSum=0.0;var residualSum=0.0;var sourceMean=vec3f(0.0);var targetMean=vec3f(0.0);
var covariance=mat3x3f(vec3f(0.0),vec3f(0.0),vec3f(0.0));
${momentLoopStart}
 let transformed=rotation*readSource(point)+translation;let matched=readMatches(point);
 let sourceDelta=transformed-sourceMean;weightSum+=weight;sourceMean+=sourceDelta*(weight/weightSum);targetMean+=(matched-targetMean)*(weight/weightSum);
 let targetDelta=matched-targetMean;
 covariance+=mat3x3f(sourceDelta*targetDelta.x,sourceDelta*targetDelta.y,sourceDelta*targetDelta.z)*weight;
 let difference=matched-transformed;residualSum+=weight*dot(difference,difference);
}
let base=index*18u;writeMoments(base,f32(count));writeMoments(base+1u,weightSum);writeMoments(base+2u,residualSum);
for(var axis=0u;axis<3u;axis++){writeMoments(base+3u+axis,sourceMean[axis]);writeMoments(base+6u+axis,targetMean[axis]);}
for(var column=0u;column<3u;column++){for(var row=0u;row<3u;row++){writeMoments(base+9u+column*3u+row,covariance[column][row]);}}`
        })
      );
      for (const [level, inputCount] of mergeCounts.entries()) {
        work.push(
          ...getPointCloudRuntimeKernelNodes(graph, {
            id: `${this.id}-merge-${iteration}-${level}`,
            length: Math.ceil(inputCount / POINT_CLOUD_ICP_MERGE_BLOCK_COUNT),
            inputs: {partials: momentLevels[level]},
            outputs: {moments: momentLevels[level + 1]},
            runtimeWords: [inputCount],
            body: getPointCloudICPMergeSource(pointToPlane)
          })
        );
      }
      if (trimState) {
        nodes.push(
          ...getPointCloudICPTrimGatedNodes(graph, {
            id: `${this.id}-trim-gate-${iteration}`,
            sourceCount: source.length,
            sortId: `${this.id}-trim-${iteration}`,
            trimState,
            proposal,
            work
          }),
          ...getPointCloudICPTrimCheckpointNodes(graph, {
            id: `${this.id}-trim-checkpoint-${iteration}`,
            iteration,
            maximumIterations: this.maximumIterations,
            minimumFitCount,
            trimState,
            proposal,
            moments: rootMoments,
            history
          })
        );
      } else {
        nodes.push(...work);
      }
    };
    for (let iteration = 0; iteration < this.maximumIterations; iteration++) {
      evaluation(iteration);
      nodes.push(
        ...getPointCloudRuntimeKernelNodes(graph, {
          id: `${this.id}-solve-${iteration}`,
          length: 1,
          runtimeWords: [iteration, blockCount ? 1 : 0],
          inputs: {
            moments: rootMoments,
            state: states[iteration % 2],
            ...(parameters ? {parameters} : {}),
            ...(trimState
              ? {progress: trimState.progress, frozenHistory: trimState.frozenHistory}
              : {})
          },
          outputs: {next: states[(iteration + 1) % 2], history},
          declarations: pointToPlane ? undefined : IS_FINITE_VALUE_WGSL + getSymmetricEigenWGSL(4),
          body: pointToPlane
            ? getPlaneSolveSource(
                loadTransform,
                'readDispatchParameter(1u)',
                'readDispatchParameter(0u)',
                parameters ? 'readParameters(4u)' : (this.props.translationTolerance ?? 1e-5),
                parameters ? 'readParameters(5u)' : (this.props.rotationTolerance ?? 1e-5)
              )
            : `${
                trimState
                  ? `
if (readProgress(0u) == 0u) {
  writeHistory(readDispatchParameter(0u), readFrozenHistory(0u));
  return;
}
`
                  : ''
              }${loadTransform}
for (var entry = 0u; entry < 17u; entry++) { writeNext(entry, readState(entry)); }
var count=0u;var weightSum=0.0;var residualSum=0.0;var sourceMean=vec3f(0.0);var targetMean=vec3f(0.0);
var covariance=mat3x3f(vec3f(0.0),vec3f(0.0),vec3f(0.0));
for(var batchIndex=0u;batchIndex<readDispatchParameter(1u);batchIndex++){
 let base=batchIndex*18u;let weight=readMoments(base+1u);if(weight<=0.0){continue;}
 count+=u32(readMoments(base));residualSum+=readMoments(base+2u);
 let firstMean=vec3f(readMoments(base+3u),readMoments(base+4u),readMoments(base+5u));
 let secondMean=vec3f(readMoments(base+6u),readMoments(base+7u),readMoments(base+8u));
 let firstDelta=firstMean-sourceMean;let secondDelta=secondMean-targetMean;
 let nextWeight=weightSum+weight;
 covariance+=mat3x3f(firstDelta*secondDelta.x,firstDelta*secondDelta.y,firstDelta*secondDelta.z)*(weightSum*weight/nextWeight);
 for(var column=0u;column<3u;column++){for(var row=0u;row<3u;row++){covariance[column][row]+=readMoments(base+9u+column*3u+row);}}
 sourceMean+=firstDelta*(weight/nextWeight);targetMean+=secondDelta*(weight/nextWeight);weightSum=nextWeight;
}
let residual=sqrt(residualSum/max(weightSum,1e-30));
writeHistory(readDispatchParameter(0u),vec3f(f32(count),residual,0.0));
if(readState(16u)!=1.0){return;}if(count<${minimumFitCount}u||weightSum<=0.0){writeNext(16u,${GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES}.0);return;}
covariance*=1.0/weightSum;
${POINT_CLOUD_ICP_HORN_MATRIX_WGSL}
if (decomposition.status != 0u) { writeNext(16u,${GPU_POINT_CLOUD_ICP_STATUS_EIGENSOLVE_EXHAUSTED}.0); return; }
let largest = decomposition.values[3];
let runnerUp = decomposition.values[2];
if (!(largest - runnerUp > max(abs(largest) * 1e-6,1e-30))) { writeNext(16u,${GPU_POINT_CLOUD_ICP_STATUS_DEGENERATE}.0); return; }
${POINT_CLOUD_ICP_HORN_ROTATION_WGSL}
let deltaTranslation = targetMean - deltaRotation * sourceMean;
let updatedRotation = deltaRotation * rotation; let updatedTranslation = deltaRotation * translation + deltaTranslation;
for (var column = 0u; column < 3u; column++) { for (var row = 0u; row < 3u; row++) { writeNext(column*4u+row, updatedRotation[column][row]); } }
writeNext(12u,updatedTranslation.x); writeNext(13u,updatedTranslation.y); writeNext(14u,updatedTranslation.z);
let step = length(deltaTranslation);
let rotationStep = max(max(length(deltaRotation[0]-vec3f(1,0,0)),length(deltaRotation[1]-vec3f(0,1,0))),length(deltaRotation[2]-vec3f(0,0,1)));
if (step <= ${parameters ? 'readParameters(4u)' : Math.fround(this.props.translationTolerance ?? 1e-5)} && rotationStep <= ${parameters ? 'readParameters(5u)' : Math.fround(this.props.rotationTolerance ?? 1e-5)}) { writeNext(16u,${GPU_POINT_CLOUD_ICP_STATUS_CONVERGED}.0); }
writeHistory(readDispatchParameter(0u),vec3f(f32(count),residual,step));`
        })
      );
    }
    if (trimState) {
      evaluation(this.maximumIterations);
      nodes.push(
        ...getPointCloudICPTrimGatedNodes(graph, {
          id: `${this.id}-trim-rollback-gate`,
          sourceCount: source.length,
          sortId: `${this.id}-trim-rollback`,
          trimState,
          work: correspondence('rollback', trimState.acceptedState)
        })
      );
    } else {
      nodes.push(...correspondence(this.maximumIterations, states[this.maximumIterations % 2]));
    }
    if (matchIds)
      nodes.push(
        ...getPointCloudKernelNodes(graph, {
          id: `${this.id}-final-plane-mask`,
          length: source.length,
          inputs: {weights: weights!, matchIds, targetNormals: this.props.targetNormals!},
          outputs: {inlierMask},
          body: `var valid=false;if(readWeights(index)>0.0){let normal=safeNormal(readTargetNormals(readMatchIds(index)));valid=dot(normal,normal)>0.5;}writeInlierMask(index,u32(valid));`
        })
      );
    if (!matchIds) {
      nodes.push(
        ...getPointCloudKernelNodes(graph, {
          id: `${this.id}-final-mask`,
          length: source.length,
          inputs: ranking
            ? {rankedKeys: ranking.rankedKeys, rankedRows: ranking.rankedRows}
            : {weights: weights!},
          outputs: {inlierMask},
          // The upstream sort is a permutation of all source rows, so each row is written
          // exactly once even when its key is a missing match or its rank is outside the prefix.
          body: ranking
            ? `writeInlierMask(readRankedRows(index), u32(index < ${fitPointCount}u && readRankedKeys(index) != 0xffffffffu));`
            : 'writeInlierMask(index, u32(readWeights(index) > 0.0));'
        })
      );
    }
    nodes.push(
      ...getPointCloudKernelNodes(graph, {
        id: `${this.id}-publish`,
        length: 1,
        inputs: {state: trimState?.acceptedState ?? states[this.maximumIterations % 2]},
        outputs: {transform, status, ...(approximation ? {approximation} : {})},
        body:
          'for (var entry = 0u; entry < 16u; entry++) { writeTransform(entry,readState(entry)); } writeStatus(0u,u32(readState(16u)));' +
          (approximation ? ` writeApproximation(0u, ${this.props.globalAlignment ? 1 : 0}u);` : '')
      })
    );
    return nodes;
  }
}
