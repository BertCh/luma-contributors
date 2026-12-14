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
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSplatToPointCloudNodes} from './gpu-splat-to-point-cloud-nodes';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const SAMPLE_ID = 'gpu-splat-to-point-cloud';

// One packed reduction over at most 2^23 values has at most three 256-way levels and a publish.
const MAXIMUM_REDUCTION_NODES = 4;
// One packed scan at the same limit has at most three levels and two offset passes.
const MAXIMUM_SCAN_NODES = 5;

/** Maximum points per splat, bounding the sampling work one Gaussian can request. */
export const GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT = 4096;
/** Maximum requested point slots so even packed float32 RGBA fits a core 128 MiB binding. */
export const GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS = 8388608;
/** Maximum standardized radius, keeping the support square bounded and covering the useful tail. */
export const GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SIGMA = 8;
/** Largest Philox seed, preserving every bit of one unsigned key word. */
export const GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED = 0xffffffff;
/** Packed parameter word count: uint32 seed, then float32 cutoff and opacity stored as bits. */
export const GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH = 3;

/** Per-frame sampler settings. */
export type GPUSplatToPointCloudSettings = {
  /** Unsigned 32-bit Philox key word. Defaults to zero. */
  seed?: number;
  /** Mahalanobis cutoff in [0, 8]. Defaults to 3. Zero draws every point at the centre. */
  maximumSigma?: number;
  /** Keep opacities greater than or equal to this value in [0, 1]. Defaults to zero. */
  minimumOpacity?: number;
};

/** Packs settings for a caller-owned uint32 parameter buffer. */
export function getGPUSplatToPointCloudParameterValues(
  settings: GPUSplatToPointCloudSettings = {}
): Uint32Array {
  return packParameters(SAMPLE_ID, settings);
}

function packParameters(id: string, settings: GPUSplatToPointCloudSettings): Uint32Array {
  const {seed = 0, maximumSigma = 3, minimumOpacity = 0} = settings;
  validateCapacity(
    id,
    'seed',
    seed,
    0,
    GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED,
    'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED'
  );
  validateFiniteNumber(id, 'maximumSigma', maximumSigma, 0, GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SIGMA);
  validateFiniteNumber(id, 'minimumOpacity', minimumOpacity, 0, 1);
  const words = new Uint32Array(GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH);
  words[0] = seed;
  new Float32Array(words.buffer).set([maximumSigma, minimumOpacity], 1);
  return words;
}

/**
 * One-row uint32 counters and flags written on every run. The count excludes holes, and
 * requiredCount includes all kept points before compact clipping. Overflow reports compact
 * clipping, invalidCount counts invalid unmasked scene rows, and approximation reports centre
 * fallbacks. The optional complete word certifies there was neither clipping nor fallback.
 */
export type GPUSplatToPointCloudStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    'count' | 'requiredCount' | 'overflow' | 'invalidCount' | 'approximation'
  >
> &
  Pick<GPUBoundedResultStatusPort, 'complete'>;

/** Caller-owned packed views. Compact output is live on `[0, status.count)`. */
export type GPUSplatToPointCloudOutput = {
  /** Scene-space samples, packed xyz. Inactive slots have NaN in all three coordinates. */
  positions: GraphDataView<'float32x3'>;
  /** Scene row index, or 0xffffffff for an inactive slot. */
  sourceRows: GraphDataView<'uint32'>;
  /** One for a sample, zero for a hole or compact tail row. */
  validity: GraphDataView<'uint32'>;
  /** Copies the row's RGBA in the same format as scene.colors. Inactive slots are zero. */
  colors?: GPUSplatScene['colors'];
  /** Row opacity divided by samplesPerSplat. Inactive slots are zero. */
  weights?: GraphDataView<'float32'>;
  /** Counters, overflow, and fallback diagnostics. */
  status: GPUSplatToPointCloudStatus;
};

/** Inputs and destinations of one scene-space sampling operation. */
export type GPUSplatToPointCloudProps = GPUSplatToPointCloudSettings & {
  /** Identifier for graph nodes and validation messages. */
  id?: string;
  /** Single packed scene columns. */
  scene: GPUSplatScene;
  /** Local Cartesian coordinates in a linear unit. Defaults to the native planar context. */
  spatialContext?: GPUSpatialContext;
  /** Number of points requested per kept splat. */
  samplesPerSplat: number;
  /** Use each row's centre at sample index zero. Defaults to false. */
  includeCenters?: boolean;
  /** Pack valid points stably into the caller's capacity. Defaults to false. */
  compact?: boolean;
  /** Per-frame settings from getGPUSplatToPointCloudParameterValues, overriding literals. */
  parameters?: GraphDataView<'uint32'>;
  /** Destinations for points and status. Positions determine the compact capacity. */
  output: GPUSplatToPointCloudOutput;
};

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'approximation',
  'complete'
] as const;

/**
 * Converts decoded Gaussian splats to point samples for operations such as ground filtering
 * and registration. For centre `mu`, local-to-scene rotation `R`, and linear scales `s`,
 * a random sample is `mu + R diag(s) z`, with `z ~ N(0, I)` restricted to
 * `|z| <= maximumSigma`. The Philox counter uses the original row and sample index,
 * independent of output layout and which other rows are kept.
 *
 * Per-frame: scene contents, including mask and optional colors, and the seed, cutoff and opacity
 * threshold in parameters. Compile-time: id, spatialContext, samplesPerSplat, includeCenters, compact,
 * packed scene and output shapes, optional views, and settings supplied without a parameters view.
 * Samples per row are limited to 4096 to bound per-splat work. Total requested slots are limited
 * to 8388608 so float32 RGBA fits a 128 MiB binding. Parameters contain three uint32 words, with the
 * cutoff and threshold stored as float32 bits. The seed is a uint32 key word, sigma is in [0, 8]
 * (bounded squared support and useful Gaussian tail), and the opacity threshold is in [0, 1].
 * The sampler defaults to zero minimumOpacity because even transparent Gaussians can provide
 * geometry for registration. Image products such as GPUSplatCoverage default to
 * GPU_SPLAT_DEFAULT_MINIMUM_ALPHA (1/255) for visible surfaces.
 *
 * Rejection samples from a cube with a Gaussian density test for radii up to two sigma, and
 * from a standard normal via Box–Muller for larger radii. Conditional on acceptance the
 * distribution is the truncated Gaussian, up to float32 and random word discretization.
 * After 128 proposals (the per-point work bound), a draw that has not been accepted uses the centre.
 * A nonfinite world position or a stored float32 position that cannot be certified within the
 * Mahalanobis cutoff also uses the centre. These fallbacks add probability mass at the centre and
 * set approximation. An explicitly requested centre or zero radius does not count as a fallback.
 *
 * Masked, invalid and below-threshold rows are omitted. `invalidCount` counts invalid unmasked
 * rows once. Fixed layout retains each skipped row's slots, with NaN positions, validity zero,
 * sourceRows 0xffffffff and zero attributes. Compact layout preserves scene row then sample order
 * and rewrites the tail with the same inactive values on every run. Point-cloud consumers that skip
 * nonfinite positions can use the full view directly. Count is the number of valid points written
 * and the live-prefix length in compact mode. RequiredCount counts points before compact truncation,
 * overflow reports dropped points, approximation reports any written fallback, and optional
 * complete is one when neither occurred.
 *
 * Positions and calculations use float32 in a local linear Cartesian frame. Move the scene near
 * its origin with GPUSplatTransform for better spatial precision. This operation uses single packed
 * views and does no rendering, spatial registration, or coordinate reprojection.
 */
export class GPUSplatToPointCloud implements GPUCommandNodeProducer {
  /** Contributor ID used for graph nodes and validation messages. */
  readonly id: string;
  /** Conservative command node bound, including graph scan and reduction passes. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved linear planar scene context. */
  readonly spatialContext: GPUSpatialContext;
  private readonly scene: GPUSplatScene;
  private readonly output: GPUSplatToPointCloudOutput;
  private readonly samplesPerSplat: number;
  private readonly includeCenters: boolean;
  private readonly compact: boolean;
  private readonly parameters?: GraphDataView<'uint32'>;
  private readonly literalParameters?: Uint32Array;

  /** Snapshots the caller's port maps and validates all fixed shapes and settings. */
  constructor(props: GPUSplatToPointCloudProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'scene',
      'spatialContext',
      'samplesPerSplat',
      'includeCenters',
      'compact',
      'parameters',
      'seed',
      'maximumSigma',
      'minimumOpacity',
      'output'
    ]);
    const id = fields.id ?? SAMPLE_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(id, fields.scene != null, 'scene must be given');
    this.scene = snapshotSplatScene(fields.scene);
    this.samplesPerSplat = fields.samplesPerSplat;
    validateCapacity(
      id,
      'samplesPerSplat',
      this.samplesPerSplat,
      1,
      GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT,
      'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT'
    );
    const rowCount = validateSplatScene(id, this.scene);
    const pointCount = rowCount * this.samplesPerSplat;
    validateCapacity(
      id,
      'scene row count * samplesPerSplat',
      pointCount,
      0,
      GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS,
      'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS'
    );
    this.includeCenters = fields.includeCenters ?? false;
    this.compact = fields.compact ?? false;
    this.parameters = fields.parameters;
    if (this.parameters !== undefined) {
      validateSinglePackedView(this.parameters, ['uint32'], `${id} parameters`);
      validateViewLength(
        id,
        'parameters',
        this.parameters,
        GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH
      );
    } else {
      this.literalParameters = packParameters(id, fields);
    }
    validateRequirement(id, fields.output != null, 'output must be given');
    const output = captureConstructionFields(fields.output, [
      'positions',
      'sourceRows',
      'validity',
      'colors',
      'weights',
      'status'
    ]);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    const status = Object.freeze(captureConstructionFields(output.status, STATUS_FIELDS));
    this.output = Object.freeze({...output, status});
    validateSinglePackedView(output.positions, ['float32x3'], `${id} output.positions`);
    const capacity = output.positions.length;
    if (this.compact) {
      validateCapacity(id, 'output.positions.length', capacity, 0, pointCount);
    } else {
      validateViewLength(id, 'output.positions', output.positions, pointCount);
    }
    validateSinglePackedView(output.sourceRows, ['uint32'], `${id} output.sourceRows`);
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    const inputColors = this.scene.colors;
    if (output.colors !== undefined) {
      validateRequirement(
        id,
        inputColors !== undefined,
        'scene.colors is required for output.colors'
      );
      validateSinglePackedView(output.colors, [inputColors.format], `${id} output.colors`);
    }
    if (output.weights !== undefined) {
      validateSinglePackedView(output.weights, ['float32'], `${id} output.weights`);
    }
    const outputs: Record<string, GraphDataView> = {};
    for (const field of ['positions', 'sourceRows', 'validity', 'colors', 'weights'] as const) {
      const view = output[field];
      if (view === undefined) continue;
      validateViewLength(id, `output.${field}`, view, capacity);
      outputs[`output.${field}`] = view;
    }
    for (const field of STATUS_FIELDS) {
      const view = status[field];
      if (field === 'complete' && view === undefined) continue;
      const name = `output.status.${field}`;
      validateRequirement(id, view !== undefined, `${name} must be a one-row uint32 view`);
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      validateViewLength(id, name, view, 1);
      outputs[name] = view;
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      ...Object.fromEntries(
        Object.entries(this.scene).map(([name, view]) => [`scene.${name}`, view])
      ),
      parameters: this.parameters
    });
    validateDisjointWritableViews(
      id,
      Object.fromEntries(Object.entries(outputs).filter(([, view]) => view.length > 0)),
      {strictAlignedBindings: true}
    );

    this.estimatedCommandNodeCount =
      rowCount === 0
        ? STATUS_FIELDS.length - Number(status.complete === undefined)
        : 2 +
          Number(this.parameters === undefined) +
          Number(capacity > 0 && this.samplesPerSplat > Number(this.includeCenters)) +
          MAXIMUM_REDUCTION_NODES +
          (this.compact ? MAXIMUM_SCAN_NODES : MAXIMUM_REDUCTION_NODES) +
          (capacity ? 2 + MAXIMUM_REDUCTION_NODES + Number(this.compact) : 1);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares parallel row classification, sample generation, and status passes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getSplatToPointCloudNodes(graph, {
      id: this.id,
      scene: this.scene,
      output: this.output,
      samplesPerSplat: this.samplesPerSplat,
      includeCenters: this.includeCenters,
      compact: this.compact,
      parameters: this.parameters,
      literalParameters: this.literalParameters
    });
  }
}
