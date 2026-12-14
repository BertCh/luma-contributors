// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCandidateStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getSplatCompositeNodes,
  prepareSplatComposite,
  validateSplatCompositeThreshold,
  type SplatCompositePlan
} from './splat-composite-nodes';
import type {GPUSplatFramePort} from './splat-frame-port';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA} from './splat-limits';
import {validateSplatWritableStatus} from './splat-scene';

const IDENTIFIER = 'gpu-splat-coverage';
const STATUS_FIELDS = ['candidateOverflow', 'precisionCullCount'] as const;

/** Float32 words in the per-frame coverage settings view. */
export const GPU_SPLAT_COVERAGE_PARAMETER_LENGTH = 2;

/** Per-frame alpha and validity thresholds for coverage. */
export type GPUSplatCoverageSettings = {
  /** Smallest contributing alpha, in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest valid accumulated opacity, in [0, 1]. One never passes. Defaults to 1 / 255. */
  minimumOpacity?: number;
};

/** Packs `[minimumAlpha, minimumOpacity]` for a float32 `GPUParameterBuffer`. */
export function getGPUSplatCoverageParameterValues(
  settings: GPUSplatCoverageSettings = {}
): Float32Array {
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const minimumOpacity = settings.minimumOpacity ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  validateSplatCompositeThreshold(IDENTIFIER, 'minimumAlpha', minimumAlpha);
  validateSplatCompositeThreshold(IDENTIFIER, 'minimumOpacity', minimumOpacity);
  return new Float32Array([minimumAlpha, minimumOpacity]);
}

/** Caller-owned rasters in row-major order, with one row of each view per pixel. */
export type GPUSplatCoverageOutput = {
  /** Accumulated opacity, from zero for an empty walk to one for full opacity. */
  opacity: GraphDataView<'float32'>;
  /** Remaining transparency, `prod(1 - alpha)` over contributing rows. */
  transmittance?: GraphDataView<'float32'>;
  /**
   * Sum of capped contributing alphas without transmittance weighting. May exceed one.
   * For the uncapped Gaussian field on a slice, see GPUSplatCrossSection.
   */
  alphaSum?: GraphDataView<'float32'>;
  /** Number of contributing rows visited by the bounded walk. */
  count?: GraphDataView<'uint32'>;
  /** One when a positive weight contributed and accumulated opacity reaches minimumOpacity. */
  validity?: GraphDataView<'uint32'>;
  /** Capacity loss on the frame or tile walk, plus an optional precision count destination. */
  status: Required<Pick<GPUCandidateStatusPort, 'candidateOverflow'>> & {
    precisionCullCount?: GraphDataView<'uint32'>;
  };
};

/** Input frame, thresholds and caller-owned coverage outputs. */
export type GPUSplatCoverageProps = GPUSplatCoverageSettings & {
  /** Optional contributor and graph node ID prefix. */
  id?: string;
  /** Projected or sliced frame of a local Cartesian splat scene. */
  frame: GPUSplatFramePort;
  /** Packed float32 settings, which override the literal threshold props when supplied. */
  parameters?: GraphDataView<'float32'>;
  /** Compile-time cap on listed rows inspected per pixel. Defaults to 4096. */
  maximumTileSplats?: number;
  /** Output views; each must use a separate buffer from other outputs and all inputs. */
  output: GPUSplatCoverageOutput;
};

/**
 * Computes float32 coverage at each pixel centre of a perspective, orthographic or slice frame.
 * For each listed row, alpha is `min(0.99, amplitude * exp(-Q / 2))` for the projected conic
 * quadratic `Q`. Rows below minimumAlpha contribute nothing. Opacity is `1 - T`, where
 * `T = prod(1 - alpha)`, alphaSum is `sum(alpha)`, and count is the number of included rows.
 * Perspective and orthographic frames visit front to back and stop once T falls below 1e-4.
 * Slice frames include all qualifying rows within the cap, regardless of T.
 *
 * Per-frame: frame and output view contents and the two thresholds in parameters. When omitted,
 * minimumAlpha and minimumOpacity are constructor defaults or fixed literal values. Compile-time:
 * frame kind and dimensions, tile size, row count, view shapes and identities, maximumTileSplats,
 * optional output selection and id.
 *
 * GPU_SPLAT_MAXIMUM_TILE_SPLATS (65536) bounds the per-pixel serial work.
 * GPU_SPLAT_MAXIMUM_TILE_SIZE (64) bounds the tile edge.
 * GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds each pixel axis and keeps pixel centres
 * representable in float32. Each packed view must also fit the device's storage binding limit.
 *
 * Masked, invalid and culled scene rows were excluded from the frame and make no contribution.
 * An empty walk gives opacity, alphaSum and count zero and transmittance one. Validity requires a
 * positive-weight visit and tests accumulated opacity inclusively before rounding the raster.
 * The packed 0.99 cutoff means decimal 0.99. A finite walk never passes a cutoff of one,
 * even when the stored opacity rounds to one or the stored transmittance underflows.
 * The required candidateOverflow scalar is one if frame pair capacity dropped pairs or any
 * tile exceeds maximumTileSplats, even if early termination finishes that tile. The readable
 * status always exposes the frame's precisionCullCount and uses graph-owned storage when the
 * caller omits the destination.
 * Truncated results are written.
 *
 * The minimumAlpha test uses the rounded float32 response. Very small off-centre falloff can
 * round to the centre's response and pass a cutoff set exactly at that value.
 *
 * Coordinates are pixel-space in a frame derived from a local Cartesian scene. Coverage performs
 * no scene projection, colour rendering, terrain inference or scene-row validation.
 */
export class GPUSplatCoverage implements GPUCommandNodeProducer {
  /** Contributor ID and graph node prefix. */
  readonly id: string;
  /** Number of nodes declared for this output shape and tile capacity. */
  readonly estimatedCommandNodeCount: number;

  /** Readable coverage status. Both words are rewritten each submission. */
  readonly status: Readonly<Required<GPUSplatCoverageOutput['status']>>;

  private readonly plan: SplatCompositePlan;
  private readonly validity?: GraphDataView<'uint32'>;
  private readonly opacity: GraphDataView<'float32'>;

  /** Validates and snapshots the frame, settings and output views. */
  constructor(sourceProps: GPUSplatCoverageProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'frame',
      'parameters',
      'minimumAlpha',
      'minimumOpacity',
      'maximumTileSplats',
      'output'
    ]);
    const id = props.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(id, props.output != null, 'output must be given');
    const {opacity, transmittance, alphaSum, count, validity, status} = captureConstructionFields(
      props.output,
      ['opacity', 'transmittance', 'alphaSum', 'count', 'validity', 'status']
    );
    validateSplatWritableStatus(id, status, STATUS_FIELDS);
    const {candidateOverflow, precisionCullCount} = captureConstructionFields(
      status,
      STATUS_FIELDS
    );
    validateRequirement(id, opacity != null, 'output.opacity must be given');
    validateSinglePackedView(opacity, ['float32'], `${id} output.opacity`);
    this.opacity = opacity;
    this.validity = validity;
    const {parameters} = props;
    const minimumAlpha = props.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
    const minimumOpacity = props.minimumOpacity ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
    if (parameters) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_COVERAGE_PARAMETER_LENGTH);
    } else {
      validateSplatCompositeThreshold(id, 'minimumAlpha', minimumAlpha);
      validateSplatCompositeThreshold(id, 'minimumOpacity', minimumOpacity);
    }

    this.plan = prepareSplatComposite({
      id,
      operation: 'GPUSplatCoverage',
      frame: props.frame,
      parameters,
      initialParameterValues: parameters
        ? undefined
        : Float32Array.of(minimumAlpha, minimumOpacity),
      includePreciseCompositing: true,
      maximumTileSplats: props.maximumTileSplats,
      outputs: {
        ...(!validity ? {opacity} : {}),
        ...(transmittance ? {transmittance} : {}),
        ...(alphaSum ? {alphaSum} : {}),
        ...(count ? {count} : {}),
        ...(validity ? {validity} : {})
      },
      additionalOutputs: validity ? {opacity} : undefined,
      candidateOverflow,
      precisionStatus: {precisionCullCount},
      initialize: alphaSum ? 'var summedAlpha = vec2f(0.0);' : undefined,
      visit: alphaSum
        ? `addSplatCompensated(&summedAlpha, alphaWords.x);
addSplatCompensated(&summedAlpha, alphaWords.y);`
        : undefined,
      finish: [
        validity
          ? `let valid = hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask);
writeValidity(index, bitcast<u32>(opacity) | select(0u, 0x80000000u, valid));`
          : 'writeOpacity(index, opacity);',
        transmittance ? 'writeTransmittance(index, transmittance);' : '',
        alphaSum ? 'writeAlphaSum(index, getSplatCompensated(summedAlpha));' : '',
        count ? 'writeCount(index, contributionCount);' : ''
      ].join('\n')
    });
    const pixelCount = this.plan.invocationCount;
    for (const [name, view, format] of [
      ['opacity', opacity, 'float32'],
      ['transmittance', transmittance, 'float32'],
      ['alphaSum', alphaSum, 'float32'],
      ['count', count, 'uint32'],
      ['validity', validity, 'uint32']
    ] as const) {
      if (!view) continue;
      validateSinglePackedView(view, [format], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, pixelCount);
    }
    this.estimatedCommandNodeCount =
      this.plan.estimatedCommandNodeCount + Number(Boolean(validity));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.status = Object.freeze({
      candidateOverflow,
      precisionCullCount: this.plan.precisionCullCount!
    });
  }

  /** Declares the bounded compositing pass and all requested raster and status writes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, opacity, plan, validity} = this;
    if (validity) {
      validateGraphChunkBindingRanges(graph, id, {
        'output.validity': validity,
        'output.opacity': opacity
      });
    }
    const nodes = getSplatCompositeNodes(graph, plan);
    if (!validity) return nodes;
    // Opacity is nonnegative. Its sign bit carries the walk's validity decision until publication.
    // This fits the core eight bindings without a scratch raster or another walk.
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-validity`,
        operation: 'GPUSplatCoverage',
        invocationCount: opacity.length,
        bindings: [
          {name: 'opacityOut', view: opacity, type: 'f32', access: 'read_write'},
          {name: 'validityOut', view: validity, type: 'u32', access: 'read_write'}
        ],
        body: `let packed = validityOut[validityOutOffset + index];
opacityOut[opacityOutOffset + index] = bitcast<f32>(packed & 0x7fffffffu);
validityOut[validityOutOffset + index] = packed >> 31u;`
      })
    );
    return nodes;
  }
}
