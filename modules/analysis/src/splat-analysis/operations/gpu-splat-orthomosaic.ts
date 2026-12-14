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
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getSplatCompositeNodes,
  prepareSplatComposite,
  validateSplatCompositeThreshold,
  type SplatCompositePlan
} from './splat-composite-nodes';
import type {GPUSplatFramePort} from './splat-frame-port';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA} from './splat-limits';
import {validateSplatWritableStatus, type GPUSplatScene} from './splat-scene';

const IDENTIFIER = 'gpu-splat-orthomosaic';
const STATUS_FIELDS = ['candidateOverflow'] as const;

/** Number of float32 words in a packed orthomosaic settings view. */
export const GPU_SPLAT_ORTHOMOSAIC_PARAMETER_LENGTH = 2;

/** Runtime alpha acceptance and pixel validity settings. */
export type GPUSplatOrthomosaicSettings = {
  /** Smallest contributing splat alpha, in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest valid pixel opacity, in [0, 1]. Defaults to 1 / 255. */
  minimumOpacity?: number;
};

/** Packs `[minimumAlpha, minimumOpacity]` for a float32 parameter buffer. */
export function getGPUSplatOrthomosaicParameterValues(
  settings: GPUSplatOrthomosaicSettings = {}
): Float32Array {
  return packOrthomosaicParameters(IDENTIFIER, settings);
}

function packOrthomosaicParameters(
  id: string,
  settings: GPUSplatOrthomosaicSettings
): Float32Array {
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const minimumOpacity = settings.minimumOpacity ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  validateSplatCompositeThreshold(id, 'minimumAlpha', minimumAlpha);
  validateSplatCompositeThreshold(id, 'minimumOpacity', minimumOpacity);
  return Float32Array.of(minimumAlpha, minimumOpacity);
}

/** Caller-owned packed rasters, one row of each view per pixel in north-to-south row order. */
export type GPUSplatOrthomosaicOutput = {
  /** Linear float32 RGBA. Invalid pixels are transparent black. */
  colors: GraphDataView<'float32x4'>;
  /** One RGBA8 word per pixel, red in the lowest byte and alpha in the highest. */
  packedColors?: GraphDataView<'uint32'>;
  /** One when a positive weight contributes and accumulated opacity reaches minimumOpacity, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** candidateOverflow is one if the frame reports loss or any tile exceeds the walk cap. */
  status: Required<Pick<GPUCandidateStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

/** Nadir frame, original scene colours, settings and caller-owned output views. */
export type GPUSplatOrthomosaicProps = GPUSplatOrthomosaicSettings & {
  /** Optional graph node ID prefix. */
  id?: string;
  /** Orthographic frame built with `getSplatNadirCamera` for the intended grid. */
  frame: GPUSplatFramePort;
  /** The original scene's packed linear RGBA column, in the same row order as the frame. */
  scene: Pick<GPUSplatScene, 'colors'>;
  /** Packed float32 settings. When supplied, these override the literal thresholds. */
  parameters?: GraphDataView<'float32'>;
  /** Whether to retain premultiplied linear RGB. Defaults to false (straight RGB). */
  premultiplied?: boolean;
  /** Transfer for packed RGB: clamp for 'linear' (default), or clamp and encode for 'srgb'. */
  packedColorTransfer?: 'linear' | 'srgb';
  /** Maximum listed splat rows inspected per pixel. Defaults to 4096. */
  maximumTileSplats?: number;
  /** Each output uses a different buffer from all inputs and other outputs. */
  output: GPUSplatOrthomosaicOutput;
};

const ENCODE_SRGB_WGSL = /* wgsl */ `
fn encodeOrthomosaicSrgb(linear: vec3f) -> vec3f {
  return select(
    12.92 * linear,
    1.055 * pow(linear, vec3f(1.0 / 2.4)) - vec3f(0.055),
    linear > vec3f(0.0031308));
}`;

/**
 * Composites base colours top down at the pixel centres of a north-up orthographic frame.
 * With per-splat alpha from the projected Gaussian and incoming transmittance T, float32
 * RGB accumulates `sum(T * alpha * color.rgb)` with a rounding correction per channel, and
 * output opacity is `1 - prod(1 - alpha)`. The walk stops below transmittance 1e-4.
 * Validity requires a positive-weight visit and uses the shared two-word opacity comparison
 * before rounding output opacity. At valid pixels, straight RGB divides the RGB sum
 * by opacity; premultiplied RGB retains the sum. Invalid pixels are transparent black in
 * both rasters. The scene colour's alpha channel is ignored: opacity comes from the splat
 * opacity column used to build the frame. Nonfinite base RGB components contribute as zero.
 * Optional RGBA8 clamps RGB to [0, 1], applies the chosen RGB transfer and quantizes; alpha is
 * linear. With premultiplied sRGB output, encoding is applied to the premultiplied linear RGB.
 *
 * Per-frame: contents of `frame`, `scene.colors` and `parameters` (minimumAlpha and
 * minimumOpacity). Compile-time: `id`, frame kind and shape, tile layout, packed view shapes
 * and bindings (including `output` and optional `packedColors`), `maximumTileSplats`,
 * `premultiplied` and `packedColorTransfer`. Literal thresholds initialize a graph-owned
 * settings view with the same layout and shader as caller-owned parameters. Both thresholds
 * default to GPU_SPLAT_DEFAULT_MINIMUM_ALPHA (1 / 255), as in GPUSplatCoverage.
 *
 * Limits: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds each pixel axis and preserves
 * float32 pixel centre addressing. GPU_SPLAT_MAXIMUM_TILE_SIZE (64) bounds the tile edge.
 * GPU_SPLAT_MAXIMUM_TILE_SPLATS (65536) bounds serial work at each pixel.
 * GPU_MAXIMUM_COMMAND_NODE_COUNT (32768) bounds graph size. This product uses at most four
 * nodes, including the optional settings upload. Each bound, aligned packed view must fit the
 * device's storage binding limit.
 *
 * Masked, culled and geometrically invalid rows are excluded by the frame. The
 * `candidateOverflow` scalar is rewritten on each run and is one when the frame reports
 * pair or projection loss or a tile list exceeds the walk cap. Outputs still contain the
 * bounded composite.
 * Each input is one packed view. Coordinates are local Cartesian; build the frame and the
 * affine from the same grid with `getSplatNadirCamera` and
 * `getRasterGridAffineFromSplatGrid`. The contributor validates the frame kind while the
 * caller supplies the per-frame nadir orientation. Recenter distant scenes for float32
 * precision. Base colours are the usual choice for a nadir mosaic. View-dependent spherical
 * harmonics and CRS transformation are outside this product's scope.
 */
export class GPUSplatOrthomosaic implements GPUCommandNodeProducer {
  /** Contributor ID and graph node prefix. */
  readonly id: string;
  /** Number of command nodes for the validated frame and walk cap. */
  readonly estimatedCommandNodeCount: number;

  private readonly plan: SplatCompositePlan;
  private readonly unboundBaseColors?: GPUSplatScene['colors'];

  /** Validates and snapshots the views and compile-time settings. */
  constructor(sourceProps: GPUSplatOrthomosaicProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'frame',
      'scene',
      'parameters',
      'minimumAlpha',
      'minimumOpacity',
      'premultiplied',
      'packedColorTransfer',
      'maximumTileSplats',
      'output'
    ]);
    const id = props.id ?? IDENTIFIER;
    this.id = id;
    const frame = props.frame;
    validateRequirement(
      id,
      frame?.cameraKind === 'orthographic',
      "frame.cameraKind must be 'orthographic'; build the frame using getSplatNadirCamera"
    );
    const baseColors = props.scene?.colors;
    validateRequirement(id, baseColors != null, 'scene.colors must be given');
    validateSinglePackedView(baseColors, ['float32x4', 'unorm8x4'], `${id} scene.colors`);
    validateViewLength(id, 'scene.colors', baseColors, frame.rowCount);

    validateRequirement(id, props.output != null, 'output must be given');
    const {colors, packedColors, validity, status} = captureConstructionFields(props.output, [
      'colors',
      'packedColors',
      'validity',
      'status'
    ]);
    validateSplatWritableStatus(id, status, STATUS_FIELDS);
    const {candidateOverflow} = captureConstructionFields(status, STATUS_FIELDS);
    validateSinglePackedView(colors, ['float32x4'], `${id} output.colors`);
    validateSinglePackedView(validity, ['uint32'], `${id} output.validity`);
    if (packedColors !== undefined) {
      validateSinglePackedView(packedColors, ['uint32'], `${id} output.packedColors`);
    }
    validateSinglePackedView(
      candidateOverflow,
      ['uint32'],
      `${id} output.status.candidateOverflow`
    );

    const premultiplied = props.premultiplied ?? false;
    validateRequirement(id, typeof premultiplied === 'boolean', 'premultiplied must be boolean');
    const transfer = props.packedColorTransfer ?? 'linear';
    validateRequirement(
      id,
      transfer === 'linear' || transfer === 'srgb',
      "packedColorTransfer must be 'linear' or 'srgb'"
    );
    const parameters = props.parameters;
    let initialParameterValues: Float32Array | undefined;
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_ORTHOMOSAIC_PARAMETER_LENGTH);
    } else {
      initialParameterValues = packOrthomosaicParameters(id, props);
    }

    const outputs = {colors, validity, ...(packedColors ? {packedColors} : {})};
    // Name the scene prop in refusals, including when the colour column is unused.
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.colors': colors,
        'output.validity': validity,
        'output.packedColors': packedColors,
        'output.status.candidateOverflow': candidateOverflow
      },
      {'scene.colors': baseColors}
    );
    const hasCandidates = frame.rowCount > 0 && frame.sceneRows?.length > 0;
    if (!hasCandidates) this.unboundBaseColors = baseColors;
    const useSrgb = Boolean(packedColors) && transfer === 'srgb';
    this.plan = prepareSplatComposite({
      id,
      operation: 'GPUSplatOrthomosaic',
      frame,
      parameters,
      initialParameterValues,
      includePreciseCompositing: true,
      maximumTileSplats: props.maximumTileSplats,
      inputs: hasCandidates ? {baseColors} : undefined,
      outputs,
      candidateOverflow,
      declarations: useSrgb ? ENCODE_SRGB_WGSL : undefined,
      initialize: /* wgsl */ `
var redSum = vec2f(0.0);
var greenSum = vec2f(0.0);
var blueSum = vec2f(0.0);`,
      visit: /* wgsl */ `
let rgb = readBaseColors(row).rgb;
let finite = vec3<bool>(isSplatFinite(rgb.r), isSplatFinite(rgb.g), isSplatFinite(rgb.b));
let weighted = weight * select(vec3f(0.0), rgb, finite);
addSplatCompensated(&redSum, getSplatRounded(weighted.r, roundingMask));
addSplatCompensated(&greenSum, getSplatRounded(weighted.g, roundingMask));
addSplatCompensated(&blueSum, getSplatRounded(weighted.b, roundingMask));`,
      finish: /* wgsl */ `
let minimumOpacity = readParameters(1u);
let valid = hasPositiveWeight && splatReachesOpacity(remainingTransparency, minimumOpacity, roundingMask);
var rgba = vec4f(0.0);
if (valid) {
  let rgbSum = vec3f(
    getSplatCompensated(redSum), getSplatCompensated(greenSum), getSplatCompensated(blueSum));
  ${
    premultiplied
      ? 'rgba = vec4f(rgbSum, opacity);'
      : 'if (opacity > 0.0) { rgba = vec4f(rgbSum / opacity, opacity); }'
  }
}
writeColors(index, rgba);
writeValidity(index, select(0u, 1u, valid));
${
  packedColors
    ? `let linear = clamp(rgba.rgb, vec3f(0.0), vec3f(1.0));
writePackedColors(index, pack4x8unorm(vec4f(${useSrgb ? 'encodeOrthomosaicSrgb(linear)' : 'linear'}, rgba.a)));`
    : ''
}`
    });
    for (const [name, view] of Object.entries(outputs)) {
      validateViewLength(id, `output.${name}`, view, this.plan.invocationCount);
    }
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares candidate-loss publication and the shared top-down compositing pass. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    if (this.unboundBaseColors) {
      validateGraphViewsBelongToGraph(this.id, graph, [this.unboundBaseColors]);
    }
    return getSplatCompositeNodes(graph, this.plan);
  }
}
