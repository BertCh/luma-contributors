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
import type {GPURasterHaloStage, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {FLOAT32_SCALE_DOWN_WGSL} from '../../dataframe-analysis/column-classification/float32-scale-down-wgsl';
import {
  snapshotRasterGrid,
  validateParameterTarget,
  validateRasterBuffersDistinct,
  validateRasterGrid,
  validateRasterParameters
} from '../../raster-analysis/raster-band-utils';
import type {TerrainAtLeastOne} from '../hydrology/terrain-output';
import {
  TERRAIN_ILLUMINATION_WGSL_CONSTANTS,
  validateTerrainIlluminationView
} from '../terrain-illumination/terrain-illumination-utils';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  getReliefBlendPercentileNodes,
  RELIEF_BLEND_MAXIMUM_PERCENTILE_PIXEL_COUNT,
  usesReliefBlendHistogram,
  validateReliefBlendPercentileDevice
} from './relief-blend-percentiles';

/** Largest supported number of blended layers. */
export const GPU_RELIEF_BLEND_MAXIMUM_LAYER_COUNT = 5;

/** Number of float32 values per layer in the parameters buffer. */
export const GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH = 5;

/** Number of float32 values of a parameters buffer holding the maximum layer count. */
export const GPU_RELIEF_BLEND_PARAMETER_LENGTH =
  GPU_RELIEF_BLEND_MAXIMUM_LAYER_COUNT * GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH;

/** Ten exact quantile nodes for one packed input, a parameter pass and a settings pass. */
const EXACT_PERCENTILE_LAYER_NODE_COUNT = 12;
/** Upper bound includes finite preparation, three reduction hierarchies, histogram and settings. */
const HISTOGRAM_PERCENTILE_LAYER_NODE_ALLOWANCE = 24;

/**
 * Blend mode of one layer over the layers below it. Single-band (greyscale) forms of the
 * Photoshop-style modes used by RVT. `'luminosity'` on greyscale equals `'normal'`.
 */
export type GPUReliefBlendMode =
  | 'normal'
  | 'multiply'
  | 'screen'
  | 'overlay'
  | 'soft-light'
  | 'luminosity';

/** Numeric code of every {@link GPUReliefBlendMode}, as written into the parameters buffer. */
export const GPU_RELIEF_BLEND_MODE_CODES: Readonly<Record<GPUReliefBlendMode, number>> = {
  normal: 0,
  multiply: 1,
  screen: 2,
  overlay: 3,
  'soft-light': 4,
  luminosity: 5
};

/** Per-frame description of one layer, packed by {@link getGPUReliefBlendParameterValues}. */
export type GPUReliefBlendLayerSettings = {
  /** Finite float32 input bound mapped to 0. */
  minimum: number;
  /** Input bound mapped to 1. Must be finite and greater than `minimum` after float32 rounding. */
  maximum: number;
  /**
   * Flips the normalized value to `1 - n`. RVT inverts slope gradient and negative openness so
   * that steep terrain is dark.
   */
  invert?: boolean;
  /** Blend mode over the layers below. Ignored for the bottom layer. Defaults to `'normal'`. */
  blendMode?: GPUReliefBlendMode;
  /**
   * Opacity from 0 to 1. Ignored for the bottom layer. Defaults to 1. RVT states opacity in
   * percent; divide by 100.
   */
  opacity?: number;
};

/**
 * Packs layer settings into `[minimum, maximum, invert, blendModeCode, opacity]` per layer,
 * ordered bottom to top.
 *
 * @throws If the layer count is outside 1 to 5, a stretch bound is non-finite after float32
 * rounding, the rounded bounds are not strictly increasing, the opacity is outside `[0, 1]`,
 * the blend mode is unknown, or `target` is shorter than `5 * layers.length`.
 */
export function getGPUReliefBlendParameterValues(
  layers: readonly GPUReliefBlendLayerSettings[],
  target: Float32Array = new Float32Array(layers.length * GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPUReliefBlendParameterValues';
  const layerCount = layers.length;
  validateRequirement(
    id,
    layerCount >= 1 && layerCount <= GPU_RELIEF_BLEND_MAXIMUM_LAYER_COUNT,
    `layers must contain 1 to ${GPU_RELIEF_BLEND_MAXIMUM_LAYER_COUNT} settings`
  );
  validateParameterTarget(id, target, layerCount * GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH);
  const packed: number[] = [];
  for (const [layer, settings] of layers.entries()) {
    const {minimum, maximum, invert, blendMode} = settings;
    const opacity = settings.opacity ?? 1;
    const name = `layers[${layer}]`;
    validateFiniteNumber(id, `${name}.minimum`, minimum);
    validateFiniteNumber(id, `${name}.maximum`, maximum);
    const packedMinimum = Math.fround(minimum);
    const packedMaximum = Math.fround(maximum);
    validateRequirement(
      id,
      packedMaximum > packedMinimum,
      `${name}.maximum must be greater than ${name}.minimum after float32 rounding`
    );
    validateRequirement(
      id,
      Number.isFinite(opacity) && opacity >= 0 && opacity <= 1,
      `${name}.opacity must be a finite number in [0, 1]`
    );
    const code = GPU_RELIEF_BLEND_MODE_CODES[blendMode ?? 'normal'];
    validateRequirement(id, typeof code === 'number', `${name}.blendMode must be a known mode`);
    packed.push(packedMinimum, packedMaximum, invert ? 1 : 0, code, opacity);
  }
  target.set(packed);
  return target;
}

/**
 * RVT's "Archaeological (VAT)" combination (Kokalj and Somrak 2019), general terrain stretches,
 * ordered bottom to top.
 *
 * RVT lists layers top first: SVF `[0.7, 1]` multiply 25 %, positive openness `[68, 93]` overlay
 * 50 %, slope `[0, 50]` luminosity 50 %, hillshade `[0, 1]` normal 100 %. Here the hillshade is
 * index 0. Inputs, in order: hillshade, slope gradient in degrees (inverted), positive openness
 * in degrees, sky-view factor.
 */
export const GPU_RELIEF_BLEND_VAT_ARCHAEOLOGICAL: readonly GPUReliefBlendLayerSettings[] =
  Object.freeze([
    {minimum: 0, maximum: 1, blendMode: 'normal', opacity: 1},
    {minimum: 0, maximum: 50, invert: true, blendMode: 'luminosity', opacity: 0.5},
    {minimum: 68, maximum: 93, blendMode: 'overlay', opacity: 0.5},
    {minimum: 0.7, maximum: 1, blendMode: 'multiply', opacity: 0.25}
  ]);

/**
 * The same combination with RVT's "flat" terrain stretches: slope `[0, 15]`, positive openness
 * `[85, 93]`, sky-view factor `[0.9, 1]`, hillshade `[0, 1]`. Same input order as
 * {@link GPU_RELIEF_BLEND_VAT_ARCHAEOLOGICAL}.
 */
export const GPU_RELIEF_BLEND_VAT_FLAT: readonly GPUReliefBlendLayerSettings[] = Object.freeze([
  {minimum: 0, maximum: 1, blendMode: 'normal', opacity: 1},
  {minimum: 0, maximum: 15, invert: true, blendMode: 'luminosity', opacity: 0.5},
  {minimum: 85, maximum: 93, blendMode: 'overlay', opacity: 0.5},
  {minimum: 0.9, maximum: 1, blendMode: 'multiply', opacity: 0.25}
]);

/** Selects two percentile bounds independently for one relief layer. */
export type GPUReliefBlendPercentileStretch =
  | {
      /** Lower probability in [0, 1]. Zero selects the observed minimum. */
      lowerPercentile: number;
      /** Upper probability in [0, 1]. Must exceed the lower after float32 rounding. */
      upperPercentile: number;
      /** Defaults to exact linear quantiles. Histogram estimates interior bounds from 256 bins. */
      method?: 'exact' | 'histogram';
      probabilities?: never;
    }
  | {
      /** Packed float32 `[lower, upper]` probabilities in [0, 1], strictly ordered. */
      probabilities: GraphDataView<'float32'>;
      method?: 'exact';
      lowerPercentile?: never;
      upperPercentile?: never;
    };

/** Caller-owned outputs of {@link GPUReliefBlend}; at least one is required. */
export type GPUReliefBlendOutput = TerrainAtLeastOne<{
  /** Optional blended greyscale in `[0, 1]`, NaN where any layer is not finite. */
  blend?: GraphDataView<'float32'>;
  /** Optional packed RGBA8 grey (`pack4x8unorm`, red in the low byte, alpha 255; 0 where invalid). */
  color?: GraphDataView<'uint32'>;
  /** Optional per-pixel 1 where every layer is finite, else 0. */
  validity?: GraphDataView<'uint32'>;
}> & {
  /**
   * Optional one-row uint32 approximation flag. One when any applied bound is a histogram
   * bin centre.
   */
  status?: GPUApproximationStatusPort;
};

/**
 * Properties for {@link GPUReliefBlend}.
 *
 * Compile-time: grid size, the number of layers (`layers.length`), percentile methods, literal
 * probability pairs, which probability views exist and which outputs exist.
 * Per-frame: `parameters` (manual/fallback stretch, inversion, blend mode and opacity per layer)
 * and the contents of the layer and exact probability views.
 *
 * Cell size model: pixel units, cell size not used; layers are already-computed per-pixel values.
 */
export type GPUReliefBlendProps = {
  /** Prefix for node and transient IDs. Defaults to `'relief-blend'`. */
  id?: string;
  /** Raster grid: its width and height size the kernels. */
  grid: GPURasterMetadata;
  /**
   * One to five float32 layers of `width * height` values, ordered BOTTOM to TOP. RVT lists its
   * layers top first, so reverse an RVT list to use it here.
   */
  layers: readonly GraphDataView<'float32'>[];
  /**
   * At least `5 * layers.length` float32 values. Supplies manual and fallback bounds and all blend
   * settings. Use {@link getGPUReliefBlendParameterValues} to pack them.
   */
  parameters: GraphDataView<'float32'>;
  /**
   * Optional array with one entry per layer, in the same bottom-to-top order. Undefined entries
   * keep manual bounds. Configured layers derive bounds from their finite samples on each encoding.
   * Use the whole grid for which you want common bounds.
   */
  percentileStretch?: readonly (GPUReliefBlendPercentileStretch | undefined)[];
  /** Caller-owned outputs. */
  output: GPUReliefBlendOutput;
};

/**
 * Blends up to five single-band visualizations into one greyscale image, the Visualization for
 * Archaeological Topography (VAT) workflow of Kokalj and Somrak (2019), following RVT's
 * `BlenderCombination.render_all_images`.
 *
 * Each layer is normalized `clamp((x - min) / (max - min), 0, 1)` with finite, strictly
 * ordered float32 bounds. For spans above 2^126, both differences use scaled operands so the
 * denominator and its reciprocal stay normal and finite.
 * The normalized layer is optionally inverted, then
 * rendered from the bottom up: the bottom layer is used as is, and every next layer `a` over the
 * background `b` gives `top = mode(a, b)` and `b' = top * opacity + b * (1 - opacity)`. Modes:
 * multiply `a b`, screen `1 - (1 - a)(1 - b)`, overlay (switches on the BACKGROUND, `b > 0.5`:
 * `1 - (1 - 2 (b - 0.5))(1 - a)`, else `2 b a`), soft light (switches on the ACTIVE layer,
 * `a < 0.5`: `2 b a + b^2 (1 - 2 a)`, else `2 b (1 - a) + sqrt(b)(2 a - 1)`), luminosity and
 * normal `a`.
 *
 * RVT's single-band overlay and soft light mutate the background array in place, so its
 * `render_images` then blends the result with itself and the layer opacity has no effect for
 * those two modes. This contributor applies the documented opacity to every mode instead.
 *
 * By default stretches use the per-layer `minimum` and `maximum` in `parameters`. Configure
 * `percentileStretch` to compute bounds from each layer's finite samples. Exact mode interpolates
 * between adjacent order statistics at the float32 rank `(validCount - 1) * probability` and retries
 * equal bounds with the observed extrema. The histogram method uses the published global raster
 * operators to select the bin centre at the lower integer rank for interior probabilities. Zero
 * and one select observed extrema. A pair comprising only those endpoints uses exact selection.
 *
 * Invalid probability data or an unusable computed pair uses the layer's manual bounds. The
 * interior histogram route inherits the upstream float32 sum and extent limits, so overflow can
 * make its pair unusable. The caller's parameters remain read-only. Percentiles cover the whole
 * supplied grid independently for each layer and require at most 2^24 pixels, subject to device
 * binding and dispatch limits. For tiled mosaics, compute a shared range before blending each tile.
 */
export class GPUReliefBlend implements GPUCommandNodeProducer, GPURasterHaloStage {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUReliefBlendProps;
  /** True when at least one layer needs the population of the whole supplied grid. */
  readonly requiresWholeGrid: boolean;
  /** Zero for manual bounds. Infinity makes finite-halo tile planners reject automatic bounds. */
  readonly requiredHalo: number;
  /** Upper bound on the number of commands, including any percentile stages. */
  readonly estimatedCommandNodeCount: number;

  constructor(inputProps: GPUReliefBlendProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'layers',
      'parameters',
      'percentileStretch',
      'output'
    ]);
    const id = captured.id ?? 'relief-blend';
    const grid = snapshotRasterGrid(captured.grid);
    const layers = Object.freeze([...captured.layers]);
    const output = captureWritableStatusFields(
      id,
      captured.output,
      ['blend', 'color', 'validity', 'status'],
      'output'
    );
    const status =
      output.status && captureWritableStatusFields(id, output.status, ['approximation']);
    const percentileStretch =
      captured.percentileStretch === undefined
        ? undefined
        : snapshotPercentileStretch(id, captured.percentileStretch, layers.length);
    const props = Object.freeze({
      ...captured,
      grid,
      layers,
      ...(percentileStretch && {percentileStretch}),
      output: Object.freeze({...output, ...(status && {status})}) as GPUReliefBlendOutput
    });
    this.id = id;
    this.props = props;
    this.requiresWholeGrid = Boolean(percentileStretch?.some(stretch => stretch !== undefined));
    this.requiredHalo = this.requiresWholeGrid ? Infinity : 0;
    const pixelCount = validateRasterGrid(id, props.grid);
    const layerCount = props.layers.length;
    validateRequirement(
      id,
      layerCount >= 1 && layerCount <= GPU_RELIEF_BLEND_MAXIMUM_LAYER_COUNT,
      `layers must contain 1 to ${GPU_RELIEF_BLEND_MAXIMUM_LAYER_COUNT} views`
    );
    for (const [layer, view] of props.layers.entries()) {
      validateTerrainIlluminationView(id, `layer ${layer}`, view, 'float32', pixelCount);
    }
    validateRequirement(
      id,
      Boolean(output.blend || output.color || output.validity),
      'output must provide at least one output view'
    );
    validateTerrainIlluminationView(id, 'output.blend', output.blend, 'float32', pixelCount);
    validateTerrainIlluminationView(id, 'output.color', output.color, 'uint32', pixelCount);
    validateTerrainIlluminationView(id, 'output.validity', output.validity, 'uint32', pixelCount);
    validateTerrainIlluminationView(
      id,
      'output.status.approximation',
      status?.approximation,
      'uint32',
      1
    );
    validateRasterParameters(
      id,
      props.parameters,
      layerCount * GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH
    );
    validateRasterBuffersDistinct(
      id,
      [output.blend, output.color, output.validity, status?.approximation],
      [
        ...props.layers,
        props.parameters,
        ...(percentileStretch?.map(stretch => stretch?.probabilities) ?? [])
      ]
    );
    let percentileNodeCount = 0;
    if (this.requiresWholeGrid && percentileStretch) {
      validateMaximumCount(
        id,
        'percentileStretch grid pixel count',
        pixelCount,
        RELIEF_BLEND_MAXIMUM_PERCENTILE_PIXEL_COUNT
      );
      for (const stretch of percentileStretch) {
        if (!stretch) {
          percentileNodeCount++;
          continue;
        }
        percentileNodeCount += usesReliefBlendHistogram(stretch)
          ? HISTOGRAM_PERCENTILE_LAYER_NODE_ALLOWANCE
          : EXACT_PERCENTILE_LAYER_NODE_COUNT;
      }
    }
    this.estimatedCommandNodeCount =
      percentileNodeCount +
      1 +
      Number(Boolean(output.color || output.validity)) +
      Number(Boolean(status?.approximation));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Returns optional percentile stages, the blend node and any encode or status nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateTerrainBindings(graph, this.id, this.props, {
      'blend scratch': 4 * this.props.grid.width * this.props.grid.height
    });
    const {id, props} = this;
    const {output, percentileStretch} = props;
    const pixelCount = props.grid.width * props.grid.height;
    validateGraphViewsBelongToGraph(id, graph, [
      ...props.layers,
      props.parameters,
      ...(percentileStretch?.map(stretch => stretch?.probabilities) ?? []),
      output.blend,
      output.color,
      output.validity,
      output.status?.approximation
    ]);
    if (this.requiresWholeGrid && percentileStretch) {
      validateMaximumCount(
        id,
        'percentileStretch blend storage binding count',
        props.layers.length + 2,
        graph.device.limits.maxStorageBuffersPerShaderStage
      );
      const settingsWordsPerLayer =
        GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH + Number(Boolean(output.status?.approximation));
      validateReliefBlendPercentileDevice(
        graph,
        id,
        props.grid,
        percentileStretch,
        props.layers.length * settingsWordsPerLayer * Float32Array.BYTES_PER_ELEMENT
      );
    }
    const nodes: GPUCommandNode<Parameters>[] = [];
    const settings =
      this.requiresWholeGrid && percentileStretch
        ? this.getPercentileSettings(graph, nodes, percentileStretch)
        : props.parameters;
    if (settings === props.parameters && output.status?.approximation) {
      nodes.push(
        createFillNode(graph, {
          id: `${id}-approximation`,
          operation: 'GPUReliefBlend',
          view: output.status.approximation,
          type: 'u32',
          value: '0u'
        })
      );
    }
    const target = output.blend ?? createTransientView(graph, `${id}-blend`, 'float32', pixelCount);
    const bindings: WGSLKernelBinding[] = [
      ...props.layers.map(
        (view, layer): WGSLKernelBinding => ({
          name: `layer${layer}`,
          view,
          type: 'f32',
          access: 'read'
        })
      ),
      {name: 'settings', view: settings, type: 'f32', access: 'read'},
      {name: 'blend', view: target, type: 'f32', access: 'read_write'}
    ];
    const statements = props.layers.map((_, layer) => {
      const base = layer * GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH;
      const normalized = `normalizeLayer(layer${layer}[layer${layer}Offset + index], ${base}u)`;
      return layer === 0
        ? `allFinite = allFinite && isFiniteValue(layer0[layer0Offset + index]);
  var background = ${normalized};`
        : `allFinite = allFinite && isFiniteValue(layer${layer}[layer${layer}Offset + index]);
  background = renderLayer(${normalized}, background, ${base}u);`;
    });
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-blend`,
        operation: 'GPUReliefBlend',
        variant: 'blend',
        bindings,
        invocationCount: pixelCount,
        declarations: `${TERRAIN_ILLUMINATION_WGSL_CONSTANTS}
${FLOAT32_SCALE_DOWN_WGSL}
// A span above 2^126 can have a subnormal reciprocal, even if the span itself is finite.
const HALF_UNSCALED_SPAN_BITS: u32 = 0x7e000000u; // 2^125
const SCALED_SPAN_LIMIT: f32 = 1.0633823966279327e37; // 2^126 / 8
const STRETCH_EXPONENT_SHIFT: u32 = 3u;
fn scaleStretchOperand(value: f32) -> f32 {
  // The exponent shift keeps normal results exact; a multiply also handles zero and tiny values.
  let exponent = (bitcast<u32>(value) >> 23u) & 0xffu;
  if (exponent <= STRETCH_EXPONENT_SHIFT) { return value * 0.125; }
  return scaleDownFloat32(value, STRETCH_EXPONENT_SHIFT);
}
fn stretchFraction(value: f32, minimum: f32, maximum: f32) -> f32 {
  let maximumMagnitude = max(bitcast<u32>(minimum) & 0x7fffffffu, bitcast<u32>(maximum) & 0x7fffffffu);
  if (maximumMagnitude > HALF_UNSCALED_SPAN_BITS) {
    // Shift each operand's exponent so the compiler cannot cancel a common multiply.
    let scaledMinimum = scaleStretchOperand(minimum);
    let scaledSpan = scaleStretchOperand(maximum) - scaledMinimum;
    if (scaledSpan > SCALED_SPAN_LIMIT) {
      if (value <= minimum) { return 0.0; }
      if (value >= maximum) { return 1.0; }
      return (scaleStretchOperand(value) - scaledMinimum) / scaledSpan;
    }
  }
  return (value - minimum) / (maximum - minimum);
}
fn normalizeLayer(value: f32, base: u32) -> f32 {
  let minimum = settings[settingsOffset + base];
  let maximum = settings[settingsOffset + base + 1u];
  let normalized = clamp(stretchFraction(value, minimum, maximum), 0.0, 1.0);
  return select(normalized, 1.0 - normalized, settings[settingsOffset + base + 2u] > 0.5);
}
fn blendLayer(mode: u32, foreground: f32, background: f32) -> f32 {
  if (mode == 1u) {
    return foreground * background;
  }
  if (mode == 2u) {
    return 1.0 - (1.0 - foreground) * (1.0 - background);
  }
  if (mode == 3u) {
    return select(
      2.0 * background * foreground,
      1.0 - (1.0 - 2.0 * (background - 0.5)) * (1.0 - foreground),
      background > 0.5
    );
  }
  if (mode == 4u) {
    return select(
      2.0 * background * (1.0 - foreground) + sqrt(background) * (2.0 * foreground - 1.0),
      2.0 * background * foreground + background * background * (1.0 - 2.0 * foreground),
      foreground < 0.5
    );
  }
  return foreground;
}
fn renderLayer(foreground: f32, background: f32, base: u32) -> f32 {
  let mode = u32(settings[settingsOffset + base + 3u] + 0.5);
  let opacity = settings[settingsOffset + base + 4u];
  let top = blendLayer(mode, foreground, background);
  return top * opacity + background * (1.0 - opacity);
}`,
        body: `var allFinite = true;
  ${statements.join('\n  ')}
  blend[blendOffset + index] = select(getQuietNaN(index), background, allFinite);`
      })
    );
    if (output.color || output.validity) {
      const encodeBindings: WGSLKernelBinding[] = [
        {name: 'blend', view: target, type: 'f32', access: 'read'}
      ];
      if (output.color) {
        encodeBindings.push({name: 'color', view: output.color, type: 'u32', access: 'read_write'});
      }
      if (output.validity) {
        encodeBindings.push({
          name: 'validityValues',
          view: output.validity,
          type: 'u32',
          access: 'read_write'
        });
      }
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-encode`,
          operation: 'GPUReliefBlend',
          variant: 'encode',
          bindings: encodeBindings,
          invocationCount: pixelCount,
          declarations: TERRAIN_ILLUMINATION_WGSL_CONSTANTS,
          body: `let value = blend[blendOffset + index];
  let isValid = isFiniteValue(value);
  let grey = clamp(value, 0.0, 1.0);
  ${output.color ? 'color[colorOffset + index] = select(0u, pack4x8unorm(vec4<f32>(grey, grey, grey, 1.0)), isValid);' : ''}
  ${output.validity ? 'validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);' : ''}`
        })
      );
    }
    return nodes;
  }

  private getPercentileSettings<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    nodes: GPUCommandNode<Parameters>[],
    percentileStretch: readonly (GPUReliefBlendPercentileStretch | undefined)[]
  ): GraphDataView<'float32'> {
    const {id, props} = this;
    const approximation = props.output.status?.approximation;
    const styleLength = props.layers.length * GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH;
    const settings = createTransientView(
      graph,
      `${id}-resolved-settings`,
      'float32',
      styleLength + (approximation ? props.layers.length : 0)
    );
    for (const [layer, stretch] of percentileStretch.entries()) {
      const layerId = `${id}-layer-${layer}-percentile`;
      const bindings: WGSLKernelBinding[] = [
        {name: 'style', view: props.parameters, type: 'f32', access: 'read'},
        {name: 'resolved', view: settings, type: 'f32', access: 'read_write'}
      ];
      const percentile = stretch
        ? getReliefBlendPercentileNodes(graph, layerId, props.grid, props.layers[layer], stretch)
        : undefined;
      if (percentile) {
        nodes.push(...percentile.nodes);
        bindings.push({name: 'bounds', view: percentile.bounds, type: 'f32', access: 'read'});
      }
      const base = layer * GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH;
      const usesHistogram = stretch && usesReliefBlendHistogram(stretch);
      const retryExtrema = percentile?.hasExtrema
        ? `if (isFiniteValue(lower) && isFiniteValue(upper) && lower == upper) {
    lower = bounds[boundsOffset + 2u];
    upper = bounds[boundsOffset + 3u];
  }`
        : '';
      const resolveBounds = percentile
        ? `var lower = bounds[boundsOffset];
  var upper = bounds[boundsOffset + 1u];
  ${retryExtrema}
  let accepted = isFiniteValue(lower) && isFiniteValue(upper) && upper > lower;
  if (accepted && index < 2u) {
    value = select(lower, upper, index == 1u);
  }`
        : '';
      const recordApproximation = approximation
        ? `if (index == 0u) {
    resolved[resolvedOffset + ${styleLength + layer}u] = ${usesHistogram ? 'select(0.0, 1.0, accepted)' : '0.0'};
  }`
        : '';
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${layerId}-settings`,
          operation: 'GPUReliefBlend',
          variant: 'resolve-percentile-settings',
          bindings,
          invocationCount: GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH,
          declarations: percentile ? IS_FINITE_VALUE_WGSL : undefined,
          body: `let word = ${base}u + index;
  var value = style[styleOffset + word];
  ${resolveBounds}
  resolved[resolvedOffset + word] = value;
  ${recordApproximation}`
        })
      );
    }
    if (approximation) {
      const approximateLayers = props.layers.map(
        (_, layer) => `resolved[resolvedOffset + ${styleLength + layer}u] != 0.0`
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-approximation`,
          operation: 'GPUReliefBlend',
          variant: 'percentile-approximation',
          bindings: [
            {name: 'resolved', view: settings, type: 'f32', access: 'read'},
            {name: 'approximation', view: approximation, type: 'u32', access: 'read_write'}
          ],
          invocationCount: 1,
          body: `approximation[approximationOffset] = select(0u, 1u, ${approximateLayers.join(' || ')});`
        })
      );
    }
    return settings;
  }
}

function snapshotPercentileStretch(
  id: string,
  options: readonly (GPUReliefBlendPercentileStretch | undefined)[],
  layerCount: number
): readonly (GPUReliefBlendPercentileStretch | undefined)[] {
  const entries = Array.isArray(options)
    ? Array.from<GPUReliefBlendPercentileStretch | undefined>(options)
    : undefined;
  validateRequirement(
    id,
    entries !== undefined && entries.length === layerCount,
    `percentileStretch length must equal layers.length (${layerCount})`
  );
  return Object.freeze(
    entries.map((stretch, layer) => {
      if (stretch === undefined) return undefined;
      const name = `percentileStretch[${layer}]`;
      validateRequirement(
        id,
        stretch !== null && typeof stretch === 'object',
        `${name} must be an options object or undefined`
      );
      const {
        lowerPercentile,
        upperPercentile,
        method = 'exact',
        probabilities
      } = captureConstructionFields(stretch, [
        'lowerPercentile',
        'upperPercentile',
        'method',
        'probabilities'
      ]);
      validateRequirement(
        id,
        method === 'exact' || method === 'histogram',
        `${name}.method must be 'exact' or 'histogram'`
      );
      if (probabilities !== undefined) {
        validateRequirement(
          id,
          method === 'exact',
          `${name}.probabilities requires method 'exact'`
        );
        validateRequirement(
          id,
          lowerPercentile === undefined && upperPercentile === undefined,
          `${name}.probabilities requires omitting lowerPercentile and upperPercentile`
        );
        validateRequirement(
          id,
          probabilities !== null,
          `${name}.probabilities must be a packed float32 view with 2 rows`
        );
        validateTerrainIlluminationView(id, `${name}.probabilities`, probabilities, 'float32', 2);
        return Object.freeze({probabilities, method});
      }
      validateRequirement(
        id,
        lowerPercentile !== undefined &&
          Number.isFinite(lowerPercentile) &&
          lowerPercentile >= 0 &&
          lowerPercentile <= 1,
        `${name}.lowerPercentile must be a finite number in [0, 1]`
      );
      validateRequirement(
        id,
        upperPercentile !== undefined &&
          Number.isFinite(upperPercentile) &&
          upperPercentile >= 0 &&
          upperPercentile <= 1,
        `${name}.upperPercentile must be a finite number in [0, 1]`
      );
      validateRequirement(
        id,
        Math.fround(upperPercentile) > Math.fround(lowerPercentile),
        `${name}.upperPercentile must exceed lowerPercentile after float32 rounding`
      );
      return Object.freeze({
        lowerPercentile: Math.fround(lowerPercentile),
        upperPercentile: Math.fround(upperPercentile),
        method
      });
    })
  );
}
