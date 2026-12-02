// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TerrainAtLeastOne} from '../hydrology/terrain-output';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUCommandNodeProducer} from '@luma.gl/graph/gpu-core';
import type {GPURasterHaloStage, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterGrid,
  validateParameterTarget,
  validateRasterBuffersDistinct,
  validateRasterGrid,
  validateRasterParameters
} from '../../raster-analysis/raster-band-utils';
import {
  TERRAIN_ILLUMINATION_WGSL_CONSTANTS,
  validateTerrainIlluminationView
} from '../terrain-illumination/terrain-illumination-utils';

/** Largest supported number of blended layers. */
export const GPU_RELIEF_BLEND_MAXIMUM_LAYER_COUNT = 5;

/** Number of float32 values per layer in the parameters buffer. */
export const GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH = 5;

/** Number of float32 values of a parameters buffer holding the maximum layer count. */
export const GPU_RELIEF_BLEND_PARAMETER_LENGTH =
  GPU_RELIEF_BLEND_MAXIMUM_LAYER_COUNT * GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH;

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

/** Caller-owned outputs of {@link GPUReliefBlend}; at least one is required. */
export type GPUReliefBlendOutput = TerrainAtLeastOne<{
  /** Optional blended greyscale in `[0, 1]`, NaN where any layer is not finite. */
  blend?: GraphDataView<'float32'>;
  /** Optional packed RGBA8 grey (`pack4x8unorm`, red in the low byte, alpha 255; 0 where invalid). */
  color?: GraphDataView<'uint32'>;
  /** Optional per-pixel 1 where every layer is finite, else 0. */
  validity?: GraphDataView<'uint32'>;
}>;

/**
 * Properties for {@link GPUReliefBlend}.
 *
 * Topology: grid size, the number of layers (`layers.length`) and which outputs exist.
 * Per-frame: `parameters` (stretch, inversion, blend mode and opacity per layer) and layer contents.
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
  /** Per-frame parameters with at least `5 * layers.length` float32 values, see {@link getGPUReliefBlendParameterValues}. */
  parameters: GraphDataView<'float32'>;
  /** Caller-owned outputs. */
  output: GPUReliefBlendOutput;
};

/**
 * Blends up to five single-band visualizations into one greyscale image, the Visualization for
 * Archaeological Topography (VAT) workflow of Kokalj and Somrak (2019), following RVT's
 * `BlenderCombination.render_all_images`.
 *
 * Each layer is normalized `clamp((x - min) / (max - min), 0, 1)` with finite, strictly
 * ordered float32 bounds. If the span would overflow, both differences use scaled operands.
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
 * The stretch takes the numeric per-layer `minimum` and `maximum` as parameters; this class does
 * not compute them. For approximate percent-stretch bounds, initialize a shared accumulator with
 * `GPURasterGlobalInitialize`, run `GPURasterGlobalStatisticsMerge`, replay tiles through
 * `GPURasterGlobalHistogramMerge`, and write `GPURasterGlobalPercentile` results into the parameters;
 * interior percentiles are histogram bin centres from at most 256 bins, while endpoints are exact.
 */
export class GPUReliefBlend implements GPUCommandNodeProducer, GPURasterHaloStage {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUReliefBlendProps;
  /** Per-pixel operator: no neighbourhood, so no halo. */
  readonly requiredHalo = 0;

  constructor(inputProps: GPUReliefBlendProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'layers',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'relief-blend';
    const output = captureWritableStatusFields(
      id,
      captured.output,
      ['blend', 'color', 'validity'],
      'output'
    );
    const props = Object.freeze({
      ...captured,
      grid: snapshotRasterGrid(captured.grid),
      layers: Object.freeze([...captured.layers]),
      output: output as GPUReliefBlendOutput
    });
    this.id = id;
    this.props = props;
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
    validateRasterParameters(
      id,
      props.parameters,
      layerCount * GPU_RELIEF_BLEND_LAYER_PARAMETER_LENGTH
    );
    validateRasterBuffersDistinct(
      id,
      [output.blend, output.color, output.validity],
      [...props.layers, props.parameters]
    );
  }

  /** Returns the blend node and, when color or validity is requested, one encode node. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateTerrainBindings(graph, this.id, this.props, {
      'blend scratch': 4 * this.props.grid.width * this.props.grid.height
    });
    const {id, props} = this;
    const {output} = props;
    const pixelCount = props.grid.width * props.grid.height;
    validateGraphViewsBelongToGraph(id, graph, [
      ...props.layers,
      props.parameters,
      output.blend,
      output.color,
      output.validity
    ]);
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
      {name: 'settings', view: props.parameters, type: 'f32', access: 'read'},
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
    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-blend`,
        operation: 'GPUReliefBlend',
        variant: 'blend',
        bindings,
        invocationCount: pixelCount,
        declarations: `${TERRAIN_ILLUMINATION_WGSL_CONSTANTS}
const MAXIMUM_FLOAT32: f32 = 3.4028234663852886e38;
const HALF_MAXIMUM_FLOAT32: f32 = MAXIMUM_FLOAT32 * 0.5;
// Scaling by 1/8 keeps both differences finite and the divisor below 2^126.
const STRETCH_SCALE: f32 = 0.125;
fn stretchFraction(value: f32, minimum: f32, maximum: f32) -> f32 {
  if (minimum < -HALF_MAXIMUM_FLOAT32 || maximum > HALF_MAXIMUM_FLOAT32) {
    let scaledMinimum = minimum * STRETCH_SCALE;
    let scaledSpan = maximum * STRETCH_SCALE - scaledMinimum;
    if (scaledSpan > MAXIMUM_FLOAT32 * STRETCH_SCALE) {
      return (value * STRETCH_SCALE - scaledMinimum) / scaledSpan;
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
    ];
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
}
