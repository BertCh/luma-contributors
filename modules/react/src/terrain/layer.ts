// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Layer} from '@deck.gl/core';
import type {BitmapLayerProps} from '@deck.gl/layers';
import type {Buffer} from '@luma.gl/core/api';
import type {ShaderPlugin} from '@luma.gl/shaders';
import {RetainedAnalysisExtension, type RetainedAnalysisProps} from '../cartography/retained';
import {validateBand} from './terrain';

const PALETTES = {terrain: 0, grayscale: 1, aspect: 2} as const;

export type RasterMapProps = {
  id?: string;
  /** Left, bottom, right and top edges in Deck layer coordinates. */
  bounds: readonly [number, number, number, number];
  /** Select lnglat for grids sampled at constant degree increments. */
  imageCoordinateSystem?: 'default' | 'lnglat' | 'cartesian';
  /** Borrowed WebGPU storage with one packed float32 per cell in row-major order. */
  values: Buffer;
  width: number;
  height: number;
  domain: readonly [number, number];
  palette?: keyof typeof PALETTES;
  /** True when row zero is at the bottom of the map. */
  flipY?: boolean;
  opacity?: number;
  noDataValue?: number;
  retain?: () => () => void;
};

export type RasterLayerProps = RetainedAnalysisProps & {
  rasterStyle: {
    rasterValues: Buffer;
    dimensions: [number, number];
    domain: readonly [number, number];
    palette: number;
    flipY: number;
    hasNoData: number;
    noDataValue: number;
  };
};

// BitmapLayer supplies the projected UV and opacity. A single opaque texel satisfies its
// image binding regardless of raster size. The data band remains in its original storage.
const OPAQUE_TEXEL = {width: 1, height: 1, data: new Uint8Array([255, 255, 255, 255])};

const RASTER_PLUGIN: ShaderPlugin = {
  name: 'analysis-raster',
  module: {
    name: 'rasterStyle',
    uniformTypes: {
      dimensions: 'vec2<u32>',
      domain: 'vec2<f32>',
      palette: 'u32',
      flipY: 'u32',
      hasNoData: 'u32',
      noDataValue: 'f32'
    },
    source: /* wgsl */ `
struct RasterStyle {
  dimensions: vec2<u32>,
  domain: vec2<f32>,
  palette: u32,
  flipY: u32,
  hasNoData: u32,
  noDataValue: f32
};
@group(2) @binding(auto) var<uniform> rasterStyle: RasterStyle;
@group(2) @binding(auto) var<storage, read> rasterValues: array<f32>;

fn getRasterColor(uv: vec2<f32>) -> vec3<f32> {
  let size = rasterStyle.dimensions;
  let pixel = min(vec2<u32>(clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(size)), size - vec2<u32>(1u));
  let row = select(pixel.y, size.y - 1u - pixel.y, rasterStyle.flipY != 0u);
  let value = rasterValues[row * size.x + pixel.x];
  if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u ||
      (rasterStyle.hasNoData != 0u && value == rasterStyle.noDataValue)) { discard; }
  let domain = rasterStyle.domain;
  let amount = clamp((value - domain.x) / (domain.y - domain.x), 0.0, 1.0);
  if (rasterStyle.palette == 1u) { return vec3<f32>(amount); }
  if (rasterStyle.palette == 2u) {
    if (value < 0.0) { return vec3<f32>(0.75); }
    return vec3<f32>(0.55) + 0.38 * cos(6.2831853 * (vec3<f32>(amount) + vec3<f32>(0.0, 0.33, 0.67)));
  }
  let low = mix(vec3<f32>(0.04, 0.26, 0.32), vec3<f32>(0.62, 0.78, 0.48), smoothstep(0.0, 0.45, amount));
  let high = mix(vec3<f32>(0.64, 0.39, 0.19), vec3<f32>(1.0, 0.97, 0.89), smoothstep(0.72, 1.0, amount));
  return mix(low, high, smoothstep(0.45, 0.72, amount));
}
`
  },
  injections: {
    'wgsl:fs:DECKGL_FILTER_COLOR': `
if (picking.isActive < 0.5) {
  *color = vec4<f32>(getRasterColor(geometry.uv), (*color).a);
}`
  }
};

class RasterExtension extends RetainedAnalysisExtension<ShaderPlugin> {
  static override extensionName = 'RasterExtension';

  override updateState(this: Layer<RasterLayerProps>) {
    const {dimensions, rasterValues} = this.props.rasterStyle;
    validateBand(this.context.device, dimensions[0], dimensions[1], rasterValues);
    super.updateState.call(this);
  }

  override getShaders(this: Layer, extension: this) {
    return {plugins: [extension.opts]};
  }

  override draw(this: Layer<RasterLayerProps>) {
    this.setShaderModuleProps({rasterStyle: this.props.rasterStyle});
  }
}

const RASTER_EXTENSIONS = [new RasterExtension(RASTER_PLUGIN)];

export function getRasterLayerProps({
  values,
  width,
  height,
  bounds,
  imageCoordinateSystem,
  domain,
  palette = 'terrain',
  id,
  opacity = 1,
  flipY = false,
  noDataValue,
  retain
}: RasterMapProps & {id: string}): Partial<BitmapLayerProps> & RasterLayerProps {
  const [start, end] = domain.map(Math.fround);
  if (!Number.isFinite(Math.fround(end - start)) || start === end) {
    throw new RangeError('RasterMap domain must span a finite, nonzero float32 range');
  }
  return {
    id,
    // Deck reads these coordinates and uses tuple identity to decide whether to rebuild the mesh.
    bounds: bounds as [number, number, number, number],
    image: OPAQUE_TEXEL,
    _imageCoordinateSystem: imageCoordinateSystem ?? 'default',
    opacity,
    extensions: RASTER_EXTENSIONS,
    retainAnalysis: retain,
    rasterStyle: {
      dimensions: [width, height],
      rasterValues: values,
      domain,
      palette: PALETTES[palette],
      flipY: Number(flipY),
      hasNoData: Number(noDataValue !== undefined),
      noDataValue: noDataValue ?? 0
    }
  };
}
