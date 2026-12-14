// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Layer} from '@deck.gl/core';
import {Buffer, type Device} from '@luma.gl/core/api';
import type {ShaderPlugin} from '@luma.gl/shaders';
import {CLUSTER_COLORS} from '../statistics/colors';
import type {MoranResult} from '../statistics/types';

import {RetainedAnalysisExtension, type RetainedAnalysisProps} from './retained';
import type {MoranBrush} from '../charts/brush';

type SurfaceStyle = {
  selected: number;
  significance?: number;
  domain?: readonly [number, number];
  clusterLag?: Buffer;
  clusterStatistics?: Buffer;
  clusterObservations?: Buffer;
  centered?: number;
  brushBounds?: MoranBrush;
  brushing?: number;
  unsignedValues?: number;
  clusterQuadrants?: Buffer;
  hotSpotScores?: Buffer;
  clusterProbabilities?: Buffer;
  surfaceValues: Buffer;
  neighborOffsets?: Buffer;
  neighborIndices?: Buffer;
};

export type SurfaceProps = RetainedAnalysisProps & {
  analysisRowCount: number;
  analysisStyle: SurfaceStyle;
};

export function getDisplayStorageBinding(
  device: Device,
  buffer: Buffer,
  words: number,
  name: string
) {
  const size = Math.max(1, words) * Float32Array.BYTES_PER_ELEMENT;
  if (device.type !== 'webgpu' || buffer.device !== device || buffer.destroyed) {
    throw new Error(`${name} requires a live buffer on the display WebGPU device`);
  }
  if (!(buffer.usage & Buffer.STORAGE)) throw new Error(`${name} requires STORAGE usage`);
  if (
    !Number.isSafeInteger(words) ||
    words < 0 ||
    !Number.isSafeInteger(size) ||
    size > buffer.byteLength ||
    size > device.limits.maxStorageBufferBindingSize
  ) {
    throw new RangeError(
      `${name} requires a storage range of ${size} bytes within the buffer and device limit`
    );
  }
  return {buffer, offset: 0, size};
}

export function packDisplaySignificance(significance: number, name: string): number {
  const packed = Math.fround(significance);
  if (!(packed > 0 && packed < 1)) {
    throw new RangeError(`${name} significance must be a float32 between zero and one`);
  }
  return packed;
}

export function packDisplayDomain(
  domain: readonly [number, number],
  name: string
): [number, number] {
  const [first, second] = domain;
  if (Number.isFinite(first) && Number.isFinite(second)) {
    const minimum = Math.fround(first);
    const maximum = Math.fround(second);
    if (minimum !== maximum && Number.isFinite(Math.fround(maximum - minimum))) {
      return [minimum, maximum];
    }
  }
  throw new RangeError(
    `${name} domain must have distinct finite float32 endpoints and a finite float32 span`
  );
}

/** Legacy Moran results only have the rounded mean. */
export function getMoranObservations(result: MoranResult) {
  return {
    buffer: result.centeredValues ?? result.values,
    centered: Number(Boolean(result.centeredValues))
  };
}

/** Vertex and fragment presentation of resident analysis outputs. Analysis computes the columns. */
export const MORAN_DISPLAY_WGSL = /* wgsl */ `
const MORAN_COLORS = array<vec3f, 5>(
  ${CLUSTER_COLORS.map(color => `vec3f(${color.join(', ')})`).join(',\n  ')}
);
fn getMoranCoordinates(observation: f32, lag: f32, mean: f32, centered: u32) -> vec2f {
  return vec2f(select(observation - mean, observation, centered != 0u), lag);
}
fn isDrawableMoranPoint(coordinates: vec2f, deviation: f32) -> bool {
  return deviation > 0.0 && all(abs(coordinates) < vec2f(3.4028234e38));
}
fn getMoranDisplayPoint(coordinates: vec2f, deviation: f32) -> vec2f {
  return clamp(coordinates / deviation, vec2f(-3.0), vec2f(3.0));
}
fn isMoranPointInsideBrush(point: vec2f, bounds: vec4f) -> bool {
  return all(point >= bounds.xy) && all(point <= bounds.zw);
}
fn getMoranDisplayQuadrant(code: u32, probability: f32, threshold: f32) -> u32 {
  let finite = (bitcast<u32>(probability) & 0x7f800000u) != 0x7f800000u;
  return select(0u, code, finite && code <= 4u && probability >= 0.0 && probability <= threshold);
}
`;

function getSurfaceBindings(device: Device, rowCount: number, style: SurfaceStyle) {
  const {
    surfaceValues,
    clusterLag,
    clusterStatistics,
    clusterObservations,
    clusterQuadrants,
    clusterProbabilities,
    hotSpotScores,
    neighborOffsets,
    neighborIndices,
    ...uniforms
  } = style;
  const bind = (name: string, buffer?: Buffer, count = rowCount) =>
    buffer && getDisplayStorageBinding(device, buffer, count, `Analysis map ${name}`);
  return {
    ...uniforms,
    surfaceValues: bind('surfaceValues', surfaceValues),
    ...(clusterLag && {clusterLag: bind('clusterLag', clusterLag)}),
    ...(clusterStatistics && {
      clusterStatistics: bind('clusterStatistics', clusterStatistics, 4)
    }),
    ...(clusterObservations && {
      clusterObservations: bind('clusterObservations', clusterObservations)
    }),
    ...(clusterQuadrants && {clusterQuadrants: bind('clusterQuadrants', clusterQuadrants)}),
    ...(clusterProbabilities && {
      clusterProbabilities: bind('clusterProbabilities', clusterProbabilities)
    }),
    ...(hotSpotScores && {hotSpotScores: bind('hotSpotScores', hotSpotScores)}),
    ...(neighborOffsets && {
      neighborOffsets: bind('neighborOffsets', neighborOffsets, rowCount + 1)
    }),
    ...(neighborIndices && {
      neighborIndices: bind('neighborIndices', neighborIndices, neighborIndices.byteLength / 4)
    })
  };
}

function valueColor(allowCounts = false) {
  const columnType = allowCounts ? 'u32' : 'f32';
  const value = allowCounts
    ? 'select(bitcast<f32>(surfaceValues[row]), f32(surfaceValues[row]), analysisStyle.unsignedValues != 0u)'
    : 'surfaceValues[row]';
  return /* wgsl */ `
@group(2) @binding(auto) var<storage, read> surfaceValues: array<${columnType}>;
fn getValueColor(row: u32) -> vec3<f32> {
  let value = ${value};
  if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u) {
    return vec3<f32>(0.78, 0.80, 0.82);
  }
  let domain = analysisStyle.domain;
  let amount = clamp((value - domain.x) / (domain.y - domain.x), 0.0, 1.0);
  return mix(vec3<f32>(0.90, 0.97, 0.91), vec3<f32>(0.04, 0.25, 0.42), amount);
}
`;
}

// Each vertex gets the feature row of its source polygon. A feature with several parts
// should still address one statistical row and have one selection across all views.
const CLUSTER_STYLE: ShaderPlugin = {
  name: 'moran-cluster',
  module: {
    name: 'analysisStyle',
    uniformTypes: {
      selected: 'u32',
      significance: 'f32',
      domain: 'vec2<f32>',
      brushBounds: 'vec4<f32>',
      brushing: 'u32',
      centered: 'u32'
    },
    source: /* wgsl */ `
struct ClusterStyle { selected: u32, significance: f32, domain: vec2<f32>, brushBounds: vec4<f32>, brushing: u32, centered: u32 };
@group(2) @binding(auto) var<storage, read> clusterLag: array<f32>;
@group(2) @binding(auto) var<storage, read> clusterStatistics: array<f32>;
@group(2) @binding(auto) var<storage, read> clusterObservations: array<f32>;
@group(2) @binding(auto) var<uniform> analysisStyle: ClusterStyle;
@group(2) @binding(auto) var<storage, read> clusterQuadrants: array<u32>;
@group(2) @binding(auto) var<storage, read> clusterProbabilities: array<f32>;
${valueColor()}
${MORAN_DISPLAY_WGSL}
fn getClusterColor(row: u32) -> vec3<f32> {
  if (analysisStyle.domain.x != analysisStyle.domain.y) { return getValueColor(row); }
  let group = getMoranDisplayQuadrant(
    clusterQuadrants[row], clusterProbabilities[row], analysisStyle.significance
  );
  return MORAN_COLORS[group] / 255.0;
}
fn getSurfaceColor(row: u32) -> vec3<f32> {
  let color = getClusterColor(row);
  if (analysisStyle.brushing == 0u) { return color; }
  let coordinates = getMoranCoordinates(
    clusterObservations[row], clusterLag[row], clusterStatistics[1], analysisStyle.centered
  );
  let deviation = clusterStatistics[3];
  let valid = isDrawableMoranPoint(coordinates, deviation);
  let inside = valid && isMoranPointInsideBrush(getMoranDisplayPoint(coordinates, deviation), analysisStyle.brushBounds);
  return select(mix(color, vec3f(0.98), 0.84), color, inside);
}
`
  }
};

const HOT_SPOT_STYLE: ShaderPlugin = {
  name: 'getis-hot-spots',
  module: {
    name: 'analysisStyle',
    uniformTypes: {selected: 'u32', significance: 'f32', domain: 'vec2<f32>'},
    source: /* wgsl */ `
struct HotSpotStyle { selected: u32, significance: f32, domain: vec2<f32> };
@group(2) @binding(auto) var<uniform> analysisStyle: HotSpotStyle;
@group(2) @binding(auto) var<storage, read> hotSpotScores: array<f32>;
@group(2) @binding(auto) var<storage, read> clusterProbabilities: array<f32>;
${valueColor()}
fn getSurfaceColor(row: u32) -> vec3f {
  if (analysisStyle.domain.x != analysisStyle.domain.y) { return getValueColor(row); }
  let probability = clusterProbabilities[row];
  let score = hotSpotScores[row];
  if (!(probability >= 0.0 && probability <= analysisStyle.significance &&
        abs(score) > 0.0 && abs(score) < 3.4028234e38)) {
    return vec3f(${CLUSTER_COLORS[0].join(', ')}) / 255.0;
  }
  return select(vec3f(${CLUSTER_COLORS[3].join(', ')}), vec3f(${CLUSTER_COLORS[1].join(', ')}), score > 0.0) / 255.0;
}
`
  }
};

const CHOROPLETH_STYLE: ShaderPlugin = {
  name: 'choropleth',
  module: {
    name: 'analysisStyle',
    uniformTypes: {selected: 'u32', unsignedValues: 'u32', domain: 'vec2<f32>'},
    source: /* wgsl */ `
struct ChoroplethStyle { selected: u32, unsignedValues: u32, domain: vec2<f32> };
@group(2) @binding(auto) var<uniform> analysisStyle: ChoroplethStyle;
${valueColor(true)}
fn getSurfaceColor(row: u32) -> vec3<f32> { return getValueColor(row); }
`
  }
};

function polygonPlugin(style: ShaderPlugin): ShaderPlugin {
  return {
    ...style,
    vertexInputs: {analysisRow: 'u32'},
    interStageVariables: {surfaceColor: {type: 'vec3<f32>', interpolation: 'flat'}},
    injections: {
      'wgsl:vs:#main-start': `
surfaceColor = getSurfaceColor(analysisRow);
if (analysisRow == analysisStyle.selected) {
  surfaceColor = mix(surfaceColor, vec3<f32>(1.0, 0.78, 0.12), 0.40);
}`,
      'wgsl:fs:DECKGL_FILTER_COLOR': `
if (picking.isActive < 0.5) {
  *color = vec4<f32>(surfaceColor, (*color).a);
}`
    }
  };
}

// One potential link per destination. Only edges in the selected CSR row survive.
// GPUContiguityWeights produces ascending IDs. Binary search bounds the work for high-degree
// polygons. Clip rejected lines before rasterization, including the degenerate self link.
const LINK_PLUGIN: ShaderPlugin = {
  name: 'neighbor-links',
  module: {
    name: 'analysisStyle',
    uniformTypes: {selected: 'u32'},
    source: /* wgsl */ `
struct NeighborStyle { selected: u32 };
@group(2) @binding(auto) var<uniform> analysisStyle: NeighborStyle;
@group(2) @binding(auto) var<storage, read> neighborOffsets: array<u32>;
@group(2) @binding(auto) var<storage, read> neighborIndices: array<u32>;
@group(2) @binding(auto) var<storage, read> surfaceValues: array<f32>;
fn hasObservation(row: u32) -> bool {
  return (bitcast<u32>(surfaceValues[row]) & 0x7f800000u) != 0x7f800000u;
}
fn isNeighbor(row: u32) -> bool {
  let selected = analysisStyle.selected;
  if (row == selected || !hasObservation(selected) || !hasObservation(row)) { return false; }
  let capacity = arrayLength(&neighborIndices);
  var start = min(neighborOffsets[selected], capacity);
  var end = min(neighborOffsets[selected + 1u], capacity);
  while (start < end) {
    let middle = start + (end - start) / 2u;
    let neighbor = neighborIndices[middle];
    if (neighbor == row) { return true; }
    if (neighbor < row) {
      start = middle + 1u;
    } else {
      end = middle;
    }
  }
  return false;
}
`
  },
  vertexInputs: {analysisRow: 'u32'},
  injections: {
    'wgsl:vs:DECKGL_FILTER_GL_POSITION':
      'if (!isNeighbor(analysisRow)) { *position = vec4<f32>(0.0, 0.0, 2.0, 1.0); }'
  }
};

class AnalysisStyleExtension extends RetainedAnalysisExtension<ShaderPlugin> {
  static override extensionName = 'AnalysisStyleExtension';

  override initializeState(this: Layer): void {
    if (this.context.device.type !== 'webgpu') {
      throw new Error('Analysis map layers require a WebGPU device');
    }
    this.getAttributeManager()?.add({
      analysisRow: {
        size: 1,
        stepMode: 'dynamic',
        type: 'uint32',
        accessor: (feature: {row: number}) => feature.row
      }
    });
  }

  override getShaders(this: Layer, extension: this) {
    return {plugins: [extension.opts]};
  }

  override updateState(this: Layer<SurfaceProps>): void {
    const {analysisRowCount, analysisStyle} = this.props;
    const bindings = getSurfaceBindings(this.context.device, analysisRowCount, analysisStyle);
    super.updateState.call(this);
    this.setShaderModuleProps({analysisStyle: bindings});
  }
}

export const HOT_SPOT_EXTENSIONS = [new AnalysisStyleExtension(polygonPlugin(HOT_SPOT_STYLE))];
export const CLUSTER_EXTENSIONS = [new AnalysisStyleExtension(polygonPlugin(CLUSTER_STYLE))];
export const CHOROPLETH_EXTENSIONS = [new AnalysisStyleExtension(polygonPlugin(CHOROPLETH_STYLE))];
export const LINK_EXTENSIONS = [new AnalysisStyleExtension(LINK_PLUGIN)];
