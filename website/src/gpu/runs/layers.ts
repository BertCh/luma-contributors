// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Layers for declarative runs that the flagship demo kit does not have: filled polygon meshes,
// segments with typed values (categorical labels), charts (bars, line, scatter) for scalar and
// table outputs, and images whose cells already hold a color or a direction. They extend the kit's DemoLayer, so they read analysis output buffers directly
// and share its look (ramps, categories, solid colors).

import {Buffer, type Device} from '@luma.gl/core';
import {DemoLayer, getValues, PALETTE_STRUCT, type ValueFormat} from '../demos/kit';

type HighlightColor = readonly [number, number, number, number];
type HighlightSource = {kind: 'row'} | {kind: 'ids' | 'mask'; buffer: Buffer};

function getHighlightShader(source: HighlightSource, binding: number): string {
  const declaration =
    source.kind === 'row'
      ? ''
      : `@group(0) @binding(${binding + 1}) var<storage, read> selectionWords: array<u32>;`;
  const selected =
    source.kind === 'mask'
      ? 'selectionWords[row] != 0u'
      : `${source.kind === 'row' ? 'row' : 'selectionWords[row]'} == selection.selectedId`;
  const readRow =
    source.kind === 'row' ? '' : 'if (row >= arrayLength(&selectionWords)) { return false; }';
  return /* wgsl */ `
struct RunSelection {
  color: vec4f,
  otherColor: vec4f,
  selectedId: u32
};
@group(0) @binding(${binding}) var<uniform> selection: RunSelection;
${declaration}
fn isHighlighted(row: u32) -> bool {
  ${readRow}
  return ${source.kind === 'mask' ? selected : `selection.selectedId != 0xffffffffu && ${selected}`};
}
`;
}

/** Owns only the style uniform. Selection words are borrowed from the run. */
export class HighlightableRunLayer extends DemoLayer {
  private readonly selectionBuffer?: Buffer;
  private readonly selectionValues: Float32Array;
  private readonly selectionWords: Uint32Array;

  constructor(
    device: Device,
    id: string,
    shader: string,
    bindings: Record<string, Buffer>,
    count: number,
    source?: HighlightSource
  ) {
    const selection =
      source &&
      device.createBuffer({
        byteLength: 48,
        usage: Buffer.UNIFORM | Buffer.COPY_DST
      });
    try {
      super(
        device,
        id,
        shader,
        {
          ...bindings,
          ...(selection ? {selection} : {}),
          ...(source && source.kind !== 'row' ? {selectionWords: source.buffer} : {})
        },
        count
      );
    } catch (error) {
      selection?.destroy();
      throw error;
    }
    this.selectionBuffer = selection;
    this.selectionValues = new Float32Array(12);
    this.selectionWords = new Uint32Array(this.selectionValues.buffer);
  }

  setHighlight(id: number | undefined, color: HighlightColor, otherColor?: HighlightColor): void {
    if (!this.selectionBuffer) return;
    this.selectionValues.set(color, 0);
    this.selectionValues.set(otherColor ?? [0, 0, 0, 0], 4);
    this.selectionWords[8] =
      id !== undefined && Number.isInteger(id) && id >= 0 && id < 0xffffffff ? id : 0xffffffff;
    this.selectionBuffer.write(this.selectionValues);
  }

  override destroy(): void {
    super.destroy();
    this.selectionBuffer?.destroy();
  }
}

/** A separate overlay for a raster's exact uint32 IDs or a nonzero mask, with nearest cells. */
export class RasterHighlightLayer extends HighlightableRunLayer {
  constructor(
    device: Device,
    private readonly columns: number,
    private readonly rows: number,
    source: HighlightSource
  ) {
    super(
      device,
      'run-raster-highlight',
      /* wgsl */ `
${PALETTE_STRUCT}
${getHighlightShader(source, 1)}
struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f
};

@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  let corners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0)
  );
  let corner = corners[vertexIndex];
  return VertexOutput(vec4f((corner * 2.0 - 1.0) * look.scale, 0.0, 1.0),
    vec2f(corner.x, 1.0 - corner.y));
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let cell = vec2u(clamp(floor(input.uv * look.grid), vec2f(0.0), look.grid - 1.0));
  let row = cell.y * u32(look.grid.x) + cell.x;
  let color = select(selection.otherColor, selection.color, isHighlighted(row));
  return vec4f(color.rgb, color.a * look.alpha);
}
`,
      {},
      1,
      source
    );
  }

  protected override writeGrid(values: Float32Array): void {
    values[12] = this.columns;
    values[13] = this.rows;
  }
}

// Triangle list over `positions` (vec2f) given by `indices`; triangle t takes the value of row
// `owners[t]` (the polygon the triangle belongs to). Invalid values draw in the solid color.
const getMeshShader = (format: ValueFormat) => /* wgsl */ `
${PALETTE_STRUCT}
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> owners: array<u32>;
${getValues(format, 4)}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) value: f32
};

@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  let point = positions[indices[vertexIndex]];
  var output: VertexOutput;
  output.position = vec4f(worldToClip(point), 0.0, 1.0);
  output.value = readValue(owners[vertexIndex / 3u]);
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  var color = colorize(input.value);
  if (look.mode < -0.5 || color.a == 0.0) {
    color = look.light;
  }
  return vec4f(color.rgb, color.a * look.alpha);
}
`;

/** Filled polygons: a triangle mesh whose triangles are colored by their owner polygon's value. */
export class MeshLayer extends DemoLayer {
  constructor(
    device: Device,
    positions: Buffer,
    indices: Buffer,
    owners: Buffer,
    values: Buffer,
    triangleCount: number,
    valueFormat: ValueFormat
  ) {
    super(device, 'run-mesh', getMeshShader(valueFormat), {positions, indices, owners, values}, 1);
    this.model.setVertexCount(Math.max(triangleCount, 1) * 3);
  }

  protected override get usesSolid(): boolean {
    return true;
  }
}

// Strokes share the position and feather math for indexed edges and packed segments.
const getEdgeShader = (
  format: ValueFormat,
  valueSource: 'node' | 'segment' | 'solid',
  packed: boolean,
  highlight?: HighlightSource
) => /* wgsl */ `
${PALETTE_STRUCT}
${
  packed
    ? /* wgsl */ `
@group(0) @binding(1) var<storage, read> segments: array<vec4f>;
@group(0) @binding(2) var<storage, read> counts: array<u32>;
`
    : /* wgsl */ `
@group(0) @binding(1) var<storage, read> nodes: array<vec2f>;
@group(0) @binding(2) var<storage, read> edges: array<vec2u>;
`
}
${valueSource === 'solid' ? '' : getValues(format, 3)}
${highlight ? getHighlightShader(highlight, 4) : ''}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) ${valueSource === 'segment' ? '@interpolate(flat)' : ''} value: f32,
  @location(1) across: f32,
  ${highlight ? '@location(2) @interpolate(flat) selected: u32,' : ''}
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  var output: VertexOutput;
  ${
    packed
      ? /* wgsl */ `
  if (instanceIndex >= counts[0]) {
    output.position = vec4f(2.0, 2.0, 0.0, 1.0);
    return output;
  }
  let segment = segments[instanceIndex];
  let start = worldToClip(segment.xy);
  let end = worldToClip(segment.zw);
  `
      : /* wgsl */ `
  let edge = edges[instanceIndex];
  let start = worldToClip(nodes[edge.x]);
  let end = worldToClip(nodes[edge.y]);
  `
  }
  var along = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
  var side = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
  let halfSize = look.size * 0.5;
  let startPixels = start * halfSize;
  let endPixels = end * halfSize;
  let direction = normalize(endPixels - startPixels + vec2f(1.0e-6, 0.0));
  let normal = vec2f(-direction.y, direction.x);
  let pixels = mix(startPixels, endPixels, along[vertexIndex]) + normal * side[vertexIndex] * look.radius;
  output.position = vec4f(pixels / halfSize, 0.0, 1.0);
  ${
    valueSource === 'segment'
      ? 'output.value = readValue(instanceIndex);'
      : valueSource === 'node'
        ? /* wgsl */ `
  let startValue = readValue(edge.x);
  let endValue = readValue(edge.y);
  if (look.mode > 1.5) {
    output.value = select(endValue, startValue, isValid(startValue));
  } else {
    output.value = select(max(startValue, endValue), mix(startValue, endValue, along[vertexIndex]), isValid(startValue) && isValid(endValue));
  }
  `
        : ''
  }
  ${highlight ? 'output.selected = select(0u, 1u, isHighlighted(instanceIndex));' : ''}
  output.across = side[vertexIndex];
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let feather = 1.0 - smoothstep(0.6, 1.0, abs(input.across));
  ${
    highlight
      ? /* wgsl */ `
  if (input.selected != 0u || selection.otherColor.a != 0.0) {
    let color = select(selection.otherColor, selection.color, input.selected != 0u);
    return vec4f(color.rgb, color.a * feather * look.alpha);
  }
  `
      : ''
  }
  ${
    valueSource === 'solid'
      ? /* wgsl */ `
  return vec4f(look.light.rgb, look.light.a * feather * look.alpha);
  `
      : /* wgsl */ `
  var color = colorize(input.value);
  if (look.mode < -0.5 || color.a == 0.0) {
    return vec4f(look.light.rgb, look.light.a * look.alpha ${packed ? '* feather' : ''});
  }
  return vec4f(color.rgb, color.a * feather * look.alpha);
  `
  }
}
`;

/** Edges between node positions, with one value per node or per edge. */
export class EdgeLayer extends HighlightableRunLayer {
  constructor(
    device: Device,
    nodes: Buffer,
    edges: Buffer,
    values: Buffer,
    edgeCount: number,
    valueFormat: ValueFormat,
    perSegment = false,
    highlight?: HighlightSource
  ) {
    super(
      device,
      'run-edges',
      getEdgeShader(valueFormat, perSegment ? 'segment' : 'node', false, highlight),
      {nodes, edges, values},
      edgeCount,
      highlight
    );
  }

  protected override get usesSolid(): boolean {
    return true;
  }
}

/** Packed endpoints with optional row values, rendered up to the live GPU count. */
export class ValuedLineLayer extends HighlightableRunLayer {
  constructor(
    device: Device,
    segments: Buffer,
    counts: Buffer,
    capacity: number,
    values: Buffer | undefined,
    format: ValueFormat,
    highlight?: HighlightSource
  ) {
    super(
      device,
      'run-valued-lines',
      getEdgeShader(format, values ? 'segment' : 'solid', true, highlight),
      values ? {segments, counts, values} : {segments, counts},
      capacity,
      highlight
    );
  }

  protected override get usesSolid(): boolean {
    return true;
  }
}

export type ChartKind = 'bars' | 'line' | 'scatter';

const CHART_PLOT = /* wgsl */ `
// plot[0]: rectangle in world units (x0, y0, x1, y1); plot[1]: x range (min, max) for scatter.
@group(0) @binding(2) var<uniform> plot: array<vec4f, 2>;

fn plotPoint(x: f32, normalizedY: f32) -> vec2f {
  let world = vec2f(mix(plot[0].x, plot[0].z, x), mix(plot[0].y, plot[0].w, normalizedY));
  return worldToClip(world);
}

fn normalizeValue(value: f32) -> f32 {
  var span = look.range.y - look.range.x;
  if (abs(span) < 1.0e-12) {
    span = 1.0e-12;
  }
  return clamp((value - look.range.x) / span, 0.0, 1.0);
}
`;

const getBarsShader = (format: ValueFormat) => /* wgsl */ `
${PALETTE_STRUCT}
${getValues(format, 1)}
${CHART_PLOT}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) value: f32
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  var corners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0)
  );
  let corner = corners[vertexIndex];
  let count = f32(arrayLength(&values));
  let value = readValue(instanceIndex);
  let height = select(0.0, normalizeValue(value), isValid(value));
  let x = (f32(instanceIndex) + 0.1 + corner.x * 0.8) / count;
  var output: VertexOutput;
  output.position = vec4f(plotPoint(x, corner.y * height), 0.0, 1.0);
  output.value = value;
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  var color = colorize(input.value);
  if (look.mode < -0.5 || color.a == 0.0) {
    color = look.light;
  }
  return vec4f(color.rgb, color.a * look.alpha);
}
`;

const getLineShader = (format: ValueFormat) => /* wgsl */ `
${PALETTE_STRUCT}
${getValues(format, 1)}
${CHART_PLOT}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) across: f32
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  let count = f32(arrayLength(&values));
  let first = readValue(instanceIndex);
  let second = readValue(instanceIndex + 1u);
  let start = plotPoint((f32(instanceIndex) + 0.5) / count, normalizeValue(first));
  let end = plotPoint((f32(instanceIndex) + 1.5) / count, normalizeValue(second));
  var along = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
  var side = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
  let halfSize = look.size * 0.5;
  let startPixels = start * halfSize;
  let endPixels = end * halfSize;
  let direction = normalize(endPixels - startPixels + vec2f(1.0e-6, 0.0));
  let normal = vec2f(-direction.y, direction.x);
  let pixels = mix(startPixels, endPixels, along[vertexIndex]) + normal * side[vertexIndex] * look.radius;
  var output: VertexOutput;
  output.position = vec4f(pixels / halfSize, 0.0, 1.0);
  output.across = side[vertexIndex];
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let feather = 1.0 - smoothstep(0.6, 1.0, abs(input.across));
  return vec4f(look.light.rgb, look.light.a * feather * look.alpha);
}
`;

const getScatterShader = (format: ValueFormat) => /* wgsl */ `
${PALETTE_STRUCT}
${getValues(format, 1)}
${CHART_PLOT}
@group(0) @binding(3) var<storage, read> xValues: array<f32>;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) local: vec2f
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0)
  );
  let corner = corners[vertexIndex];
  let sampleX = xValues[instanceIndex];
  let sampleY = readValue(instanceIndex);
  var output: VertexOutput;
  if ((bitcast<u32>(sampleX) & 0x7f800000u) == 0x7f800000u ||
      (bitcast<u32>(sampleY) & 0x7f800000u) == 0x7f800000u) {
    output.position = vec4f(2.0, 2.0, 0.0, 1.0);
    output.local = vec2f(0.0);
    return output;
  }
  var spanX = plot[1].y - plot[1].x;
  if (abs(spanX) < 1.0e-12) {
    spanX = 1.0e-12;
  }
  let x = clamp((sampleX - plot[1].x) / spanX, 0.0, 1.0);
  let center = plotPoint(x, normalizeValue(sampleY));
  output.position = vec4f(center + corner * look.radius * 2.0 / look.size, 0.0, 1.0);
  output.local = corner;
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let distance = length(input.local);
  if (distance > 1.0) {
    discard;
  }
  let edge = 1.0 - smoothstep(1.0 - 2.0 / max(look.radius, 1.0), 1.0, distance);
  return vec4f(look.light.rgb, look.light.a * edge * look.alpha);
}
`;

/**
 * A chart of a scalar or table output, drawn from its GPU buffer. Bars and line plot `values[i]`
 * at position i; scatter plots `values[i]` against `xValues[i]`. The y range comes from the look's
 * `range`; call `setPlot` for the rectangle (world units) and the scatter x range.
 */
export class ChartLayer extends DemoLayer {
  private readonly plotBuffer: Buffer;
  private readonly plotValues = new Float32Array(8);

  constructor(
    device: Device,
    kind: ChartKind,
    values: Buffer,
    xValues: Buffer,
    count: number,
    valueFormat: ValueFormat
  ) {
    const plotBuffer = device.createBuffer({
      byteLength: 32,
      usage: Buffer.UNIFORM | Buffer.COPY_DST
    });
    const shader =
      kind === 'bars'
        ? getBarsShader(valueFormat)
        : kind === 'line'
          ? getLineShader(valueFormat)
          : getScatterShader(valueFormat);
    super(
      device,
      `run-chart-${kind}`,
      shader,
      kind === 'scatter' ? {values, plot: plotBuffer, xValues} : {values, plot: plotBuffer},
      kind === 'line' ? Math.max(count - 1, 0) : count
    );
    this.plotBuffer = plotBuffer;
  }

  protected override get usesSolid(): boolean {
    return true;
  }

  setPlot(rectangle: readonly [number, number, number, number], xRange: readonly [number, number]) {
    this.plotValues.set(rectangle, 0);
    this.plotValues.set(xRange, 4);
    this.plotBuffer.write(this.plotValues);
  }

  override destroy(): void {
    super.destroy();
    this.plotBuffer.destroy();
  }
}

// A columns x rows grid (row 0 at the top) whose cells hold a color or a unit vector, not a value
// for a ramp. `premultiplied`: linear RGB multiplied by the opacity in the fourth component (what a
// composited splat color is); the picture is laid over the page background and gamma encoded.
// `normal`: a direction drawn as 0.5 + 0.5 n; a zero vector is no data and stays transparent.
export type ImageEncoding = 'premultiplied' | 'normal';

const getImageShader = (components: 3 | 4, encoding: ImageEncoding) => /* wgsl */ `
${PALETTE_STRUCT}
@group(0) @binding(1) var<storage, read> colors: array<f32>;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f
};

@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  var corners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0)
  );
  let corner = corners[vertexIndex];
  var output: VertexOutput;
  output.position = vec4f((corner * 2.0 - 1.0) * look.scale, 0.0, 1.0);
  output.uv = vec2f(corner.x, 1.0 - corner.y);
  return output;
}

fn cellColor(column: i32, row: i32) -> vec4f {
  let columns = i32(look.grid.x);
  let rows = i32(look.grid.y);
  let offset = u32(clamp(row, 0, rows - 1) * columns + clamp(column, 0, columns - 1)) * ${components}u;
  let cell = vec4f(colors[offset], colors[offset + 1u], colors[offset + 2u], ${
    components === 4 ? 'colors[offset + 3u]' : '1.0'
  });
  // Nonfinite cells are no data.
  return select(vec4f(0.0), cell, all(abs(cell) < vec4f(1.0e20)));
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let cell = input.uv * look.grid;
  var color = cellColor(i32(floor(cell.x)), i32(floor(cell.y)));
  if (look.smoothing > 0.5) {
    let shifted = cell - vec2f(0.5);
    let base = vec2i(floor(shifted));
    let fraction = shifted - floor(shifted);
    color = mix(
      mix(cellColor(base.x, base.y), cellColor(base.x + 1, base.y), fraction.x),
      mix(cellColor(base.x, base.y + 1), cellColor(base.x + 1, base.y + 1), fraction.x),
      fraction.y
    );
  }
  ${
    encoding === 'normal'
      ? /* wgsl */ `
  let size = length(color.xyz);
  if (size < 1.0e-6) {
    return vec4f(look.background.rgb, 0.0);
  }
  return vec4f(color.xyz / size * 0.5 + 0.5, look.alpha);`
      : /* wgsl */ `
  let opacity = clamp(color.a, 0.0, 1.0);
  if (opacity <= 0.0) {
    return vec4f(look.background.rgb, 0.0);
  }
  // Un-premultiply, encode for display, and let the blend lay it over the background.
  let encoded = pow(clamp(color.rgb / opacity, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  return vec4f(encoded, opacity * look.alpha);`
  }
}
`;

/** Draws a grid of colors or directions straight from an analysis buffer. */
export class ImageLayer extends DemoLayer {
  private readonly columns: number;
  private readonly rows: number;

  constructor(
    device: Device,
    colors: Buffer,
    columns: number,
    rows: number,
    components: 3 | 4,
    encoding: ImageEncoding
  ) {
    super(device, 'run-image', getImageShader(components, encoding), {colors}, 1);
    this.columns = columns;
    this.rows = rows;
  }

  protected override writeGrid(values: Float32Array): void {
    values[12] = this.columns;
    values[13] = this.rows;
  }
}
