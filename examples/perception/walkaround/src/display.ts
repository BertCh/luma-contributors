// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {WebGPUBuffer, type WebGPUDevice} from '@luma.gl/core/webgpu';
import {OBJECT_RECORD_WGSL} from './object-records';
import type {WalkaroundColumns} from './resources';
import {IMAGE_WGSL, MAP_WGSL, OBJECTS, REPLAY_FRAMES, VOXELS} from './scene';

type CanvasName = 'rgb' | 'depth' | 'labels' | 'flow' | 'map' | 'reconstruction';
export type WalkaroundCanvases = Record<CanvasName, HTMLCanvasElement>;
type Binding = readonly [keyof WalkaroundColumns, string];

const TRIANGLE = /* wgsl */ `
struct ScreenVertex {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f
}
@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> ScreenVertex {
  let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
  return ScreenVertex(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}
`;

const COLORS = /* wgsl */ `
const BACKGROUND = vec3f(0.036, 0.061, 0.079);
fn objectColor(label: u32) -> vec3f {
  switch label {
    case 0u: { return vec3f(1.0, 0.39, 0.25); }
    case 1u: { return vec3f(0.17, 0.81, 0.66); }
    case 2u: { return vec3f(0.97, 0.68, 0.21); }
    default: { return vec3f(0.24, 0.32, 0.38); }
  }
}
`;

function declaration(bindings: readonly Binding[]): string {
  return bindings
    .map(
      ([name, type], index) =>
        `@group(0) @binding(${index}) var<storage, read> ${name}: array<${type}>;`
    )
    .join('\n');
}

function imageFragment(body: string): string {
  return /* wgsl */ `
@fragment fn fragmentMain(input: ScreenVertex) -> @location(0) vec4f {
  let width = f32(IMAGE_WIDTH);
  let height = f32(IMAGE_HEIGHT);
  let pixel = clamp(input.uv, vec2f(0.0), vec2f(0.999999)) * vec2f(width, height);
  let index = u32(pixel.x) + IMAGE_WIDTH * u32(pixel.y);
  var color = BACKGROUND;
  ${body}
  return vec4f(color, 1.0);
}
`;
}

const RASTERS: Record<
  Exclude<CanvasName, 'reconstruction'>,
  {bindings: readonly Binding[]; body: string}
> = {
  rgb: {
    bindings: [
      ['rgb', 'f32'],
      ['boxes', 'vec4f'],
      ['boxValidity', 'u32'],
      ['boxAge', 'u32'],
      ['boxDrift', 'u32']
    ],
    body: /* wgsl */ `
  color = vec3f(rgb[index], rgb[PIXELS + index], rgb[2u * PIXELS + index]);
  for (var object = 0u; object < 3u; object++) {
    if (boxValidity[object] == 0u) { continue; }
    let box = boxes[object];
    let centre = vec2f(pixelEdgeToCentre(pixel.x), pixelEdgeToCentre(pixel.y));
    let edge = min(centre - box.xy, box.zw - centre);
    if (all(edge >= vec2f(0.0)) && min(edge.x, edge.y) < 0.7) {
      color = select(objectColor(object), vec3f(1.0, 0.76, 0.32),
        boxAge[object] != 0u && boxDrift[object] != 0u);
    }
  }`
  },
  depth: {
    bindings: [
      ['depth', 'f32'],
      ['validity', 'u32'],
      ['age', 'u32']
    ],
    body: /* wgsl */ `
  if (validity[index] != 0u) {
    let nearWeight = 1.0 - clamp(depth[index] / 7.0, 0.0, 1.0);
    color = mix(vec3f(0.12, 0.22, 0.50), vec3f(0.44, 0.99, 0.80), nearWeight);
    color *= mix(1.0, 0.62, clamp(f32(age[index]) / 12.0, 0.0, 1.0));
  }`
  },
  labels: {
    bindings: [
      ['labels', 'u32'],
      ['labelValidity', 'u32']
    ],
    body: 'if (labelValidity[index] != 0u) { color = objectColor(labels[index]); }'
  },
  flow: {
    bindings: [
      ['flow', 'f32'],
      ['flowValidity', 'u32']
    ],
    body: /* wgsl */ `
  if (flowValidity[index] != 0u) {
    let delta = vec2f(flow[index], flow[PIXELS + index]);
    let speed = min(1.0, length(delta) * 0.5);
    let direction = delta / max(length(delta), 1e-6);
    let hue = vec3f(direction.x, direction.y, -direction.x) * 0.38 + 0.52;
    color = mix(vec3f(0.12, 0.17, 0.22), hue, speed);
  }`
  },
  map: {
    bindings: [
      ['map', 'u32'],
      ['traversable', 'u32'],
      ['routeMask', 'u32'],
      ['source', 'u32'],
      ['goal', 'u32'],
      ['routeSeed', 'u32']
    ],
    body: /* wgsl */ `
  let coordinate = clamp(input.uv, vec2f(0.0), vec2f(0.999999)) * vec2f(GRID.xz);
  let index = u32(coordinate.x) + u32(coordinate.y) * GRID.x;
  var color = BACKGROUND;
  if (map[index] == 1u) { color = vec3f(0.14, 0.25, 0.29); }
  if (map[index] == 2u) { color = vec3f(0.72, 0.33, 0.29); }
  if (traversable[index] != 0u) { color = vec3f(0.16, 0.42, 0.39); }
  if (routeMask[index] != 0u) { color = vec3f(0.45, 0.98, 0.70); }
  if (routeSeed[0] == index && routeMask[index] != 0u) { color = vec3f(0.84, 0.99, 0.84); }
  if (goal[0] == index) { color = vec3f(0.98, 0.73, 0.31); }
  if (source[0] == index) { color = vec3f(0.30, 0.73, 1.0); }
  let tile = fract(coordinate);
  if (min(tile.x, tile.y) < 0.06) { color *= 0.80; }
  return vec4f(color, 1.0);
`
  }
};

const POINTS: readonly Binding[] = [
  ['tsdf', 'f32'],
  ['tsdfValidity', 'u32'],
  ['path', 'vec4f'],
  ['estimatedPath', 'vec4f'],
  ['objectRecords', 'u32']
];
const SURFACE_POINTS = /* wgsl */ `
struct PointVertex {
  @builtin(position) position: vec4f,
  @location(0) color: vec3f
}
fn project(world: vec3f) -> vec3f {
  let forward = world.z - 3.0;
  return vec3f(world.x * 0.145 + forward * 0.135,
    -world.y * 0.27 + forward * 0.123 - world.x * 0.085,
    0.55 + forward * 0.045 + world.x * 0.018 + world.y * 0.021);
}
@vertex fn vertexMain(@builtin(instance_index) index: u32, @builtin(vertex_index) corner: u32) -> PointVertex {
  var world = vec3f(0.0);
  var color = vec3f(0.31, 0.60, 0.66);
  var radius = vec2f(0.006, 0.013);
  var visible = false;
  if (index < ${VOXELS}u) {
    let cell = vec3u(index % GRID.x, index / GRID.x % GRID.y, index / (GRID.x * GRID.y));
    world = GRID_ORIGIN + (vec3f(cell) + 0.5) * CELL_SIZE;
    visible = tsdfValidity[index] != 0u && abs(tsdf[index]) <= 0.52;
    color *= 0.55 + 0.45 * (1.0 - abs(tsdf[index]));
  } else if (index < ${VOXELS + REPLAY_FRAMES}u) {
    let record = path[index - ${VOXELS}u];
    world = record.xyz;
    color = vec3f(0.54, 0.94, 1.0);
    radius = vec2f(0.008, 0.018);
    visible = record.w != 0.0;
  } else if (index < ${VOXELS + 2 * REPLAY_FRAMES}u) {
    let record = estimatedPath[index - ${VOXELS + REPLAY_FRAMES}u];
    world = record.xyz - vec3f(0.0, 0.08, 0.0);
    color = vec3f(1.0, 0.76, 0.32);
    radius = vec2f(0.007, 0.015);
    visible = record.w != 0.0;
  } else {
    let object = index - ${VOXELS + 2 * REPLAY_FRAMES}u;
    let record = object * RECORD_STRIDE;
    world = vec3f(bitcast<f32>(objectRecords[record + RECORD_CENTER]),
      bitcast<f32>(objectRecords[record + RECORD_CENTER + 1u]),
      bitcast<f32>(objectRecords[record + RECORD_CENTER + 2u]));
    color = objectColor(object);
    radius = vec2f(0.022, 0.047);
    visible = objectRecords[record + RECORD_STATUS] <= 1u;
  }
  if (!visible) { return PointVertex(vec4f(4.0, 4.0, 2.0, 1.0), color); }
  let projected = project(world);
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
  );
  return PointVertex(vec4f(projected.xy + corners[corner] * radius, projected.z, 1.0), color);
}
@fragment fn fragmentMain(input: PointVertex) -> @location(0) vec4f {
  return vec4f(input.color, 1.0);
}
`;

type Pane = {
  canvas: HTMLCanvasElement;
  context: GPUCanvasContext;
  pipeline: GPURenderPipeline;
  bindings: readonly Binding[];
  group?: GPUBindGroup;
};

export class WalkaroundDisplay {
  private readonly panes = new Map<CanvasName, Pane>();
  private depthTexture?: GPUTexture;
  private columns?: WalkaroundColumns;

  constructor(
    private readonly device: WebGPUDevice,
    canvases: WalkaroundCanvases
  ) {
    const format = navigator.gpu.getPreferredCanvasFormat();
    for (const [name, canvas] of Object.entries(canvases) as [CanvasName, HTMLCanvasElement][]) {
      const context = canvas.getContext('webgpu');
      if (!context) throw new Error(`walkaround cannot configure the ${name} canvas`);
      context.configure({device: device.handle, format, alphaMode: 'opaque'});
      const reconstruction = name === 'reconstruction';
      const bindings = reconstruction ? POINTS : RASTERS[name].bindings;
      const body = reconstruction
        ? SURFACE_POINTS
        : TRIANGLE +
          (name === 'map'
            ? /* wgsl */ `
@fragment fn fragmentMain(input: ScreenVertex) -> @location(0) vec4f { ${RASTERS.map.body} }
`
            : imageFragment(RASTERS[name].body));
      const code =
        IMAGE_WGSL + MAP_WGSL + OBJECT_RECORD_WGSL + COLORS + declaration(bindings) + body;
      const module = device.handle.createShaderModule({label: `walkaround-${name}`, code});
      const pipeline = device.handle.createRenderPipeline({
        label: `walkaround-${name}`,
        layout: 'auto',
        vertex: {module, entryPoint: 'vertexMain'},
        fragment: {module, entryPoint: 'fragmentMain', targets: [{format}]},
        ...(reconstruction
          ? {
              depthStencil: {
                format: 'depth24plus' as const,
                depthWriteEnabled: true,
                depthCompare: 'less' as const
              }
            }
          : {})
      });
      this.panes.set(name, {canvas, context, pipeline, bindings});
    }
  }

  setColumns(columns: WalkaroundColumns): void {
    if (this.columns === columns) return;
    this.columns = columns;
    for (const pane of this.panes.values()) {
      pane.group = this.device.handle.createBindGroup({
        layout: pane.pipeline.getBindGroupLayout(0),
        entries: pane.bindings.map(([name], binding) => {
          const buffer = columns[name].buffer;
          if (!(buffer instanceof WebGPUBuffer)) throw new Error('walkaround needs WebGPU buffers');
          return {binding, resource: {buffer: buffer.handle}};
        })
      });
    }
  }

  draw(): void {
    const encoder = this.device.handle.createCommandEncoder({label: 'walkaround-display'});
    for (const [name, pane] of this.panes) {
      if (!pane.group || !pane.canvas.clientWidth || !pane.canvas.clientHeight) continue;
      const scale = Math.min(2, window.devicePixelRatio || 1);
      const width = Math.max(1, Math.round(pane.canvas.clientWidth * scale));
      const height = Math.max(1, Math.round(pane.canvas.clientHeight * scale));
      const resized = pane.canvas.width !== width || pane.canvas.height !== height;
      if (resized) {
        pane.canvas.width = width;
        pane.canvas.height = height;
      }
      const reconstruction = name === 'reconstruction';
      if (reconstruction && (resized || !this.depthTexture)) {
        this.depthTexture?.destroy();
        this.depthTexture = this.device.handle.createTexture({
          size: {width, height},
          format: 'depth24plus',
          usage: GPUTextureUsage.RENDER_ATTACHMENT
        });
      }
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: pane.context.getCurrentTexture().createView(),
            clearValue: {r: 0.036, g: 0.061, b: 0.079, a: 1},
            loadOp: 'clear',
            storeOp: 'store'
          }
        ],
        ...(reconstruction && this.depthTexture
          ? {
              depthStencilAttachment: {
                view: this.depthTexture.createView(),
                depthClearValue: 1,
                depthLoadOp: 'clear',
                depthStoreOp: 'discard'
              }
            }
          : {})
      });
      pass.setPipeline(pane.pipeline);
      pass.setBindGroup(0, pane.group);
      if (reconstruction) pass.draw(6, VOXELS + 2 * REPLAY_FRAMES + OBJECTS.length);
      else pass.draw(3);
      pass.end();
    }
    this.device.handle.queue.submit([encoder.finish()]);
  }

  destroy(): void {
    this.depthTexture?.destroy();
    for (const pane of this.panes.values()) pane.context.unconfigure();
    this.panes.clear();
  }
}
