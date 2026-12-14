// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck, OrthographicView, type Layer} from '@deck.gl/core';
import {BitmapLayer, LineLayer, PathLayer, ScatterplotLayer, TextLayer} from '@deck.gl/layers';
import {Texture, type Buffer} from '@luma.gl/core/api';
import {WebGPUBuffer, WebGPUTexture, type WebGPUDevice} from '@luma.gl/core/webgpu';
import {
  BACKGROUND_LABEL,
  CAMERAS,
  FLOOR_LABEL,
  IMAGE,
  MAP,
  PIXELS,
  ROUTE_SOURCE,
  STRUCTURE_LABEL,
  TRACK_CAPACITY,
  VOLUME,
  ray,
  type Camera,
  type Position
} from './scene';
import type {ReplayPipeline, Track} from './pipeline';

export const CAMERA_COLORS: [number, number, number][] = [
  [123, 202, 255],
  [255, 183, 99],
  [203, 167, 255],
  [134, 228, 182]
];
const TRACK_COLORS: [number, number, number][] = [
  [249, 167, 101],
  [87, 224, 201]
];
const SURFACE_FORMAT = 'rgba8unorm' as const;

const QUAD = /* wgsl */ `
struct Screen {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) selector: u32,
}
@vertex fn vertexMain(@builtin(vertex_index) corner: u32, @builtin(instance_index) selector: u32) -> Screen {
  let uv = vec2f(f32((corner << 1u) & 2u), f32(corner & 2u));
  return Screen(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv, selector);
}
`;

const SENSOR_FRAGMENT = /* wgsl */ `
@group(0) @binding(0) var<storage, read> depths: array<f32>;
@group(0) @binding(1) var<storage, read> surfaces: array<u32>;
@fragment fn fragmentMain(screen: Screen) -> @location(0) vec4f {
  let camera = screen.selector % 4u;
  let mode = screen.selector / 4u;
  let pixel = vec2u(clamp(screen.uv, vec2f(0.0), vec2f(0.99999)) * vec2f(${IMAGE.width}.0, ${IMAGE.height}.0));
  let index = camera * ${PIXELS}u + pixel.y * ${IMAGE.width}u + pixel.x;
  let label = surfaces[index];
  let depth = depths[index];
  if (label == ${BACKGROUND_LABEL}u || (mode == 2u && label >= ${TRACK_CAPACITY}u)) { return vec4f(0.035, 0.067, 0.086, 1.0); }
  var color = vec3f(0.33, 0.46, 0.55);
  if (label == 0u) { color = vec3f(0.99, 0.50, 0.28); }
  if (label == 1u) { color = vec3f(0.25, 0.85, 0.71); }
  if (label == ${FLOOR_LABEL}u) { color = vec3f(0.26, 0.37, 0.43); }
  if (label == ${STRUCTURE_LABEL}u) { color = vec3f(0.51, 0.63, 0.72); }
  if (mode == 1u) {
    color = mix(vec3f(0.089, 0.17, 0.32), vec3f(0.60, 0.95, 1.0), 1.0 - clamp(depth / 12.0, 0.0, 1.0));
  } else if (mode == 0u) {
    let bands = 0.95 - 0.08 * f32(u32(depth * 1.5) % 2u);
    color *= bands * (1.0 - 0.44 * clamp(depth / 12.0, 0.0, 1.0));
  }
  return vec4f(color, 1.0);
}
`;

const MAP_FRAGMENT = /* wgsl */ `
@group(0) @binding(0) var<storage, read> evidence: array<i32>;
@group(0) @binding(1) var<storage, read> validity: array<u32>;
@group(0) @binding(2) var<storage, read> friction: array<f32>;
@group(0) @binding(3) var<storage, read> classes: array<f32>;
@group(0) @binding(4) var<storage, read> coverage: array<u32>;
@fragment fn fragmentMain(screen: Screen) -> @location(0) vec4f {
  let mapUV = clamp(vec2f(screen.uv.x, 1.0 - screen.uv.y), vec2f(0.0), vec2f(0.99999));
  let lattice = mapUV * vec2f(${MAP.width}.0, ${MAP.height}.0);
  let cell = vec2u(lattice);
  let index = cell.y * ${MAP.width}u + cell.x;
  let support = f32(coverage[index]) * 0.25;
  var color = vec3f(0.060, 0.101, 0.127);
  if (validity[index] != 0u) {
    color = select(vec3f(0.44, 0.25, 0.23), vec3f(0.108, 0.30, 0.33), friction[index] == 1.0);
    color *= 0.72 + 0.18 * support + 0.20 * clamp(abs(f32(evidence[index])) / 4096.0, 0.0, 1.0);
  }
  if (screen.selector == 1u && classes[3u * index] >= 0.0) {
    color = classes[3u * index] * vec3f(0.12, 0.32, 0.39) +
      classes[3u * index + 1u] * vec3f(0.61, 0.40, 0.25) +
      classes[3u * index + 2u] * vec3f(0.93, 0.53, 0.30);
  }
  if (screen.selector == 2u && coverage[index] != 0u) {
    color = mix(vec3f(0.08, 0.18, 0.25), vec3f(0.28, 0.74, 0.90), support);
  }
  let edge = min(fract(lattice), vec2f(1.0) - fract(lattice));
  if (min(edge.x, edge.y) <= 0.025) { color *= 0.73; }
  return vec4f(color, 1.0);
}
`;

const TSDF_FRAGMENT = /* wgsl */ `
@group(0) @binding(0) var<storage, read> distanceField: array<f32>;
@group(0) @binding(1) var<storage, read> validVoxels: array<u32>;
@fragment fn fragmentMain(screen: Screen) -> @location(0) vec4f {
  let mapUV = clamp(vec2f(screen.uv.x, 1.0 - screen.uv.y), vec2f(0.0), vec2f(0.99999));
  let cell = vec2u(mapUV * vec2f(${VOLUME.width}.0, ${VOLUME.height}.0));
  let horizontal = cell.x + cell.y * ${VOLUME.width}u;
  var value = vec3f(0.060, 0.101, 0.127);
  for (var level = 0u; level < ${VOLUME.levels}u; level++) {
    let index = horizontal + level * ${VOLUME.width * VOLUME.height}u;
    if (validVoxels[index] != 0u && abs(distanceField[index]) < 0.42) {
      let strength = f32(level) / ${VOLUME.levels}.0;
      value = mix(vec3f(0.12, 0.31, 0.40), vec3f(0.58, 0.94, 1.0), strength);
    }
  }
  return vec4f(value, 1.0);
}
`;

function makePipeline(device: WebGPUDevice, format: GPUTextureFormat, fragment: string) {
  const module = device.handle.createShaderModule({code: QUAD + fragment});
  return device.handle.createRenderPipeline({
    layout: 'auto',
    vertex: {module, entryPoint: 'vertexMain'},
    fragment: {module, entryPoint: 'fragmentMain', targets: [{format}]}
  });
}

function bind(device: WebGPUDevice, pipeline: GPURenderPipeline, buffers: Buffer[]): GPUBindGroup {
  return device.handle.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => {
      if (!(buffer instanceof WebGPUBuffer))
        throw new Error('Camera rig presentation requires WebGPU buffers');
      return {binding, resource: {buffer: buffer.handle}};
    })
  });
}

function canvasContext(device: WebGPUDevice, canvas: HTMLCanvasElement, format: GPUTextureFormat) {
  const context = canvas.getContext('webgpu');
  if (!context) throw new Error('Unable to configure a camera rig inset');
  context.configure({device: device.handle, format, alphaMode: 'opaque'});
  return context;
}

function draw(
  encoder: GPUCommandEncoder,
  view: GPUTextureView,
  pipeline: GPURenderPipeline,
  bindings: GPUBindGroup,
  selector: number
): void {
  const pass = encoder.beginRenderPass({
    colorAttachments: [{view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1]}]
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindings);
  pass.draw(3, 1, 0, selector);
  pass.end();
}

export function pointForCell(cell: number): Position {
  return [
    MAP.minimum + ((cell % MAP.width) + 0.5) * MAP.cellSize,
    MAP.minimum + (Math.floor(cell / MAP.width) + 0.5) * MAP.cellSize,
    0.1
  ];
}

function cameraLines(estimated: readonly Camera[]) {
  return [...CAMERAS, ...estimated].flatMap((camera, index) => {
    const isEstimate = index >= CAMERAS.length;
    const corners = [
      [0, 0],
      [IMAGE.width - 1, 0],
      [IMAGE.width - 1, IMAGE.height - 1],
      [0, IMAGE.height - 1]
    ].map(
      ([column, row]) =>
        ray(camera, column, row).map((value, axis) => camera.origin[axis] + 2.4 * value) as Position
    );
    const color = [...CAMERA_COLORS[index % CAMERAS.length], isEstimate ? 215 : 57] as [
      number,
      number,
      number,
      number
    ];
    return [
      ...corners.map(corner => ({from: camera.origin, to: corner, color})),
      ...corners.map((corner, cornerIndex) => ({
        from: corner,
        to: corners[(cornerIndex + 1) % corners.length],
        color
      }))
    ];
  });
}

export type TrackTrail = {id: number; positions: Position[]};

export class RigDisplay {
  private readonly deck: Deck<OrthographicView>;
  private readonly bitmap: WebGPUTexture;
  private readonly overviewPipeline: GPURenderPipeline;
  private readonly sensorPipeline: GPURenderPipeline;
  private readonly surfacePipeline: GPURenderPipeline;
  private readonly overviewBindings: GPUBindGroup;
  private readonly sensorBindings: GPUBindGroup;
  private readonly surfaceBindings: GPUBindGroup;
  private readonly contexts: GPUCanvasContext[] = [];
  private readonly surface: GPUCanvasContext;

  constructor(
    private readonly device: WebGPUDevice,
    pipeline: ReplayPipeline,
    canvas: HTMLCanvasElement,
    insets: HTMLCanvasElement[],
    surface: HTMLCanvasElement,
    selectGoal: (cell: number) => void
  ) {
    const {columns} = pipeline;
    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    const texture = device.createTexture({
      id: 'camera-rig-bev-image',
      format: SURFACE_FORMAT,
      width: 384,
      height: 384,
      usage: Texture.RENDER | Texture.SAMPLE,
      sampler: {minFilter: 'nearest', magFilter: 'nearest'}
    });
    if (!(texture instanceof WebGPUTexture))
      throw new Error('Unable to allocate the GPU map image');
    this.bitmap = texture;
    this.overviewPipeline = makePipeline(device, SURFACE_FORMAT, MAP_FRAGMENT);
    this.sensorPipeline = makePipeline(device, canvasFormat, SENSOR_FRAGMENT);
    this.surfacePipeline = makePipeline(device, canvasFormat, TSDF_FRAGMENT);
    this.overviewBindings = bind(device, this.overviewPipeline, [
      columns.logOdds.buffer,
      columns.mapValidity.buffer,
      columns.friction.buffer,
      columns.classProbabilities.buffer,
      columns.mapCoverage.buffer
    ]);
    this.sensorBindings = bind(device, this.sensorPipeline, [
      columns.depth.buffer,
      columns.surfaces.buffer
    ]);
    this.surfaceBindings = bind(device, this.surfacePipeline, [
      columns.tsdf.buffer,
      columns.tsdfValidity.buffer
    ]);
    for (const inset of insets) this.contexts.push(canvasContext(device, inset, canvasFormat));
    this.surface = canvasContext(device, surface, canvasFormat);
    const extent = Math.min(canvas.parentElement!.clientWidth, canvas.parentElement!.clientHeight);
    this.deck = new Deck<OrthographicView>({
      canvas,
      device,
      views: new OrthographicView({flipY: false, controller: true}),
      initialViewState: {target: [0, 0, 0], zoom: Math.log2(Math.max(110, extent - 64) / 12)},
      onClick: info => {
        if (!info.coordinate) return;
        const column = Math.floor((info.coordinate[0] - MAP.minimum) / MAP.cellSize);
        const row = Math.floor((info.coordinate[1] - MAP.minimum) / MAP.cellSize);
        if (column >= 0 && column < MAP.width && row >= 0 && row < MAP.height)
          selectGoal(column + MAP.width * row);
      }
    });
  }

  drawOverview(
    mapMode: number,
    sensorMode: number,
    cameras: readonly Camera[],
    tracks: readonly Track[],
    trails: readonly TrackTrail[],
    route: readonly number[],
    goal: number
  ): void {
    const encoder = this.device.handle.createCommandEncoder({label: 'camera-rig-presentation'});
    draw(
      encoder,
      this.bitmap.handle.createView(),
      this.overviewPipeline,
      this.overviewBindings,
      mapMode
    );
    this.contexts.forEach((context, index) => {
      draw(
        encoder,
        context.getCurrentTexture().createView(),
        this.sensorPipeline,
        this.sensorBindings,
        index + 4 * sensorMode
      );
    });
    draw(
      encoder,
      this.surface.getCurrentTexture().createView(),
      this.surfacePipeline,
      this.surfaceBindings,
      0
    );
    this.device.handle.queue.submit([encoder.finish()]);

    const ends: {position: Position; name: string; color: [number, number, number]}[] = [
      {position: pointForCell(ROUTE_SOURCE), name: 'Start', color: [111, 201, 255]},
      {position: pointForCell(goal), name: 'Goal', color: [222, 243, 148]}
    ];
    const routeColor = [209, 242, 134] as const;
    const edge = MAP.minimum + MAP.width * MAP.cellSize;
    const layers: Layer[] = [
      new BitmapLayer({
        id: 'birdseye',
        image: this.bitmap,
        bounds: [MAP.minimum, MAP.minimum, edge, edge],
        textureParameters: {minFilter: 'nearest', magFilter: 'nearest'},
        pickable: true
      }),
      new LineLayer({
        id: 'camera-frusta',
        data: cameraLines(cameras),
        getSourcePosition: entry => entry.from,
        getTargetPosition: entry => entry.to,
        getColor: entry => entry.color,
        getWidth: 1.2,
        widthUnits: 'pixels'
      }),
      new PathLayer({
        id: 'least-cost-route',
        data: route.length ? [{path: route.map(pointForCell)}] : [],
        getPath: entry => entry.path,
        getColor: [...routeColor],
        getWidth: 3,
        widthUnits: 'pixels'
      }),
      new PathLayer<TrackTrail>({
        id: 'cart-trails',
        data: [...trails],
        getPath: entry => entry.positions,
        getColor: entry => [...TRACK_COLORS[entry.id % TRACK_COLORS.length], 170],
        getWidth: 2,
        widthUnits: 'pixels'
      }),
      new ScatterplotLayer<Track>({
        id: 'tracked-carts',
        data: [...tracks],
        getPosition: track => track.position,
        getFillColor: track => [
          ...TRACK_COLORS[track.id % TRACK_COLORS.length],
          track.measured ? 255 : 115
        ],
        getRadius: 6,
        radiusUnits: 'pixels'
      }),
      new ScatterplotLayer<(typeof ends)[number]>({
        id: 'route-endpoints',
        data: ends,
        getPosition: entry => entry.position,
        getFillColor: entry => entry.color,
        getRadius: 5,
        radiusUnits: 'pixels'
      }),
      new TextLayer<Track>({
        id: 'track-labels',
        data: [...tracks],
        getPosition: track => track.position,
        getText: track => `Cart ${track.id}`,
        getColor: [232, 244, 248],
        getSize: 12,
        getPixelOffset: [8, -11],
        getTextAnchor: 'start'
      }),
      new TextLayer({
        id: 'camera-labels',
        data: CAMERAS.map((camera, index) => ({camera, index})),
        getPosition: entry => entry.camera.origin,
        getText: entry => entry.camera.name,
        getColor: entry => CAMERA_COLORS[entry.index],
        getSize: 11,
        getPixelOffset: [0, -10]
      })
    ];
    this.deck.setProps({layers});
    this.deck.redraw('camera-rig-frame');
  }

  destroy(): void {
    this.deck.finalize();
    this.bitmap.destroy();
    this.surface.unconfigure();
    for (const context of this.contexts) context.unconfigure();
  }
}

const LIVE_FRAGMENT = /* wgsl */ `
@group(0) @binding(0) var<storage, read> batch: array<f32>;
@group(0) @binding(1) var<storage, read> depth: array<f32>;
@group(0) @binding(2) var<storage, read> validity: array<u32>;
@fragment fn fragmentMain(screen: Screen) -> @location(0) vec4f {
  let pixel = vec2u(clamp(screen.uv, vec2f(0.0), vec2f(0.99999)) * vec2f(${IMAGE.width}.0, ${IMAGE.height}.0));
  let index = pixel.y * ${IMAGE.width}u + pixel.x;
  let camera = screen.selector % 4u;
  let base = camera * 3u * ${PIXELS}u + index;
  if (screen.selector / 4u == 0u) {
    return vec4f(batch[base], batch[base + ${PIXELS}u], batch[base + ${2 * PIXELS}u], 1.0);
  }
  let depthIndex = camera * ${PIXELS}u + index;
  let color = select(0.0, 1.0 - clamp(depth[depthIndex] / 10.0, 0.0, 1.0), validity[depthIndex] != 0u);
  return vec4f(color * 0.60, color * 0.91, color, 1.0);
}
`;

export function createLiveDisplay(
  device: WebGPUDevice,
  canvases: HTMLCanvasElement[],
  buffers: Buffer[]
) {
  const format = navigator.gpu.getPreferredCanvasFormat();
  const pipeline = makePipeline(device, format, LIVE_FRAGMENT);
  const bindings = bind(device, pipeline, buffers);
  const contexts = canvases.map(canvas => canvasContext(device, canvas, format));
  return {
    draw(showDepth: boolean) {
      const encoder = device.handle.createCommandEncoder({label: 'camera-rig-live-display'});
      contexts.forEach((context, index) => {
        draw(
          encoder,
          context.getCurrentTexture().createView(),
          pipeline,
          bindings,
          index + (showDepth ? 4 : 0)
        );
      });
      device.handle.queue.submit([encoder.finish()]);
    },
    destroy() {
      for (const context of contexts) context.unconfigure();
    }
  };
}
