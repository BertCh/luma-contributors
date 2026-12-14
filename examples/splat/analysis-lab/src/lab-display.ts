// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {WebGPUBuffer} from '@luma.gl/core/webgpu';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  getGPUSplatCameraParameterValues,
  GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED,
  GPU_SPLAT_VIEWSHED_STATUS_OUTSIDE,
  GPU_SPLAT_VIEWSHED_STATUS_VISIBLE,
  type GPUSplatPerspectiveCamera
} from '@luma-contributors/analysis/splat-analysis';
import type {LabSize} from './lab-camera';
import type {LabImage, LabPipeline, LabPoints, LabRaster} from './lab-pipeline';

const MODE = {
  rgb: 0,
  scalar: 1,
  difference: 2,
  normals: 3,
  dispersion: 4,
  linearity: 5,
  hillshade: 6,
  viewshed: 7,
  relief: 8
} as const;

const COLORS = /* wgsl */ `
fn ramp(value: f32) -> vec3f {
  let fraction = clamp(value, 0.0, 1.0) * 4.0;
  if (fraction < 1.0) { return mix(vec3f(0.055, 0.055, 0.21), vec3f(0.16, 0.28, 0.46), fraction); }
  if (fraction < 2.0) { return mix(vec3f(0.16, 0.28, 0.46), vec3f(0.19, 0.55, 0.55), fraction - 1.0); }
  if (fraction < 3.0) { return mix(vec3f(0.19, 0.55, 0.55), vec3f(0.48, 0.75, 0.44), fraction - 2.0); }
  return mix(vec3f(0.48, 0.75, 0.44), vec3f(0.98, 0.87, 0.50), fraction - 3.0);
}

`;

const RASTER_SHADER = /* wgsl */ `
${COLORS}
struct RasterSettings { dimensions: vec2f, valueRange: vec2f, viewport: vec4f, mode: u32 };
@group(0) @binding(0) var<uniform> settings: RasterSettings;
@group(0) @binding(1) var<storage, read> values: array<u32>;
@group(0) @binding(2) var<storage, read> validity: array<u32>;
@group(0) @binding(3) var<storage, read> secondary: array<f32>;
@group(0) @binding(4) var<storage, read> secondaryValidity: array<u32>;

@vertex fn rasterVertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  return vec4f(f32((index << 1u) & 2u) * 2.0 - 1.0, f32(index & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

fn rasterIndex(pixel: vec2u) -> u32 {
  return pixel.y * u32(settings.dimensions.x) + pixel.x;
}

fn sampleValid(index: u32) -> bool {
  if (validity[index] == 0u) { return false; }
  if (settings.mode == ${MODE.difference}u) { return secondaryValidity[index] != 0u; }
  return true;
}

fn readSample(index: u32) -> vec4f {
  switch settings.mode {
    case ${MODE.rgb}u: {
      let offset = 4u * index;
      return bitcast<vec4f>(vec4u(values[offset], values[offset + 1u], values[offset + 2u], values[offset + 3u]));
    }
    case ${MODE.normals}u: {
      let offset = 3u * index;
      let normal = bitcast<vec3f>(vec3u(values[offset], values[offset + 1u], values[offset + 2u]));
      return vec4f(normal, 0.0);
    }
    case ${MODE.linearity}u: { return vec4f(bitcast<f32>(values[3u * index]), 0.0, 0.0, 0.0); }
    case ${MODE.difference}u: {
      return vec4f(bitcast<f32>(values[index]) - secondary[index], 0.0, 0.0, 0.0);
    }
    case ${MODE.dispersion}u: {
      return vec4f(bitcast<f32>(values[index]), secondary[index], 0.0, 0.0);
    }
    default: { return vec4f(bitcast<f32>(values[index]), 0.0, 0.0, 0.0); }
  }
}

fn elevationRamp(fraction: f32) -> vec3f {
  if (fraction < 0.35) {
    return mix(vec3f(0.35, 0.65, 0.57), vec3f(0.66, 0.76, 0.49), fraction / 0.35);
  }
  if (fraction < 0.7) {
    return mix(vec3f(0.66, 0.76, 0.49), vec3f(0.79, 0.66, 0.49), (fraction - 0.35) / 0.35);
  }
  return mix(vec3f(0.79, 0.66, 0.49), vec3f(0.98, 0.96, 0.89), (fraction - 0.7) / 0.3);
}

@fragment fn rasterFragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let uv = (position.xy - settings.viewport.xy) / settings.viewport.zw;
  let pixel = uv * settings.dimensions;
  let lastPixel = vec2i(settings.dimensions) - vec2i(1);
  let nearest = rasterIndex(vec2u(clamp(vec2i(floor(pixel)), vec2i(0), lastPixel)));
  let background = mix(vec3f(0.12, 0.18, 0.23), vec3f(0.045, 0.067, 0.084), uv.y);
  let noData = vec4f(background, 1.0);
  if (settings.mode == ${MODE.viewshed}u) {
    let code = values[nearest];
    if (code == ${GPU_SPLAT_VIEWSHED_STATUS_OUTSIDE}u) { return vec4f(0.19, 0.24, 0.28, 1.0); }
    // A lost projection has no tile-local evidence. Qualify every in-frame result.
    if (validity[0] != 0u) { return vec4f(0.61, 0.45, 0.19, 1.0); }
    if (code == ${GPU_SPLAT_VIEWSHED_STATUS_VISIBLE}u) {
      return vec4f(mix(vec3f(0.19, 0.52, 0.42), vec3f(0.39, 0.77, 0.58), secondary[nearest]), 1.0);
    }
    if (code == ${GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED}u) { return vec4f(0.57, 0.30, 0.25, 1.0); }
    return vec4f(0.61, 0.45, 0.19, 1.0);
  }
  // Interpolate between pixel centres. Keep nearest validity at no-data boundaries
  // and exclude invalid neighbours. Missing premultiplied RGB is transparent black.
  if (settings.mode != ${MODE.rgb}u && !sampleValid(nearest)) { return noData; }
  let centred = pixel - vec2f(0.5);
  let corner = vec2i(floor(centred));
  let fraction = fract(centred);
  let hasShade = settings.mode == ${MODE.hillshade}u || settings.mode == ${MODE.relief}u;
  var total = vec4f(0.0);
  var totalWeight = 0.0;
  var shade = 0.0;
  var shadeWeight = 0.0;
  for (var row = 0; row < 2; row++) {
    for (var column = 0; column < 2; column++) {
      let interpolation = mix(vec2f(1.0) - fraction, fraction, vec2f(f32(column), f32(row)));
      let weight = interpolation.x * interpolation.y;
      let sampleIndex = rasterIndex(vec2u(clamp(corner + vec2i(column, row), vec2i(0), lastPixel)));
      if (weight > 0.0 && sampleValid(sampleIndex)) {
        total += readSample(sampleIndex) * weight;
        totalWeight += weight;
        if (hasShade && secondaryValidity[sampleIndex] != 0u) {
          shade += secondary[sampleIndex] * weight;
          shadeWeight += weight;
        }
      }
    }
  }
  if (settings.mode == ${MODE.rgb}u) {
    let opacity = clamp(total.w, 0.0, 1.0);
    let linear = total.xyz + pow(background, vec3f(2.2)) * (1.0 - opacity);
    return vec4f(pow(clamp(linear, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
  }
  if (totalWeight <= 0.0) { return noData; }
  let sampleValue = total / totalWeight;
  if (settings.mode == ${MODE.normals}u) {
    var direction = readSample(nearest).xyz;
    if (dot(sampleValue.xyz, sampleValue.xyz) > 1e-12) { direction = normalize(sampleValue.xyz); }
    return vec4f(direction * 0.5 + 0.5, 1.0);
  }
  if (settings.mode == ${MODE.difference}u) {
    let signedValue = clamp(sampleValue.x / settings.valueRange.y, -1.0, 1.0);
    let neutral = vec3f(0.84, 0.85, 0.81);
    let end = select(vec3f(0.22, 0.52, 0.78), vec3f(0.92, 0.39, 0.20), signedValue >= 0.0);
    return vec4f(mix(neutral, end, abs(signedValue)), 1.0);
  }
  let scaledValue = clamp((sampleValue.x - settings.valueRange.x) / (settings.valueRange.y - settings.valueRange.x), 0.0, 1.0);
  if (hasShade) {
    var illumination = 0.6;
    if (shadeWeight > 0.0) { illumination = clamp(shade / shadeWeight, 0.0, 1.0); }
    if (settings.mode == ${MODE.relief}u) {
      return vec4f(mix(vec3f(0.12, 0.17, 0.19), vec3f(0.38, 0.44, 0.43), illumination), 1.0);
    }
    let color = elevationRamp(scaledValue) * (0.78 + 0.22 * illumination)
      + vec3f(0.09 * illumination);
    return vec4f(clamp(color, vec3f(0.0), vec3f(1.0)), 1.0);
  }
  var color = ramp(scaledValue);
  if (settings.mode == ${MODE.dispersion}u) {
    color = mix(background, color, sampleValue.y);
  }
  return vec4f(color, 1.0);
}
`;

const POINT_SHADER = /* wgsl */ `
struct PointSettings {
  view: mat4x4f, intrinsics: vec4f, clipping: vec4f, viewport: vec4f, range: vec4f
};
struct PointVertex {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) color: vec3f
};
@group(0) @binding(0) var<uniform> settings: PointSettings;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> validity: array<u32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read> colorValidity: array<u32>;
const CORNERS = array<vec2f, 6>(
  vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1)
);

fn rangeRamp(value: f32) -> vec3f {
  let fraction = clamp(value, 0.0, 1.0);
  let middle = vec3f(0.66, 0.92, 0.62);
  if (fraction < 0.5) { return mix(vec3f(0.40, 0.81, 1.0), middle, fraction * 2.0); }
  return mix(middle, vec3f(1.0, 0.77, 0.39), fraction * 2.0 - 1.0);
}

@vertex fn pointVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) row: u32) -> PointVertex {
  let uv = CORNERS[vertex];
  var result = PointVertex(vec4f(2.0, 2.0, 2.0, 1.0), uv, vec3f(0.0));
  if (validity[row] == 0u) { return result; }
  let offset = 3u * row;
  let world = vec4f(positions[offset], positions[offset + 1u], positions[offset + 2u], 1.0);
  let pixelOffset = uv * settings.viewport.z / settings.viewport.xy * 2.0;
  if (settings.range.z == 1.0) {
    // Match the north-up extent and viewport of the relief raster.
    let mapPosition = (world.xy - settings.intrinsics.xy) * settings.intrinsics.zw;
    if (any(mapPosition < vec2f(0.0)) || any(mapPosition >= vec2f(1.0))) { return result; }
    let heightFraction = clamp((world.z - settings.clipping.x) / settings.clipping.y, 0.0, 1.0);
    result.position = vec4f(vec2f(mapPosition.x * 2.0 - 1.0, 1.0 - mapPosition.y * 2.0) + pixelOffset,
      0.99 * (1.0 - heightFraction), 1.0);
    result.color = rangeRamp((values[row] - settings.range.x) / (settings.range.y - settings.range.x));
    return result;
  }
  let camera = settings.view * world;
  let near = settings.clipping.x;
  let far = settings.clipping.y;
  if (camera.z < near || camera.z > far) { return result; }
  let centre = settings.intrinsics.zw / settings.clipping.zw * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
  let cameraScale = settings.intrinsics.xy / settings.clipping.zw * vec2f(2.0, -2.0);
  let screen = camera.xy * cameraScale + (centre + pixelOffset) * camera.z;
  result.position = vec4f(screen, far / (far - near) * (camera.z - near), camera.z);
  if (colorValidity[row] == 0u) {
    result.color = vec3f(0.94, 0.66, 0.26);
  } else {
    let colorOffset = 4u * row;
    let color = vec3f(values[colorOffset], values[colorOffset + 1u], values[colorOffset + 2u]);
    result.color = pow(clamp(color, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  }
  return result;
}

@fragment fn pointFragment(point: PointVertex) -> @location(0) vec4f {
  if (dot(point.uv, point.uv) > 1.0) { discard; }
  return vec4f(point.color, 1.0);
}
`;

type Viewport = readonly [left: number, top: number, width: number, height: number];

function getNativeBuffer(pipeline: LabPipeline, view: GraphDataView): GPUBuffer {
  const buffer = pipeline.buffer(view);
  if (!(buffer instanceof WebGPUBuffer))
    throw new Error('Expected a WebGPU buffer for the lab display.');
  return buffer.handle;
}

/** Copies multiple small view ranges into a single asynchronous native readback. */
export async function readLabWords(
  device: GPUDevice,
  pipeline: LabPipeline,
  sources: readonly {view: GraphDataView; index?: number; length?: number}[]
): Promise<DataView> {
  const byteLength = sources.reduce((sum, source) => sum + (source.length ?? 1) * 4, 0);
  const staging = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
  });
  try {
    const encoder = device.createCommandEncoder({label: 'Lab readback'});
    let offset = 0;
    for (const {view, index = 0, length = 1} of sources) {
      encoder.copyBufferToBuffer(
        getNativeBuffer(pipeline, view),
        view.byteOffset + index * 4,
        staging,
        offset,
        length * 4
      );
      offset += length * 4;
    }
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return new DataView(staging.getMappedRange().slice(0));
  } finally {
    staging.destroy();
  }
}

function fitViewport(image: LabSize, left: number, width: number, height: number): Viewport {
  const scale = Math.min(width / image.width, height / image.height);
  const imageWidth = Math.min(width, Math.max(1, Math.floor(image.width * scale)));
  const imageHeight = Math.min(height, Math.max(1, Math.floor(image.height * scale)));
  return [
    Math.floor(left + (width - imageWidth) / 2),
    Math.floor((height - imageHeight) / 2),
    imageWidth,
    imageHeight
  ];
}

export class LabDisplay {
  private readonly context: GPUCanvasContext;
  private readonly rasterPipeline: GPURenderPipeline;
  private readonly pointPipeline: GPURenderPipeline;
  private readonly leftSettings: GPUBuffer;
  private readonly rightSettings: GPUBuffer;
  private readonly pointSettings: GPUBuffer;
  private readonly placeholder: GPUBuffer;
  private depthTexture?: GPUTexture;

  constructor(
    private readonly device: GPUDevice,
    private readonly canvas: HTMLCanvasElement
  ) {
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('A WebGPU canvas context could not be created.');
    this.context = context;
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({device, format, alphaMode: 'opaque'});
    const targets = [{format}];
    const raster = device.createShaderModule({code: RASTER_SHADER, label: 'Lab colour ramps'});
    const points = device.createShaderModule({code: POINT_SHADER, label: 'Lab points'});
    this.rasterPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {module: raster, entryPoint: 'rasterVertex'},
      fragment: {module: raster, entryPoint: 'rasterFragment', targets},
      depthStencil: {format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always'}
    });
    this.pointPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {module: points, entryPoint: 'pointVertex'},
      fragment: {module: points, entryPoint: 'pointFragment', targets},
      depthStencil: {format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less'}
    });
    const uniform = (size: number) =>
      device.createBuffer({size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    this.leftSettings = uniform(48);
    this.rightSettings = uniform(48);
    this.pointSettings = uniform(128);
    this.placeholder = device.createBuffer({size: 4, usage: GPUBufferUsage.STORAGE});
  }

  private drawRaster(
    pass: GPURenderPassEncoder,
    pipeline: LabPipeline,
    image: LabRaster,
    viewport: Viewport,
    settings: GPUBuffer
  ): void {
    const data = new ArrayBuffer(48);
    new Float32Array(data).set([image.width, image.height, ...image.range, ...viewport]);
    new Uint32Array(data)[8] = MODE[image.mode];
    this.device.queue.writeBuffer(settings, 0, data);
    const resources = [
      settings,
      getNativeBuffer(pipeline, image.values),
      ...[image.candidateOverflow ?? image.validity, image.secondary, image.secondaryValidity].map(
        view => (view ? getNativeBuffer(pipeline, view) : this.placeholder)
      )
    ];
    pass.setPipeline(this.rasterPipeline);
    pass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.rasterPipeline.getBindGroupLayout(0),
        entries: resources.map((buffer, binding) => ({binding, resource: {buffer}}))
      })
    );
    pass.setViewport(...viewport, 0, 1);
    pass.draw(3);
  }

  private drawPoints(
    pass: GPURenderPassEncoder,
    pipeline: LabPipeline,
    points: LabPoints,
    camera: GPUSplatPerspectiveCamera,
    viewport: Viewport
  ): void {
    const [, , width, height] = viewport;
    const projection = points.background
      ? new Float32Array(22)
      : getGPUSplatCameraParameterValues(camera).subarray(0, 22);
    if (points.background) {
      const {grid, raster} = points.background;
      projection.set(
        [
          grid.westEdge,
          grid.northEdge,
          1 / (grid.width * grid.cellSize),
          -1 / (grid.height * grid.cellSize),
          raster.range[0],
          raster.range[1] - raster.range[0]
        ],
        16
      );
    }
    const radius =
      points.mode === 'range'
        ? Math.max(2.2, width / 480)
        : Math.max(1.2, (0.8 * width) / pipeline.size.width);
    this.device.queue.writeBuffer(
      this.pointSettings,
      0,
      Float32Array.of(
        ...projection,
        pipeline.size.width,
        pipeline.size.height,
        width,
        height,
        radius,
        0,
        ...points.range,
        Number(points.mode === 'range'),
        0
      )
    );
    const resources = [
      this.pointSettings,
      getNativeBuffer(pipeline, points.positions),
      getNativeBuffer(pipeline, points.validity),
      getNativeBuffer(pipeline, points.values),
      points.colorValidity ? getNativeBuffer(pipeline, points.colorValidity) : this.placeholder
    ];
    pass.setPipeline(this.pointPipeline);
    pass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.pointPipeline.getBindGroupLayout(0),
        entries: resources.map((buffer, binding) => ({binding, resource: {buffer}}))
      })
    );
    pass.setViewport(...viewport, 0, 1);
    pass.draw(6, points.positions.length);
  }

  draw(
    pipeline: LabPipeline,
    rgb: LabRaster,
    image: LabImage,
    camera: GPUSplatPerspectiveCamera,
    split: number
  ): void {
    const width = this.canvas.width;
    const height = this.canvas.height;
    if (
      !this.depthTexture ||
      this.depthTexture.width !== width ||
      this.depthTexture.height !== height
    ) {
      this.depthTexture?.destroy();
      this.depthTexture = this.device.createTexture({
        size: [width, height],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT
      });
    }
    const divider = Math.round(width * split);
    const encoder = this.device.createCommandEncoder({label: 'Lab presentation'});
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: {r: 0.045, g: 0.067, b: 0.084, a: 1},
          loadOp: 'clear',
          storeOp: 'store'
        }
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard'
      }
    });
    const full: Viewport = [0, 0, width, height];
    if (divider > 0) {
      pass.setScissorRect(0, 0, divider, height);
      this.drawRaster(pass, pipeline, rgb, full, this.leftSettings);
    }
    if (divider < width) {
      pass.setScissorRect(divider, 0, width - divider, height);
      if (image.kind === 'raster') {
        const viewport = image.map ? fitViewport(image, divider, width - divider, height) : full;
        this.drawRaster(pass, pipeline, image, viewport, this.rightSettings);
      } else {
        const viewport = image.background
          ? fitViewport(image.background.raster, divider, width - divider, height)
          : full;
        if (image.background) {
          pass.setScissorRect(...viewport);
          this.drawRaster(pass, pipeline, image.background.raster, viewport, this.rightSettings);
        }
        this.drawPoints(pass, pipeline, image, camera, viewport);
      }
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  destroy(): void {
    this.context.unconfigure();
    this.depthTexture?.destroy();
    this.leftSettings.destroy();
    this.rightSettings.destroy();
    this.pointSettings.destroy();
    this.placeholder.destroy();
  }
}
