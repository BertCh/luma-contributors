// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {destroyResources, type OwnedResource, rollbackResources} from '../core/resources';
import {parseMapColor} from '../map/deck/attributes';
import type {RelationshipView} from './relationship-canvas';

// Display only. Coordinates are normalized in double precision before upload.
const SHADER = /* wgsl */ `
struct Mark {
  position: vec2f,
  color: u32,
}
struct Point {
  @builtin(position) position: vec4f,
  @location(0) corner: vec2f,
  @location(1) color: vec4f,
}
@group(0) @binding(0) var<uniform> controls: vec4f;
@group(0) @binding(1) var<storage, read> marks: array<Mark>;

@vertex fn vertexMain(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Point {
  let mark = marks[instance];
  let corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
  let center = (mark.position * 2.0 - 1.0) * (1.0 - controls.w * controls.xy);
  let color = unpack4x8unorm(mark.color);
  return Point(vec4f(center + corner * 4.0 * controls.xy, 0.0, 1.0),
    corner, vec4f(color.rgb, color.a * controls.z));
}

@fragment fn fragmentMain(point: Point) -> @location(0) vec4f {
  let coverage = 1.0 - smoothstep(3.0, 4.0, length(point.corner) * 4.0);
  return vec4f(point.color.rgb, point.color.a * coverage);
}
`;

function packMarks({points, colors}: RelationshipView) {
  const values = new Float32Array(points.length * 4);
  const bytes = new Uint8Array(values.buffer);
  const palette = new Map<string, number[]>();
  for (const [offset, point] of points.entries()) {
    values[offset * 4] = point.horizontal;
    values[offset * 4 + 1] = point.vertical;
    const color = colors[point.index] || 'black';
    let channels = palette.get(color);
    if (!channels) {
      channels = parseMapColor(color) ?? [0, 0, 0, 255];
      palette.set(color, channels);
    }
    bytes.set(channels, offset * 16 + 8);
  }
  return bytes;
}

/** One instanced draw. Selection changes only update the opacity uniform. */
export function createRelationshipRenderer(device: Device, canvas: HTMLCanvasElement) {
  const resources: OwnedResource[] = [];
  function track<Resource extends OwnedResource>(resource: Resource) {
    resources.push(resource);
    return resource;
  }
  let marks: Buffer | undefined;
  let previous: RelationshipView | undefined;
  try {
    const context = track(
      device.createCanvasContext({canvas, alphaMode: 'premultiplied', pixelSizeSource: 'css-dpr'})
    );
    const controls = track(
      device.createBuffer({byteLength: 16, usage: Buffer.UNIFORM | Buffer.COPY_DST})
    );
    const pipeline = track(
      device.createRenderPipeline({
        id: 'relationship-plot',
        vs: track(device.createShader({stage: 'vertex', source: SHADER})),
        fs: track(device.createShader({stage: 'fragment', source: SHADER})),
        vertexEntryPoint: 'vertexMain',
        fragmentEntryPoint: 'fragmentMain',
        shaderLayout: {
          attributes: [],
          bindings: [
            {name: 'controls', type: 'uniform', group: 0, location: 0},
            {name: 'marks', type: 'read-only-storage', group: 0, location: 1}
          ]
        },
        topology: 'triangle-strip',
        parameters: {
          cullMode: 'none',
          sampleCount: 1,
          blend: true,
          blendColorSrcFactor: 'src-alpha',
          blendColorDstFactor: 'one-minus-src-alpha',
          blendAlphaSrcFactor: 'one',
          blendAlphaDstFactor: 'one-minus-src-alpha'
        }
      })
    );
    return {
      draw(view: RelationshipView) {
        if (device.isLost) throw new Error('Relationship plot device unavailable.');
        const [width, height] = context.getCSSSize();
        if (!context.isInitialized || width <= 2 * view.padding || height <= 2 * view.padding)
          return;
        if (!marks || previous?.points !== view.points || previous.colors !== view.colors) {
          if (view.points.length * 16 > device.limits.maxStorageBufferBindingSize)
            throw new Error('Relationship plot exceeds the device storage binding size.');
          marks?.destroy();
          marks = device.createBuffer({
            id: 'relationship-marks',
            usage: Buffer.STORAGE | Buffer.COPY_DST,
            data: packMarks(view)
          });
          previous = view;
        }
        controls.write(new Float32Array([2 / width, 2 / height, view.opacity, view.padding]));
        const encoder = device.createCommandEncoder();
        try {
          const pass = encoder.beginRenderPass({
            framebuffer: context.getCurrentFramebuffer({depthStencilFormat: false}),
            clearColor: [0, 0, 0, 0],
            clearDepth: false
          });
          try {
            pass.setPipeline(pipeline);
            pass.setBindings({controls, marks});
            pass.draw({vertexCount: 4, instanceCount: view.points.length});
          } finally {
            pass.end();
          }
          device.submit(encoder.finish());
        } finally {
          if (!encoder.destroyed) encoder.destroy();
        }
      },
      destroy() {
        if (marks) resources.push(marks);
        destroyResources('Relationship plot', resources);
      }
    };
  } catch (error) {
    return rollbackResources('Relationship plot', resources, error);
  }
}
