// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device, type ShaderLayout} from '@luma.gl/core/api';
import {
  getDisplayStorageBinding,
  getMoranObservations,
  MORAN_DISPLAY_WGSL,
  packDisplaySignificance
} from '../cartography/extension';
import {destroyResources, type OwnedResource, rollbackResources} from '../core/resources';
import type {MoranViewProps} from '../statistics/types';
import {getMoranBrushBounds, POINT_PADDING, type MoranBrush} from './brush';

type ScatterView = MoranViewProps & {brush?: MoranBrush | null};
type Query = {x: number; y: number} | {direction: 'previous' | 'next'; anchor: number | null};

const SHADER_LAYOUT: ShaderLayout = {
  attributes: [],
  bindings: [
    {name: 'controls', type: 'uniform', group: 0, location: 0},
    {name: 'observations', type: 'read-only-storage', group: 0, location: 1},
    {name: 'lag', type: 'read-only-storage', group: 0, location: 2},
    {name: 'statistics', type: 'read-only-storage', group: 0, location: 3},
    {name: 'quadrants', type: 'read-only-storage', group: 0, location: 4},
    {name: 'probabilities', type: 'read-only-storage', group: 0, location: 5},
    {name: 'picked', type: 'storage', group: 0, location: 6}
  ]
};

const SCATTER_SHADER = /* wgsl */ `
struct Controls {
  pixel: vec2f,
  threshold: f32,
  selection: u32,
  pointer: vec2f,
  count: u32,
  navigation: u32,
  brush: vec4f,
  centered: u32,
  navigationAnchor: u32,
};
@group(0) @binding(0) var<uniform> controls: Controls;
@group(0) @binding(1) var<storage, read> observations: array<f32>;
@group(0) @binding(2) var<storage, read> lag: array<f32>;
@group(0) @binding(3) var<storage, read> statistics: array<f32>;
@group(0) @binding(4) var<storage, read> quadrants: array<u32>;
@group(0) @binding(5) var<storage, read> probabilities: array<f32>;
@group(0) @binding(6) var<storage, read_write> picked: atomic<u32>;

${MORAN_DISPLAY_WGSL}

struct Point {
  @builtin(position) position: vec4f,
  @location(0) corner: vec2f,
  @location(1) color: vec4f,
  @location(2) @interpolate(flat) index: u32,
};

@vertex fn vertexMain(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Point {
  // Draw a final copy of the selection on top of any overlapping points.
  let highlight = instance == controls.count;
  let row = select(instance, controls.selection, highlight);
  let coordinates = getMoranCoordinates(observations[row], lag[row], statistics[1], controls.centered);
  let deviation = statistics[3];
  var point: Point;
  // Omit missing values, undefined lags and zero-variance inputs.
  if (!isDrawableMoranPoint(coordinates, deviation)) {
    point.position = vec4f(2.0, 2.0, 0.0, 1.0);
    return point;
  }
  let standardized = getMoranDisplayPoint(coordinates, deviation);
  let inside = isMoranPointInsideBrush(standardized, controls.brush);
  let center = standardized / 3.0;
  let group = getMoranDisplayQuadrant(quadrants[row], probabilities[row], controls.threshold);
  let radius = select(select(2.1, 2.65, group != 0u), 5.0, highlight);
  point.corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
  point.position = vec4f(center * (1.0 - ${POINT_PADDING}.0 * controls.pixel) + point.corner * radius * controls.pixel, 0.0, 1.0);
  let opacity = select(0.7, 0.95, group != 0u) * select(0.16, 1.0, inside);
  point.color = vec4f(MORAN_COLORS[group] / 255.0, opacity);
  point.index = instance;
  return point;
}

@fragment fn fragmentMain(point: Point) -> @location(0) vec4f {
  let distanceFromCenter = length(point.corner);
  if (distanceFromCenter > 1.0) { discard; }
  // Keyboard navigation finds the next drawable row in dataset order.
  if (controls.navigation == 1u) {
    if (point.index < controls.count &&
        (controls.navigationAnchor == 0xffffffffu || point.index > controls.navigationAnchor)) {
      atomicMax(&picked, controls.count - point.index);
    }
  } else if (controls.navigation == 2u) {
    if (point.index < controls.count && point.index < controls.navigationAnchor) {
      atomicMax(&picked, point.index + 1u);
    }
  } else if (all(floor(point.position.xy) == controls.pointer)) {
    // The last drawn fragment at the clicked pixel wins.
    atomicMax(&picked, point.index + 1u);
  }
  var color = point.color;
  if (point.index == controls.count) {
    color = select(vec4f(1.0), vec4f(0.055, 0.11, 0.19, 1.0), distanceFromCenter > 0.56);
  }
  return vec4f(color.rgb, color.a * (1.0 - smoothstep(0.75, 1.0, distanceFromCenter)));
}
`;

/** One secondary canvas on the analysis device. Never submits Deck's frame encoder. */
export function createScatterRenderer(device: Device, canvas: HTMLCanvasElement) {
  const resources: OwnedResource[] = [];
  function track<Resource extends OwnedResource>(resource: Resource): Resource {
    resources.push(resource);
    return resource;
  }
  function destroy() {
    destroyResources('Moran scatterplot', resources.splice(0));
  }

  try {
    const context = track(
      device.createCanvasContext({canvas, alphaMode: 'premultiplied', pixelSizeSource: 'css-dpr'})
    );
    // WGSL aligns the brush to byte 32 and the struct size to a multiple of 16 bytes.
    const settings = new Float32Array(16);
    const controls = track(
      device.createBuffer({
        byteLength: settings.byteLength,
        usage: Buffer.UNIFORM | Buffer.COPY_DST
      })
    );
    const picked = track(
      device.createBuffer({
        byteLength: 4,
        usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
      })
    );
    const pipeline = track(
      device.createRenderPipeline({
        id: 'moran-scatterplot',
        vs: track(device.createShader({stage: 'vertex', source: SCATTER_SHADER})),
        fs: track(device.createShader({stage: 'fragment', source: SCATTER_SHADER})),
        vertexEntryPoint: 'vertexMain',
        fragmentEntryPoint: 'fragmentMain',
        shaderLayout: SHADER_LAYOUT,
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
    const indices = new Uint32Array(settings.buffer);

    let lastView: ScatterView | undefined;
    let prepared: ReturnType<typeof prepareView>;
    function prepareView({result, significance = 0.05, correction, brush}: ScatterView) {
      const observations = getMoranObservations(result);
      const bind = (buffer: Buffer, name: string, count = result.count) =>
        getDisplayStorageBinding(device, buffer, count, `MoranScatterplot ${name}`);
      const columns = {
        observations: bind(observations.buffer, 'observations'),
        lag: bind(result.spatialLag, 'spatialLag'),
        statistics: bind(result.globalStatistics, 'globalStatistics', 4),
        quadrants: bind(result.quadrants, 'quadrants'),
        probabilities: bind(
          correction === 'none' ? result.pValues : result.adjustedPValues,
          'probabilities'
        )
      };
      return {
        significance: packDisplaySignificance(significance, 'MoranScatterplot'),
        bounds: getMoranBrushBounds(brush),
        centered: observations.centered,
        bindings: {controls, picked, ...columns},
        buffers: Object.values(columns).map(binding => binding.buffer)
      };
    }

    function isAvailable(result: ScatterView['result']) {
      return resources.length > 0 && !device.isLost && !result.values.destroyed;
    }

    function draw(view: ScatterView, request?: {query: Query; destination: Buffer}) {
      const {result, selected} = view;
      if (!isAvailable(result)) return false;
      if (view !== lastView) {
        prepared = prepareView(view);
        lastView = view;
      }
      if (prepared.buffers.some(buffer => buffer.destroyed)) return false;
      const [width, height] = context.getCSSSize();
      if (!context.isInitialized || width < 12 || height < 12) return false;
      const framebuffer = context.getCurrentFramebuffer({depthStencilFormat: false});
      const query = request?.query;
      const pointer = query && 'x' in query ? query : undefined;
      const navigation = query && 'direction' in query ? query : undefined;
      const highlight =
        selected != null && Number.isInteger(selected) && selected >= 0 && selected < result.count;
      settings.set([2 / width, 2 / height, prepared.significance]);
      indices[3] = selected ?? 0;
      settings[4] = pointer ? Math.floor(pointer.x * canvas.width) : -1;
      settings[5] = pointer ? Math.floor(pointer.y * canvas.height) : -1;
      indices[6] = result.count;
      indices[7] = navigation ? (navigation.direction === 'next' ? 1 : 2) : 0;
      settings.set(prepared.bounds, 8);
      indices[12] = prepared.centered;
      indices[13] =
        navigation?.anchor ?? (navigation?.direction === 'next' ? 0xffffffff : result.count);
      controls.write(settings);
      if (request) picked.write(new Uint32Array(1));
      const encoder = device.createCommandEncoder();
      try {
        const pass = encoder.beginRenderPass({
          framebuffer,
          clearColor: [0, 0, 0, 0],
          clearDepth: false
        });
        try {
          pass.setPipeline(pipeline);
          pass.setBindings(prepared.bindings);
          pass.draw({vertexCount: 4, instanceCount: result.count + Number(highlight)});
        } finally {
          pass.end();
        }
        if (request) {
          encoder.copyBufferToBuffer({
            sourceBuffer: picked,
            destinationBuffer: request.destination,
            size: 4
          });
        }
        device.submit(encoder.finish());
        return true;
      } finally {
        if (!encoder.destroyed) encoder.destroy();
      }
    }

    async function query(
      view: ScatterView,
      selectionQuery: Query
    ): Promise<number | null | undefined> {
      if (!isAvailable(view.result)) return undefined;
      const destination = device.createBuffer({
        byteLength: 4,
        usage: Buffer.MAP_READ | Buffer.COPY_DST
      });
      let drawnBuffers: Buffer[] = [];
      const stillAvailable = () =>
        isAvailable(view.result) && drawnBuffers.every(buffer => !buffer.destroyed);
      try {
        if (!draw(view, {query: selectionQuery, destination})) return undefined;
        drawnBuffers = prepared.buffers;
        const bytes = await destination.readAsync();
        if (!stillAvailable()) return undefined;
        const rank = new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true);
        if (!rank) return null;
        if ('direction' in selectionQuery && selectionQuery.direction === 'next') {
          return view.result.count - rank;
        }
        const index = rank - 1;
        return index === view.result.count ? (view.selected ?? null) : index;
      } catch (error) {
        if (!stillAvailable()) return undefined;
        throw error;
      } finally {
        destination.destroy();
      }
    }
    return {
      draw: (view: ScatterView) => draw(view),
      pick: (view: ScatterView, x: number, y: number) => query(view, {x, y}),
      moveFocus: (view: ScatterView, direction: 'previous' | 'next', anchor: number | null) =>
        query(view, {direction, anchor}),
      destroy
    };
  } catch (error) {
    rollbackResources('Moran scatterplot', resources.splice(0), error);
  }
}
