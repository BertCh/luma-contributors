// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture, type Device, type RenderPass} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {requireTestDevice, submitGraph} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {
  createStorageBuffer,
  getDemoTheme,
  importBufferView,
  RasterLayer,
  type LookOptions
} from '../../../../website/src/gpu/demos/kit';
import type {RunBuffer, RunBuilder} from '../../../../website/src/gpu/runs/define-run';
import {createGridPanel} from '../../../../website/src/gpu/runs/entries/categories-cells-tests/_lib/grid-panel';
import {addSpectralIsraDisplayColors} from '../../../../website/src/gpu/runs/entries/raster-bands-indices/raster-spectral-isra';
import {
  EdgeLayer,
  ImageLayer,
  MeshLayer,
  RasterHighlightLayer,
  ValuedLineLayer
} from '../../../../website/src/gpu/runs/layers';
import {getRunPanelViewport} from '../../../../website/src/gpu/runs/run-panel';
import {RunReadbacks} from '../../../../website/src/gpu/runs/run-readbacks';
import {getLegacyAbundanceColors, getLegacySelectedCells} from './website-run-layer-reference';

const SIZE = 64;
const VIEW = {worldWidth: 1, worldHeight: 1, width: SIZE, height: SIZE};
const BLACK = [0, 0, 0, 255];
const THEME = getDemoTheme('dark');

function makeFramebuffer(device: Device) {
  const texture = device.createTexture({
    width: SIZE,
    height: SIZE,
    format: 'rgba8unorm',
    usage: Texture.RENDER_ATTACHMENT | Texture.COPY_SRC
  });
  const framebuffer = device.createFramebuffer({
    width: SIZE,
    height: SIZE,
    colorAttachments: [texture]
  });
  const layout = texture.computeMemoryLayout({});
  const pixels = device.createBuffer({
    byteLength: layout.byteLength,
    usage: Buffer.COPY_DST | Buffer.MAP_READ
  });
  return {
    async render(draw: (pass: RenderPass) => void) {
      const pass = device.beginRenderPass({framebuffer, clearColor: [0, 0, 0, 1]});
      draw(pass);
      pass.end();
      device.submit();
      texture.readBuffer({}, pixels);
      const bytes = await pixels.readAsync();
      return (column: number, row: number) => {
        const offset = row * layout.bytesPerRow + column * 4;
        return Array.from(bytes.subarray(offset, offset + 4));
      };
    },
    destroy() {
      pixels.destroy();
      framebuffer.destroy();
      texture.destroy();
    }
  };
}

test('a positioned pair-count raster matches the previous logarithmic quad mesh', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = makeFramebuffer(device);
  const world = {width: 2, height: 1};
  const view = {...VIEW, worldWidth: world.width, worldHeight: world.height};
  const grid = createGridPanel(2, [0.25, 0.125, 0.75, 0.625], world);
  const positions = createStorageBuffer(device, grid.positions);
  const indices = createStorageBuffer(device, grid.indices);
  const owners = createStorageBuffer(device, grid.owners);
  const counts = createStorageBuffer(device, Uint32Array.of(4, 8, 16, 32));
  const mesh = new MeshLayer(device, positions, indices, owners, counts, 8, 'uint32');
  const raster = new RasterLayer(device, counts, 2, 2, 'uint32');
  const look: LookOptions = {
    mode: 0,
    logarithmic: true,
    range: [2, 5],
    ramp: [0, 0.2, 0.4, 0.6, 0.8, 1].map(level => [level, level, level] as const)
  };
  try {
    mesh.update(view, THEME, look);
    raster.update(VIEW, THEME, look);
    const legacy = await frame.render(pass => mesh.draw(pass));
    const resident = await frame.render(pass => {
      pass.setParameters({viewport: getRunPanelViewport(grid.panel, view, SIZE, SIZE)});
      raster.draw(pass);
    });
    const points = [
      [28, 32],
      [36, 32],
      [28, 40],
      [36, 40],
      [23, 40],
      [40, 40]
    ] as const;
    expect(points.map(([x, y]) => resident(x, y))).toEqual(points.map(([x, y]) => legacy(x, y)));
    expect(resident(36, 32)[0]).toBeCloseTo(85, 0);
    expect(resident(28, 40)[0]).toBeCloseTo(170, 0);
    expect(resident(36, 40)).toEqual([255, 255, 255, 255]);
    expect(resident(40, 40)).toEqual(BLACK);
  } finally {
    mesh.destroy();
    raster.destroy();
    for (const buffer of [positions, indices, owners, counts]) buffer.destroy();
    frame.destroy();
  }
});

test('resident edge values equal the former doubled endpoint values and packed lines obey count', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = makeFramebuffer(device);
  const nodes = createStorageBuffer(
    device,
    Float32Array.of(0.82, 0.75, 0.82, 0.25, 0.2, 0.75, 0.2, 0.25)
  );
  const edges = createStorageBuffer(device, Uint32Array.of(2, 0, 3, 1));
  const oldValues = createStorageBuffer(device, Uint32Array.of(1, 2, 1, 2));
  const values = createStorageBuffer(device, Uint32Array.of(1, 2));
  const segments = createStorageBuffer(
    device,
    Float32Array.of(0.2, 0.75, 0.82, 0.75, 0.2, 0.25, 0.82, 0.25)
  );
  const counts = createStorageBuffer(device, Uint32Array.of(1));
  const old = new EdgeLayer(device, nodes, edges, oldValues, 2, 'uint32');
  const current = new EdgeLayer(device, nodes, edges, values, 2, 'uint32', true);
  const packed = new ValuedLineLayer(device, segments, counts, 2, values, 'uint32');
  const lookup: LookOptions = {
    mode: 2,
    radius: 3,
    categories: [
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 0]
    ]
  };
  try {
    for (const layer of [old, current, packed]) layer.update(VIEW, THEME, lookup);
    const legacy = await frame.render(pass => old.draw(pass));
    const resident = await frame.render(pass => current.draw(pass));
    const prefix = await frame.render(pass => packed.draw(pass));
    const positions = [
      [8, 16],
      [32, 16],
      [55, 16],
      [32, 48]
    ] as const;
    expect(positions.map(([x, y]) => resident(x, y))).toEqual(
      positions.map(([x, y]) => legacy(x, y))
    );
    expect(resident(8, 16)).toEqual(BLACK);
    expect(resident(32, 16)).toEqual([255, 0, 0, 255]);
    expect(resident(55, 16)).toEqual(BLACK);
    expect(resident(32, 48)).toEqual([0, 255, 0, 255]);
    expect(prefix(32, 16)).toEqual(resident(32, 16));
    expect(prefix(32, 48)).toEqual(BLACK);
    counts.write(Uint32Array.of(2));
    const full = await frame.render(pass => packed.draw(pass));
    expect(full(32, 48)).toEqual(resident(32, 48));
  } finally {
    for (const layer of [old, current, packed]) layer.destroy();
    for (const buffer of [nodes, edges, oldValues, values, segments, counts]) buffer.destroy();
    frame.destroy();
  }
});

test('resident raster selectors match a CPU mask and a panel preserves image orientation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = makeFramebuffer(device);
  const labels = Uint32Array.of(0x01000000, 0x01000001, 0xffffffff, 0x01000001);
  const selectedId = 0x01000001;
  const selected = getLegacySelectedCells(labels, selectedId);
  const ids = createStorageBuffer(device, labels);
  const mask = createStorageBuffer(
    device,
    Uint32Array.from(labels, (_, cell) => (selected.includes(cell) ? 9 : 0))
  );
  const oldMask = createStorageBuffer(
    device,
    Uint32Array.from(labels, (_, cell) => Number(selected.includes(cell)))
  );
  const colors = createStorageBuffer(device, Float32Array.of(1, 0, 0, 1, 0, 0, 1, 1));
  const old = new RasterLayer(device, oldMask, 2, 2, 'uint32');
  const idLayer = new RasterHighlightLayer(device, 2, 2, {kind: 'ids', buffer: ids});
  const maskLayer = new RasterHighlightLayer(device, 2, 2, {kind: 'mask', buffer: mask});
  const image = new ImageLayer(device, colors, 1, 2, 4, 'premultiplied');
  const highlight = [1, 1, 1, 0.55] as const;
  try {
    old.update(VIEW, THEME, {mode: 2, categories: [[0, 0, 0, 0], highlight]});
    idLayer.update(VIEW, THEME);
    maskLayer.update(VIEW, THEME);
    image.update(VIEW, THEME);
    idLayer.setHighlight(selectedId, highlight);
    maskLayer.setHighlight(undefined, highlight);
    const legacy = await frame.render(pass => old.draw(pass));
    const byId = await frame.render(pass => idLayer.draw(pass));
    const byMask = await frame.render(pass => maskLayer.draw(pass));
    const cells = [
      [16, 16],
      [48, 16],
      [16, 48],
      [48, 48]
    ] as const;
    expect(cells.map(([x, y]) => byId(x, y))).toEqual(cells.map(([x, y]) => legacy(x, y)));
    expect(cells.map(([x, y]) => byMask(x, y))).toEqual(cells.map(([x, y]) => legacy(x, y)));
    expect(cells.flatMap(([x, y], index) => (byId(x, y)[0] > 0 ? [index] : []))).toEqual(selected);
    idLayer.setHighlight(0xffffffff, highlight);
    const missing = await frame.render(pass => idLayer.draw(pass));
    expect(missing(16, 48)).toEqual(BLACK);
    expect(missing(48, 16)).toEqual(BLACK);
    idLayer.setHighlight(0x01000000, highlight);
    const moved = await frame.render(pass => idLayer.draw(pass));
    expect(moved(16, 16)[0]).toBeGreaterThan(0);
    expect(moved(48, 16)).toEqual(BLACK);

    const inPanel = await frame.render(pass => {
      pass.setParameters({
        viewport: getRunPanelViewport([0.25, 0.25, 0.75, 0.75], VIEW, SIZE, SIZE)
      });
      image.draw(pass);
    });
    expect(inPanel(15, 24)).toEqual(BLACK);
    expect(inPanel(16, 24)).toEqual([255, 0, 0, 255]);
    expect(inPanel(47, 40)).toEqual([0, 0, 255, 255]);
    expect(inPanel(48, 40)).toEqual(BLACK);
  } finally {
    for (const layer of [old, idLayer, maskLayer, image]) layer.destroy();
    for (const buffer of [ids, mask, oldMask, colors]) buffer.destroy();
    frame.destroy();
  }
});

test('resident ISRA color mapping and batched output slices preserve the original analysis words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph<void>(device);
  const abundanceWords = Float32Array.of(1, 0.25, 1.5, 0.125, NaN, 0.5, -0.125, 0.5);
  const expected = getLegacyAbundanceColors(abundanceWords);
  const wrap = <Format extends 'float32' | 'float32x4'>(
    id: string,
    format: Format,
    data: Float32Array,
    length: number
  ): RunBuffer<Format> => {
    const buffer = createStorageBuffer(device, data);
    return {
      id,
      format,
      buffer,
      length,
      view: importBufferView(graph, id, buffer, format, length),
      write: next => buffer.write(next)
    };
  };
  const abundances = wrap('abundances', 'float32', abundanceWords, 8);
  const colors = wrap('colors', 'float32x4', new Float32Array(16).fill(0.75), 4);
  const legacyColors = createStorageBuffer(device, expected);
  const frame = makeFramebuffer(device);
  const legacyImage = new ImageLayer(device, legacyColors, 4, 1, 4, 'premultiplied');
  const residentImage = new ImageLayer(device, colors.buffer, 4, 1, 4, 'premultiplied');
  const unexpectedAllocation = () => {
    throw new Error('The display adapter receives its output');
  };
  const builder: RunBuilder = {
    device,
    graph,
    allocate: unexpectedAllocation,
    upload: unexpectedAllocation,
    own: unexpectedAllocation
  };
  const readbacks = new RunReadbacks(device);
  let executable: ReturnType<typeof graph.compile> | undefined;
  try {
    addSpectralIsraDisplayColors(builder, abundances, colors);
    executable = graph.compile();
    submitGraph(device, executable);
    readbacks.settle();
    const read = readbacks.capture();
    const [first, second, third] = await Promise.all([
      read(colors, 16, 32),
      read(abundances),
      read(colors)
    ]);
    expect(first).toEqual(await colors.buffer.readAsync(16, 32));
    expect(second).toEqual(new Uint8Array(abundanceWords.buffer));
    expect(third).toEqual(await colors.buffer.readAsync());
    const actual = new Float32Array(third.buffer, third.byteOffset, 16);
    // The old CPU upload rounded once from float64. The GPU intermediates round in float32.
    actual.forEach((value, index) => {
      expect(Number.isFinite(value)).toBe(true);
      expect(Math.abs(value - expected[index])).toBeLessThanOrEqual(1e-7);
    });
    expect(actual.slice(8, 12)).toEqual(Float32Array.of(0, 0, 0, 0));
    legacyImage.update(VIEW, THEME);
    residentImage.update(VIEW, THEME);
    const legacyPixels = await frame.render(pass => legacyImage.draw(pass));
    const residentPixels = await frame.render(pass => residentImage.draw(pass));
    const columns = [8, 24, 40, 56];
    expect(columns.map(column => residentPixels(column, 32))).toEqual(
      columns.map(column => legacyPixels(column, 32))
    );
    expect(residentPixels(40, 32)).toEqual(BLACK);
  } finally {
    legacyImage.destroy();
    residentImage.destroy();
    frame.destroy();
    legacyColors.destroy();
    readbacks.destroy();
    executable?.destroy();
    abundances.buffer.destroy();
    colors.buffer.destroy();
  }
});
