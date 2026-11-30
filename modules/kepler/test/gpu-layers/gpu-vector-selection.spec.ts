// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck, OrthographicView} from '@deck.gl/core';
import {
  GPUArcLayer,
  GPUArrowHeadLayer,
  GPUFlowCirclesLayer,
  GPUFlowLinesLayer,
  GPULineLayer,
  GPUScatterplotLayer
} from '../../../../examples/deck/kepler-compute/gpu-layers/index';
import {Buffer, Texture, type Device} from '@luma.gl/core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';

const VIEWPORT_SIZE = 64;

/** Offset picking identity without allocating a vector with more than 16 million rows. */
class WrappedHighlightScatterplotLayer extends GPUScatterplotLayer {
  override getShaders(shaders: {source: string}) {
    const pickingCall = 'gpuVectorPickingColor(instanceIndex + scatterStyle.rowIndexOffset)';
    expect(shaders.source).toContain(pickingCall);
    return super.getShaders({
      ...shaders,
      source: shaders.source.replace(
        pickingCall,
        'gpuVectorPickingColor(instanceIndex + scatterStyle.rowIndexOffset + 0x1000000u)'
      )
    });
  }
}

for (const kind of ['point', 'line', 'arc'] as const) {
  test(`GPU ${kind} selection updates rendering and picking without source readback`, async () => {
    const device = await getWebGPUTestDevice();
    expect(device, 'a real WebGPU device is required').toBeTruthy();
    if (!device) throw new Error('WebGPU device unavailable');
    const positions = makeVector(
      device,
      'float32x2',
      kind === 'point'
        ? [
            [-12, 0],
            [12, 0]
          ]
        : [
            [-12, -6],
            [12, -6]
          ]
    );
    const targets = makeVector(device, 'float32x2', [
      [-12, 6],
      [12, 6]
    ]);
    const selectionMask = makeVector(device, 'uint32', [[7], [0]]);
    const borrowedBuffers = [...positions.data, ...targets.data, ...selectionMask.data].map(
      chunk => chunk.buffer as Buffer
    );
    const readSpies = borrowedBuffers.map(buffer => vi.spyOn(buffer, 'readAsync'));
    const props = {
      id: `selected-${kind}`,
      coordinateSystem: 'cartesian',
      selectionMask,
      pickable: true
    };
    const layer =
      kind === 'point'
        ? new GPUScatterplotLayer({
            ...props,
            getPosition: positions,
            getRadius: 5,
            getFillColor: [255, 0, 0, 255]
          })
        : kind === 'line'
          ? new GPULineLayer({
              ...props,
              getSourcePosition: positions,
              getTargetPosition: targets,
              getWidth: 8,
              getColor: [255, 0, 0, 255]
            })
          : new GPUArcLayer({
              ...props,
              getSourcePosition: positions,
              getTargetPosition: targets,
              getWidth: 8,
              getHeight: 0,
              getSourceColor: [255, 0, 0, 255]
            });
    const parent = document.createElement('div');
    document.body.append(parent);
    const colorTexture = device.createTexture({
      width: VIEWPORT_SIZE,
      height: VIEWPORT_SIZE,
      format: 'rgba8unorm',
      usage: Texture.RENDER | Texture.COPY_SRC
    });
    const framebuffer = device.createFramebuffer({
      width: VIEWPORT_SIZE,
      height: VIEWPORT_SIZE,
      colorAttachments: [colorTexture],
      depthStencilAttachment: 'depth24plus'
    });
    let deck: Deck<OrthographicView> | null = null;
    let deckError: Error | null = null;
    let restoreShaderAssembler = () => {};
    let renderedFrames = 0;
    try {
      deck = new Deck({
        device,
        parent,
        width: VIEWPORT_SIZE,
        height: VIEWPORT_SIZE,
        useDevicePixels: false,
        _framebuffer: framebuffer,
        views: new OrthographicView({id: 'main'}),
        initialViewState: {target: [0, 0], zoom: 0},
        layers: [layer],
        onError: error => {
          deckError = error;
        },
        onAfterRender: () => {
          renderedFrames++;
        }
      });
      await waitUntil(
        () =>
          Boolean(
            deck?.isInitialized &&
              layer.state &&
              layer.getModels()[0]?.pipeline.linkStatus === 'success'
          ),
        () => deckError
      );
      const model = layer.getModels()[0];
      for (const selectedIndex of [0, 1, -1]) {
        if (selectedIndex === 1) {
          (selectionMask.data[0].buffer as Buffer).write(new Uint32Array([0]));
          (selectionMask.data[1].buffer as Buffer).write(new Uint32Array([99]));
        }
        if (selectedIndex === -1) {
          (selectionMask.data[1].buffer as Buffer).write(new Uint32Array([0]));
        }
        const previousFrames = renderedFrames;
        deck.redraw('resident mask changed');
        await waitUntil(
          () => renderedFrames > previousFrames,
          () => deckError
        );
        const pixels = await readPixels(device, colorTexture);
        for (const [rowIndex, horizontal] of [20, 44].entries()) {
          const offset = (32 * VIEWPORT_SIZE + horizontal) * 4;
          expect(pixels[offset], `row ${rowIndex} red channel`).toBe(
            rowIndex === selectedIndex ? 255 : 0
          );
          const picked = await deck.pickObjectAsync({x: horizontal, y: 32});
          if (rowIndex === selectedIndex) {
            expect(picked?.index).toBe(rowIndex);
            expect(picked).toHaveProperty('gpuVector', {
              rowIndex,
              batchIndex: rowIndex,
              batchRowIndex: 0
            });
            layer.disablePickingIndex(rowIndex);
            expect(await deck.pickObjectAsync({x: horizontal, y: 32})).toBeNull();
            layer.restorePickingColors();
          } else {
            expect(picked).toBeNull();
          }
        }
        expect(layer.getModels()[0], 'mask changes reuse the model').toBe(model);
      }
      const unmaskedLayer = layer.clone({selectionMask: undefined});
      deck.setProps({layers: [unmaskedLayer]});
      await waitUntil(
        () =>
          Boolean(
            unmaskedLayer.state && unmaskedLayer.getModels()[0]?.pipeline.linkStatus === 'success'
          ),
        () => deckError
      );
      const previousFrames = renderedFrames;
      deck.redraw('selection removed');
      await waitUntil(
        () => renderedFrames > previousFrames,
        () => deckError
      );
      const unmaskedPixels = await readPixels(device, colorTexture);
      for (const [rowIndex, horizontal] of [20, 44].entries()) {
        expect(unmaskedPixels[(32 * VIEWPORT_SIZE + horizontal) * 4]).toBe(255);
        expect((await deck.pickObjectAsync({x: horizontal, y: 32}))?.index).toBe(rowIndex);
      }
      if (kind === 'point') {
        const wrappedLayer = new WrappedHighlightScatterplotLayer({
          id: 'wrapped-highlight',
          coordinateSystem: 'cartesian',
          getPosition: positions,
          getRadius: 5,
          getFillColor: [0, 0, 255, 255],
          highlightColor: [255, 0, 0, 255],
          highlightedPrimitiveRange: [0, 0],
          pickable: false
        });
        deck.setProps({layers: [wrappedLayer]});
        await waitUntil(
          () =>
            Boolean(
              wrappedLayer.state && wrappedLayer.getModels()[0]?.pipeline.linkStatus === 'success'
            ),
          () => deckError
        );
        const beforeHighlight = renderedFrames;
        deck.redraw('wrapped row highlight');
        await waitUntil(
          () => renderedFrames > beforeHighlight,
          () => deckError
        );
        const highlightedPixels = await readPixels(device, colorTexture);
        const wrappedOffset = (32 * VIEWPORT_SIZE + 20) * 4;
        const nextRowOffset = (32 * VIEWPORT_SIZE + 44) * 4;
        expect(Array.from(highlightedPixels.slice(wrappedOffset, wrappedOffset + 4))).toEqual([
          255, 0, 0, 255
        ]);
        expect(Array.from(highlightedPixels.slice(nextRowOffset, nextRowOffset + 4))).toEqual([
          0, 0, 255, 255
        ]);
      }
      for (const spy of readSpies) expect(spy).not.toHaveBeenCalled();
      deck.finalize();
      deck = null;
      for (const buffer of borrowedBuffers) expect(buffer.destroyed).toBe(false);
    } finally {
      deck?.finalize();
      restoreShaderAssembler();
      readSpies.forEach(spy => spy.mockRestore());
      framebuffer.destroy();
      colorTexture.destroy();
      borrowedBuffers.forEach(buffer => buffer.destroy());
      parent.remove();
    }
  }, 30_000);
}

test('picking through overlapping line chunks exposes the rear row after ten exclusions', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU device unavailable');
  const sourcePositions = makeVector(
    device,
    'float32x2',
    Array.from({length: 11}, () => [-12, 0])
  );
  const targetPositions = makeVector(
    device,
    'float32x2',
    Array.from({length: 11}, () => [12, 0])
  );
  const layer = new GPULineLayer({
    id: 'overlapping-lines',
    coordinateSystem: 'cartesian',
    getSourcePosition: sourcePositions,
    getTargetPosition: targetPositions,
    getWidth: 8,
    pickable: true,
    parameters: {depthCompare: 'less-equal'}
  });
  const parent = document.createElement('div');
  document.body.append(parent);
  let deck: Deck<OrthographicView> | undefined;
  let deckError: Error | null = null;
  try {
    deck = new Deck({
      device,
      parent,
      width: VIEWPORT_SIZE,
      height: VIEWPORT_SIZE,
      useDevicePixels: false,
      views: new OrthographicView({id: 'main'}),
      initialViewState: {target: [0, 0], zoom: 0},
      layers: [layer],
      onError: error => {
        deckError = error;
      }
    });
    await waitUntil(
      () =>
        Boolean(
          deck?.isInitialized &&
            layer.state &&
            layer.getModels()[0]?.pipeline.linkStatus === 'success'
        ),
      () => deckError
    );
    const pick = () => deck!.pickObjectAsync({x: VIEWPORT_SIZE / 2, y: VIEWPORT_SIZE / 2});
    // Equal-depth fragments use less-equal, so later chunks cover earlier chunks.
    for (let rowIndex = 10; rowIndex >= 0; rowIndex--) {
      expect(await pick()).toHaveProperty('gpuVector', {
        rowIndex,
        batchIndex: rowIndex,
        batchRowIndex: 0
      });
      if (rowIndex > 0) layer.disablePickingIndex(rowIndex);
    }
    layer.restorePickingColors();
    expect((await pick())?.index).toBe(10);
  } finally {
    deck?.finalize();
    for (const chunk of [...sourcePositions.data, ...targetPositions.data]) chunk.buffer.destroy();
    parent.remove();
  }
}, 30_000);

test.each([
  'arrow',
  'circles',
  'straight',
  'curved',
  'animated-straight'
] as const)('GPU %s picking discards the top object after Deck excludes it', async kind => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU device unavailable');
  const endpoints =
    kind === 'arrow'
      ? ([-18, 18] as const).map(horizontal =>
          makeVector(device, 'float32x2', [
            [horizontal, 0],
            [horizontal, 0]
          ])
        )
      : [];
  const common = {
    id: `overlapping-${kind}`,
    coordinateSystem: 'cartesian',
    pickable: true,
    parameters: {depthCompare: 'always' as const, depthWriteEnabled: false}
  };
  const getColor = {value: Uint8Array.of(255, 0, 0, 255, 255, 0, 0, 255), size: 4};
  const layer =
    kind === 'arrow'
      ? new GPUArrowHeadLayer({
          ...common,
          getSourcePosition: endpoints[0],
          getTargetPosition: endpoints[1],
          shape: 'triangle',
          sizePixels: 12
        })
      : kind === 'circles'
        ? new GPUFlowCirclesLayer({
            ...common,
            data: {
              length: 2,
              attributes: {
                getPosition: {value: Float32Array.of(0, 0, 0, 0), size: 2},
                getColor,
                getInRadius: {value: Float32Array.of(8, 8), size: 1},
                getOutRadius: {value: Float32Array.of(8, 8), size: 1}
              }
            }
          })
        : new GPUFlowLinesLayer({
            ...common,
            mode: kind,
            animationTailLength: 1,
            data: {
              length: 2,
              attributes: {
                getSourcePosition: {value: Float32Array.of(-18, 0, -18, 0), size: 2},
                getTargetPosition: {value: Float32Array.of(18, 0, 18, 0), size: 2},
                getThickness: {value: Float32Array.of(0.5, 0.5), size: 1},
                getColor,
                getEndpointOffsets: {value: new Float32Array(4), size: 2},
                getStaggering: {value: Float32Array.of(0.5, 0.5), size: 1}
              }
            }
          });
  const parent = document.createElement('div');
  document.body.append(parent);
  let deck: Deck<OrthographicView> | undefined;
  let deckError: Error | null = null;
  try {
    deck = new Deck({
      device,
      parent,
      width: VIEWPORT_SIZE,
      height: VIEWPORT_SIZE,
      useDevicePixels: false,
      views: new OrthographicView({id: 'main'}),
      initialViewState: {target: [0, 0], zoom: 0},
      layers: [layer],
      onError: error => {
        deckError = error;
      }
    });
    await waitUntil(
      () =>
        Boolean(
          deck?.isInitialized &&
            layer.state &&
            layer.getModels()[0]?.pipeline.linkStatus === 'success'
        ),
      () => deckError
    );
    const pick = () => deck!.pickObjectsAsync({x: 10, y: 18, width: 44, height: 28});
    expect((await pick()).map(info => info.index)).toEqual([1]);
    layer.disablePickingIndex(1);
    expect((await pick()).map(info => info.index)).toEqual([0]);
  } finally {
    deck?.finalize();
    for (const vector of endpoints) {
      for (const chunk of vector.data) chunk.buffer.destroy();
    }
    parent.remove();
  }
}, 30_000);

function makeVector<Format extends 'float32x2' | 'uint32'>(
  device: Device,
  format: Format,
  rows: number[][]
): GPUVector<Format> {
  return new GPUVector({
    type: 'data',
    name: 'test-selection',
    format,
    ownsData: false,
    data: rows.map(
      row =>
        new GPUData({
          format,
          length: 1,
          ownsBuffer: false,
          buffer: device.createBuffer({
            data: format === 'uint32' ? new Uint32Array(row) : new Float32Array(row),
            usage: Buffer.VERTEX | Buffer.STORAGE | Buffer.COPY_DST
          })
        })
    )
  });
}

async function waitUntil(predicate: () => boolean, getError: () => Error | null): Promise<void> {
  const deadline = performance.now() + 10_000;
  while (!predicate() && performance.now() < deadline) {
    const error = getError();
    if (error) throw error;
    await new Promise(resolve => requestAnimationFrame(resolve));
  }
  if (getError()) throw getError();
  expect(predicate(), 'Deck completed the requested render').toBe(true);
}

async function readPixels(device: Device, texture: Texture): Promise<Uint8Array> {
  const layout = texture.computeMemoryLayout({width: VIEWPORT_SIZE, height: VIEWPORT_SIZE});
  const buffer = device.createBuffer({
    byteLength: layout.byteLength,
    usage: Buffer.COPY_DST | Buffer.MAP_READ
  });
  try {
    texture.readBuffer({width: VIEWPORT_SIZE, height: VIEWPORT_SIZE}, buffer);
    const bytes = await buffer.readAsync();
    const pixels = new Uint8Array(VIEWPORT_SIZE * VIEWPORT_SIZE * 4);
    for (let row = 0; row < VIEWPORT_SIZE; row++)
      pixels.set(
        bytes.subarray(row * layout.bytesPerRow, row * layout.bytesPerRow + VIEWPORT_SIZE * 4),
        row * VIEWPORT_SIZE * 4
      );
    return pixels;
  } finally {
    buffer.destroy();
  }
}
