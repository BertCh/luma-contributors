// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test, vi} from 'vitest';
import {createMapScene} from '../../../../website/src/components/meta/scenes/map-scene';
import {extractPlacedRaster} from '../../../../website/src/lens/raster-map-placement';
import {makeRasterCapture, RASTER_PLACEMENT_FIXTURES} from './raster-map-placement-fixtures';

const PIXELS_PER_CELL = 21;
// Captured values are 12, 24, 36, 48. They give the dark surface and the palette at 1/3, 2/3, 1.
const EXPECTED_PIXELS = [
  [13, 18, 27, 255],
  [88, 36, 129, 255],
  [223, 93, 102, 255],
  [252, 230, 140, 255]
];

test.each(RASTER_PLACEMENT_FIXTURES)('$name draws its centre values in WebGPU', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const placed = extractPlacedRaster([makeRasterCapture(fixture.geometry)], []);
  if (!placed) throw new Error('Expected a placed raster');
  const {capture, frame, bytes, width, height, minimum, maximum} = placed;
  expect(Array.from(bytes)).toEqual(fixture.bytes);
  const [previewWidth, previewHeight] = fixture.previewShape ?? [2, 2];
  const renderWidth = previewWidth * PIXELS_PER_CELL;
  const renderHeight = previewHeight * PIXELS_PER_CELL;
  const texture = device.createTexture({
    width: renderWidth,
    height: renderHeight,
    format: 'rgba8unorm',
    usage: Texture.RENDER | Texture.COPY_SRC
  });
  const framebuffer = device.createFramebuffer({
    width: renderWidth,
    height: renderHeight,
    colorAttachments: [texture]
  });
  const size = {width: renderWidth, height: renderHeight};
  const {byteLength, bytesPerRow} = texture.computeMemoryLayout(size);
  const readback = device.createBuffer({byteLength, usage: Buffer.COPY_DST | Buffer.MAP_READ});
  const beginRenderPass = device.beginRenderPass.bind(device);
  const redirect = vi
    .spyOn(device, 'beginRenderPass')
    .mockImplementation(props => beginRenderPass({...props, framebuffer}));
  try {
    const createScene = createMapScene({
      title: capture.name,
      aspectRatio: frame.width / frame.height,
      raster: {
        name: capture.name,
        width,
        height,
        min: minimum,
        max: maximum,
        grid: btoa(String.fromCharCode(...bytes)),
        png: ''
      },
      layers: []
    });
    const canvas = document.createElement('canvas');
    canvas.width = renderWidth;
    canvas.height = renderHeight;
    const scene = await createScene({
      device,
      canvas,
      ...size,
      theme: 'dark',
      reducedMotion: true,
      seed: 1,
      parameters: {}
    });
    try {
      scene.render(0);
      texture.readBuffer(size, readback);
      const pixels = await readback.readAsync();
      EXPECTED_PIXELS.forEach((channels, index) => {
        const [x, y] = frame.project(fixture.centres[index * 2], fixture.centres[index * 2 + 1]);
        expect(x).toBeCloseTo(fixture.positions[index * 2], 12);
        expect(y).toBeCloseTo(fixture.positions[index * 2 + 1], 12);
        // Sample the centre of the display texel containing the known world centre. This isolates
        // placement from the live renderer's interpolation of adjacent preview texels.
        const centreOffset = Math.floor(PIXELS_PER_CELL / 2);
        const displayColumn = Math.floor(fixture.positions[index * 2] * previewWidth);
        const displayRow = Math.floor(fixture.positions[index * 2 + 1] * previewHeight);
        const pixelX = displayColumn * PIXELS_PER_CELL + centreOffset;
        const pixelY = displayRow * PIXELS_PER_CELL + centreOffset;
        const offset = pixelY * bytesPerRow + pixelX * 4;
        channels.forEach((channel, component) => {
          expect(Math.abs(pixels[offset + component] - channel)).toBeLessThanOrEqual(1);
        });
      });
    } finally {
      scene.destroy();
    }
  } finally {
    redirect.mockRestore();
    readback.destroy();
    framebuffer.destroy();
    texture.destroy();
  }
});
