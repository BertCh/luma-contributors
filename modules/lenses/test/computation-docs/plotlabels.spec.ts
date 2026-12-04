// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUResourceCounts,
  requireTestDevice,
  validateNoGPUResourceLeaks
} from '@luma-contributors/analysis/testing';
import {Buffer, Texture, type Device, type Framebuffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {page} from 'vitest/browser';
import '../../../../website/src/styles/base.css';
import '../../../../website/src/styles/tokens.css';
import '../../../../website/src/components/catalog/catalog.css';
import '../../../../website/src/components/meta/meta.css';
import '../../../../website/src/components/meta/pages/building-blocks/building-blocks.css';
import '../../../../website/src/components/meta/pages/data-on-the-gpu/data-on-the-gpu.css';
import '../../../../website/src/components/meta/pages/iteration/iteration.css';
import {GridIndexFigure} from '../../../../website/src/components/meta/pages/building-blocks/grid-index-figure';
import {RadixFigure} from '../../../../website/src/components/meta/pages/building-blocks/radix-figure';
import {createStorageBuffer, getDemoTheme} from '../../../../website/src/gpu/demos/kit';
import {GpuCanvas} from '../../../../website/src/gpu/gpu-canvas';
import {ChartLayer} from '../../../../website/src/gpu/runs/layers';
import {getPixelOfWorld} from '../../../../website/src/gpu/runs/pointer-overlay';
import {getRunHintPlacement} from '../../../../website/src/gpu/runs/text/display';
import {loadFontPixels} from '../../../../website/src/gpu/runs/text/font';
import {createChartAxes, mergeText} from '../../../../website/src/gpu/runs/text/labels';
import {RunSnapshot} from '../../../../website/src/gpu/runs/text/run-snapshot';
import {getTextPalette, TextLayer} from '../../../../website/src/gpu/runs/text/text-layer';
import {
  getTextScale,
  INSTANCE_FLOATS,
  layoutText,
  type RunLabel
} from '../../../../website/src/gpu/runs/text/text-layout';
import kernelDensity from '../../../../website/src/lens/generated/gpu-spatial-analysis.kernel-density.json';
import type {LensViewModel} from '../../../../website/src/lens/types';
import {
  GREEN_WINDOW,
  LINEAR_MID_TICK_COLUMN,
  LOG_RANGE,
  LOG_RECTANGLE,
  LOG_X_POSITIONS,
  PICTURE_HEIGHT,
  PICTURE_WIDTH,
  RED_WINDOW,
  TICK_INK_ROW
} from './plotlabels-reference';

const BYTES_PER_ROW = PICTURE_WIDTH * 4;
const PICTURE_VIEW = {
  width: PICTURE_WIDTH,
  height: PICTURE_HEIGHT,
  worldWidth: PICTURE_WIDTH,
  worldHeight: PICTURE_HEIGHT
};
const THEME = {...getDemoTheme('dark'), background: [0, 0, 0, 1] as const, ink: [1, 1, 1] as const};

type Resource = {destroy(): void};
async function readPlotPixels(
  device: Device,
  draw: (framebuffer: Framebuffer, own: <Owned extends Resource>(resource: Owned) => Owned) => void
): Promise<Uint8Array> {
  const resources: Resource[] = [];
  const own = <Owned extends Resource>(resource: Owned) => {
    resources.push(resource);
    return resource;
  };
  try {
    const color = own(
      device.createTexture({
        width: PICTURE_WIDTH,
        height: PICTURE_HEIGHT,
        format: 'rgba8unorm',
        usage: Texture.RENDER | Texture.COPY_SRC
      })
    );
    const framebuffer = own(
      device.createFramebuffer({
        width: PICTURE_WIDTH,
        height: PICTURE_HEIGHT,
        colorAttachments: [color],
        depthStencilAttachment: null
      })
    );
    const readback = own(
      device.createBuffer({
        byteLength: PICTURE_HEIGHT * BYTES_PER_ROW,
        usage: Buffer.COPY_DST | Buffer.MAP_READ
      })
    );
    draw(framebuffer, own);
    device.commandEncoder.copyTextureToBuffer({
      sourceTexture: color,
      destinationBuffer: readback,
      width: PICTURE_WIDTH,
      height: PICTURE_HEIGHT,
      bytesPerRow: BYTES_PER_ROW
    });
    device.submit();
    return await readback.readAsync();
  } finally {
    for (const resource of resources.reverse()) resource.destroy();
  }
}

test('WebGPU text draws distinct coloured glyphs and marks the analytic logarithmic tick', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await loadFontPixels();
  const pixels = await readPlotPixels(device, (framebuffer, own) => {
    const layer = own(new TextLayer(device));
    const axes = createChartAxes({
      rectangle: LOG_RECTANGLE,
      x: {range: LOG_RANGE, scale: 'log2', ticks: [1, 2, 8, 64]}
    });
    layer.setText(
      mergeText(axes, {
        labels: [
          {text: 'A ²', at: [32, 100], anchor: 'left', glyphColors: [[1, 0, 0], null, [0, 1, 0]]}
        ]
      }),
      {displayWidth: 128}
    );
    layer.update(PICTURE_VIEW, THEME);
    const renderPass = device.beginRenderPass({framebuffer, clearColor: [0, 0, 0, 1]});
    try {
      layer.draw(renderPass);
    } finally {
      renderPass.end();
    }
  });
  const countInk = ([left, top, right, bottom]: readonly number[], channel: 0 | 1) => {
    let count = 0;
    for (let row = top; row < bottom; row++) {
      for (let column = left; column < right; column++) {
        const offset = row * BYTES_PER_ROW + column * 4;
        const signal = pixels[offset + channel];
        if (signal > 72 && pixels[offset + (1 - channel)] < 24) count++;
      }
    }
    return count;
  };
  expect(countInk(RED_WINDOW, 0)).toBeGreaterThan(10);
  expect(countInk(GREEN_WINDOW, 1)).toBeGreaterThan(5);
  expect(countInk(RED_WINDOW, 1)).toBe(0);
  expect(countInk(GREEN_WINDOW, 0)).toBe(0);
  for (const position of LOG_X_POSITIONS) {
    expect(pixels[TICK_INK_ROW * BYTES_PER_ROW + position * 4]).toBeGreaterThan(100);
  }
  expect(pixels[TICK_INK_ROW * BYTES_PER_ROW + LINEAR_MID_TICK_COLUMN * 4]).toBe(0);
});

test('a narrowly separated float32 log endpoint and its tick land at the same edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await loadFontPixels();
  const range = [10, 10.00001] as const;
  const pixels = await readPlotPixels(device, (framebuffer, own) => {
    const text = own(new TextLayer(device));
    text.setText(
      createChartAxes({rectangle: LOG_RECTANGLE, x: {range, scale: 'log10', ticks: range}}),
      {displayWidth: 128}
    );
    text.update(PICTURE_VIEW, THEME);
    const values = own(createStorageBuffer(device, Float32Array.of(0.5)));
    const positions = own(createStorageBuffer(device, Float32Array.of(Math.log10(range[1]))));
    const chart = own(new ChartLayer(device, 'scatter', values, positions, 1, 'float32'));
    chart.setPlot(LOG_RECTANGLE, [Math.log10(range[0]), Math.log10(range[1])]);
    chart.update(PICTURE_VIEW, THEME, {mode: -1, range: [0, 1], radius: 4, solid: [1, 0, 1, 1]});
    const renderPass = device.beginRenderPass({framebuffer, clearColor: [0, 0, 0, 1]});
    try {
      chart.draw(renderPass);
      text.draw(renderPass);
    } finally {
      renderPass.end();
    }
  });
  // Upper x endpoint at 224 and plot midpoint at y = 128 − (32 + 80) / 2 = 72.
  const upperMarker = 72 * BYTES_PER_ROW + 224 * 4;
  expect(pixels[upperMarker]).toBeGreaterThan(200);
  expect(pixels[upperMarker + 1]).toBe(0);
  expect(pixels[upperMarker + 2]).toBeGreaterThan(200);
  expect(pixels[72 * BYTES_PER_ROW + 32 * 4]).toBe(0);
  expect(pixels[TICK_INK_ROW * BYTES_PER_ROW + 224 * 4]).toBeGreaterThan(100);
});

test('the pixel fixture releases its allocations if layer setup throws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const before = getGPUResourceCounts();
  await expect(
    readPlotPixels(device, () => {
      throw new Error('injected layer setup failure');
    })
  ).rejects.toThrow('injected layer setup failure');
  validateNoGPUResourceLeaks('plot fixture after failed setup', before);
});

test('phone figures keep SVG labels around 12 CSS pixels and scroll wide diagrams internally', async () => {
  const {innerWidth, innerHeight} = window;
  const host = document.createElement('div');
  host.style.cssText = 'width:324px;max-width:100%;--font-code:monospace';
  // Mirror the sizing constraints from the figures, including legacy inline scroll minima.
  host.innerHTML = `
    <div class="building-blocks-compaction">
      <svg class="building-blocks-svg" viewBox="0 0 340 50">
        <text class="building-blocks-text" x="24" y="20">row</text>
      </svg>
    </div>
    <svg class="iteration-bars" viewBox="0 0 420 132">
      <text class="iteration-bars__tick" text-anchor="end" x="24" y="26">194</text>
    </svg>
    <div data-fixture="building-blocks"></div>
    <div class="meta-scroll">
      <svg class="dotg-map" viewBox="0 0 520 190" style="min-width:460px">
        <text class="dotg-vertex__label" x="12" y="20">0</text>
      </svg>
    </div>
    <div class="meta-scroll">
      <svg class="iteration-gate" viewBox="0 0 700 268" style="min-width:620px">
        <text class="iteration-gate__meta" x="60" y="32">workgroups</text>
      </svg>
    </div>`;
  const root = createRoot(host.querySelector('[data-fixture="building-blocks"]')!);
  try {
    await page.viewport(390, 844);
    document.body.append(host);
    root.render([
      createElement(GridIndexFigure, {key: 'grid', model: kernelDensity as LensViewModel}),
      createElement(RadixFigure, {key: 'radix', kernelIds: []})
    ]);
    await expect.poll(() => host.querySelectorAll('.building-blocks-svg--radix').length).toBe(1);
    expect(window.matchMedia('(max-width: 640px)').matches).toBe(true);
    const radix = host.querySelector('.building-blocks-svg--radix')!;
    const radixKey = radix.querySelector<SVGTextElement>('text:has(.building-blocks-text--digit)')!;
    const radixHistogram = [...radix.querySelectorAll('text')].find(
      label =>
        label.classList.contains('building-blocks-text--muted') && label.textContent === 'count'
    )!;
    const histogramCounts = [
      ...radix.querySelectorAll<SVGTextElement>('g.building-blocks-node-group > text')
    ].filter(label => label.getAttribute('y') === radixHistogram.getAttribute('y'));
    const labels = [
      ...host.querySelectorAll<SVGTextElement>(
        [
          '.building-blocks-compaction text',
          '.iteration-bars text',
          '.dotg-map text',
          '.iteration-gate text',
          '.building-blocks-svg--strips .building-blocks-text--tiny',
          '.building-blocks-svg--strips .building-blocks-text--small'
        ].join(', ')
      ),
      radixKey,
      radixHistogram,
      ...histogramCounts
    ];
    expect(radixKey.querySelectorAll('tspan').length).toBeGreaterThan(2);
    expect(radixHistogram.textContent).toBe('count');
    expect(histogramCounts).toHaveLength(8);
    expect(
      host.querySelectorAll('.building-blocks-svg--strips .building-blocks-text--tiny').length
    ).toBeGreaterThan(1);
    expect(
      host.querySelectorAll('.building-blocks-svg--strips .building-blocks-text--small').length
    ).toBeGreaterThan(1);
    for (const label of labels) {
      const scale = label.getScreenCTM()?.a;
      // The stylesheet sizes iteration-gate__meta (10.5px in a 700 unit viewBox) to exactly 12 CSS
      // pixels at its 800px phone width. Chromium snaps layout lengths to 1/64 px, so the screen
      // scale reads 799.98/700 and the product 11.9998. A 0.01 px allowance covers that snap and
      // still rejects any label that is genuinely smaller than 12 CSS pixels.
      expect(
        Number.parseFloat(getComputedStyle(label).fontSize) * (scale ?? 0)
      ).toBeGreaterThanOrEqual(12 - 0.01);
    }
    const frontierLabel = labels[1];
    expect(frontierLabel.getBoundingClientRect().left).toBeGreaterThanOrEqual(
      frontierLabel.ownerSVGElement!.getBoundingClientRect().left
    );
    expect(host.clientWidth).toBe(324);
    expect(host.scrollWidth).toBe(host.clientWidth);
    for (const scroller of host.querySelectorAll<HTMLElement>('.meta-scroll:has(> svg)')) {
      expect(scroller.scrollWidth).toBeGreaterThan(scroller.clientWidth);
      scroller.scrollLeft = 80;
      expect(scroller.scrollLeft).toBeGreaterThan(0);
    }
  } finally {
    root.unmount();
    host.remove();
    await page.viewport(innerWidth, innerHeight);
  }
});

test('the live probit run sends half-unit marginal effect labels to the text layer', async () => {
  const host = document.createElement('div');
  host.style.width = '265px';
  document.body.append(host);
  const root = createRoot(host);
  const setText = vi.spyOn(TextLayer.prototype, 'setText');
  try {
    root.render(
      createElement(GpuCanvas, {
        scene: () =>
          import('../../../../website/src/gpu/runs/entries/regression-weights/probit-regression'),
        label: 'Probit marginal effects',
        fallback: null,
        aspectRatio: 16 / 10
      })
    );
    await expect
      .poll(() => host.querySelector('.gpu-canvas')?.getAttribute('data-ready'), {timeout: 12000})
      .toBe('true');
    const marginalLabels = setText.mock.calls
      .map(([text]) => text.labels)
      .find(labels => labels?.some(label => label.text === 'Marginal effects'));
    expect(
      marginalLabels?.filter(label => label.group === 'y-ticks').map(label => label.text)
    ).toEqual(['−0.5', '0.0', '0.5']);
  } finally {
    root.unmount();
    host.remove();
    setText.mockRestore();
  }
}, 20000);

test('the catalog only advertises compact and hero posters that ship', async () => {
  // Public assets are copied by Vite. Enumerate them independently of the component's variant list.
  const publicAssets = new Set(
    Object.keys(import.meta.glob('../../../../website/public/runs/*.webp')).map(path =>
      path.slice(path.lastIndexOf('/') + 1)
    )
  );
  const entries = [
    'instrumental-variables-covariance',
    'inverse-problem-testing',
    'probit-regression',
    'seemingly-unrelated-regression',
    'study-window-preparation'
  ];
  const destinations = [
    {width: 111, hero: false, variant: 'compact'},
    {width: 265, hero: false, variant: 'compact'},
    {width: 887, hero: true, variant: 'hero'}
  ] as const;
  const cases = entries.flatMap(entryId =>
    destinations.map(destination => ({entryId, ...destination}))
  );
  const host = document.createElement('div');
  const root = createRoot(host);
  document.body.append(host);
  try {
    root.render(
      cases.map(({entryId, width, hero}) =>
        createElement(
          'div',
          {key: `${entryId}-${width}`, style: {position: 'relative', width, height: 100}},
          createElement(RunSnapshot, {entryId, hero})
        )
      )
    );
    await expect.poll(() => host.querySelectorAll('.run-snapshot').length).toBe(cases.length);
    const snapshots = host.querySelectorAll('.run-snapshot');
    cases.forEach(({entryId, width, variant}, index) => {
      const snapshot = snapshots[index];
      for (const theme of ['light', 'dark']) {
        const baseFilename = `${entryId}-${theme}.webp`;
        const variantFilename = `${entryId}-${theme}-${variant}.webp`;
        const image = snapshot.querySelector(`img.run-snapshot-${theme}`);
        if (publicAssets.has(baseFilename)) {
          expect(image?.getAttribute('src')).toContain(`/runs/${baseFilename}`);
        } else {
          expect(image, `missing public asset ${baseFilename}`).toBeNull();
        }
        const overlay = snapshot.querySelector<HTMLElement>(
          `.run-snapshot-variant.run-snapshot-${theme}`
        );
        if (publicAssets.has(variantFilename)) {
          expect(overlay?.style.getPropertyValue('--run-poster-variant')).toContain(
            `/runs/${variantFilename}`
          );
          const background = getComputedStyle(overlay!).backgroundImage;
          if (width === 265) expect(background).toBe('none');
          else expect(background).toContain(`/runs/${variantFilename}`);
        } else {
          expect(overlay, `missing public asset ${variantFilename}`).toBeNull();
        }
      }
    });
  } finally {
    root.unmount();
    host.remove();
  }
});

test('the live Taylor plot keeps its 0.01 x tick above the card hint at 111 px', async () => {
  const host = document.createElement('div');
  host.className = 'card';
  host.style.width = '111px';
  document.body.append(host);
  const root = createRoot(host);
  const tracked: {target?: {layer: TextLayer; tick: RunLabel}} = {};
  const setText = TextLayer.prototype.setText;
  const trackText = vi.spyOn(TextLayer.prototype, 'setText').mockImplementation(function (
    this: TextLayer,
    text,
    options
  ) {
    const tick = text.labels?.find(label => label.group === 'x-ticks' && label.text === '0.01');
    if (tick) tracked.target = {layer: this, tick};
    setText.call(this, text, options);
  });
  try {
    root.render(
      createElement(GpuCanvas, {
        scene: () =>
          import(
            '../../../../website/src/gpu/runs/entries/dataframe-pointcloud-records/inverse-problem-testing'
          ),
        label: 'Taylor gradient check',
        fallback: null,
        aspectRatio: 16 / 10,
        interactive: true,
        pointerSurface: 'card',
        hintPlacement: getRunHintPlacement('inverse-problem-testing')
      })
    );
    const settings = {timeout: 12000};
    await expect
      .poll(() => host.querySelector('.gpu-canvas')?.getAttribute('data-ready'), settings)
      .toBe('true');
    await expect
      .poll(() => host.querySelector('.gpu-canvas-hint')?.textContent, settings)
      .toContain('set sweep endpoints');
    const canvas = host.querySelector('canvas')!;
    const canvasBox = canvas.getBoundingClientRect();
    expect(canvasBox.width).toBeCloseTo(111, 0);
    expect(canvasBox.height).toBeCloseTo(69, 0);
    const hintBox = host.querySelector('.gpu-canvas-hint')!.getBoundingClientRect();
    const {layer, tick} = tracked.target!;
    const view = {
      width: canvas.width,
      height: canvas.height,
      worldWidth: canvas.width / canvas.height,
      worldHeight: 1
    };
    const isolated = layoutText(
      {labels: [tick]},
      {...view, toPixel: (x, y) => getPixelOfWorld(view, x, y)},
      getTextScale(canvas.width, canvas.width / (window.devicePixelRatio || 1)),
      getTextPalette(THEME)
    );
    const foreground = layer.getLayout()!;
    const firstGlyph = isolated.instances.subarray(0, 12);
    const isPlaced = Array.from({length: foreground.instanceCount}, (_, index) => index).some(
      index =>
        firstGlyph.every(
          (value, component) => value === foreground.instances[index * INSTANCE_FLOATS + component]
        )
    );
    expect(isolated.placed).toEqual(['0.01']);
    expect(isPlaced).toBe(true);
    const glyphLeft =
      canvasBox.left + ((firstGlyph[0] + firstGlyph[4]) * canvasBox.width) / canvas.width;
    const glyphBottom = Math.max(
      ...Array.from({length: isolated.instanceCount / 2}, (_, index) => {
        const offset = index * INSTANCE_FLOATS;
        return (
          isolated.instances[offset + 1] +
          isolated.instances[offset + 5] +
          isolated.instances[offset + 7]
        );
      })
    );
    expect(glyphLeft).toBeGreaterThan(hintBox.left);
    expect(glyphLeft).toBeLessThan(hintBox.right);
    expect(canvasBox.top + (glyphBottom * canvasBox.height) / canvas.height).toBeLessThan(
      hintBox.top
    );
  } finally {
    root.unmount();
    host.remove();
    trackText.mockRestore();
  }
}, 20000);
