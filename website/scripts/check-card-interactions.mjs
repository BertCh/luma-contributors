// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Run against a built site or dev server: node scripts/check-card-interactions.mjs [base URL]
// Checks one catalog card per pointer gesture (hover, keyboard, navigation), the no-GPU and touch
// paths on the first entry, and both themes' posters on selected cards and function pages.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {chromium} from 'playwright';

const base = process.argv[2] ?? 'http://localhost:3000';
// One entry per gesture kind, plus a flagship demo.
const ENTRIES = [
  'raster-arithmetic',
  'viewshed', // place
  'slope-aspect-hillshade', // aim
  'buffer-surface', // reach
  'raster-conditional', // level
  'rectangle-clip', // window
  'fill-nodata', // swipe
  'neighbor-search', // probe
  'polygon-overlay', // drag
  'trajectory-playhead', // time
  'relief-blend', // pad
  'kernel-density' // flagship demo
];
const FALLBACK_POSTER_ENTRIES = [
  'signed-distance-field',
  'raster-travel-time',
  'raster-diffusion',
  'raster-cellular-automaton',
  'terrain-surface-runoff',
  'raster-fire-spread',
  'volume-isosurface',
  'poisson-disk-sample',
  'reaction-diffusion',
  'physarum-network',
  'terrain-hydraulic-erosion',
  'vector-field-topology',
  'tensor-field-eigen',
  'point-label-placement',
  'flow-cartogram',
  'terrain-noise-propagation',
  'scalar-field-persistence',
  'label-surface-nets',
  'splat-collision-query',
  'residence-time',
  'lagrangian-vortex-boundaries',
  'capacity-constrained-allocation',
  'feature-displacement',
  'acoustic-wave',
  'winding-number',
  'terrain-adaptive-mesh',
  'splat-view-color',
  'dense-network',
  'tessera-nano-encoder',
  'representation-error',
  'monocular-depth',
  'image-segment-anything',
  'image-feature-match',
  'counter-random-stream',
  'image-geometry-estimate',
  'image-dense-features',
  'raster-inundation-record',
  'raster-tracer-transport',
  'terrain-stream-power-erosion',
  'finite-size-lyapunov-exponent',
  'ensemble-reliability',
  'label-conflict-graph',
  'cartogram-quality-report',
  'view-factor-radiosity',
  'lidar-noise',
  'image-sky-segmentation'
];
const getUrl = entry => new URL(`/explore?q=${entry}`, base).href;
const getCardSelector = entry => `.entry-card:has(a[href="/fn/${entry}"])`;
const browser = await chromium.launch({
  args: [
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    ...(process.platform === 'darwin' ? ['--use-angle=metal'] : [])
  ]
});

async function openCard(page, entry, theme) {
  await page.goto(getUrl(entry));
  if (theme) await page.locator(`html[data-theme="${theme}"]`).waitFor({state: 'attached'});
  const card = page.locator(getCardSelector(entry)).first();
  // Center the card: at the top of the viewport the sticky filter bar would cover it.
  // Instant, so the card's position is final before it is measured.
  await card.evaluate(element => element.scrollIntoView({block: 'center', behavior: 'instant'}));
  await card.locator('.run-snapshot img:visible').evaluate(image => image.decode());
  assert.equal(await card.locator('canvas').count(), 0, 'Idle cards must have only a poster.');
  return card;
}

async function verifyPoster(container, entry, theme) {
  const poster = await container.locator('.run-snapshot img:visible').evaluate(async image => {
    await image.decode();
    return {url: image.currentSrc, width: image.naturalWidth, height: image.naturalHeight};
  });
  assert.ok(poster.url.endsWith(`/runs/${entry}-${theme}.webp`), poster.url);
  assert.deepEqual([poster.width, poster.height], [640, 360], poster.url);
}

/** The element's box once the page has stopped moving it (filtering and scrolling settle late). */
async function getStableBox(page, locator) {
  let previous = await locator.boundingBox();
  for (let attempt = 0; attempt < 20; attempt++) {
    await page.waitForTimeout(150);
    const next = await locator.boundingBox();
    if (next.x === previous.x && next.y === previous.y) return next;
    previous = next;
  }
  return previous;
}

/** Screenshots until the canvas differs from `before`; false when it never does. */
async function waitForChange(canvas, before) {
  for (let attempt = 0; attempt < 30; attempt++) {
    if (!(await canvas.screenshot()).equals(before)) return true;
  }
  return false;
}

async function verifyLiveCard(page, entry) {
  const card = await openCard(page, entry);
  const link = card.locator('a');
  const media = card.locator('.card__media');
  const ready = card.locator('.gpu-canvas[data-ready=true]');
  const canvas = ready.locator('canvas');
  const hint = ready.locator('.gpu-canvas-hint');
  const bounds = await getStableBox(page, media);
  await page.mouse.move(bounds.x + bounds.width * 0.24, bounds.y + bounds.height / 2);
  await canvas.waitFor();
  // Compare the settled canvas itself, after its initial fade from the poster.
  await canvas.evaluate(async element => {
    await Promise.all(element.parentElement.getAnimations().map(animation => animation.finished));
  });
  assert.ok((await hint.textContent()).length > 0, `${entry}: the chip should name the gesture.`);
  // Move again after startup so the result tests the stretched link's pointer surface.
  await page.mouse.move(bounds.x + bounds.width * 0.21, bounds.y + bounds.height / 2);
  await page.waitForTimeout(250);
  const first = await canvas.screenshot();
  await page.mouse.move(bounds.x + bounds.width * 0.78, bounds.y + bounds.height * 0.32);
  assert.ok(
    await waitForChange(canvas, first),
    `${entry}: moving over the card should change the rendered pixels.`
  );
  await page.mouse.move(0, 0);
  await canvas.waitFor({state: 'detached'});

  await page.keyboard.press('Tab');
  await link.focus();
  await canvas.waitFor();
  await canvas.evaluate(async element => {
    await Promise.all(element.parentElement.getAnimations().map(animation => animation.finished));
  });
  const focused = await canvas.screenshot();
  for (let press = 0; press < 3; press++) await page.keyboard.press('ArrowRight');
  await page.keyboard.press('ArrowUp');
  assert.ok(
    await waitForChange(canvas, focused),
    `${entry}: arrow keys should change the rendered pixels.`
  );
  await page.keyboard.press('Enter');
  await page.waitForURL('**/fn/' + entry);
}

async function verifyEnsembleSpread(page) {
  const entry = 'ensemble-reliability';
  const layers = readFileSync(new URL('../src/gpu/runs/layers.ts', import.meta.url), 'utf8');
  const scatter = layers.slice(layers.indexOf('const getScatterShader'));
  assert.match(
    scatter,
    /if \(\(bitcast<u32>\(sampleX\) & 0x7f800000u\) == 0x7f800000u \|\|\s*\(bitcast<u32>\(sampleY\) & 0x7f800000u\) == 0x7f800000u\)[\s\S]*?return output;\s*}\s*var spanX/
  );
  await page.goto(getUrl(entry));
  const card = page.locator(getCardSelector(entry)).first();
  await page.keyboard.press('Tab');
  await card.locator('a').focus();
  const canvas = card.locator('.gpu-canvas[data-ready=true] canvas');
  await canvas.evaluate(async element => {
    await Promise.all(element.parentElement.getAnimations().map(animation => animation.finished));
  });
  const screenshot = await canvas.screenshot();
  const result = await page.evaluate(async png => {
    const image = new Image();
    image.src = `data:image/png;base64,${png}`;
    await image.decode();
    const bitmap = document.createElement('canvas');
    bitmap.width = image.naturalWidth;
    bitmap.height = image.naturalHeight;
    const {width, height} = bitmap;
    const context = bitmap.getContext('2d');
    context.drawImage(image, 0, 0);
    const {data} = context.getImageData(0, 0, width, height);
    const interiors = new Set();
    for (let row = 0; row < height; row++) {
      for (let column = Math.floor(width * 0.59); column < width; column++) {
        const pixel = row * width + column;
        const offset = 4 * pixel;
        // Solid interiors use the dark theme's second category color.
        if (Math.abs(data[offset] - 255) <= 4 && Math.abs(data[offset + 1] - 180) <= 4 &&
          Math.abs(data[offset + 2] - 84) <= 4) interiors.add(pixel);
      }
    }
    const originHasMarker = [...interiors].some(pixel =>
      Math.abs(pixel % width - 0.61 * width) <= 2 &&
      Math.abs(Math.floor(pixel / width) - 0.74 * height) <= 2
    );
    let markerCount = 0;
    for (const pixel of interiors) {
      markerCount++;
      interiors.delete(pixel);
      const connected = [pixel];
      for (const current of connected) {
        for (const neighbor of [current - 1, current + 1, current - width, current + width]) {
          if (interiors.delete(neighbor)) connected.push(neighbor);
        }
      }
    }
    return {markerCount, originHasMarker};
  }, screenshot.toString('base64'));
  assert.deepEqual(result, {markerCount: 5, originHasMarker: false});
}

try {
  const ensemble = await browser.newPage({
    colorScheme: 'dark',
    reducedMotion: 'reduce',
    deviceScaleFactor: 2
  });
  try {
    await verifyEnsembleSpread(ensemble);
  } finally {
    await ensemble.close();
  }
  for (const [index, entry] of ENTRIES.entries()) {
    // The first entry runs in both themes with reduced motion; the rest in dark with motion.
    const variants =
      index === 0
        ? [
            {colorScheme: 'dark', reducedMotion: 'reduce'},
            {colorScheme: 'light', reducedMotion: 'reduce'}
          ]
        : [{colorScheme: 'dark'}];
    for (const variant of variants) {
      const page = await browser.newPage(variant);
      try {
        await verifyLiveCard(page, entry);
        console.log(`ok ${entry} ${variant.colorScheme}${variant.reducedMotion ? ' reduced motion' : ''}`);
      } finally {
        await page.close();
      }
    }
  }

  const unsupported = await browser.newPage();
  await unsupported.addInitScript(() => {
    Object.defineProperty(navigator, 'gpu', {value: undefined});
    window.failedContextAttempts = 0;
    const getContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, ...options) {
      if (/^(webgl|experimental-webgl)/.test(type)) {
        window.failedContextAttempts++;
        return null;
      }
      return getContext.call(this, type, ...options);
    };
  });
  const fallback = await openCard(unsupported, ENTRIES[0]);
  await fallback.hover();
  await fallback.locator('.gpu-canvas').waitFor();
  await unsupported.waitForFunction(() => window.failedContextAttempts > 0);
  await fallback.locator('.run-snapshot img:visible').evaluate(image => image.decode());
  assert.equal(await fallback.locator('[data-ready=true]').count(), 0);
  for (const theme of ['dark', 'light']) {
    await unsupported.evaluate(preference => {
      localStorage.setItem('gridlight-theme', preference);
    }, theme);
    for (const entry of FALLBACK_POSTER_ENTRIES) {
      const card = await openCard(unsupported, entry, theme);
      await verifyPoster(card, entry, theme);
      await unsupported.goto(new URL(`/fn/${entry}`, base).href);
      await unsupported.locator(`html[data-theme="${theme}"]`).waitFor({state: 'attached'});
      await verifyPoster(unsupported.locator('.gpu-canvas'), entry, theme);
    }
  }
  await unsupported.close();

  const touch = await browser.newPage({hasTouch: true, isMobile: true, viewport: {width: 390, height: 844}});
  const touchCard = await openCard(touch, ENTRIES[0]);
  await touchCard.locator('a').tap();
  await touch.waitForURL('**/fn/' + ENTRIES[0]);
  await touch.close();
  console.log('Card poster, hover pixels, keyboard, theme, reduced-motion, fallback and touch checks passed.');
} finally {
  await browser.close();
}
