// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import assert from 'node:assert/strict';
import {after, before, test} from 'node:test';
import {chromium} from 'playwright';

// Run against a served build made with the same non-root SITE_BASE_PATH.
const siteUrl = process.env.LUMA_WEBSITE_LIVE_CARDS_URL;
assert.ok(siteUrl, 'Set LUMA_WEBSITE_LIVE_CARDS_URL to the served website base URL.');
const base = new URL(siteUrl);
assert.notEqual(base.pathname, '/', 'Serve the site under a non-root base path.');
if (!base.pathname.endsWith('/')) base.pathname += '/';
const index = new URL('how-it-works/', base);
const topics = [
  {slug: 'data-on-the-gpu', title: 'Data on the GPU'},
  {slug: 'building-blocks', title: 'Parallel building blocks'},
  {slug: 'iteration', title: 'Loops without readback'},
  {slug: 'contract', title: 'The contributor contract'},
  {slug: 'workflows', title: 'Workflows'}
];
const phoneViewport = {width: 390, height: 844};
let browser;

before(async () => {
  browser = await chromium.launch();
});

after(async () => {
  await browser?.close();
});

async function openIndexCard(page, title) {
  await page.goto(index.href);
  const card = page.locator('.topic-card-slot').filter({
    has: page.getByRole('link', {name: new RegExp(`${title}$`)})
  });
  await card.locator('.topic-card__thumb-svg svg').waitFor();
  return card;
}

async function getPolygonPaint(figure) {
  return figure.evaluate(svg => {
    const selected = svg.querySelector('.dotg-feature[data-selected="true"]');
    const fill = selected?.querySelector('.dotg-feature__fill');
    const hole = selected?.querySelector('.dotg-feature__ring[data-hole="true"]');
    if (!fill || !hole) throw new Error('Missing selected polygon fill or hole ring');
    const {stroke, strokeWidth, strokeDasharray} = getComputedStyle(hole);
    return {fill: getComputedStyle(fill).fill, stroke, strokeWidth, strokeDasharray};
  });
}

async function verifyDestination(page, topic) {
  const destination = new URL(topic.slug, index);
  await page.waitForURL(
    url =>
      url.origin === destination.origin && url.pathname.replace(/\/$/, '') === destination.pathname
  );
  await page.getByRole('heading', {level: 1, name: topic.title, exact: true}).waitFor();
}

test('the cold index paints the selected polygon like its full-size page', {timeout: 35_000}, async () => {
  const page = await browser.newPage({viewport: phoneViewport, colorScheme: 'light'});
  page.setDefaultTimeout(12_000);
  try {
    const topic = topics[0];
    const card = await openIndexCard(page, topic.title);
    await card.scrollIntoViewIfNeeded();
    const slot = await card.elementHandle();
    // Activate the slot directly to avoid the link's intent preloading the full-size page.
    // Poll while the prerendered card hydrates.
    const ready = await page.waitForFunction(
      element => {
        if (element.querySelector('.topic-card__figure svg.dotg-map')) return true;
        element.dispatchEvent(new PointerEvent('pointerover', {bubbles: true, pointerType: 'mouse'}));
        return false;
      },
      slot,
      {polling: 250, timeout: 12_000}
    );
    await ready.dispose();
    await slot.dispose();
    const indexPaint = await getPolygonPaint(card.locator('.topic-card__figure svg.dotg-map'));
    assert.notEqual(indexPaint.fill, 'none');
    assert.notEqual(indexPaint.fill, 'rgb(0, 0, 0)');
    assert.notEqual(indexPaint.stroke, 'none');
    assert.equal(indexPaint.strokeWidth, '2.5px');
    assert.notEqual(indexPaint.strokeDasharray, 'none');

    await page.goto(new URL(topic.slug, index).href);
    assert.deepEqual(await getPolygonPaint(page.locator('svg.dotg-map')), indexPaint);
  } finally {
    await page.close();
  }
});

for (const topic of topics) {
  test(`Enter opens ${topic.title} under the site base path`, {timeout: 35_000}, async () => {
    const page = await browser.newPage({viewport: phoneViewport});
    page.setDefaultTimeout(12_000);
    try {
      const card = await openIndexCard(page, topic.title);
      await card.getByRole('link').press('Enter');
      await verifyDestination(page, topic);
    } finally {
      await page.close();
    }
  });
}

test('a tap opens Data on the GPU under the site base path', {timeout: 35_000}, async () => {
  const page = await browser.newPage({hasTouch: true, viewport: phoneViewport});
  page.setDefaultTimeout(12_000);
  try {
    const topic = topics[0];
    const card = await openIndexCard(page, topic.title);
    await card.getByRole('link').tap();
    await verifyDestination(page, topic);
  } finally {
    await page.close();
  }
});
