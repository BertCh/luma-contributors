// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {strictEqual} from 'node:assert';
import {test} from 'node:test';
import {chromium} from 'playwright';

// Use a served production build made with the same non-root SITE_BASE_PATH.
test(
  'Explore renders the production raster-to-polygons witness under the site base',
  {timeout: 35_000},
  async () => {
    const siteUrl = process.env.LUMA_WEBSITE_CATALOG_MATRIX_URL;
    if (!siteUrl) {
      throw new Error('Set LUMA_WEBSITE_CATALOG_MATRIX_URL to the served website base URL.');
    }
    const base = new URL(siteUrl);
    if (base.pathname === '/') throw new Error('Serve the website under a non-root base path.');
    if (!base.pathname.endsWith('/')) base.pathname += '/';
    const explore = new URL('explore/', base);
    const destination = new URL('fn/raster-mask-polygons', base);

    const browser = await chromium.launch();
    try {
      const page = await browser.newPage();
      page.setDefaultTimeout(12_000);
      await page.goto(explore.href);
      await page.getByText('Compare inputs and outputs', {exact: true}).click();
      const section = page.locator('section.catalog-conversion-matrix');
      await section.getByRole('heading', {name: 'Data-type conversion matrix', exact: true}).waitFor();
      await section.getByLabel(/^Rasters to Polygons, /).click();
      const link = section.getByRole('link', {name: 'Raster mask polygons', exact: true});
      strictEqual(await link.getAttribute('href'), destination.pathname);
      await link.click();
      await page.waitForURL(
        url =>
          url.origin === destination.origin &&
          url.pathname.replace(/\/$/, '') === destination.pathname
      );
      await page
        .getByRole('heading', {level: 1, name: 'Raster mask polygons', exact: true})
        .waitFor();
    } finally {
      await browser.close();
    }
  }
);
