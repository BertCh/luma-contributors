// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, test} from 'vitest';
import {CatalogConversionMatrixView} from '../../../../website/src/catalog/conversion-matrix/conversion-matrix-view';
import {buildCatalogConversionMatrix} from '../../../../website/src/catalog/conversion-matrix/index';
import {MATRIX_ENTRIES, MATRIX_OPERATORS} from './catalog-conversion-matrix-reference';

test('renders directed routes as expandable links and leaves unsupported cells blank', async () => {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);

  try {
    const matrix = buildCatalogConversionMatrix(MATRIX_ENTRIES, MATRIX_OPERATORS);
    root.render(createElement(CatalogConversionMatrixView, {matrix}));
    await expect.poll(() => host.querySelectorAll('table').length).toBe(1);

    const table = host.querySelector('table')!;
    expect(table.tBodies[0].rows).toHaveLength(13);
    const headings = table.tHead!.rows[0].cells;
    expect(headings).toHaveLength(14);
    expect(headings[3].textContent).toBe('Polygons');
    expect(headings[4].textContent).toBe('Rasters');

    const pointRow = table.tBodies[0].rows[0];
    const rasterRow = table.tBodies[0].rows[3];
    expect(pointRow.cells[0].textContent).toBe('Points');
    expect(pointRow.cells[0].getAttribute('scope')).toBe('row');
    expect(rasterRow.cells[0].textContent).toBe('Rasters');

    // The fixture has two point-to-raster operators and a separate raster-to-polygons operator.
    const pointToRaster = pointRow.cells[4].querySelector('details')!;
    const summary = pointToRaster.querySelector('summary')!;
    expect(summary.getAttribute('aria-label')).toBe('Points to Rasters, 2 operations');
    expect(pointToRaster.open).toBe(false);
    summary.click();
    expect(pointToRaster.open).toBe(true);
    expect(Array.from(pointToRaster.querySelectorAll('a'), link => link.pathname)).toEqual([
      '/fn/fixture-line-raster',
      '/fn/fixture-point-raster'
    ]);
    expect(rasterRow.cells[3].querySelector('a')?.pathname).toBe('/fn/fixture-polygonize');
    expect(rasterRow.cells[1].childNodes).toHaveLength(0);
    expect(pointRow.cells[3].childNodes).toHaveLength(0);
  } finally {
    root.unmount();
    host.remove();
  }
});
