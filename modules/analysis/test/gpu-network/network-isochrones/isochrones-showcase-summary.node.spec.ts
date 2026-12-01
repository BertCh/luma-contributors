// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {expect, it} from 'vitest';
import {createCatchmentSummary} from '../../../../../examples/deck/spatial-analysis-showcase/src/scenes/networks/isochrones-summary';

it.each([
  {
    serviceAreaConverged: 1,
    ringOverflow: 0,
    servedWithin: '1,200 of 3,000',
    servedBands: '4 min 23% / 8 min 40%',
    unreachedTracts: '3 of 5',
    bandPopulation: {kind: 'bars', values: [700, 500], labels: ['4 min', '8 min'], highlight: [1]}
  },
  {
    serviceAreaConverged: 0,
    ringOverflow: 1,
    servedWithin: 'Incomplete search',
    servedBands: 'Incomplete search',
    unreachedTracts: 'Incomplete search',
    bandPopulation: null
  }
])('decodes coverage readouts with convergence $serviceAreaConverged and ring overflow $ringOverflow', ({
  serviceAreaConverged,
  ringOverflow,
  servedWithin,
  servedBands,
  unreachedTracts,
  bandPopulation
}) => {
  const summary = createCatchmentSummary(
    {
      bandKeys: Uint32Array.of(1, 0xffffffff, 0).buffer,
      bandCounts: Uint32Array.of(1, 3, 1).buffer,
      bandCount: Uint32Array.of(3).buffer,
      bandOverflow: Uint32Array.of(0).buffer,
      bandSums: Float32Array.of(500, 1800, 700).buffer,
      triangleCount: Uint32Array.of(0).buffer,
      triangleOverflow: Uint32Array.of(0).buffer,
      tableCount: Uint32Array.of(0).buffer,
      outlineCount: Uint32Array.of(0).buffer,
      outlineOverflow: Uint32Array.of(0).buffer,
      ringCount: Uint32Array.of(0).buffer,
      ringOverflow: Uint32Array.of(ringOverflow).buffer,
      serviceAreaConverged: Uint32Array.of(serviceAreaConverged).buffer
    },
    3,
    [4, 8],
    3000,
    5
  );
  const bytes = new Uint8Array(summary.sources.reduce((total, {size}) => total + size, 0));
  let offset = 0;
  for (const {buffer, size} of summary.sources) {
    bytes.set(new Uint8Array(buffer, 0, size), offset);
    offset += size;
  }

  expect(summary.decode(bytes.buffer)).toMatchObject({
    servedWithin,
    servedBands,
    unreachedTracts,
    bandPopulation,
    ringOverflow
  });
});

it('feeds the recipe convergence output through the catchment summary readback', () => {
  const source = readFileSync(
    new URL(
      '../../../../../examples/deck/spatial-analysis-showcase/src/scenes/networks/isochrones.compute.ts',
      import.meta.url
    ),
    'utf8'
  );
  expect(source).toMatch(/serviceAreaConverged:\s*view\(serviceAreaConverged, 'uint32', 1\)/);
  expect(source).toMatch(
    /new SummaryReader\(\s*resources,\s*'isochrones-catchment',\s*catchmentSummary\.sources/
  );
  expect(source).toMatch(/const summary = catchmentSummary\.decode\(bytes\)/);
  expect(source).toMatch(/ctx\.setReadout\('servedWithin', summary\.servedWithin\)/);
  expect(source).toMatch(/ctx\.setReadout\('servedBands', summary\.servedBands\)/);
  expect(source).toMatch(/ctx\.setReadout\('unreachedTracts', summary\.unreachedTracts\)/);
  expect(source).toMatch(/ctx\.setChart\('bandPopulation', summary\.bandPopulation\)/);
});
