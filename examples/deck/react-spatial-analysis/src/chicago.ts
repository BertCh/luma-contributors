// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {PolygonDataset} from '@luma-contributors/react';
import source from '../../../../modules/lenses/src/computation-lenses/data/s1-chicago-tracts.json';
import {decodeChicagoTracts} from '../../../../modules/lenses/src/computation-lenses/scenarios/gpu-spatial-analysis/spatial-lens-data';

const tracts = decodeChicagoTracts(source);
// This extract has exactly one polygon per feature in source row order.
if (
  tracts.partFeature.length !== tracts.count ||
  tracts.partFeature.some((row, part) => row !== part)
) {
  throw new Error('Expected one polygon per Chicago tract');
}
export const chicago: PolygonDataset = {
  count: tracts.count,
  vertices: tracts.vertices,
  ringOffsets: tracts.ringOffsets,
  polygonOffsets: tracts.polygonRingOffsets,
  featureOffsets: Uint32Array.from({length: tracts.count + 1}, (_, index) => index),
  columns: tracts.columns
};
export const variables = [
  {column: 'poverty150Pct', label: 'Below 150% of poverty line', source: 'CDC/ATSDR SVI · 2018–22'},
  {column: 'uninsuredPct', label: 'Uninsured residents', source: 'CDC/ATSDR SVI · 2018–22'},
  {column: 'diabetes', label: 'Diabetes prevalence', source: 'CDC PLACES · 2025 release'},
  {column: 'asthma', label: 'Asthma prevalence', source: 'CDC PLACES · 2025 release'}
];
