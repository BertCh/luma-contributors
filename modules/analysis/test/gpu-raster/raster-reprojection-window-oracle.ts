// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterReprojectionMethod} from '../../src/raster-analysis/gpu-raster-reprojection';

type RasterLookup = (column: number, row: number) => number | undefined;

const LANCZOS_RADIUS = 3;

function getAxisWeights(
  coordinate: number,
  method: Exclude<GPURasterReprojectionMethod, 'nearest'>
): {cell: number; weight: number}[] {
  const base = Math.floor(coordinate);
  const fraction = coordinate - base;
  if (fraction === 0) return [{cell: base, weight: 1}];
  const remaining = base + 1 - coordinate;
  if (method === 'bilinear') {
    return [
      {cell: base, weight: remaining},
      {cell: base + 1, weight: fraction}
    ];
  }
  if (method === 'cubic') {
    // Cubic Hermite interpolation with centered differences as the two endpoint slopes.
    const startSlope = (fraction * remaining ** 2) / 2;
    const endSlope = (-(fraction ** 2) * remaining) / 2;
    return [
      {cell: base - 1, weight: -startSlope},
      {cell: base, weight: (1 + 2 * fraction) * remaining ** 2 - endSlope},
      {cell: base + 1, weight: (1 + 2 * remaining) * fraction ** 2 + startSlope},
      {cell: base + 2, weight: endSlope}
    ];
  }
  const radius = LANCZOS_RADIUS;
  const numerator = Math.sin(Math.PI * Math.min(fraction, remaining));
  return Array.from({length: 2 * radius}, (_, index) => {
    const offset = index + 1 - radius;
    const distance = offset <= 0 ? fraction - offset : offset - 1 + remaining;
    const edgeDistance = offset <= 0 ? radius - 1 + offset + remaining : radius - offset + fraction;
    // sinc is positive in the central interval and alternates sign over the outer intervals.
    const sign = index % 2 === 0 ? (offset <= 0 ? 1 : -1) : offset <= 0 ? -1 : 1;
    const windowSine = Math.sin(
      (Math.PI * (distance < radius / 2 ? distance : edgeDistance)) / radius
    );
    return {
      cell: base + offset,
      weight: (sign * radius * numerator * windowSine) / (Math.PI * distance) ** 2
    };
  });
}

/** Double-precision tensor product over the open support, with a caller-supplied source lookup. */
export function sampleRasterOnCPU(
  lookup: RasterLookup,
  column: number,
  row: number,
  method: GPURasterReprojectionMethod,
  noDataPolicy: 'propagate' | 'renormalize'
): number {
  if (!Number.isFinite(column) || !Number.isFinite(row)) return NaN;
  if (method === 'nearest') return lookup(Math.round(column), Math.round(row)) ?? NaN;
  const terms: {weight: number; value: number}[] = [];
  const columnWeights = getAxisWeights(column, method);
  for (const rowTap of getAxisWeights(row, method)) {
    for (const columnTap of columnWeights) {
      const sampleWeight = columnTap.weight * rowTap.weight;
      if (sampleWeight === 0) continue;
      const value = lookup(columnTap.cell, rowTap.cell);
      if (value !== undefined && Number.isFinite(value)) {
        if (method !== 'bilinear' && Math.abs(value) > 2 ** 122) return NaN;
        terms.push({weight: sampleWeight, value});
      } else if (noDataPolicy === 'propagate') return NaN;
    }
  }
  const totalWeight = terms.reduce((sum, term) => sum + term.weight, 0);
  const absoluteWeight = terms.reduce((sum, term) => sum + Math.abs(term.weight), 0);
  if (Math.abs(totalWeight) <= 1e-6 * absoluteWeight) return NaN;
  return terms.reduce((sum, term) => sum + term.weight * term.value, 0) / totalWeight;
}
