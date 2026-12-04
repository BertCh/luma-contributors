// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {createPolygons} from './polygon-rasterization-oracle';

/** North-up fixture with integer coordinates after subtracting world origin (10, 20). */
export const BURN_GRID: GPURasterMetadata = {
  width: 7,
  height: 4,
  affine: [1, 0, 10, 0, -1, 24],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: 'EPSG:3857'}
};

type Rectangle = readonly [left: number, bottom: number, right: number, top: number];
type Polygon = readonly [shell: Rectangle, ...holes: Rectangle[]];

// GDAL-style center burn fixture. Burn each footprint's attribute and a separate constant-1
// support mask, then take the maximum across valid feature burns. For exact center-edge
// contacts, use the rasterizer's documented left/bottom inclusion and right/top exclusion.
const FOOTPRINTS: readonly (readonly Polygon[])[] = [
  [
    [
      [0, 0, 5, 4],
      [1, 1, 3, 3]
    ],
    [[6, 0, 7, 1]]
  ],
  [[[2.5, 1, 5.5, 4]]],
  [[[5.5, 2, 7, 4]]],
  [[[5, 0, 6, 4]]],
  [[[4, 0, 6, 3]]],
  []
];

export const BURN_ATTRIBUTES = new Float32Array([-5, 12, 0, Infinity, 25, 100]);
export const BURN_MASK = new Uint32Array([1, 2, 1, 1, 0, 1]);

export function createBurnPolygons() {
  return createPolygons(
    FOOTPRINTS.map(feature =>
      feature.map(polygon =>
        polygon.map(([left, bottom, right, top]): [number, number][] => [
          [10 + left, 20 + bottom],
          [10 + right, 20 + bottom],
          [10 + right, 20 + top],
          [10 + left, 20 + top]
        ])
      )
    )
  );
}

/** Direct rectangle containment and scalar reduction, independent of scanlines and priority sort. */
export function burnPolygonAttributesOnCPU(
  policy: 'lowest-feature-row' | 'maximum',
  attributes = BURN_ATTRIBUTES,
  mask = BURN_MASK
): {values: number[]; validity: number[]} {
  const values: number[] = [];
  const validity: number[] = [];
  for (let row = 0; row < BURN_GRID.height; row++) {
    for (let column = 0; column < BURN_GRID.width; column++) {
      const x = column + 0.5;
      const y = BURN_GRID.height - row - 0.5;
      const contains = ([left, bottom, right, top]: Rectangle) =>
        left <= x && x < right && bottom <= y && y < top;
      const covering = FOOTPRINTS.flatMap((polygons, featureRow) =>
        polygons.some(([shell, ...holes]) => contains(shell) && !holes.some(contains))
          ? [featureRow]
          : []
      );
      const eligible = (policy === 'lowest-feature-row' ? covering.slice(0, 1) : covering)
        .filter(featureRow => mask[featureRow] !== 0 && Number.isFinite(attributes[featureRow]))
        .map(featureRow => attributes[featureRow]);
      const winner = eligible.reduce<number | undefined>(
        (selected, value) => (selected === undefined || value > selected ? value : selected),
        undefined
      );
      validity.push(winner === undefined ? 0 : 1);
      values.push(winner ?? 0);
    }
  }
  return {values, validity};
}
