// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {LensRecordLike} from '../../../../website/src/lens/extract-lens-view-model';
import type {RasterMapGeometry} from '../../../../website/src/lens/raster-map-placement';

type Capture = NonNullable<LensRecordLike['captures']>['snapshots'][number];

type RasterPlacementFixture = {
  name: string;
  geometry: RasterMapGeometry;
  centres: readonly number[];
  positions: readonly number[];
  bytes: readonly number[];
  aspectRatio: number;
  previewShape?: readonly [number, number];
};

// Centres are listed in capture order. All four cell values differ, so a transposition, row
// reversal, column reversal or half-cell displacement has a different answer.
export const RASTER_PLACEMENT_FIXTURES: readonly RasterPlacementFixture[] = [
  {
    name: 'north-up rectangular area pixels',
    geometry: {kind: 'raster', shape: [2, 2], affine: [2, 0, 30, 0, -3, 50]},
    centres: [31, 48.5, 33, 48.5, 31, 45.5, 33, 45.5],
    positions: [0.25, 0.25, 0.75, 0.25, 0.25, 0.75, 0.75, 0.75],
    bytes: [0, 85, 170, 255],
    aspectRatio: 2 / 3
  },
  {
    name: 'south-first point pixels with affine precedence',
    geometry: {
      kind: 'raster',
      shape: [2, 2],
      affine: [2, 0, 31, 0, 3, 45.5],
      pixelInterpretation: 'point',
      origin: [30, 50],
      cellSize: 2,
      rowDirection: 'south'
    },
    centres: [31, 45.5, 33, 45.5, 31, 48.5, 33, 48.5],
    positions: [0.25, 0.75, 0.75, 0.75, 0.25, 0.25, 0.75, 0.25],
    bytes: [170, 255, 0, 85],
    aspectRatio: 2 / 3
  },
  {
    name: 'westward affine columns',
    geometry: {kind: 'raster', shape: [2, 2], affine: [-2, 0, 34, 0, -3, 50]},
    centres: [33, 48.5, 31, 48.5, 33, 45.5, 31, 45.5],
    positions: [0.75, 0.25, 0.25, 0.25, 0.75, 0.75, 0.25, 0.75],
    bytes: [85, 0, 255, 170],
    aspectRatio: 2 / 3
  },
  {
    name: 'sheared affine grid',
    geometry: {kind: 'raster', shape: [2, 2], affine: [2, 1, 30, -1, -3, 50]},
    centres: [31.5, 48, 33.5, 47, 32.5, 45, 34.5, 44],
    // The four outer corners span x=[30,36], y=[42,50]. The footprint keeps the southward
    // y change along each captured row. At unit output spacing, invert the world cell centres
    // and take the containing source pixel, or byte zero outside the quadrilateral.
    positions: [0.25, 0.25, 7 / 12, 0.375, 5 / 12, 0.625, 0.75, 0.75],
    bytes: [
      0, 0, 0, 0, 0, 0, 0, 0, 85, 0, 0, 0, 0, 0, 85, 85, 0, 0, 0, 170, 0, 85, 0, 0, 0, 170, 170,
      255, 85, 0, 0, 0, 170, 255, 255, 0, 0, 0, 0, 170, 255, 0, 0, 0, 0, 0, 0, 255
    ],
    aspectRatio: 6 / 8,
    previewShape: [6, 8]
  }
];

export function makeRasterCapture(
  geometry: RasterMapGeometry,
  overrides: Partial<Capture> = {}
): Capture {
  return {
    id: 'result',
    name: 'result',
    role: 'output',
    graph: 'graph',
    keySpace: 'cells',
    elementType: 'f32',
    values: Float32Array.of(12, 24, 36, 48),
    geometry: {coordinateModel: 'projected', ...geometry},
    ...overrides
  };
}

export function makeRasterFixtureRecord(
  snapshots: readonly Capture[],
  centres: readonly number[] = []
): LensRecordLike {
  const shape = snapshots.find(capture => capture.keySpace === 'cells')?.geometry?.shape ?? [2, 2];
  return {
    runId: 'placement-run',
    graphs: [{id: 'graph', form: 'compiled', nodes: [], edges: []}],
    axes: {keySpaces: [{id: 'cells', size: shape[0] * shape[1], indexSpace: '2d', shape}]},
    captures: {
      runId: 'placement-run',
      snapshots: [
        ...snapshots,
        ...(centres.length
          ? [
              {
                id: 'pixel-centres',
                name: 'pixel centres',
                role: 'input',
                graph: 'graph',
                elementType: 'f32',
                components: 2,
                values: centres,
                geometry: {kind: 'points', coordinateModel: 'projected'}
              }
            ]
          : [])
      ]
    }
  };
}
