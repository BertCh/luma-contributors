// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CatalogTableInput} from '../../src/analysis/catalog-data-input';
import type {CatalogRasterInput} from '../../src/analysis/catalog-raster-input';
import {
  makeDrainageTopologyTable,
  type DrainageTopologyEdge
} from '../../src/curated/bindings/drainage-reachability/drainage-topology-table';

type Reach = {id: number; source: number; destination: number; length: number};

// On a 5 by 4 grid, diagonal headwaters meet at cell 7 and flow through 12 to outlet 17.
// Cells are 3 units wide and 4 high, so the diagonals are 5 and two vertical moves are 8.
export const TRIBUTARY_REACHES: readonly Reach[] = [
  {id: 0, source: 1, destination: 7, length: 5},
  {id: 1, source: 3, destination: 7, length: 5},
  {id: 2, source: 7, destination: 17, length: 8}
];

// CSR must permute these rows. The producer's IDs differ from their positions in this table.
export const REORDERED_REACHES: readonly Reach[] = [
  TRIBUTARY_REACHES[2],
  TRIBUTARY_REACHES[0],
  TRIBUTARY_REACHES[1]
];

/** Fixed-point reachability over the original edge list, without CSR or shortest-path costs. */
export function traceTributaryOnCPU(reaches: readonly Reach[], startCell: number): number[] {
  const reachedCells = new Set([startCell]);
  let previousCount: number;
  do {
    previousCount = reachedCells.size;
    for (const reach of reaches) {
      if (reachedCells.has(reach.source)) reachedCells.add(reach.destination);
    }
  } while (reachedCells.size > previousCount);
  return reaches
    .filter(reach => reachedCells.has(reach.source))
    .map(reach => reach.id)
    .sort((first, second) => first - second);
}

export function makeTributaryElevation(): CatalogRasterInput {
  const values = new Float32Array(20);
  const validity = new Uint8Array(20);
  for (const [cell, elevation] of [
    [1, 12],
    [3, 14],
    [7, 8],
    [12, 5],
    [17, 1]
  ]) {
    values[cell] = elevation;
    validity[cell] = 1;
  }
  return {
    type: 'raster',
    id: 'test-elevation',
    crs: 'planar',
    cellSizeMode: 'uniform',
    grid: {width: 5, height: 4, affine: [3, 0, 100, 0, -4, 200], pixelInterpretation: 'area'},
    band: {index: 1, name: 'Tributary elevation', values, validity, noDataValue: null}
  };
}

export function makeTributaryTable(
  reaches: readonly Reach[] = TRIBUTARY_REACHES,
  cellCount = 20,
  rowOrder: readonly number[] = [0, ...reaches.map((_, reach) => reach + 1)]
): CatalogTableInput {
  const table = makeDrainageTopologyTable(
    {sourceId: 'test-elevation', bandIndex: 1, cellCount},
    reaches.map((reach): DrainageTopologyEdge => [reach.source, reach.destination, reach.length])
  );
  for (const [name, column] of Object.entries(table.columns)) {
    table.columns[name] = rowOrder.map(row => column[row]);
  }
  table.rowCount = rowOrder.length;
  return {
    type: 'table',
    identityColumn: 'source_reach_id',
    table
  };
}

export function makeReorderedTributaryTable(): CatalogTableInput {
  return makeTributaryTable(TRIBUTARY_REACHES, 20, [0, 3, 1, 2]);
}
