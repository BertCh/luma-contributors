// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import assert from 'node:assert/strict';
import * as h3 from 'h3-js';
import {prepareShowcaseBixiFlows} from '../../../../scripts/data-cache/fetch-data.mjs';

let prepared;

/** Independent source-row accounting: no scene preprocessing or GPU algorithm is imported. */
export async function loadBixiCellFlowReference(resolution) {
  prepared ??= prepareShowcaseBixiFlows().catch(error => {
    prepared = undefined;
    throw error;
  });
  const {columns, manifest} = await prepared;
  function readColumn(name, Type) {
    const bytes = columns.get(`${name}.bin`);
    if (!bytes) throw new Error(`Missing prepared BIXI column ${name}`);
    return new Type(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  }
  const positions = readColumn('locations', Float32Array);
  const origins = readColumn('origin', Uint16Array);
  const destinations = readColumn('destination', Uint16Array);
  const values = readColumn('count', Uint16Array);
  const departures = readColumn('stationDepartures', Uint32Array);
  const stationCells = Array.from({length: positions.length / 2}, (_, row) => h3.latLngToCell(positions[row * 2 + 1], positions[row * 2], resolution));
  const cells = new Map([...new Set(stationCells)].map(key => [key, {outgoing: 0, incoming: 0}]));
  const pairTotals = new Map();
  let sameCell = 0;
  let neighboring = 0;
  let nonneighboring = 0;
  let retainedTotal = 0;
  for (let row = 0; row < values.length; row++) {
    assert.notEqual(origins[row], destinations[row], 'The retained source excludes same-station rides');
    assert.ok(values[row] >= 3);
    const origin = stationCells[origins[row]];
    const destination = stationCells[destinations[row]];
    const value = values[row];
    cells.get(origin).outgoing += value;
    cells.get(destination).incoming += value;
    const pair = `${origin}/${destination}`;
    pairTotals.set(pair, (pairTotals.get(pair) ?? 0) + value);
    retainedTotal += value;
    if (origin === destination) sameCell += value;
    else if (h3.areNeighborCells(origin, destination)) neighboring += value;
    else nonneighboring += value;
  }
  const crossStationTotal = departures.reduce((sum, value) => sum + value, 0);
  assert.equal(sameCell + neighboring + nonneighboring, retainedTotal);
  assert.equal([...cells.values()].reduce((sum, value) => sum + value.outgoing, 0), retainedTotal);
  assert.equal([...cells.values()].reduce((sum, value) => sum + value.incoming, 0), retainedTotal);
  assert.equal(crossStationTotal + manifest.properties.sameStationRides, manifest.properties.totalRides);
  return {
    cells, pairTotals, stationCells,
    summary: {
      resolution, stationCount: stationCells.length, sourcePairCount: values.length,
      cellCount: cells.size, pairCount: pairTotals.size, retainedTotal, sameCell, neighboring,
      nonneighboring, crossStationTotal, excludedRareRides: crossStationTotal - retainedTotal,
      sameStationRides: manifest.properties.sameStationRides, sourceTotalRides: manifest.properties.totalRides
    }
  };
}
