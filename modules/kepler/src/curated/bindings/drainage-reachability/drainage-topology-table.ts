// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {appendCatalogRow, makeCatalogTable} from '../../../analysis/catalog-geojson';
import {hashWorkflowValue} from '../../../workflows/workflow-data';

export const DRAINAGE_REACH_TOPOLOGY_TABLE_ID = 'reach-topology';
export const CURATED_DRAINAGE_TOPOLOGY_ID = 'curated-drainage-topology';
export const DRAINAGE_TOPOLOGY_COLUMNS = {
  source_id: 'string',
  band_index: 'float64',
  cell_count: 'int32',
  extraction_complete: 'boolean',
  original_reach_count: 'int32',
  topology_key: 'string',
  source_reach_id: 'int32',
  source_cell: 'int32',
  target_cell: 'int32',
  length: 'float64'
} as const;

/** A topology row in its canonical representation, indexed by the original reach ID. */
export type DrainageTopologyEdge = readonly [
  sourceCell: number,
  targetCell: number,
  length: number
];
export type DrainageTopologySource = {sourceId: string; bandIndex: number; cellCount: number};

/** A content identity for detecting changed tables. The producer is identified by raster and band. */
export function getDrainageTopologyKey(
  {sourceId, bandIndex, cellCount}: DrainageTopologySource,
  edges: readonly DrainageTopologyEdge[]
): string {
  return hashWorkflowValue([CURATED_DRAINAGE_TOPOLOGY_ID, sourceId, bandIndex, cellCount, edges]);
}

/** The header remains present for a successful extraction with zero reach rows. */
export function makeDrainageTopologyTable(
  source: DrainageTopologySource,
  edges: readonly DrainageTopologyEdge[]
) {
  const table = makeCatalogTable(DRAINAGE_REACH_TOPOLOGY_TABLE_ID, 'Drainage reach topology', {
    ...DRAINAGE_TOPOLOGY_COLUMNS
  });
  appendCatalogRow(table, {
    source_id: source.sourceId,
    band_index: source.bandIndex,
    cell_count: source.cellCount,
    extraction_complete: true,
    original_reach_count: edges.length,
    topology_key: getDrainageTopologyKey(source, edges)
  });
  edges.forEach(([sourceCell, targetCell, length], sourceReachId) => {
    appendCatalogRow(table, {
      source_reach_id: sourceReachId,
      source_cell: sourceCell,
      target_cell: targetCell,
      length
    });
  });
  return table;
}
