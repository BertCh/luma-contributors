// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS} from '@luma-contributors/analysis/gpu-network';
import type {
  CatalogParameterValue,
  CatalogRunOutput
} from '../../../analysis/catalog-binding-types';
import {
  validateCatalogTableInput,
  type CatalogDataInput
} from '../../../analysis/catalog-data-input';
import {appendCatalogRow, makeCatalogTable} from '../../../analysis/catalog-geojson';
import {MAXIMUM_DRAINAGE_CELLS} from '../curated-drainage-network-binding';
import {
  DRAINAGE_TOPOLOGY_COLUMNS,
  getDrainageTopologyKey,
  type DrainageTopologyEdge
} from './drainage-topology-table';

export const DRAINAGE_REACHABILITY_ID = 'curated-drainage-reachability';
export const DEFAULT_REACHABILITY_ITERATIONS = 64;

/** Bound the sum of up to one arc per cell with headroom below float32 infinity. */
const MAXIMUM_REACH_LENGTH = 2 ** 126 / MAXIMUM_DRAINAGE_CELLS;

export function prepareDrainageReachability(
  inputs: Readonly<Record<string, CatalogDataInput>>,
  parameters: Readonly<Record<string, CatalogParameterValue>>
) {
  const id = DRAINAGE_REACHABILITY_ID;
  const input = inputs['reaches'];
  validateRequirement(id, input?.type === 'table', 'reaches must be a geometry-free table');
  validateCatalogTableInput(id, input, MAXIMUM_DRAINAGE_CELLS + 1);
  const {rowCount, columns, columnTypes} = input.table;
  const readInteger = (name: string, value: unknown, minimum: number, maximum: number) => {
    const numericValue = typeof value === 'number' ? value : NaN;
    validateCapacity(id, name, numericValue, minimum, maximum);
    return numericValue;
  };
  validateCapacity(id, 'reaches.table.rowCount', rowCount, 1, MAXIMUM_DRAINAGE_CELLS + 1);
  for (const [name, type] of Object.entries(DRAINAGE_TOPOLOGY_COLUMNS)) {
    validateRequirement(
      id,
      Object.hasOwn(columns, name) && columnTypes[name] === type,
      `reaches.${name} must have column type ${type}`
    );
  }
  const sourceId = columns['source_id'][0];
  const extractionComplete = columns['extraction_complete'][0];
  const topologyKey = columns['topology_key'][0];
  validateRequirement(
    id,
    typeof sourceId === 'string',
    'reaches.source_id header must identify the raster'
  );
  validateRequirement(
    id,
    typeof extractionComplete === 'boolean',
    'reaches.extraction_complete header must be boolean'
  );
  validateRequirement(
    id,
    typeof topologyKey === 'string' && /^[0-9a-f]{32}$/.test(topologyKey),
    'reaches.topology_key header must be a 32-character hexadecimal content identity'
  );
  validateRequirement(
    id,
    columns['source_reach_id'][0] === null,
    'reaches.source_reach_id must be null on the topology header'
  );
  const bandIndex = readInteger('reaches.band_index', columns['band_index'][0], 1, 0xffffffff);
  const originalReachCount = readInteger(
    'reaches.original_reach_count',
    columns['original_reach_count'][0],
    0,
    MAXIMUM_DRAINAGE_CELLS
  );
  const cellCount = readInteger(
    'reaches.cell_count',
    columns['cell_count'][0],
    1,
    MAXIMUM_DRAINAGE_CELLS
  );
  const startCell = readInteger('startCell', parameters['startCell'], 0, cellCount - 1);
  const maximumIterations = readInteger(
    'maximumIterations',
    parameters['maximumIterations'] ?? DEFAULT_REACHABILITY_ITERATIONS,
    1,
    GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS
  );
  const reachCount = rowCount - 1;
  const nodeLimit = Math.min(cellCount, 2 * reachCount);
  const nodeCapacity = readInteger(
    'nodeCapacity',
    parameters['nodeCapacity'] ?? 0,
    0,
    MAXIMUM_DRAINAGE_CELLS
  );
  const edgeCapacity = readInteger(
    'edgeCapacity',
    parameters['edgeCapacity'] ?? 0,
    0,
    MAXIMUM_DRAINAGE_CELLS
  );
  const sourceReachIds = new Uint32Array(reachCount);
  const sourceCells = new Uint32Array(reachCount);
  const targetCells = new Uint32Array(reachCount);
  const lengths = new Float32Array(reachCount);
  const canonicalEdges: DrainageTopologyEdge[] = new Array(originalReachCount);
  for (let row = 1; row < rowCount; row++) {
    const index = row - 1;
    const reachId = readInteger(
      'reaches.source_reach_id',
      columns['source_reach_id'][row],
      0,
      originalReachCount - 1
    );
    validateRequirement(
      id,
      canonicalEdges[reachId] === undefined,
      'reaches.source_reach_id must be unique within the extraction'
    );
    sourceReachIds[index] = reachId;
    sourceCells[index] = readInteger(
      'reaches.source_cell',
      columns['source_cell'][row],
      0,
      cellCount - 1
    );
    targetCells[index] = readInteger(
      'reaches.target_cell',
      columns['target_cell'][row],
      0,
      cellCount - 1
    );
    const value = columns['length'][row];
    const length = typeof value === 'number' ? value : NaN;
    validateFiniteNumber(id, 'reaches.length', length, 0, MAXIMUM_REACH_LENGTH);
    lengths[index] = length;
    canonicalEdges[reachId] = [sourceCells[index], targetCells[index], length];
  }
  // The count plus unique IDs in range proves canonicalEdges has no holes before hashing.
  const source = {sourceId, bandIndex, cellCount};
  const sourceComplete =
    extractionComplete &&
    reachCount === originalReachCount &&
    topologyKey === getDrainageTopologyKey(source, canonicalEdges);
  return {
    cellCount,
    sourceId,
    bandIndex,
    originalReachCount,
    extractionComplete,
    sourceComplete,
    startCell,
    maximumIterations,
    sourceReachIds,
    sourceCells,
    targetCells,
    lengths,
    nodeCapacity: Math.min(nodeCapacity || nodeLimit, nodeLimit),
    edgeCapacity: Math.min(edgeCapacity || reachCount, reachCount)
  };
}

export type PreparedDrainageReachability = ReturnType<typeof prepareDrainageReachability>;

export type DrainageReachabilityReadback = {
  offsets: Uint32Array;
  reachIds: Uint32Array;
  costs: Float32Array;
  startNode: number;
  nodeStatus: {count: number; requiredCount: number; overflow: number};
  topologyStatus: {
    count: number;
    requiredCount: number;
    overflow: number;
    candidateOverflow: number;
    unresolvedCount: number;
    invalidCount: number;
    complete: number;
  };
  searchStatus: {
    inputIncomplete: number;
    converged: number;
    iterationCount: number;
    iterationLimitReached: number;
  };
};

export function publishDrainageReachability(
  prepared: PreparedDrainageReachability,
  readback?: DrainageReachabilityReadback
): CatalogRunOutput {
  const {startCell, sourceReachIds, sourceCells, targetCells, lengths, sourceComplete} = prepared;
  const nodeStatus = readback?.nodeStatus ?? {count: 0, requiredCount: 0, overflow: 0};
  const topologyStatus = readback?.topologyStatus ?? {
    count: 0,
    requiredCount: 0,
    overflow: 0,
    candidateOverflow: 0,
    unresolvedCount: 0,
    invalidCount: 0,
    complete: Number(sourceComplete)
  };
  const searchStatus = readback?.searchStatus ?? {
    inputIncomplete: Number(!sourceComplete),
    converged: 0,
    iterationCount: 0,
    iterationLimitReached: 0
  };
  const reaches = makeCatalogTable('reachable-reaches', 'Downstream reachable reaches', {
    source_reach_id: 'int32',
    source_cell: 'int32',
    target_cell: 'int32',
    length: 'float64'
  });
  const topologyComplete =
    sourceComplete && topologyStatus.complete === 1 && searchStatus.inputIncomplete === 0;
  const startFound = readback !== undefined && readback.startNode < nodeStatus.count;
  const searchComplete = searchStatus.converged === 1 && searchStatus.iterationLimitReached === 0;
  const complete = topologyComplete && startFound && searchComplete;

  // The traversal addresses nodes, while the output addresses edges. Every outgoing edge of
  // a reached node is reachable, including edges outside the shortest-path tree.
  if (complete && readback) {
    const {offsets, costs, reachIds} = readback;
    for (let node = 0; node < nodeStatus.count; node++) {
      if (!Number.isFinite(costs[node])) continue;
      for (let slot = offsets[node]; slot < offsets[node + 1]; slot++) {
        const row = reachIds[slot];
        appendCatalogRow(reaches, {
          source_reach_id: sourceReachIds[row],
          source_cell: sourceCells[row],
          target_cell: targetCells[row],
          length: lengths[row]
        });
      }
    }
  }

  const status = !topologyComplete
    ? 'incomplete-topology'
    : !startFound
      ? 'start-not-found'
      : searchComplete
        ? 'complete'
        : 'iteration-limit-reached';
  const message = !sourceComplete
    ? `The supplied table has ${sourceReachIds.length} of ${prepared.originalReachCount} original reach rows and does not verify against the drainage extraction. Reach rows are withheld.`
    : !topologyComplete
      ? `The retained CSR has ${topologyStatus.count} of ${topologyStatus.requiredCount} required edges after endpoint selection and ${nodeStatus.count} of ${nodeStatus.requiredCount} required nodes. The reach list is withheld.`
      : !startFound
        ? `Cell ${startCell} is absent from the stream reach endpoints. Choose a headwater, junction or outlet cell.`
        : !searchComplete
          ? `The downstream search did not converge within ${prepared.maximumIterations} iterations. The reach list is withheld.`
          : `Found ${reaches.rowCount} downstream reaches from cell ${startCell}.`;
  const statusTable = makeCatalogTable('reachability-status', 'Downstream reachability status', {
    source_id: 'string',
    band_index: 'float64',
    extraction_complete: 'boolean',
    source_complete: 'boolean',
    source_reach_count: 'int32',
    original_reach_count: 'int32',
    search_performed: 'boolean',
    start_cell: 'int32',
    start_found: 'boolean',
    status: 'string',
    message: 'string',
    complete: 'boolean',
    reachable_count: 'int32',
    node_count: 'int32',
    node_required_count: 'int32',
    node_overflow: 'boolean',
    edge_count: 'int32',
    edge_required_count: 'int32',
    overflow: 'boolean',
    candidate_overflow: 'boolean',
    unresolved_count: 'int32',
    invalid_count: 'int32',
    input_incomplete: 'boolean',
    converged: 'boolean',
    iteration_count: 'int32',
    iteration_limit_reached: 'boolean'
  });
  appendCatalogRow(statusTable, {
    source_id: prepared.sourceId,
    band_index: prepared.bandIndex,
    extraction_complete: prepared.extractionComplete,
    source_complete: sourceComplete,
    source_reach_count: sourceReachIds.length,
    original_reach_count: prepared.originalReachCount,
    search_performed: readback !== undefined,
    start_cell: startCell,
    start_found: startFound,
    status,
    message,
    complete,
    reachable_count: complete ? reaches.rowCount : null,
    node_count: nodeStatus.count,
    node_required_count: nodeStatus.requiredCount,
    node_overflow: nodeStatus.overflow !== 0,
    edge_count: topologyStatus.count,
    edge_required_count: topologyStatus.requiredCount,
    overflow: topologyStatus.overflow !== 0,
    candidate_overflow: topologyStatus.candidateOverflow !== 0,
    unresolved_count: topologyStatus.unresolvedCount,
    invalid_count: topologyStatus.invalidCount,
    input_incomplete: searchStatus.inputIncomplete !== 0,
    converged: searchStatus.converged === 1,
    iteration_count: searchStatus.iterationCount,
    iteration_limit_reached: searchStatus.iterationLimitReached !== 0
  });
  return {
    tables: [reaches, statusTable],
    diagnostics: [{code: status, severity: complete ? 'info' : 'warning', count: 1, message}],
    summary: {
      status,
      startCell,
      complete: Number(complete),
      count: reaches.rowCount,
      overflow: topologyStatus.overflow,
      candidateOverflow: topologyStatus.candidateOverflow,
      inputIncomplete: searchStatus.inputIncomplete,
      converged: searchStatus.converged,
      iterationLimitReached: searchStatus.iterationLimitReached
    }
  };
}
