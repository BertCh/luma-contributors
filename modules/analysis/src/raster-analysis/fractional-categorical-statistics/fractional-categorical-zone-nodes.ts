// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGallopingSearch} from '@luma.gl/graph/gpu-primitives';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';

const OPERATION = 'GPURasterFractionalCategoricalStatistics';

/** Clear dictionary errors, check order and publish the source-to-row mapping. @internal */
export const FRACTIONAL_ZONE_DICTIONARY_NODE_COUNT = 3;

/** Pack the live queries, clear search errors, search, and check exact equality. @internal */
export const FRACTIONAL_ZONE_SEARCH_NODE_COUNT = 4;

/** Declares dictionary validation and shares tile-sized remap scratch across the existing sorts. @internal */
export function createFractionalCategoricalZoneDictionary<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    zoneDictionary: GraphDataView<'uint32'>;
    sourceZoneIds: GraphDataView<'uint32'>;
    denseZoneRows: GraphDataView<'uint32'>;
    invalidCount: GraphDataView<'uint32'>;
    zoneIds: GraphDataView<'uint32'>;
    failure: GraphDataView<'uint32'>;
    tupleTileSize: number;
  }
) {
  const {id, zoneDictionary, sourceZoneIds, denseZoneRows, invalidCount, zoneIds, failure} = props;
  const zoneCount = zoneDictionary.length;
  const dictionaryInvalidCount = createTransientView(
    graph,
    `${id}-dictionary-invalid`,
    'uint32',
    1
  );
  const searchErrors = createTransientView(graph, `${id}-zone-search-errors`, 'uint32', 1);
  const segments = createTransientView(graph, `${id}-zone-search-segment`, 'uint32', 4);
  const zoneQueries = createTransientView(
    graph,
    `${id}-zone-search-queries`,
    'uint32',
    props.tupleTileSize
  );
  const zoneRows = createTransientView(
    graph,
    `${id}-zone-search-rows`,
    'uint32',
    props.tupleTileSize
  );
  const nodes = [
    createFillNode(graph, {
      id: `${id}-dictionary-reset`,
      operation: OPERATION,
      view: dictionaryInvalidCount,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-dictionary-validate`,
      operation: OPERATION,
      invocationCount: zoneCount,
      bindings: [
        {name: 'dictionary', view: zoneDictionary, type: 'u32', access: 'read'},
        {name: 'errors', view: dictionaryInvalidCount, type: 'atomic<u32>', access: 'read_write'}
      ],
      body: `let sourceZone = dictionary[dictionaryOffset + index];
if (sourceZone == 0xffffffffu ||
    (index > 0u && sourceZone <= dictionary[dictionaryOffset + index - 1u])) {
  atomicAdd(&errors[errorsOffset], 1u);
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-dictionary-publish`,
      operation: OPERATION,
      invocationCount: zoneCount,
      bindings: [
        {name: 'dictionary', view: zoneDictionary, type: 'u32', access: 'read'},
        {name: 'errors', view: dictionaryInvalidCount, type: 'u32', access: 'read'},
        {name: 'sourceZoneIds', view: sourceZoneIds, type: 'u32', access: 'read_write'},
        {name: 'denseZoneRows', view: denseZoneRows, type: 'u32', access: 'read_write'},
        {name: 'invalidCount', view: invalidCount, type: 'u32', access: 'read_write'},
        {name: 'failure', view: failure, type: 'u32', access: 'read_write'}
      ],
      body: `let invalidEntries = errors[errorsOffset];
sourceZoneIds[sourceZoneIdsOffset + index] = dictionary[dictionaryOffset + index];
denseZoneRows[denseZoneRowsOffset + index] = select(index, 0xffffffffu, invalidEntries != 0u);
if (index == 0u) {
  invalidCount[invalidCountOffset] = invalidEntries;
  if (invalidEntries != 0u) {
    failure[failureOffset] = 1u;
    failure[failureOffset + 2u] = 0u;
  }
}`
    })
  ];

  return {
    nodes,
    getTile(tileId: string, tileLength: number) {
      // The search primitive specializes its shader on the query binding offset. Keep that offset
      // fixed even when successive source tile starts occupy different alignment positions.
      const queries = graph.createDataView(zoneQueries.buffer, {
        format: 'uint32',
        length: tileLength
      });
      const rows = graph.createDataView(zoneRows.buffer, {format: 'uint32', length: tileLength});
      // Coverage is not sorted by source ID. One query per search tile gives independent bounds.
      const search = new GPUGallopingSearch({
        id: `${tileId}-zone-search`,
        values: zoneDictionary,
        queries,
        segments,
        maximumQueryCount: tileLength,
        queriesPerTile: 1,
        output: rows,
        validationErrors: searchErrors
      });
      return {
        rows,
        nodes: [
          createWGSLKernelNode(graph, {
            id: `${tileId}-zone-search-segment`,
            operation: OPERATION,
            invocationCount: tileLength,
            bindings: [
              {name: 'failure', view: failure, type: 'u32', access: 'read'},
              {name: 'zoneIds', view: zoneIds, type: 'u32', access: 'read'},
              {name: 'queries', view: queries, type: 'u32', access: 'read_write'},
              {name: 'segments', view: segments, type: 'u32', access: 'read_write'}
            ],
            body: `let activeCount = failure[failureOffset + 2u];
let tupleBase = failure[failureOffset + 1u];
let liveTileCount = min(${tileLength}u, activeCount - min(activeCount, tupleBase));
if (index == 0u) {
  segments[segmentsOffset] = 0u;
  segments[segmentsOffset + 1u] = ${zoneCount}u;
  segments[segmentsOffset + 2u] = 0u;
  segments[segmentsOffset + 3u] = liveTileCount;
}
if (index < liveTileCount) {
  queries[queriesOffset + index] = zoneIds[zoneIdsOffset + tupleBase + index];
}`
          }),
          ...search.getCommandNodes(graph),
          createWGSLKernelNode(graph, {
            id: `${tileId}-dictionary-map`,
            operation: OPERATION,
            invocationCount: tileLength,
            bindings: [
              {name: 'dictionary', view: zoneDictionary, type: 'u32', access: 'read'},
              {name: 'sourceZones', view: queries, type: 'u32', access: 'read'},
              {name: 'segments', view: segments, type: 'u32', access: 'read'},
              {name: 'searchErrors', view: searchErrors, type: 'u32', access: 'read'},
              {name: 'zoneRows', view: rows, type: 'u32', access: 'read_write'},
              {name: 'invalidCount', view: invalidCount, type: 'atomic<u32>', access: 'read_write'}
            ],
            body: `if (index >= segments[segmentsOffset + 3u]) { return; }
let rowAddress = zoneRowsOffset + index;
if (searchErrors[searchErrorsOffset] == 0u) {
  let candidate = zoneRows[rowAddress];
  if (candidate < ${zoneCount}u &&
      dictionary[dictionaryOffset + candidate] == sourceZones[sourceZonesOffset + index]) {
    return;
  }
}
zoneRows[rowAddress] = 0xffffffffu;
atomicAdd(&invalidCount[invalidCountOffset], 1u);`
          })
        ]
      };
    }
  };
}
