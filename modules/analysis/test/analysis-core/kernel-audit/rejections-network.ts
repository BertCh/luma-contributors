// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the network cases. */
export const NETWORK_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUTrafficAssignment',
    name: 'path length above the maximum',
    kind: 'dispatch',
    limit: 1024,
    rejects: /^Error: traffic-assignment maximumPathLength must be an integer in \[0, 1024\]$/
  },
  {
    exportName: 'GPUNetworkNearestPOIs',
    name: 'POI rows above the maximum',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: network-nearest-pois poiNodes rows must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUNetworkNearestPOIs',
    name: 'rank slots above the maximum',
    kind: 'dispatch',
    limit: 16,
    rejects: /^Error: network-nearest-pois neighborCount must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUNetworkNearestPOIs',
    name: 'query batches above the command budget',
    kind: 'dispatch',
    limit: 32768,
    rejects: /^Error: network-nearest-pois estimated command node count must be at most 32768$/
  },
  {
    exportName: 'GPUStreetStatistics',
    name: 'endpoint distances shorter than segment lengths',
    kind: 'binding',
    limit: 10,
    rejects: /^Error: street-statistics segmentEndpointDistances must have 10 rows$/
  },
  {
    exportName: 'GPUStreetSimplification',
    name: 'chain offsets missing terminal row',
    kind: 'binding',
    limit: 4,
    rejects: /^Error: street-simplification output\.chainOffsets must have 4 rows$/
  },
  {
    exportName: 'GPUStreetTurnAngles',
    name: 'signed angles shorter than turn pairs',
    kind: 'binding',
    limit: 4,
    rejects: /^Error: street-turn-angles output\.signedAngles must have 4 rows$/
  },
  {
    exportName: 'GPUFlowAggregation',
    name: 'maximum pairCapacity 2^23 with weights and sorted sums, rows at the binding limit',
    kind: 'dispatch',
    limit: 4294967295,
    rejects: /^Error: flow-aggregation rows x maximumProbeCount must be at most 4294967295$/
  },
  {
    exportName: 'GPUMapMatching',
    name: 'entryCapacity above the maximum',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: map-matching entryCapacity must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPUMapMatching',
    name: 'edges above the maximum',
    kind: 'binding',
    limit: 11184810,
    rejects: /^Error: map-matching topology edges must be at most 11184810$/
  },
  {
    exportName: 'GPUNetworkSnapping',
    name: 'candidate search, edges above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects:
      /^Error: network-snapping topology edges with candidateCapacity must be at most 8388608$/
  },
  {
    exportName: 'GPUNetworkSnapping',
    name: 'exact scan, points times edges above the maximum',
    kind: 'dispatch',
    limit: 134217728,
    rejects:
      /^Error: network-snapping positions times topology edges without candidateCapacity must be at most 134217728$/
  },
  {
    exportName: 'GPUNetworkCentrality',
    name: 'local iterations 1, maximum rounds, four lanes, over the command node cap',
    kind: 'dispatch',
    limit: 32768,
    rejects: /^Error: network-centrality estimated command node count must be at most 32768$/
  },
  {
    exportName: 'GPUNetworkReachability',
    name: 'nodes above the maximum',
    kind: 'binding',
    limit: 16777216,
    rejects: /^Error: network-reachability output.costs rows must be at most 16777216$/
  },
  {
    exportName: 'GPUNetworkDeltaSteppingRouting',
    name: 'bucket count above the maximum',
    kind: 'dispatch',
    limit: 16777216,
    rejects:
      /^Error: network-delta-stepping-routing bucketCount must be an integer in \[1, 16777216\]$/
  },
  {
    exportName: 'GPUNetworkDeltaSteppingRouting',
    name: 'iteration budget above the maximum',
    kind: 'dispatch',
    limit: 1024,
    rejects:
      /^Error: network-delta-stepping-routing maximumIterations must be an integer in \[0, 1024\]$/
  },
  {
    exportName: 'GPUNetworkDeltaSteppingRouting',
    name: 'label scratch above the core storage binding limit',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: network-delta-stepping-routing labels needs 134217744 bytes in one binding \(limit 134217728\); reduce topology size or source batch size$/
  },
  {
    exportName: 'GPUVehicleRelocation',
    name: 'matrix rows above the maximum',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: vehicle-relocation matrix\.rowCount must be an integer in \[2, 64\]$/
  },
  {
    exportName: 'GPUVehicleRelocation',
    name: 'vehicles above the maximum',
    kind: 'dispatch',
    limit: 16,
    rejects: /^Error: vehicle-relocation vehicleCapacities\.length must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUNetworkTraversalAdapter',
    name: 'weighted dense adjacency above the binding limit',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: network-traversal-adapter view 0 chunk 0 needs 134235396 bytes in one binding \(limit 134217728\); reduce the chunk row count or output capacity$/
  },
  {
    exportName: 'GPURiverReaches',
    name: 'endpoint scratch above the core storage binding limit',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: river-reaches endpoint scratch \(2 × reaches\.sourceCells\.length\) needs 134217736 bytes in one binding \(limit 134217728\); reduce batch size or output capacity$/
  },
  {
    exportName: 'GPURiverReaches',
    name: 'private CSR offsets above the core storage binding limit',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: river-reaches CSR offset scratch \(output\.nodes\.cellIds\.length \+ 2\) needs 134217732 bytes in one binding \(limit 134217728\); reduce batch size or output capacity$/
  },
  {
    exportName: 'GPUNetworkKFunction',
    name: 'events at the pair-count limit, row blocks past the invocation limit',
    kind: 'dispatch',
    limit: 4294967295,
    rejects: /^Error: network-k-function rowsPerBlock x events must be at most 4294967295$/
  },
  {
    // n (n - 1) / 2 unordered pairs must fit the uint32 histogram and pairCounts (NET-110).
    exportName: 'GPUNetworkKFunction',
    name: 'events above the pair-count limit',
    kind: 'dispatch',
    limit: 92682,
    rejects: /^Error: network-k-function eventCount must be at most 92682$/
  },
  {
    exportName: 'GPUNetworkCoarsening',
    name: 'weighted superedges above the maximum',
    kind: 'binding',
    limit: 16777216,
    rejects:
      /^Error: network-coarsening output.edges.ids rows with output.edgeWeights must be at most 16777216$/
  },
  {
    exportName: 'GPUNetworkLineGraph',
    name: 'planar, base edges above the maximum, arcs and banned turns at the binding limit',
    kind: 'binding',
    limit: 16777216,
    rejects: /^Error: network-line-graph topology edges must be at most 16777216$/
  },
  {
    exportName: 'GPUNetworkLineGraph',
    name: 'great-circle, base edges above the maximum, arcs and banned turns at the binding limit',
    kind: 'binding',
    limit: 8388608,
    rejects:
      /^Error: network-line-graph topology edges with a great-circle spatialContext must be at most 8388608$/
  },
  {
    exportName: 'GPUNetworkNoding',
    name: 'intersection capacity above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: network-noding intersectionCapacity must be an integer in \[1, 1048576\]$/
  },
  {
    exportName: 'GPUNetworkAudit',
    name: 'node rows above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: network-audit network\.nodeCount must be an integer in \[1, 1048576\]$/
  },
  {
    exportName: 'GPUNetworkAudit',
    name: 'physical edge rows above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects:
      /^Error: network-audit network\.edges\.fromNodes rows must be an integer in \[0, 1048576\]$/
  },
  {
    exportName: 'GPUNetworkAudit',
    name: 'issue rows above the maximum',
    kind: 'binding',
    limit: 2097152,
    rejects: /^Error: network-audit output\.ids rows must be an integer in \[0, 2097152\]$/
  },
  {
    exportName: 'GPUNetworkAudit',
    name: 'component iterations above the maximum',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: network-audit maximumIterations must be an integer in \[0, 256\]$/
  },
  {
    exportName: 'GPUNetworkAudit',
    name: 'issue flags shorter than the issue table',
    kind: 'binding',
    limit: 20,
    rejects: /^Error: network-audit output\.issueFlags must have 20 rows$/
  },
  {
    exportName: 'GPUNetworkKFunction',
    name: 'events at the pair-count limit, one-row blocks, over the command node budget',
    kind: 'dispatch',
    limit: 32768,
    rejects: /^Error: network-k-function estimated command node count must be at most 32768$/
  },
  {
    exportName: 'GPUNetworkCostMatrix',
    name: 'lane count 1, 40 rows, maximum rounds, over the command node budget',
    kind: 'dispatch',
    limit: 32768,
    rejects: /^Error: network-cost-matrix estimated command node count must be at most 32768$/
  },
  {
    exportName: 'GPUNetworkStopTour',
    name: 'over the exact stop cap',
    kind: 'binding',
    limit: 12,
    rejects:
      /^Error: network-stop-tour stopCount \(matrix\.rowCount\) must be an integer in \[2, 12\]$/
  },
  {
    exportName: 'GPUNetworkStopTour',
    name: 'over the 2-opt stop cap',
    kind: 'dispatch',
    limit: 128,
    rejects:
      /^Error: network-stop-tour stopCount \(matrix\.rowCount\) must be an integer in \[2, 128\]$/
  },
  {
    exportName: 'GPUNetworkCostTable',
    name: 'lane count 1, 600 nodes, default rounds, over the command node budget',
    kind: 'dispatch',
    limit: 32768,
    rejects: /^Error: network-cost-table estimated command node count must be at most 32768$/
  },
  {
    exportName: 'GPULocationAllocation',
    name: 'p-median, 11,000 greedy steps, over the command node budget',
    kind: 'dispatch',
    limit: 32768,
    rejects: /^Error: location-allocation estimated command node count must be at most 32768$/
  }
];
