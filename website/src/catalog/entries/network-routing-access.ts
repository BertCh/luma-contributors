// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Catalog group: network routing and access. Street and flow networks: routing, centrality,
// isochrones, service areas, accessibility, allocation and network point processes.

import type {CatalogEntry} from '../schema';

export const entries: CatalogEntry[] = [
  {
    id: 'network-traversal-adapter',
    symbol: 'GPUNetworkTraversalAdapter',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network traversal adapter',
    summary: 'Adapts a directed adjacency matrix or caller CSR for network traversals.',
    explanation:
      'Share one graph between reachability and neighborhood searches. Supply complete packed CSR without producer status, or convert a dense matrix with quadratic storage and work. Dense output keeps a slot for every cell, including absent edges.',
    dataTypes: {input: ['network'], output: ['network']},
    useCases: ['route'],
    domains: ['transport'],
    params: [
      {
        name: 'kind',
        type: "'csr' | 'dense'",
        required: true,
        description: 'Borrow or fill packed CSR, or convert dense adjacency.'
      },
      {
        name: 'topology',
        type: 'GPUNetworkAdjacency & {status?: never}',
        description: 'Complete CSR with caller-validated offsets, required in CSR mode.'
      },
      {
        name: 'nodeCount',
        type: 'number',
        description: 'Dense matrix dimension, at most 65,535 and subject to binding limits.'
      },
      {
        name: 'adjacency',
        type: "GraphDataView<'uint32' | 'float32'>",
        description: 'Dense row-major view of unit-edge presence or float32 costs.'
      },
      {
        name: 'output',
        type: "GPUNetworkTraversalAdapterOutput | Pick<GPUNetworkTraversalAdapterOutput, 'weights'>",
        description: 'Dense output views, or the weight view for unweighted CSR.'
      }
    ],
    outputs: [
      {
        name: 'offsets',
        type: "GraphDataView<'uint32'>",
        description: 'CSR row offsets, borrowed or written by the dense conversion.'
      },
      {
        name: 'neighbors',
        type: "GraphDataView<'uint32'>",
        description: 'Destination per slot, with 0xffffffff for an absent dense edge.'
      },
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Per-slot costs, with Infinity for an absent dense edge.'
      }
    ],
    example: `import {
  GPUNetworkNeighborhood, GPUNetworkReachability, GPUNetworkTraversalAdapter
} from '@luma-contributors/analysis/gpu-network';

// The application owns all the input and output views on graph.
const topology = new GPUNetworkTraversalAdapter({
  kind: 'dense',
  nodeCount,
  adjacency,
  output: {offsets, neighbors, weights}
});
graph.add(topology);
graph.add(new GPUNetworkReachability({topology, startNodes, output: {costs}}));
graph.add(new GPUNetworkNeighborhood({topology, startNodes, hops, output: {hopDistances}}));`,
    preview: {
      kind: 'raster',
      caption: 'Rows are sources, columns are destinations, and color shows edge cost.'
    },
    related: ['network-reachability', 'network-neighborhood', 'adjacency-matrix'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'river-reaches',
    symbol: 'GPURiverReaches',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'River reaches to CSR',
    summary:
      'Converts live terrain reaches to a directed network with their original cell IDs, reach IDs and lengths.',
    explanation:
      'Join reaches by raster endpoint identity before a downstream search. Optional stream order, slope and contributing area follow the retained edges. Pass the CSR completeness status to reachability.',
    interpretation: {
      summary:
        'Bright links show the retained CSR edges. Hover a compact node for its raster cell ID and outgoing reach.',
      cautions: [
        {
          text: 'Node clipping keeps the lowest cell IDs. Edge clipping keeps the resulting CSR prefix. Check completeness before using paths.'
        },
        {
          text: 'The raster allows 1–4,294,967,294 cells. Input reaches and output edges each allow 0–1,073,741,824 slots. Output nodes allow 0–4,294,967,293 slots.'
        },
        {
          text: 'Device buffer and binding limits lower those capacities. Private bindings use two uint32 words per input reach or node capacity plus two uint32 offsets. The command-node allowance is 232.'
        }
      ]
    },
    dataTypes: {input: ['network', 'table'], output: ['network', 'table']},
    useCases: ['transform', 'route'],
    domains: ['hydrology'],
    params: [
      {
        name: 'cellCount',
        type: 'number',
        required: true,
        description: 'Width times height of the source raster.'
      },
      {
        name: 'reaches',
        type: 'GPURiverReachesInput',
        required: true,
        description: 'Terrain reach endpoints, lengths, live count and loss status.'
      },
      {
        name: 'attributes',
        type: 'GPURiverReachesAttributes',
        description: 'Optional order, slope and area by reach row, source cell or target cell.'
      },
      {
        name: 'output',
        type: 'GPURiverReachesOutput',
        required: true,
        description: 'Caller-owned CSR, original IDs, optional attributes and status views.'
      }
    ],
    outputs: [
      {
        name: 'topology',
        type: "Pick<GPUNetworkTopology, 'offsets' | 'neighbors' | 'weights'>",
        description: 'Downstream CSR. Edge weights retain the terrain length units.'
      },
      {
        name: 'nodes',
        type: "GPURiverReachesOutput['nodes']",
        description: 'Ascending original raster cell IDs, plus node counts and overflow.'
      },
      {
        name: 'reachIds',
        type: "GraphDataView<'uint32'>",
        description: 'Original zero-based reach row for each live edge.'
      },
      {
        name: 'attributes',
        type: "GPURiverReachesOutput['attributes']",
        description: 'Requested attributes copied to their live CSR slots.'
      },
      {
        name: 'status',
        type: 'GPURiverReachesStatus',
        description: 'Live edge count, required count, completeness and loss diagnostics.'
      }
    ],
    example: `import {GPUNetworkReachability, GPURiverReaches} from '@luma-contributors/analysis/gpu-network';

// Use the same graph as the terrain reach producer.
graph.add(new GPURiverReaches({cellCount, reaches, attributes, output}));
graph.add(new GPUNetworkReachability({
  topology: {...output.topology, status: {complete: output.status.complete}},
  startNodes,
  output: {costs, status: {inputIncomplete}}
}));`,
    preview: {
      kind: 'network',
      caption: 'Two tributaries join at one raster cell, then flow to the outlet.'
    },
    related: ['terrain-stream-network', 'drainage-network-recipe', 'network-reachability'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'network-reachability',
    symbol: 'GPUNetworkReachability',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network reachability',
    summary:
      'Shortest-path travel costs, bands and predecessors from one or many start nodes over a road network.',
    explanation:
      'Best for drive-time and walk-time maps. It relaxes a directed CSR network with a GPU frontier queue until costs stop improving. Optional cost breaks give isochrone bands; predecessors give the paths.',
    dataTypes: {input: ['network', 'points'], output: ['network']},
    useCases: ['route'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology',
        required: true,
        description: 'CSR network: offsets, neighbors, per-edge cost.'
      },
      {
        name: 'startNodes',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Origin node ids, rewritten every frame without recompiling.'
      },
      {
        name: 'costLimit',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Stop expanding beyond this cost (one-row view).'
      },
      {
        name: 'costBreaks',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Band edges, e.g. 5, 10, 15 minutes.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '64',
        description: 'Round budget; one round chains up to localIterations hops.'
      },
      {
        name: 'localIterations',
        type: 'number | undefined',
        default: '32',
        description: 'Hops chained per round inside a workgroup.'
      },
      {
        name: 'laneCount',
        type: 'number | undefined',
        default: '1',
        description: 'Independent searches run side by side.'
      },
      {
        name: 'output',
        type: 'GPUNetworkReachabilityOutput',
        required: true,
        description: 'Views to fill: costs, predecessors, bands, bandCounts, status.'
      }
    ],
    outputs: [
      {
        name: 'costs',
        type: "GraphDataView<'float32'>",
        description: 'Per-node minimum cost; Infinity when unreached.'
      },
      {
        name: 'predecessors',
        type: "GraphDataView<'uint32'>",
        description: 'Per-node predecessor on a shortest path (optional).'
      },
      {
        name: 'bands',
        type: "GraphDataView<'uint32'>",
        description: 'Per-node isochrone band id (optional).'
      },
      {
        name: 'bandCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Nodes per band (optional).'
      },
      {
        name: 'status.inputIncomplete',
        type: "GraphDataView<'uint32'>",
        description: 'Required with a topology certificate. One when that certificate is zero.'
      },
      {
        name: 'status.converged',
        type: "GraphDataView<'uint32'>",
        description: '1 when relaxation reached a fixpoint.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUNetworkReachability} from '@luma-contributors/analysis/gpu-network';

const graph = new GPUCommandGraph(device, {id: 'reach'});
// topology {offsets, neighbors, weights}, starts, costBreaks and output views live on \`graph\`
graph.add(new GPUNetworkReachability({
  topology,
  startNodes: starts.importToGraph(graph),
  costBreaks: costBreaks.importToGraph(graph),
  maximumIterations: 48,
  output: {costs, bands, status: {converged}}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'isochrones',
      caption: 'Travel cost spreads from the start; breaks cut it into bands.',
      seed: 4301
    },
    related: [
      'network-service-areas',
      'network-isochrones',
      'network-path-extraction',
      'network-cost-matrix'
    ],
    lensScenario: 'gpu-network.network-reachability',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-service-areas',
    symbol: 'GPUNetworkServiceAreas',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network service areas',
    summary:
      'Assigns every network node to its nearest facility by travel cost: a Voronoi diagram on the network.',
    explanation:
      'Shows which facility serves which part of a street network. It runs multi-source relaxation with nearest-label propagation. Per-facility node counts and cost sums come along.',
    dataTypes: {input: ['network'], output: ['network']},
    useCases: ['route'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology',
        required: true,
        description: 'CSR network: offsets, neighbors, per-edge cost.'
      },
      {
        name: 'facilities',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Facility node ids.'
      },
      {
        name: 'facilityCosts',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Optional head-start cost per facility.'
      },
      {
        name: 'costLimit',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Nodes costlier than this stay unassigned.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        description: 'Relaxation round budget.'
      },
      {
        name: 'localIterations',
        type: 'number | undefined',
        default: '16',
        description: 'Hops chained per round.'
      },
      {
        name: 'output',
        type: 'GPUNetworkServiceAreasOutput',
        required: true,
        description: 'Views to fill: assignments, costs, predecessors, per-facility totals.'
      }
    ],
    outputs: [
      {
        name: 'assignments',
        type: "GraphDataView<'uint32'>",
        description: 'Nearest facility index per node.'
      },
      {
        name: 'costs',
        type: "GraphDataView<'float32'>",
        description: 'Cost to that facility (optional).'
      },
      {
        name: 'facilityNodeCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Nodes served per facility (optional).'
      },
      {
        name: 'facilityCostSums',
        type: "GraphDataView<'float32'>",
        description: 'Summed cost per facility (optional).'
      },
      {
        name: 'status.inputIncomplete',
        type: "GraphDataView<'uint32'>",
        description: 'Optional flag. The topologyComplete property exposes the input certificate.'
      },
      {
        name: 'status.converged',
        type: "GraphDataView<'uint32'>",
        description: '1 when labels settled.'
      }
    ],
    example: `import {GPUNetworkServiceAreas} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkServiceAreas({
  topology,
  facilities: facilityNodes.importToGraph(graph),
  costLimit: costLimit.importToGraph(graph),
  maximumIterations: 48,
  output: {assignments, costs, facilityNodeCounts}
}));`,
    preview: {
      kind: 'isochrones',
      caption: 'Each color is the set of nodes closest to one facility.',
      seed: 4302
    },
    related: ['network-reachability', 'location-allocation'],
    lensScenario: 'gpu-network.network-service-areas',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-nearest-pois',
    symbol: 'GPUNetworkNearestPOIs',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Nearest points of interest',
    summary: 'Ranks distinct points of interest by directed travel cost from each query node.',
    explanation:
      'Multiple entrances can share a POI ID. Returns up to 16 distinct ranks from at most 64 POI rows, using the cheapest entrance per ID and breaking rank ties by unsigned ID. Device bindings and the 32,768-command budget bound query batches, and rankings are provisional until convergence.',
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['route'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology',
        required: true,
        description: 'Directed CSR with nonnegative travel costs.'
      },
      {
        name: 'queryNodes',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'One origin node per query row.'
      },
      {
        name: 'poiNodes',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Destination nodes for 1–64 POI rows.'
      },
      {
        name: 'poiIds',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Stable POI IDs, aligned with entrances.'
      },
      {
        name: 'neighborCount',
        type: 'number | undefined',
        default: '1',
        description: 'Rank slots per query, 1–16.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '64',
        description: 'Maximum traversal rounds per batch, 1–1024.'
      },
      {
        name: 'activeIterations',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'One-word per-frame round budget, clamped to maximumIterations.'
      },
      {
        name: 'output',
        type: 'GPUNetworkNearestPOIsOutput',
        required: true,
        description: 'Caller-owned query-major rank columns and scalar status views.'
      }
    ],
    outputs: [
      {
        name: 'poiRows',
        type: "GraphDataView<'uint32'>",
        description: 'Input row of the winning entrance, or 0xffffffff.'
      },
      {
        name: 'poiIds',
        type: "GraphDataView<'uint32'>",
        description: 'Application ID of each ranked POI, or 0xffffffff.'
      },
      {
        name: 'costs',
        type: "GraphDataView<'float32'>",
        description: 'Directed travel cost, or infinity for an empty rank.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for each populated rank.'
      },
      {
        name: 'status.converged',
        type: "GraphDataView<'uint32'>",
        description: 'One when every query batch converged.'
      },
      {
        name: 'status.iterationCount',
        type: "GraphDataView<'uint32'>",
        description: 'Sum of traversal rounds with work across batches.'
      },
      {
        name: 'status.iterationLimitReached',
        type: "GraphDataView<'uint32'>",
        description: 'One when any batch exhausted its budget before convergence.'
      }
    ],
    example: `import {GPUNetworkNearestPOIs} from '@luma-contributors/analysis/gpu-network';

// Rank columns have queryNodes.length * 3 rows. Status views have one row.
graph.add(new GPUNetworkNearestPOIs({
  topology,
  queryNodes,
  poiNodes,
  poiIds: applicationIds,
  neighborCount: 3,
  output: {
    poiRows: rankedRows, poiIds: rankedIds, costs, validity,
    status: {converged, iterationCount, iterationLimitReached}
  }
}));`,
    preview: {
      kind: 'network',
      caption: 'Colored dots mark the ranked POI entrances.',
      seed: 4334
    },
    related: ['network-service-areas', 'network-reachability', 'network-cost-matrix'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'network-isochrones',
    symbol: 'GPUNetworkIsochrones',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network isochrones',
    summary:
      'Turns network travel costs into contoured isochrone polygons, or the outline of reached cells.',
    explanation:
      'Best when you need drawable travel-time areas, not per-node costs. Edge-interpolated costs are splatted to a raster and contoured into bands. Feed it costs from reachability or service areas.',
    dataTypes: {input: ['network'], output: ['polygons', 'raster']},
    useCases: ['route', 'transform'],
    domains: ['transport', 'urban', 'cartography'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology & {nodePositions}',
        required: true,
        description: 'CSR network with node positions.'
      },
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-node costs from reachability.'
      },
      {
        name: 'costBreaks',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Band edges for the contours.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame extent, break count and buffer radius.'
      },
      {
        name: 'raster',
        type: 'GPUNetworkIsochronesRaster | undefined',
        description: 'Splat raster size and its triangle outputs.'
      },
      {
        name: 'cellOutline',
        type: 'GPUNetworkIsochronesCellOutline | undefined',
        description: 'Outline rings of reached cells instead of a raster.'
      },
      {
        name: 'assignments',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional facility labels to isolate per-facility areas.'
      },
      {
        name: 'output',
        type: 'GPUNetworkIsochronesOutput | undefined',
        description: 'Convergence status.'
      }
    ],
    outputs: [
      {
        name: 'raster.output.triangles',
        type: 'GraphDataView<"float32x2">',
        description: 'Isoband triangle vertices, three per triangle.'
      },
      {
        name: 'raster.output.triangleBands',
        type: 'GraphDataView<"uint32">',
        description: 'Cost band of each triangle.'
      },
      {
        name: 'cellOutline',
        type: 'GPUNetworkIsochronesCellOutline',
        description: 'Outline of the reached cells, when requested instead of a raster.'
      },
      {
        name: 'status',
        type: '{converged?}',
        description: 'Optional flag: 1 when label propagation finished.'
      }
    ],
    example: `import {
  GPUNetworkIsochrones, getGPUNetworkIsochronesParameterValues
} from '@luma-contributors/analysis/gpu-network';

// topology, costs (from GPUNetworkReachability) and output views live on \`graph\`
graph.add(new GPUNetworkIsochrones({
  topology, costs,
  costBreaks: costBreaks.importToGraph(graph),
  parameters: parameters.importToGraph(graph),
  raster: {width: 256, height: 256, output: {triangles, triangleBands, status: {count, overflow}}}
}));
// parameters: getGPUNetworkIsochronesParameterValues({breakCount: 4, extent, bufferRadius: 50})`,
    preview: {
      kind: 'isochrones',
      caption: 'Nested travel-time polygons around the origin.',
      seed: 4303
    },
    related: ['network-reachability', 'network-service-areas', 'drive-time-catchment'],
    lensScenario: 'gpu-network.network-isochrones',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-cost-matrix',
    symbol: 'GPUNetworkCostMatrix',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network cost matrix',
    summary:
      'Bounded many-to-all shortest-path cost matrix: one search per row over a directed network.',
    explanation:
      'Builds origin-destination costs for accessibility, allocation or disruption studies. Each row runs one search from its start nodes, optionally cut off by cost. Keep the matrix on the GPU and feed accessibility directly.',
    dataTypes: {input: ['network'], output: ['table']},
    useCases: ['route'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology',
        description: 'Exact-size CSR or nodedTopology with a sourceComplete destination.'
      },
      {
        name: 'startNodes',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Start nodes, grouped into rows.'
      },
      {
        name: 'startsPerRow',
        type: 'number | undefined',
        default: '1',
        description: 'Start nodes per matrix row.'
      },
      {
        name: 'startCosts',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Optional head-start cost per start node.'
      },
      {
        name: 'targetNodes',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Restrict columns to these nodes.'
      },
      {
        name: 'costLimit',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Stop expanding beyond this cost.'
      },
      {name: 'laneCount', type: 'number | undefined', description: 'Rows searched concurrently.'},
      {
        name: 'output',
        type: 'GPUNetworkCostMatrixOutput',
        required: true,
        description: 'Costs and optional status. Noded input requires status.sourceComplete.'
      }
    ],
    outputs: [
      {
        name: 'costs',
        type: "GraphDataView<'float32'>",
        description: 'Row-major rows x columns costs; Infinity when unreached.'
      },
      {
        name: 'status.converged',
        type: "GraphDataView<'uint32'>",
        description: '1 when every routing search converged.'
      },
      {
        name: 'status.sourceComplete',
        type: "GraphDataView<'uint32'>",
        description: 'Certifies the source network build. Required for nodedTopology.'
      }
    ],
    example: `import {GPUNetworkCostMatrix} from '@luma-contributors/analysis/gpu-network';

// Allocate separate one-word uint32 views for converged and sourceComplete.
// With exact-size CSR, pass topology and use status: {converged}.
graph.add(new GPUNetworkCostMatrix({
  nodedTopology: noding.outputTopology,
  startNodes: origins.importToGraph(graph),
  costLimit: costLimit.importToGraph(graph),
  targetNodes: destinations.importToGraph(graph),
  maximumIterations: 64,
  output: {costs, status: {converged, sourceComplete}}
}));`,
    preview: {
      kind: 'network',
      caption: 'Many origins, one search each, costs to every node.',
      seed: 4304
    },
    related: [
      'network-accessibility',
      'network-cost-weights',
      'network-reachability',
      'network-cost-table'
    ],
    lensScenario: 'gpu-network.network-cost-matrix',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-stop-tour',
    symbol: 'GPUNetworkStopTour',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Fixed-end stop ordering',
    summary: 'Orders stops on a directed cost matrix with the first and last stops held fixed.',
    explanation:
      'Use a compact square matrix with matching stop axes. Exact subset search supports 2–12 GPU stops. Explicit 2-opt supports 2–128 stops and 0–16 passes, with a default of eight.',
    interpretation: {
      summary: 'Reconstruct a selected leg with addNetworkStopTourLegPathRecipe.',
      cautions: [
        {
          text: '2-opt rescans each directed reversal and can stop at a local optimum. Both modes are subject to device storage limits.'
        },
        {
          text: 'The matrix supplies direction and optional search evidence. Supplied matrix convergence and source completeness must be one, and a supplied matrix iteration-limit flag must be zero.'
        },
        {
          text: 'For host-resident costs, use computeNetworkStopTourOnCPU, which caps exact mode at 16 stops and 2-opt at 65,535 stops and 4,294,967,295 passes.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['route'],
    domains: ['transport'],
    params: [
      {
        name: 'matrix',
        type: 'GPUNetworkCostMatrixResult',
        required: true,
        description: 'One start per row, matching start and target axes, no startRows map.'
      },
      {
        name: 'stopIds',
        type: 'GraphDataView<"uint32">',
        description: 'Optional application IDs, one per matrix row. Defaults to CSR node rows.'
      },
      {
        name: 'method',
        type: 'GPUNetworkStopTourMethod',
        default: "'exact'",
        description: 'Exact subset search or bounded directed 2-opt.'
      },
      {
        name: 'initialOrder',
        type: 'GraphDataView<"uint32">',
        description: '2-opt only. Fixed-end permutation of stop rows, defaulting to matrix order.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '8 in 2-opt',
        description: '2-opt only. Zero to 16 reversal passes, counting a final unsuccessful pass.'
      },
      {
        name: 'output',
        type: 'GPUNetworkStopTourOutput',
        required: true,
        description: 'Separate views for order, cost, validity and five status words.'
      }
    ],
    outputs: [
      {name: 'stopRows', type: "GraphDataView<'uint32'>", description: 'Ordered matrix rows.'},
      {name: 'stopNodes', type: "GraphDataView<'uint32'>", description: 'Ordered CSR node rows.'},
      {
        name: 'sourceStopIds',
        type: "GraphDataView<'uint32'>",
        description: 'Ordered caller IDs or CSR node rows.'
      },
      {
        name: 'cost',
        type: "GraphDataView<'float32'>",
        description: 'Total directed cost rounded once to float32.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a feasible tour. An absent tour fills order columns with 0xffffffff.'
      },
      {
        name: 'status',
        type: 'GPUNetworkStopTourStatus',
        description: 'Completeness, convergence, iterations, budget exhaustion and approximation.'
      }
    ],
    example: `import {GPUNetworkStopTour} from '@luma-contributors/analysis/gpu-network';

// matrix was added to graph with the same ordered stop nodes on both axes.
graph.add(new GPUNetworkStopTour({matrix: matrix.result, output: tourOutput}));`,
    preview: {
      kind: 'network',
      caption: 'Five stops with asymmetric costs. Probe a stop to see its next directed leg.',
      seed: 4361
    },
    related: ['network-cost-matrix', 'network-reachability', 'network-point-routing'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'network-cost-table',
    symbol: 'GPUNetworkCostTable',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network cost table',
    summary:
      'Precomputes a bounded all-pairs cost table of a static network, as a sparse CSR of reachable pairs.',
    explanation:
      'A fast lookup for map matching and repeated routing on a fixed network. Every node searches out to the cost limit. Reachable targets are stored sparsely, with overflow reported on the GPU.',
    dataTypes: {input: ['network'], output: ['table']},
    useCases: ['route', 'index'],
    domains: ['transport'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology',
        required: true,
        description: 'CSR network: offsets, neighbors, per-edge cost.'
      },
      {
        name: 'costLimit',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Radius of every search (one-row view).'
      },
      {name: 'laneCount', type: 'number | undefined', description: 'Searches run concurrently.'},
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        description: 'Round budget per batch.'
      },
      {
        name: 'localIterations',
        type: 'number | undefined',
        default: '16',
        description: 'Hops chained per round.'
      },
      {
        name: 'output',
        type: 'GPUNetworkCostTableOutput',
        required: true,
        description: 'offsets, targets, costs and overflow status.'
      }
    ],
    outputs: [
      {
        name: 'offsets',
        type: "GraphDataView<'uint32'>",
        description: 'Row offsets into targets and costs.'
      },
      {
        name: 'targets',
        type: "GraphDataView<'uint32'>",
        description: 'Reachable target node per entry.'
      },
      {name: 'costs', type: "GraphDataView<'float32'>", description: 'Cost per entry.'},
      {
        name: 'status.overflow',
        type: "GraphDataView<'uint32'>",
        description: '1 when the table capacity was exceeded.'
      }
    ],
    example: `import {GPUNetworkCostTable} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkCostTable({
  topology,
  costLimit: radius.importToGraph(graph),
  maximumIterations: 48,
  output: {offsets, targets, costs, status: {overflow, converged}}
}));`,
    preview: {
      kind: 'network',
      caption: 'Every node keeps the costs to its nearby nodes.',
      seed: 4305
    },
    related: ['network-cost-matrix', 'map-matching'],
    lensScenario: 'gpu-network.network-cost-table',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-cost-weights',
    symbol: 'GPUNetworkCostWeights',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network cost weights',
    summary:
      'Converts network costs into spatial weights with distance decay, so any weights-based tool runs on a network.',
    explanation:
      'Runs Moran, Gi* or smoothing with network travel time instead of straight-line distance. It reads a cost matrix or reachability result and writes CSR weights. Decay shape and cutoff come from the per-frame parameters.',
    dataTypes: {input: ['network'], output: ['spatial-weights']},
    useCases: ['relate', 'find-patterns'],
    domains: ['spatial-statistics', 'transport'],
    params: [
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Network costs from a cost matrix.'
      },
      {name: 'rowCount', type: 'number | undefined', description: 'Number of origin rows.'},
      {
        name: 'columns',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional column node ids.'
      },
      {
        name: 'orientation',
        type: '"rows" | "columns" | undefined',
        description: 'Whether costs are laid out by rows or columns.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame decay kind, scale and cutoff.'
      },
      {
        name: 'output',
        type: 'GPUNetworkCostWeightsOutput',
        required: true,
        description: 'CSR weights: offsets, neighbors, weights.'
      }
    ],
    outputs: [
      {name: 'offsets', type: "GraphDataView<'uint32'>", description: 'CSR row offsets.'},
      {
        name: 'neighbors',
        type: "GraphDataView<'uint32'>",
        description: 'Neighbor index per entry.'
      },
      {name: 'weights', type: "GraphDataView<'float32'>", description: 'Decayed weight per entry.'},
      {
        name: 'distances',
        type: "GraphDataView<'float32'>",
        description: 'Network cost per entry (optional).'
      },
      {
        name: 'status.overflow',
        type: "GraphDataView<'uint32'>",
        description: '1 when capacity was exceeded.'
      }
    ],
    example: `import {GPUNetworkCostWeights} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkCostWeights({
  costs: matrixCosts,
  rowCount: originCount,
  parameters: decayParameters.importToGraph(graph),
  output: {offsets, neighbors, weights, status: {overflow, requiredCount}}
}));
// then pass {offsets, neighbors, weights} wherever GPUSpatialWeights are read`,
    preview: {
      kind: 'spatial-weights',
      caption: 'Neighbors by travel time, weighted by decay.',
      seed: 4306
    },
    related: ['network-cost-matrix', 'network-accessibility'],
    lensScenario: 'gpu-network.network-cost-weights',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'terrain-edge-costs',
    symbol: 'GPUTerrainEdgeCosts',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Terrain edge costs',
    summary:
      'Drapes lines, rings and network edges on a height raster and measures two-way walking times.',
    explanation:
      'Use an axis-aligned band of calibrated metre heights in the same planar metre frame as the lines. Choose one closure mode per call. Pair `edgeParts` with `output.weights` to publish walking costs in directed CSR order.',
    interpretation: {
      summary: 'Read the densified profile and use `lineValidity` to identify resolved geometry.',
      cautions: [
        {
          text: 'Float32 spacing, the cap of 1,024 pieces per segment by default and separate device-bounded output buffers limit resolution.'
        },
        {
          text: 'Missing samples and truncated parts leave summaries unresolved. Extreme walking times can block either direction independently.'
        }
      ]
    },
    dataTypes: {input: ['lines', 'terrain'], output: ['lines', 'table']},
    useCases: ['measure', 'route'],
    domains: ['transport'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed planar metre XY relative to the sampling origin.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed part offsets from zero through the input vertex count.'
      },
      {
        name: 'edgeParts',
        type: "GraphDataView<'uint32x2'>",
        description: 'Optional CSR rows of [part, direction], paired with output.weights.'
      },
      {
        name: 'sourceFeatureRows',
        type: "GraphDataView<'uint32'>",
        description: 'Optional feature row per part, shared by rings of a polygon.'
      },
      {
        name: 'grid',
        type: 'GPURasterMetadata',
        required: true,
        description: 'Axis-aligned grid with declared horizontal metre units if it has a CRS.'
      },
      {
        name: 'elevation',
        type: 'GPURasterBand',
        required: true,
        description: 'Raster band with calibrated heights in metres and optional validity.'
      },
      {
        name: 'closedLines',
        type: 'boolean',
        default: 'false',
        description: 'Close every part implicitly to measure polygon ring boundaries.'
      },
      {
        name: 'segmentizeParameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed maximumSegmentLength in metres.'
      }
    ],
    moreRequired: ['samplingParameters', 'output'],
    outputs: [
      {
        name: 'positions, lineOffsets',
        type: "GPUTerrainEdgeCostsOutput['positions' | 'lineOffsets']",
        description: 'Densified XY below status.vertexCount and clamped part offsets.'
      },
      {
        name: 'elevations, validity',
        type: "GPUTerrainEdgeCostsOutput['elevations' | 'validity']",
        description: 'Calibrated heights in metres and a mask of finite samples. Gaps are NaN.'
      },
      {
        name: 'segmentGrades',
        type: "GraphDataView<'float32'>",
        description: 'Signed grade of the outgoing sampled leg, or NaN when unresolved.'
      },
      {
        name: 'sourceEdgeRows, sourcePartRows, sourceFeatureRows',
        type: "GraphDataView<'uint32'>",
        description: 'Source vertex per sample, and original part and feature rows per summary.'
      },
      {
        name: 'horizontalLength, length3D',
        type: "GraphDataView<'float32'>",
        description: 'Planar leg and 3D chord sums in metres per part, or NaN when unresolved.'
      },
      {
        name: 'ascent, descent, grade, lineValidity',
        type: "GPUTerrainEdgeCostsOutput['ascent' | 'descent' | 'grade' | 'lineValidity']",
        description: 'Metres gained and lost, net rise over run and a mask of resolved geometry.'
      },
      {
        name: 'forwardCosts, reverseCosts, weights',
        type: "GPUTerrainEdgeCostsOutput['forwardCosts' | 'reverseCosts' | 'weights']",
        description: 'Two-way Tobler seconds and optional CSR weights. Infinity closes a direction.'
      },
      {
        name: 'status',
        type: 'GPUTerrainEdgeCostsStatus',
        description: 'Part and vertex counts, overflow, approximation and completeness.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPUNetworkTopology} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTerrainEdgeCosts,
  type GPUTerrainEdgeCostsProps
} from '@luma-contributors/analysis/gpu-network';

declare const graph: GPUCommandGraph;
declare const props: GPUTerrainEdgeCostsProps;
declare const csr: Omit<GPUNetworkTopology, 'weights'>;

// Supply directed polylines in the same order as the CSR edge slots.
graph.add(new GPUTerrainEdgeCosts(props));
const weightedTopology: GPUNetworkTopology = {
  ...csr,
  weights: props.output.forwardCosts
};
// Carry props.output.status.complete into the downstream routing certificate.`,
    preview: {
      kind: 'terrain',
      caption: 'Drag a line endpoint to compare walking times on an original synthetic ramp.'
    },
    related: ['line-segmentize', 'raster-sampling', 'network-cost-matrix'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'network-accessibility',
    symbol: 'GPUNetworkAccessibility',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network accessibility',
    summary:
      'Scores per-origin accessibility from a cost matrix: cumulative opportunities, gravity and catchment ratios.',
    explanation:
      'Counts how many jobs, clinics or parks each origin can reach. It reads a retained cost matrix and a per-frame threshold. Cumulative, gravity and floating-catchment scores can be written in one pass.',
    dataTypes: {input: ['table', 'network'], output: ['table']},
    useCases: ['route', 'summarize'],
    domains: ['urban', 'demographics', 'transport'],
    params: [
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Cost matrix from GPUNetworkCostMatrix.'
      },
      {
        name: 'orientation',
        type: '"opportunity-rows" | "origin-rows" | undefined',
        description: 'Matrix layout: opportunity-rows or origin-rows.'
      },
      {
        name: 'opportunityWeights',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Opportunities (jobs, beds) per destination.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame threshold and gravity decay.'
      },
      {
        name: 'cumulative',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Output: opportunities within the threshold.'
      },
      {
        name: 'gravity',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Output: distance-decayed opportunities.'
      },
      {
        name: 'catchment',
        type: 'GPUNetworkAccessibilityCatchment | undefined',
        description: 'Optional floating-catchment ratios with demand.'
      }
    ],
    outputs: [
      {
        name: 'cumulative',
        type: "GraphDataView<'float32'>",
        description: 'Opportunities reachable within the threshold.'
      },
      {
        name: 'gravity',
        type: "GraphDataView<'float32'>",
        description: 'Gravity-weighted accessibility score.'
      },
      {
        name: 'catchment.output',
        type: "GraphDataView<'float32'>",
        description: 'Catchment-ratio accessibility (optional).'
      }
    ],
    example: `import {GPUNetworkAccessibility} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkAccessibility({
  costs: matrix.costs,
  opportunityWeights: jobs.importToGraph(graph),
  parameters: parameters.importToGraph(graph),
  cumulative,
  gravity
}));
// parameters: getGPUNetworkAccessibilityParameterValues({...}) holds the threshold and decay`,
    preview: {kind: 'hotspots', caption: 'Origins that reach many opportunities glow.', seed: 4307},
    related: [
      'network-cost-matrix',
      'catchment-accessibility',
      'facility-scenario',
      'network-disruption'
    ],
    lensScenario: 'gpu-network.network-accessibility',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'catchment-accessibility',
    symbol: 'GPUCatchmentAccessibility',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Catchment accessibility (2SFCA)',
    summary:
      'Two-step and three-step floating catchment accessibility on any spatial weights, Euclidean or network.',
    explanation:
      'Measures healthcare or service access while accounting for competing demand. Step one computes supply-to-demand ratios per facility; step two sums the ratios each demand location can reach. Weights decide what counts as reachable.',
    dataTypes: {input: ['table', 'spatial-weights'], output: ['table']},
    useCases: ['route', 'summarize'],
    domains: ['demographics', 'urban'],
    params: [
      {
        name: 'method',
        type: 'GPUCatchmentMethod',
        required: true,
        description: 'Which catchment method to run.'
      },
      {
        name: 'supply',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Capacity per facility (beds, doctors).'
      },
      {
        name: 'demand',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Demand per location (population).'
      },
      {
        name: 'facilityWeights',
        type: 'GPUSpatialWeights',
        required: true,
        description: 'Spatial weights from each facility to demand.'
      },
      {
        name: 'demandWeights',
        type: 'GPUSpatialWeights | undefined',
        description: 'Weights from each demand location to facilities.'
      },
      {
        name: 'output',
        type: 'GPUCatchmentAccessibilityOutput',
        required: true,
        description: 'accessibility plus optional ratios and facility counts.'
      }
    ],
    outputs: [
      {
        name: 'accessibility',
        type: "GraphDataView<'float32'>",
        description: 'Accessibility score per demand location.'
      },
      {
        name: 'ratios',
        type: "GraphDataView<'float32'>",
        description: 'Supply-to-demand ratio per facility (optional).'
      },
      {
        name: 'reachableFacilities',
        type: "GraphDataView<'uint32'>",
        description: 'Facilities within reach (optional).'
      }
    ],
    example: `import {GPUCatchmentAccessibility} from '@luma-contributors/analysis/gpu-spatial-analysis';

graph.add(new GPUCatchmentAccessibility({
  method: '2sfca',
  supply: beds.importToGraph(graph),
  demand: population.importToGraph(graph),
  facilityWeights,
  output: {accessibility, ratios}
}));
// facilityWeights: GPUSpatialWeights, e.g. from GPUNetworkCostWeights`,
    preview: {
      kind: 'hotspots',
      caption: 'Access drops where many people share few facilities.',
      seed: 4308
    },
    related: ['network-accessibility', 'huff-trade-areas', 'network-cost-weights'],
    lensScenario: 'gpu-spatial-analysis.catchment-accessibility',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'accessibility-inverse',
    symbol: 'GPUAccessibilityInverse',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Accessibility inverse',
    summary: 'Estimates facility locations from sampled planar distances to the nearest facility.',
    explanation:
      'Fits up to 16 sites from caller-supplied starting locations using a smooth nearest-distance model and bounded Adam updates. Check the final RMSE, iteration status and local rank before interpreting a fit. Distance-field observations retain seed cell centers, and distinct location sets can explain the same samples.',
    interpretation: {
      summary: 'Fitted coordinates stay in the same order as the starting sites.',
      cautions: [{text: 'A low RMSE can occur at several different solutions.'}]
    },
    dataTypes: {input: ['points', 'table'], output: ['points', 'table']},
    useCases: ['model', 'route'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Planar coordinates for up to 16,384 observations.'
      },
      {
        name: 'observedAccessibility',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One nonnegative distance per sampled location.'
      },
      {
        name: 'initialFacilities',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Starting locations for one to 16 facilities.'
      },
      {
        name: 'mask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero keeps an observation.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Packed temperature, smoothing, learning rate and RMSE tolerance.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext | undefined',
        description: 'Native planar Euclidean coordinate context.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '128',
        description: 'Adam update budget between zero and 512.'
      },
      {
        name: 'output',
        type: 'GPUAccessibilityInverseOutput',
        required: true,
        description: 'Separate fitted-coordinate, loss, validity and status views.'
      }
    ],
    outputs: [
      {
        name: 'facilities',
        type: "GraphDataView<'float32x2'>",
        description: 'Fitted coordinates in starting facility order.'
      },
      {
        name: 'gradients',
        type: "GraphDataView<'float32x2'>",
        description: 'Final loss gradient for each pair of coordinates.'
      },
      {
        name: 'residual',
        type: "GraphDataView<'float32'>",
        description: 'Final RMSE in the coordinate unit.'
      },
      {
        name: 'lossHistory',
        type: "GraphDataView<'float32'>",
        description: 'Half mean squared errors from the initial to the final iterate.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a valid final fit.'
      },
      {
        name: 'status',
        type: 'GPUAccessibilityInverseStatus',
        description: 'Convergence, iteration budget, rejected rows and local rank diagnostics.'
      }
    ],
    example: `import {
  getGPUAccessibilityInverseParameterValues, GPUAccessibilityInverse
} from '@luma-contributors/analysis/gpu-spatial-analysis';

parameterBuffer.write(getGPUAccessibilityInverseParameterValues({
  temperature: 5, distanceSmoothing: 0.1, learningRate: 0.2, lossTolerance: 0.1
}));
graph.add(new GPUAccessibilityInverse({
  positions,
  observedAccessibility,
  initialFacilities,
  parameters: parameterBuffer.importToGraph(graph),
  maximumIterations: 64,
  output: {facilities, gradients, residual, lossHistory, validity, status}
}));
// The caller provides disjoint output views and 65 loss history slots.`,
    preview: {
      kind: 'interpolation',
      caption: 'Synthetic distances, starting sites, fitted sites and loss by Adam update.',
      seed: 4319
    },
    related: ['straight-line-catchments-recipe', 'distance-field', 'location-allocation'],
    reference: 'api/gpu-spatial-analysis/operators-accessibility',
    maturity: 'experimental'
  },
  {
    id: 'huff-trade-areas',
    symbol: 'GPUHuffTradeAreas',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Huff trade areas',
    summary: 'Huff gravity-model probabilities that each demand location patronises each facility.',
    explanation:
      'Best for retail and service market areas where attractive, nearby facilities win more customers. The probability is attractiveness over distance decay, normalized across competing facilities. The most likely facility becomes the trade area.',
    dataTypes: {input: ['points', 'spatial-weights'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['urban', 'demographics'],
    params: [
      {
        name: 'attractiveness',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Attractiveness per facility (size, rating).'
      },
      {
        name: 'demandWeights',
        type: 'GPUSpatialWeights',
        required: true,
        description: 'Weights from demand locations to facilities.'
      },
      {
        name: 'facilityWeights',
        type: 'GPUSpatialWeights | undefined',
        description: 'Optional facility-side weights for expected demand.'
      },
      {
        name: 'demand',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Demand per location, for expected demand totals.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Per-frame exponents.'
      },
      {
        name: 'output',
        type: 'GPUHuffTradeAreasOutput',
        required: true,
        description: 'tradeArea plus optional probabilities.'
      }
    ],
    outputs: [
      {
        name: 'tradeArea',
        type: "GraphDataView<'uint32'>",
        description: 'Most likely facility per demand location.'
      },
      {
        name: 'probabilities',
        type: "GraphDataView<'float32'>",
        description: 'Patronage probability per entry (optional).'
      },
      {
        name: 'tradeAreaProbability',
        type: "GraphDataView<'float32'>",
        description: 'Probability of the winning facility (optional).'
      },
      {
        name: 'expectedDemand',
        type: "GraphDataView<'float32'>",
        description: 'Expected demand per facility (optional).'
      }
    ],
    example: `import {GPUHuffTradeAreas} from '@luma-contributors/analysis/gpu-spatial-analysis';

graph.add(new GPUHuffTradeAreas({
  attractiveness: storeSize.importToGraph(graph),
  demandWeights,
  demand: households.importToGraph(graph),
  parameters: parameters.importToGraph(graph),
  output: {tradeArea, probabilities, expectedDemand}
}));`,
    preview: {
      kind: 'polygon-overlay',
      caption: 'Overlapping trade areas split by attractiveness and distance.',
      seed: 4309
    },
    related: ['catchment-accessibility', 'network-service-areas'],
    lensScenario: 'gpu-spatial-analysis.huff-trade-areas',
    reference: 'api/gpu-spatial-analysis/operators-accessibility',
    maturity: 'stable'
  },
  {
    id: 'location-allocation',
    symbol: 'GPULocationAllocation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Location allocation',
    summary:
      'Deterministic p-median, maximum-coverage and set-covering facility selection over a caller-owned cost matrix.',
    explanation:
      'Chooses where to put facilities so demand is served well. It starts from a greedy pick and improves it with swaps, all on the GPU. Choose the objective with `operation`.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'operation',
        type: 'GPULocationAllocationOperation',
        required: true,
        description: 'Objective: p-median, maximum coverage or set covering.'
      },
      {
        name: 'costs',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Dense demand x facility cost matrix.'
      },
      {
        name: 'sparseCosts',
        type: 'GPULocationAllocationSparseCosts | undefined',
        description: 'Sparse alternative to the dense matrix.'
      },
      {
        name: 'facilityCount',
        type: 'number',
        required: true,
        description: 'Number of candidate facilities.'
      },
      {
        name: 'maximumFacilityCount',
        type: 'number',
        required: true,
        description: 'Number of facilities to select.'
      },
      {
        name: 'demandWeights',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Weight per demand point.'
      },
      {
        name: 'maximumSwapIterations',
        type: 'number | undefined',
        description: 'Swap improvement rounds.'
      },
      {
        name: 'coverageDistance',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Coverage radius for coverage objectives.'
      }
    ],
    outputs: [
      {
        name: 'selectedFacilities',
        type: "GraphDataView<'uint32'>",
        description: 'Chosen facility indices.'
      },
      {
        name: 'assignments',
        type: "GraphDataView<'uint32'>",
        description: 'Facility assigned to each demand point.'
      },
      {
        name: 'assignedCosts',
        type: "GraphDataView<'float32'>",
        description: 'Cost to the assigned facility (optional).'
      },
      {name: 'objective', type: "GraphDataView<'float32'>", description: 'Final objective value.'},
      {name: 'status', type: "GraphDataView<'uint32'>", description: 'Result status code.'}
    ],
    example: `import {GPULocationAllocation} from '@luma-contributors/analysis/gpu-spatial-analysis';

graph.add(new GPULocationAllocation({
  operation: 'p-median',
  costs: matrix.costs,
  facilityCount: 40,
  maximumFacilityCount: 5,
  demandWeights: population.importToGraph(graph),
  maximumSwapIterations: 20,
  output: {selectedFacilities, assignments, objective, status}
}));`,
    preview: {
      kind: 'point-clusters',
      caption: 'Five sites chosen; demand joins its nearest one.',
      seed: 4310
    },
    related: [
      'bounded-facility-allocation',
      'network-facility-optimization',
      'network-service-areas',
      'network-cost-matrix'
    ],
    lensScenario: 'gpu-spatial-analysis.location-allocation',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'sparse-facility-location',
    symbol: 'GPUSparseFacilityLocation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Sparse facility location',
    summary:
      'Selects a fixed number of facilities to serve weighted demand within a planar cutoff.',
    explanation:
      'Use small cutoffs when each site can reach only nearby demand. Maximum coverage maximizes served weight, while cutoff p-median then minimizes weighted distance on that served subset. Greedy starts and bounded swaps give a heuristic solution.',
    dataTypes: {input: ['points', 'table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'candidatePositions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Planar candidate facility positions.'
      },
      {
        name: 'demandPositions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Planar demand positions in the same coordinate frame.'
      },
      {
        name: 'demandWeights',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One finite weight in [0, 2^39] per demand row.'
      },
      {
        name: 'gridSize',
        type: 'readonly [number, number]',
        required: true,
        description: 'Grid shape limits, at most 1,048,576 cells.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed bounds with normal float32 spans and a live cutoff distance.'
      },
      {
        name: 'objective',
        type: 'GPUSparseFacilityLocationObjective',
        required: true,
        description: 'Maximum coverage or cutoff p-median.'
      },
      {
        name: 'maximumFacilityCount',
        type: 'number',
        required: true,
        description: 'Number of sites to open, up to 64 and at most the candidate count.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '32',
        description: 'Swap budget per start, from 0 to 1,000 within graph and device limits.'
      }
    ],
    outputs: [
      {
        name: 'coverage',
        type: "GPUSparseFacilityLocationOutput['coverage']",
        description: 'Candidate-major radius CSR with distances, weights and capacity status.'
      },
      {
        name: 'selectedFacilities',
        type: "GraphDataView<'uint32'>",
        description: 'One open flag per candidate.'
      },
      {
        name: 'assignments',
        type: "GraphDataView<'uint32'>",
        description: 'Nearest open candidate within cutoff, or 0xffffffff.'
      },
      {
        name: 'assignedCosts',
        type: "GraphDataView<'float32'>",
        description: 'Euclidean distance to the assigned candidate, or +Infinity.'
      },
      {
        name: 'objective',
        type: "GraphDataView<'float32'>",
        description: 'Covered weight or weighted distance on served demand, by objective.'
      },
      {
        name: 'coveredWeight',
        type: "GraphDataView<'float32'>",
        description: 'Total demand weight assigned to open sites.'
      },
      {
        name: 'status',
        type: "GPUSparseFacilityLocationOutput['status']",
        description: 'Usability, approximation, invalid rows and local search progress.'
      }
    ],
    example: `import {
  GPUSparseFacilityLocation,
  getGPUSparseFacilityLocationParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';

parameterBuffer.write(getGPUSparseFacilityLocationParameterValues({
  bounds: [0, 0, 16000, 12000],
  cutoffDistance: 900
}));

graph.add(new GPUSparseFacilityLocation({
  candidatePositions,
  demandPositions,
  demandWeights,
  parameters,
  gridSize: [32, 32],
  objective: 'maximum-coverage',
  maximumFacilityCount: 5,
  maximumIterations: 8,
  output: {coverage, selectedFacilities, assignments, assignedCosts, objective, coveredWeight, status}
}));`,
    preview: {
      kind: 'point-clusters',
      caption: 'Large dots mark open sites. Gray demand is unserved.'
    },
    related: [
      'location-allocation',
      'bounded-facility-allocation',
      'network-facility-optimization'
    ],
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'experimental'
  },
  {
    id: 'bounded-facility-allocation',
    symbol: 'GPUBoundedFacilityAllocation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Bounded facility allocation',
    summary:
      'Scores up to 65,536 facility subsets for exact p-center or greedy capacitated p-median.',
    explanation:
      'Forward any routing cutoff as `costLimit`, since p-center exactly minimizes the max assigned cost for complete, unbounded travel costs. Capacitated p-median scores subsets by assigning each demand row to its nearest facility with enough capacity, so row order can change the demand-weighted sum. In capacitated mode the global-optimum word stays 0 even when `ports.status.complete` is 1.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'operation',
        type: '"p-center" | "capacitated-p-median"',
        required: true,
        description: "'p-center' or 'capacitated-p-median'."
      },
      {
        name: 'facilityCount',
        type: 'number',
        required: true,
        description: 'Number of candidate facilities.'
      },
      {name: 'selectCount', type: 'number', required: true, description: 'How many to select.'},
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Demand × facility. costsComplete = converged AND any supplied sourceComplete.'
      },
      {
        name: 'demand',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Demand per point.'
      },
      {
        name: 'capacities',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Capacity per facility.'
      },
      {
        name: 'output',
        type: 'GPUBoundedFacilityAllocationOutput',
        required: true,
        description: 'selectedFacilities, assignments, objective, status.'
      }
    ],
    outputs: [
      {
        name: 'selectedFacilities',
        type: "GraphDataView<'uint32'>",
        description: 'Facility selection flags for the best evaluated subset.'
      },
      {
        name: 'assignments',
        type: "GraphDataView<'uint32'>",
        description: 'Facility per demand point.'
      },
      {
        name: 'objective',
        type: "GraphDataView<'float32'>",
        description: 'Max assigned cost or demand-weighted sum. Infinity if any row is unassigned.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: '[unassigned demand count, valid-input flag, global-optimum certificate].'
      },
      {
        name: 'ports.status.complete',
        type: "GraphDataView<'uint32'> | undefined",
        description: 'Optional one-row certificate for valid inputs and complete, unbounded costs.'
      }
    ],
    example: `import {GPUBoundedFacilityAllocation} from '@luma-contributors/analysis/gpu-spatial-analysis';

graph.add(new GPUBoundedFacilityAllocation({
  operation: 'capacitated-p-median',
  facilityCount: 12,
  selectCount: 4,
  costs: costs.importToGraph(graph),
  demand: demand.importToGraph(graph),
  capacities: capacities.importToGraph(graph),
  output: {selectedFacilities, assignments, objective, status, ports: {status: {complete}}}
}));`,
    preview: {
      kind: 'point-clusters',
      caption: 'All subsets are scored to choose four sites.',
      seed: 4311
    },
    related: ['location-allocation', 'network-facility-optimization'],
    lensScenario: 'gpu-spatial-analysis.bounded-facility-allocation',
    reference: 'api/gpu-spatial-analysis/expansion-lenses',
    maturity: 'stable'
  },
  {
    id: 'robust-facility-choice',
    symbol: 'GPURobustFacilityChoice',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Robust facility choice',
    summary:
      'Compares supplied facility plans by minimax regret, upper-tail cost CVaR and expected cost.',
    explanation:
      'Supply costs for up to 2,047 decisions across up to 256 equally probable scenarios. Minimax regret compares each plan with the best plan in each scenario, while CVaR averages the costly tail at `alpha` and expected cost averages all scenarios. Lower scores win, with ties going to the earliest input decision.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'decisionCount',
        type: 'number',
        required: true,
        description: 'Number of supplied decisions, from 1 to 2,047.'
      },
      {
        name: 'scenarioCount',
        type: 'number',
        required: true,
        description: 'Number of equally probable scenarios, from 1 to 256.'
      },
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Decision-major costs. Zero or signed values of magnitude 2^-126 to 2^118.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One packed confidence level alpha in [0, 1).'
      },
      {
        name: 'costsComplete',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional upstream certificate. A supplied value of one certifies the costs.'
      },
      {
        name: 'output',
        type: 'GPURobustFacilityChoiceOutput',
        required: true,
        description: 'Caller-owned packed views for scores, decisions and status.'
      }
    ],
    outputs: [
      {
        name: 'scenarioMinimum',
        type: "GraphDataView<'float32'>",
        description: 'Lowest cost among the supplied decisions per scenario.'
      },
      {
        name: 'regrets',
        type: "GraphDataView<'float32'>",
        description: 'Cost minus the corresponding scenario minimum, in input order.'
      },
      {
        name: 'maximumRegret',
        type: "GraphDataView<'float32'>",
        description: 'Largest regret per decision.'
      },
      {
        name: 'conditionalValueAtRisk',
        type: "GraphDataView<'float32'>",
        description: 'Mean cost in the upper tail at alpha, per decision.'
      },
      {
        name: 'expectedCost',
        type: "GraphDataView<'float32'>",
        description: 'Mean cost across all scenarios per decision.'
      },
      {
        name: 'selectedDecisions',
        type: "GraphDataView<'uint32'>",
        description: 'Winner for each criterion in minimax regret, CVaR, expected cost order.'
      },
      {
        name: 'status',
        type: 'GPURobustFacilityChoiceStatus',
        description: 'One-word complete and invalidCount views.'
      }
    ],
    example: `import {
  getGPURobustFacilityChoiceParameterValues,
  GPURobustFacilityChoice
} from '@luma-contributors/analysis/gpu-spatial-analysis';

// alphaBuffer is a one-word float32 GPUParameterBuffer.
alphaBuffer.write(getGPURobustFacilityChoiceParameterValues(0.625));
graph.add(new GPURobustFacilityChoice({
  decisionCount: 3,
  scenarioCount: 4,
  costs, // float32 GraphDataView of 12 costs in decision-major order
  parameters: alphaBuffer.importToGraph(graph),
  output: {
    scenarioMinimum,
    regrets,
    maximumRegret,
    conditionalValueAtRisk,
    expectedCost,
    selectedDecisions,
    status: {complete, invalidCount}
  }
}));`,
    preview: {
      kind: 'histogram',
      caption: 'Three plans across four synthetic scenarios. Stars mark the winners.',
      seed: 4311
    },
    related: ['bounded-facility-allocation', 'location-allocation', 'facility-scenario'],
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'facility-scenario-evaluation',
    symbol: 'GPUFacilityScenarioEvaluation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Facility scenario evaluation',
    summary:
      'Scores fixed facility plans across demand or cost scenarios and returns the winning candidate IDs.',
    explanation:
      'Compare up to 2,047 fixed, uncapacitated plans across 256 equally probable scenarios. Demand mode allows 32 facilities, up to 8 selected per plan, 256 demand locations, and 1,048,576 plan × scenario × demand terms. The evaluator ranks expected cost, minimax regret and upper-tail CVaR when the input and feasible set support ranking.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'decisionCount',
        type: 'number',
        required: true,
        description: 'Number of supplied plans, from 1 to 2,047.'
      },
      {
        name: 'scenarioCount',
        type: 'number',
        required: true,
        description: 'Number of equally probable scenarios, from 1 to 256.'
      },
      {
        name: 'candidateIds',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'One opaque ID per plan. Earlier input rows win ties.'
      },
      {
        name: 'scenario',
        type: 'GPUFacilityScenarioCostSource | GPUFacilityScenarioDemandSource',
        required: true,
        description: 'Demand and finite travel use zero or positive normal float32 up to 2^59.'
      },
      {
        name: 'candidatesComplete',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional one-word upstream certificate. Only a value of one certifies.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One packed confidence level alpha in [0, 1).'
      },
      {
        name: 'output',
        type: 'GPUFacilityScenarioEvaluationOutput',
        required: true,
        description: 'Caller-owned views for costs, rankings, IDs and status.'
      }
    ],
    outputs: [
      {
        name: 'costs',
        type: "GraphDataView<'float32'>",
        description: 'Decision-major matrix. Finite costs have magnitude at most 2^118.'
      },
      {
        name: 'scenarioMinimum',
        type: "GraphDataView<'float32'>",
        description: 'Minimum eligible cost per scenario.'
      },
      {
        name: 'regrets',
        type: "GraphDataView<'float32'>",
        description: 'Decision-major difference from the scenario minimum.'
      },
      {
        name: 'maximumRegret',
        type: "GraphDataView<'float32'>",
        description: 'Maximum regret per decision.'
      },
      {
        name: 'conditionalValueAtRisk',
        type: "GraphDataView<'float32'>",
        description: 'Mean cost in the upper tail at alpha, per decision.'
      },
      {
        name: 'expectedCost',
        type: "GraphDataView<'float32'>",
        description: 'Mean cost across scenarios per decision.'
      },
      {
        name: 'selectedDecisions / selectedDecisionIds',
        type: "GraphDataView<'uint32'>",
        description: 'Winner rows and IDs in minimax regret, CVaR, expected cost order.'
      },
      {
        name: 'status',
        type: 'GPUFacilityScenarioEvaluationStatus',
        description: 'One-word complete, invalidCount and inputIncomplete views.'
      }
    ],
    example: `import {
  getGPURobustFacilityChoiceParameterValues,
  GPUFacilityScenarioEvaluation
} from '@luma-contributors/analysis/gpu-spatial-analysis';

// Demand and finite travel accept zero or positive normal float32 up to 2 ** 59.
// In supplied-cost mode, allowInfeasibleCosts: true preserves +Infinity exclusions.
alphaBuffer.write(getGPURobustFacilityChoiceParameterValues(0.625));
graph.add(new GPUFacilityScenarioEvaluation({
  decisionCount: 3, scenarioCount: 4, candidateIds,
  parameters: alphaBuffer.importToGraph(graph),
  scenario: {
    kind: 'demand', facilityCount: 3, selectCount: 2, demandCount: 4,
    selectedFacilities, travelCosts, demand
  },
  output: {
    costs, scenarioMinimum, regrets, maximumRegret, conditionalValueAtRisk, expectedCost,
    selectedDecisions, selectedDecisionIds,
    status: {complete, invalidCount, inputIncomplete}
  }
}));`,
    preview: {
      kind: 'histogram',
      caption: 'Four synthetic demand scenarios per plan. Stars mark the winning candidate IDs.',
      seed: 4311
    },
    related: ['robust-facility-choice', 'bounded-facility-allocation', 'facility-scenario'],
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'experimental'
  },
  {
    id: 'capacity-constrained-allocation',
    symbol: 'GPUCapacityConstrainedAllocation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Capacity-constrained allocation',
    summary: 'Assigns weighted planar demand to fixed facilities while targeting their capacities.',
    explanation:
      'Use it to divide demand among existing sites. The solver adjusts a power diagram until the loads meet tolerance or the update budget ends. Each demand point stays whole, so some targets may be infeasible.',
    dataTypes: {input: ['points', 'table'], output: ['table']},
    useCases: ['model'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'demandPositions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Planar demand coordinates.'
      },
      {
        name: 'demandMass',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Indivisible mass per demand point.'
      },
      {
        name: 'facilityPositions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Fixed facility coordinates in the demand frame.'
      },
      {
        name: 'capacities',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Target mass per facility. Zero disables a site.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Packed stepSize and relativeTolerance, which defaults to 0.001.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '64',
        description: 'Dual updates after the initial assignment. Range 0 to 128.'
      },
      {
        name: 'output',
        type: 'GPUCapacityConstrainedAllocationOutput',
        required: true,
        description: 'Separate caller-owned buffers for the result and status fields.'
      }
    ],
    outputs: [
      {
        name: 'facilityIds',
        type: "GraphDataView<'uint32'>",
        description: 'Assigned facility row per demand point.'
      },
      {
        name: 'achievedMass',
        type: "GraphDataView<'float32'>",
        description: 'Assigned mass summed per facility.'
      },
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Power weight per facility in squared coordinate units.'
      },
      {
        name: 'maximumRelativeCapacityError',
        type: "GraphDataView<'float32'>",
        description: 'Largest relative mass error among enabled facilities.'
      },
      {
        name: 'status',
        type: 'GPUCapacityConstrainedAllocationStatus',
        description: 'Five one-row validity, approximation and stopping diagnostics.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUCapacityConstrainedAllocation,
  getGPUCapacityConstrainedAllocationParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';

const parameterBuffer = new GPUParameterBuffer(device, {
  id: 'allocation-parameters', format: 'float32', length: 2,
  values: getGPUCapacityConstrainedAllocationParameterValues(1, 0.05)
});
graph.add(new GPUCapacityConstrainedAllocation({
  demandPositions, demandMass, facilityPositions, capacities,
  parameters: parameterBuffer.importToGraph(graph),
  maximumIterations: 64,
  output: {
    facilityIds, achievedMass, weights, maximumRelativeCapacityError,
    status: {iterationCount, converged, iterationLimitReached, validity, approximation}
  }
}));`,
    preview: {
      kind: 'point-clusters',
      caption: 'Two fixed facilities target a 25/75 split of synthetic demand.',
      seed: 4312
    },
    related: ['bounded-facility-allocation', 'location-allocation'],
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'experimental'
  },
  {
    id: 'network-facility-optimization',
    symbol: 'GPUNetworkFacilityOptimization',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network facility optimization',
    summary:
      'Exhaustive facility candidates evaluated in fixed-size GPU batches: capacitated p-median and backup coverage.',
    explanation:
      'Best for exact siting problems with capacities or backup coverage thresholds. Candidates are enumerated in batches so larger sets stay bounded. Cap the work with `maximumCandidates`.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'operation',
        type: '"capacitated-p-median" | "backup-coverage" | "p-dispersion"',
        required: true,
        description: "'capacitated-p-median', 'backup-coverage' and similar."
      },
      {
        name: 'facilityCount',
        type: 'number',
        required: true,
        description: 'Number of candidate facilities.'
      },
      {name: 'selectCount', type: 'number | undefined', description: 'How many to select.'},
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Demand x facility cost matrix.'
      },
      {
        name: 'demand',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Demand per point.'
      },
      {
        name: 'capacities',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Capacity per facility.'
      },
      {
        name: 'threshold',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Coverage cost threshold.'
      },
      {
        name: 'maximumCandidates',
        type: 'number | undefined',
        description: 'Upper bound on subsets examined.'
      }
    ],
    outputs: [
      {name: 'selectedFacilities', type: "GraphDataView<'uint32'>", description: 'Best subset.'},
      {
        name: 'assignments',
        type: "GraphDataView<'uint32'>",
        description: 'Facility per demand point.'
      },
      {name: 'objective', type: "GraphDataView<'float32'>", description: 'Objective value.'},
      {
        name: 'summary',
        type: "GraphDataView<'uint32'>",
        description: '[valid, feasibleIncumbent, enumerationComplete, examinedCandidates].'
      },
      {
        name: 'status',
        type: '{invalidCount?, iterationCount?, converged?, iterationLimitReached?}',
        description: 'Optional invalid-input and enumeration stopping diagnostics.'
      }
    ],
    example: `import {GPUNetworkFacilityOptimization} from '@luma-contributors/analysis/gpu-network';

// summary: a uint32 view with 4 rows; status: optional named diagnostic views.
graph.add(new GPUNetworkFacilityOptimization({
  operation: 'backup-coverage',
  facilityCount: 8,
  selectCount: 5,
  costs: costs.importToGraph(graph),
  demand: demand.importToGraph(graph),
  capacities: capacities.importToGraph(graph),
  threshold: threshold.importToGraph(graph),
  output: {selectedFacilities, assignments, objective, summary, status}
}));`,
    preview: {kind: 'point-clusters', caption: 'Pick sites that cover demand twice.', seed: 4312},
    related: ['bounded-facility-allocation', 'location-allocation'],
    lensScenario: 'gpu-network.network-facility-optimization',
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'stable'
  },
  {
    id: 'capacitated-p-median',
    symbol: 'GPUCapacitatedPMedian',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Capacitated p-median',
    summary:
      'Splits demand across capacitated facilities and reports a lower bound and optimality gap.',
    explanation:
      'Use fixed sites for fractional transportation or let the search choose `selectCount` sites. The certificate covers the supplied integer-encoded costs and quantities. Joint search can stop with an open gap or without an allocation.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'selectCount',
        type: 'number',
        required: true,
        description: 'Number of sites to open.'
      },
      {
        name: 'costs',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Demand-major unit costs. Use 0xffffffff for unreachable pairs.'
      },
      {
        name: 'demand',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Demand in quantity quanta, one value per row.'
      },
      {
        name: 'capacities',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Capacity in the same quantity quanta, one value per site.'
      },
      {
        name: 'fixedFacilities',
        type: 'GraphDataView<"uint32">',
        description: 'Optional fixed site mask with exactly selectCount flags set.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '12',
        description: 'Joint search rounds, from 1 to 32.'
      },
      {
        name: 'transport',
        type: '{maximumIterations?: number}',
        default: '{maximumIterations: 64}',
        description: 'Transportation augmentations per solve, from 0 to 256.'
      },
      {
        name: 'unsplitAssignments',
        type: 'GraphDataView<"uint32">',
        description: 'Optional unsplit incumbent to verify and use as the initial plan.'
      }
    ],
    outputs: [
      {
        name: 'selectedFacilities',
        type: "GraphDataView<'uint32'>",
        description: 'One selection flag per site for the best feasible plan.'
      },
      {
        name: 'allocation',
        type: "GraphDataView<'uint32'>",
        description: 'Assigned quantity by demand row and site.'
      },
      {
        name: 'objective',
        type: "GraphDataView<'uint32'>",
        description: 'Total cost of the best feasible split plan.'
      },
      {name: 'lowerBound', type: "GraphDataView<'uint32'>", description: 'Certified lower bound.'},
      {
        name: 'optimalityGap',
        type: "GraphDataView<'uint32'>",
        description: 'Objective minus lower bound. Zero certifies the split optimum.'
      },
      {
        name: 'unsplit',
        type: "{objective: GraphDataView<'uint32'>; optimalityGap: GraphDataView<'uint32'>}",
        description: 'Objective and gap for the supplied unsplit assignment, when feasible.'
      },
      {
        name: 'status',
        type: '{complete, invalidCount, iterationCount, converged, iterationLimitReached, approximation, inputIncomplete}',
        description: 'Seven 1-row uint32 views for proof, progress and input diagnostics.'
      }
    ],
    example: `import {GPUCapacitatedPMedian} from '@luma-contributors/analysis/gpu-network';

// All inputs and outputs are caller-owned graph views.
graph.add(new GPUCapacitatedPMedian({
  selectCount: 2,
  costs,
  demand,
  capacities,
  fixedFacilities,
  output: {
    selectedFacilities, allocation, objective, lowerBound, optimalityGap,
    status: {
      complete, invalidCount, iterationCount, converged,
      iterationLimitReached, approximation, inputIncomplete
    }
  }
}));`,
    preview: {
      kind: 'network',
      caption: 'Thicker links carry more demand to the open sites.',
      seed: 4312
    },
    related: ['network-facility-optimization', 'bounded-facility-allocation'],
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'experimental'
  },
  {
    id: 'facility-scenario',
    symbol: 'addFacilityScenarioRecipe',
    kind: 'recipe',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Facility scenario',
    summary:
      'Evaluates one live facility scenario against a reusable cost matrix: access, nearest facility and coverage.',
    explanation:
      'Best for what-if siting: toggle facilities in a mask and re-score without rebuilding the matrix. Everything is read per frame, so sliders and clicks need no recompile. Results include accessibility, nearest cost and covered demand.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['urban', 'demographics'],
    params: [
      {
        name: 'matrix',
        type: 'GPUNetworkCostMatrixResult',
        description:
          'Exactly one of matrix or costs: facility-row cost matrix with its certificate.'
      },
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        description:
          'Caller-certified complete costs, facility-major: facility * demandCount + demand'
      },
      {
        name: 'demand',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Demand per point.'
      },
      {
        name: 'supply',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Opportunity weight per facility.'
      },
      {
        name: 'facilityMask',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Nonzero entries mark facilities that are open.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame coverage and decay settings.'
      },
      {
        name: 'outputs',
        type: 'Partial<GPUFacilityScenarioOutput> | undefined',
        description: 'Any of the scenario output views.'
      }
    ],
    outputs: [
      {
        name: 'outputs',
        type: 'GPUFacilityScenarioOutput',
        description:
          'Access, nearest cost and facility, coverage; complete certifies matrix results.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named ports between stages.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'Completeness and convergence views per stage.'
      }
    ],
    example: `import {addFacilityScenarioRecipe} from '@luma-contributors/analysis/gpu-network';

const recipe = addFacilityScenarioRecipe(graph, {
  matrix: matrix.result,
  demand: demand.importToGraph(graph),
  supply: supply.importToGraph(graph),
  facilityMask: openMask.importToGraph(graph),
  parameters: parameters.importToGraph(graph),
  outputs: {accessibility, nearestCosts, nearestFacilities}
});
// rewrite openMask each frame to try another scenario`,
    preview: {
      kind: 'point-clusters',
      caption: 'Switch facilities on and off; access updates live.',
      seed: 4313
    },
    related: ['network-accessibility', 'network-disruption', 'location-allocation'],
    lensScenario: 'gpu-network.facility-scenario-recipe',
    reference: 'api/gpu-network/expansion',
    maturity: 'stable'
  },
  {
    id: 'network-disruption',
    symbol: 'addNetworkDisruptionRecipe',
    kind: 'recipe',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network disruption',
    summary:
      'Compares baseline and disrupted routing: cost change, newly unreachable nodes and lost accessibility.',
    explanation:
      'Shows what a closed bridge or flooded road does to travel and access. It runs the cost matrix twice, with and without the edge mask, and differences them without Infinity arithmetic. Opportunity weights give the accessibility change.',
    dataTypes: {input: ['network'], output: ['table']},
    useCases: ['route', 'detect-change'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'search',
        type: 'GPUNetworkDisruptionRecipeProps["search"]',
        required: true,
        description:
          'Cost-matrix settings: one of topology or nodedTopology, plus starts and limits.'
      },
      {name: 'rowCount', type: 'number', required: true, description: 'Number of origin rows.'},
      {
        name: 'edgeMask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Zero marks closed edge slots.'
      },
      {
        name: 'replacementCosts',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Costs to use instead of closing edges.'
      },
      {
        name: 'opportunityWeights',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Opportunities per destination.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame threshold and decay.'
      },
      {
        name: 'outputs',
        type: 'Partial<GPUNetworkDisruptionOutput> | undefined',
        description: 'Any of the disruption output views.'
      }
    ],
    outputs: [
      {
        name: 'outputs',
        type: 'GPUNetworkDisruptionOutput',
        description: 'Baseline and scenario costs, differences, newlyUnreachable, accessibility.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named ports between stages.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'Completeness and convergence views per stage.'
      }
    ],
    example: `import {addNetworkDisruptionRecipe} from '@luma-contributors/analysis/gpu-network';

const recipe = addNetworkDisruptionRecipe(graph, {
  search: {topology, startNodes: origins, costLimit, maximumIterations: 64},
  rowCount: originCount,
  edgeMask: openEdges.importToGraph(graph),
  opportunityWeights: jobs.importToGraph(graph),
  parameters: parameters.importToGraph(graph),
  outputs: {costDifferences, newlyUnreachable, accessibilityDifferences}
});`,
    preview: {
      kind: 'network',
      caption: 'Close an edge and watch the reachable area shrink.',
      seed: 4314
    },
    related: ['network-accessibility', 'network-cost-matrix', 'facility-scenario'],
    lensScenario: 'gpu-network.network-disruption-recipe',
    reference: 'api/gpu-network/expansion',
    maturity: 'stable'
  },
  {
    id: 'link-closure-criticality',
    symbol: 'GPULinkClosureCriticality',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Link closure criticality',
    summary:
      'Measures lost reachable demand, finite cost change and new OD disconnections after a link closure.',
    explanation:
      'Screen 1–128 independent directed CSR-slot closures against a certified OD baseline under the 32,768-command and device storage limits. Edge, expanded routing and OD rows each cap at 1,048,576, with up to 1,024 rounds of 64 local iterations and caps of 2^80 for passable costs and 2^100 for finite OD costs and demand. Search exhaustion leaves provisional route labels and withholds aggregate certification.',
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['route', 'detect-change'],
    domains: ['transport'],
    params: [
      {
        name: 'topology',
        type: 'GPULinkClosureCriticalityProps["topology"]',
        required: true,
        description: 'Exact directed CSR. Parallel links occupy separate edge slots.'
      },
      {
        name: 'demand',
        type: 'Buffer',
        required: true,
        description: 'Nonnegative origin-major float32 demand, one word per OD pair.'
      },
      {
        name: 'baseline',
        type: 'GPULinkClosureCriticalityProps["baseline"]',
        required: true,
        description: 'Unbounded same-device float32 OD matrix and its completeness certificate.'
      },
      {
        name: 'candidates',
        type: 'readonly GPULinkClosureCandidate[]',
        required: true,
        description: 'One uint32 edge slot, full OD matrix and metric/status buffers per case.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'Routing round budget, from 1 to 1,024 per case.'
      },
      {
        name: 'localIterations',
        type: 'number',
        default: '16',
        description: 'Local iterations per round, from 1 to 64.'
      },
      {
        name: 'fold',
        type: 'GPUScenarioEnsembleFold',
        required: true,
        description: 'Settings and scratch for one-cell finite-cost delta summaries.'
      },
      {
        name: 'summary',
        type: 'GPUScenarioEnsembleSummary',
        required: true,
        description: 'Caller-owned ensemble destinations for certified finite-cost deltas.'
      }
    ],
    moreRequired: ['device', 'seed', 'originCount', 'targetCount', 'origins', 'destinations'],
    outputs: [
      {
        name: 'candidates[].output.costs',
        type: 'Buffer',
        description: 'Origin-major float32 route labels. Provisional on routing exhaustion.'
      },
      {
        name: 'candidates[].output.reachableDemandDelta',
        type: 'Buffer',
        description: 'Scenario minus baseline reachable demand. Losses are negative.'
      },
      {
        name: 'candidates[].output.finiteCostDelta',
        type: 'Buffer',
        description: 'Unweighted sum of cost changes for pairs finite in both matrices.'
      },
      {
        name: 'candidates[].output.newlyDisconnectedPairs',
        type: 'Buffer',
        description: 'Count of newly unreachable OD pairs, including zero-demand pairs.'
      },
      {
        name: 'candidates[].output.status',
        type: 'GPULinkClosureCriticalityStatus',
        description: 'Check complete before reading the deltas or disconnected-pair count.'
      },
      {
        name: 'summary',
        type: 'GPUScenarioEnsembleSummary',
        description: 'Fold of certified finite-cost deltas only.'
      }
    ],
    example: `import {
  GPULinkClosureCriticality,
  type GPULinkClosureCriticalityProps
} from '@luma-contributors/analysis/gpu-network';

function submitClosures(props: GPULinkClosureCriticalityProps) {
  // Supply an unbounded, complete baseline for the same CSR and OD order.
  const closures = new GPULinkClosureCriticality(props);
  closures.submit();
  // Check each candidate's output.status.complete before reading its aggregates.
  return closures;
}`,
    preview: {
      kind: 'network',
      caption: 'Close a link in a synthetic network and compare OD costs.',
      seed: 4351
    },
    related: ['network-disruption', 'network-cost-matrix', 'scenario-ensemble'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'drive-time-catchment',
    symbol: 'addDriveTimeCatchmentRecipe',
    kind: 'recipe',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Drive-time catchment',
    summary:
      'Snaps facilities and demand to the network, then bands demand by drive time to the nearest facility.',
    explanation:
      'Use service areas to count demand and sum its values by time band, with optional isochrone polygons. Bind GPU status destinations only to the fields documented for each stage. Unsupported bindings fail before graph scheduling.',
    dataTypes: {input: ['points', 'network'], output: ['table', 'polygons']},
    useCases: ['route', 'summarize'],
    domains: ['urban', 'transport', 'demographics'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology & {nodePositions}',
        required: true,
        description: 'CSR network with node positions.'
      },
      {
        name: 'facilities',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Facility coordinates (float32x2).'
      },
      {
        name: 'demand',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Demand coordinates (float32x2).'
      },
      {
        name: 'demandValues',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Optional value per demand point to sum by band.'
      },
      {
        name: 'costBreaks',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Band edges in network cost units.'
      },
      {
        name: 'bandCapacity',
        type: 'number | undefined',
        default: 'costBreaks.length',
        description: 'Maximum number of bands reported.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        description: 'Relaxation round budget.'
      },
      {
        name: 'isochrones',
        type: 'GPUDriveTimeIsochroneOptions | undefined',
        description: 'Optional isochrone polygon settings.'
      }
    ],
    outputs: [
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'assignments, nodeCosts, demandTimes, demandBands and band statistics.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named ports between stages.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort & {serviceAreaConverged}',
        description: 'Completeness and convergence views per stage.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Resolved coordinate context of the positions.'
      },
      {
        name: 'startNodes',
        type: "GraphDataView<'uint32'>",
        description: 'Facility start nodes, two edge endpoints each.'
      },
      {
        name: 'startCosts',
        type: "GraphDataView<'float32'>",
        description: 'Cost from each facility to its start nodes.'
      },
      {
        name: 'assignments, nodeCosts, demandTimes, demandBands, bands',
        type: 'mixed views',
        description: 'bands: keys, rowCount, status, and optional sum and mean of demand values.'
      }
    ],
    example: `import {addDriveTimeCatchmentRecipe} from '@luma-contributors/analysis/gpu-network';

const recipe = addDriveTimeCatchmentRecipe(graph, {
  topology,                       // CSR with nodePositions
  facilities: facilityXY.importToGraph(graph),
  demand: demandXY.importToGraph(graph),
  demandValues: population.importToGraph(graph),
  costBreaks: breaks.importToGraph(graph),   // 5, 10, 15 minutes
  bandCapacity: 8,
  maximumIterations: 64,
  output: {demandBands, bands: {keys, rowCount, sum}}
});`,
    preview: {
      kind: 'isochrones',
      caption: 'Demand colored by drive-time band to the nearest facility.',
      seed: 4315
    },
    related: ['network-service-areas', 'network-isochrones', 'network-snapping'],
    lensScenario: 'gpu-network.drive-time-catchment-recipe',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-snapping',
    symbol: 'GPUNetworkSnapping',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network snapping',
    summary:
      'Snaps points to the nearest road edge and returns the snap position, distance and entry costs.',
    explanation:
      'Puts addresses, GPS fixes or facilities onto a street network before routing. Each point finds its nearest edge; the cost to either end lets it act as a virtual node. Distances honor the spatial context, planar or great-circle.',
    dataTypes: {input: ['points', 'network'], output: ['points', 'table']},
    useCases: ['relate', 'route'],
    domains: ['transport', 'data-engineering'],
    params: [
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Point coordinates to snap.'
      },
      {
        name: 'topology',
        type: 'GPUNetworkTopology & {weights?}',
        required: true,
        description: 'CSR network with node positions.'
      },
      {
        name: 'maximumSnapDistance',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Ignore points farther than this (one-row view).'
      },
      {
        name: 'candidateCapacity',
        type: 'number | undefined',
        description: 'Candidate edges kept per point in the grid search.'
      },
      {
        name: 'spatialSort',
        type: 'boolean | undefined',
        description: 'Sort points spatially for faster search.'
      },
      {
        name: 'startDirection',
        type: 'GPUNetworkSnappingStartDirection | undefined',
        description: 'Which ends of the edge a start may leave through.'
      },
      {
        name: 'output',
        type: 'GPUNetworkSnappingOutput',
        required: true,
        description: 'snappedEdges plus distances, positions and start nodes.'
      }
    ],
    outputs: [
      {
        name: 'snappedEdges',
        type: "GraphDataView<'uint32'>",
        description: 'Nearest edge slot per point.'
      },
      {
        name: 'snapFractions',
        type: "GraphDataView<'float32'>",
        description: 'Position along the edge, 0 to 1 (optional).'
      },
      {
        name: 'snapDistances',
        type: "GraphDataView<'float32'>",
        description: 'Distance from point to edge (optional).'
      },
      {
        name: 'snappedPositions',
        type: "GraphDataView<'float32x2'>",
        description: 'Snapped coordinates (optional).'
      },
      {
        name: 'startNodes',
        type: "GraphDataView<'uint32'>",
        description: 'Edge end nodes, ready for reachability (optional).'
      }
    ],
    example: `import {GPUNetworkSnapping} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkSnapping({
  positions: points.importToGraph(graph),
  topology,
  maximumSnapDistance: maximumDistance.importToGraph(graph),
  output: {snappedEdges, snapDistances, snappedPositions}
}));`,
    preview: {kind: 'network', caption: 'Points slide onto the closest street.', seed: 4316},
    related: ['network-reachability', 'map-matching', 'drive-time-catchment'],
    lensScenario: 'gpu-network.network-snapping',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'map-matching',
    symbol: 'GPUMapMatching',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Map matching',
    summary:
      'Matches noisy GPS tracks to the road network with a hidden Markov model (Newson and Krumm).',
    explanation:
      'Turns raw GPS traces into the roads that were driven. Each fix keeps candidate edges; the HMM balances GPS distance against route plausibility. Optional route tables speed up the transition step.',
    dataTypes: {input: ['trajectories', 'network'], output: ['lines', 'table']},
    useCases: ['relate', 'route'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'GPS fixes, concatenated across tracks.'
      },
      {
        name: 'trackOffsets',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Row offsets of each track in positions.'
      },
      {
        name: 'topology',
        type: 'GPUNetworkTopology & {weights?}',
        required: true,
        description: 'CSR network with node positions.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame noise and route-slack settings.'
      },
      {
        name: 'candidateCount',
        type: 'number | undefined',
        default: '8',
        description: 'Candidate edges kept per fix.'
      },
      {
        name: 'cellSize',
        type: 'number',
        required: true,
        description: 'Spatial grid cell size for candidate search.'
      },
      {
        name: 'bounds',
        type: '{minimum, maximum}',
        required: true,
        description: 'Extent of the network.'
      },
      {
        name: 'output',
        type: 'GPUMapMatchingOutput',
        required: true,
        description: 'matchedEdges plus fractions, snapped positions and breaks.'
      }
    ],
    outputs: [
      {name: 'matchedEdges', type: "GraphDataView<'uint32'>", description: 'Matched edge per fix.'},
      {
        name: 'matchedFractions',
        type: "GraphDataView<'float32'>",
        description: 'Position along the matched edge (optional).'
      },
      {
        name: 'snappedPositions',
        type: "GraphDataView<'float32x2'>",
        description: 'Matched coordinates (optional).'
      },
      {
        name: 'trackLogLikelihoods',
        type: "GraphDataView<'float32'>",
        description: 'Log-likelihood per track (optional).'
      },
      {
        name: 'breaks',
        type: "GraphDataView<'uint32'>",
        description: 'Fixes where the match broke (optional).'
      }
    ],
    example: `import {GPUMapMatching} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUMapMatching({
  positions: fixes.importToGraph(graph),
  trackOffsets: trackOffsets.importToGraph(graph),
  topology,
  parameters: parameters.importToGraph(graph),
  cellSize: 100,
  bounds: {minimum: [0, 0], maximum: [10000, 10000]},
  output: {matchedEdges, matchedFractions, snappedPositions}
}));`,
    preview: {
      kind: 'trajectories',
      caption: 'Scattered GPS fixes lock onto the roads they followed.',
      seed: 4317
    },
    related: ['network-snapping', 'network-cost-table', 'track-quality'],
    lensScenario: 'gpu-network.map-matching',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'track-quality',
    symbol: 'addTrackQualityRecipe',
    kind: 'recipe',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Track quality',
    summary:
      'Flags bad GPS fixes by speed and gap, and optionally adds track similarity and map-match completeness.',
    explanation:
      'Screens tracks before analysis. It computes step speeds, lengths and durations, then flags jumps and gaps against two thresholds. Add `similarity` or `mapMatching` for route distances and completeness.',
    dataTypes: {input: ['trajectories'], output: ['table']},
    useCases: ['measure', 'transform'],
    domains: ['transport', 'data-engineering'],
    params: [
      {
        name: 'trajectory',
        type: 'Omit<GPUTrajectoryMetricsProps, "id" | "output">',
        required: true,
        description: 'Positions, track offsets and timestamps.'
      },
      {
        name: 'thresholds',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Two rows: maximum speed and maximum time gap.'
      },
      {
        name: 'similarity',
        type: 'GPUTrackSimilarityProps | "output"',
        description: 'Optional track-similarity settings.'
      },
      {
        name: 'mapMatching',
        type: 'GPUMapMatchingProps | "output"',
        description: 'Optional map-matching settings for completeness.'
      }
    ],
    outputs: [
      {
        name: 'outputs',
        type: '{metrics, flags, flaggedCounts}',
        description: 'Per-fix flag bits, flagged counts and speed and length metrics.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: '{positions, trackOffsets}',
        description: 'Projected positions and track offsets.'
      },
      {name: 'status', type: '{stages}', description: 'Per-stage completeness views.'}
    ],
    example: `import {addTrackQualityRecipe} from '@luma-contributors/analysis/gpu-network';

const recipe = addTrackQualityRecipe(graph, {
  trajectory: {
    positions: fixes.importToGraph(graph),
    trackOffsets: trackOffsets.importToGraph(graph),
    timestamps: times.importToGraph(graph)
  },
  thresholds: thresholds.importToGraph(graph)   // [maximum speed, maximum gap]
});
// the recipe's return value exposes its flags and metrics views`,
    preview: {kind: 'trajectories', caption: 'Tracks with jumps and gaps marked.', seed: 4318},
    related: ['map-matching'],
    lensScenario: 'gpu-network.track-quality-recipe',
    reference: 'api/gpu-network/expansion',
    maturity: 'stable'
  },
  {
    id: 'network-path-extraction',
    symbol: 'GPUNetworkPathExtraction',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network path extraction',
    summary:
      'Turns a predecessor array into ordered node and edge lists per target, ready for a path layer.',
    explanation:
      'Best after reachability to draw the actual route to each target. It walks predecessors back to the start on the GPU and emits compact, ordered lists. Path costs and found flags come with them.',
    dataTypes: {input: ['network'], output: ['lines']},
    useCases: ['route'],
    domains: ['transport'],
    params: [
      {
        name: 'predecessors',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Predecessor array from reachability.'
      },
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-node costs from reachability.'
      },
      {
        name: 'targets',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Target node ids.'
      },
      {
        name: 'targetCount',
        type: 'number | GraphDataView<"uint32"> | undefined',
        description: 'Number of targets, compiled in or read per frame.'
      },
      {
        name: 'predecessorsComplete',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional flag that the predecessors are complete.'
      },
      {name: 'maximumPathLength', type: 'number | undefined', description: 'Longest path emitted.'},
      {
        name: 'nodeIds',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional node id remapping.'
      },
      {
        name: 'output',
        type: 'GPUNetworkPathExtractionOutput',
        required: true,
        description: 'Compact node list with line offsets and path costs.'
      }
    ],
    outputs: [
      {
        name: 'ids',
        type: "GraphDataView<'uint32'>",
        description: 'Ordered node ids, all paths concatenated.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Start of each path in ids (optional).'
      },
      {
        name: 'pathCosts',
        type: "GraphDataView<'float32'>",
        description: 'Total cost per path (optional).'
      },
      {
        name: 'pathFound',
        type: "GraphDataView<'uint32'>",
        description: '1 when the target was reached (optional).'
      },
      {
        name: 'status',
        type: 'GPUCardinalityPort & GPUOverflowStatusPort',
        description: 'Written path vertex count and overflow flag.'
      }
    ],
    example: `import {GPUNetworkPathExtraction} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkPathExtraction({
  predecessors: reach.predecessors,
  costs: reach.costs,
  targets: targets.importToGraph(graph),
  maximumPathLength: 512,
  output: {ids, status: {count, overflow}, lineOffsets, pathCosts, pathFound}
}));`,
    preview: {
      kind: 'shortest-path',
      caption: 'The route back from a target to the start lights up.',
      seed: 4319
    },
    related: ['network-reachability', 'alternative-routes'],
    lensScenario: 'gpu-network.network-path-extraction',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'alternative-routes',
    symbol: 'GPUAlternativeRoutes',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Alternative routes',
    summary:
      'Bounded uniform-cost search for several simple edge paths per query, queries run independently on the GPU.',
    explanation:
      'Shows route options between origin and destination pairs. Each query expands paths in cost order up to your limits. Results include vertices, edges, lengths and costs per route.',
    dataTypes: {input: ['network'], output: ['lines']},
    useCases: ['route'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology',
        required: true,
        description: 'CSR network: offsets, neighbors, per-edge cost.'
      },
      {
        name: 'sources',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Source node per query.'
      },
      {
        name: 'targets',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Target node per query.'
      },
      {
        name: 'routeCount',
        type: 'number',
        required: true,
        description: 'Routes returned per query.'
      },
      {
        name: 'maximumExpansions',
        type: 'number | undefined',
        default: '100000',
        description: 'Search expansions per query.'
      },
      {
        name: 'maximumFrontierSize',
        type: 'number | undefined',
        default: '1024',
        description: 'Frontier capacity per query.'
      },
      {
        name: 'output',
        type: '{vertices, edges}',
        required: true,
        description: 'vertices, edges, lengths, costs, counts, complete.'
      }
    ],
    outputs: [
      {
        name: 'vertices',
        type: "GraphDataView<'uint32'>",
        description: 'Node ids along each route.'
      },
      {name: 'edges', type: "GraphDataView<'uint32'>", description: 'Edge ids along each route.'},
      {
        name: 'lengths',
        type: "GraphDataView<'uint32'>",
        description: 'Vertex count per route, zero for missing routes.'
      },
      {name: 'costs', type: "GraphDataView<'float32'>", description: 'Total cost per route.'},
      {name: 'counts', type: "GraphDataView<'uint32'>", description: 'Routes found per query.'},
      {
        name: 'complete',
        type: "GraphDataView<'uint32'>",
        description: '1 when the top-k routes are certified or exhausted.'
      }
    ],
    example: `import {GPUAlternativeRoutes} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUAlternativeRoutes({
  topology,
  sources: sources.importToGraph(graph),
  targets: targets.importToGraph(graph),
  routeCount: 3,
  maximumExpansions: 50000,
  output: {vertices, edges, lengths, costs, counts, complete}
}));`,
    preview: {
      kind: 'shortest-path',
      caption: 'Three routes between the same pair, cheapest first.',
      seed: 4320
    },
    related: ['network-path-extraction', 'network-point-routing'],
    lensScenario: 'gpu-network.alternative-routes',
    reference: 'api/gpu-network/alternative-routes',
    maturity: 'stable'
  },
  {
    id: 'network-point-routing',
    symbol: 'GPUNetworkPointRouting',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Point routing with turns',
    summary:
      'Batched static routing between positions on directed edges, with explicit incoming turn state.',
    explanation:
      'Best for many origin-destination queries where turn penalties or restrictions matter. Queries are edge positions plus fractions along them. Pair it with the line graph for turn-aware networks.',
    dataTypes: {input: ['network', 'points'], output: ['table']},
    useCases: ['route'],
    domains: ['transport'],
    params: [
      {
        name: 'turns',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: 'Allowed [incomingEdge, outgoingEdge] turns.'
      },
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Cost per turn transition.'
      },
      {
        name: 'queries',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: '[sourceEdge, targetEdge] per query.'
      },
      {
        name: 'fractions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Position along the source and target edges.'
      },
      {name: 'maximumRelaxations', type: 'number | undefined', description: 'Relaxation rounds.'},
      {
        name: 'output',
        type: '{costs, status}',
        required: true,
        description: 'costs, status and predecessor edges.'
      }
    ],
    outputs: [
      {name: 'costs', type: "GraphDataView<'float32'>", description: 'Route cost per query.'},
      {name: 'status', type: "GraphDataView<'uint32'>", description: 'Query status codes.'},
      {
        name: 'predecessorEdges',
        type: "GraphDataView<'uint32'>",
        description: 'Predecessor edge per state, for path recovery.'
      }
    ],
    example: `import {GPUNetworkPointRouting} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkPointRouting({
  turns: turns.importToGraph(graph),
  costs: turnCosts.importToGraph(graph),
  queries: queries.importToGraph(graph),
  fractions: fractions.importToGraph(graph),
  output: {costs, status, predecessorEdges}
}));`,
    preview: {
      kind: 'shortest-path',
      caption: 'Routes that respect turn costs between street positions.',
      seed: 4321
    },
    related: ['network-line-graph', 'network-time-routing', 'network-snapping'],
    lensScenario: 'gpu-network.network-point-routing',
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'stable'
  },
  {
    id: 'network-delta-stepping-routing',
    symbol: 'GPUNetworkDeltaSteppingRouting',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Batched delta-stepping routing',
    summary:
      'Finds one-to-all least-cost paths independently for each source in a directed network.',
    explanation:
      'Light edges drain the lowest pending bucket before heavy edges are relaxed. Read the per-source status before using costs or paths.',
    interpretation: {
      summary: 'An incomplete row can retain tentative costs and its available tight paths.',
      cautions: [
        {
          text: 'The CSR supports at most 1,073,741,823 nodes and 1,431,655,765 slots. Packed outputs allow 1,073,741,823 source-by-node rows and 2,147,483,647 source-by-slot rows. Device limits apply.'
        },
        {
          text: 'A nonempty batch needs five storage bindings per stage, or seven with all status fields. Road-network throughput remains unmeasured.'
        },
        {
          text: 'Negative or nonfinite weights are skipped. Tight paths prefer fewest hops, then the smallest parent and CSR slot. Predecessor 0xffffffff marks the source or a missing tight path.'
        },
        {
          text: 'Routing codes are 0 for complete, 1 for invalid input or arithmetic overflow, 2 for iteration exhaustion, and 3 for bucket overflow.'
        }
      ]
    },
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['route'],
    domains: ['transport'],
    params: [
      {
        name: 'topology',
        type: "GPUNetworkDeltaSteppingRoutingProps['topology']",
        required: true,
        description: 'Explicitly sized directed CSR with edge weights.'
      },
      {
        name: 'sources',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Up to 65,536 independent source rows, including duplicates.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed positive normal float32 delta in the edge cost unit.'
      },
      {
        name: 'bucketCount',
        type: 'number',
        required: true,
        description: 'Supports bucket indices from zero to bucketCount − 1. Accepts 1–16,777,216.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'Separate budgets for distance phases and tight-path waves. Accepts 0–1,024.'
      },
      {
        name: 'output',
        type: 'GPUNetworkDeltaSteppingRoutingOutput',
        required: true,
        description: 'Source-major costs and predecessors, routing codes and scalar diagnostics.'
      }
    ],
    outputs: [
      {
        name: 'costs',
        type: "GraphDataView<'float32'>",
        description: 'Least-cost or tentative label per source and node. Infinity marks no label.'
      },
      {
        name: 'predecessorEdges',
        type: "GraphDataView<'uint32'>",
        description: 'Predecessor as an original CSR slot per source and node.'
      },
      {
        name: 'routingStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Per-source completion, invalidity or overflow, or iteration exhaustion.'
      },
      {
        name: 'status',
        type: 'GPUNetworkDeltaSteppingRoutingStatus',
        description: 'Batch completion, exhaustion, overflow and optional convergence diagnostics.'
      }
    ],
    example: `import {
  GPUNetworkDeltaSteppingRouting,
  getGPUNetworkDeltaSteppingRoutingParameterValues
} from '@luma-contributors/analysis/gpu-network';

// delta is a one-row float32 GPUParameterBuffer.
delta.write(getGPUNetworkDeltaSteppingRoutingParameterValues(2));
graph.add(new GPUNetworkDeltaSteppingRouting({
  topology,
  sources,
  parameters: delta.importToGraph(graph),
  bucketCount: 16,
  maximumIterations: 64,
  output
}));`,
    preview: {
      kind: 'network',
      caption: 'Compare costs from two sources and probe a node to trace its path.',
      seed: 4321
    },
    related: ['network-point-routing', 'network-reachability', 'network-traversal-adapter'],
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'experimental'
  },
  {
    id: 'vehicle-relocation',
    symbol: 'GPUVehicleRelocation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Capacity-feasible vehicle relocation',
    summary:
      'Finds and applies the best single improving customer move between capacitated vehicle tours.',
    explanation:
      'Supply feasible tours from a common depot and a directed cost matrix. The pass scores every inter-vehicle insertion gap, keeps the smallest key on exact ties and applies at most one move.',
    interpretation: {
      summary:
        'Inspect the candidate cost changes and read the winning key to locate the applied move.',
      cautions: [
        {
          text: 'Supports 2–64 matrix rows including the depot, 1–16 vehicles and 4,977 candidate slots at most. Scoring uses eight storage bindings. The maximum record and seed bindings are 212,480 and 924 bytes, and the pass declares up to ten command nodes.'
        },
        {
          text: 'Each nonempty tour includes depot departure and return. Negative and nonfinite legs are impassable. Check the matrix certificates and the result status before using a fleet.'
        },
        {
          text: 'Ranking is exact over the supplied float32 arcs. Rounded costs and deltas can overflow or conceal an improvement in the published total. Use candidate validity and the selected key.'
        },
        {
          text: 'Completion covers one neighborhood from the supplied seed. Fleet initialization, larger moves and whole-fleet optimality are outside the pass.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['route'],
    domains: ['transport'],
    params: [
      {
        name: 'matrix',
        type: 'GPUNetworkCostMatrixResult',
        required: true,
        description: 'Square directed matrix with matching axes and depot at row zero.'
      },
      {
        name: 'customerRows',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'All non-depot matrix rows in concatenated vehicle order.'
      },
      {
        name: 'routeOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One offset per vehicle plus the terminal customer count.'
      },
      {
        name: 'vehicleCapacities',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Capacity for each vehicle, including empty vehicles.'
      },
      {
        name: 'customerDemands',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Demand per customer indexed by matrix row minus one.'
      },
      {
        name: 'output',
        type: 'GPUVehicleRelocationOutput',
        required: true,
        description: 'Packed destinations for the fleet, candidate grid and status.'
      }
    ],
    outputs: [
      {
        name: 'customerRows',
        type: "GraphDataView<'uint32'>",
        description: 'Updated customer rows in vehicle order.'
      },
      {
        name: 'routeOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Updated vehicle intervals in customerRows.'
      },
      {
        name: 'routeLoads',
        type: "GraphDataView<'uint32'>",
        description: 'Exact load of each returned tour.'
      },
      {
        name: 'cost',
        type: "GraphDataView<'float32'>",
        description: 'Rounded cost of the returned fleet, including depot returns.'
      },
      {
        name: 'selectedMove',
        type: "GraphDataView<'uint32'>",
        description: 'Winning candidate key or 0xffffffff when no move was applied.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a feasible output fleet, including a retained seed.'
      },
      {
        name: 'candidateDelta, candidateValidity',
        type: "GPUVehicleRelocationOutput['candidateDelta' | 'candidateValidity']",
        description: 'New minus old cost rounded once and a one-or-zero feasibility mask.'
      },
      {
        name: 'status',
        type: 'GPUVehicleRelocationStatus',
        description: 'One-row completion certificate and result code.'
      }
    ],
    example: `import {
  GPUVehicleRelocation,
  type GPUNetworkCostMatrix,
  type GPUVehicleRelocationProps
} from '@luma-contributors/analysis/gpu-network';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const matrix: GPUNetworkCostMatrix;
declare const fleet: Omit<GPUVehicleRelocationProps, 'matrix'>;
graph.add(matrix);
graph.add(new GPUVehicleRelocation({...fleet, matrix: matrix.result}));`,
    preview: {
      kind: 'raster',
      caption: 'Probe the directed cost change for each stop and insertion gap.',
      seed: 4321
    },
    related: ['network-cost-matrix', 'network-delta-stepping-routing', 'capacitated-p-median'],
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'experimental'
  },
  {
    id: 'network-time-routing',
    symbol: 'GPUNetworkTimeRouting',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Time-dependent routing',
    summary:
      'Earliest-arrival routing with time-varying costs, departure windows or transit timetables.',
    explanation:
      'Model rush-hour travel or an express that overtakes a local service. Scheduled routes wait for eligible legs using relative float32 times. The GPU reference handles up to 256 states and 4,096 transitions.',
    dataTypes: {input: ['network', 'time-series'], output: ['table']},
    useCases: ['route'],
    domains: ['transport'],
    params: [
      {
        name: 'stateVertices',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Vertex of each routing state.'
      },
      {
        name: 'transitions',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: 'Directed pairs of state indices.'
      },
      {
        name: 'costModel',
        type: '"affine-duration" | "piecewise-arrival" | undefined',
        description: 'FIFO cost model. Omit when supplying schedule.'
      },
      {
        name: 'schedule',
        type: 'NetworkTimeRoutingSchedule | undefined',
        description: 'Departure windows or timetable legs, with a clock and optional sweep budget.'
      },
      {
        name: 'costs',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'FIFO costs, two opening/closing pairs per window, or one pair per leg.'
      },
      {
        name: 'endpoints',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Two rows giving initial state and physical destination vertex.'
      },
      {
        name: 'departure',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One query departure on the cost clock.'
      },
      {
        name: 'output',
        type: 'GPUNetworkTimeRoutingOutput',
        required: true,
        description: 'Destination views for arrivals, predecessors, summary and optional status.'
      }
    ],
    outputs: [
      {
        name: 'arrivals',
        type: "GraphDataView<'float32'>",
        description: 'Earliest arrival per state on the original clock.'
      },
      {
        name: 'elapsedTimes',
        type: "GraphDataView<'float32'>",
        description: 'Optional duration since query departure, including waiting.'
      },
      {
        name: 'predecessorTransitions',
        type: "GraphDataView<'uint32'>",
        description: 'Transition used to reach each state.'
      },
      {
        name: 'summary',
        type: "GraphDataView<'uint32'>",
        description: 'Valid, converged, destination state and arrival bits.'
      },
      {
        name: 'status',
        type: '(GPUInvalidStatusPort & GPUIterationStatusPort) | undefined',
        description: 'Optional invalid count, iteration count, convergence and budget exit.'
      }
    ],
    example: `import {GPUNetworkTimeRouting} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkTimeRouting({
  stateVertices,
  transitions,
  costs, // one float32x2 [departure, arrival] row per directed leg
  endpoints,
  departure,
  schedule: {
    kind: 'transit-timetable',
    temporalContext: {
      unit: 'second',
      epoch: 0n,
      encoding: 'float32-relative',
      axis: {kind: 'irregular'}
    }
  },
  output: {arrivals, predecessorTransitions, summary}
}));`,
    preview: {
      kind: 'time-series',
      caption: 'Earliest arrival grows as departure moves into rush hour.',
      seed: 4322
    },
    related: ['network-point-routing', 'network-reachability'],
    lensScenario: 'gpu-network.network-time-routing',
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'stable'
  },
  {
    id: 'network-line-graph',
    symbol: 'GPUNetworkLineGraph',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Turn-aware line graph',
    summary:
      'Builds the edge-based line graph of a road network so turn costs and bans become ordinary edge weights.',
    explanation:
      'Best before routing when turns matter: left-turn penalties, U-turn bans, signals. Each road edge becomes a node; each legal turn becomes an arc with a cost. The output is a topology you feed straight to reachability.',
    dataTypes: {input: ['network'], output: ['network']},
    useCases: ['transform', 'route'],
    domains: ['transport'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology & {nodePositions}',
        required: true,
        description: 'CSR road network with node positions.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame turn penalty settings.'
      },
      {
        name: 'bannedTurns',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional turns to remove.'
      },
      {
        name: 'output',
        type: 'GPUNetworkLineGraphOutput',
        required: true,
        description: 'Line-graph topology, arc count and overflow.'
      }
    ],
    outputs: [
      {
        name: 'topology.offsets',
        type: "GraphDataView<'uint32'>",
        description: 'CSR offsets of the line graph.'
      },
      {
        name: 'topology.neighbors',
        type: "GraphDataView<'uint32'>",
        description: 'Next edge per arc.'
      },
      {
        name: 'topology.weights',
        type: "GraphDataView<'float32'>",
        description: 'Turn-aware cost per arc.'
      },
      {
        name: 'status.overflow',
        type: "GraphDataView<'uint32'>",
        description: '1 when arc capacity was exceeded.'
      },
      {
        name: 'arcCount',
        type: "GraphDataView<'uint32'> | undefined",
        description: 'Optional one-row arc count.'
      }
    ],
    example: `import {GPUNetworkLineGraph} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkLineGraph({
  topology,
  parameters: turnParameters.importToGraph(graph),
  bannedTurns: bans.importToGraph(graph),
  output: {topology: {offsets, neighbors, weights}, status: {overflow}}
}));
// feed the output topology to GPUNetworkReachability`,
    preview: {
      kind: 'network',
      caption: 'Roads become nodes; turns become the edges between them.',
      seed: 4323
    },
    related: ['network-point-routing', 'network-reachability'],
    lensScenario: 'gpu-network.network-line-graph',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-noding',
    symbol: 'GPUNetworkNoding',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network noding',
    summary:
      'Builds a routable planar network from raw linestrings by splitting them at intersections.',
    explanation:
      'Prepares messy road centerlines for routing. It finds crossings with a spatial sort, snaps within a tolerance and emits nodes, edges and CSR topology. Uncertain intersections are counted for review.',
    dataTypes: {input: ['lines'], output: ['network']},
    useCases: ['transform', 'relate'],
    domains: ['transport', 'cartography', 'data-engineering'],
    params: [
      {
        name: 'lines',
        type: 'GPULineGeometryPort | "sourceIds">',
        required: true,
        description: 'Line geometry: vertex positions and line offsets.'
      },
      {
        name: 'intersectionCapacity',
        type: 'number',
        required: true,
        description: 'Maximum intersections found.'
      },
      {
        name: 'tolerance',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Snap tolerance in length units (one-row view).'
      },
      {
        name: 'spatialSort',
        type: 'boolean | undefined',
        description: 'Sort segments spatially for faster search.'
      },
      {name: 'leafCapacity', type: 'number | undefined', description: 'Segments per spatial leaf.'},
      {
        name: 'output',
        type: 'GPUNetworkNodingOutput',
        required: true,
        description: 'pieces, nodes, edges, topology and status.'
      }
    ],
    outputs: [
      {name: 'pieces', type: 'GPULineSplitPieces', description: 'Line pieces after splitting.'},
      {
        name: 'nodes',
        type: 'GPUNetworkNodingNodes',
        description: 'Unique intersection and end nodes.'
      },
      {name: 'edges', type: 'GPUNetworkNodingEdges', description: 'Edges between nodes.'},
      {
        name: 'topology',
        type: 'GPUNetworkNodingTopology',
        description: 'CSR topology ready for routing.'
      },
      {
        name: 'status.overflow',
        type: "GraphDataView<'uint32'>",
        description: '1 when capacity was exceeded.'
      }
    ],
    example: `import {GPUNetworkNoding} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkNoding({
  lines: {kind: 'lines', positions, lineOffsets},
  intersectionCapacity: 100000,
  tolerance: tolerance.importToGraph(graph),
  spatialSort: true,
  output: nodingOutput
}));
// nodingOutput.topology feeds GPUNetworkReachability`,
    preview: {kind: 'lines', caption: 'Crossing lines split at every intersection.', seed: 4324},
    related: ['network-snapping', 'network-structure'],
    lensScenario: 'gpu-network.network-noding',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'overture-transportation-extract',
    symbol: 'prepareOvertureTransportationExtract',
    kind: 'function',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Overture road graph preparation',
    summary:
      'Prepares directed road edges, travel times and turn restrictions from decoded Overture tables.',
    explanation:
      'Uses published connector IDs and static access and speed rules from Overture transportation v1.18.0. ' +
      'Accepts WGS84 XY road inputs, with at most 1,000,000 features per table and 2,000,000 directed edges. ' +
      'Inspect the diagnostics for unsupported conditions, variable speeds and unresolved turn references.',
    interpretation: {
      summary: 'Each directed edge belongs to one road segment and connector interval.',
      cautions: [
        {text: 'The baseline omits unresolved rules. Retain completeness with every route.'},
        {text: 'Plain CSR routing uses edge access and direction. Expand states to enforce turns.'},
        {
          text: 'Each road supports 4,096 connectors, 256 entries per rule column and 64 pairs per prohibition.'
        },
        {
          text: 'Stored prohibitions share a budget of 1,000,000 edge indices. GPU consumers have separate limits.'
        }
      ]
    },
    dataTypes: {input: ['lines', 'points', 'table'], output: ['network', 'table']},
    useCases: ['transform', 'route'],
    domains: ['transport', 'data-engineering'],
    params: [
      {
        name: 'schemaVersion',
        type: "'v1.18.0'",
        required: true,
        description: 'Pinned Overture transportation schema.'
      },
      {
        name: 'segments',
        type: 'Table',
        required: true,
        description: 'Decoded Arrow segment rows with geometry and routing rule children.'
      },
      {
        name: 'connectors',
        type: 'Table',
        required: true,
        description: 'Decoded Arrow connector rows including every referenced road junction.'
      },
      {
        name: 'travelModes',
        type: 'readonly string[]',
        required: true,
        description: '1–11 distinct schema modes, including applicable ancestors.'
      },
      {
        name: 'defaultAccess',
        type: "'allowed' | 'denied'",
        required: true,
        description: 'Access policy wherever no static access rule matches.'
      },
      {
        name: 'defaultSpeedMetersPerSecond',
        type: 'number',
        required: true,
        description: 'Positive finite fallback speed where a static maximum is absent.'
      },
      {
        name: 'localOrigin',
        type: 'readonly [number, number]',
        default: '[0, 0]',
        description: 'Longitude and latitude subtracted before float32 position packing.'
      },
      {
        name: 'maximumAbsoluteError',
        type: 'number',
        description: 'Optional nonnegative bound on absolute coordinate error, in degrees.'
      }
    ],
    outputs: [
      {
        name: 'schemaVersion',
        type: "'v1.18.0'",
        description: 'Schema tag retained on the extract.'
      },
      {
        name: 'nodeIds, connectorSourceFeatureRows',
        type: "OvertureTransportationExtract['nodeIds' | 'connectorSourceFeatureRows']",
        description: 'Lexically ordered connector IDs with their aligned input rows.'
      },
      {
        name: 'topology',
        type: "OvertureTransportationExtract['topology']",
        description: 'Host CSR offsets, neighbors, durations in seconds and relative positions.'
      },
      {
        name: 'auditInput',
        type: "OvertureTransportationExtract['auditInput']",
        description: 'Physical links, direction masks and CSR slot pairs for auditing.'
      },
      {
        name: 'nodePositionFrame, precision',
        type: "OvertureTransportationExtract['nodePositionFrame' | 'precision']",
        description: 'Connector XY frame and origin, plus segment and connector precision.'
      },
      {
        name: 'edges',
        type: 'readonly OvertureTransportationEdge[]',
        description: 'Direction and stable segment provenance for each CSR edge slot.'
      },
      {
        name: 'restrictions',
        type: 'readonly (readonly number[])[]',
        description: 'Forbidden sequences of directed CSR edge slots.'
      },
      {
        name: 'diagnostics, status',
        type: "OvertureTransportationExtract['diagnostics' | 'status']",
        description: 'Unresolved rule details, completeness and display rounding status.'
      }
    ],
    example: `import {
  OVERTURE_TRANSPORTATION_SCHEMA_VERSION,
  prepareOvertureTransportationExtract
} from '@luma-contributors/analysis/gpu-network';

const extract = prepareOvertureTransportationExtract({
  schemaVersion: OVERTURE_TRANSPORTATION_SCHEMA_VERSION,
  segments: segmentTable,
  connectors: connectorTable,
  travelModes: ['motor_vehicle', 'vehicle'],
  defaultAccess: 'allowed',
  defaultSpeedMetersPerSecond: 10
});`,
    preview: {
      kind: 'network',
      caption: 'Illustration of a road graph with shared connector junctions.'
    },
    related: ['overture-transportation-routing', 'network-noding', 'network-reachability'],
    reference: 'api/gpu-network/overture-transportation-extract',
    maturity: 'experimental'
  },
  {
    id: 'overture-transportation-routing',
    symbol: 'prepareOvertureTransportationRouting',
    kind: 'function',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Overture turn-state preparation',
    summary: 'Prepares bounded routing states that enforce static Overture turn prohibitions.',
    explanation:
      'Expands the extracted graph to at most 256 states and 4,096 transitions with constant travel times. ' +
      'The prefix budget is 256 minus the connector count, including unreachable prefixes. ' +
      'Use the packed state graph with time-dependent routing and carry the original extract status.',
    dataTypes: {input: ['network', 'table'], output: ['network', 'table']},
    useCases: ['route', 'transform'],
    domains: ['transport'],
    params: [
      {
        name: 'nodeIds',
        type: 'readonly string[]',
        required: true,
        description: 'The extract supplies 1–256 physical connector IDs.'
      },
      {
        name: 'topology',
        type: "OvertureTransportationExtract['topology']",
        required: true,
        description: 'The extract supplies complete CSR and positive finite edge durations.'
      },
      {
        name: 'edges',
        type: 'readonly OvertureTransportationEdge[]',
        required: true,
        description: 'The extract has provenance at every CSR edge slot.'
      },
      {
        name: 'restrictions',
        type: 'readonly (readonly number[])[]',
        required: true,
        description: 'The extract supplies forbidden CSR edge sequences.'
      },
      {
        name: 'diagnostics',
        type: 'readonly OvertureTransportationDiagnostic[]',
        required: true,
        description: 'The extract diagnostics are retained by identity.'
      },
      {
        name: 'status',
        type: "OvertureTransportationExtract['status']",
        required: true,
        description: 'The extract status is retained by identity.'
      }
    ],
    moreRequired: ['schemaVersion', 'connectorSourceFeatureRows', 'nodePositionFrame', 'precision'],
    outputs: [
      {
        name: 'nodeCount, stateCount, transitionCount',
        type: 'number',
        description: 'Row counts for the physical graph and the expanded topology.'
      },
      {
        name: 'formats',
        type: "ReturnType<typeof prepareOvertureTransportationRouting>['formats']",
        description: 'GPU formats for packed arrays.'
      },
      {
        name: 'stateVertices, transitions',
        type: 'Uint32Array',
        description: 'Physical vertex per state and packed directed transition endpoints.'
      },
      {
        name: 'originalEdges, initialStates',
        type: 'Uint32Array',
        description: 'Original CSR slot per transition and empty-history state per connector.'
      },
      {
        name: 'costs',
        type: 'Float32Array',
        description: 'Packed affine duration pairs of seconds and zero slope.'
      },
      {
        name: 'diagnostics, status',
        type: "OvertureTransportationExtract['diagnostics' | 'status']",
        description: 'The original extract diagnostics and status.'
      }
    ],
    example: `import {prepareOvertureTransportationRouting} from '@luma-contributors/analysis/gpu-network';

const routing = prepareOvertureTransportationRouting(extract);
const endpoints = Uint32Array.of(routing.initialStates[sourceNode], destinationNode);
// Upload stateVertices, transitions, costs and endpoints for GPUNetworkTimeRouting.`,
    preview: {kind: 'shortest-path', caption: 'Illustration of a route through a network.'},
    related: ['overture-transportation-extract', 'network-time-routing', 'network-line-graph'],
    reference: 'api/gpu-network/overture-transportation-extract',
    maturity: 'experimental'
  },
  {
    id: 'network-centrality',
    symbol: 'GPUNetworkCentrality',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network centrality',
    summary:
      'Radius-bounded betweenness and closeness of a weighted road network, exact or estimated from pivots.',
    explanation:
      'Finds the streets and junctions that carry the most shortest paths. Searches from pivot nodes feed Brandes accumulation; sample pivots to scale to large networks. It needs the network and its transpose.',
    dataTypes: {input: ['network'], output: ['network']},
    useCases: ['find-patterns', 'measure'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology',
        required: true,
        description: 'Forward CSR network.'
      },
      {
        name: 'reverseTopology',
        type: 'GPUNetworkTopology',
        required: true,
        description: 'Same edges reversed, with identical weights.'
      },
      {
        name: 'pivotNodes',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Nodes to measure from; all nodes is exact.'
      },
      {
        name: 'costLimit',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Radius: paths longer than this are ignored.'
      },
      {
        name: 'betweennessScale',
        type: 'number | undefined',
        description: 'Scale; use nodeCount / pivotCount when sampling.'
      },
      {name: 'laneCount', type: 'number | undefined', description: 'Pivots processed per batch.'},
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '64',
        description: 'Round budget per phase.'
      },
      {
        name: 'output',
        type: 'GPUNetworkCentralityOutput',
        required: true,
        description: 'betweenness, closeness, harmonicCloseness, reachedCounts.'
      }
    ],
    outputs: [
      {
        name: 'betweenness',
        type: "GraphDataView<'float32'>",
        description: 'Shortest paths through each node (optional).'
      },
      {
        name: 'edgeBetweenness',
        type: "GraphDataView<'float32'>",
        description: 'Shortest paths through each edge (optional).'
      },
      {
        name: 'closeness',
        type: "GraphDataView<'float32'>",
        description: 'Closeness per pivot (optional).'
      },
      {
        name: 'harmonicCloseness',
        type: "GraphDataView<'float32'>",
        description: 'Harmonic closeness per pivot (optional).'
      },
      {
        name: 'status.converged',
        type: "GraphDataView<'uint32'>",
        description: '1 when every phase finished.'
      }
    ],
    example: `import {GPUNetworkCentrality} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkCentrality({
  topology,
  reverseTopology,
  pivotNodes: pivots.importToGraph(graph),
  costLimit: radius.importToGraph(graph),
  betweennessScale: nodeCount / pivotCount,
  output: {betweenness, closeness, status: {converged}}
}));`,
    preview: {
      kind: 'network',
      caption: 'The busiest streets stand out as thick, bright edges.',
      seed: 4325
    },
    related: ['network-structure', 'network-statistics', 'network-reachability'],
    lensScenario: 'gpu-network.network-centrality',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-structure',
    symbol: 'GPUNetworkStructure',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network structure',
    summary:
      'Exact strong components, bridges, articulation points and biconnected components on GPU-resident CSR.',
    explanation:
      'Finds the weak spots of a network: roads whose loss disconnects it, and islands that cannot reach the rest. Results are exact within the bounds of the algorithm. Choose which outputs to compute by supplying them.',
    dataTypes: {input: ['network'], output: ['network', 'table']},
    useCases: ['find-patterns', 'measure'],
    domains: ['transport', 'ecology'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkAdjacency',
        required: true,
        description: 'CSR network, connectivity only.'
      },
      {
        name: 'reverseEdgeSlots',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Reverse slot of every CSR edge.'
      },
      {
        name: 'output',
        type: '{strongComponents?}',
        required: true,
        description: 'strongComponents, bridges, articulationPoints, biconnectedComponents.'
      }
    ],
    outputs: [
      {
        name: 'strongComponents',
        type: "GraphDataView<'uint32'>",
        description: 'Strongly connected component label per node.'
      },
      {
        name: 'bridges',
        type: "GraphDataView<'uint32'>",
        description: 'Edges whose removal disconnects the graph.'
      },
      {
        name: 'articulationPoints',
        type: "GraphDataView<'uint32'>",
        description: 'Nodes whose removal disconnects the graph.'
      },
      {
        name: 'biconnectedComponents',
        type: "GraphDataView<'uint32'>",
        description: 'Biconnected component label per edge.'
      }
    ],
    example: `import {GPUNetworkStructure} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkStructure({
  topology,
  reverseEdgeSlots: reverseSlots.importToGraph(graph),
  output: {bridges, articulationPoints, strongComponents}
}));`,
    preview: {
      kind: 'network',
      caption: 'Bridges and cut points glow where the network is fragile.',
      seed: 4326
    },
    related: ['network-centrality', 'network-statistics', 'network-disruption'],
    lensScenario: 'gpu-network.network-structure',
    reference: 'api/gpu-network/expansion',
    maturity: 'stable'
  },
  {
    id: 'network-audit',
    symbol: 'GPUNetworkAudit',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Directed network topology audit',
    summary:
      'Reports source-indexed road topology issues, from duplicate edges to one-way dead ends and weak islands.',
    explanation:
      'Supply physical road endpoints and lengths or a full network-noding result. Caller metadata distinguishes intentional termini and known parallel links from candidates for review. The report preserves the source network.',
    interpretation: {
      summary:
        'Probe a source issue, reduce the component budget to see local diagnostics, or reduce output capacity to see the stable node-first prefix.',
      cautions: [
        {
          text: 'Limits are 1,048,576 node slots, 1,048,576 physical edge slots, and 2,097,152 issue rows. Positive edge capacity requires a node slot. Device storage limits also apply.'
        },
        {
          text: 'The component budget is 0–256 rounds, default 32. Budget exhaustion, input loss, invalid rows, unresolved matches, and output overflow clear completeness.'
        },
        {
          text: 'Lengths and equivalence keys come from the caller. Geometric overshoot and undershoot searches require a separate pass.'
        },
        {
          text: 'Packed noding counts and loss views use their first word. Completeness certificates use one row.'
        }
      ]
    },
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['find-patterns', 'measure'],
    domains: ['transport', 'data-engineering'],
    params: [
      {
        name: 'network',
        type: 'GPUNetworkAuditNetwork',
        required: true,
        description: 'Physical endpoints and lengths in source order, or a full noding result.'
      },
      {
        name: 'edgeDirections',
        type: "GraphDataView<'uint32'>",
        default: '3 (both directions)',
        description: '1 permits forward travel, 2 reverse, 3 both, and 0 closes the road.'
      },
      {
        name: 'edgeGroups',
        type: "GraphDataView<'uint32'>",
        description: 'Geometry and routing equivalence keys. Use 0xffffffff for unknown evidence.'
      },
      {
        name: 'preservedNodes',
        type: "GraphDataView<'uint32'>",
        description: 'Nonzero for nodes to preserve, including intentional termini.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '32',
        description: 'Weak-component rounds, 0–256. Zero skips nontrivial component solving.'
      },
      {
        name: 'output',
        type: 'GPUNetworkAuditOutput',
        required: true,
        description: 'Caller-owned packed issue columns and one-row status views.'
      }
    ],
    outputs: [
      {
        name: 'ids',
        type: "GraphDataView<'uint32'>",
        description: 'Source node or physical edge row.'
      },
      {
        name: 'issueFlags',
        type: "GraphDataView<'uint32'>",
        description: 'Issue bits identify the source domain and all findings for the row.'
      },
      {
        name: 'relatedRows',
        type: "GraphDataView<'uint32'>",
        description: 'Lowest equivalent edge row, island root, or 0xffffffff.'
      },
      {
        name: 'degrees',
        type: "GraphDataView<'uint32x3'>",
        description: 'Physical, incoming, and outgoing degrees for node rows. Zero for edge rows.'
      },
      {
        name: 'status',
        type: "GPUNetworkAuditOutput['status']",
        description: 'Issue counts, input loss, overflow, convergence and completeness.'
      }
    ],
    example: `import {GPUNetworkAudit} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkAudit({
  network: {nodeCount, edges: {fromNodes, toNodes, lengths}},
  edgeDirections,
  edgeGroups,
  preservedNodes,
  output: {ids, issueFlags, relatedRows, degrees, status}
}));`,
    preview: {
      kind: 'network',
      caption: 'Probe published node and edge issues on a synthetic road network.',
      seed: 4326
    },
    related: ['network-structure', 'network-noding', 'street-simplification'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'network-statistics',
    symbol: 'GPUNetworkStatistics',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network statistics',
    summary:
      'Reduces a network to a compact summary: counts, components, degree histogram and community sizes.',
    explanation:
      'Best for a stats panel that updates as filters change. One GPU pass counts live nodes and edges, finds weak components and bins degrees. All results are packed in a single uint32 view.',
    dataTypes: {input: ['network'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['transport', 'data-engineering'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkAdjacency',
        required: true,
        description: 'CSR network, connectivity only.'
      },
      {name: 'directed', type: 'boolean | undefined', description: 'Treat edge slots as directed.'},
      {
        name: 'nodeMask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero entries are live nodes.'
      },
      {
        name: 'edgeMask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero entries are live edge slots.'
      },
      {
        name: 'communities',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional community labels to summarize.'
      },
      {
        name: 'degreeBinCount',
        type: 'number | undefined',
        default: '32',
        description: 'Number of degree histogram bins.'
      },
      {
        name: 'degreeBinning',
        type: '"linear" | "log2" | undefined',
        description: "'linear' or 'log2' degree bins."
      },
      {
        name: 'output',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Packed summary words.'
      }
    ],
    outputs: [
      {
        name: 'output',
        type: "GraphDataView<'uint32'>",
        description: 'Counts, component stats and degree histogram, packed.'
      }
    ],
    example: `import {GPUNetworkStatistics} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkStatistics({
  topology,
  nodeMask: liveNodes.importToGraph(graph),
  degreeBinCount: 16,
  degreeBinning: 'log2',
  output: summary
}));
// decode \`summary\` with the statistics layout helpers on the CPU`,
    preview: {kind: 'histogram', caption: 'Degree distribution of the live network.', seed: 4327},
    related: ['network-analytics-columns', 'network-structure', 'network-subgraph-filter'],
    lensScenario: 'gpu-network.network-statistics',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'street-statistics',
    symbol: 'GPUStreetStatistics',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Street statistics',
    summary:
      'Summarizes grouped physical road segments by street with length, counts and circuity.',
    explanation:
      'Give each physical segment once, grouped by street, with both measurements in the same unit. Circuity divides total usable segment length by total usable endpoint distance and is undefined when that distance totals zero. Measurements must be zero or normal float32, segment lengths may reach 2^95, and circuity may reach 2^127.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'streetOffsets',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Segment partition offsets. Repeated offsets describe empty streets.'
      },
      {
        name: 'segmentLengths',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Path length per physical segment.'
      },
      {
        name: 'segmentEndpointDistances',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Straight-line endpoint distance per segment, at most its path length.'
      },
      {
        name: 'output',
        type: 'GPUStreetStatisticsOutput',
        required: true,
        description: 'Per-street output columns and a scalar completeness view.'
      }
    ],
    outputs: [
      {
        name: 'segmentCount',
        type: "GraphDataView<'uint32'>",
        description: 'Number of physical segments assigned to each street.'
      },
      {
        name: 'validCount',
        type: "GraphDataView<'uint32'>",
        description: 'Number of segments with usable measurements.'
      },
      {
        name: 'sum',
        type: "GraphDataView<'float32'>",
        description: 'Sum of usable path lengths per street.'
      },
      {
        name: 'mean',
        type: "GraphDataView<'float32'>",
        description: 'Usable length sum divided by validCount.'
      },
      {
        name: 'circuity',
        type: "GraphDataView<'float32'>",
        description: 'Ratio of usable path length sum to endpoint distance sum.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for each street with a usable mean.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'One for a valid partition, all segments accepted and ratios in range.'
      }
    ],
    example: `import {GPUStreetStatistics} from '@luma-contributors/analysis/gpu-network';

// Each output column has streetOffsets.length - 1 rows.
graph.add(new GPUStreetStatistics({
  streetOffsets,
  segmentLengths,
  segmentEndpointDistances,
  output: {segmentCount, validCount, sum, mean, circuity, validity, status: {complete}}
}));`,
    preview: {
      kind: 'histogram',
      caption: 'Circuity by street from synthetic grouped segment measurements.',
      seed: 4335
    },
    related: ['network-statistics', 'network-analytics-columns', 'network-subgraph-filter'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'street-simplification',
    symbol: 'GPUStreetSimplification',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Street simplification',
    summary:
      'Contracts eligible degree-two street chains and retains source-edge order, directions and terminal bearings.',
    explanation:
      'Supply physical links with planar XY and mark routing endpoints to preserve. Edge and chain capacities are at most 2^20, nodes at most 2^22, and each of two doubling stages uses at most ceil(log2(max(1, edge count))) rounds, subject to device bindings. Nonzero coordinate magnitudes span 2^-103 through 2^120, and costs are zero, normal positive float32 through 2^95, or infinity for one closed direction.',
    interpretation: {
      summary:
        'Each output chain retains ordered provenance. Its directional costs are float32 tree sums.',
      cautions: [
        {
          text: 'Route on the original ordered graph and costs when per-edge rounding or ties matter. routingSource retains the original physical edge views and node count.'
        },
        {
          text: 'Read only the published prefixes. Check complete before treating the chains as the full input network.'
        }
      ]
    },
    dataTypes: {input: ['network', 'points', 'table'], output: ['network', 'table']},
    useCases: ['transform', 'summarize'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'edgeNodes',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: 'Original endpoint rows, one pair per physical link.'
      },
      {
        name: 'edgeIds',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Application IDs by edge row. 0xffffffff is reserved.'
      },
      {
        name: 'weights',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Forward and reverse costs. Positive infinity closes one direction.'
      },
      {
        name: 'nodePositions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Original node positions in a planar native XY frame.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Planar coordinate space and native metric.'
      },
      {
        name: 'preservedNodes',
        type: 'GraphDataView<"uint32">',
        description: 'Nonzero by node row to keep the original node.'
      },
      {
        name: 'output',
        type: 'GPUStreetSimplificationOutput',
        required: true,
        description: 'Canonical chain IDs, chain columns, ordered provenance and status.'
      }
    ],
    outputs: [
      {
        name: 'ids',
        type: 'GraphDataView<"uint32">',
        description: 'Canonical outward half-edge, twice the source row plus one if reversed.'
      },
      {
        name: 'chainNodes',
        type: 'GraphDataView<"uint32x2">',
        description: 'Original endpoints per published chain.'
      },
      {
        name: 'chainCosts',
        type: 'GraphDataView<"float32x2">',
        description: 'Directional float32 tree sums in endpoint order.'
      },
      {
        name: 'endpointBearings',
        type: 'GraphDataView<"float32x4">',
        description: 'Outward terminal XY displacements at both endpoints.'
      },
      {
        name: 'chainOffsets',
        type: 'GraphDataView<"uint32">',
        description: 'Provenance offsets ending at chainOffsets[status.count].'
      },
      {
        name: 'sourceEdgeIds, sourceEdgeRows',
        type: 'GraphDataView<"uint32">',
        description: 'Application IDs and original physical edge rows in chain traversal order.'
      },
      {
        name: 'sourceEdgeDirections',
        type: 'GraphDataView<"uint32">',
        description: 'Zero follows the source endpoint order and one reverses it.'
      },
      {
        name: 'status',
        type: "GPUStreetSimplificationOutput['status']",
        description: 'Scalar count, requiredCount, overflow, invalidCount and complete.'
      }
    ],
    example: `import {GPUStreetSimplification} from '@luma-contributors/analysis/gpu-network';

const simplification = new GPUStreetSimplification({
  edgeNodes, edgeIds, weights, nodePositions, preservedNodes,
  output: {
    ids, chainNodes, chainCosts, endpointBearings, chainOffsets,
    sourceEdgeIds, sourceEdgeRows, sourceEdgeDirections,
    status: {count, requiredCount, overflow, invalidCount, complete}
  }
});
graph.add(simplification);
const routingSource = simplification.routingSource;
`,
    preview: {
      kind: 'network',
      caption: 'Original streets and the chords of contracted chains at a synthetic junction.',
      seed: 4336
    },
    related: ['street-turn-angles', 'street-statistics', 'network-line-graph'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'street-turn-angles',
    symbol: 'GPUStreetTurnAngles',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Street turn angles',
    summary: 'Measures requested directed street turns and summarizes absolute angles by group.',
    explanation:
      'Measure each requested angle in planar radians from the terminal segments rather than the endpoint chords. Pairs and groups are capped at 2^22 each and chain capacity at 2^20, subject to device bindings. Unusable pairs, including near reversals outside the exact orientation exponent span, produce NaN.',
    interpretation: {
      summary:
        'Positive angles turn counterclockwise in XY. Exact U-turns give +π, and group means use absolute angles.',
      cautions: [
        {
          text: 'The partition must span every requested pair. Valid pairs inside a partial chain prefix may contribute while inputIncomplete is set.'
        }
      ]
    },
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'streets',
        type: "Pick<GPUStreetSimplificationOutput, 'chainNodes' | 'chainCosts' | 'endpointBearings' | 'status'>",
        required: true,
        description: 'Chain nodes, costs, terminal displacements and all five status words.'
      },
      {
        name: 'turnPairs',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: 'Incoming and outgoing oriented chain rows.'
      },
      {
        name: 'turnOffsets',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'CSR partition from zero through the pair count, with at least one group.'
      },
      {
        name: 'output',
        type: 'GPUStreetTurnAnglesOutput',
        required: true,
        description: 'Signed angles, group summaries and scalar status.'
      }
    ],
    outputs: [
      {
        name: 'signedAngles',
        type: 'GraphDataView<"float32">',
        description: 'Signed radians per pair or NaN for a rejected pair.'
      },
      {
        name: 'validCount',
        type: 'GraphDataView<"uint32">',
        description: 'Usable pair count per group.'
      },
      {
        name: 'sum',
        type: 'GraphDataView<"float32">',
        description: 'Sum of absolute radians per group.'
      },
      {
        name: 'mean',
        type: 'GraphDataView<"float32">',
        description: 'Mean absolute radians or NaN when the group has no usable pair.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'One for a group with at least one usable pair.'
      },
      {
        name: 'status.invalidCount',
        type: 'GraphDataView<"uint32">',
        description: 'Rejected pairs in a well-formed partition.'
      },
      {
        name: 'status.inputIncomplete',
        type: 'GraphDataView<"uint32">',
        description: 'One if chain input is incomplete.'
      },
      {
        name: 'status.complete',
        type: 'GraphDataView<"uint32">',
        description: 'One for complete chain input, a valid partition and all pairs usable.'
      }
    ],
    example: `import {GPUStreetTurnAngles} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUStreetTurnAngles({
  streets: simplificationOutput,
  turnPairs,
  turnOffsets,
  output: {
    signedAngles, validCount, sum, mean, validity,
    status: {complete, invalidCount, inputIncomplete}
  }
}));`,
    preview: {
      kind: 'histogram',
      caption: 'Signed turns from terminal bearings at a synthetic junction.',
      seed: 4337
    },
    related: ['street-simplification', 'street-statistics', 'network-line-graph'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'street-parcel-extraction',
    symbol: 'GPUStreetParcelExtraction',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Street parcel extraction',
    summary:
      'Extracts bounded blocks as polygons with directed boundary edges from a noded street network.',
    explanation:
      'The network must remain planar and noded after replacing piece endpoints with snapped nodes. The reference route caps stored edge rows and positions at 4,096 each, node rows at 8,192 and the serial peel at 8,192 directed slots. Coordinates must be finite, with nonzero magnitudes from 2⁻⁴⁰ to float32(10¹²), inclusive, for exact vertex matching.',
    dataTypes: {input: ['network'], output: ['polygons', 'table']},
    useCases: ['transform'],
    domains: ['urban', 'cartography'],
    params: [
      {
        name: 'network',
        type: "GPUStreetParcelExtractionProps['network']",
        required: true,
        description: 'Noded street geometry, endpoints, live counts and loss flags.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Native or local planar context. Use the tracer’s frame.'
      },
      {
        name: 'subdivision',
        type: 'GPUStreetParcelSubdivisionOptions',
        description: 'Optional packed cut line and separate child parcel destinations.'
      },
      {
        name: 'output',
        type: 'GPUStreetParcelExtractionOutput',
        required: true,
        description: 'Separate polygon, boundary provenance and scalar status views.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: "GPUStreetParcelExtractionOutput['geometry']",
        description: 'Counterclockwise shells with clockwise holes, published as whole parcels.'
      },
      {
        name: 'sourceFeatureRows',
        type: "GraphDataView<'uint32'>",
        description: 'Noded street edge row for the first segment of each shell.'
      },
      {
        name: 'boundaryHalfEdges',
        type: "GraphDataView<'uint32'>",
        description: 'One word per live vertex, twice the edge row plus one for reverse.'
      },
      {
        name: 'status',
        type: 'GPUStreetParcelExtractionStatus',
        description: 'Whole-parcel counts, overflow, source loss and completeness.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUTensorFieldStreetTracing,
  GPUStreetParcelExtraction,
  type GPUStreetParcelExtractionOutput
} from '@luma-contributors/analysis/gpu-network';

declare const graph: GPUCommandGraph;
declare const tracer: GPUTensorFieldStreetTracing;
declare const parcels: GPUStreetParcelExtractionOutput;

graph.add(tracer);
graph.add(new GPUStreetParcelExtraction({
  network: tracer.props.output.network,
  spatialContext: tracer.spatialContext,
  output: parcels
}));`,
    preview: {
      kind: 'polygons',
      caption: 'Probe a boundary for its source street edge, or reduce the output slots.'
    },
    related: [
      'tensor-street-tracing',
      'street-parcel-subdivision',
      'network-noding',
      'street-statistics'
    ],
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'experimental'
  },
  {
    id: 'synthetic-road-scene',
    symbol: 'GPUSyntheticRoadScene',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Seeded road networks and trajectories',
    summary:
      'Generates seeded planar roads and timestamped walks with ground-truth routes and directed edge volumes.',
    explanation:
      'Use the graph and fixes for map matching and bind the optional demand columns directly to traffic assignment. The native planar grid has 2–256 nodes per axis, up to 128 traversals per track and up to 1,048,576 traversals in total. The graph uses up to 15 command nodes, with exactly sized packed views in distinct buffers and at least eight storage buffers per shader stage.',
    interpretation: {
      summary: 'Each edge volume counts passages along the generated walks in one direction.',
      cautions: [
        {text: 'A shortest-path assignment can take a different route between the same OD nodes.'},
        {text: 'Noisy fixes can leave opposing directions ambiguous.'}
      ]
    },
    dataTypes: {input: ['table'], output: ['network', 'trajectories', 'table']},
    useCases: ['simulate'],
    domains: ['transport'],
    params: [
      {
        name: 'columns',
        type: 'number',
        required: true,
        description: 'Nodes along x, from 2 through 256.'
      },
      {
        name: 'rows',
        type: 'number',
        required: true,
        description: 'Nodes along y, from 2 through 256.'
      },
      {
        name: 'stepsPerTrack',
        type: 'number',
        required: true,
        description: 'Directed traversals per track, from 1 through 128.'
      },
      {
        name: 'trackIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Stable IDs. Repeated IDs generate identical tracks and each counts.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Five words. Spacing and time use 2⁻¹⁰–2¹⁶, and noise uses 0–0.25.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        default: 'Unitless native planar',
        description: 'Native planar distance from a grid origin of (0, 0).'
      },
      {
        name: 'output',
        type: 'GPUSyntheticRoadSceneOutput',
        required: true,
        description: 'Packed views sized by getGPUSyntheticRoadSceneShape.'
      }
    ],
    outputs: [
      {
        name: 'topology',
        type: 'Required<GPUNetworkTopology>',
        description: 'Directed CSR, planar lengths and row-major node positions.'
      },
      {
        name: 'positions / cleanPositions',
        type: "GraphDataView<'float32x2'>",
        description: 'Observed and clean fixes at two samples per traversal, in track order.'
      },
      {
        name: 'timestamps',
        type: "GraphDataView<'float32'>",
        description: 'Seconds from synthetic time zero, restarting for each track.'
      },
      {
        name: 'trackOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Track start rows and the terminal observation offset.'
      },
      {
        name: 'odPairs',
        type: "GraphDataView<'uint32x2'>",
        description: 'Start and end node rows, one pair per track.'
      },
      {
        name: 'traversedEdges',
        type: "GPUSyntheticRoadSceneOutput['traversedEdges']",
        description: 'Ground-truth directed CSR edge rows and traversal counts per track.'
      },
      {
        name: 'edgeVolumes',
        type: "GraphDataView<'uint32'>",
        description: 'Exact walked counts per directed edge, including repeated passages.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable scene. Zero when raw float settings are invalid.'
      }
    ],
    example: `import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUSyntheticRoadScene,
  getGPUSyntheticRoadSceneParameterValues,
  type GPUSyntheticRoadSceneOutput
} from '@luma-contributors/analysis/gpu-network';

declare const graph: GPUCommandGraph;
declare const trackIds: GraphDataView<'uint32'>;
declare const output: GPUSyntheticRoadSceneOutput;
declare const uploadWords: (words: Uint32Array) => GraphDataView<'uint32'>;

graph.add(new GPUSyntheticRoadScene({
  columns: 9, rows: 7, stepsPerTrack: 23, trackIds, output,
  parameters: uploadWords(getGPUSyntheticRoadSceneParameterValues({
    seed: 0xdeadbeef, scenario: 71, roadSpacing: 8.3, timeStepSeconds: 0.7,
    observationNoiseFraction: 0.15
  }))
}));`,
    preview: {
      kind: 'trajectories',
      caption: 'Seeded roads with blue clean fixes and orange noisy observations.',
      seed: 0xdeadbeef
    },
    related: ['map-matching', 'map-matched-edge-volumes', 'tensor-street-tracing'],
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'experimental'
  },
  {
    id: 'street-parcel-subdivision',
    symbol: 'GPUStreetParcelSubdivision',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Street parcel subdivision',
    summary:
      'Cuts simple convex street blocks into child pairs with parent and street-edge provenance.',
    explanation:
      'One directed line cuts each simple counterclockwise convex shell once. Tangencies emit no children, holes are unsupported and exhausted destinations drop whole pairs. The pass supports up to 8,192 stored parents, rings and positions independently.',
    interpretation: {
      summary: 'Children are ordered by parent row, with the left-of-line child first.',
      cautions: [
        {
          text: 'Use the extraction frame with finite coordinates and nonzero float32 magnitudes from 2⁻⁴⁰ through float32(10¹²).'
        },
        {
          text: 'The stage must certify total area change from rounded hits within 2⁻²⁰ of parent area and each oblique hit’s line distance within 2⁻²⁰ times its source edge’s larger axis extent.'
        },
        {
          text: 'Child capacity is at most twice the stored parent capacity. Position capacity is at most the stored input positions plus four per stored parent.'
        }
      ]
    },
    dataTypes: {input: ['polygons'], output: ['polygons', 'table']},
    useCases: ['transform'],
    domains: ['urban', 'cartography'],
    params: [
      {
        name: 'blocks',
        type: 'GPUStreetParcelExtractionOutput',
        required: true,
        description: 'Certified planar block geometry and directed street provenance.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Native or local planar context in the extraction frame.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32x4'>",
        required: true,
        description: 'One replayable row [firstX, firstY, secondX, secondY] for an infinite line.'
      },
      {
        name: 'output',
        type: 'GPUStreetParcelSubdivisionOutput',
        required: true,
        description: 'Separate child geometry, provenance, parent codes and scalar status.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: "GPUStreetParcelSubdivisionOutput['geometry']",
        description: 'One implicitly closed counterclockwise ring per published child.'
      },
      {
        name: 'sourceFeatureRows',
        type: "GraphDataView<'uint32'>",
        description: 'Source block row for each live child.'
      },
      {
        name: 'boundaryHalfEdges',
        type: "GraphDataView<'uint32'>",
        description: 'Inherited directed street half-edge per vertex, with 0xffffffff at cuts.'
      },
      {
        name: 'subdivisionCodes',
        type: "GraphDataView<'uint32'>",
        description: 'One STREET_PARCEL_SUBDIVISION_CODES value per stored parent.'
      },
      {
        name: 'status',
        type: 'GPUStreetParcelSubdivisionStatus',
        description: 'Pair-aligned child counts, overflow, source loss and completeness.'
      }
    ],
    example: `import type {Buffer} from '@luma.gl/core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUStreetParcelSubdivision,
  getGPUStreetParcelSubdivisionParameterValues,
  type GPUStreetParcelExtractionOutput,
  type GPUStreetParcelSubdivisionOutput
} from '@luma-contributors/analysis/gpu-network';

declare const graph: GPUCommandGraph;
declare const blocks: GPUStreetParcelExtractionOutput;
declare const children: GPUStreetParcelSubdivisionOutput;
declare const cutLineBuffer: Buffer;
// The packed graph view of cutLineBuffer.
declare const cutLine: GraphDataView<'float32x4'>;

cutLineBuffer.write(getGPUStreetParcelSubdivisionParameterValues([2, 0], [6, 8]));
graph.add(new GPUStreetParcelSubdivision({blocks, parameters: cutLine, output: children}));`,
    preview: {
      kind: 'polygons',
      caption: 'Steer a directed line across convex blocks to see the child parcels.'
    },
    related: ['street-parcel-extraction', 'tensor-street-tracing', 'street-turn-angles'],
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'experimental'
  },
  {
    id: 'network-analytics-columns',
    symbol: 'GPUNetworkAnalyticsColumns',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network analytics columns',
    summary:
      'Publishes node-aligned degree, in-degree and component columns, with normalized variants for styling.',
    explanation:
      'Colors or size nodes by structure in a deck.gl layer. Each column is a raw value, with an optional zero-to-one normalized copy from a GPU min/max reduction. Components use label propagation.',
    dataTypes: {input: ['network'], output: ['table']},
    useCases: ['measure', 'classify'],
    domains: ['transport', 'data-engineering'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkAdjacency',
        required: true,
        description: 'CSR network, connectivity only.'
      },
      {
        name: 'reverseTopology',
        type: 'GPUNetworkAdjacency | "offsets">',
        description: 'Reverse CSR, needed for in-degree.'
      },
      {
        name: 'degree',
        type: 'GPUNetworkAnalyticsColumn<"uint32"> | undefined',
        description: 'Outgoing degree column and optional normalized copy.'
      },
      {
        name: 'inDegree',
        type: 'GPUNetworkAnalyticsColumn<"uint32"> | undefined',
        description: 'Incoming degree column and optional normalized copy.'
      },
      {
        name: 'components',
        type: '{output, maximumIterations?}',
        description: 'Weak component labels with iteration cap.'
      }
    ],
    outputs: [
      {
        name: 'degree.output',
        type: "GraphDataView<'uint32'>",
        description: 'Outgoing degree per node.'
      },
      {
        name: 'degree.normalized',
        type: "GraphDataView<'float32'>",
        description: 'Degree scaled to 0 to 1 (optional).'
      },
      {
        name: 'inDegree.output',
        type: "GraphDataView<'uint32'>",
        description: 'Incoming degree per node.'
      },
      {
        name: 'components.output',
        type: "GraphDataView<'uint32'>",
        description: 'Component label per node.'
      }
    ],
    example: `import {GPUNetworkAnalyticsColumns} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkAnalyticsColumns({
  topology,
  reverseTopology: {offsets: reverseOffsets, neighbors: reverseNeighbors},
  degree: {output: degree, normalized: degreeNormalized},
  inDegree: {output: inDegree},
  components: {output: components, maximumIterations: 32}
}));`,
    preview: {kind: 'network', caption: 'Nodes sized and colored by degree.', seed: 4328},
    related: ['network-statistics', 'network-centrality'],
    lensScenario: 'gpu-network.network-analytics-columns',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-neighborhood',
    symbol: 'GPUNetworkNeighborhood',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network neighborhood',
    summary:
      'The k-hop ego network around start nodes: hop distances, node and edge masks, compact id lists.',
    explanation:
      'Best for click-to-explore in a graph view: show what is within a few hops of a node. Hop counts are computed breadth-first from per-frame starts. Masks drive highlighting; compact lists feed draw calls.',
    dataTypes: {input: ['network'], output: ['network']},
    useCases: ['relate', 'find-patterns'],
    domains: ['data-engineering', 'transport'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkAdjacency',
        required: true,
        description: 'CSR network, connectivity only.'
      },
      {
        name: 'startNodes',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Ego nodes, rewritten every frame.'
      },
      {
        name: 'startCount',
        type: 'number | GraphDataView<"uint32"> | undefined',
        description: 'Number of starts, compiled in or per frame.'
      },
      {
        name: 'hops',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Hop limit as a one-row view.'
      },
      {name: 'maximumHops', type: 'number | undefined', description: 'Compile-time cap on hops.'},
      {
        name: 'output',
        type: 'GPUNetworkNeighborhoodOutput',
        required: true,
        description: 'hopDistances, nodeMask, edgeMask, compact node and edge lists.'
      }
    ],
    outputs: [
      {
        name: 'hopDistances',
        type: "GraphDataView<'uint32'>",
        description: 'Hops from the nearest start per node.'
      },
      {
        name: 'nodeMask',
        type: "GraphDataView<'uint32'>",
        description: '1 for nodes inside the neighborhood (optional).'
      },
      {
        name: 'edgeMask',
        type: "GraphDataView<'uint32'>",
        description: '1 for induced edge slots (optional).'
      },
      {
        name: 'nodes',
        type: 'GPUCompactOutput',
        description: 'Compact list of neighborhood nodes (optional).'
      }
    ],
    example: `import {GPUNetworkNeighborhood} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkNeighborhood({
  topology,
  startNodes: picked.importToGraph(graph),
  hops: hops.importToGraph(graph),
  maximumHops: 6,
  output: {hopDistances, nodeMask, edgeMask}
}));`,
    preview: {
      kind: 'network',
      caption: 'Click a node; rings of neighbors light up hop by hop.',
      seed: 4329
    },
    related: ['network-subgraph-filter', 'network-reachability'],
    lensScenario: 'gpu-network.network-neighborhood',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-subgraph-filter',
    symbol: 'GPUNetworkSubgraphFilter',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network subgraph filter',
    summary:
      'Turns attribute and time predicates on nodes and edges into a consistent induced subgraph.',
    explanation:
      'Best for brushing and time sliders on a network: keep nodes and edges that pass, drop edges whose ends fail. Masks and compact lists come out on the GPU. Optionally drop isolated nodes and emit the induced topology.',
    dataTypes: {input: ['network', 'table'], output: ['network']},
    useCases: ['transform', 'relate'],
    domains: ['data-engineering', 'transport'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkAdjacency',
        required: true,
        description: 'CSR network, connectivity only.'
      },
      {
        name: 'nodeColumns',
        type: 'readonly GraphDataView<"float32">[] | undefined',
        description: 'Float columns with node attributes.'
      },
      {
        name: 'edgeColumns',
        type: 'readonly GraphDataView<"float32">[] | undefined',
        description: 'Float columns with edge attributes.'
      },
      {
        name: 'edgeTimes',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Per-edge time stamps.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Per-frame ranges for the predicates.'
      },
      {
        name: 'dropIsolated',
        type: 'boolean | undefined',
        description: 'Drop nodes left without edges.'
      },
      {name: 'directed', type: 'boolean | undefined', description: 'Treat edge slots as directed.'},
      {
        name: 'output',
        type: 'GPUNetworkSubgraphFilterOutput',
        required: true,
        description: 'nodeMask, edgeMask, counts, compact lists, induced topology.'
      }
    ],
    outputs: [
      {name: 'nodeMask', type: "GraphDataView<'uint32'>", description: '1 for surviving nodes.'},
      {
        name: 'edgeMask',
        type: "GraphDataView<'uint32'>",
        description: '1 for surviving edge slots.'
      },
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        description: 'Live node and edge counts (optional).'
      },
      {
        name: 'inducedTopology',
        type: 'GPUNetworkSubgraphFilterInducedTopology',
        description: 'Compacted CSR of the subgraph (optional).'
      }
    ],
    example: `import {GPUNetworkSubgraphFilter} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkSubgraphFilter({
  topology,
  edgeColumns: [speed, volume],
  edgeTimes: times.importToGraph(graph),
  parameters: ranges.importToGraph(graph),
  dropIsolated: true,
  output: {nodeMask, edgeMask, counts}
}));`,
    preview: {kind: 'network', caption: 'Drag a range: edges outside it fade out.', seed: 4330},
    related: ['network-neighborhood', 'network-statistics'],
    lensScenario: 'gpu-network.network-subgraph-filter',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-coarsening',
    symbol: 'GPUNetworkCoarsening',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network coarsening',
    summary:
      'Collapses a network by group label into a summary graph of compound nodes, centroids and weighted edges.',
    explanation:
      'Best for zoomed-out views of huge networks: one node per community or tile. Group nodes counts, centroids, bounds and value sums are computed on the GPU. Edges between groups are merged with counts and weights.',
    dataTypes: {input: ['network'], output: ['network']},
    useCases: ['summarize', 'transform'],
    domains: ['data-engineering', 'transport'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkAdjacency',
        required: true,
        description: 'CSR network with node positions.'
      },
      {
        name: 'labels',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Group label per node.'
      },
      {
        name: 'groupCapacity',
        type: 'number',
        required: true,
        description: 'Maximum number of groups.'
      },
      {
        name: 'nodeValues',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Optional node value to sum per group.'
      },
      {
        name: 'nodeMask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero entries are live nodes.'
      },
      {name: 'directed', type: 'boolean | undefined', description: 'Treat edge slots as directed.'},
      {
        name: 'fixedPointScale',
        type: 'number | undefined',
        description: 'Optional fixed sum unit (power of two); left out, it follows the data.'
      },
      {
        name: 'output',
        type: 'GPUNetworkCoarseningOutput',
        required: true,
        description: 'Per-group stats and merged group edges.'
      }
    ],
    outputs: [
      {name: 'groupNodeCount', type: "GraphDataView<'uint32'>", description: 'Nodes per group.'},
      {
        name: 'groupCentroid',
        type: "GraphDataView<'float32x2'>",
        description: 'Group centroid (optional).'
      },
      {
        name: 'groupBounds',
        type: "GraphDataView<'float32x4'>",
        description: 'Group bounding box (optional).'
      },
      {
        name: 'edgeTargetGroups',
        type: "GraphDataView<'uint32'>",
        description: 'Target group of each merged edge.'
      },
      {
        name: 'edgeCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Original edges merged into each group edge.'
      },
      {
        name: 'edges',
        type: 'GPUCompactOutput',
        description: 'Superedge list; `ids` is the source group.'
      }
    ],
    example: `import {GPUNetworkCoarsening} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkCoarsening({
  topology,
  labels: communities.importToGraph(graph),
  groupCapacity: 256,
  output: {groupNodeCount, groupCentroid, edges, edgeTargetGroups, edgeCounts}
}));`,
    preview: {
      kind: 'network',
      caption: 'Hundreds of nodes fold into a handful of compound nodes.',
      seed: 4331
    },
    related: ['network-louvain', 'network-statistics'],
    lensScenario: 'gpu-network.network-coarsening',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'graph-signal-filter',
    symbol: 'GPUGraphSignalFilter',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Graph signal filter',
    summary:
      'Smooths a vertex signal or measures band-pass and wavelet responses on a weighted graph.',
    explanation:
      'Use heat to smooth a signal along weighted connections, band-pass to isolate a frequency range, or wavelets to study detail at named scales. Sparse polynomial filtering works directly on the graph.',
    interpretation: {
      summary:
        'Each named band returns a signed response aligned to the input vertex rows. The live run moves a unit pulse and colors the resulting band-pass response.',
      cautions: [
        {text: 'Float32 degree sums can lose contributions from weak edges.'},
        {text: 'Approximation error depends on transfer function, scale and polynomial degree.'},
        {text: 'Scales are caller-selected and the wavelet responses are forward-only.'}
      ]
    },
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['transform', 'find-patterns'],
    domains: ['spatial-statistics', 'data-engineering'],
    params: [
      {
        name: 'topology',
        type: 'GPUGraphSignalFilterTopology',
        required: true,
        description: 'Sorted, symmetric weighted CSR with an optional completeness word.'
      },
      {
        name: 'signal',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One finite value per vertex.'
      },
      {
        name: 'filters',
        type: 'readonly GPUGraphSignalFilterBand[]',
        required: true,
        description: 'One to eight named heat, band-pass or wavelet filters in output order.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Live tolerance and per-band scale and longScale packed by the helper.'
      },
      {
        name: 'polynomialDegree',
        type: 'number | undefined',
        default: '48',
        description: 'Chebyshev approximation degree from 0 to 128.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '16',
        description: 'Power-iteration budget from 0 to 64 for the spectral bound.'
      },
      {
        name: 'output',
        type: 'GPUGraphSignalFilterOutput',
        required: true,
        description: 'Caller-owned response, validity, spectral bound and status views.'
      }
    ],
    outputs: [
      {name: 'filtered', type: "GraphDataView<'float32'>", description: 'Band-major responses.'},
      {name: 'validity', type: "GraphDataView<'uint32'>", description: 'One means usable.'},
      {
        name: 'lambdaUpperBound',
        type: "GraphDataView<'float32'>",
        description: 'One padded spectral upper endpoint.'
      },
      {
        name: 'status',
        type: 'GPUGraphSignalFilterStatus',
        description: 'Scalar completeness, validity, approximation and power-iteration status.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUGraphSignalFilter, getGPUGraphSignalFilterParameterValues}
  from '@luma-contributors/analysis/gpu-network';

const values = getGPUGraphSignalFilterParameterValues([
  {kind: 'bandPass', scale: 0.25, longScale: 1.5}
]);
const parameters = new GPUParameterBuffer(device, {
  id: 'graph-signal-parameters', format: 'float32', length: values.length, values
});
graph.add(new GPUGraphSignalFilter({
  topology, signal,
  filters: [{kind: 'bandPass', name: 'mid-band'}],
  parameters: parameters.importToGraph(graph),
  output
}));`,
    preview: {
      kind: 'network',
      caption: 'Band-pass response to a unit pulse on two grids joined by one edge.'
    },
    related: ['network-neighborhood', 'network-coarsening'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'graph-fourier',
    symbol: 'GPUGraphFourier',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Explicit graph Fourier coefficients',
    summary:
      'Projects a vertex signal onto supplied orthonormal Laplacian modes of a weighted undirected graph.',
    explanation:
      'Each signed coefficient is a float32 inner product with one supplied mode in its original order. The caller supplies the eigenvectors of the symmetric normalized Laplacian in signal vertex order. The GPU checks individual squared norms and publishes validity and completeness.',
    interpretation: {
      summary:
        'Select a vertex to edit its signal. Rotate the two eigenvalue-1 modes of the cycle to see their coefficients change while their combined energy stays fixed for the same signal.',
      cautions: [
        {
          text: 'The caller guarantees graph provenance and mutual orthogonality. Each squared norm must be within 1e-4 of one in float32.'
        },
        {
          text: 'Use 1–16,384 vertices, 1–vertexCount modes and at most 4,194,304 packed basis elements. Signal magnitude is limited to 2^60.'
        },
        {
          text: 'Device buffer and binding limits apply. Requires 256 lanes along X and per workgroup, 3 KiB of workgroup storage and six storage bindings per shader stage, or seven with a certificate.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['transform', 'find-patterns'],
    domains: ['spatial-statistics', 'data-engineering'],
    params: [
      {
        name: 'signal',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Packed real values in vertex order.'
      },
      {
        name: 'basis',
        type: 'GPUGraphFourierBasis',
        required: true,
        description: 'Packed mode vectors and optional upstream status with a complete view.'
      },
      {
        name: 'output',
        type: 'GPUGraphFourierOutput',
        required: true,
        description: 'Caller-owned coefficient, squared-norm, validity and status views.'
      }
    ],
    outputs: [
      {
        name: 'coefficients',
        type: "GraphDataView<'float32'>",
        description: 'One signed coefficient per supplied mode. NaN when unusable.'
      },
      {
        name: 'basisNormSquared',
        type: "GraphDataView<'float32'>",
        description: 'Squared norm for each mode passing the norm check. NaN otherwise.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable coefficient and zero otherwise.'
      },
      {
        name: 'status',
        type: 'GPUGraphFourierStatus',
        description: 'One uint32 each for complete, invalidCount and inputIncomplete.'
      }
    ],
    example: `import {GPUGraphFourier} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUGraphFourier({
  signal,
  basis: {vectors},
  output: {coefficients, basisNormSquared, validity, status}
}));`,
    preview: {
      kind: 'network',
      caption: 'Signed coefficients from a four-vertex cycle with a repeated eigenvalue.'
    },
    related: ['graph-signal-filter', 'graph-coarsening'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'graph-neural-operator',
    symbol: 'GPUGraphNeuralOperator',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Graph neural operator',
    summary: 'Applies one caller-weighted message-passing layer on an irregular directed graph.',
    explanation:
      'Aggregate a weighted mean over retained neighbors, then apply a linear message map and an affine update with optional ReLU. Retained vertices with no retained neighbors use their self features and the bias. The preview uses illustrative weights.',
    interpretation: {
      summary:
        'Updated features follow the original vertex order. Use the validity view to identify usable rows and the completion word to admit the inference.',
      cautions: [
        {text: 'Receivers use sorted unique source indices and edge weights from 2^-40 to 2^40.'},
        {text: 'Supports 1–1,048,576 vertices, up to 8,388,608 slots and 256 slots per row.'},
        {text: 'Device limits and the 32,768-command budget can reduce the supported shape.'},
        {
          text: 'Retained features, model matrices and bias must be finite with magnitude at most 2^32.'
        },
        {
          text: 'Invalid CSR, an incomplete topology certificate or rejected operands suppress inference.'
        },
        {
          text: 'Float32 operations can round or underflow. Training and checkpoint evaluation remain open.'
        }
      ]
    },
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['model', 'transform'],
    domains: ['spatial-statistics', 'data-engineering'],
    params: [
      {
        name: 'topology',
        type: 'GPUGraphNeuralOperatorTopology',
        required: true,
        description: 'Receiver-major weighted CSR with optional completeness word.'
      },
      {
        name: 'inputChannelCount',
        type: 'number',
        required: true,
        description: 'Features per input vertex, from 1 to 64.'
      },
      {
        name: 'messageChannelCount',
        type: 'number',
        required: true,
        description: 'Channels per message, from 1 to 64.'
      },
      {
        name: 'outputChannelCount',
        type: 'number',
        required: true,
        description: 'Features per output vertex, from 1 to 64.'
      },
      {
        name: 'input',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed vertex-major input features.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Nonzero retains a vertex as both a source and receiver.'
      },
      {
        name: 'weights',
        type: 'GPUGraphNeuralOperatorWeights',
        required: true,
        description: 'Caller-owned message and update matrices and update bias.'
      },
      {
        name: 'activation',
        type: 'GPUGraphNeuralOperatorActivation',
        default: "'identity'",
        description: 'Identity or ReLU after the affine update.'
      }
    ],
    outputs: [
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        description: 'Caller-owned vertex-major predictions. NaN marks suppressed rows.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One per usable vertex and zero per masked or suppressed vertex.'
      },
      {
        name: 'status',
        type: 'GPUGraphNeuralOperatorStatus',
        description: 'One uint32 view each for complete and inputIncomplete.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUGraphNeuralOperator, type GPUGraphNeuralOperatorProps}
  from '@luma-contributors/analysis/gpu-network';

declare const graph: GPUCommandGraph;
declare const ports: Pick<GPUGraphNeuralOperatorProps, 'topology' | 'input' | 'weights' | 'output'>;

graph.add(new GPUGraphNeuralOperator({
  ...ports,
  inputChannelCount: 1,
  messageChannelCount: 1,
  outputChannelCount: 1
}));`,
    preview: {
      kind: 'network',
      caption: 'Vertex predictions on a directed weighted graph with illustrative weights.'
    },
    related: ['graph-signal-filter', 'fourier-neural-operator'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'graph-coarsening',
    symbol: 'GPUGraphCoarsening',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Multilevel graph coarsening',
    summary: 'Builds a hierarchy of smaller graphs while preserving directed reachability.',
    explanation:
      'Reciprocal heavy-edge matching merges neighboring nodes into successively smaller graphs. Crossing cost extrema and intra-group diameters bound shortest-path costs. Attempts are limited to 256 slots per source row and the iteration budgets, while fixed-point sums can round away small weights.',
    dataTypes: {input: ['network'], output: ['network']},
    useCases: ['summarize', 'transform'],
    domains: ['data-engineering', 'transport'],
    params: [
      {
        name: 'topology',
        type: "Omit<GPUNetworkAdjacency, 'nodePositions'>",
        required: true,
        description: 'Directed CSR with up to 1,048,576 nodes and 1,048,576 edge slots.'
      },
      {
        name: 'nodeWeights',
        type: "GraphDataView<'float32'>",
        description: 'One mass per original node. Defaults to one.'
      },
      {
        name: 'targetNodeCount',
        type: "number | GraphDataView<'uint32'>",
        required: true,
        description: 'Desired final node count as a number or live one-row view.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Maximum levels (0–32). Equals the output level capacity.'
      },
      {
        name: 'maximumMatchingIterations',
        type: 'number',
        default: '16',
        description: 'Maximum proposal rounds per level (1–32).'
      },
      {
        name: 'output',
        type: 'GPUGraphCoarseningOutput',
        required: true,
        description: 'Distinct output buffers sized to the original graph.'
      }
    ],
    outputs: [
      {
        name: 'levels',
        type: 'readonly GPUGraphCoarseningLevel[]',
        description: 'Per-level CSR, node maps and masses, crossing costs and diameter bounds.'
      },
      {
        name: 'status',
        type: 'GPUGraphCoarseningStatus',
        description: 'Published level count, convergence, budget and validation diagnostics.'
      }
    ],
    example: `import {GPUGraphCoarsening} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUGraphCoarsening({
  topology,
  targetNodeCount: 2,
  maximumIterations: output.levels.length,
  output
}));`,
    preview: {
      kind: 'network',
      caption: 'Original nodes are colored by their group at the last published level.',
      seed: 4336
    },
    related: ['network-coarsening', 'network-statistics'],
    reference: 'api/gpu-network/operators',
    maturity: 'experimental'
  },
  {
    id: 'network-louvain',
    symbol: 'GPUNetworkLouvain',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Louvain communities',
    summary:
      'Reproducible weighted Louvain community detection for small graphs of up to 32 vertices.',
    explanation:
      'Best for communities in small dense graphs, such as flows between a few zones. Modularity moves repeat over levels with a seeded order. The objective trace shows convergence.',
    dataTypes: {input: ['network'], output: ['table']},
    useCases: ['find-patterns'],
    domains: ['urban', 'spatial-statistics'],
    params: [
      {
        name: 'nodeCount',
        type: 'number',
        required: true,
        description: 'Number of vertices (at most 32).'
      },
      {
        name: 'weights',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Symmetric nonnegative row-major adjacency matrix.'
      },
      {name: 'directed', type: 'boolean | undefined', description: 'Treat the matrix as directed.'},
      {
        name: 'seed',
        type: 'number | undefined',
        description: 'Seed for the vertex visiting order.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Resolution gamma and minimum modularity improvement.'
      },
      {
        name: 'maximumLevels',
        type: 'number | undefined',
        default: '8',
        description: 'Aggregation levels.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '16',
        description: 'Local move rounds per level.'
      },
      {
        name: 'output',
        type: '{communities, objectiveTrace}',
        required: true,
        description: 'communities, objectiveTrace, summary.'
      }
    ],
    outputs: [
      {
        name: 'communities',
        type: "GraphDataView<'uint32'>",
        description: 'Community label per vertex.'
      },
      {
        name: 'objectiveTrace',
        type: "GraphDataView<'float32'>",
        description: 'Modularity after each round.'
      },
      {name: 'summary', type: "GraphDataView<'uint32'>", description: 'Level and round counts.'}
    ],
    example: `import {GPUNetworkLouvain} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkLouvain({
  nodeCount: 24,
  weights: flowMatrix.importToGraph(graph),
  parameters: parameters.importToGraph(graph),
  seed: 4332,
  output: {communities, objectiveTrace, summary}
}));`,
    preview: {
      kind: 'point-clusters',
      caption: 'Zones with heavy exchange join one community.',
      seed: 4333
    },
    related: ['network-coarsening', 'flow-aggregation'],
    lensScenario: 'gpu-network.network-louvain',
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'partial'
  },
  {
    id: 'adjacency-matrix',
    symbol: 'GPUAdjacencyMatrix',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Adjacency matrix',
    summary:
      'Bins a graph into an R x R adjacency-matrix image on the GPU, for a matrix view linked to a node-link view.',
    explanation:
      'Shows dense networks as a matrix next to the node-link picture. Edge counts or weight sums are binned at the resolution you choose, honoring masks and a node order. A texture output is ready to sample.',
    dataTypes: {input: ['network'], output: ['raster']},
    useCases: ['summarize', 'classify'],
    domains: ['data-engineering', 'urban'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkAdjacency',
        required: true,
        description: 'Forward CSR network.'
      },
      {name: 'resolution', type: 'number', required: true, description: 'Matrix side R in cells.'},
      {
        name: 'order',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Node-to-row permutation (see Adjacency matrix order).'
      },
      {
        name: 'directed',
        type: 'boolean | undefined',
        description: 'Row is source, column is target.'
      },
      {
        name: 'mirrorSlots',
        type: 'boolean | undefined',
        description: 'Undirected only: mirror counts across the diagonal.'
      },
      {
        name: 'nodeMask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero entries are live nodes.'
      },
      {
        name: 'edgeMask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero entries are live edge slots.'
      },
      {
        name: 'output',
        type: '{counts, weightSums?}',
        required: true,
        description: 'counts, weightSums, maxima and an optional texture.'
      }
    ],
    outputs: [
      {name: 'counts', type: "GraphDataView<'uint32'>", description: 'Edges per matrix cell.'},
      {
        name: 'weightSums',
        type: "GraphDataView<'uint32'>",
        description: 'Fixed-point weight sum per cell (optional).'
      },
      {
        name: 'maximumCount',
        type: "GraphDataView<'uint32'>",
        description: 'Largest count, for color scaling (optional).'
      },
      {
        name: 'texture',
        type: "GraphTextureView<'r32float'>",
        description: 'Matrix image ready to sample (optional).'
      }
    ],
    example: `import {GPUAdjacencyMatrix} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUAdjacencyMatrix({
  topology,
  resolution: 256,
  order: order.importToGraph(graph),
  directed: true,
  output: {counts, maximumCount, texture}
}));`,
    preview: {
      kind: 'cells',
      caption: 'Edges collapse into a matrix whose blocks reveal communities.',
      seed: 4334
    },
    related: ['adjacency-matrix-order', 'network-louvain'],
    lensScenario: 'gpu-network.adjacency-matrix',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'adjacency-matrix-order',
    symbol: 'GPUAdjacencyMatrixOrder',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Adjacency matrix order',
    summary:
      'Computes a node ordering from group labels so communities form blocks in the adjacency matrix.',
    explanation:
      'Best before drawing an adjacency matrix. Nodes are sorted by group, with optional tie keys. The permutation feeds the matrix pass.',
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['transform', 'classify'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'groups',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Group label per node, such as a community.'
      },
      {
        name: 'tieKeys',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional secondary sort key per node.'
      },
      {
        name: 'output',
        type: 'GPUAdjacencyMatrixOrderOutput',
        required: true,
        description: 'order: node to matrix position.'
      }
    ],
    outputs: [
      {name: 'order', type: "GraphDataView<'uint32'>", description: 'Matrix position per node.'}
    ],
    example: `import {GPUAdjacencyMatrixOrder} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUAdjacencyMatrixOrder({
  groups: communities.importToGraph(graph),
  tieKeys: degree.importToGraph(graph),
  output: {order}
}));
// pass \`order\` to GPUAdjacencyMatrix`,
    preview: {
      kind: 'cells',
      caption: 'Sorted by community, the matrix shows clear blocks.',
      seed: 4335
    },
    related: ['adjacency-matrix', 'network-louvain'],
    lensScenario: 'gpu-network.adjacency-matrix-order',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'edge-bundling',
    symbol: 'GPUEdgeBundling',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Edge bundling',
    summary:
      'Kernel-density edge bundling (KDEEB) as WebGPU compute, producing renderable polylines.',
    explanation:
      'Untangles hairball flow maps: similar edges are pulled together along density gradients. Output polylines go straight to a path layer. Increase iterations for tighter bundles.',
    dataTypes: {input: ['network'], output: ['lines']},
    useCases: ['transform', 'classify'],
    domains: ['cartography', 'urban'],
    params: [
      {
        name: 'nodePositions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Node coordinates.'
      },
      {
        name: 'sourceNodes',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Source node per edge.'
      },
      {
        name: 'targetNodes',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Target node per edge.'
      },
      {
        name: 'edgeMask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero entries are edges to bundle.'
      },
      {
        name: 'pointsPerEdge',
        type: 'number | undefined',
        default: '16',
        description: 'Polyline points per edge.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '15',
        description: 'Bundling iterations.'
      },
      {
        name: 'densityResolution',
        type: 'number | undefined',
        default: '256',
        description: 'Density grid size.'
      },
      {
        name: 'output',
        type: 'GPUEdgeBundlingOutput',
        required: true,
        description: 'paths, lineOffsets, drawRecord.'
      }
    ],
    outputs: [
      {
        name: 'paths',
        type: "GraphDataView<'float32x2'>",
        description: 'Polyline vertices of all edges.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Start of each polyline (optional).'
      },
      {
        name: 'drawRecord',
        type: "GraphDataView<'uint32'>",
        description: 'Indirect draw record (optional).'
      }
    ],
    example: `import {GPUEdgeBundling} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUEdgeBundling({
  nodePositions: positions.importToGraph(graph),
  sourceNodes: sources.importToGraph(graph),
  targetNodes: targets.importToGraph(graph),
  pointsPerEdge: 16,
  maximumIterations: 15,
  output: {paths, lineOffsets}
}));`,
    preview: {kind: 'flows', caption: 'Straight edges relax into smooth bundles.', seed: 4336},
    related: ['flow-aggregation', 'adjacency-matrix'],
    lensScenario: 'gpu-network.edge-bundling',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'flow-aggregation',
    symbol: 'GPUFlowAggregation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Flow aggregation',
    summary:
      'Aggregates origin-destination movements into a weight-sorted top-K flow list with per-zone totals.',
    explanation:
      'Draws the biggest flows between zones from millions of trips. Origins and destinations map to zones, optionally filtered by a time window. The strongest pairs and zone in and out totals stay on the GPU.',
    dataTypes: {input: ['points', 'table'], output: ['network', 'table']},
    useCases: ['summarize', 'relate'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'zones',
        type: 'GPUFlowAggregationZones',
        required: true,
        description: 'Zone lookup used to assign points.'
      },
      {
        name: 'origins',
        type: 'GPUFloat32Positions | undefined',
        description: 'Origin coordinates.'
      },
      {
        name: 'destinations',
        type: 'GPUFloat32Positions | undefined',
        description: 'Destination coordinates.'
      },
      {
        name: 'weights',
        type: 'GraphDataView<"float32"> | GraphVectorView<"float32">',
        description: 'Weight per movement.'
      },
      {
        name: 'timeWindow',
        type: 'GPUFlowAggregationTimeWindow | undefined',
        description: 'Keep movements inside a time range.'
      },
      {
        name: 'excludeSelfFlows',
        type: 'boolean | undefined',
        description: 'Drop flows whose ends share a zone.'
      },
      {
        name: 'pairCapacity',
        type: 'number',
        required: true,
        description: 'Maximum distinct zone pairs kept.'
      },
      {
        name: 'output',
        type: 'GPUFlowAggregationOutput',
        required: true,
        description: 'Top-K flow list and per-zone totals.'
      }
    ],
    outputs: [
      {
        name: 'flowOriginZoneIds',
        type: "GraphDataView<'uint32'>",
        description: 'Origin zone of each flow (optional).'
      },
      {
        name: 'flowDestinationZoneIds',
        type: "GraphDataView<'uint32'>",
        description: 'Destination zone of each flow (optional).'
      },
      {
        name: 'flowWeights',
        type: "GraphDataView<'float32'>",
        description: 'Summed weight per flow (optional).'
      },
      {
        name: 'zoneOutWeights',
        type: "GraphDataView<'float32'>",
        description: 'Total outflow per zone (optional).'
      },
      {
        name: 'zoneInWeights',
        type: "GraphDataView<'float32'>",
        description: 'Total inflow per zone (optional).'
      },
      {
        name: 'ids',
        type: "GraphDataView<'uint32'>",
        description: 'Compact pair ids, one row per reported flow.'
      },
      {
        name: 'status',
        type: 'GPUCardinalityPort & GPUOverflowStatusPort & {pairOverflow?}',
        description: 'Flow count and overflow flags.'
      }
    ],
    example: `import {GPUFlowAggregation} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUFlowAggregation({
  zones,
  origins: origins.importToGraph(graph),
  destinations: destinations.importToGraph(graph),
  weights: passengers.importToGraph(graph),
  excludeSelfFlows: true,
  pairCapacity: 4096,
  output: {ids, status: {count, overflow}, flowWeights, zoneOutWeights, zoneInWeights}
}));`,
    preview: {
      kind: 'flows',
      caption: 'Millions of trips reduce to the strongest zone-to-zone flows.',
      seed: 4337
    },
    related: ['edge-bundling', 'network-flow'],
    lensScenario: 'gpu-network.flow-aggregation',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-flow',
    symbol: 'GPUNetworkFlow',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network flow',
    summary:
      'Solves integral maximum or minimum-cost flow and can extract its source-to-sink paths.',
    explanation:
      'Use edge flow and the residual cut to locate bottlenecks. Optional path decomposition separates the final flow into integral source-to-sink paths. The parallel option uses extraction and hop budgets and can publish a partial list.',
    dataTypes: {input: ['network'], output: ['network', 'table']},
    useCases: ['simulate', 'route'],
    domains: ['transport'],
    params: [
      {name: 'nodeCount', type: 'number', required: true, description: 'Number of nodes.'},
      {
        name: 'edges',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: 'Arcs as source and target node pairs.'
      },
      {
        name: 'capacities',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Capacity per arc.'
      },
      {
        name: 'costs',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional cost per arc for min-cost flow.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Source, sink and required flow (max flow when 0xffffffff).'
      },
      {
        name: 'maximumAugmentations',
        type: 'number | undefined',
        description: 'Augmenting path budget.'
      },
      {
        name: 'pathDecomposition',
        type: 'GPUNetworkFlowPathDecompositionOptions | undefined',
        description: 'Opt into parallel path extraction with extraction and hop budgets.'
      },
      {
        name: 'output',
        type: 'GPUNetworkFlowOutput',
        required: true,
        description: 'Edge flow, cut, summary, optional exact cost and optional path output.'
      }
    ],
    outputs: [
      {name: 'flow', type: "GraphDataView<'uint32'>", description: 'Flow on each arc.'},
      {
        name: 'cut',
        type: "GraphDataView<'uint32'>",
        description: 'Source-side flag of each node in the minimum cut.'
      },
      {
        name: 'summary',
        type: "GraphDataView<'uint32'>",
        description: 'Total flow and augmentation count.'
      },
      {
        name: 'exactCost',
        type: "GraphDataView<'uint32x2'>",
        description: 'Exact total cost as two words (optional).'
      },
      {
        name: 'paths',
        type: 'GPUNetworkFlowPathOutput | undefined',
        description: 'Optional edge rows, lengths, volumes and decomposition status.'
      }
    ],
    example: `import {GPUNetworkFlow} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkFlow({
  nodeCount: 64,
  edges: arcs.importToGraph(graph),
  capacities: capacities.importToGraph(graph),
  costs: arcCosts.importToGraph(graph),
  parameters: sourceAndSink.importToGraph(graph),
  output: {flow, cut, summary}
}));`,
    preview: {
      kind: 'flows',
      caption: 'Flow saturates the bottleneck arcs; the cut splits the network.',
      seed: 4338
    },
    related: ['flow-aggregation', 'network-rational-access'],
    lensScenario: 'gpu-network.network-flow',
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'partial'
  },
  {
    id: 'network-circulation',
    symbol: 'GPUNetworkCirculation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network circulation',
    summary: 'Finds the least-cost integer circulation with signed costs and edge lower bounds.',
    explanation:
      'Use it for bounded networks where each vertex must balance its inflow and outflow. The solver first balances the lower bounds, then cancels negative-cost residual cycles. The GPU reference solver supports up to 128 vertices, 1,024 edges and 256 iterations.',
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['simulate', 'model'],
    domains: ['transport'],
    params: [
      {name: 'nodeCount', type: 'number', required: true, description: 'Number of vertices.'},
      {
        name: 'edges',
        type: "GraphDataView<'uint32x2'>",
        required: true,
        description: 'Directed source and destination indices in original edge order.'
      },
      {
        name: 'capacities',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Upper bound per edge. Total upper capacity is at most 16,777,215.'
      },
      {
        name: 'costs',
        type: "GraphDataView<'sint32'>",
        required: true,
        description: 'Signed unit cost per edge, from −32,767 to 32,767.'
      },
      {
        name: 'lowerBounds',
        type: "GraphDataView<'uint32'>",
        description: 'Inclusive minimum per edge. Omit for all zeros.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'Shared budget for balancing paths and cycle cancellations, from 0 to 256.'
      }
    ],
    outputs: [
      {name: 'flow', type: "GraphDataView<'uint32'>", description: 'Amount per original edge.'},
      {
        name: 'exactCost',
        type: "GraphDataView<'uint32x2'>",
        description: 'Signed 64-bit objective in one row, low word first.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One when the published flow obeys all bounds and conserves flow.'
      },
      {
        name: 'status',
        type: 'GPUNetworkCirculationStatus',
        description: 'Read complete with validity to distinguish optimality from infeasibility.'
      }
    ],
    example: `import {GPUNetworkCirculation} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkCirculation({
  nodeCount: 6,
  edges,
  capacities,
  costs,
  lowerBounds,
  maximumIterations: 3,
  output: {flow, exactCost, validity, status: {complete}}
}));`,
    preview: {
      kind: 'flows',
      caption: 'A bounded reroute and a separate negative-cost cycle.',
      seed: 4339
    },
    related: ['network-flow'],
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'experimental'
  },
  {
    id: 'traffic-assignment',
    symbol: 'GPUTrafficAssignment',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'All-or-nothing traffic assignment',
    summary: 'Loads origin–destination demand along shortest paths at fixed travel costs.',
    explanation:
      'Equal-cost parallel arcs from the chosen parent favor the lowest CSR slot. Unfinished searches or walks report unresolved demand separately from unreachable demand. For nonempty networks and OD tables, one search per origin slot uses up to 1,024 tie rounds and 64 local iterations per round within device storage limits and a 32,768-node command budget.',
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['transport'],
    params: [
      {
        name: 'topology',
        type: 'GPUNetworkTopology',
        required: true,
        description: 'Directed CSR with float32 costs. Negative and nonfinite costs close arcs.'
      },
      {
        name: 'originNodes',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'A network node per origin slot.'
      },
      {
        name: 'origins',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Origin slot per OD row, indexing originNodes.'
      },
      {
        name: 'destinations',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Destination network node per OD row.'
      },
      {
        name: 'flows',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Finite nonnegative demand per OD row.'
      },
      {
        name: 'output',
        type: 'GPUTrafficAssignmentOutput',
        required: true,
        description: 'Destination views disjoint from nonempty input buffers.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'Distance rounds per origin, from 1 to 1,024.'
      },
      {
        name: 'maximumPathLength',
        type: 'number',
        default: '256',
        description: 'Maximum edges in a certified walk, from 0 to 1,024.'
      }
    ],
    outputs: [
      {
        name: 'edgeVolumes',
        type: "GraphDataView<'float32'>",
        description: 'Loaded volume per directed CSR arc.'
      },
      {
        name: 'totalLoadedDemand',
        type: "GraphDataView<'float32'>",
        description: 'Loaded demand counted once per trip, including self trips.'
      },
      {
        name: 'unreachableDemand',
        type: "GraphDataView<'float32'>",
        description: 'Demand with no finite path after convergence.'
      },
      {
        name: 'unresolvedDemand',
        type: "GraphDataView<'float32'>",
        description: 'Demand withheld when the search or path budget is exhausted.'
      },
      {
        name: 'status',
        type: 'GPUTrafficAssignmentStatus',
        description: 'Completeness, convergence, budget, row counts and numerical overflow.'
      }
    ],
    example: `import {GPUTrafficAssignment} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUTrafficAssignment({
  topology,
  originNodes,
  origins,
  destinations,
  flows,
  maximumIterations: 6,
  maximumTieIterations: 6,
  localIterations: 1,
  maximumPathLength: 2,
  output: {
    edgeVolumes,
    totalLoadedDemand,
    unreachableDemand,
    unresolvedDemand,
    status: {
      complete, converged, iterationLimitReached,
      invalidCount, unresolvedCount, numericalOverflow
    }
  }
}));`,
    preview: {
      kind: 'flows',
      caption: 'A directed diamond with parallel arcs and demand to an isolated node.',
      seed: 4340
    },
    related: ['flow-aggregation', 'network-path-extraction', 'spatial-interaction'],
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'experimental'
  },
  {
    id: 'network-rational-access',
    symbol: 'GPUNetworkRationalAccess',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Rational access',
    summary:
      'Rational-agent access model: demand is allocated across facilities with congestion equalization.',
    explanation:
      'Shows where people would actually go when facilities fill up. Travel and supply are normalized, then demand shifts between facilities until congestion equalizes. Run integral or fractional demand.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['demographics', 'urban'],
    params: [
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Demand x facility cost matrix.'
      },
      {
        name: 'demand',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Demand per point.'
      },
      {
        name: 'supply',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Capacity per facility.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame decay and step settings.'
      },
      {
        name: 'maximumCycles',
        type: 'number | undefined',
        default: '150',
        description: 'Equalization cycles.'
      },
      {
        name: 'demandMode',
        type: '"integral" | "fractional" | undefined',
        description: "'integral' or 'fractional' demand."
      },
      {
        name: 'stepMode',
        type: '"fraction" | "absolute" | undefined',
        description: "'fraction' or 'absolute' step."
      },
      {
        name: 'output',
        type: '{assignments, scores}',
        required: true,
        description: 'assignments, scores, unservedDemand, status.'
      }
    ],
    outputs: [
      {
        name: 'assignments',
        type: "GraphDataView<'float32'>",
        description: 'Demand allocated to each facility.'
      },
      {
        name: 'scores',
        type: "GraphDataView<'float32'>",
        description: 'Access score per demand point.'
      },
      {
        name: 'unservedDemand',
        type: "GraphDataView<'float32'>",
        description: 'Demand left unserved.'
      },
      {
        name: 'summary',
        type: "GraphDataView<'uint32'>",
        description: '[valid, equilibriumGapWithinTolerance, completedCycles, maximumGapBits].'
      },
      {
        name: 'status',
        type: '{invalidCount?, iterationCount?, converged?, iterationLimitReached?}',
        description:
          'Optional invalid-input, completed shifts and final-gap convergence diagnostics.'
      }
    ],
    example: `import {GPUNetworkRationalAccess} from '@luma-contributors/analysis/gpu-network';

// summary: a uint32 view with 4 rows; status: optional named diagnostic views.
graph.add(new GPUNetworkRationalAccess({
  costs: matrix.costs,
  demand: demand.importToGraph(graph),
  supply: supply.importToGraph(graph),
  parameters: parameters.importToGraph(graph),
  demandMode: 'fractional',
  output: {assignments, scores, unservedDemand, summary, status}
}));`,
    preview: {
      kind: 'flows',
      caption: 'Demand spills to the next facility as the nearest one fills.',
      seed: 4339
    },
    related: ['network-accessibility', 'catchment-accessibility', 'huff-trade-areas'],
    lensScenario: 'gpu-network.network-rational-access',
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'partial'
  },
  {
    id: 'network-k-function',
    symbol: 'GPUNetworkKFunction',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network K function',
    summary:
      'Network-constrained Ripley K of events on a road network, with a Monte Carlo envelope.',
    explanation:
      'Tests whether crashes or crimes cluster along roads, not just in the plane. Events snap to the network; pairs are counted by shortest-path distance per band. Simulated events give the envelope.',
    dataTypes: {input: ['points', 'network'], output: ['table']},
    useCases: ['model', 'find-patterns'],
    domains: ['spatial-statistics', 'transport'],
    params: [
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Event coordinates.'
      },
      {
        name: 'topology',
        type: 'GPUNetworkTopology & {nodePositions}',
        required: true,
        description: 'CSR network with node positions.'
      },
      {
        name: 'maximumDistance',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Largest distance band (one-row view).'
      },
      {
        name: 'networkLength',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Total network length (one-row view).'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Per-frame seed and simulation settings.'
      },
      {
        name: 'bandCount',
        type: 'number | undefined',
        default: '32',
        description: 'Number of distance bands.'
      },
      {
        name: 'simulationCount',
        type: 'number | undefined',
        default: '0',
        description: 'Monte Carlo simulations for the envelope.'
      },
      {
        name: 'output',
        type: 'GPUNetworkKFunctionOutput',
        required: true,
        description: 'kValues, pairCounts, envelope, status.'
      }
    ],
    outputs: [
      {name: 'kValues', type: "GraphDataView<'float32'>", description: 'K per distance band.'},
      {
        name: 'pairCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Event pairs per band (optional).'
      },
      {
        name: 'envelope',
        type: "GraphDataView<'float32'>",
        description: 'Simulation envelope per band (optional).'
      },
      {
        name: 'status.converged',
        type: "GraphDataView<'uint32'>",
        description: '1 when every search finished.'
      }
    ],
    example: `import {GPUNetworkKFunction} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkKFunction({
  positions: events.importToGraph(graph),
  topology,
  maximumDistance: maximumDistance.importToGraph(graph),
  networkLength: networkLength.importToGraph(graph),
  parameters: parameters.importToGraph(graph),
  bandCount: 32,
  simulationCount: 99,
  output: {kValues, envelope}
}));`,
    preview: {
      kind: 'histogram',
      caption: 'K rises above the envelope where events cluster on the network.',
      seed: 4340
    },
    related: ['network-inhomogeneous-k', 'network-kernel-density'],
    lensScenario: 'gpu-network.network-k-function',
    reference: 'api/gpu-network/operators',
    maturity: 'stable'
  },
  {
    id: 'network-inhomogeneous-k',
    symbol: 'GPUNetworkInhomogeneousK',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Inhomogeneous network K',
    summary:
      'Inhomogeneous network K: clustering of events beyond what a varying intensity already explains.',
    explanation:
      'Best when event density varies (more crashes on busy roads) and you want clustering beyond that. Each pair is weighted by the inverse intensities at both ends. Choose Ang edge correction and a normalization.',
    dataTypes: {input: ['points', 'network'], output: ['table']},
    useCases: ['model', 'find-patterns'],
    domains: ['spatial-statistics', 'transport'],
    params: [
      {
        name: 'eventNodeIds',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Network node of each event.'
      },
      {
        name: 'intensity',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Estimated intensity per event.'
      },
      {
        name: 'nodeDistances',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Event-major shortest-path distances to every node.'
      },
      {
        name: 'edgeNodes',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: 'Edge endpoints.'
      },
      {
        name: 'edgeLengths',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Edge lengths.'
      },
      {
        name: 'radii',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Distances at which K is evaluated.'
      },
      {
        name: 'correction',
        type: '"none" | "ang" | undefined',
        default: "'ang'",
        description: "Edge correction: 'none' or 'ang'."
      },
      {
        name: 'normalization',
        type: '"network-length" | "inverse-intensity"',
        default: "'network-length'",
        description: "Denominator: 'network-length' or 'inverse-intensity'."
      }
    ],
    moreRequired: ['nodeCount'],
    outputs: [
      {name: 'k', type: "GraphDataView<'float32'>", description: 'Inhomogeneous K per radius.'},
      {
        name: 'numerator',
        type: "GraphDataView<'float32'>",
        description: 'Weighted pair sum per radius.'
      },
      {
        name: 'normalization',
        type: "GraphDataView<'float32'>",
        description: 'Denominator per radius.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Overflow and pair-count status.'
      }
    ],
    example: `import {GPUNetworkInhomogeneousK} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkInhomogeneousK({
  eventNodeIds: eventNodes.importToGraph(graph),
  intensity: intensity.importToGraph(graph),
  nodeDistances: distances.importToGraph(graph),
  nodeCount,
  edgeNodes: edgeNodes.importToGraph(graph),
  edgeLengths: edgeLengths.importToGraph(graph),
  radii: radii.importToGraph(graph),
  output: {k, numerator, normalization, status}
}));`,
    preview: {
      kind: 'histogram',
      caption: 'K corrected for uneven intensity along the network.',
      seed: 4341
    },
    related: ['network-k-function', 'network-kernel-density'],
    lensScenario: 'gpu-network.network-inhomogeneous-k',
    reference: 'api/gpu-spatial-analysis/point-process',
    maturity: 'stable'
  },
  {
    id: 'network-kernel-density',
    symbol: 'GPUNetworkKernelDensity',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Network kernel density',
    summary:
      "Network KDE with a triangular shortest-path kernel, corrected by each event's total kernel mass.",
    explanation:
      'Maps event intensity along streets without smearing across blocks. Kernels follow shortest paths and are mass-corrected at junctions. Output is an intensity per sample point.',
    dataTypes: {input: ['points', 'network'], output: ['network']},
    useCases: ['interpolate', 'find-patterns'],
    domains: ['spatial-statistics', 'transport', 'urban'],
    params: [
      {
        name: 'distances',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Query-major shortest-path distances, queries x events.'
      },
      {
        name: 'costsComplete',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'One-row distance matrix completeness flag. Required for status.complete.'
      },
      {
        name: 'costLimit',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Supply the one-row routing limit in network units whenever it was used.'
      },
      {name: 'eventCount', type: 'number', required: true, description: 'Number of events.'},
      {
        name: 'quadratureLengths',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Length represented by each sample.'
      },
      {
        name: 'bandwidth',
        type: 'number',
        required: true,
        description: 'Kernel bandwidth in network units.'
      },
      {
        name: 'excludedEventIds',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Events to leave out, e.g. for cross-validation.'
      },
      {
        name: 'output',
        type: 'GPUNetworkKernelDensityOutput',
        required: true,
        description: 'Intensity, kernel mass, per-query validity, and optional named diagnostics.'
      }
    ],
    outputs: [
      {
        name: 'intensity',
        type: "GraphDataView<'float32'>",
        description: 'Density per network sample.'
      },
      {
        name: 'kernelMass',
        type: "GraphDataView<'float32'>",
        description: 'Total kernel mass per event.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: '1 per usable query, 0 per invalid or suppressed query.'
      },
      {
        name: 'status.invalidCount',
        type: "GraphDataView<'uint32'> | undefined",
        description: 'Optional one-row count of zero-validity queries.'
      },
      {
        name: 'status.complete',
        type: "GraphDataView<'uint32'> | undefined",
        description: 'Optional one-row certificate for complete distances inside the bandwidth.'
      }
    ],
    example: `import {GPUNetworkKernelDensity} from '@luma-contributors/analysis/gpu-network';

graph.add(new GPUNetworkKernelDensity({
  distances: distances.importToGraph(graph),
  eventCount,
  quadratureLengths: lengths.importToGraph(graph),
  bandwidth: 400,
  output: {intensity, kernelMass, validity}
}));`,
    preview: {
      kind: 'density-surface',
      caption: 'Event density follows the street, not the block.',
      seed: 4342
    },
    related: ['network-k-function', 'network-inhomogeneous-k'],
    lensScenario: 'gpu-network.network-kernel-density',
    reference: 'api/gpu-network/point-process',
    maturity: 'stable'
  }
];
