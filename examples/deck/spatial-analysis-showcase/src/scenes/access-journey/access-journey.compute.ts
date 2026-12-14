// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  gpuDriveTimeCatchmentRecipe,
  GPUNetworkCostMatrix,
  GPUTerrainEdgeCosts,
  type GPUTerrainEdgeCostsProps
} from '@luma-contributors/analysis/gpu-network';
import {
  gpuNetworkLocationAllocationAdapter,
  getGPULineSegmentizeParameterValues,
  GPU_LOCATION_ALLOCATION_STATUS_LAYOUT
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getGPUCostDistanceParameterValues,
  getGPURasterSamplingParameterValues,
  getGPUWeightedOverlayParameterValues,
  GPUCostDistance,
  GPUWeightedOverlay
} from '@luma-contributors/analysis/raster-analysis';
import {createPackedGraphBuffers, submitGraph} from '../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {
  ACCESS_CELL_COUNT,
  ACCESS_COVERAGE_SECONDS,
  ACCESS_FACILITY_BUDGET,
  ACCESS_GRID,
  ACCESS_JOURNEY_ID,
  ACCESS_PROFILE_SPACING_METERS,
  ACCESS_SPATIAL_CONTEXT,
  createAccessJourneyInputs,
  screenAccessCandidates,
  type AccessJourneyInputs
} from './access-journey-data';

const RASTER_ITERATIONS = 32;
const NETWORK_ITERATIONS = 16;
const ALLOCATION_SWAP_ITERATIONS = 4;
// The longest road spans 200 metres. Four sub-legs emit five vertices.
const MAXIMUM_PIECES_PER_EDGE = 4;

type EligibleSites = ReturnType<typeof screenAccessCandidates>;
type ServiceCutoff = keyof typeof ACCESS_COVERAGE_SECONDS;

function createAccessGraph(resources: SpatialAnalysisResources, name: string) {
  const graph = new GPUCommandGraph<undefined>(resources.device, {
    id: `${ACCESS_JOURNEY_ID}-${name}`
  });
  const createBuffer = (column: string, values: Float32Array | Uint32Array | number) =>
    resources.createBuffer(`${name}-${column}`, values);
  return {
    graph,
    createBuffer,
    ...createPackedGraphBuffers(graph, createBuffer),
    async submit(signal?: AbortSignal) {
      signal?.throwIfAborted();
      const compiled = resources.track(await graph.compileAsync());
      signal?.throwIfAborted();
      submitGraph(resources.device, compiled);
    }
  };
}

type AccessGraph = ReturnType<typeof createAccessGraph>;

function addRasterStages(
  surface: AccessGraph,
  inputs: AccessJourneyInputs,
  elevation: GPURasterBand
) {
  const {graph, input, output} = surface;
  const landCover: GPURasterBand = {
    id: 'access-land-cover',
    format: 'float32',
    storage: {kind: 'buffer', values: input('land-cover', inputs.landCover, 'float32')}
  };
  const scores = output('suitability', 'float32', ACCESS_CELL_COUNT);
  const validity = output('suitability-validity', 'uint32', ACCESS_CELL_COUNT);
  const overlayParameters = getGPUWeightedOverlayParameterValues({
    layers: [
      {weight: 0.25, inputMinimum: 100, inputMaximum: 200, invert: true},
      {weight: 0.75, mode: 'table', breakCount: 3}
    ]
  });
  graph.add(
    new GPUWeightedOverlay({
      id: 'access-weighted-overlay',
      grid: ACCESS_GRID,
      stack: [elevation, landCover],
      layerCount: 2,
      cellCount: ACCESS_CELL_COUNT,
      maximumBreakCount: 3,
      parameters: input('overlay-settings', overlayParameters, 'float32'),
      // Layer-major blocks. The elevation ramp ignores its block. Cover: meadow, scrub, wood, water.
      remapBreaks: input('cover-breaks', Float32Array.of(0, 0, 0, 0.5, 1.5, 2.5), 'float32'),
      remapValues: input('cover-scores', Float32Array.of(0, 0, 0, 0, 1, 0.5, 0.25, NaN), 'float32'),
      output: {score: scores.view, validity: validity.view}
    })
  );

  const approach = output('approach-seconds', 'float32', ACCESS_CELL_COUNT);
  const converged = output('raster-converged', 'uint32', 1);
  graph.add(
    new GPUCostDistance({
      id: 'access-cost-distance',
      grid: ACCESS_GRID,
      cellSizeMode: 'uniform',
      maximumIterations: RASTER_ITERATIONS,
      friction: {
        id: 'access-friction',
        format: 'float32',
        storage: {kind: 'buffer', values: scores.view},
        validity: validity.view
      },
      // Convert unitless suitability to illustrative off-road seconds per ground metre.
      frictionParameters: input('friction-calibration', Float32Array.of(-1, 2), 'float32'),
      parameters: input(
        'raster-settings',
        getGPUCostDistanceParameterValues({}, ACCESS_GRID),
        'float32'
      ),
      sources: input('staging-cell', Uint32Array.of(inputs.stagingCell), 'uint32'),
      output: {costs: approach.view, status: {converged: converged.view}}
    })
  );
  return {scores, validity, approach, converged};
}

function getTerrainStageProps(
  surface: AccessGraph,
  inputs: AccessJourneyInputs,
  elevation: GPURasterBand
) {
  const {input, output} = surface;
  const edgeCount = inputs.edges.length;
  // Spare one vertex so a part ending at capacity is never conservatively withheld.
  const vertexCapacity = edgeCount * (MAXIMUM_PIECES_PER_EDGE + 1) + 1;
  const forwardCosts = output('forward-seconds', 'float32', edgeCount);
  const reverseCosts = output('reverse-seconds', 'float32', edgeCount);
  const complete = output('terrain-complete', 'uint32', 1);
  const props: GPUTerrainEdgeCostsProps = {
    id: 'access-terrain-edge-costs',
    positions: input('source-line-positions', inputs.edgePositions, 'float32x2'),
    lineOffsets: input('source-line-offsets', inputs.lineOffsets, 'uint32'),
    spatialContext: ACCESS_SPATIAL_CONTEXT,
    grid: ACCESS_GRID,
    elevation,
    maximumPieceCount: MAXIMUM_PIECES_PER_EDGE,
    segmentizeParameters: input(
      'segmentize-settings',
      getGPULineSegmentizeParameterValues({
        maximumSegmentLength: ACCESS_PROFILE_SPACING_METERS,
        spatialContext: ACCESS_SPATIAL_CONTEXT
      }),
      'float32'
    ),
    samplingParameters: input(
      'sampling-settings',
      getGPURasterSamplingParameterValues(
        {
          method: 'bilinear'
        },
        ACCESS_GRID
      ),
      'float32'
    ),
    output: {
      positions: output('profile-positions', 'float32x2', vertexCapacity).view,
      lineOffsets: output('profile-offsets', 'uint32', edgeCount + 1).view,
      elevations: output('profile-elevation', 'float32', vertexCapacity).view,
      validity: output('profile-validity', 'uint32', vertexCapacity).view,
      sourceEdgeRows: output('profile-source-edges', 'uint32', vertexCapacity).view,
      segmentGrades: output('profile-grades', 'float32', vertexCapacity).view,
      sourcePartRows: output('profile-source-parts', 'uint32', edgeCount).view,
      sourceFeatureRows: output('profile-source-features', 'uint32', edgeCount).view,
      horizontalLength: output('edge-horizontal-length', 'float32', edgeCount).view,
      length3D: output('edge-length-3d', 'float32', edgeCount).view,
      ascent: output('edge-ascent', 'float32', edgeCount).view,
      descent: output('edge-descent', 'float32', edgeCount).view,
      grade: output('edge-grade', 'float32', edgeCount).view,
      lineValidity: output('edge-validity', 'uint32', edgeCount).view,
      forwardCosts: forwardCosts.view,
      reverseCosts: reverseCosts.view,
      status: {
        count: output('terrain-count', 'uint32', 1).view,
        requiredCount: output('terrain-required-count', 'uint32', 1).view,
        vertexCount: output('terrain-vertex-count', 'uint32', 1).view,
        requiredVertexCount: output('terrain-required-vertex-count', 'uint32', 1).view,
        overflow: output('terrain-overflow', 'uint32', 1).view,
        approximation: output('terrain-approximation', 'uint32', 1).view,
        unresolvedCount: output('terrain-unresolved-count', 'uint32', 1).view,
        complete: complete.view
      }
    }
  };
  return {props, forwardCosts, reverseCosts, complete};
}

function getTopology(stage: AccessGraph, inputs: AccessJourneyInputs, forwardCosts: Buffer) {
  return {
    offsets: stage.input('csr-offsets', inputs.offsets, 'uint32'),
    neighbors: stage.input('csr-neighbors', inputs.neighbors, 'uint32'),
    // Each line was emitted in CSR slot order and in the slot's physical travel direction.
    weights: stage.borrow(forwardCosts, 'float32', inputs.edges.length)
  };
}

function addAllocationStage(
  routing: AccessGraph,
  matrix: GPUNetworkCostMatrix['result'],
  demandWeights: ReturnType<typeof getDemandWeights>,
  cutoff: ServiceCutoff
) {
  const {graph, output, input} = routing;
  const selected = output(`${cutoff}-selected`, 'uint32', matrix.rowCount);
  const assignments = output(`${cutoff}-assignments`, 'uint32', matrix.columnCount);
  const assignedCosts = output(`${cutoff}-assigned-seconds`, 'float32', matrix.columnCount);
  const objective = output(`${cutoff}-objective`, 'float32', 1);
  const status = output(
    `${cutoff}-allocation-status`,
    'uint32',
    GPU_LOCATION_ALLOCATION_STATUS_LAYOUT.length
  );
  graph.add(gpuNetworkLocationAllocationAdapter, {
    id: `access-${cutoff}-allocation`,
    matrix,
    facilityAxis: 'rows',
    trips: 'facility-to-demand',
    demandWeights,
    operation: 'maximum-coverage',
    maximumFacilityCount: ACCESS_FACILITY_BUDGET,
    maximumSwapIterations: ALLOCATION_SWAP_ITERATIONS,
    coverageDistance: input(
      `${cutoff}-service-seconds`,
      Float32Array.of(ACCESS_COVERAGE_SECONDS[cutoff]),
      'float32'
    ),
    output: {
      selectedFacilities: selected.view,
      assignments: assignments.view,
      assignedCosts: assignedCosts.view,
      objective: objective.view,
      status: status.view
    }
  });
  return async () => {
    const [selectedFlags, assignedFacilities, costs, covered, words] = await Promise.all([
      selected.read(),
      assignments.read(),
      assignedCosts.read(),
      objective.read(),
      status.read()
    ]);
    const layout = GPU_LOCATION_ALLOCATION_STATUS_LAYOUT;
    const allocationStatus = {
      complete: words[layout.complete],
      selectedFacilityCount: words[layout.selectedFacilityCount],
      uncoveredDemandCount: words[layout.uncoveredDemandCount],
      invalidCount: words[layout.invalidCount],
      converged: words[layout.converged],
      iterationLimitReached: words[layout.iterationLimitReached]
    };
    validateRequirement(
      ACCESS_JOURNEY_ID,
      allocationStatus.complete === 1 &&
        allocationStatus.invalidCount === 0 &&
        allocationStatus.converged === 1,
      `${cutoff} allocation must complete with zero invalid inputs and converge within ${ALLOCATION_SWAP_ITERATIONS} swaps`
    );
    return {
      selectedFlags,
      assignedFacilities,
      assignedCosts: costs,
      objective: covered[0],
      allocationStatus
    };
  };
}

function getDemandWeights(stage: AccessGraph, inputs: AccessJourneyInputs) {
  return stage.input(
    'demand-weights',
    Float32Array.from(inputs.demand, row => row.weight),
    'float32'
  );
}

async function runAllocation(
  resources: SpatialAnalysisResources,
  inputs: AccessJourneyInputs,
  sites: EligibleSites,
  terrain: ReturnType<typeof getTerrainStageProps>,
  signal?: AbortSignal
) {
  const routing = createAccessGraph(resources, 'routing');
  const {graph, borrow, output, input} = routing;
  const eligibleSites = sites.filter(site => site.eligible);
  validateRequirement(
    ACCESS_JOURNEY_ID,
    eligibleSites.length >= ACCESS_FACILITY_BUDGET,
    `eligible sites must include at least ${ACCESS_FACILITY_BUDGET} candidates`
  );

  const demandCount = inputs.demand.length;
  const candidateCount = eligibleSites.length;
  const allocationCostCount = candidateCount * demandCount;
  const candidateNodes = eligibleSites.map(site => site.node);
  // The final row probes the reverse direction of the one-way spur on the same CSR.
  const routingStarts = routing.createBuffer(
    'routing-starts',
    Uint32Array.of(...candidateNodes, inputs.oneWayProbe.from)
  );
  const matrixCosts = output('matrix-seconds', 'float32', allocationCostCount + demandCount);
  const probeColumn = inputs.demand.findIndex(place => place.node === inputs.oneWayProbe.to);
  validateRequirement(ACCESS_JOURNEY_ID, probeColumn >= 0, 'oneWayProbe.to must be a demand node');
  const converged = output('matrix-converged', 'uint32', 1);
  const matrix = new GPUNetworkCostMatrix({
    id: 'access-outbound-cost-matrix',
    topology: getTopology(routing, inputs, terrain.forwardCosts.buffer),
    direction: 'start-to-target',
    startNodes: borrow(routingStarts, 'uint32', candidateCount + 1),
    targetNodes: input(
      'demand-nodes',
      Uint32Array.from(inputs.demand, row => row.node),
      'uint32'
    ),
    maximumIterations: NETWORK_ITERATIONS,
    output: {costs: matrixCosts.view, status: {converged: converged.view}}
  });
  graph.add(matrix);
  const result: GPUNetworkCostMatrix['result'] = {
    ...matrix.result,
    values: borrow(matrixCosts.buffer, 'float32', allocationCostCount),
    rowCount: candidateCount,
    startNodes: borrow(routingStarts, 'uint32', candidateCount),
    sourceComplete: borrow(terrain.complete.buffer, 'uint32', 1)
  };
  const demandWeights = getDemandWeights(routing, inputs);
  const readShort = addAllocationStage(routing, result, demandWeights, 'short');
  const readLong = addAllocationStage(routing, result, demandWeights, 'long');
  await routing.submit(signal);
  const [short, long, costs, matrixConverged] = await Promise.all([
    readShort(),
    readLong(),
    matrixCosts.read(),
    converged.read()
  ]);
  return {
    eligibleSites,
    costs: costs.subarray(0, allocationCostCount),
    oneWayProbeSeconds: costs[allocationCostCount + probeColumn],
    matrixConverged: matrixConverged[0],
    plans: {short, long}
  };
}

function addCatchmentStage(
  stage: AccessGraph,
  inputs: AccessJourneyInputs,
  topology: ReturnType<typeof getTopology>,
  nodePositions: GraphDataView<'float32x2'>,
  demandPositions: GraphDataView<'float32x2'>,
  demandWeights: ReturnType<typeof getDemandWeights>,
  selectedNodes: readonly number[],
  cutoff: ServiceCutoff
) {
  const {graph, output, input} = stage;
  const times = output(`${cutoff}-demand-seconds`, 'float32', inputs.demand.length);
  const bands = output(`${cutoff}-bands`, 'uint32', inputs.demand.length);
  const converged = output(`${cutoff}-catchment-converged`, 'uint32', 1);
  const count = output(`${cutoff}-band-count`, 'uint32', 1);
  const overflow = output(`${cutoff}-band-overflow`, 'uint32', 1);
  const rowCount = output(`${cutoff}-covered-count`, 'uint32', 1);
  const sum = output(`${cutoff}-covered-demand`, 'float32', 1);
  graph.add(gpuDriveTimeCatchmentRecipe, {
    id: `access-${cutoff}-catchment`,
    topology: {...topology, nodePositions},
    spatialContext: ACCESS_SPATIAL_CONTEXT,
    facilities: input(
      `${cutoff}-selected-positions`,
      Float32Array.from(selectedNodes.flatMap(node => inputs.nodes[node])),
      'float32x2'
    ),
    demand: demandPositions,
    demandValues: demandWeights,
    maximumIterations: NETWORK_ITERATIONS,
    // This recipe routes outbound seconds. Keep the full times and apply the cutoff only to bands.
    costBreaks: input(
      `${cutoff}-catchment-seconds`,
      Float32Array.of(ACCESS_COVERAGE_SECONDS[cutoff]),
      'float32'
    ),
    output: {
      demandTimes: times.view,
      demandBands: bands.view,
      status: {serviceAreaConverged: converged.view},
      bands: {
        rowCount: rowCount.view,
        sum: sum.view,
        status: {count: count.view, overflow: overflow.view}
      }
    }
  });
  return async () => {
    const [
      seconds,
      demandBands,
      serviceStatus,
      bandCount,
      bandOverflow,
      coveredCount,
      coveredDemand
    ] = await Promise.all([
      times.read(),
      bands.read(),
      converged.read(),
      count.read(),
      overflow.read(),
      rowCount.read(),
      sum.read()
    ]);
    validateRequirement(
      ACCESS_JOURNEY_ID,
      serviceStatus[0] === 1 && bandOverflow[0] === 0,
      `${cutoff} catchment must converge with zero band overflow`
    );
    return {
      selectedNodes,
      coverageSeconds: ACCESS_COVERAGE_SECONDS[cutoff],
      demandTimes: seconds,
      demandBands,
      serviceAreaConverged: serviceStatus[0],
      reachableDemandCount: bandCount[0] ? coveredCount[0] : 0,
      reachableDemand: bandCount[0] ? coveredDemand[0] : 0
    };
  };
}

/**
 * Run the fixed-size example and return owned arrays for the display. The two host boundaries
 * screen raster candidates and choose the facility positions for the catchment recipe. CSR edge
 * weights stay in the same caller-owned GPU buffer through all three submissions.
 */
export async function runAccessJourney(device: Device, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const resources = new SpatialAnalysisResources(device, ACCESS_JOURNEY_ID);
  try {
    const inputs = createAccessJourneyInputs();
    const surface = createAccessGraph(resources, 'surface');
    const elevation: GPURasterBand = {
      id: 'access-elevation',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: surface.input('elevation', inputs.elevation, 'float32')
      }
    };
    const raster = addRasterStages(surface, inputs, elevation);
    const terrain = getTerrainStageProps(surface, inputs, elevation);
    surface.graph.add(new GPUTerrainEdgeCosts(terrain.props));
    await surface.submit(signal);
    const [scores, validity, approachSeconds, rasterConverged, terrainComplete] = await Promise.all(
      [
        raster.scores.read(),
        raster.validity.read(),
        raster.approach.read(),
        raster.converged.read(),
        terrain.complete.read()
      ]
    );
    validateRequirement(
      ACCESS_JOURNEY_ID,
      rasterConverged[0] === 1,
      'raster cost distance must converge'
    );
    validateRequirement(
      ACCESS_JOURNEY_ID,
      terrainComplete[0] === 1,
      'terrain edge profile must be complete'
    );

    signal?.throwIfAborted();
    const sites = screenAccessCandidates(scores, validity, approachSeconds);
    const routing = await runAllocation(resources, inputs, sites, terrain, signal);
    const getSelectedNodes = (cutoff: ServiceCutoff) =>
      routing.eligibleSites
        .filter((_, row) => routing.plans[cutoff].selectedFlags[row] !== 0)
        .map(site => site.node);

    signal?.throwIfAborted();
    const stage = createAccessGraph(resources, 'catchments');
    const topology = getTopology(stage, inputs, terrain.forwardCosts.buffer);
    const nodePositions = stage.input(
      'node-positions',
      Float32Array.from(inputs.nodes.flat()),
      'float32x2'
    );
    const demandPositions = stage.input(
      'demand-positions',
      Float32Array.from(inputs.demand.flatMap(row => row.position)),
      'float32x2'
    );
    const demandWeights = getDemandWeights(stage, inputs);
    const addCatchment = (cutoff: ServiceCutoff) =>
      addCatchmentStage(
        stage,
        inputs,
        topology,
        nodePositions,
        demandPositions,
        demandWeights,
        getSelectedNodes(cutoff),
        cutoff
      );
    const readShort = addCatchment('short');
    const readLong = addCatchment('long');
    await stage.submit(signal);
    const [short, long, forwardCosts, reverseCosts] = await Promise.all([
      readShort(),
      readLong(),
      terrain.forwardCosts.read(),
      terrain.reverseCosts.read()
    ]);
    signal?.throwIfAborted();
    const plans = {
      short: {...routing.plans.short, ...short},
      long: {...routing.plans.long, ...long}
    };
    return {
      inputs,
      raster: {scores, validity, approachSeconds, converged: rasterConverged[0]},
      terrain: {forwardCosts, reverseCosts, complete: terrainComplete[0]},
      sites,
      eligibleNodes: routing.eligibleSites.map(site => site.node),
      matrix: {
        costs: routing.costs,
        oneWayProbeSeconds: routing.oneWayProbeSeconds,
        converged: routing.matrixConverged
      },
      plans
    };
  } finally {
    resources.destroy();
  }
}

export type AccessJourneyResult = Awaited<ReturnType<typeof runAccessJourney>>;
