// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  gpuRasterResistanceConnectivityRecipe,
  getGPUBrownianBridgeUtilizationParameterValues,
  getRasterResistanceConnectivityParameterValues,
  GPUBrownianBridgeUtilization
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createGraphBufferImporter, submitGraph} from '../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {resolveWildlifeCircuit} from './wildlife-circuit';
import {
  createWildlifeJourneyTracks,
  prepareWildlifeResistance,
  WILDLIFE_BRIDGE_SUB_STEP_COUNT,
  WILDLIFE_CELL_COUNT,
  WILDLIFE_EXTENT,
  WILDLIFE_GRID,
  WILDLIFE_JOURNEY_ID,
  type WildlifeBarrier
} from './wildlife-grid';

/** One run on the fixed grid. All GPU destinations belong to this example and are read once. */
export async function runWildlifeJourney(device: Device, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const tracks = createWildlifeJourneyTracks();
  const density = await readWildlifeBridgeDensity(device, tracks);
  signal?.throwIfAborted();
  const opening = await runRasterCircuit(device, density, 'opening');
  signal?.throwIfAborted();
  const closed = await runRasterCircuit(device, density, 'closed');
  signal?.throwIfAborted();
  return {grid: WILDLIFE_GRID, tracks, density, opening, closed};
}

export async function readWildlifeBridgeDensity(
  device: Device,
  tracks: ReturnType<typeof createWildlifeJourneyTracks>
) {
  const resources = new SpatialAnalysisResources(device, `${WILDLIFE_JOURNEY_ID}-bridge`);
  try {
    const graph = new GPUCommandGraph<undefined>(device, {id: `${WILDLIFE_JOURNEY_ID}-bridge`});
    const borrow = createGraphBufferImporter(graph);
    const density = resources.createBuffer('density', 4 * WILDLIFE_CELL_COUNT);
    const parameters = getGPUBrownianBridgeUtilizationParameterValues({extent: WILDLIFE_EXTENT});
    graph.add(
      new GPUBrownianBridgeUtilization({
        id: `${WILDLIFE_JOURNEY_ID}-bridge`,
        positions: borrow(resources.createBuffer('positions', tracks.positions), 'float32x2'),
        timestamps: borrow(resources.createBuffer('timestamps', tracks.timestamps), 'float32'),
        trackOffsets: borrow(resources.createBuffer('offsets', tracks.trackOffsets), 'uint32'),
        motionVariances: borrow(
          resources.createBuffer('motion-variances', tracks.motionVariances),
          'float32'
        ),
        locationErrors: borrow(
          resources.createBuffer('location-errors', tracks.locationErrors),
          'float32'
        ),
        gridSize: [WILDLIFE_GRID.width, WILDLIFE_GRID.height],
        parameters: borrow(resources.createBuffer('parameters', parameters), 'float32'),
        subStepCount: WILDLIFE_BRIDGE_SUB_STEP_COUNT,
        tailPolicy: 'full',
        output: {density: borrow(density, 'float32')}
      })
    );
    submitGraph(device, resources.track(await graph.compileAsync()));
    return await readPackedBuffer(density, 0, 'float32', WILDLIFE_CELL_COUNT);
  } finally {
    resources.destroy();
  }
}

async function runRasterCircuit(device: Device, density: Float32Array, barrier: WildlifeBarrier) {
  const surface = prepareWildlifeResistance(density, barrier);
  const {resistance, validity, source, sink} = surface;
  const id = `${WILDLIFE_JOURNEY_ID}-${barrier}`;
  const resources = new SpatialAnalysisResources(device, id);
  try {
    const graph = new GPUCommandGraph<undefined>(device, {id});
    const borrow = createGraphBufferImporter(graph);
    // Four neighbors allocate an east slot and a row-forward slot for every cell.
    const edgeCount = WILDLIFE_CELL_COUNT * 2;
    const parameters = getRasterResistanceConnectivityParameterValues(WILDLIFE_GRID);
    const edges = resources.createBuffer('edges', 8 * edgeCount);
    const conductances = resources.createBuffer('conductances', 4 * edgeCount);
    const potentials = resources.createBuffer('potentials', 4 * WILDLIFE_CELL_COUNT);
    const vertexCurrents = resources.createBuffer('cell-currents', 4 * WILDLIFE_CELL_COUNT);
    const diagnostics = resources.createBuffer('diagnostics', 16);
    const solverStatus = resources.createBuffer('solve-status', 16);
    graph.add(gpuRasterResistanceConnectivityRecipe, {
      id,
      grid: WILDLIFE_GRID,
      resistance: {
        id: `${id}-resistance`,
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: borrow(resources.createBuffer('resistance', resistance), 'float32')
        },
        validity: borrow(resources.createBuffer('validity', validity), 'uint32')
      },
      parameters: borrow(resources.createBuffer('parameters', parameters), 'float32'),
      neighborhood: 4,
      source,
      sink,
      maximumIterations: 64,
      connectivityIterations: 16,
      tolerance: 1e-4,
      output: {
        potentials: borrow(potentials, 'float32'),
        vertexCurrents: borrow(vertexCurrents, 'float32'),
        diagnostics: borrow(diagnostics, 'float32x4'),
        solverStatus: borrow(solverStatus, 'uint32x4'),
        edges: borrow(edges, 'uint32x2'),
        conductances: borrow(conductances, 'float32')
      }
    });
    submitGraph(device, resources.track(await graph.compileAsync()));
    const [edgeRows, edgeConductances, cellCurrents, gpuDiagnostics, gpuStatus] = await Promise.all(
      [
        readPackedBuffer(edges, 0, 'uint32', edgeCount * 2),
        readPackedBuffer(conductances, 0, 'float32', edgeCount),
        readPackedBuffer(vertexCurrents, 0, 'float32', WILDLIFE_CELL_COUNT),
        readPackedBuffer(diagnostics, 0, 'float32', 4),
        readPackedBuffer(solverStatus, 0, 'uint32', 4)
      ]
    );
    return {
      surface,
      edges: edgeRows,
      conductances: edgeConductances,
      circuit: resolveWildlifeCircuit(edgeRows, edgeConductances, source, sink),
      gpu: {
        cellCurrents,
        effectiveResistance: gpuDiagnostics[0],
        maximumResidual: gpuDiagnostics[1],
        status: {
          converged: gpuStatus[0],
          iterationCount: gpuStatus[1],
          reachable: gpuStatus[2],
          invalidCount: gpuStatus[3]
        }
      }
    };
  } finally {
    resources.destroy();
  }
}
