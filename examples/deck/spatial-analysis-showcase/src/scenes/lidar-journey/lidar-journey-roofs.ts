// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGroupConvexHull} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Device} from '@luma.gl/core/api';
import {GPUPointCloudPlaneSegmentation} from '@luma-contributors/analysis/pointcloud-analysis';
import {LIDAR_NATIVE_METRES} from './lidar-journey-canopy';
import {createLidarJourneyGraph} from './lidar-journey-graph';
import {
  LIDAR_HEIGHT_THRESHOLD,
  type LidarJourneyInput,
  type LidarRoofWindow
} from './lidar-journey-input';

const MAXIMUM_ROOF_CANDIDATES = 8192;
const MAXIMUM_FOOTPRINT_VERTICES = 128;
const MAXIMUM_PLANE_ITERATIONS = 128;
const MINIMUM_PLANE_SUPPORT = 6;
const MINIMUM_VERTICAL_NORMAL_COMPONENT = 0.75;
const PLANE_DISTANCE_THRESHOLD_METRES = 0.15;

type Point = [east: number, north: number];

export type LidarJourneyRoof = {
  windowId: string;
  /** [normal East, normal North, normal Up, offset], in this plot's local XYZ. */
  coefficients: Float32Array;
  anchor: Float32Array;
  rootMeanSquareError: number;
  /** Ordered by input row. These are source tile IDs, which may be noncontiguous. */
  sourceRows: Uint32Array;
  /** Source tile ID per distinct hull vertex, in ring order. */
  vertexSourceRows: Uint32Array;
  /** Closed horizontal shell, counterclockwise in local metres. */
  ring: Point[];
  areaSquareMetres: number;
};

export type LidarRoofWindowResult = {
  windowId: string;
  candidatePointCount: number;
  candidateOverflow: number;
  planeStatus?: Awaited<ReturnType<typeof fitLidarRoof>>['status'];
  footprintStatus?: Awaited<ReturnType<typeof buildLidarRoofFootprint>>['status'];
  outcome:
    | 'candidate-overflow'
    | 'insufficient-candidates'
    | 'insufficient-plane'
    | 'steep-plane'
    | 'footprint-overflow'
    | 'degenerate-footprint'
    | 'roof';
  roof?: LidarJourneyRoof;
};

export async function computeLidarJourneyRoofs(
  device: Device,
  input: LidarJourneyInput,
  points: {classifications: Uint32Array; heights: Float32Array; heightStatus: Uint32Array},
  signal?: AbortSignal
): Promise<LidarRoofWindowResult[]> {
  const results: LidarRoofWindowResult[] = [];
  for (const window of input.roofWindows) {
    signal?.throwIfAborted();
    results.push(await computeLidarRoofWindow(device, input, points, window, signal));
  }
  return results;
}

async function computeLidarRoofWindow(
  device: Device,
  input: LidarJourneyInput,
  points: {classifications: Uint32Array; heights: Float32Array; heightStatus: Uint32Array},
  window: LidarRoofWindow,
  signal?: AbortSignal
): Promise<LidarRoofWindowResult> {
  const [west, south, east, north] = window.bounds;
  const candidateRows: number[] = [];
  let candidatePointCount = 0;
  for (let row = 0; row < input.sourceRows.length; row++) {
    if (
      input.classifications[row] !== window.classification ||
      points.classifications[row] === 2 ||
      points.heightStatus[row] !== 0 ||
      points.heights[row] < LIDAR_HEIGHT_THRESHOLD
    )
      continue;
    const eastward = input.positions[row * 3];
    const northward = input.positions[row * 3 + 1];
    if (eastward >= west && eastward < east && northward >= south && northward < north) {
      candidatePointCount++;
      if (candidateRows.length < MAXIMUM_ROOF_CANDIDATES) candidateRows.push(row);
    }
  }
  const result = {
    windowId: window.id,
    candidatePointCount,
    candidateOverflow: Number(candidatePointCount > MAXIMUM_ROOF_CANDIDATES)
  };
  if (result.candidateOverflow) return {...result, outcome: 'candidate-overflow'};
  if (candidatePointCount < MINIMUM_PLANE_SUPPORT)
    return {...result, outcome: 'insufficient-candidates'};

  const candidates = new Float32Array(candidatePointCount * 3);
  for (const [index, row] of candidateRows.entries()) {
    candidates.set(input.positions.subarray(row * 3, row * 3 + 3), index * 3);
  }
  const plane = await fitLidarRoof(device, candidates, signal);
  const withPlane = {...result, planeStatus: plane.status};
  if (!plane.validity || plane.status.overflow || plane.rows.length < MINIMUM_PLANE_SUPPORT) {
    return {...withPlane, outcome: 'insufficient-plane'};
  }
  if (Math.abs(plane.coefficients[2]) < MINIMUM_VERTICAL_NORMAL_COMPONENT)
    return {...withPlane, outcome: 'steep-plane'};

  const inlierRows = Uint32Array.from(plane.rows, row => candidateRows[row]);
  const sourceRows = Uint32Array.from(inlierRows, row => input.sourceRows[row]);
  const footprint = await buildLidarRoofFootprint(device, input.positions, inlierRows, signal);
  const withFootprint = {...withPlane, footprintStatus: footprint.status};
  if (footprint.status.overflow) return {...withFootprint, outcome: 'footprint-overflow'};
  if (footprint.ring.length < 4 || !(footprint.areaSquareMetres > 0)) {
    return {...withFootprint, outcome: 'degenerate-footprint'};
  }
  return {
    ...withFootprint,
    outcome: 'roof',
    roof: {
      windowId: window.id,
      coefficients: plane.coefficients,
      anchor: plane.anchor,
      rootMeanSquareError: plane.rootMeanSquareError,
      sourceRows,
      vertexSourceRows: Uint32Array.from(footprint.vertexIndices, row => sourceRows[row]),
      ring: footprint.ring,
      areaSquareMetres: footprint.areaSquareMetres
    }
  };
}

async function fitLidarRoof(device: Device, positions: Float32Array, signal?: AbortSignal) {
  const {graph, upload, destination, submit, destroy} = createLidarJourneyGraph(
    device,
    'lidar-journey-plane',
    signal
  );
  try {
    const sourceRows = destination('inlier-rows', 'uint32', positions.length / 3);
    const coefficients = destination('coefficients', 'float32x4');
    const anchor = destination('anchor', 'float32x3');
    const error = destination('root-mean-square-error', 'float32');
    const validity = destination('validity', 'uint32');
    const count = destination('count', 'uint32');
    const requiredCount = destination('required-count', 'uint32');
    const overflow = destination('overflow', 'uint32');
    const iterationCount = destination('iteration-count', 'uint32');
    const converged = destination('converged', 'uint32');
    const iterationLimitReached = destination('iteration-limit-reached', 'uint32');
    const approximation = destination('approximation', 'uint32');
    const code = destination('code', 'uint32');
    graph.add(
      new GPUPointCloudPlaneSegmentation({
        id: 'lidar-journey-seeded-plane',
        positions: upload('xyz', 'float32x3', positions),
        spatialContext: LIDAR_NATIVE_METRES,
        maximumIterations: MAXIMUM_PLANE_ITERATIONS,
        distanceThreshold: PLANE_DISTANCE_THRESHOLD_METRES,
        seed: 19,
        output: {
          sourceRows: sourceRows.view,
          coefficients: coefficients.view,
          anchor: anchor.view,
          rootMeanSquareError: error.view,
          validity: validity.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view,
            approximation: approximation.view,
            code: code.view
          }
        }
      })
    );
    await submit();
    const [support] = await count.read();
    const [
      rows,
      plane,
      planeAnchor,
      [rootMeanSquareError],
      [valid],
      [required],
      [overflowed],
      [iterations],
      [didConverge],
      [limitReached],
      [approximate],
      [outcome]
    ] = await Promise.all([
      sourceRows.read(support),
      coefficients.read(),
      anchor.read(),
      error.read(),
      validity.read(),
      requiredCount.read(),
      overflow.read(),
      iterationCount.read(),
      converged.read(),
      iterationLimitReached.read(),
      approximation.read(),
      code.read()
    ]);
    signal?.throwIfAborted();
    return {
      rows,
      coefficients: plane,
      anchor: planeAnchor,
      rootMeanSquareError,
      validity: valid,
      status: {
        count: support,
        requiredCount: required,
        overflow: overflowed,
        iterationCount: iterations,
        converged: didConverge,
        iterationLimitReached: limitReached,
        approximation: approximate,
        code: outcome
      }
    };
  } finally {
    destroy();
  }
}

async function buildLidarRoofFootprint(
  device: Device,
  positions: Float32Array,
  rows: Uint32Array,
  signal?: AbortSignal
) {
  const {graph, upload, destination, submit, destroy} = createLidarJourneyGraph(
    device,
    'lidar-journey-footprint',
    signal
  );
  try {
    const positions2D = new Float32Array(rows.length * 2);
    for (const [index, row] of rows.entries()) {
      positions2D[index * 2] = positions[row * 3];
      positions2D[index * 2 + 1] = positions[row * 3 + 1];
    }
    const vertexCapacity = Math.min(MAXIMUM_FOOTPRINT_VERTICES, rows.length);
    const indices = destination('vertex-indices', 'uint32', vertexCapacity);
    const overflow = destination('overflow', 'uint32');
    const precisionLimited = destination('precision-limited', 'uint32');
    const count = destination('count', 'uint32');
    const size = destination('size', 'uint32');
    graph.add(
      new GPUGroupConvexHull({
        id: 'lidar-journey-inlier-hull',
        positions: upload('horizontal-inliers', 'float32x2', positions2D),
        spatialContext: LIDAR_NATIVE_METRES,
        labels: upload('one-window', 'uint32', new Uint32Array(rows.length)),
        groupCount: 1,
        maximumVerticesPerGroup: MAXIMUM_FOOTPRINT_VERTICES,
        vertexCapacity,
        output: {
          vertexIndices: indices.view,
          offsets: destination('offsets', 'uint32', 2).view,
          counts: count.view,
          sizes: size.view,
          precisionLimited: precisionLimited.view,
          status: {overflow: overflow.view}
        }
      })
    );
    await submit();
    const [[vertexCount], [requiredCount], [overflowed], [precision]] = await Promise.all([
      count.read(),
      size.read(),
      overflow.read(),
      precisionLimited.read()
    ]);
    const vertexIndices = await indices.read(vertexCount);
    signal?.throwIfAborted();
    const ring: Point[] = Array.from(vertexIndices, index => [
      positions2D[index * 2],
      positions2D[index * 2 + 1]
    ]);
    let areaSquareMetres = 0;
    if (ring.length >= 3) {
      const [firstEast, firstNorth] = ring[0];
      for (let vertex = 1; vertex + 1 < ring.length; vertex++) {
        const [east, north] = ring[vertex];
        const [nextEast, nextNorth] = ring[vertex + 1];
        areaSquareMetres +=
          ((east - firstEast) * (nextNorth - firstNorth) -
            (north - firstNorth) * (nextEast - firstEast)) /
          2;
      }
      ring.push([firstEast, firstNorth]);
    }
    return {
      ring,
      areaSquareMetres,
      vertexIndices,
      status: {count: vertexCount, requiredCount, overflow: overflowed, precisionLimited: precision}
    };
  } finally {
    destroy();
  }
}
