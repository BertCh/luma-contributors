// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeMapMatchingOnCPU,
  getCPUNearestSegmentLowerBound,
  getCPUNearestSegmentProjection,
  getGPUMapMatchingParameterValues,
  GPU_MAP_MATCHING_NONE,
  GPU_NETWORK_SNAPPING_NONE,
  GPUNetworkSnapping
} from '@luma-contributors/analysis/gpu-network';
import {normalizeKeplerScalarRange} from '../selection/scalar-range';
import type {CatalogGpuContext} from './catalog-binding-types';
import type {CatalogPosition} from './catalog-geojson';
import {makeLocalFrame} from './catalog-local-frame';
import {
  getNetworkSnapSegments,
  makeSnappedNetworkPoint,
  snapProjectedNetworkPoint,
  type NetworkGraph,
  type NetworkSnapSegment,
  type SnappedPoint
} from './catalog-network';
import {withCatalogGpuSession} from './catalog-gpu-session';

/** Point-by-segment products at or above this size use the BVH candidate search instead of the full scan. */
export const SNAP_INDEX_PRODUCT_THRESHOLD = 1 << 16;

/** Candidate edges reserved per point on the BVH path; an overflow reruns the exact scan. */
const SNAP_CANDIDATES_PER_POINT = 16;
/** Leave headroom for float32 squared distances and dot products at large coordinate magnitudes. */
const MAXIMUM_PADDED_SNAP_MAGNITUDE = 2 ** 60;

export type CatalogSnapIndexMode = 'auto' | 'bvh' | 'scan';

export type CatalogSnapOptions = {
  /** `auto` (default) indexes large point-by-segment products, `bvh` always indexes, `scan` never does. */
  spatialIndex?: CatalogSnapIndexMode;
  /** Receives which search ran: `bvh`, `scan` or `scan-after-overflow`. */
  onSearch?: (search: 'bvh' | 'scan' | 'scan-after-overflow') => void;
};

export type CatalogSnapResult = {
  snapped: (SnappedPoint | null)[];
  engine: 'gpu' | 'cpu-reference';
  /** Why the GPU did not run when engine is cpu-reference. */
  fallbackReason?: string;
};

/** Give each polyline segment a CSR slot in edge, then segment order for both searches. */
function prepareSnapTopology(segments: readonly NetworkSnapSegment[]) {
  const nodeValues: number[] = [];
  const neighborValues: number[] = [];
  const offsets = new Uint32Array(2 * segments.length + 1);
  segments.forEach(({start, end}, row) => {
    nodeValues.push(start[0], start[1], end[0], end[1]);
    // Node 2s owns one slot to node 2s + 1, so slot s is segment s; node 2s + 1 owns none.
    neighborValues.push(2 * row + 1);
    offsets[2 * row] = row;
    offsets[2 * row + 1] = row + 1;
  });
  offsets[2 * segments.length] = segments.length;
  return {nodeValues, neighborValues, offsets};
}

/**
 * Seed the search with the CPU map-matching twin on losslessly packed coordinates. The Float64
 * nearest-segment search verifies candidates that can beat that bound on the original coordinates.
 */
export function snapCatalogPointsOnCpu(
  graph: NetworkGraph,
  points: readonly CatalogPosition[],
  maximumDistance: number
): (SnappedPoint | null)[] {
  if (!points.length) return [];
  const frame = makeLocalFrame(graph.coordinateSystem, graph.nodes);
  const segments = Array.from(getNetworkSnapSegments(graph, frame.forward));
  if (!segments.length) return points.map(() => null);
  const snapReference = (point: CatalogPosition, seed?: NetworkSnapSegment) =>
    snapProjectedNetworkPoint(graph, segments, point, maximumDistance, seed);
  const projectedPoints = points.map(frame.forward);
  if (!Number.isFinite(maximumDistance) || maximumDistance < 0)
    return projectedPoints.map(point => snapReference(point));
  const {minimum: searchRadius, empty} = normalizeKeplerScalarRange(
    'float32',
    maximumDistance,
    Number.MAX_VALUE
  );
  if (empty) return projectedPoints.map(point => snapReference(point));
  const {nodeValues, neighborValues, offsets} = prepareSnapTopology(segments);
  if (nodeValues.some(value => !isLosslesslyPacked(value)))
    return projectedPoints.map(point => snapReference(point));

  const pointRows: number[] = [];
  const pointValues: number[] = [];
  const snapped = projectedPoints.map((point, pointIndex) => {
    const [horizontal, vertical] = point;
    if (!isLosslesslyPacked(horizontal) || !isLosslesslyPacked(vertical))
      return snapReference(point);
    pointRows.push(pointIndex);
    pointValues.push(horizontal, vertical);
    return null;
  });
  if (!pointRows.length) return snapped;
  // A cellSize at least as large as the radius prevents clamping, while sigma keeps the
  // isolated fix's emission score well above the twin's invalid-score cutoff.
  const scale = Math.max(1, searchRadius);
  const {matchedEdges} = computeMapMatchingOnCPU(
    {
      positions: Float32Array.from(pointValues),
      trackOffsets: Uint32Array.from({length: pointRows.length + 1}, (_, index) => index),
      parameters: getGPUMapMatchingParameterValues({
        sigma: scale,
        beta: 1,
        searchRadius
      }),
      topology: {
        offsets,
        neighbors: Uint32Array.from(neighborValues),
        nodePositions: Float32Array.from(nodeValues)
      }
    },
    {cellSize: scale, candidateCount: 1}
  );
  pointRows.forEach((pointIndex, row) => {
    const segment = matchedEdges[row];
    snapped[pointIndex] = snapReference(
      projectedPoints[pointIndex],
      segment === GPU_MAP_MATCHING_NONE ? undefined : segments[segment]
    );
  });
  return snapped;
}

function isLosslesslyPacked(value: number): boolean {
  return Number.isFinite(value) && Math.fround(value) === value;
}

/**
 * Snaps points to a network on the GPU with GPUNetworkSnapping.
 *
 * Each polyline segment becomes its own two-node edge of a disconnected segment topology.
 * The nearest segment maps back to its owning edge and the fraction along the whole edge is
 * rebuilt from cumulative lengths. The host resolves distance limits and competing segments
 * when the float32 results cannot certify the winner.
 */
export async function snapCatalogPointsOnGpu(
  context: CatalogGpuContext,
  graph: NetworkGraph,
  points: readonly CatalogPosition[],
  maximumDistance: number,
  options: CatalogSnapOptions = {}
): Promise<(SnappedPoint | null)[]> {
  if (!points.length) return [];
  const frame = makeLocalFrame(graph.coordinateSystem, graph.nodes);
  const segments = Array.from(getNetworkSnapSegments(graph, frame.forward));
  if (!segments.length) return points.map(() => null);
  const {nodeValues, neighborValues, offsets} = prepareSnapTopology(segments);
  const packedNodes = Float32Array.from(nodeValues);
  const weights = new Float32Array(segments.length);
  segments.forEach(({start, end}, segment) => {
    weights[segment] = Math.hypot(end[0] - start[0], end[1] - start[1]);
  });
  const projectedPoints = points.map(frame.forward);
  const packedPoints = new Float32Array(points.length * 2);
  let magnitude = Math.abs(maximumDistance);
  let finiteTopology = true;
  for (const value of nodeValues) {
    if (Number.isFinite(value)) magnitude = Math.max(magnitude, Math.abs(value));
    else finiteTopology = false;
  }
  projectedPoints.forEach(([horizontal, vertical], pointIndex) => {
    if (Number.isFinite(horizontal) && Number.isFinite(vertical))
      magnitude = Math.max(magnitude, Math.abs(horizontal), Math.abs(vertical));
    packedPoints[2 * pointIndex] = horizontal;
    packedPoints[2 * pointIndex + 1] = vertical;
  });
  // Pad for float32 input rounding and segment projection. The minimum padding covers the
  // range in which squaring small float32 coordinates can underflow.
  const canPad =
    finiteTopology && maximumDistance >= 0 && magnitude <= MAXIMUM_PADDED_SNAP_MAGNITUDE;
  const boundaryTolerance = canPad ? Math.max(2 ** -60, magnitude * 2 ** -18) : 0;
  const candidateRadius = maximumDistance + 2 * boundaryTolerance;
  const mode = options.spatialIndex ?? 'auto';
  // Keep the original search selection for ordinary cases and exact zero-radius requests.
  const canIndex = maximumDistance > 0 && canPad;
  const useIndex =
    canIndex &&
    (mode === 'bvh' ||
      (mode === 'auto' && points.length * segments.length >= SNAP_INDEX_PRODUCT_THRESHOLD));
  const runSnap = (indexed: boolean) =>
    withCatalogGpuSession(context.device, 'catalog-snapping', async session => {
      const snappedEdges = session.output('snapped-edges', 'uint32', points.length);
      const snapFractions = session.output('snap-fractions', 'float32', points.length);
      const snapDistances = session.output('snap-distances', 'float32', points.length);
      const overflow = session.output('snap-overflow', 'uint32', 1);
      session.graph.add(
        new GPUNetworkSnapping({
          positions: session.input('points', packedPoints, 'float32x2'),
          topology: {
            offsets: session.input('offsets', offsets, 'uint32'),
            neighbors: session.input('neighbors', Uint32Array.from(neighborValues), 'uint32'),
            weights: session.input('weights', weights, 'float32'),
            nodePositions: session.input('nodes', packedNodes, 'float32x2')
          },
          maximumSnapDistance: session.input(
            'maximum-distance',
            Float32Array.of(candidateRadius),
            'float32'
          ),
          ...(indexed
            ? {
                candidateCapacity: points.length * SNAP_CANDIDATES_PER_POINT,
                spatialSort: true
              }
            : {}),
          output: {
            snappedEdges: snappedEdges.view,
            snapFractions: snapFractions.view,
            snapDistances: snapDistances.view,
            ...(indexed ? {status: {overflow: overflow.view}} : {})
          }
        })
      );
      session.run();
      return {
        edges: await session.readUint32(snappedEdges),
        fractions: await session.readFloat32(snapFractions),
        distances: await session.readFloat32(snapDistances),
        overflowed: indexed ? (await session.readScalar(overflow)) !== 0 : false
      };
    });
  let search: 'bvh' | 'scan' | 'scan-after-overflow' = useIndex ? 'bvh' : 'scan';
  let result = await runSnap(useIndex).catch(failure => {
    if (!useIndex) throw failure;
    search = 'scan-after-overflow';
    return undefined;
  });
  if (!result) result = await runSnap(false);
  else if (useIndex && result.overflowed) {
    // Candidate capacity dropped work: the exact scan is the fallback, never a wrong answer.
    result = await runSnap(false);
    search = 'scan-after-overflow';
  }
  options.onSearch?.(search);
  return projectedPoints.map((point, pointIndex) => {
    if (!Number.isFinite(point[0]) || !Number.isFinite(point[1])) return null;
    const row = result.edges[pointIndex];
    const segment = row === GPU_NETWORK_SNAPPING_NONE ? undefined : segments[row];
    if (!segment && canPad && maximumDistance > 0) return null;
    if (segment && canPad) {
      // Packing can erase the segment direction even when its distance is well inside the radius.
      const nodeOffset = 4 * row;
      const collapsed =
        packedNodes[nodeOffset] === packedNodes[nodeOffset + 2] &&
        packedNodes[nodeOffset + 1] === packedNodes[nodeOffset + 3] &&
        (segment.start[0] !== segment.end[0] || segment.start[1] !== segment.end[1]);
      if (collapsed)
        return snapProjectedNetworkPoint(graph, segments, point, maximumDistance, segment);
      const distance = result.distances[pointIndex];
      const fraction = result.fractions[pointIndex];
      const host = getCPUNearestSegmentProjection(point, segment);
      // Float32 packing can move an interior foot to an endpoint while preserving its distance.
      const lostInteriorProjection =
        (fraction <= 0 || fraction >= 1) && host.fraction > 0 && host.fraction < 1;
      // The GPU only returns one candidate. A competitor inside this interval could have
      // lost a float32 tie despite being closer on the original coordinates.
      const competingDistance = Math.max(distance, host.distance) + 2 * boundaryTolerance;
      if (
        Number.isFinite(fraction) &&
        !lostInteriorProjection &&
        distance > boundaryTolerance &&
        distance < maximumDistance - boundaryTolerance &&
        host.distance > boundaryTolerance &&
        host.distance < maximumDistance - boundaryTolerance &&
        !segments.some(
          other =>
            other !== segment && getCPUNearestSegmentLowerBound(other, point) <= competingDistance
        )
      ) {
        return makeSnappedNetworkPoint(
          graph,
          segment,
          Math.max(0, Math.min(1, fraction)),
          distance,
          point
        );
      }
    }
    return snapProjectedNetworkPoint(graph, segments, point, maximumDistance, segment);
  });
}

/** GPU snapping with the CPU snap as fallback (no device failure, unsupported size, any GPU error). */
export async function snapCatalogPoints(
  context: CatalogGpuContext | undefined,
  graph: NetworkGraph,
  points: readonly CatalogPosition[],
  maximumDistance: number,
  options: CatalogSnapOptions = {}
): Promise<CatalogSnapResult> {
  const snapOnCpu = (fallbackReason?: string): CatalogSnapResult => ({
    snapped: snapCatalogPointsOnCpu(graph, points, maximumDistance),
    engine: 'cpu-reference',
    ...(fallbackReason ? {fallbackReason} : {})
  });
  if (!context) return snapOnCpu('no GPU device');
  try {
    return {
      snapped: await snapCatalogPointsOnGpu(context, graph, points, maximumDistance, options),
      engine: 'gpu'
    };
  } catch (error) {
    return snapOnCpu(error instanceof Error ? error.message : 'GPU snapping failed');
  }
}
