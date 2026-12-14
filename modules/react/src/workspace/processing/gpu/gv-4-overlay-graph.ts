// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUPolygonOverlayPlanningProps} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {Buffer, type Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {defineCommandPipeline} from '../../../core/command-graph';
import type {MapFeature} from '../../../map/features';
import type {Bounds, Coordinate} from '../../../map/projection';
import type {ToolInput} from '../types';
import {hasCrossingEdges} from '../vector-topology';
import {checkStatusWord, packPolygonRings, readFloat32Buffer, readUint32Buffer} from './pack';

export const OVERLAY_CONTRIBUTOR = 'GPUPolygonOverlay';
export const MAXIMUM_OVERLAY_ROWS = 4096;
export const MAXIMUM_OVERLAY_PASSES = 256;
export const MAXIMUM_OVERLAY_VERTICES = 100_000;
const MAXIMUM_OVERLAY_SCRATCH_BYTES = 256 * 1024 ** 2;
const MINIMUM_GRID_STEP = 2 ** -30;

type PolygonGeometry = Extract<MapFeature['geometry'], {type: 'Polygon' | 'MultiPolygon'}>;
type Dimensions = GPUPolygonOverlayPlanningProps['left'];
type PackedPolygons = ReturnType<typeof packPolygonRings>;
export type OverlayFrame = {origin: Coordinate; step: number};

export function extendOverlayBounds(
  [west, south, east, north]: Bounds,
  [otherWest, otherSouth, otherEast, otherNorth]: Bounds
): Bounds {
  return [
    Math.min(west, otherWest),
    Math.min(south, otherSouth),
    Math.max(east, otherEast),
    Math.max(north, otherNorth)
  ];
}

export function inspectPolygon(feature: MapFeature): Dimensions & {bounds: Bounds} {
  const {geometry} = feature;
  if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon')
    throw new Error('WebGPU overlay requires polygon features. Choose CPU for other geometry.');
  let vertexCount = 0;
  let ringCount = 0;
  let west = Infinity;
  let south = Infinity;
  let east = -Infinity;
  let north = -Infinity;
  const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
  for (const polygon of polygons) {
    if (!polygon.length) throw new Error('WebGPU overlay requires a polygon shell. Choose CPU.');
    for (const ring of polygon) {
      const first = ring[0];
      const last = ring.at(-1);
      if (ring.length < 4 || first[0] !== last?.[0] || first[1] !== last[1])
        throw new Error(
          'WebGPU overlay requires closed polygon rings with at least three vertices.'
        );
      vertexCount += ring.length - 1;
      ringCount++;
      if (vertexCount > MAXIMUM_OVERLAY_VERTICES) throwVertexLimit();
      for (const position of ring) {
        const [longitude, latitude] = position;
        if (position.length > 2)
          throw new Error(
            'WebGPU overlay supports XY coordinates only. Choose CPU to retain extra ordinates.'
          );
        if (!(Math.abs(longitude) <= 180 && Math.abs(latitude) <= 90))
          throw new Error(
            'WebGPU overlay requires finite longitude and latitude within geographic bounds.'
          );
        west = Math.min(west, longitude);
        south = Math.min(south, latitude);
        east = Math.max(east, longitude);
        north = Math.max(north, latitude);
      }
    }
  }
  if (!ringCount) throw new Error('WebGPU overlay requires a polygon shell. Choose CPU.');
  if (hasCrossingEdges(geometry))
    throw new Error('Split edges that cross the date line before a planar operation.');
  return {vertexCount, ringCount, bounds: [west, south, east, north]};
}

export function createOverlayFrame([west, south, east, north]: Bounds): OverlayFrame {
  const width = east - west;
  const height = north - south;
  // The contributor can increase vertexTolerance to fit its 22-bit extent. Supply a
  // power-of-two step large enough for the full selection and mask, including f32 upload.
  const minimumStep = Math.max(MINIMUM_GRID_STEP, Math.max(width, height) * 2 ** -22);
  let step = 2 ** Math.ceil(Math.log2(minimumStep));
  if (step < minimumStep) step *= 2;
  const center: Coordinate = [west + width / 2, south + height / 2];
  const alignOrigin = (cell: number): Coordinate => [
    Math.round(center[0] / cell) * cell,
    Math.round(center[1] / cell) * cell
  ];
  let origin = alignOrigin(step);
  const packedWidth = Math.fround(Math.fround(east - origin[0]) - Math.fround(west - origin[0]));
  const packedHeight = Math.fround(Math.fround(north - origin[1]) - Math.fround(south - origin[1]));
  if (Math.max(packedWidth, packedHeight) > step * 2 ** 22) {
    step *= 2;
    origin = alignOrigin(step);
  }
  // The centered origin keeps local magnitudes below the contributor's float32 limit.
  // Every pass can shift its internal origin only by whole cells, so the world grid is shared.
  return {origin, step};
}

export function throwVertexLimit(): never {
  throw new RangeError(
    `${OVERLAY_CONTRIBUTOR} exceeds the workspace's ${MAXIMUM_OVERLAY_VERTICES.toLocaleString()} input vertex limit. Filter the layers or choose CPU.`
  );
}

export function createOverlayPlan(
  operation: GPUPolygonOverlayPlanningProps['operation'],
  left: Dimensions,
  right?: Dimensions,
  vertexTolerance = MINIMUM_GRID_STEP
): GPUPolygonOverlayPlanningProps {
  const inputVertices = left.vertexCount + (right?.vertexCount ?? 0);
  if (inputVertices > MAXIMUM_OVERLAY_VERTICES) throwVertexLimit();
  const expandedRows = inputVertices + left.ringCount + (right?.ringCount ?? 0);
  const intersections = Math.max(32, 2 * expandedRows);
  const nodedSegments = 4 * (expandedRows + intersections);
  const ringCapacity = Math.floor(nodedSegments / 3);
  // Reserve space for the contributor's two BVHs, snap-rounding, scans and ring assembly.
  // The public planner also checks each individual scratch binding against the device limits.
  const scratchBytes = 2048 * (expandedRows + intersections) + 1024 * nodedSegments;
  if (scratchBytes > MAXIMUM_OVERLAY_SCRATCH_BYTES)
    throw new RangeError(
      `${OVERLAY_CONTRIBUTOR} exceeds the workspace's 256 MiB scratch budget. Filter the layers or choose CPU.`
    );
  return {
    id: OVERLAY_CONTRIBUTOR,
    operation,
    fillRule: 'even-odd',
    left,
    right,
    capacity: {intersections, nodedSegments},
    output: {
      vertexCapacity: nodedSegments + ringCapacity,
      ringCapacity,
      boundaryCapacity: nodedSegments
    },
    vertexTolerance
  };
}

export function packOverlayPolygons(
  input: ToolInput,
  origin?: Coordinate,
  originals?: Map<string, readonly number[]>
) {
  const features = input.rows.map(row => {
    const feature = input.layer.features[row];
    const {geometry} = feature;
    if (geometry.type === 'Polygon')
      return {
        ...feature,
        geometry: {...geometry, coordinates: geometry.coordinates.map(ring => ring.slice(0, -1))}
      };
    if (geometry.type === 'MultiPolygon')
      return {
        ...feature,
        geometry: {
          ...geometry,
          coordinates: geometry.coordinates.map(polygon => polygon.map(ring => ring.slice(0, -1)))
        }
      };
    throw new Error('WebGPU overlay requires polygon features. Choose CPU for other geometry.');
  });
  return packPolygonRings(
    {...input, layer: {...input.layer, features}, rows: features.map((_, row) => row)},
    origin,
    originals
  );
}

/** Each graph invocation belongs to a single output row, possibly containing many polygons. */
export function assembleOverlayGeometry(
  positions: Float32Array,
  rings: Uint32Array,
  polygons: Uint32Array,
  {origin, step}: OverlayFrame
): PolygonGeometry | undefined {
  function restoreCoordinate(value: number, axis: number, limit: number) {
    const coordinate = value + origin[axis];
    // Allow only an excursion within the nearest-cell rounding displacement.
    if (!(Math.abs(coordinate) <= limit + step / 2))
      throw new Error(OVERLAY_CONTRIBUTOR + ' returned a coordinate outside geographic bounds.');
    return Math.max(-limit, Math.min(limit, coordinate));
  }

  const parts = [];
  for (let polygon = 0; polygon + 1 < polygons.length; polygon++) {
    const coordinates = [];
    for (let ring = polygons[polygon]; ring < polygons[polygon + 1]; ring++) {
      const start = rings[ring];
      const end = rings[ring + 1];
      if (!(end - start >= 3 && end * 2 <= positions.length))
        throw new Error(OVERLAY_CONTRIBUTOR + ' returned invalid ring offsets.');
      const vertices: Coordinate[] = [];
      for (let vertex = start; vertex < end; vertex++) {
        vertices.push([
          restoreCoordinate(positions[2 * vertex], 0, 180),
          restoreCoordinate(positions[2 * vertex + 1], 1, 90)
        ]);
      }
      // The contributor's polygon output closes rings implicitly. GeoJSON repeats the first point.
      const first = vertices[0];
      const last = vertices[vertices.length - 1];
      if (first[0] !== last[0] || first[1] !== last[1]) vertices.push([...first]);
      if (vertices.length < 4)
        throw new Error(OVERLAY_CONTRIBUTOR + ' returned a polygon ring with too few vertices.');
      coordinates.push(vertices);
    }
    if (!coordinates.length) throw new Error(OVERLAY_CONTRIBUTOR + ' returned an empty polygon.');
    parts.push(coordinates);
  }
  if (!parts.length) return undefined;
  return parts.length === 1
    ? {type: 'Polygon', coordinates: parts[0]}
    : {type: 'MultiPolygon', coordinates: parts};
}

export async function runOverlayGraph(
  device: Device,
  signal: AbortSignal,
  plan: GPUPolygonOverlayPlanningProps,
  left: PackedPolygons,
  right?: PackedPolygons
) {
  const {GPUPolygonOverlay} = await import('@luma-contributors/analysis/gpu-spatial-analysis');
  signal.throwIfAborted();
  const pipeline = defineCommandPipeline({
    id: 'workspace-polygon-overlay',
    build({graph, own}) {
      function storage<Format extends 'uint32' | 'float32x2'>(
        name: string,
        format: Format,
        source: number | Float32Array | Uint32Array
      ) {
        const width = format === 'float32x2' ? 8 : 4;
        const buffer = own(
          device.createBuffer({
            id: name,
            usage:
              Buffer.STORAGE | (typeof source === 'number' ? Buffer.COPY_SRC : Buffer.COPY_DST),
            ...(typeof source === 'number' ? {byteLength: source * width} : {data: source})
          })
        );
        const {id, byteLength, usage} = buffer;
        const handle = graph.importBuffer({id, byteLength, usage}, buffer);
        return {buffer, view: graph.createDataView(handle, {format, length: byteLength / width})};
      }

      function upload(name: string, data: PackedPolygons) {
        return {
          kind: 'polygons' as const,
          positions: storage(name + '-positions', 'float32x2', data.vertices).view,
          featureOffsets: storage(name + '-features', 'uint32', data.featureOffsets).view,
          polygonOffsets: storage(name + '-polygons', 'uint32', data.polygonOffsets).view,
          ringOffsets: storage(name + '-rings', 'uint32', data.ringOffsets).view
        };
      }
      const {vertexCapacity, ringCapacity, boundaryCapacity} = plan.output;
      const positions = storage('positions', 'float32x2', vertexCapacity);
      const features = storage('feature-offsets', 'uint32', ringCapacity + 1);
      const polygons = storage('polygon-offsets', 'uint32', ringCapacity + 1);
      const rings = storage('ring-offsets', 'uint32', ringCapacity + 1);
      const count = storage('feature-count', 'uint32', 1);
      const overflow = storage('overflow', 'uint32', 1);
      const candidateOverflow = storage('candidate-overflow', 'uint32', 1);
      const boundaryOverflow = storage('boundary-overflow', 'uint32', 1);
      const boundaryCandidateOverflow = storage('boundary-candidate-overflow', 'uint32', 1);
      graph.add(
        new GPUPolygonOverlay({
          ...plan,
          left: upload('left', left),
          right: right && upload('right', right),
          output: {
            geometry: {
              kind: 'polygons',
              positions: positions.view,
              featureOffsets: features.view,
              polygonOffsets: polygons.view,
              ringOffsets: rings.view
            },
            status: {
              count: count.view,
              overflow: overflow.view,
              candidateOverflow: candidateOverflow.view
            },
            boundary: {
              endpoints: createTransientView(graph, 'endpoints', 'float32x4', boundaryCapacity),
              operandIds: createTransientView(graph, 'operand-ids', 'uint32', boundaryCapacity),
              sourceFeatureIds: createTransientView(
                graph,
                'source-feature-ids',
                'uint32',
                boundaryCapacity
              ),
              status: {
                count: createTransientView(graph, 'boundary-count', 'uint32', 1),
                requiredCount: createTransientView(graph, 'boundary-required-count', 'uint32', 1),
                overflow: boundaryOverflow.view,
                candidateOverflow: boundaryCandidateOverflow.view
              }
            }
          }
        })
      );
      return {
        outputs: {
          positions,
          features,
          polygons,
          rings,
          count,
          overflow,
          candidateOverflow,
          boundaryOverflow,
          boundaryCandidateOverflow
        },
        bind: () => ({parameters: undefined})
      };
    }
  });

  const session = await pipeline.create(device, undefined);
  try {
    signal.throwIfAborted();
    const {outputs} = session.run(undefined);
    for (const [label, {buffer}] of [
      ['boundary candidate capacity or precision', outputs.boundaryCandidateOverflow],
      ['boundary or noding capacity', outputs.boundaryOverflow],
      ['candidate capacity or incomplete ring assembly', outputs.candidateOverflow],
      ['ring or vertex capacity', outputs.overflow]
    ] as const) {
      checkStatusWord(
        await readUint32Buffer(buffer, signal, 1),
        OVERLAY_CONTRIBUTOR + ' ' + label + ' (choose CPU)'
      );
    }
    const [featureCount] = await readUint32Buffer(outputs.count.buffer, signal, 1);
    if (!featureCount) return undefined;
    const {ringCapacity, vertexCapacity} = plan.output;
    function checkCount(value: number, capacity: number, label: string) {
      if (!value || value > capacity)
        throw new Error(OVERLAY_CONTRIBUTOR + ' returned an invalid ' + label + ' count.');
      return value;
    }
    checkCount(featureCount, ringCapacity, 'feature');
    const features = await readUint32Buffer(outputs.features.buffer, signal, featureCount + 1);
    const polygonCount = checkCount(features[featureCount], ringCapacity, 'polygon');
    const polygons = await readUint32Buffer(outputs.polygons.buffer, signal, polygonCount + 1);
    const ringCount = checkCount(polygons[polygonCount], ringCapacity, 'ring');
    const rings = await readUint32Buffer(outputs.rings.buffer, signal, ringCount + 1);
    const vertexCount = checkCount(rings[ringCount], vertexCapacity, 'vertex');
    const positions = await readFloat32Buffer(outputs.positions.buffer, signal, vertexCount * 2);
    return assembleOverlayGeometry(positions, rings, polygons, {
      origin: left.origin,
      step: plan.vertexTolerance
    });
  } finally {
    session.destroy();
  }
}
