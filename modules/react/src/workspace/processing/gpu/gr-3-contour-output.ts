// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGeometryMeasures} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Device} from '@luma.gl/core/api';
import type {MapFeature} from '../../../map/features';
import {EARTH_CIRCUMFERENCE_METERS, type Coordinate} from '../../../map/projection';
import type {MapDataset} from '../../session';
import type {RasterGrid} from '../raster-grid';
import type {ToolRun} from '../types';
import {runRasterPass, validateRasterStorage} from './gr-3-raster';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const PRECISION_ERROR =
  'The contour cannot be placed or measured at WebGPU precision. Choose the CPU engine.';

type RawContours = {
  levelRows: Uint32Array;
  segments: Float32Array;
  segmentEdges: Uint32Array;
};

function placeCrossing(
  grid: RasterGrid,
  elevations: Float32Array,
  level: number,
  edge: number,
  packedColumn: number,
  packedRow: number
) {
  const {width, height, origin, spacing} = grid;
  const horizontalCount = height * (width - 1);
  if (!(edge < horizontalCount + (height - 1) * width))
    throw new Error('Invalid WebGPU contour edge ID.');
  const horizontal = edge < horizontalCount;
  const index = horizontal ? edge : edge - horizontalCount;
  const stride = horizontal ? width - 1 : width;
  const row = Math.floor(index / stride);
  const column = index % stride;
  const first = row * width + column;
  const second = first + (horizontal ? 1 : width);
  const firstValue = elevations[first];
  const secondValue = elevations[second];
  const exactSample = firstValue === level ? first : secondValue === level ? second : undefined;
  const packedAxis = horizontal ? packedColumn : packedRow;
  const startAxis = horizontal ? column : row;
  if (
    !Number.isFinite(packedAxis) ||
    packedAxis < startAxis ||
    packedAxis > startAxis + 1 ||
    !Number.isFinite(firstValue) ||
    !Number.isFinite(secondValue) ||
    firstValue >= level === secondValue >= level
  ) {
    throw new Error('Invalid WebGPU contour crossing.');
  }
  // The GPU chooses the crossing's edge. Restore its placement only when float32 snapped
  // a non-equal crossing to the edge endpoint, and use exact lattice coordinates for equality.
  let axis = packedAxis;
  if (exactSample !== undefined) {
    axis = startAxis + Number(exactSample === second);
  } else if (packedAxis === startAxis || packedAxis === startAxis + 1) {
    axis = startAxis + (level - firstValue) / (secondValue - firstValue);
    if (!(axis > startAxis && axis < startAxis + 1)) throw new Error(PRECISION_ERROR);
  }
  const coordinate: Coordinate = [
    origin[0] + ((horizontal ? axis : column) + 0.5) * spacing[0],
    origin[1] - ((horizontal ? row : axis) + 0.5) * spacing[1]
  ];
  return {coordinate, exactSample};
}

/** Place each published crossing and pack the same segments for the length pass. */
export function packContourSegments(
  grid: RasterGrid,
  elevations: Float32Array,
  levels: Float32Array,
  {levelRows, segments, segmentEdges}: RawContours,
  checkOutput?: (rows: number) => void
) {
  const groups = Array.from(levels, () => ({
    coordinates: [] as Coordinate[][],
    exactEdges: new Set<number>()
  }));
  const positions = new Float32Array(4 * levelRows.length);
  const lineOffsets = new Uint32Array(levelRows.length + 1);
  const groupIds = new Uint32Array(levelRows.length);
  const polarLatitude = Math.max(
    Math.abs(grid.firstCenter[1]),
    Math.abs(grid.firstCenter[1] - (grid.height - 1) * grid.spacing[1])
  );
  const longitudeScale = Math.max(0, Math.cos((polarLatitude * Math.PI) / 180));
  let count = 0;
  let outputRows = 0;
  for (const [row, levelIndex] of levelRows.entries()) {
    const group = groups[levelIndex];
    if (!group) throw new Error('Invalid WebGPU contour level index.');
    const level = levels[levelIndex];
    const position = row * 4;
    const start = placeCrossing(
      grid,
      elevations,
      level,
      segmentEdges[2 * row],
      segments[position],
      -segments[position + 1]
    );
    const end = placeCrossing(
      grid,
      elevations,
      level,
      segmentEdges[2 * row + 1],
      segments[position + 2],
      -segments[position + 3]
    );
    const firstSample = start.exactSample;
    const secondSample = end.exactSample;
    if (firstSample !== undefined && secondSample !== undefined) {
      if (firstSample === secondSample) continue;
      const first = Math.min(firstSample, secondSample);
      const second = Math.max(firstSample, secondSample);
      const horizontal =
        second - first === 1 && Math.floor(first / grid.width) === Math.floor(second / grid.width);
      const vertical = second - first === grid.width;
      // Only a true level edge can occur in both adjacent marching cells.
      if (horizontal || vertical) {
        const key = 2 * first + Number(vertical);
        if (group.exactEdges.has(key)) continue;
        group.exactEdges.add(key);
      }
    }
    const [startLongitude, startLatitude] = start.coordinate;
    const [endLongitude, endLatitude] = end.coordinate;
    // Spherical length is invariant under a common longitude shift. Upload the delta
    // so absolute longitudes do not erase the separation of close endpoints.
    const longitudeDelta = Math.fround(endLongitude - startLongitude);
    const packedStart = Math.fround(startLatitude);
    const packedEnd = Math.fround(endLatitude);
    const latitudeDelta = endLatitude - startLatitude;
    const angularScale = Math.max(
      Math.abs(latitudeDelta),
      longitudeScale * Math.abs(longitudeDelta)
    );
    // Guard a rounded latitude difference when it is large enough to affect the segment length.
    if (
      !(angularScale > 0) ||
      Math.abs(packedEnd - packedStart - latitudeDelta) > angularScale * 0.001
    )
      throw new Error(PRECISION_ERROR);
    if (!group.coordinates.length) {
      outputRows++;
      checkOutput?.(outputRows);
    }
    positions.set([0, packedStart, longitudeDelta, packedEnd], 4 * count);
    groupIds[count] = levelIndex;
    count++;
    lineOffsets[count] = 2 * count;
    group.coordinates.push([start.coordinate, end.coordinate]);
  }
  return {
    groups: groups.map(group => group.coordinates),
    positions: positions.subarray(0, 4 * count),
    lineOffsets: lineOffsets.subarray(0, count + 1),
    groupIds: groupIds.subarray(0, count)
  };
}

export async function measureContourLengths(
  input: ToolRun,
  device: Device,
  packed: ReturnType<typeof packContourSegments>
) {
  const {groups, positions, lineOffsets, groupIds} = packed;
  const count = groupIds.length;
  // Geometry measurement uses a 16-word scratch row per segment. The total includes
  // the sorted group columns, radix scratch, and packed position and offset buffers.
  validateRasterStorage(
    'GPUGeometryMeasures',
    device.limits,
    64 * Math.max(count, groups.length),
    128 * count + 96 * groups.length + 4096
  );
  return runRasterPass(
    input,
    device,
    'workspace-contour-length',
    'Measuring contours',
    ({graph, storage}) => {
      const lengths = storage('level-lengths', 'float32', groups.length);
      const invalid = storage('invalid-measure-count', 'uint32', 1);
      graph.add(
        new GPUGeometryMeasures({
          geometryType: 'lines',
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'great-circle',
            edgeModel: 'great-circle',
            units: 'meters',
            sphereRadius: EARTH_CIRCUMFERENCE_METERS / (2 * Math.PI)
          },
          positions: storage('positions', 'float32x2', positions).view,
          lineOffsets: storage('line-offsets', 'uint32', lineOffsets).view,
          groupIds: storage('contour-level-ids', 'uint32', groupIds).view,
          groupCount: groups.length,
          groupOutput: {lengths: lengths.view},
          output: {status: {invalidCount: invalid.view}},
          cooperativeRingRows: 0
        })
      );
      return {lengths, invalid};
    },
    async ({lengths, invalid}) => {
      checkStatusWord(
        await readUint32Buffer(invalid.buffer, input.signal, 1),
        'GPUGeometryMeasures invalid contour count'
      );
      return readFloat32Buffer(lengths.buffer, input.signal, groups.length);
    },
    [0.6, 0.9]
  );
}

export function publishContours(
  levels: Float32Array,
  groups: Coordinate[][][],
  lengths: Float32Array
): Pick<MapDataset, 'features' | 'summary'> {
  const features: MapFeature[] = [];
  for (const [index, coordinates] of groups.entries()) {
    if (!coordinates.length) continue;
    const level = levels[index];
    const length = lengths[index];
    if (!(Number.isFinite(length) && length > 0))
      throw new Error('WebGPU could not measure a nonzero contour length. Choose the CPU engine.');
    features.push({
      type: 'Feature',
      geometry: {type: 'MultiLineString', coordinates},
      properties: {
        name: 'Contour ' + Number(level.toPrecision(6)),
        Level: level,
        'Length (m)': length,
        Segments: coordinates.length
      }
    });
  }
  return {
    features,
    summary: [{label: 'float32Fields', value: JSON.stringify(['Level', 'Length (m)'])}]
  };
}
