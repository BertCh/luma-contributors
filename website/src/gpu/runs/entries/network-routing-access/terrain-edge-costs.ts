// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUTerrainEdgeCosts} from '@luma-contributors/analysis/gpu-network';
import {
  GPU_LINE_SEGMENTIZE_PARAMETER_LENGTH,
  getGPULineSegmentizeParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  GPU_RASTER_SAMPLING_PARAMETER_LENGTH,
  getGPURasterSamplingParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunLayer} from '../../define-run';
import {parameters} from './terrain-edge-costs.parameters';

const GRID: GPURasterMetadata = {
  width: 12,
  height: 8,
  affine: [1, 0, 0, 0, -1, 8],
  pixelInterpretation: 'area'
};
const MAP_PANEL = [0.06, 0.36, 0.94, 0.94] as const;
const PROFILE_PANEL = [0.1, 0.14, 0.9, 0.32] as const;
const ELEVATION_RANGE = [0, 4] as const;
const ANCHOR = [1.5, 1.5] as const;
const BEND = [5.5, 2.5] as const;
const DEFAULT_END = [10.5, 6.5] as const;

function getMapPoint(position: readonly [number, number], worldWidth: number): [number, number] {
  const [left, bottom, right, top] = MAP_PANEL;
  return [
    (left + (position[0] / GRID.width) * (right - left)) * worldWidth,
    bottom + (position[1] / GRID.height) * (top - bottom)
  ];
}

function snapToGrid(value: number, cellCount: number): number {
  return Math.max(0.5, Math.min(cellCount - 0.5, Math.round(value * 4) / 4));
}

function formatTime(seconds: number | undefined): string {
  if (seconds === undefined) return '…';
  return Number.isFinite(seconds) ? `${seconds.toFixed(1)} s` : 'blocked';
}

export default defineOperationRun({
  parameters,
  caption:
    'The chart plots sampled height over ground distance. Coral dots mark gaps in the synthetic ramp.',
  createInputs: ({world}) => {
    const cellCount = GRID.width * GRID.height;
    // Extend the headless ramp's 1/4 east and 1/8 north slope and leave one cell unmeasured.
    const elevations = Float32Array.from(
      {length: cellCount},
      (_, cell) => (cell % GRID.width) / 4 + (GRID.height - 1 - Math.floor(cell / GRID.width)) / 8
    );
    const validity = new Uint32Array(cellCount).fill(1);
    const missingCell = 5 * GRID.width + 7;
    validity[missingCell] = 0;
    const rasterDisplay = elevations.slice();
    rasterDisplay[missingCell] = Number.NaN;
    return {world, elevations, validity, rasterDisplay, end: [...DEFAULT_END] as [number, number]};
  },
  build(builder, inputs) {
    const capacity = 64;
    const positions = builder.allocate('line-positions', 'float32x2', 3);
    const offsets = builder.upload('line-offsets', 'uint32', Uint32Array.of(0, 3));
    const segmentize = builder.allocate(
      'segmentize',
      'float32',
      GPU_LINE_SEGMENTIZE_PARAMETER_LENGTH
    );
    const sampling = builder.allocate('sampling', 'float32', GPU_RASTER_SAMPLING_PARAMETER_LENGTH);
    const rasterDisplay = builder.upload('raster-display', 'float32', inputs.rasterDisplay);
    const profile = builder.allocate('profile-positions', 'float32x2', capacity);
    const elevations = builder.allocate('profile-elevations', 'float32', capacity);
    const forward = builder.allocate('forward-costs', 'float32', 1);
    const reverse = builder.allocate('reverse-costs', 'float32', 1);
    const weights = builder.allocate('csr-weights', 'float32', 2);
    const vertexCount = builder.allocate('vertex-count', 'uint32', 1);
    const allocateCount = (id: string) => builder.allocate(id, 'uint32', 1).view;
    const allocateMeasure = (id: string) => builder.allocate(id, 'float32', 1).view;
    const edgeCosts = new GPUTerrainEdgeCosts({
      positions: positions.view,
      lineOffsets: offsets.view,
      edgeParts: builder.upload('csr-part-direction', 'uint32x2', Uint32Array.of(0, 0, 0, 1)).view,
      grid: GRID,
      elevation: {
        id: 'ramp',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: builder.upload('ramp', 'float32', inputs.elevations).view
        },
        validity: builder.upload('ramp-validity', 'uint32', inputs.validity).view
      },
      segmentizeParameters: segmentize.view,
      samplingParameters: sampling.view,
      output: {
        positions: profile.view,
        lineOffsets: builder.allocate('profile-offsets', 'uint32', 2).view,
        elevations: elevations.view,
        validity: builder.allocate('sample-validity', 'uint32', capacity).view,
        sourceEdgeRows: builder.allocate('source-edge-rows', 'uint32', capacity).view,
        segmentGrades: builder.allocate('leg-grades', 'float32', capacity).view,
        sourcePartRows: allocateCount('source-part-row'),
        sourceFeatureRows: allocateCount('source-feature-row'),
        horizontalLength: allocateMeasure('horizontal-length'),
        length3D: allocateMeasure('length-3d'),
        ascent: allocateMeasure('ascent'),
        descent: allocateMeasure('descent'),
        grade: allocateMeasure('grade'),
        lineValidity: allocateCount('line-validity'),
        forwardCosts: forward.view,
        reverseCosts: reverse.view,
        weights: weights.view,
        status: {
          count: allocateCount('count'),
          requiredCount: allocateCount('required-count'),
          vertexCount: vertexCount.view,
          requiredVertexCount: allocateCount('required-vertex-count'),
          overflow: allocateCount('overflow'),
          approximation: allocateCount('approximation'),
          unresolvedCount: allocateCount('unresolved-count'),
          complete: allocateCount('complete')
        }
      }
    });
    builder.graph.add(edgeCosts);
    return {
      outputs: {rasterDisplay, profile, elevations, vertexCount, weights},
      update(values) {
        positions.write(Float32Array.of(...ANCHOR, ...BEND, ...inputs.end));
        segmentize.write(
          getGPULineSegmentizeParameterValues({maximumSegmentLength: values.maximumSegmentLength})
        );
        sampling.write(
          getGPURasterSamplingParameterValues(
            {method: values.method === 1 ? 'bilinear' : 'nearest'},
            GRID
          )
        );
      }
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [countBytes, positionBytes, elevationBytes] = await Promise.all([
      read(outputs.vertexCount),
      read(outputs.profile),
      read(outputs.elevations)
    ]);
    const count = new Uint32Array(countBytes.buffer, countBytes.byteOffset, 1)[0];
    if (count === 0) return undefined;
    const positions = new Float32Array(positionBytes.buffer, positionBytes.byteOffset, 2 * count);
    const elevations = new Float32Array(elevationBytes.buffer, elevationBytes.byteOffset, count);
    const stations = new Float32Array(count);
    const samples = new Float32Array(2 * count);
    const missing: number[] = [];
    for (let vertex = 0; vertex < count; vertex++) {
      const east = positions[2 * vertex];
      const north = positions[2 * vertex + 1];
      const point = getMapPoint([east, north], inputs.world.width);
      samples.set(point, 2 * vertex);
      if (!Number.isFinite(elevations[vertex])) missing.push(...point);
      if (vertex > 0) {
        stations[vertex] =
          stations[vertex - 1] +
          Math.hypot(east - positions[2 * vertex - 2], north - positions[2 * vertex - 1]);
      }
    }
    return {
      positions: upload('map-samples', 'float32x2', samples),
      stations: upload('profile-stations', 'float32', stations),
      elevations: upload('profile-chart-elevations', 'float32', elevations),
      missing: missing.length
        ? upload('missing-samples', 'float32x2', Float32Array.from(missing))
        : undefined
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'drag the endpoint',
    rest: ({world, toUnit}) => toUnit(getMapPoint(DEFAULT_END, world.width)),
    resolve(pointer, {inputs, outputs, world, peek}) {
      const [left, bottom, right, top] = MAP_PANEL;
      const end: [number, number] = [
        snapToGrid(((pointer.x / world.width - left) / (right - left)) * GRID.width, GRID.width),
        snapToGrid(((pointer.y - bottom) / (top - bottom)) * GRID.height, GRID.height)
      ];
      const changed = end[0] !== inputs.end[0] || end[1] !== inputs.end[1];
      inputs.end = end;
      const endpoint = getMapPoint(end, world.width);
      const forward = peek(outputs.weights)?.[0];
      const reverse = peek(outputs.weights)?.[1];
      return {
        rerun: changed,
        glyphs: [
          {
            shape: 'polyline',
            points: [
              ...getMapPoint(ANCHOR, world.width),
              ...getMapPoint(BEND, world.width),
              ...endpoint
            ]
          },
          {shape: 'crosshair', at: endpoint}
        ],
        readout: changed
          ? 'Measuring walking times…'
          : `Forward ${formatTime(forward)} · reverse ${formatTime(reverse)}`
      };
    }
  },
  draw: ({outputs, extra, theme}) => {
    const layers: RunLayer[] = [
      {
        layer: 'raster',
        context: true,
        values: outputs.rasterDisplay,
        columns: GRID.width,
        rows: GRID.height,
        range: ELEVATION_RANGE,
        panel: MAP_PANEL
      }
    ];
    if (extra) {
      layers.push(
        {
          layer: 'dots',
          positions: extra.positions,
          values: extra.elevations,
          range: ELEVATION_RANGE,
          radius: 7
        },
        {
          layer: 'chart',
          kind: 'scatter',
          values: extra.elevations,
          xValues: extra.stations,
          xRange: [0, 13],
          range: ELEVATION_RANGE,
          panel: PROFILE_PANEL,
          radius: 6,
          color: [...theme.categories[0], 1]
        }
      );
      if (extra.missing) {
        layers.push({
          layer: 'dots',
          positions: extra.missing,
          radius: 7,
          color: [1, 0.36, 0.32, 1]
        });
      }
    }
    return layers;
  }
});
