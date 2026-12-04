// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialContext} from '@luma-contributors/analysis/analysis-core';
import {GPUPointInPolygonJoin} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {GPUPointCloudCoordinateViews} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  getGPURasterSamplingParameterValues,
  GPURasterSampling,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './pointcloud-coordinate-views.parameters';

const CLOUD_ORIGIN = [500000.0625, 4650000.125, 128.25] as const;
const CLOUD_CONTEXT = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters',
  frame: {
    id: 'coordinate-views-survey',
    kind: 'crs',
    crs: 'EPSG:32633',
    anchor: 'relative-origin',
    precision: 'float32-origin-relative',
    origin: [CLOUD_ORIGIN[0], CLOUD_ORIGIN[1]]
  }
} satisfies GPUSpatialContext;

function createInputs(world: {width: number; height: number}) {
  // Use binary fractions so the triangle's edge and raster corner cases survive fitting.
  const cellSize = 2 ** Math.floor(Math.log2(Math.min(world.width, world.height) / 3.75));
  const extent = 3 * cellSize;
  const alignment = cellSize / 16;
  const left = Math.round((world.width - extent) / (2 * alignment)) * alignment;
  const bottom = Math.round((world.height - extent) / (2 * alignment)) * alignment;
  const positionRows = [
    [0.25, 0.75, 40],
    [2, 1, NaN],
    [2.5, 2.5, 15],
    [0, 3, 52],
    [1.5, 0.5, 22],
    [Infinity, 1.5, 11],
    [-0.25, 0.5, 27],
    [3, 0, 80],
    [0.75, 1.25, -Infinity],
    [2.25, 1.75, 51],
    [0.125, 0.125, -0],
    [1, NaN, 11]
  ].map(([horizontal, vertical, elevation]) => [
    left + horizontal * cellSize,
    bottom + vertical * cellSize,
    elevation
  ]);
  const sourcePositions = Float32Array.from(
    positionRows.flatMap(([horizontal, vertical]) =>
      Number.isFinite(horizontal) && Number.isFinite(vertical) ? [horizontal, vertical] : [NaN, NaN]
    )
  );
  const right = left + extent;
  const top = bottom + extent;
  return {
    positions: Float32Array.from(positionRows.flat()),
    sourcePositions,
    sourceCount: positionRows.length,
    pointIndex: createPointIndex(sourcePositions),
    selectedRow: -1,
    fixtureMask: Uint32Array.of(5, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1),
    raster: Float32Array.of(130, 131, 132, 140, 141, NaN, 150, 151, 152),
    polygon: Float32Array.of(left, bottom, right, bottom, left, top),
    outline: Float32Array.of(
      left,
      bottom,
      right,
      bottom,
      right,
      bottom,
      left,
      top,
      left,
      top,
      left,
      bottom
    ),
    panel: [
      left / world.width,
      bottom / world.height,
      right / world.width,
      top / world.height
    ] as const,
    grid: makeGPURasterMetadata({
      width: 3,
      height: 3,
      cellSize,
      origin: [CLOUD_ORIGIN[0] + left, CLOUD_ORIGIN[1] + top]
    })
  };
}

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic survey rows sample a 3 × 3 DEM. Outer rings mark points inside the closed crop, including its boundary.',
  createInputs: ({world}) => createInputs(world),
  build(builder, inputs) {
    const {sourceCount, grid} = inputs;
    const pointCount = builder.allocate('point-count', 'uint32', 1);
    const mask = builder.allocate('source-mask', 'uint32', sourceCount);
    const allRows = new Uint32Array(sourceCount).fill(1);
    const positions = builder.allocate('packed-xy', 'float32x2', sourceCount);
    const elevations = builder.allocate('local-z', 'float32', sourceCount);
    const sourceRows = builder.allocate('source-rows', 'uint32', sourceCount);
    const validity = builder.allocate('horizontal-validity', 'uint32', sourceCount);
    const split = new GPUPointCloudCoordinateViews({
      positions: builder.upload('packed-xyz', 'float32x3', inputs.positions).view,
      pointCount: pointCount.view,
      mask: mask.view,
      origin: CLOUD_ORIGIN,
      spatialContext: CLOUD_CONTEXT,
      output: {
        positions: positions.view,
        elevations: elevations.view,
        sourceRows: sourceRows.view,
        validity: validity.view,
        elevationValidity: builder.allocate('elevation-validity', 'uint32', sourceCount).view,
        status: {complete: builder.allocate('split-complete', 'uint32', 1).view}
      }
    });
    builder.graph.add(split);

    const crop = builder.allocate('crop-feature-rows', 'uint32', sourceCount);
    builder.graph.add(
      new GPUPointInPolygonJoin({
        points: {
          kind: 'points',
          positions: split.output.positions,
          sourceIds: split.output.sourceRows
        },
        polygons: {
          kind: 'polygons',
          positions: builder.upload('polygon', 'float32x2', inputs.polygon).view,
          featureOffsets: builder.upload('feature-offsets', 'uint32', Uint32Array.of(0, 1)).view,
          polygonOffsets: builder.upload('polygon-offsets', 'uint32', Uint32Array.of(0, 1)).view,
          ringOffsets: builder.upload('ring-offsets', 'uint32', Uint32Array.of(0, 3)).view
        },
        spatialContext: split.spatialContext,
        polygonsSpatialContext: split.spatialContext,
        boundaryRule: 'closed',
        candidateCapacity: sourceCount,
        spatialSort: false,
        querySort: false,
        edgeSlabs: false,
        output: {
          pointFeatureRows: crop.view,
          status: {overflow: builder.allocate('crop-overflow', 'uint32', 1).view}
        }
      })
    );

    const raster = builder.upload('dem', 'float32', inputs.raster);
    const sampled = builder.allocate('sampled-dem', 'float32', sourceCount);
    const [originX, originY] = split.origin;
    const samplingParameters = getGPURasterSamplingParameterValues(
      {method: 'nearest', localOrigin: [originX, originY]},
      grid
    );
    builder.graph.add(
      new GPURasterSampling({
        grid,
        values: raster.view,
        positions: split.output.positions,
        parameters: builder.upload('sampling-parameters', 'float32', samplingParameters).view,
        output: {values: sampled.view}
      })
    );
    return {
      outputs: {
        positions,
        elevations,
        sourceRows,
        validity,
        crop,
        raster,
        sampled,
        sourcePositions: builder.upload('source-context', 'float32x2', inputs.sourcePositions),
        outline: builder.upload('crop-outline', 'float32x4', inputs.outline)
      },
      update: values => {
        pointCount.write(Uint32Array.of(values.pointCount));
        mask.write(values.mask === 1 ? inputs.fixtureMask : allRows);
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a point',
    rest: ({inputs, toUnit}) => toUnit([inputs.sourcePositions[0], inputs.sourcePositions[1]]),
    resolve(pointer, {inputs, outputs, peek}) {
      const row = chooseSticky(inputs.pointIndex, pointer.x, pointer.y, inputs.selectedRow);
      inputs.selectedRow = row;
      const at: [number, number] = [
        inputs.sourcePositions[row * 2],
        inputs.sourcePositions[row * 2 + 1]
      ];
      const sourceRows = peek(outputs.sourceRows);
      const validity = peek(outputs.validity);
      const crop = peek(outputs.crop);
      const sampled = peek(outputs.sampled);
      const elevations = peek(outputs.elevations);
      let readout = `row ${row} · reading views`;
      if (sourceRows && validity && crop && sampled && elevations) {
        const dem = Number.isFinite(sampled[row]) ? `DEM ${sampled[row]} m` : 'no DEM';
        const elevation = Number.isFinite(elevations[row]) ? '' : ' · Z missing';
        const location = crop[row] === 0 ? 'inside' : 'outside';
        readout = validity[row]
          ? `row ${sourceRows[row]} · ${location} · ${dem}${elevation}`
          : `row ${sourceRows[row]} · masked or inactive`;
      }
      return {glyphs: [{shape: 'crosshair', at}], readout};
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.raster,
      columns: 3,
      rows: 3,
      panel: inputs.panel,
      range: [130, 152]
    },
    {layer: 'lines', context: true, segments: outputs.outline, radius: 1.5},
    {layer: 'dots', context: true, positions: outputs.sourcePositions, radius: 3},
    {layer: 'dots', positions: outputs.positions, values: outputs.crop, radius: 8},
    {layer: 'dots', positions: outputs.positions, color: [0.55, 0.62, 0.68, 1], radius: 5.5},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.sampled,
      range: [130, 152],
      radius: 4.5
    }
  ]
});
