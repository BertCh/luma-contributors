// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatDepthCamera,
  GPUSplatRayGrid,
  GPUSplatRaycast,
  getGPUSplatDepthCameraParameterValues,
  getGPUSplatRayGridParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './splat-depth-camera.parameters';

const COLUMNS = 80;
const ROWS = 56;
const RAY_COUNT = COLUMNS * ROWS;
const GRID_DIMENSIONS = [20, 12, 12] as const;
const GRID_CELL_COUNT = GRID_DIMENSIONS.reduce((count, dimension) => count * dimension, 1);
const MAXIMUM_CELLS_PER_SPLAT = 32;

export default defineOperationRun({
  parameters,
  caption:
    'Two overlapping synthetic splat planes in metres. Left shows clean raycast range. Right shows measured axial depth after clipping and seeded range noise.',
  createInputs({seed}) {
    // Tile the headless fixture's flat, thin Gaussians to make two distinct silhouettes.
    const positions: number[] = [];
    const scales: number[] = [];
    const rotations: number[] = [];
    for (const [centerX, centerY, height, radiusX, radiusY] of [
      [2.5, 0, 4, 4.4, 3.35],
      [0.5, 0.35, 8, 2.55, 1.7]
    ] as const) {
      for (let north = -radiusY; north <= radiusY; north += 0.5) {
        for (let east = -radiusX; east <= radiusX; east += 0.5) {
          if ((east / radiusX) ** 2 + (north / radiusY) ** 2 > 1) continue;
          positions.push(centerX + east, centerY + north, height);
          scales.push(0.42, 0.42, 0.05);
          rotations.push(1, 0, 0, 0);
        }
      }
    }
    const origins = new Float32Array(RAY_COUNT * 3);
    const directions = new Float32Array(RAY_COUNT * 3);
    for (let row = 0; row < ROWS; row++) {
      for (let column = 0; column < COLUMNS; column++) {
        const offset = (row * COLUMNS + column) * 3;
        origins.set(
          [12 * ((column + 0.5) / COLUMNS - 0.5), 9 * (0.5 - (row + 0.5) / ROWS), 12],
          offset
        );
        directions.set([0.375, 0, -1], offset);
      }
    }
    return {
      seed,
      origins,
      directions,
      positions: Float32Array.from(positions),
      scales: Float32Array.from(scales),
      rotations: Float32Array.from(rotations),
      opacities: new Float32Array(positions.length / 3).fill(0.9)
    };
  },
  build(builder, inputs) {
    const scene = {
      positions: builder.upload('splat-positions', 'float32x3', inputs.positions).view,
      scales: builder.upload('splat-scales', 'float32x3', inputs.scales).view,
      rotations: builder.upload('splat-rotations', 'float32x4', inputs.rotations).view,
      opacities: builder.upload('splat-opacities', 'float32', inputs.opacities).view
    };
    const gridSettings = builder.upload(
      'grid-settings',
      'float32',
      getGPUSplatRayGridParameterValues({origin: [-9, -6, -1], cellSize: 1, supportSigma: 3})
    );
    const gridStatus = allocateSplatStatus(builder, 'grid', [
      'count',
      'requiredCount',
      'overflow',
      'candidateOverflow'
    ]);
    const grid = new GPUSplatRayGrid({
      scene,
      dimensions: GRID_DIMENSIONS,
      parameters: gridSettings.view,
      maximumRowCells: MAXIMUM_CELLS_PER_SPLAT,
      output: {
        cellOffsets: builder.allocate('cell-offsets', 'uint32', GRID_CELL_COUNT + 1).view,
        sceneRows: builder.allocate(
          'scene-rows',
          'uint32',
          inputs.opacities.length * MAXIMUM_CELLS_PER_SPLAT
        ).view,
        status: gridStatus.views
      }
    });
    builder.graph.add(grid);
    const origins = builder.upload('ray-origins', 'float32x3', inputs.origins);
    const directions = builder.upload('ray-directions', 'float32x3', inputs.directions);
    const hitDistances = builder.allocate('clean-range', 'float32', RAY_COUNT);
    const raycast = {
      hitDistances: hitDistances.view,
      hitNormals: builder.allocate('hit-normals', 'float32x3', RAY_COUNT).view,
      rowStatus: builder.allocate('ray-status', 'uint32', RAY_COUNT).view,
      status: allocateSplatStatus(builder, 'raycast', ['candidateOverflow']).views
    };
    builder.graph.add(
      new GPUSplatRaycast({
        scene,
        rayGrid: grid.port,
        origins: origins.view,
        directions: directions.view,
        hitMode: 'first-surface',
        tMax: 14,
        maximumRayCells: 32,
        maximumCellSplats: 128,
        maximumCellResponses: 64,
        output: raycast
      })
    );
    const cameraSettings = builder.upload(
      'camera-settings',
      'uint32',
      getGPUSplatDepthCameraParameterValues()
    );
    const measuredRange = builder.allocate('measured-range', 'float32', RAY_COUNT);
    const axialDepth = builder.allocate('axial-depth', 'float32', RAY_COUNT);
    const cameraForward = builder.upload('camera-forward', 'float32x3', Float32Array.of(0, 0, -1));
    builder.graph.add(
      new GPUSplatDepthCamera({
        directions: directions.view,
        raycast,
        parameters: cameraSettings.view,
        cameraForward: cameraForward.view,
        output: {
          range: measuredRange.view,
          axialDepth: axialDepth.view,
          incidenceAngle: builder.allocate('incidence-angle', 'float32', RAY_COUNT).view,
          validity: builder.allocate('measurement-validity', 'uint32', RAY_COUNT).view,
          status: allocateSplatStatus(builder, 'camera', ['candidateOverflow', 'complete']).views
        }
      })
    );
    return {
      outputs: {hitDistances, axialDepth},
      update: ({maximumRange, rangeSigmaIntercept}) => {
        cameraSettings.write(
          getGPUSplatDepthCameraParameterValues({
            seed: inputs.seed,
            maximumRange,
            rangeSigmaIntercept
          })
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'tune the sensor',
    x: 'maximumRange',
    y: 'rangeSigmaIntercept',
    decorate: ({maximumRange, rangeSigmaIntercept}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y], size: 5}],
      readout: `${maximumRange.toFixed(1)} m max · σ ${rangeSigmaIntercept.toFixed(2)} m`
    })
  }),
  draw({outputs}) {
    const raster = {layer: 'raster', columns: COLUMNS, rows: ROWS, range: [3, 10]} as const;
    return [
      {...raster, values: outputs.hitDistances, panel: [0.025, 0.16, 0.49, 0.84], context: true},
      {...raster, values: outputs.axialDepth, panel: [0.51, 0.16, 0.975, 0.84]}
    ];
  }
});
