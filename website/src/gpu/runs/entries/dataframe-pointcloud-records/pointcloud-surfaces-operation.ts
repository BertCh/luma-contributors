// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointCloudGridParameterValues,
  getGPUPointCloudSurfacesParameterValues,
  GPU_POINT_CLOUD_COVERAGE_ANY_POINT,
  GPU_POINT_CLOUD_COVERAGE_GROUND,
  GPUPointCloudSurfacesOperation
} from '@luma-contributors/analysis/pointcloud-analysis';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/gpu-core';
import {GPUVector} from '@luma.gl/graph/gpu-data';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './pointcloud-surfaces-operation.parameters';

const GRID = {width: 3, height: 2, origin: [10, -2], cellSize: 2} as const;
const CELL_COUNT = GRID.width * GRID.height;

function toVector({id, buffer, format, length}: RunBuffer): GPUVector {
  return new GPUVector({type: 'buffer', name: id, buffer, format, length, ownsBuffer: false});
}

export default defineOperationRun({
  parameters,
  caption: 'Canopy heights from a synthetic classified cloud. Probe a cell for its coverage.',
  createInputs: () => ({
    // The small-cloud fixture includes competing ground classes, a zero and negative elevations.
    positions: Float32Array.from(
      [
        [10.25, 0.5, 4],
        [11, 1, 1],
        [10.5, 0.25, 10],
        [10.5, 0.25, 3],
        [12, 0, -4],
        [13, 1.5, -7],
        [11, -1, 0],
        [10, -2, 2],
        [13, -0.5, -3],
        [13.5, -0.25, -1]
      ].flat()
    ),
    classifications: Uint32Array.of(2, 2, 5, 5, 5, 5, 2, 5, 2, 5)
  }),
  build(builder, inputs) {
    const graph = new GPUGraph();
    const positions = builder.upload('cloud', 'float32x3', inputs.positions);
    const classifications = builder.upload('classes', 'uint32', inputs.classifications);
    const groundClassParameters = builder.allocate('class-setting', 'uint32', 1);
    const gridParameters = builder.allocate('grid-setting', 'float32', 4);
    const inputVectors = Object.fromEntries(
      [positions, classifications, groundClassParameters, gridParameters].map(buffer => {
        graph.addInput(buffer.id, gpuGraph.vector(buffer.format, {length: buffer.length}));
        return [buffer.id, toVector(buffer)];
      })
    );
    const terrain = builder.allocate('terrain', 'float32', CELL_COUNT);
    const surface = builder.allocate('surface', 'float32', CELL_COUNT);
    const canopy = builder.allocate('canopy', 'float32', CELL_COUNT);
    const coverage = builder.allocate('coverage', 'uint32', CELL_COUNT);
    const outputTargets = Object.fromEntries(
      [terrain, surface, canopy, coverage].map(buffer => [buffer.id, toVector(buffer)])
    );
    const operation = new GPUPointCloudSurfacesOperation({
      positions: positions.id,
      classifications: classifications.id,
      parameters: groundClassParameters.id,
      gridParameters: gridParameters.id,
      grid: GRID,
      output: {terrain: terrain.id, surface: surface.id, canopy: canopy.id, coverage: coverage.id}
    });
    graph.add(operation);
    const compiled = graph.compile(builder.device, {outputs: Object.keys(outputTargets)});
    builder.own({
      destroy() {
        compiled.destroy();
        operation.destroy();
      }
    });
    const runSurfaces = async (groundClass: number, cellSize: number) => {
      groundClassParameters.write(getGPUPointCloudSurfacesParameterValues({groundClass}));
      gridParameters.write(getGPUPointCloudGridParameterValues({...GRID, cellSize}));
      await compiled.run({inputs: inputVectors, outputTargets});
    };
    return {
      outputs: {canopy, coverage, runSurfaces},
      update() {
        // Keep the build and let afterRun submit with the values for that execution.
      }
    };
  },
  // The named operation executes on its own GPUGraph and writes into the run's render buffers.
  async afterRun({outputs, values, read}) {
    await outputs.runSurfaces(values.groundClass === 0 ? 2 : 5, values.cellSize);
    const [canopy, coverage] = await Promise.all([read(outputs.canopy), read(outputs.coverage)]);
    return {
      canopy: new Float32Array(canopy.buffer, canopy.byteOffset, CELL_COUNT),
      coverage: new Uint32Array(coverage.buffer, coverage.byteOffset, CELL_COUNT)
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe canopy coverage',
    rest: [1 / 6, 1 / 4],
    resolveAfterRun: true,
    resolve(pointer, {extra, world}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const cell = getRasterCell(GRID.width, GRID.height, bounds, pointer.x, pointer.y);
      const flags = extra?.coverage[cell.index];
      let readout = 'Canopy height …';
      if (flags !== undefined && extra) {
        if (!(flags & GPU_POINT_CLOUD_COVERAGE_ANY_POINT)) readout = 'No returns';
        else if (!(flags & GPU_POINT_CLOUD_COVERAGE_GROUND)) readout = 'No ground return';
        else readout = `Canopy ${extra.canopy[cell.index].toFixed(1)} m`;
      }
      return {
        glyphs: [
          {
            shape: 'crosshair',
            at: getRasterCellCenter(GRID.width, GRID.height, bounds, cell.column, cell.row)
          }
        ],
        focus: cell.index,
        readout
      };
    }
  },
  draw: ({outputs, interaction, extraIsCurrent, theme}) =>
    extraIsCurrent
      ? [
          {
            layer: 'raster',
            values: outputs.canopy,
            columns: GRID.width,
            rows: GRID.height,
            range: [0, 13]
          },
          {
            layer: 'raster',
            values: outputs.canopy,
            columns: GRID.width,
            rows: GRID.height,
            highlight: {
              id: typeof interaction.focus === 'number' ? interaction.focus : undefined,
              color: [...theme.ink, 0.18]
            }
          }
        ]
      : []
});
