// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUTerrainRockfallEnsemble} from '@luma-contributors/analysis/gpu-terrain';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {importBufferView} from '../../../demos/kit';
import {defineOperationRun, type RunBuffer, type RunFormat} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './terrain-rockfall-ensemble.parameters';

const COLUMNS = 26;
const ROWS = 20;
const CELL_COUNT = COLUMNS * ROWS;
const CELL_SIZE = 0.5;
const REALIZATION_COUNT = 24;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic slope. Color shows the fraction of released spheres that reached each cell.',
  createInputs({seed, world}) {
    // Like the GPU fixture, use a north-up metric affine and horizontal seeded launches.
    const grid: GPURasterMetadata = {
      width: COLUMNS,
      height: ROWS,
      affine: [CELL_SIZE, 0, 0, 0, -CELL_SIZE, ROWS * CELL_SIZE],
      pixelInterpretation: 'area'
    };
    const elevation = Float32Array.from({length: CELL_COUNT}, (_, cell) => {
      const column = cell % COLUMNS;
      const row = Math.floor(cell / COLUMNS);
      const across = (column - (COLUMNS - 1) / 2) * CELL_SIZE;
      const along = row * CELL_SIZE;
      const channel = across - 1.2 * Math.sin(along * 0.4);
      return 4 - 0.39 * along + 0.075 * channel ** 2;
    });
    const bounds = [0, 0, world.width, world.height] as const;
    const cells = Array.from({length: 7}, (_, index) => 4 * COLUMNS + 9 + index);
    const releasePositions = Float32Array.from(
      cells.flatMap(cell =>
        getRasterCellCenter(COLUMNS, ROWS, bounds, cell % COLUMNS, Math.floor(cell / COLUMNS))
      )
    );
    return {grid, elevation, seed: seed >>> 0, bounds, releasePositions, cells};
  },
  build(builder, inputs) {
    const probe: {reach?: Float32Array; energy?: Float32Array} = {};
    return {
      outputs: {
        terrain: builder.upload('terrain', 'float32', inputs.elevation),
        releases: builder.upload('release-cells', 'float32x2', inputs.releasePositions),
        probe
      }
    };
  },
  async afterRun({device, inputs, outputs, values, upload, allocate}) {
    // Preparing the native solver reads the populated DEM before its graph can be compiled.
    const graph = new GPUCommandGraph<void>(device, {id: 'terrain-rockfall-demo'});
    const view = <Format extends RunFormat>(buffer: RunBuffer<Format>) =>
      importBufferView(graph, buffer.id, buffer.buffer, buffer.format, buffer.length);
    const scalar = (id: string) => view(allocate(id, 'uint32', 1));
    const rasterWord = (id: string) => view(allocate(id, 'uint32', CELL_COUNT));
    const reach = allocate('reach-probability', 'float32', CELL_COUNT);
    const energy = allocate('maximum-kinetic-energy', 'float32', CELL_COUNT);
    const ensemble = await GPUTerrainRockfallEnsemble.create(graph, {
      grid: inputs.grid,
      elevation: {
        id: 'elevation',
        format: 'float32',
        storage: {kind: 'buffer', values: view(upload('elevation', 'float32', inputs.elevation))}
      },
      releaseZones: [{cells: inputs.cells, realizationCount: REALIZATION_COUNT}],
      settings: {
        radius: 0.1,
        mass: 2,
        releaseHeight: 0.25,
        initialVelocity: [0, -3.5, 0],
        velocityJitter: values.velocityJitter,
        seed: inputs.seed,
        timeStep: 0.04
      },
      maximumIterations: values.maximumIterations,
      output: {
        reachProbability: view(reach),
        maximumKineticEnergy: view(energy),
        passageCounts: rasterWord('passage-counts'),
        stoppingCounts: rasterWord('stopping-counts'),
        validity: rasterWord('validity'),
        status: {
          complete: scalar('complete'),
          converged: scalar('converged'),
          iterationCount: scalar('iteration-count'),
          iterationLimitReached: scalar('iteration-limit-reached'),
          unresolvedCount: scalar('unresolved-count'),
          invalidCount: scalar('invalid-count'),
          approximation: scalar('approximation')
        }
      }
    });
    try {
      graph.add(ensemble);
      const compiled = await graph.compileAsync();
      try {
        const encoder = device.createCommandEncoder({id: 'terrain-rockfall-demo'});
        try {
          compiled.encode(encoder, {parameters: undefined});
          device.submit(encoder.finish());
        } finally {
          encoder.destroy();
        }
        const readFloat = async (buffer: RunBuffer<'float32'>) => {
          const bytes = await buffer.buffer.readAsync();
          return new Float32Array(bytes.buffer, bytes.byteOffset, buffer.length);
        };
        const [reachValues, energyValues] = await Promise.all([
          readFloat(reach),
          readFloat(energy)
        ]);
        outputs.probe.reach = reachValues;
        outputs.probe.energy = energyValues;
      } finally {
        compiled.destroy();
      }
    } finally {
      ensemble.destroy();
    }
    return {reach};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe rockfall reach',
    rest: [0.5, 0.38],
    resolve(pointer, {inputs, outputs}) {
      const {column, row, index} = getRasterCell(
        COLUMNS,
        ROWS,
        inputs.bounds,
        pointer.x,
        pointer.y
      );
      const center = getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, column, row);
      const reach = outputs.probe.reach?.[index];
      const energy = outputs.probe.energy?.[index];
      return {
        glyphs: [{shape: 'crosshair', at: center}],
        readout:
          reach !== undefined && energy !== undefined
            ? `${Math.round(100 * reach)}% reached · ${energy.toFixed(1)} J peak`
            : `${inputs.elevation[index].toFixed(1)} m DEM`
      };
    }
  },
  draw: ({outputs, extra}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.terrain,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'grey',
      range: [0, 6],
      hillshade: 0.6,
      smoothing: true
    },
    {layer: 'dots', context: true, positions: outputs.releases, radius: 2.5},
    ...(extra
      ? [
          {
            layer: 'raster' as const,
            values: extra.reach,
            columns: COLUMNS,
            rows: ROWS,
            range: [0, 0.35] as const,
            fade: true
          }
        ]
      : [])
  ]
});
