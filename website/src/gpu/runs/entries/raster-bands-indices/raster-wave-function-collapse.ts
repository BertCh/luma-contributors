// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUWaveFunctionCollapseParameterValues,
  GPUWaveFunctionCollapse,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './raster-wave-function-collapse.parameters';
import {drawRaster} from './support/bands';
import {getCellBox, getCellCenter} from './support/gestures';

const TILE_COUNT = 4;
const FULL_DOMAIN = (1 << TILE_COUNT) - 1;
// Extend the GPU spec's alternating tiles with a second color pair. A row keeps
// one pair, while the next row can choose either pair with the opposite parity.
const EAST = [2, 1, 8, 4];
const SOUTH = [10, 5, 10, 5];

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  caption: 'Pin a tile to constrain a synthetic checkerboard. Unresolved cells stay muted.',
  createInputs({world}) {
    const columns = 9;
    const rows = 7;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    });
    const centers = Array.from({length: columns * rows}, (_, cell) =>
      getCellCenter({columns, rows}, world, cell % columns, Math.floor(cell / columns))
    );
    return {
      columns,
      rows,
      grid,
      centers: createPointIndex(Float32Array.from(centers.flat())),
      pin: Math.floor(centers.length / 2)
    };
  },
  build(builder, inputs, values) {
    const domains = new Uint32Array(inputs.columns * inputs.rows);
    const initialDomains = builder.allocate('initial-domains', 'uint32', domains.length);
    const rules = builder.allocate('rules', 'uint32', 1 + 2 * TILE_COUNT);
    const tileIds = builder.allocate('tile-ids', 'uint32', domains.length);
    const complete = builder.allocate('complete', 'uint32', 1);
    const iterationCount = builder.allocate('iteration-count', 'uint32', 1);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUWaveFunctionCollapse({
        grid: inputs.grid,
        tileCount: TILE_COUNT,
        initialDomains: initialDomains.view,
        parameters: rules.view,
        maximumIterations: values.maximumIterations,
        output: {
          tileIds: tileIds.view,
          status: {
            complete: complete.view,
            converged: scalar('converged'),
            contradiction: scalar('contradiction'),
            iterationCount: iterationCount.view,
            iterationLimitReached: scalar('iteration-limit-reached'),
            restartCount: scalar('restart-count')
          }
        }
      })
    );
    return {
      outputs: {tileIds, complete, iterationCount},
      update(current) {
        domains.fill(FULL_DOMAIN);
        domains[inputs.pin] = 1;
        initialDomains.write(domains);
        rules.write(
          getGPUWaveFunctionCollapseParameterValues({
            tileCount: TILE_COUNT,
            seed: current.seed,
            east: EAST,
            south: SOUTH
          })
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'pin tile 0',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const pin = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.pin);
      const rerun = pin !== inputs.pin;
      inputs.pin = pin;
      const column = pin % inputs.columns;
      const row = Math.floor(pin / inputs.columns);
      const sweeps = peek(outputs.iterationCount)?.[0];
      const complete = peek(outputs.complete)?.[0];
      const result =
        rerun || sweeps === undefined ? '' : ` · ${sweeps} sweeps${complete ? '' : ' (partial)'}`;
      return {
        rerun,
        glyphs: [getCellBox(inputs, world, column, row)],
        readout: `Tile 0 at ${column + 1}, ${row + 1}${result}`
      };
    }
  },
  draw: ({inputs, outputs}) => [drawRaster(inputs, outputs.tileIds, {range: [0, TILE_COUNT - 1]})]
});
