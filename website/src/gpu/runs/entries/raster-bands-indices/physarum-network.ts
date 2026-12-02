// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPhysarumNetworkParameterValues,
  getGPUPhysarumNetworkUint32ParameterValues,
  GPU_PHYSARUM_NETWORK_MAXIMUM_STEP_COUNT,
  GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH,
  GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH,
  GPUPhysarumNetwork
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './physarum-network.parameters';
import {drawRaster, makeWorldGrid} from './support/bands';

const COLUMNS = 88;
const AGENT_COUNT = 2200;
const DEFAULT_TARGET = [0.78, 0.52] as const;

export default defineOperationRun({
  parameters,
  caption: 'Trail concentration as agents move around a wall and toward attractors.',
  createInputs({random, world}) {
    const raster = makeWorldGrid(world, COLUMNS);
    const {columns, rows, cellCount} = raster;
    const mask = Uint32Array.from({length: cellCount}, (_, cell) => {
      const column = cell % columns;
      const row = Math.floor(cell / columns);
      const wall = Math.abs(column - columns * 0.51) < 1.5;
      const opening = Math.abs(row / rows - 0.28) < 0.09 || Math.abs(row / rows - 0.74) < 0.09;
      return Number(!wall || opening);
    });
    const passableCells = Array.from(mask.keys()).filter(cell => mask[cell] !== 0);
    const bounds = [0, 0, world.width, world.height] as const;
    const cellIndex = createPointIndex(
      passableCells.flatMap(cell =>
        getRasterCellCenter(columns, rows, bounds, cell % columns, Math.floor(cell / columns))
      )
    );
    const defaultTargetIndex = cellIndex.nearest(
      DEFAULT_TARGET[0] * world.width,
      1 - DEFAULT_TARGET[1]
    );
    const initialPositions = new Float32Array(AGENT_COUNT * 2);
    const initialHeadings = new Float32Array(AGENT_COUNT);
    for (let agent = 0; agent < AGENT_COUNT; agent++) {
      const cell = passableCells[Math.floor(random() * passableCells.length)];
      initialPositions[2 * agent] = (cell % columns) + 0.5;
      initialPositions[2 * agent + 1] = Math.floor(cell / columns) + 0.5;
      initialHeadings[agent] = random() * 2 * Math.PI;
    }
    return {
      ...raster,
      target: {index: defaultTargetIndex},
      defaultTargetIndex,
      cellIndex,
      passableCells,
      mask,
      initialPositions,
      initialHeadings
    };
  },
  build(
    builder,
    {grid, columns, rows, cellCount, target, passableCells, mask, initialPositions, initialHeadings}
  ) {
    const positions = builder.upload('positions', 'float32x2', initialPositions);
    const headings = builder.upload('headings', 'float32', initialHeadings);
    const trail = builder.allocate('trail', 'float32', cellCount);
    const step = builder.allocate('time', 'uint32', 1);
    const attractor = builder.allocate('attractor', 'float32', cellCount);
    const domain = builder.upload('mask', 'uint32', mask);
    const controls = builder.allocate('settings', 'float32', GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH);
    const request = builder.allocate(
      'request',
      'uint32',
      GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH
    );
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUPhysarumNetwork({
        grid,
        maximumSteps: GPU_PHYSARUM_NETWORK_MAXIMUM_STEP_COUNT,
        parameters: controls.view,
        uint32Parameters: request.view,
        mask: domain.view,
        attractor: {
          id: 'attractor',
          format: 'float32',
          storage: {kind: 'buffer', values: attractor.view}
        },
        state: {
          positions: positions.view,
          headings: headings.view,
          step: step.view,
          trail: {id: 'trail', format: 'float32', storage: {kind: 'buffer', values: trail.view}}
        },
        output: {
          status: {
            iterationCount: scalar('iteration-count'),
            iterationLimitReached: scalar('iteration-limit'),
            invalidCount: scalar('invalid-agents'),
            converged: scalar('converged')
          }
        }
      })
    );
    const initialTrail = new Float32Array(cellCount);
    const initialStep = Uint32Array.of(0);
    const bias = new Float32Array(cellCount);
    return {
      outputs: {attractor, trail},
      update({stepCount, decay}) {
        const targetCell = passableCells[target.index];
        const sites = [
          {column: targetCell % columns, row: Math.floor(targetCell / columns)},
          {column: columns * 0.2, row: rows * 0.29},
          {column: columns * 0.25, row: rows * 0.73}
        ];
        for (let cell = 0; cell < cellCount; cell++) {
          const column = cell % columns;
          const row = Math.floor(cell / columns);
          bias[cell] = mask[cell]
            ? sites.reduce((sum, site) => {
                const squaredDistance = (column - site.column) ** 2 + (row - site.row) ** 2;
                return sum + 5 * Math.exp(-squaredDistance / 60);
              }, 0)
            : NaN;
        }
        attractor.write(bias);
        positions.write(initialPositions);
        headings.write(initialHeadings);
        trail.write(initialTrail);
        step.write(initialStep);
        controls.write(
          getGPUPhysarumNetworkParameterValues({decay, sensorDistance: 4, stepDistance: 0.85})
        );
        request.write(getGPUPhysarumNetworkUint32ParameterValues({stepCount, seed: 17}));
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the attractor',
    rest: DEFAULT_TARGET,
    resolve(
      pointer,
      {inputs: {columns, rows, target, defaultTargetIndex, cellIndex, passableCells}, world}
    ) {
      const atRest = pointer.unitX === DEFAULT_TARGET[0] && pointer.unitY === DEFAULT_TARGET[1];
      const index = atRest
        ? defaultTargetIndex
        : chooseSticky(cellIndex, pointer.x, pointer.y, target.index);
      const cell = passableCells[index];
      const column = cell % columns;
      const row = Math.floor(cell / columns);
      const rerun = index !== target.index;
      target.index = index;
      const bounds = [0, 0, world.width, world.height] as const;
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: getRasterCellCenter(columns, rows, bounds, column, row)}],
        readout: `Attractor cell ${column}, ${row}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.attractor, {context: true, range: [0, 5]}),
    drawRaster(inputs, outputs.trail, {range: [0, 12], smoothing: true})
  ]
});
