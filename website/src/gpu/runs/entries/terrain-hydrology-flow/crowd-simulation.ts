// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCrowdSimulationParameterValues,
  GPU_CROWD_SIMULATION_MAXIMUM_STEPS,
  GPU_CROWD_SIMULATION_PARAMETER_LENGTH,
  GPUCrowdSimulation,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {AGENT_COLORS, parameters} from './crowd-simulation.parameters';

const ROWS = 16;
const CELL_SIZE = 1 / ROWS;
const GAP_ROW = ROWS / 2;
const TIME_STEP = 1;
const FLOW_PAD = bindAxes(parameters, {
  kind: 'pad',
  hint: 'adjust walking flow',
  x: 'freeSpeed',
  y: 'jamDensity'
});

export default defineOperationRun({
  parameters,
  caption: 'Synthetic doorway. Halos show final en-route density, and dot color marks arrivals.',
  createInputs({world, random, pixelRows}) {
    // Expand the GPU fixtures' north-up cost gradient, blocked cells, and crowded starts.
    const columns = Math.max(11, Math.floor(world.width / CELL_SIZE));
    const originX = (world.width - columns * CELL_SIZE) / 2;
    const wallColumn = Math.floor(columns / 2);
    const goalColumn = wallColumn + 2;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: ROWS,
      cellSize: CELL_SIZE,
      origin: [originX, world.height]
    });
    const cellCount = columns * ROWS;
    const navigation = new Float32Array(cellCount);
    const passability = new Uint32Array(cellCount);
    const centers = new Float32Array(2 * cellCount);
    for (let cell = 0; cell < cellCount; cell++) {
      const column = cell % columns;
      const row = Math.floor(cell / columns);
      centers[2 * cell] = originX + (column + 0.5) * CELL_SIZE;
      centers[2 * cell + 1] = world.height - (row + 0.5) * CELL_SIZE;
      navigation[cell] = Math.abs(column - goalColumn) + 1.25 * Math.abs(row - GAP_ROW);
      passability[cell] = Number(column !== wallColumn || row === GAP_ROW);
    }
    const starts: number[] = [];
    const goals: number[] = [];
    const goalCell = GAP_ROW * columns + goalColumn;
    for (let row = GAP_ROW - 3; row <= GAP_ROW + 3; row++) {
      for (let column = wallColumn - 5; column < wallColumn; column++) {
        const cell = row * columns + column;
        const agentCount = row === GAP_ROW || column === wallColumn - 1 ? 2 : 1;
        for (let agent = 0; agent < agentCount; agent++) {
          starts.push(
            centers[2 * cell] + (random() - 0.5) * CELL_SIZE * 0.7,
            centers[2 * cell + 1] + (random() - 0.5) * CELL_SIZE * 0.7
          );
          goals.push(centers[2 * goalCell], centers[2 * goalCell + 1]);
        }
      }
    }
    const wallX = originX + (wallColumn + 0.5) * CELL_SIZE;
    const walls = Float32Array.of(
      wallX,
      world.height,
      wallX,
      world.height - GAP_ROW * CELL_SIZE,
      wallX,
      world.height - (GAP_ROW + 1) * CELL_SIZE,
      wallX,
      0
    );
    return {
      grid,
      navigation,
      passability,
      centers,
      densityRadius: pixelRows === undefined ? 8 : (0.45 * pixelRows) / ROWS,
      starts: Float32Array.from(starts),
      goals: Float32Array.from(goals),
      exit: centers.slice(2 * goalCell, 2 * goalCell + 2),
      walls
    };
  },
  build(builder, inputs) {
    const {grid} = inputs;
    const cellCount = grid.width * grid.height;
    const agentCount = inputs.starts.length / 2;
    const starts = builder.upload('starts', 'float32x2', inputs.starts);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_CROWD_SIMULATION_PARAMETER_LENGTH
    );
    const positions = builder.allocate('positions', 'float32x2', agentCount);
    const arrived = builder.allocate('arrived', 'uint32', agentCount);
    const arrivalCount = builder.allocate('arrival-count', 'uint32', 1);
    const density = builder.allocate('density', 'float32', cellCount);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUCrowdSimulation({
        grid,
        maximumSteps: GPU_CROWD_SIMULATION_MAXIMUM_STEPS,
        positions: starts.view,
        velocities: builder.allocate('initial-velocities', 'float32x2', agentCount).view,
        goals: builder.upload('goals', 'float32x2', inputs.goals).view,
        navigation: makeGPURasterBand(
          builder.upload('cost', 'float32', inputs.navigation).view,
          grid,
          {id: 'cost'}
        ),
        passability: makeGPURasterBand(
          builder.upload('open-cells', 'uint32', inputs.passability).view,
          grid,
          {id: 'open-cells'}
        ),
        parameters: settings.view,
        output: {
          positions: positions.view,
          velocities: builder.allocate('velocities', 'float32x2', agentCount).view,
          validity: builder.allocate('agent-validity', 'uint32', agentCount).view,
          arrived: arrived.view,
          arrivalCount: arrivalCount.view,
          density: {
            values: density.view,
            validity: builder.allocate('density-validity', 'uint32', cellCount).view
          },
          status: {
            stepCount: scalar('step-count'),
            invalidCount: scalar('invalid-count'),
            unresolvedCount: scalar('unresolved-count'),
            candidateOverflow: scalar('candidate-overflow'),
            complete: scalar('complete'),
            approximation: scalar('approximation')
          }
        }
      })
    );
    return {
      outputs: {
        starts,
        positions,
        arrived,
        arrivalCount,
        density,
        centers: builder.upload('cell-centers', 'float32x2', inputs.centers),
        exit: builder.upload('exit', 'float32x2', inputs.exit),
        walls: builder.upload('walls', 'float32x4', inputs.walls)
      },
      update: values =>
        settings.write(
          getGPUCrowdSimulationParameterValues(
            {timeStep: TIME_STEP, freeSpeed: values.freeSpeed, jamDensity: values.jamDensity},
            grid
          )
        )
    };
  },
  interaction: {
    ...FLOW_PAD,
    resolve(pointer, state) {
      const binding = FLOW_PAD.resolve(pointer, state);
      const arrivalCount = state.peek(state.outputs.arrivalCount)?.[0];
      return {
        ...binding,
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          arrivalCount === undefined
            ? binding.readout
            : `${arrivalCount}/${state.outputs.starts.length} arrived · ${binding.values?.freeSpeed} units/s`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {layer: 'lines', segments: outputs.walls, context: true, radius: 2.2},
    {layer: 'dots', positions: outputs.starts, context: true, radius: 1.5},
    {layer: 'dots', positions: outputs.exit, context: true, radius: 4.5},
    {
      layer: 'dots',
      positions: outputs.centers,
      values: outputs.density,
      ramp: 'sequential',
      range: [0, 3 / CELL_SIZE ** 2],
      fade: true,
      radius: inputs.densityRadius
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.arrived,
      ramp: 'categorical',
      categories: AGENT_COLORS,
      range: [0, 1],
      radius: 3.4
    }
  ]
});
