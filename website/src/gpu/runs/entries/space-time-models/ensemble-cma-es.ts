// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode, GPUEnsembleCMAES} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {formatNumber} from '../../interaction';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './ensemble-cma-es.parameters';

const COLUMNS = 72;
const ROWS = 60;
const POPULATION_SIZE = 20;
const MINIMUM_HORIZONTAL = -2.2;
const HORIZONTAL_SPAN = 4.3;
const MINIMUM_VERTICAL = -0.8;
const VERTICAL_SPAN = 3.4;
const INITIAL_PARAMETERS = [-1.2, 1] as const;

// The objective from the headless CMA-ES spec, also used for the background grid.
const ROSENBROCK_WGSL = /* wgsl */ `
  fn rosenbrock(horizontal: f32, vertical: f32) -> f32 {
    let intercept = 1.0 - horizontal;
    let residual = vertical - horizontal * horizontal;
    return intercept * intercept + 100.0 * residual * residual;
  }`;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic Rosenbrock loss. The line connects the start to the best evaluated point.',
  createInputs: ({seed, world}) => ({
    seed,
    project: (horizontal: number, vertical: number): [number, number] => [
      ((horizontal - MINIMUM_HORIZONTAL) / HORIZONTAL_SPAN) * world.width,
      (vertical - MINIMUM_VERTICAL) / VERTICAL_SPAN
    ]
  }),
  build(builder, inputs) {
    const landscape = builder.allocate('rosenbrock-landscape', 'float32', COLUMNS * ROWS);
    const start = builder.upload(
      'starting-point',
      'float32x2',
      Float32Array.of(...inputs.project(...INITIAL_PARAMETERS))
    );
    builder.graph.add(
      createWGSLKernelNode(builder.graph, {
        id: 'rosenbrock-landscape',
        operation: 'rosenbrock-landscape',
        invocationCount: COLUMNS * ROWS,
        bindings: [{name: 'landscape', view: landscape.view, type: 'f32', access: 'read_write'}],
        declarations: ROSENBROCK_WGSL,
        body: /* wgsl */ `
          let horizontal = ${MINIMUM_HORIZONTAL} + ${HORIZONTAL_SPAN} * (f32(index % ${COLUMNS}u) + 0.5) / f32(${COLUMNS}u);
          let vertical = ${MINIMUM_VERTICAL} + ${VERTICAL_SPAN} * (1.0 - (f32(index / ${COLUMNS}u) + 0.5) / f32(${ROWS}u));
          landscape[landscapeOffset + index] = log(1.0 + rosenbrock(horizontal, vertical));`
      })
    );
    return {outputs: {landscape, start}};
  },
  async afterRun({device, inputs, values, allocate, upload}) {
    const output = {parameters: new Float32Array(2), score: new Float32Array(1)};
    const optimizer = new GPUEnsembleCMAES({
      device,
      batch: {
        parameters: allocate('population', 'float32', 2 * POPULATION_SIZE).buffer,
        seed: allocate('common-seed', 'uint32', 1).buffer,
        scores: allocate('population-scores', 'float32', POPULATION_SIZE).buffer
      },
      initialParameters: INITIAL_PARAMETERS,
      initialStepSize: values.initialStepSize,
      populationSize: POPULATION_SIZE,
      maximumIterations: values.maximumIterations,
      seed: inputs.seed >>> 0,
      strategy: values.strategy === 0 ? 'cma-es' : 'particle-swarm',
      maximumModelCommandNodes: 1,
      output,
      addModelNodes: ({graph, parameters: candidates, scores, populationSize}) => [
        createWGSLKernelNode(graph, {
          id: 'rosenbrock-loss',
          operation: 'rosenbrock-loss',
          invocationCount: populationSize,
          bindings: [
            {name: 'candidates', view: candidates, type: 'f32', access: 'read'},
            {name: 'scores', view: scores, type: 'f32', access: 'read_write'}
          ],
          declarations: ROSENBROCK_WGSL,
          body: /* wgsl */ `
            let base = candidatesOffset + index * 2u;
            scores[scoresOffset + index] = rosenbrock(candidates[base], candidates[base + 1u]);`
        })
      ]
    });
    try {
      const {validity} = await optimizer.run();
      if (!validity) return null;
      const best = inputs.project(output.parameters[0], output.parameters[1]);
      return {
        best: upload('best-point', 'float32x2', Float32Array.of(...best)),
        displacement: upload(
          'start-to-best',
          'float32x4',
          Float32Array.of(...inputs.project(...INITIAL_PARAMETERS), ...best)
        )
      };
    } finally {
      optimizer.destroy();
    }
  },
  draw: ({outputs, extra}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.landscape,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 8],
      smoothing: true
    },
    {layer: 'dots', context: true, positions: outputs.start, radius: 5},
    ...(extra
      ? [
          {layer: 'lines' as const, segments: extra.displacement, radius: 11, alpha: 0.38},
          {layer: 'lines' as const, segments: extra.displacement, radius: 1.6},
          {layer: 'dots' as const, positions: extra.best, radius: 12}
        ]
      : [])
  ],
  interaction: {
    kind: 'probe',
    hint: 'probe the loss',
    rest: [0.5, 0.52],
    resolve({x, y}, {outputs, world, peek}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row, index} = getRasterCell(COLUMNS, ROWS, bounds, x, y);
      const center = getRasterCellCenter(COLUMNS, ROWS, bounds, column, row);
      const landscape = peek(outputs.landscape);
      return {
        glyphs: [{shape: 'crosshair', at: center}],
        spotlight: {at: center, radius: 0.24 * Math.min(world.width, world.height)},
        readout: landscape
          ? `loss ${formatNumber(Math.expm1(landscape[index]), 2)}`
          : 'Reading loss…'
      };
    }
  }
});
