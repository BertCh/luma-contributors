// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldStateLengths
} from '@luma-contributors/analysis/dataframe-analysis';
import {
  getGPURasterFireSpreadParameterValues,
  GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH,
  GPURasterFireSpreadEnsemble,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-fire-spread-ensemble.parameters';

const COLUMNS = 27;
const ROWS = 17;
const CELL_COUNT = COLUMNS * ROWS;
const MOVABLE_IGNITION = [6, 5] as const;
const FIXED_IGNITION = [21, 11] as const;
const FOLD_CONFIGURATION = {
  cellCount: CELL_COUNT,
  maximumIterations: 3,
  binCount: 2,
  thresholdCount: 1
};

export default defineOperationRun({
  parameters,
  caption:
    'Colors show the fraction of complete worlds that reach each cell by the deadline. One world exceeds the seed capacity on this synthetic grid.',
  createInputs({world}) {
    const bounds = [0, 0, world.width, world.height] as const;
    const centers = new Float32Array(2 * CELL_COUNT);
    const barrierMask = new Uint32Array(CELL_COUNT);
    const headRate = Float32Array.from({length: CELL_COUNT}, (_, cell) => {
      const column = cell % COLUMNS;
      const row = Math.floor(cell / COLUMNS);
      const blocked = column === 13 && (row < 7 || row > 9);
      barrierMask[cell] = Number(blocked);
      centers.set(
        blocked ? [NaN, NaN] : getRasterCellCenter(COLUMNS, ROWS, bounds, column, row),
        2 * cell
      );
      return 0.75 + 0.55 * (column / COLUMNS) + 0.18 * Math.cos(row / 3 + column / 5);
    });
    return {
      headRate,
      barrierMask,
      centers,
      pointIndex: createPointIndex(centers),
      source: MOVABLE_IGNITION[1] * COLUMNS + MOVABLE_IGNITION[0]
    };
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: 10});
    const allocateWords = (id: string, length = CELL_COUNT) =>
      builder.allocate(id, 'uint32', length).buffer;
    const allocateScalars = (id: string, length = CELL_COUNT) =>
      builder.allocate(id, 'float32', length).buffer;
    const deadline = builder.allocate('arrival-deadline', 'float32', 1);
    const probability = builder.allocate('arrival-by-deadline', 'float32', CELL_COUNT);
    const validCount = builder.allocate('valid-count', 'uint32', CELL_COUNT);
    const barrierMask = builder.upload('firebreak', 'uint32', inputs.barrierMask);
    const headRate = builder.upload('head-rate', 'float32', inputs.headRate);
    const headRateValidity = builder.upload(
      'head-rate-validity',
      'uint32',
      new Uint32Array(CELL_COUNT).fill(1)
    );
    const seed = builder.upload('seed', 'uint32', Uint32Array.of(0));
    const movableMask = new Uint32Array(CELL_COUNT);
    const fixedMask = new Uint32Array(CELL_COUNT);
    fixedMask[FIXED_IGNITION[1] * COLUMNS + FIXED_IGNITION[0]] = 1;
    // The saturated world exceeds the seed capacity even after the firebreak excludes cells.
    const saturatedMask = new Uint32Array(CELL_COUNT).fill(1);
    const scenarios = [movableMask, fixedMask, saturatedMask].map((mask, index) => ({
      ignition: builder.upload(`world-${index}-ignition`, 'uint32', mask),
      settings: builder.allocate(
        `world-${index}-settings`,
        'float32',
        GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH
      ),
      output: {
        arrivalTime: allocateScalars(`world-${index}-arrival`),
        spreadDirection: allocateScalars(`world-${index}-direction`, 2 * CELL_COUNT),
        values: allocateScalars(`world-${index}-samples`),
        validity: allocateWords(`world-${index}-validity`),
        status: {
          iterationCount: allocateWords(`world-${index}-iterations`, 1),
          converged: allocateWords(`world-${index}-converged`, 1),
          iterationLimitReached: allocateWords(`world-${index}-iteration-limit`, 1),
          candidateOverflow: allocateWords(`world-${index}-overflow`, 1)
        }
      }
    }));
    const lengths = getGPUEnsembleFoldStateLengths(FOLD_CONFIGURATION);
    const foldParameters = builder.upload(
      'fold-settings',
      'uint32',
      getGPUEnsembleFoldParameterValues(FOLD_CONFIGURATION, {
        histogramRange: [0, 1],
        momentUnitExponent: 0,
        thresholds: [{name: 'arrival-by-deadline', value: 0.5}]
      })
    );
    const ensemble = new GPURasterFireSpreadEnsemble({
      device: builder.device,
      grid,
      stencil: 8,
      maximumIterations: 64,
      frontierCapacity: CELL_COUNT - 32,
      seed: seed.buffer,
      shared: {
        headRate: headRate.buffer,
        headRateValidity: headRateValidity.buffer,
        barrierMask: barrierMask.buffer,
        arrivalDeadline: deadline.buffer
      },
      worlds: scenarios.map(({ignition, settings, output}) => ({
        ignitionMask: ignition.buffer,
        parameters: settings.buffer,
        output
      })),
      fold: {
        binCount: FOLD_CONFIGURATION.binCount,
        thresholdCount: FOLD_CONFIGURATION.thresholdCount,
        parameters: foldParameters.buffer,
        state: {
          moments: allocateWords('fold-moments', lengths.moments),
          histogram: allocateWords('fold-histogram', lengths.histogram),
          exceedanceCounts: allocateWords('fold-exceedance', lengths.exceedanceCounts),
          control: allocateWords('fold-control', lengths.control),
          parameters: allocateWords('fold-state-settings', lengths.parameters)
        }
      },
      summary: {
        validCount: validCount.buffer,
        validity: allocateWords('summary-validity'),
        minimum: allocateScalars('minimum'),
        maximum: allocateScalars('maximum'),
        mean: allocateScalars('mean'),
        variance: allocateScalars('variance'),
        standardDeviation: allocateScalars('standard-deviation'),
        exceedanceProbability: probability.buffer,
        status: {
          iterationCount: allocateWords('fold-iterations', 1),
          iterationLimitReached: allocateWords('fold-iteration-limit', 1),
          complete: allocateWords('fold-complete', 1),
          approximation: allocateWords('fold-approximation', 1)
        }
      }
    });
    builder.graph.add(builder.own(ensemble));
    return {
      outputs: {headRate, probability, validCount},
      update({arrivalDeadline, headDirectionRadians}) {
        deadline.write(Float32Array.of(arrivalDeadline));
        movableMask.fill(0);
        movableMask[inputs.source] = 1;
        scenarios[0].ignition.write(movableMask);
        scenarios.forEach(({settings}, index) => {
          settings.write(
            getGPURasterFireSpreadParameterValues(
              {
                lengthToBreadth: 1.6 + 0.2 * index,
                headDirectionRadians: headDirectionRadians + 0.7 * index
              },
              grid
            )
          );
        });
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move one ignition',
    rest: [(MOVABLE_IGNITION[0] + 0.5) / COLUMNS, (MOVABLE_IGNITION[1] + 0.5) / ROWS],
    resolve(pointer, {inputs, outputs, peek}) {
      const source = chooseSticky(inputs.pointIndex, pointer.x, pointer.y, inputs.source);
      const rerun = source !== inputs.source;
      inputs.source = source;
      const probability = peek(outputs.probability)?.[source];
      const validCount = peek(outputs.validCount)?.[source];
      const position = (cell: number): [number, number] => [
        inputs.centers[2 * cell],
        inputs.centers[2 * cell + 1]
      ];
      return {
        rerun,
        glyphs: [
          {shape: 'crosshair', at: position(source)},
          {shape: 'dot', at: position(FIXED_IGNITION[1] * COLUMNS + FIXED_IGNITION[0])}
        ],
        readout:
          probability !== undefined && Number.isFinite(probability) && validCount
            ? `${Math.round(100 * probability)}% of ${validCount} valid worlds`
            : 'Arrival by deadline —'
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.headRate,
      columns: COLUMNS,
      rows: ROWS,
      range: [0.5, 1.5]
    },
    {
      layer: 'raster',
      values: outputs.probability,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1],
      bands: 3
    }
  ]
});
