// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUMultilevelMonteCarloParameterValues} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUTerrainRunoffForcingParameterValues,
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  GPUTerrainRunoffMultilevelMonteCarlo,
  type GPUTerrainRunoffScenarioLevel
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {bindAxes, formatNumber} from '../../interaction';
import {createChartAxes, createLegend, getChartRectangle} from '../../text';
import {parameters} from './terrain-runoff-multilevel-monte-carlo.parameters';

const SCENARIO_OFFSET = 7;
const PILOT_COUNT = 2;
const PRODUCTION_CAPACITY = 4;
const PLOT = [0.14, 0.26, 0.92, 0.79] as const;
const VOLUME_RANGE = [0, 0.35] as const;

/** The dry, flat headless basin, including the masked fine cell in the paired fixture. */
export function buildRunoffBasin(
  builder: RunBuilder,
  name: string,
  fine: boolean,
  stepCounts: readonly number[]
): GPUTerrainRunoffScenarioLevel {
  const width = fine ? 2 : 1;
  const cellCount = width * width;
  const timeStep = fine ? 0.125 : 0.25;
  const grid = makeGPURasterMetadata({width, height: width, cellSize: fine ? 1 : 2});
  const bed = builder.allocate(`${name}-bed`, 'float32', cellCount);
  const validity = fine
    ? builder.upload(`${name}-mask`, 'uint32', Uint32Array.of(1, 1, 1, 0)).view
    : undefined;
  return {
    grid,
    elevation: makeGPURasterBand(bed.view, grid, {id: `${name}-bed`, validity}),
    timeStep,
    parameterTemplate: builder.upload(
      `${name}-template`,
      'float32',
      getGPUTerrainSurfaceRunoffParameterValues({timeStep, infiltrationRate: 0.125}, grid)
    ).view,
    parameters: builder.allocate(
      `${name}-parameters`,
      'float32',
      GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
    ).view,
    observations: stepCounts.map(stepCount => {
      const floats = (port: string, length = 1) =>
        builder.allocate(`${name}-${stepCount}-${port}`, 'float32', length).view;
      const words = (port: string, length = 1) =>
        builder.allocate(`${name}-${stepCount}-${port}`, 'uint32', length).view;
      return {
        stepCount,
        state: {
          depth: floats('depth', cellCount),
          depthRemainder: floats('depth-remainder', cellCount),
          maximumDepth: floats('maximum-depth', cellCount),
          faceDischarge: floats('face-discharge', getGPUTerrainSurfaceRunoffFaceCount(width, width))
        },
        output: {
          velocityMagnitude: floats('speed', cellCount),
          validity: words('cell-validity', cellCount),
          status: {
            complete: words('complete'),
            validity: words('validity'),
            approximation: words('approximation'),
            iterationCount: words('iteration-count'),
            cflExceeded: words('cfl-exceeded'),
            simulatedTime: floats('simulated-time'),
            lastTimeStep: floats('last-step'),
            massBalance: {
              initialStorage: floats('initial-storage'),
              rainIn: floats('rain'),
              infiltrationLoss: floats('infiltration'),
              outflow: floats('outflow'),
              stored: floats('stored'),
              residual: floats('residual')
            }
          }
        }
      };
    })
  };
}

export default defineOperationRun({
  parameters,
  caption: 'Paired production paths share rain. The fine basin masks one of four cells.',
  createInputs: () => ({seed: 789}),
  build(builder, {seed}) {
    const forcing = builder.allocate('forcing', 'float32', 2);
    const responses = builder.allocate('responses', 'float32', 8 * PRODUCTION_CAPACITY);
    const estimate = builder.allocate('estimate', 'float32', 1);
    const eagerForwardCost = builder.allocate('eager-forward-cost', 'float32', 1);
    const floats = (id: string, length = 1) => builder.allocate(id, 'float32', length).view;
    const words = (id: string, length = 1) => builder.allocate(id, 'uint32', length).view;
    builder.graph.add(
      new GPUTerrainRunoffMultilevelMonteCarlo({
        pilotSampleCount: PILOT_COUNT,
        maximumSampleCount: PRODUCTION_CAPACITY,
        parameters: builder.upload(
          'estimator-parameters',
          'uint32',
          getGPUMultilevelMonteCarloParameterValues({
            seed,
            scenarioOffset: SCENARIO_OFFSET,
            costs: [1, 3],
            targetMSE: 1
          })
        ).view,
        coarse: buildRunoffBasin(builder, 'coarse', false, [1]),
        fine: buildRunoffBasin(builder, 'fine', true, [2]),
        forcing: forcing.view,
        output: {
          responses: responses.view,
          estimate: estimate.view,
          eagerForwardCost: eagerForwardCost.view,
          mean: floats('mean', 2),
          variance: floats('variance', 2),
          pilotVariance: floats('pilot-variance', 2),
          sampleCount: words('sample-count', 2),
          estimatedMSE: floats('estimated-mse'),
          estimatedCost: floats('estimated-cost'),
          controlCoefficient: floats('control-coefficient'),
          validity: words('validity'),
          status: {approximation: words('approximation'), invalidCount: words('invalid-count')}
        }
      })
    );
    return {
      outputs: {responses, estimate, eagerForwardCost},
      update: ({rainfallRate, rainfallRateRange}) =>
        forcing.write(getGPUTerrainRunoffForcingParameterValues({rainfallRate, rainfallRateRange}))
    };
  },
  async afterRun({outputs, read, upload}) {
    // Term 1, production phase 1. The two contiguous level rows hold the paired paths.
    const coarseStart = ((SCENARIO_OFFSET + 3) & 3) * 2 * PRODUCTION_CAPACITY;
    const bytesPerValue = Float32Array.BYTES_PER_ELEMENT;
    const pairLength = 2 * PRODUCTION_CAPACITY;
    const bytes = await read(
      outputs.responses,
      coarseStart * bytesPerValue,
      pairLength * bytesPerValue
    );
    const pair = new Float32Array(bytes.buffer, bytes.byteOffset, pairLength);
    return {
      coarse: upload('coarse-paths', 'float32', pair.subarray(0, PRODUCTION_CAPACITY)),
      fine: upload('fine-paths', 'float32', pair.subarray(PRODUCTION_CAPACITY))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'vary paired rainfall',
    x: 'rainfallRate',
    y: 'rainfallRateRange',
    decorate(_values, pointer, {outputs, peek}) {
      const estimate = peek(outputs.estimate)?.[0];
      const cost = peek(outputs.eagerForwardCost)?.[0];
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          estimate === undefined || cost === undefined
            ? 'Reading paired paths…'
            : `Mean ${formatNumber(estimate, 3)} m³ · cost ${formatNumber(cost, 0)}`
      };
    }
  }),
  draw: ({extra, world, theme}) => {
    const {grid, ...axes} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {
        range: [0.5, PRODUCTION_CAPACITY + 0.5],
        ticks: [1, 2, 3, 4],
        title: 'Eager production path'
      },
      y: {range: VOLUME_RANGE, ticks: [0, 0.1, 0.2, 0.3], title: 'Storage (m³)'}
    });
    return [
      {layer: 'text', context: true, ...grid},
      ...(extra
        ? [
            {
              layer: 'chart' as const,
              kind: 'line' as const,
              values: extra.coarse,
              rectangle: PLOT,
              range: VOLUME_RANGE,
              color: [...theme.categories[0], 1] as const
            },
            {
              layer: 'chart' as const,
              kind: 'line' as const,
              values: extra.fine,
              rectangle: PLOT,
              range: VOLUME_RANGE,
              color: [...theme.categories[1], 1] as const
            }
          ]
        : []),
      {layer: 'text', context: true, ...axes},
      {
        layer: 'text',
        ...createLegend({
          entries: [
            {label: 'Coarse', swatch: 0},
            {label: 'Fine', swatch: 1}
          ]
        })
      }
    ];
  }
});
