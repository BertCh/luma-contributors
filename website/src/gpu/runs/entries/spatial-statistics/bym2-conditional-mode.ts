// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUBYM2ConditionalMode,
  getGPUBYM2ConditionalModeParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RasterRunLayer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './bym2-conditional-mode.parameters';

const EFFECT_PANELS = [
  {field: 'structuredEffects', label: 'Spatial effect', bottom: 0.71, top: 0.88},
  {field: 'unstructuredEffects', label: 'Independent effect', bottom: 0.44, top: 0.61},
  {field: 'logRelativeRisks', label: 'Log relative risk', bottom: 0.17, top: 0.34}
] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Three synthetic areas on a path with conductances 1 and 3. The two log-risk effects add to the total.',
  createInputs: () => ({
    // The headless weighted path, with its zero-weight and unused capacity slots omitted.
    counts: Uint32Array.of(0, 8, 2),
    expectedCounts: Float32Array.of(1.5, 4, 0.25),
    offsets: Uint32Array.of(0, 1, 3, 4),
    neighbors: Uint32Array.of(1, 0, 2, 1),
    conductances: Float32Array.of(1, 1, 3, 3)
  }),
  build(builder, inputs) {
    const areaCount = inputs.counts.length;
    const hyperparameters = builder.allocate('parameters', 'float32', 3);
    const structuredEffects = builder.allocate('structured-effects', 'float32', areaCount);
    const unstructuredEffects = builder.allocate('unstructured-effects', 'float32', areaCount);
    const logRelativeRisks = builder.allocate('log-relative-risks', 'float32', areaCount);
    builder.graph.add(
      new GPUBYM2ConditionalMode({
        counts: builder.upload('counts', 'uint32', inputs.counts).view,
        expectedCounts: builder.upload('expected-counts', 'float32', inputs.expectedCounts).view,
        weights: {
          offsets: builder.upload('offsets', 'uint32', inputs.offsets).view,
          neighbors: builder.upload('neighbors', 'uint32', inputs.neighbors).view,
          weights: builder.upload('conductances', 'float32', inputs.conductances).view
        },
        parameters: hyperparameters.view,
        output: {
          structuredEffects: structuredEffects.view,
          unstructuredEffects: unstructuredEffects.view,
          logRelativeRisks: logRelativeRisks.view,
          fittedCounts: builder.allocate('fitted-counts', 'float32', areaCount).view,
          validity: builder.allocate('validity', 'uint32', 1).view,
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            inputIncomplete: builder.allocate('input-incomplete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {structuredEffects, unstructuredEffects, logRelativeRisks},
      update: ({mixing, precision}) =>
        hyperparameters.write(getGPUBYM2ConditionalModeParameterValues({mixing, precision}))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'mixing and precision',
    x: 'mixing',
    y: 'precision',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs, outputs, world}) => [
    ...EFFECT_PANELS.map(
      ({field, bottom, top}): RasterRunLayer => ({
        layer: 'raster',
        values: outputs[field],
        columns: inputs.counts.length,
        rows: 1,
        panel: [0.08, bottom, 0.92, top],
        range: [-2, 2],
        ramp: 'diverging'
      })
    ),
    {
      layer: 'text',
      labels: EFFECT_PANELS.map(({label, top}) => ({
        text: label,
        at: [0.08 * world.width, (top + 0.045) * world.height] as const,
        anchor: 'left' as const
      }))
    }
  ]
});
