// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSpatialInterferenceSensitivity,
  getGPUSpatialDifferenceInDifferencesParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getChartPosition, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './spatial-interference-sensitivity.parameters';

const PERIOD_COUNT = 4;
const TREATMENT = Uint32Array.of(0, 0, 0, 1, 1, 1);
const COEFFICIENT_RANGE = [-2, 8] as const;
const PANELS = [
  [0.1, 0.25, 0.45, 0.82],
  [0.57, 0.25, 0.92, 0.82]
] as const;
const MAPPING_NAMES = ['Baseline', 'Added link'];
const COEFFICIENT_NAMES = ['Trend', 'Direct', 'Spillover'];

// The headless panel compares a disconnected control with the same control linked to unit 3.
export default defineOperationRun({
  parameters,
  caption:
    'Illustrative panel. Bars show baseline trend, direct effect and spillover slope in each mapping. The weight slider controls the added link.',
  createInputs: () => ({
    outcomes: Float32Array.from(
      [2, 6, 10, 7, 11, 15].flatMap((change, unit) => {
        const baseline = 100 + 10 * unit;
        return [baseline - 1, baseline + 1, baseline + change - 2, baseline + change + 2];
      })
    )
  }),
  rebuildOn: ['preTreatmentPeriodCount'],
  build(builder, {outcomes}, values) {
    const mappingInputs = [
      {offsets: [0, 0, 1, 4, 4, 5, 6], neighbors: [3, 0, 3, 4, 3, 4]},
      {offsets: [0, 1, 2, 5, 5, 6, 7], neighbors: [3, 3, 0, 3, 4, 3, 4]}
    ];
    const baselineWeights = Float32Array.of(1, 9, 0.5, 1.5, 1, 2);
    const alternativeWeights = Float32Array.of(1, ...baselineWeights);
    const mappings = mappingInputs.map(({offsets, neighbors}, index) => {
      const name = (field: string) => `mapping-${index}-${field}`;
      const weights = builder.upload(
        name('weights'),
        'float32',
        index === 0 ? baselineWeights : alternativeWeights
      );
      const coefficients = builder.allocate(name('coefficients'), 'float32', 3);
      const supportCounts = builder.allocate(name('support-counts'), 'uint32x4', 1);
      const status = (field: string) => builder.allocate(name(field), 'uint32', 1).view;
      return {
        weights,
        coefficients,
        supportCounts,
        spatialWeights: {
          offsets: builder.upload(name('offsets'), 'uint32', Uint32Array.from(offsets)).view,
          neighbors: builder.upload(name('neighbors'), 'uint32', Uint32Array.from(neighbors)).view,
          weights: weights.view
        },
        output: {
          exposure: builder.allocate(name('exposure'), 'float32', TREATMENT.length).view,
          coefficients: coefficients.view,
          standardErrors: builder.allocate(name('standard-errors'), 'float32', 3).view,
          validity: status('validity'),
          clusterCount: status('cluster-count'),
          supportCounts: supportCounts.view,
          status: {
            complete: status('complete'),
            invalidCount: status('invalid-count'),
            inputIncomplete: status('input-incomplete')
          }
        }
      };
    });
    builder.graph.add(
      new GPUSpatialInterferenceSensitivity({
        unitCount: TREATMENT.length,
        periodCount: PERIOD_COUNT,
        preTreatmentPeriodCount: values.preTreatmentPeriodCount,
        outcomes: builder.upload('outcomes', 'float32', outcomes).view,
        treatment: builder.upload('treatment', 'uint32', TREATMENT).view,
        clusterIds: builder.upload('clusters', 'uint32', Uint32Array.of(0, 1, 2, 0, 1, 2)).view,
        parameters: builder.upload(
          'parameters',
          'float32',
          getGPUSpatialDifferenceInDifferencesParameterValues()
        ).view,
        configurations: mappings.map(({spatialWeights, output}) => ({spatialWeights, output}))
      })
    );
    return {
      outputs: mappings,
      update(current) {
        alternativeWeights[0] = current['spatialWeights.weights'];
        mappings[1].weights.write(alternativeWeights);
      }
    };
  },
  draw: ({outputs, world, interaction}) =>
    PANELS.flatMap((rectangle, index) => {
      const axes = createChartAxes({
        rectangle: getChartRectangle(world, rectangle),
        x: {range: [0, 3], ticks: [], title: MAPPING_NAMES[index]},
        y: {range: COEFFICIENT_RANGE, ticks: [0, 4, 8]}
      });
      return [
        {layer: 'text' as const, ...axes.grid},
        {
          layer: 'chart' as const,
          kind: 'bars' as const,
          values: outputs[index].coefficients,
          range: COEFFICIENT_RANGE,
          rectangle,
          alpha: interaction?.focus === index ? 1 : 0.65
        },
        {layer: 'text' as const, ...axes}
      ];
    }),
  interaction: {
    kind: 'probe',
    hint: 'inspect each estimate',
    rest: [0.28, 0.53],
    resolve(pointer, {outputs, world, peek}) {
      const index = pointer.unitX < 0.5 ? 0 : 1;
      const rectangle = PANELS[index];
      const {u} = getChartPosition(rectangle, world, pointer.x, pointer.y);
      const component = Math.min(2, Math.floor(u * 3));
      const counts = peek(outputs[index].supportCounts);
      const estimate = peek(outputs[index].coefficients)?.[component];
      const value = estimate === undefined ? '…' : estimate.toFixed(1);
      const x = getChartWorldX(rectangle, world, (component + 0.5) / 3);
      return {
        focus: index,
        spotlight: null,
        glyphs: [{shape: 'dot', at: [x, rectangle[3] * world.height]}],
        readout: `${COEFFICIENT_NAMES[component]} ${value} · controls exposed ${counts?.[1] ?? '…'}/3`
      };
    }
  }
});
