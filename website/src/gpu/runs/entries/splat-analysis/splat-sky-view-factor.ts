// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatSkyViewFactor over the mountain survey. The north-up probe reads the share of the
// upper hemisphere visible from a ground sample, where cliff and canopy can block the sky.

import {
  getGPUSplatSkyViewFactorParameterValues,
  GPUSplatSkyViewFactor,
  GPU_SPLAT_SKY_VIEW_FACTOR_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {createLegend} from '../../text';
import {addSplatMaskedRaster, getSplatCellCentre, getSplatPixel} from './_lib/display';
import {allocateSplatStatus} from './_lib/graph';
import {
  addSplatSurveyRayGrid,
  createSplatGroundTargets,
  SPLAT_SURVEY_WALK_LIMITS
} from './_lib/splat-sky-view-factor-support';
import {parameters} from './splat-sky-view-factor.parameters';

export default defineOperationRun({
  parameters,
  caption:
    'Sky view 4 m above the synthetic survey. The opening map shows the visible share of sky.',
  createInputs: ({aspect, world}) => {
    const ground = createSplatGroundTargets(aspect, 24);
    const {grid, targetCount} = ground;
    const centres = new Float64Array(targetCount * 2);
    for (let index = 0; index < targetCount; index++) {
      centres.set(
        getSplatCellCentre(grid, world, index % grid.width, Math.floor(index / grid.width)),
        index * 2
      );
    }
    return {...ground, centres, cellIndex: createPointIndex(centres), focus: -1};
  },
  build(builder, {data, positions, targetCount}, values) {
    const scene = addSplatSurveyRayGrid(builder, data);
    const targets = builder.upload('sky-targets', 'float32x3', positions);
    const settings = builder.allocate(
      'sky-settings',
      'float32',
      GPU_SPLAT_SKY_VIEW_FACTOR_PARAMETER_LENGTH
    );
    const skyViewFactors = builder.allocate('sky-view-factors', 'float32', targetCount);
    const validity = builder.allocate('sky-validity', 'uint32', targetCount);
    const targetStatus = builder.allocate('sky-target-status', 'uint32', targetCount);
    const status = allocateSplatStatus(builder, 'sky', [
      'candidateOverflow',
      'invalidCount',
      'approximation'
    ]);
    builder.graph.add(
      new GPUSplatSkyViewFactor({
        ...scene,
        ...SPLAT_SURVEY_WALK_LIMITS,
        targets: targets.view,
        directionCount: 16,
        weighting: values.weighting === 0 ? 'uniform' : 'cosine',
        parameters: settings.view,
        output: {
          skyViewFactors: skyViewFactors.view,
          validity: validity.view,
          targetStatus: targetStatus.view,
          status: status.views
        }
      })
    );
    return {
      outputs: {
        factors: addSplatMaskedRaster(builder, 'sky-display', skyViewFactors, validity),
        candidateOverflow: status.buffers.candidateOverflow
      },
      update: current =>
        settings.write(
          getGPUSplatSkyViewFactorParameterValues({maximumDistance: current.maximumDistance})
        )
    };
  },
  rebuildOn: ['weighting'],
  interaction: {
    kind: 'probe',
    hint: 'probe the sky',
    rest: ({inputs, world, toUnit}) => {
      const {grid} = inputs;
      const {column, row} = getSplatPixel(grid, world, world.width * 0.48, world.height * 0.38);
      return toUnit(getSplatCellCentre(grid, world, column, row));
    },
    resolve(pointer, {inputs, outputs, peek}) {
      const index = chooseSticky(inputs.cellIndex, pointer.x, pointer.y, inputs.focus);
      inputs.focus = index;
      const factor = peek(outputs.factors)?.[index];
      const loss = peek(outputs.candidateOverflow)?.[0] ? ' (overflow)' : '';
      const value =
        factor === undefined ? '…' : Number.isFinite(factor) ? `${Math.round(factor * 100)}%` : '—';
      const centreX = inputs.centres[index * 2];
      const centreY = inputs.centres[index * 2 + 1];
      return {
        glyphs: [{shape: 'crosshair', at: [centreX, centreY]}],
        readout: `skyViewFactors ${value}${loss}`
      };
    }
  },
  draw: ({inputs, outputs, theme}) => [
    {
      layer: 'raster',
      values: outputs.factors,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      range: [0, 1],
      smoothing: true
    },
    {
      layer: 'text',
      ...createLegend({
        corner: 'top-right',
        entries: [
          {label: '0%', swatch: theme.ramp[0]},
          {label: '100%', swatch: theme.ramp[theme.ramp.length - 1]}
        ]
      })
    }
  ]
});
