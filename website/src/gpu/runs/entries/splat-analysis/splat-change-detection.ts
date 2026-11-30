// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatChangeDetection compares two aligned elevation surveys on the north-up map.
// Color shows signed change only where the operation finds a gain or loss above its limit.
// Probe any cell to compare its measured difference with the local detection level.

import {
  getGPUSplatChangeDetectionParameterValues,
  GPU_SPLAT_CHANGE_CLASS_APPEARED,
  GPU_SPLAT_CHANGE_CLASS_DISAPPEARED,
  GPU_SPLAT_CHANGE_CLASS_LOSS,
  GPU_SPLAT_CHANGE_CLASS_NO_DATA,
  GPU_SPLAT_CHANGE_CLASS_UNCHANGED,
  GPUSplatChangeDetection
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {addSplatMaskedRaster, getSplatCellCentre} from './_lib/display';
import {allocateSplatStatus, getSplatMapGrid} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {
  addChangeDisplay,
  addChangeSurvey,
  createLaterSurvey
} from './_lib/splat-change-detection-support';
import {parameters} from './splat-change-detection.parameters';

const MAP_ROWS = 96;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic surveys. Beyond the local limit, blue marks the slump and red the embankment.',
  createInputs: ({aspect, world}) => {
    const before = createSplatSceneData(aspect);
    const grid = getSplatMapGrid(before, MAP_ROWS);
    const cellCentres = new Float32Array(grid.width * grid.height * 2);
    for (let row = 0; row < grid.height; row++) {
      for (let column = 0; column < grid.width; column++) {
        cellCentres.set(
          getSplatCellCentre(grid, world, column, row),
          (row * grid.width + column) * 2
        );
      }
    }
    return {
      before,
      after: createLaterSurvey(before),
      grid,
      cells: createPointIndex(cellCentres),
      lastCell: -1
    };
  },
  build(builder, {before, after, grid}) {
    const {width, height} = grid;
    const cellCount = width * height;
    const earlier = addChangeSurvey(builder, 'before', before, grid);
    const later = addChangeSurvey(builder, 'after', after, grid);
    const settings = builder.upload(
      'change-settings',
      'float32',
      getGPUSplatChangeDetectionParameterValues()
    );
    const difference = builder.allocate('difference', 'float32', cellCount);
    const levelOfDetection = builder.allocate('level-of-detection', 'float32', cellCount);
    const changeClass = builder.allocate('change-class', 'uint32', cellCount);
    const status = allocateSplatStatus(builder, 'change', [
      'changedCount',
      'gainCount',
      'lossCount',
      'nonfinitePixelCount',
      'candidateOverflow'
    ]);
    builder.graph.add(
      new GPUSplatChangeDetection({
        width,
        height,
        surfaceKind: 'elevation',
        before: earlier.epoch,
        after: later.epoch,
        parameters: settings.view,
        output: {
          difference: difference.view,
          levelOfDetection: levelOfDetection.view,
          significance: builder.allocate('significance', 'float32', cellCount).view,
          changeClass: changeClass.view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          status: status.views
        }
      })
    );
    return {
      outputs: {
        elevation: addSplatMaskedRaster(
          builder,
          'before-display',
          earlier.elevations,
          earlier.validity
        ),
        change: addChangeDisplay(builder, difference, changeClass),
        difference,
        levelOfDetection,
        changeClass,
        candidateOverflow: status.buffers.candidateOverflow
      },
      update: ({minimumLevelOfDetection, registrationError}) =>
        settings.write(
          getGPUSplatChangeDetectionParameterValues({minimumLevelOfDetection, registrationError})
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe elevation change',
    rest: [0.58, 0.3],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {grid, cells} = inputs;
      const index = chooseSticky(cells, pointer.x, pointer.y, inputs.lastCell);
      inputs.lastCell = index;
      const at = getSplatCellCentre(
        grid,
        world,
        index % grid.width,
        Math.floor(index / grid.width)
      );
      const difference = peek(outputs.difference)?.[index];
      const limit = peek(outputs.levelOfDetection)?.[index];
      const changeClass = peek(outputs.changeClass)?.[index];
      const overflow = peek(outputs.candidateOverflow)?.[0];
      let readout = 'comparison unavailable';
      if (overflow === undefined) readout = 'loss status unavailable';
      else if (changeClass === GPU_SPLAT_CHANGE_CLASS_APPEARED) readout = 'surface appeared';
      else if (changeClass === GPU_SPLAT_CHANGE_CLASS_DISAPPEARED) readout = 'surface disappeared';
      else if (changeClass === GPU_SPLAT_CHANGE_CLASS_NO_DATA) readout = 'no comparison';
      else if (
        changeClass !== undefined &&
        changeClass >= GPU_SPLAT_CHANGE_CLASS_UNCHANGED &&
        changeClass <= GPU_SPLAT_CHANGE_CLASS_LOSS &&
        difference !== undefined &&
        limit !== undefined
      ) {
        const label = overflow ? 'Δ' : 'difference ';
        const signed = `${difference > 0 ? '+' : ''}${difference.toFixed(1)}`;
        readout = `${label}${signed} m · limit ${limit.toFixed(1)} m`;
      }
      return {
        glyphs: [{shape: 'crosshair', at}],
        readout: `${overflow ? '(overflow) ' : ''}${readout}`
      };
    }
  },
  draw: ({inputs: {grid}, outputs}) => [
    {
      layer: 'raster',
      values: outputs.elevation,
      columns: grid.width,
      rows: grid.height,
      context: true,
      range: [-130, 480],
      hillshade: 0.52,
      elevation: 0.05,
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.change,
      columns: grid.width,
      rows: grid.height,
      ramp: 'diverging',
      range: [-52, 52]
    }
  ]
});
