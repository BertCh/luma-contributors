// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPURasterDarkObjectCorrection} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './raster-dark-object-correction.parameters';
import {drawRaster, makeWorldGrid} from './support/bands';
import {getCurtainX, getSwipeResult} from './support/gestures';

const TARGETS = [
  {x: 0.16, y: 0.3, clear: 0},
  {x: 0.38, y: 0.38, clear: 0.025},
  {x: 0.27, y: 0.68, clear: 0.12}
];
const RANGE: [number, number] = [-0.14, 0.66];

export default defineOperationRun({
  parameters,
  caption: 'Swipe from synthetic hazy reflectance to the corrected band. Gold marks the dark mask.',
  createInputs: ({world}) => {
    const raster = makeWorldGrid(world, 64);
    // Widen the headless fixture's known clear targets into patches. Inject additive haze in update.
    const targets = new Uint32Array(raster.cellCount);
    const clear = Float32Array.from(targets, (_, index) => {
      const x = ((index % raster.columns) + 0.5) / raster.columns;
      const y = (Math.floor(index / raster.columns) + 0.5) / raster.rows;
      const target = TARGETS.findIndex(patch => Math.hypot(x - patch.x, y - patch.y) < 0.065);
      if (target >= 0) {
        targets[index] = target + 1;
        return TARGETS[target].clear;
      }
      const ridge = Math.sin(12 * x + 3 * Math.cos(7 * y));
      return 0.25 + 0.12 * ridge + 0.08 * Math.cos(14 * y - 3 * x);
    });
    return {...raster, clear, targets};
  },
  build(builder, {grid, cellCount, clear, targets}) {
    const source = builder.allocate('toa', 'float32', cellCount);
    const mask = builder.allocate('dark-mask', 'uint32', cellCount);
    const result = builder.allocate('corrected', 'float32', cellCount);
    const validity = builder.allocate('validity', 'uint32', cellCount);
    const pathReflectance = builder.allocate('path-reflectance', 'float32', 1);
    const hazeValues = new Float32Array(cellCount);
    const maskValues = new Uint32Array(cellCount);
    builder.graph.add(
      new GPURasterDarkObjectCorrection({
        grid,
        input: {id: 'toa', format: 'float32', storage: {kind: 'buffer', values: source.view}},
        mask: mask.view,
        output: {
          values: result.view,
          validity: validity.view,
          pathReflectance: pathReflectance.view
        }
      })
    );
    return {
      outputs: {source, mask, result, pathReflectance},
      update: values => {
        for (let index = 0; index < cellCount; index++) {
          hazeValues[index] = clear[index] + values.haze;
          maskValues[index] = Number(targets[index] === values.mask + 1);
        }
        source.write(hazeValues);
        mask.write(maskValues);
      }
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'swipe the correction',
    rest: [0.5, 0.5],
    resolve(pointer, {outputs, peek}) {
      const path = peek(outputs.pathReflectance)?.[0];
      return getSwipeResult(
        pointer,
        path === undefined ? 'TOA | corrected' : `Path reflectance ${path.toFixed(3)}`
      );
    }
  },
  draw: ({inputs, outputs, interaction, world}) => {
    const x = getCurtainX(interaction, world);
    return [
      drawRaster(inputs, outputs.source, {
        range: RANGE,
        context: true,
        alpha: 1,
        clip: {side: 'left', x}
      }),
      drawRaster(inputs, outputs.source, {
        context: true,
        clip: {side: 'left', x},
        highlight: {mask: outputs.mask, color: [1, 0.76, 0.28, 0.78]}
      }),
      drawRaster(inputs, outputs.result, {range: RANGE, clip: {side: 'right', x}})
    ];
  }
});
