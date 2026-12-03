// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPURasterNBR on two aligned Sentinel-2 scenes acquired on the day the Dixie Fire began
// and during the fire in September. The curtain compares the two NBR grids.

import {GPURasterNBR} from '@luma-contributors/analysis/raster-analysis';
import {sampleBurnRatioReflectance} from '../../../data/reflectance';
import {defineOperationRun} from '../../define-run';
import {getDisplayRasterRows} from '../../inputs';
import {formatNumber} from '../../interaction';
import {parameters} from './normalized-burn-ratio.parameters';
import {drawRaster, uploadBand} from './support/bands';
import {getSwipeResult, getCellAt, getCurtainX} from './support/gestures';

export default defineOperationRun({
  parameters,
  rebuildOn: ['epsilon', 'clampMaximum'],
  caption: 'Sentinel-2 NBR, July 13 (left) and September 21 (right), 2021.',
  createInputs: async context => {
    const rows = getDisplayRasterRows(context, 131072);
    const columns = Math.max(16, Math.round(rows * context.aspect));
    context.reportInputProgress?.(0, 2);
    const july = await sampleBurnRatioReflectance('before', columns, rows);
    context.reportInputProgress?.(1, 2);
    const september = await sampleBurnRatioReflectance('after', columns, rows);
    context.reportInputProgress?.(2, 2);
    return {columns, rows, cellSize: 1 / rows, values: july.nearInfrared, ...july, september};
  },
  build(builder, imagery, values) {
    const cellCount = imagery.values.length;
    const before = {
      nearInfrared: uploadBand(builder, imagery, 'nir', imagery.nearInfrared),
      shortwave: uploadBand(builder, imagery, 'swir2', imagery.shortwaveInfrared2)
    };
    const after = {
      nearInfrared: uploadBand(builder, imagery, 'nir-post', imagery.september.nearInfrared),
      shortwave: uploadBand(builder, imagery, 'swir2-post', imagery.september.shortwaveInfrared2)
    };
    const common = {
      width: imagery.columns,
      height: imagery.rows,
      epsilon: values.epsilon,
      clamp: [-values.clampMaximum, values.clampMaximum] as [number, number]
    };
    const output = builder.allocate('nbr', 'float32', cellCount);
    const postOutput = builder.allocate('nbr-post', 'float32', cellCount);
    builder.graph.add(
      new GPURasterNBR({
        ...common,
        nearInfrared: before.nearInfrared.band,
        shortwaveInfrared2: before.shortwave.band,
        output: output.view,
        outputValidity: builder.allocate('nbr-valid', 'uint32', cellCount).view
      })
    );
    builder.graph.add(
      new GPURasterNBR({
        ...common,
        id: 'nbr-post',
        nearInfrared: after.nearInfrared.band,
        shortwaveInfrared2: after.shortwave.band,
        output: postOutput.view,
        outputValidity: builder.allocate('nbr-post-valid', 'uint32', cellCount).view
      })
    );
    return {outputs: {output, postOutput}};
  },
  interaction: {
    kind: 'swipe',
    hint: 'swipe July and September',
    rest: [0.5, 0.5],
    resolve: (pointer, {inputs, values, world}) => {
      const {index} = getCellAt(inputs, world, pointer);
      const formatBurnRatio = (nearInfrared: number, shortwaveInfrared: number) => {
        const denominator = nearInfrared + shortwaveInfrared;
        if (!Number.isFinite(denominator) || Math.abs(denominator) <= values.epsilon)
          return 'no data';
        const ratio = (nearInfrared - shortwaveInfrared) / denominator;
        return formatNumber(Math.max(-values.clampMaximum, Math.min(values.clampMaximum, ratio)));
      };
      const before = formatBurnRatio(inputs.nearInfrared[index], inputs.shortwaveInfrared2[index]);
      const after = formatBurnRatio(
        inputs.september.nearInfrared[index],
        inputs.september.shortwaveInfrared2[index]
      );
      const readout = `NBR ${before} to ${after}`;
      return getSwipeResult(pointer, readout);
    }
  },
  draw: ({inputs, outputs, interaction, world}) => {
    const curtain = getCurtainX(interaction, world);
    return [
      drawRaster(inputs, outputs.output, {
        ramp: 'diverging',
        range: [-1, 1],
        smoothing: true,
        clip: {side: 'left', x: curtain}
      }),
      drawRaster(inputs, outputs.postOutput, {
        ramp: 'diverging',
        range: [-1, 1],
        smoothing: true,
        clip: {side: 'right', x: curtain}
      })
    ];
  }
});
