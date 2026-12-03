// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterMosaic,
  getGPURasterMosaicParameterValues,
  GPU_RASTER_MOSAIC_NO_SOURCE,
  type GPURasterMosaicRule
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {createImageryBands, type ImageryBands} from '../../inputs';
import {bindAxes} from '../../interaction';
import {getRasterCell} from '../../pick';
import {MOSAIC_RULES, parameters} from './raster-mosaic.parameters';
import {drawRaster, makeGridOfRaster, uploadBand} from './support/bands';
import {getCellBox} from './support/gestures';

const SCENES = [
  {left: 0, right: 0.57, gain: 1, offset: 0, cloud: [0.36, 0.33], quality: 0.8},
  {left: 0.22, right: 0.8, gain: 0.9, offset: 0.25, cloud: [0.65, 0.62], quality: 0.8},
  {left: 0.46, right: 1, gain: 1.2, offset: -0.07, cloud: [0.69, 0.36], quality: 0.9}
];
const DAY_SECONDS = 86_400;

type MosaicRunOutputs = {
  nearInfraredOutput: RunBuffer<'float32'>;
  sourceIndex: RunBuffer<'uint32'>;
};

export default defineOperationRun<ImageryBands, MosaicRunOutputs>({
  parameters,
  rebuildOn: ['rule', 'balance'],
  caption:
    'Near-infrared mosaic of three simulated acquisitions with cloud masks and exposure shifts.',
  createInputs: ({world}) => createImageryBands(world, 48),
  build(builder, inputs, values) {
    // Like the GPU fixture, each overlapping scene has two bands, known gain and offset, and holes.
    const {columns, rows, nearInfrared, red} = inputs;
    const cellCount = nearInfrared.length;
    const grid = makeGridOfRaster(inputs);
    const kind = MOSAIC_RULES[values.rule];
    const pixelBounds = SCENES.map(
      ({left, right}) => [Math.floor(left * columns), 0, Math.ceil(right * columns), rows] as const
    );
    const sources = SCENES.map((scene, sourceIndex) => {
      const name = `source-${sourceIndex}`;
      const [cloudX, cloudY] = scene.cloud;
      const mask = Uint32Array.from({length: cellCount}, (_, cell) => {
        const column = ((cell % columns) + 0.5) / columns;
        const row = (Math.floor(cell / columns) + 0.5) / rows;
        return Number(((column - cloudX) / 0.07) ** 2 + ((row - cloudY) / 0.13) ** 2 >= 1);
      });
      const bands = [nearInfrared, red].map(
        (band, bandIndex) =>
          uploadBand(
            builder,
            inputs,
            `${name}-band-${bandIndex}`,
            band.map(value => scene.gain * value + scene.offset)
          ).band
      );
      const quality =
        kind === 'highest-quality'
          ? uploadBand(
              builder,
              inputs,
              `${name}-quality`,
              new Float32Array(cellCount).fill(scene.quality)
            ).band
          : undefined;
      return {bands, mask: builder.upload(`${name}-mask`, 'uint32', mask).view, quality};
    });
    const rule: GPURasterMosaicRule =
      kind === 'closest-date'
        ? {
            kind,
            dates: builder.upload(
              'dates',
              'float32',
              Float32Array.of(0, DAY_SECONDS, 2 * DAY_SECONDS)
            ).view,
            temporalContext: {
              axis: {kind: 'irregular'},
              encoding: 'float32-relative',
              epoch: 0n,
              unit: 'second'
            }
          }
        : {kind};
    const pack = (featherWidth: number) =>
      getGPURasterMosaicParameterValues(grid, sources.length, {
        pixelBounds,
        featherWidth,
        targetDate: DAY_SECONDS
      });
    const packed = builder.upload('parameters', 'float32', pack(values.featherWidth));
    const nearInfraredOutput = builder.allocate('mosaic-nir', 'float32', cellCount);
    const redOutput = builder.allocate('mosaic-red', 'float32', cellCount);
    const validity = builder.allocate('validity', 'uint32', cellCount);
    const sourceIndex = builder.allocate('source-index', 'uint32', cellCount);
    const fitCount = sources.length * sources[0].bands.length;
    const balance = values.balance === 1;
    builder.graph.add(
      new GPURasterMosaic({
        grid,
        sources,
        rule,
        parameters: packed.view,
        balance,
        output: {
          values: [nearInfraredOutput.view, redOutput.view],
          validity: validity.view,
          sourceIndex: sourceIndex.view,
          balance: balance
            ? {
                coefficients: builder.allocate('coefficients', 'float32', 2 * fitCount).view,
                overlapCounts: builder.allocate('overlap-counts', 'uint32', fitCount).view,
                residual: builder.allocate('residual', 'float32', fitCount).view,
                status: builder.allocate('fit-status', 'uint32', fitCount).view
              }
            : undefined
        }
      })
    );
    return {
      outputs: {nearInfraredOutput, sourceIndex},
      update: current => packed.write(pack(current.featherWidth))
    };
  },
  interaction: bindAxes<ImageryBands, MosaicRunOutputs>(parameters, {
    kind: 'probe',
    hint: 'adjust seam feathering',
    x: 'featherWidth',
    decorate(values, pointer, {inputs, outputs, world, peek}) {
      const {column, row, index} = getRasterCell(
        inputs.columns,
        inputs.rows,
        [0, 0, world.width, world.height],
        pointer.x,
        pointer.y
      );
      const winner = peek(outputs.sourceIndex)?.[index];
      const source =
        winner === undefined
          ? ''
          : winner === GPU_RASTER_MOSAIC_NO_SOURCE
            ? ' · no data'
            : ` · source ${winner + 1}`;
      return {
        glyphs: [getCellBox(inputs, world, column, row)],
        readout: `Feather ${values.featherWidth} px${source}`
      };
    }
  }),
  draw: ({inputs, outputs}) => [drawRaster(inputs, outputs.nearInfraredOutput, {range: [0, 0.85]})]
});
