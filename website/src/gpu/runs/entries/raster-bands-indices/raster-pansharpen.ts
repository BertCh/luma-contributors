// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURasterPansharpenParameterValues,
  GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH,
  GPURasterPansharpen,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {sampleReflectance} from '../../../data/reflectance';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {parameters} from './raster-pansharpen.parameters';
import {getCurtainX, getSwipeResult} from './support/gestures';

const COLUMNS = 64;
const ROWS = 40;
const CELL_COUNT = COLUMNS * ROWS;
const COARSE_SIDE = 8;
const BAND_IDS = ['red', 'green', 'blue', 'nir'];
const METHODS = ['brovey', 'fast-ihs', 'gram-schmidt', 'hpf'] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['method', 'boxFilterSize'],
  caption: 'Swipe from resampled Sentinel-2 RGB to fusion with simulated PAN detail.',
  async createInputs() {
    // As in the degraded-PAN fixture, derive PAN and multispectral inputs from shared fine cells.
    const {red, green, blue, nearInfrared} = await sampleReflectance(COLUMNS, ROWS);
    const reference = [red, green, blue, nearInfrared];
    const panchromatic = red.map(
      (value, cell) => (value + green[cell] + blue[cell] + nearInfrared[cell]) / BAND_IDS.length
    );
    const multispectral = reference.map(values => {
      const coarseColumns = COLUMNS / COARSE_SIDE;
      const totals = new Float64Array(coarseColumns * (ROWS / COARSE_SIDE));
      const coarseIndex = (cell: number) =>
        Math.floor(cell / (COLUMNS * COARSE_SIDE)) * coarseColumns +
        Math.floor((cell % COLUMNS) / COARSE_SIDE);
      values.forEach((value, cell) => {
        totals[coarseIndex(cell)] += value;
      });
      return values.map((_, cell) => totals[coarseIndex(cell)] / COARSE_SIDE ** 2);
    });
    return {panchromatic, multispectral, reference};
  },
  build(builder, inputs, values) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS});
    const inputBands = (name: string, images: Float32Array[]) =>
      images.map((image, index) => builder.upload(`${name}-${BAND_IDS[index]}`, 'float32', image));
    const multispectral = inputBands('input', inputs.multispectral);
    const reference = inputBands('reference', inputs.reference);
    const panchromatic = builder.upload('pan', 'float32', inputs.panchromatic);
    const bands = BAND_IDS.map(id => builder.allocate(`fused-${id}`, 'float32', CELL_COUNT));
    const validity = builder.allocate('validity', 'uint32', CELL_COUNT);
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH
    );
    const meanSpectralAngle = builder.allocate('mean-spectral-angle', 'float32', 1);
    const namedBands = (buffers: RunBuffer<'float32'>[]) =>
      buffers.map(({view}, index) => makeGPURasterBand(view, grid, {id: BAND_IDS[index]}));
    const method = METHODS[values.method];
    builder.graph.add(
      new GPURasterPansharpen({
        grid,
        panchromatic: makeGPURasterBand(panchromatic.view, grid, {id: 'pan'}),
        multispectral: namedBands(multispectral),
        reference: namedBands(reference),
        method,
        ...(method === 'hpf' ? {boxFilterSize: values.boxFilterSize} : {}),
        parameters: controls.view,
        output: {
          bands: bands.map(({view}) => view),
          validity: validity.view,
          status: {validCount: builder.allocate('valid-count', 'uint32', 1).view},
          metrics: {
            rmse: builder.allocate('rmse', 'float32', BAND_IDS.length).view,
            uiqi: builder.allocate('uiqi', 'float32', BAND_IDS.length).view,
            meanUiqi: builder.allocate('mean-uiqi', 'float32', 1).view,
            meanSpectralAngle: meanSpectralAngle.view,
            ergas: builder.allocate('ergas', 'float32', 1).view,
            q4: builder.allocate('q4', 'float32', 1).view,
            status: {
              validCount: builder.allocate('paired-valid-count', 'uint32', 1).view,
              spectralAngleValidCount: builder.allocate('angle-valid-count', 'uint32', 1).view
            }
          }
        }
      })
    );
    const toRgb = (id: string, channels: RunBuffer<'float32'>[], mask?: RunBuffer<'uint32'>) => {
      const colors = builder.allocate(id, 'float32x4', CELL_COUNT);
      builder.graph.add({
        getCommandNodes: graph => [
          createWGSLKernelNode(graph, {
            id,
            operation: 'PansharpenRgbDisplay',
            invocationCount: CELL_COUNT,
            bindings: [
              ...['red', 'green', 'blue'].map((name, channel) => ({
                name,
                view: channels[channel].view,
                type: 'f32' as const,
                access: 'read' as const
              })),
              ...(mask
                ? [{name: 'mask', view: mask.view, type: 'u32', access: 'read'} as const]
                : []),
              {name: 'colors', view: colors.view, type: 'f32', access: 'read_write'}
            ],
            body: `
let opacity = ${mask ? 'select(0.0, 1.0, mask[maskOffset + index] != 0u)' : '1.0'};
var rgb = vec3f(0.0);
if (opacity > 0.0) {
  rgb = clamp(1.6 * vec3f(red[redOffset + index], green[greenOffset + index], blue[blueOffset + index]), vec3f(0.0), vec3f(1.0));
}
let base = colorsOffset + 4u * index;
colors[base] = rgb.r;
colors[base + 1u] = rgb.g;
colors[base + 2u] = rgb.b;
colors[base + 3u] = opacity;`
          })
        ]
      });
      return colors;
    };
    return {
      outputs: {
        before: toRgb('input-rgb', multispectral),
        after: toRgb('fused-rgb', bands, validity),
        meanSpectralAngle
      },
      update: ({injectionGain}) =>
        controls.write(
          getGPURasterPansharpenParameterValues(BAND_IDS, {
            injectionGain,
            resolutionRatio: 1 / COARSE_SIDE
          })
        )
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'swipe input and fusion',
    rest: [0.5, 0.5],
    resolve(pointer, {outputs, values, peek}) {
      const angle = peek(outputs.meanSpectralAngle)?.[0];
      const result =
        angle !== undefined && Number.isFinite(angle) ? ` · mean SAM ${angle.toFixed(1)}°` : '';
      return getSwipeResult(pointer, `RGB | ${METHODS[values.method]}${result}`);
    }
  },
  draw: ({outputs, interaction, world}) => {
    const x = getCurtainX(interaction, world);
    const raster = {layer: 'image' as const, columns: COLUMNS, rows: ROWS};
    return [
      {...raster, colors: outputs.before, context: true, alpha: 1, clip: {side: 'left', x}},
      {...raster, colors: outputs.after, clip: {side: 'right', x}}
    ];
  }
});
