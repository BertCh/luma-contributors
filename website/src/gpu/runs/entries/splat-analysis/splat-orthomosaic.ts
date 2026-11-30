// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatOrthomosaic blends base colours from the synthetic mountain scene onto a north-up
// grid. The display blends the operation's premultiplied RGBA in linear light.

import {
  getGPUSplatOrthomosaicParameterValues,
  GPUSplatOrthomosaic
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {allocateSplatStatus} from './_lib/graph';
import {
  addSplatMapFrame,
  addSplatMosaicDisplay,
  createSplatMapInputs
} from './_lib/splat-orthomosaic-support';
import {MINIMUM_OPACITY_STOPS, parameters} from './splat-orthomosaic.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Synthetic survey from above. Probe premultiplied linear RGB and opacity.',
  createInputs: ({aspect, world}) => createSplatMapInputs(aspect, world),
  build(builder, inputs) {
    const {scene, frame} = addSplatMapFrame(builder, inputs);
    const {cellCount} = inputs;
    const settings = builder.upload(
      'mosaic-settings',
      'float32',
      getGPUSplatOrthomosaicParameterValues()
    );
    const colors = builder.allocate('mosaic-colors', 'float32x4', cellCount);
    const validity = builder.allocate('mosaic-validity', 'uint32', cellCount);
    const status = allocateSplatStatus(builder, 'mosaic', ['candidateOverflow']);
    builder.graph.add(
      new GPUSplatOrthomosaic({
        frame,
        scene,
        parameters: settings.view,
        premultiplied: true,
        output: {colors: colors.view, validity: validity.view, status: status.views}
      })
    );
    const display = addSplatMosaicDisplay(builder, colors);
    return {
      outputs: {colors, display, validity, ...status.buffers},
      update: ({minimumAlpha, minimumOpacity}) =>
        settings.write(
          getGPUSplatOrthomosaicParameterValues({
            minimumAlpha,
            minimumOpacity: MINIMUM_OPACITY_STOPS[minimumOpacity] ?? MINIMUM_OPACITY_STOPS[0]
          })
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe map color',
    rest: [0.64, 0.73046875],
    resolve(pointer, {inputs, outputs, peek}) {
      const {index, centre} = inputs.probeCell(pointer.x, pointer.y);
      const valid = peek(outputs.validity)?.[index];
      const colors = peek(outputs.colors);
      const overflow = peek(outputs.candidateOverflow)?.[0] ? ' (overflow)' : '';
      let readout = `opacity …${overflow}`;
      if (valid === 0) {
        readout = `no valid color${overflow}`;
      } else if (valid && colors) {
        const offset = 4 * index;
        const channels = Array.from(colors.subarray(offset, offset + 3), channel =>
          channel.toFixed(2).replace(/^0\./, '.')
        );
        const opacity = (100 * colors[offset + 3]).toFixed(1);
        readout = `opacity ${opacity}%${overflow} · RGB ${channels.join('/')}`;
      }
      return {glyphs: [{shape: 'crosshair', at: centre}], readout};
    }
  },
  draw: ({inputs: {grid}, outputs, theme}) => [
    {
      layer: 'image',
      colors: theme.background[0] < 0.5 ? outputs.display.dark : outputs.display.light,
      columns: grid.width,
      rows: grid.height
    }
  ]
});
