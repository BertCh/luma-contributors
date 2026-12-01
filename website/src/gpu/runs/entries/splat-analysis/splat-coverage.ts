// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatCoverage paints the accumulated opacity of a north-up frame. Lower input opacities
// make the lake, terrain and crowns distinguishable in the blend. The probe compares how much
// light is blocked or transmitted through a cell.

import {
  getGPUSplatCoverageParameterValues,
  GPUSplatCoverage
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {addSplatMaskedRaster} from './_lib/display';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatMapCamera,
  getSplatMapGrid,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {createSplatRasterProbe, getSplatCoverageScene} from './_lib/splat-coverage-support';
import {parameters} from './splat-coverage.parameters';

// The endpoints of the shared grey raster ramp.
const OPACITY_LEGEND = createLegend({
  title: 'Opacity',
  entries: [
    {label: '0% clear', swatch: [0.04, 0.04, 0.04]},
    {label: '100% opaque', swatch: [0.98, 0.98, 0.98]}
  ]
});

export default defineOperationRun({
  parameters,
  caption: `The synthetic lake bed uses input opacity 0.18 per splat and the ground uses 0.55.
    The lake transmits more light than nearby land. Cells below minimumOpacity are blank.`,
  createInputs: ({aspect, world}) => {
    const data = getSplatCoverageScene(createSplatSceneData(aspect));
    const grid = getSplatMapGrid(data);
    return {data, grid, probe: createSplatRasterProbe(grid, world)};
  },
  build(builder, {data, grid}) {
    const pixelCount = grid.width * grid.height;
    const {scene} = uploadSplatScene(builder, data);
    const frame = addSplatFrame(builder, {id: 'frame', scene, cameraKind: 'orthographic', ...grid});
    frame.writeCamera(getSplatMapCamera(data, grid));
    const settings = builder.upload(
      'coverage-settings',
      'float32',
      getGPUSplatCoverageParameterValues()
    );
    const opacity = builder.allocate('opacity', 'float32', pixelCount);
    const transmittance = builder.allocate('transmittance', 'float32', pixelCount);
    const validity = builder.allocate('validity', 'uint32', pixelCount);
    const status = allocateSplatStatus(builder, 'coverage', [
      'candidateOverflow',
      'precisionCullCount'
    ]);
    builder.graph.add(
      new GPUSplatCoverage({
        frame: frame.port,
        parameters: settings.view,
        output: {
          opacity: opacity.view,
          transmittance: transmittance.view,
          validity: validity.view,
          status: status.views
        }
      })
    );
    return {
      outputs: {
        opacity,
        transmittance,
        validity,
        display: addSplatMaskedRaster(builder, 'opacity-display', opacity, validity),
        ...status.buffers
      },
      update: ({minimumAlpha, minimumOpacity}) =>
        settings.write(getGPUSplatCoverageParameterValues({minimumAlpha, minimumOpacity}))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe opacity',
    rest: [0.62, 0.73],
    resolve(pointer, {inputs, outputs, peek}) {
      const {index, centre} = inputs.probe(pointer.x, pointer.y);
      const opacity = peek(outputs.opacity)?.[index];
      const transmittance = peek(outputs.transmittance)?.[index];
      const validity = peek(outputs.validity)?.[index];
      const capacityLoss = peek(outputs.candidateOverflow)?.[0];
      const precisionCullCount = peek(outputs.precisionCullCount)?.[0];
      const formatPercent = (value: number | undefined) =>
        value === undefined ? '…' : `${(100 * value).toFixed(1)}%`;
      return {
        glyphs: [{shape: 'crosshair', at: centre}],
        readout:
          `opacity ${formatPercent(opacity)} · ` +
          `transmittance ${formatPercent(transmittance)}${validity === 0 ? ' (masked)' : ''}` +
          (capacityLoss ? ' · raster capacity loss' : '') +
          (precisionCullCount ? ` · ${precisionCullCount} projection precision culls` : '')
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      values: outputs.display,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      range: [0, 1],
      ramp: 'grey'
    },
    {layer: 'text', ...OPACITY_LEGEND}
  ]
});
