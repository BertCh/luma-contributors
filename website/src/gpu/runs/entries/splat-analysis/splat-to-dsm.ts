// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatToDSM measures the first surface seen from above the synthetic mountain scene.
// Hillshade shows the relief, and a cell probe compares the surface with the ground model.

import {
  getGPUSplatToDSMParameterValues,
  GPUSplatToDSM
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunLayer} from '../../define-run';
import {addSplatMaskedRaster} from './_lib/display';
import {allocateSplatStatus} from './_lib/graph';
import {addSplatMapFrame, createSplatMapInputs} from './_lib/splat-orthomosaic-support';
import {MINIMUM_OPACITY_STOPS, parameters} from './splat-to-dsm.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Synthetic survey elevations (m). Lower firstSurfaceOpacity to see canopy.',
  createInputs: ({aspect, world}) => createSplatMapInputs(aspect, world),
  build(builder, inputs) {
    const {scene, frame} = addSplatMapFrame(builder, inputs);
    const {cellCount} = inputs;
    const settings = builder.upload('dsm-settings', 'float32', getGPUSplatToDSMParameterValues());
    const elevations = builder.allocate('dsm-elevations', 'float32', cellCount);
    const validity = builder.allocate('dsm-validity', 'uint32', cellCount);
    const status = allocateSplatStatus(builder, 'dsm', ['validCount', 'candidateOverflow']);
    builder.graph.add(
      new GPUSplatToDSM({
        frame,
        scene,
        parameters: settings.view,
        output: {elevations: elevations.view, validity: validity.view, status: status.views}
      })
    );
    const raster = addSplatMaskedRaster(builder, 'dsm-display', elevations, validity);
    return {
      outputs: {raster, ...status.buffers},
      update: ({firstSurfaceOpacity, minimumOpacity}) =>
        settings.write(
          getGPUSplatToDSMParameterValues({
            firstSurfaceOpacity,
            minimumOpacity: MINIMUM_OPACITY_STOPS[minimumOpacity] ?? MINIMUM_OPACITY_STOPS[0]
          })
        )
    };
  },
  async afterRun({outputs, values: {firstSurfaceOpacity, minimumOpacity}}) {
    const bytes = await outputs.validCount.buffer.readAsync();
    const validCount = new Uint32Array(bytes.buffer, bytes.byteOffset, 1)[0];
    return {validCount, firstSurfaceOpacity, minimumOpacity};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe surface elevation',
    rest: [0.55, 0.62890625],
    resolve(pointer, {inputs, outputs, values, peek}) {
      const {column, row, index, centre} = inputs.probeCell(pointer.x, pointer.y);
      const {grid, data} = inputs;
      const east = grid.westEdge + (column + 0.5) * grid.cellSize;
      const north = grid.northEdge - (row + 0.5) * grid.cellSize;
      const ground = data.getGroundElevation(east, north);
      const elevation = peek(outputs.raster)?.[index];
      const overflow = peek(outputs.candidateOverflow)?.[0] ? ' (overflow)' : '';
      const validCount = values.minimumOpacity > 0 ? peek(outputs.validCount)?.[0] : undefined;
      const coverage =
        validCount === undefined ? '' : ` · ${validCount.toLocaleString('en-US')} valid cells`;
      const surface =
        elevation === undefined
          ? '…'
          : Number.isFinite(elevation)
            ? `${elevation.toFixed(1)} m`
            : 'none';
      return {
        glyphs: [{shape: 'crosshair', at: centre}],
        spotlight: {at: centre, radius: 0.52},
        readout: `DSM ${surface}${overflow} · ground model ${ground.toFixed(1)} m${coverage}`
      };
    }
  },
  draw: ({inputs: {grid, cellCount}, outputs, values, extra}) => {
    const current =
      extra?.firstSurfaceOpacity === values.firstSurfaceOpacity &&
      extra.minimumOpacity === values.minimumOpacity;
    // The raster renderer's central differences require four finite samples.
    const hillshade = current && extra.validCount === cellCount ? 0.55 : 0;
    const layers: RunLayer[] = [
      {
        layer: 'raster',
        values: outputs.raster,
        columns: grid.width,
        rows: grid.height,
        ramp: 'grey',
        // Fixed 1–500 m on a log scale, giving the lake and lower slopes more contrast.
        range: [0, Math.log2(500)],
        logarithmic: true,
        smoothing: true,
        hillshade,
        elevation: 0.08
      }
    ];
    if (current && values.minimumOpacity > 0) {
      layers.push({
        layer: 'text',
        labels: [
          {
            text: `${extra.validCount.toLocaleString('en-US')} valid cells`,
            at: [0.03, 0.06],
            space: 'canvas',
            anchor: 'top-left',
            role: 'value'
          }
        ]
      });
    }
    return layers;
  }
});
