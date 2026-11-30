// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatAttributeRaster composites the synthetic survey's colors through a perspective frame.
// Switching to dominantSemanticIds shows the class of the splat with the largest blending weight
// at each pixel. The pointer flies the camera using the frame's per-frame camera parameters.

import {
  getGPUSplatAttributeRasterParameterValues,
  GPUSplatAttributeRaster
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  SPLAT_DEFAULT_ORBIT,
  uploadSplatScene,
  type SplatOrbit
} from './_lib/graph';
import {createSplatSceneData, SPLAT_CLASS_COLORS, SPLAT_CLASS_NAMES} from './_lib/scene';
import {parameters} from './splat-attribute-raster.parameters';

const CLASS_LEGEND = createLegend({
  entries: SPLAT_CLASS_NAMES.map((label, index) => ({label, swatch: SPLAT_CLASS_COLORS[index]}))
});

export default defineOperationRun({
  parameters,
  caption: 'Synthetic mountain survey in color or by dominant class. Move the pointer to orbit.',
  createInputs: ({aspect}) => ({
    data: createSplatSceneData(aspect),
    size: getSplatImageSize(aspect),
    orbit: {...SPLAT_DEFAULT_ORBIT} as SplatOrbit
  }),
  build(builder, inputs) {
    const {data, size} = inputs;
    const {scene} = uploadSplatScene(builder, data);
    const frame = addSplatFrame(builder, {
      id: 'frame',
      scene,
      cameraKind: 'perspective',
      pairsPerRow: 8,
      ...size
    });
    const pixelCount = size.width * size.height;
    const settings = builder.upload(
      'attribute-settings',
      'float32',
      getGPUSplatAttributeRasterParameterValues()
    );
    const colors = builder.allocate('blended-colors', 'float32x4', pixelCount);
    const semanticIds = builder.allocate('dominant-classes', 'uint32', pixelCount);
    const validity = builder.allocate('attribute-validity', 'uint32', pixelCount);
    const status = allocateSplatStatus(builder, 'attribute', ['candidateOverflow']);
    builder.graph.add(
      new GPUSplatAttributeRaster({
        frame: frame.port,
        scene: {semanticIds: scene.semanticIds},
        attribute: scene.colors,
        components: 4,
        normalization: 'none',
        parameters: settings.view,
        output: {
          values: colors.view,
          dominantSemanticIds: semanticIds.view,
          validity: validity.view,
          status: status.views
        }
      })
    );
    return {
      outputs: {colors, semanticIds, ...status.buffers},
      update(current) {
        frame.writeCamera(getSplatOrbitCamera(data, size, inputs.orbit));
        settings.write(
          getGPUSplatAttributeRasterParameterValues({
            minimumAlpha: current.minimumAlpha,
            minimumOpacity: current.minimumOpacity
          })
        );
      }
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'fly the camera',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const bearing = SPLAT_DEFAULT_ORBIT.bearing + (pointer.unitX - 0.5) * 150;
      const elevation = SPLAT_DEFAULT_ORBIT.elevation + (0.5 - pointer.unitY) * 36;
      const rerun = bearing !== inputs.orbit.bearing || elevation !== inputs.orbit.elevation;
      inputs.orbit = {bearing, elevation};
      const loss = peek(outputs.candidateOverflow)?.[0] ? ' (overflow)' : '';
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y], size: 6}],
        readout: `bearing ${Math.round(bearing)}°${loss} · elevation ${Math.round(elevation)}°`
      };
    }
  },
  draw: ({inputs, outputs, values}) => {
    const dimensions = {columns: inputs.size.width, rows: inputs.size.height};
    return values.output === 1
      ? [
          {
            layer: 'raster',
            values: outputs.semanticIds,
            ...dimensions,
            ramp: 'categorical',
            range: [0, SPLAT_CLASS_NAMES.length - 1],
            categories: SPLAT_CLASS_COLORS
          },
          {layer: 'text', ...CLASS_LEGEND}
        ]
      : [{layer: 'image', colors: outputs.colors, ...dimensions}];
  }
});
