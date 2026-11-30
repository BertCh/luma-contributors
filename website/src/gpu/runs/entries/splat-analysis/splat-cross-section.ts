// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// An east-west plane through the synthetic mountain shows the relief and structures it cuts.
// GPUSplatCrossSection samples the field on that plane. The pointer moves the slice camera.

import {
  getGPUSplatCrossSectionParameterValues,
  getSplatVerticalSectionCamera,
  GPUSplatCrossSection
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {addSplatMaskedRaster, getSplatPixel} from './_lib/display';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatImageSize,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {
  addSectionImage,
  addSectionProbe,
  SECTION_PROBE_HEADER_LENGTH
} from './_lib/splat-cross-section-support';
import {parameters} from './splat-cross-section.parameters';

const PIXEL_SIZE = 3.5;
const TOP_ELEVATION = 550;
const NORTH_SPAN = 600;
const DENSITY_COLOR_LIMIT = 2;

export default defineOperationRun({
  parameters,
  caption:
    'Move an east–west plane through the synthetic mountain. ' +
    'Field density colors saturate at 2. Switch to colors to see the scene attributes.',
  createInputs({aspect}) {
    const data = createSplatSceneData(aspect);
    const size = getSplatImageSize(aspect);
    // Align one column centre with a mast leg while keeping the view centred on the mountain.
    const mastEast = data.summit[0] - 0.625;
    const mastColumn = Math.floor(size.width / 2 + mastEast / PIXEL_SIZE);
    const west = mastEast - (mastColumn + 0.5) * PIXEL_SIZE;
    const restNorth = data.summit[1] - 0.65;
    return {data, size, west, restNorth, north: restNorth};
  },
  build(builder, inputs) {
    const {data, size, west} = inputs;
    const scene = uploadSplatScene(builder, data);
    const frame = addSplatFrame(builder, {
      id: 'section-frame',
      scene: scene.scene,
      cameraKind: 'slice',
      ...size,
      pairsPerRow: 9
    });
    const pixelCount = size.width * size.height;
    const settings = builder.upload(
      'section-settings',
      'float32',
      getGPUSplatCrossSectionParameterValues()
    );
    const fieldDensity = builder.allocate('section-density', 'float32', pixelCount);
    const occupancy = builder.allocate('section-occupancy', 'float32', pixelCount);
    const validity = builder.allocate('section-validity', 'uint32', pixelCount);
    const colors = builder.allocate('section-colors', 'float32x4', pixelCount);
    const status = allocateSplatStatus(builder, 'section', ['candidateOverflow']);
    builder.graph.add(
      new GPUSplatCrossSection({
        frame: frame.port,
        scene: scene.scene,
        parameters: settings.view,
        maximumTileSplats: data.count,
        output: {
          fieldDensity: fieldDensity.view,
          occupancy: occupancy.view,
          validity: validity.view,
          colors: colors.view,
          status: status.views
        }
      })
    );

    const image = addSectionImage(builder, colors);
    const density = addSplatMaskedRaster(
      builder,
      'section-density-display',
      fieldDensity,
      validity
    );
    const probe = addSectionProbe(
      builder,
      density,
      frame.cameraParameters,
      settings,
      status.buffers.candidateOverflow
    );
    return {
      outputs: {image, density, probe},
      update(current) {
        const {north} = inputs;
        frame.writeCamera(
          getSplatVerticalSectionCamera({
            start: [west, north],
            end: [west + size.width * PIXEL_SIZE, north],
            topElevation: TOP_ELEVATION,
            bottomElevation: TOP_ELEVATION - size.height * PIXEL_SIZE,
            pixelSize: PIXEL_SIZE
          }).camera
        );
        settings.write(
          getGPUSplatCrossSectionParameterValues({
            minimumAlpha: current.minimumAlpha / 255,
            minimumOpacity: current.minimumOpacity / 255
          })
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the section',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const north = inputs.restNorth + 2 * Math.round(((0.5 - pointer.unitY) * NORTH_SPAN) / 2);
      const rerun = north !== inputs.north;
      inputs.north = north;
      const {column, row, index} = getSplatPixel(inputs.size, world, pointer.x, pointer.y);
      const east = inputs.west + (column + 0.5) * PIXEL_SIZE;
      const elevation = TOP_ELEVATION - (row + 0.5) * PIXEL_SIZE;
      const result = peek(outputs.probe);
      const current =
        result?.[0] === Math.fround(north) &&
        result[1] === Math.fround(values.minimumAlpha / 255) &&
        result[2] === Math.fround(values.minimumOpacity / 255);
      const density = current ? result[SECTION_PROBE_HEADER_LENGTH + index] : undefined;
      const overflow = current && result[3] ? ' (overflow)' : '';
      const intersection =
        density === undefined
          ? 'sampling…'
          : Number.isFinite(density)
            ? `fieldDensity ${density.toFixed(2)}`
            : 'no intersection';
      const location = `east ${east.toFixed(0)} m · ${elevation.toFixed(0)} m up`;
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `north ${north.toFixed(0)} m${overflow} · ${intersection} · ${location}`
      };
    }
  },
  draw: ({inputs, outputs, values, theme}) => {
    const shape = {columns: inputs.size.width, rows: inputs.size.height};
    return values.output === 1
      ? [{...shape, layer: 'image', colors: outputs.image, smoothing: true}]
      : [
          {
            ...shape,
            layer: 'raster',
            values: outputs.density,
            // Skip the near-background half of the ramp so thin slices read in either theme.
            range: [-DENSITY_COLOR_LIMIT, DENSITY_COLOR_LIMIT]
          },
          {
            layer: 'text',
            ...createLegend({
              title: 'Field density',
              entries: [{label: '≥2', swatch: theme.ramp[theme.ramp.length - 1]}]
            })
          }
        ];
  }
});
