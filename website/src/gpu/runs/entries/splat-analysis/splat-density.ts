// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatDensity in an oblique view of the mountain. Mark color and size show the Gaussian
// field at each centre, so the bodies of the forest patches stand out against the terrain.

import {
  getGPUSplatCameraParameterValues,
  getGPUSplatDensityParameterValues,
  GPUSplatDensity
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addSplatViewPoints, getSplatViewPosition} from './_lib/display';
import {
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  uploadSplatScene
} from './_lib/graph';
import {
  addFieldSplatNeighbors,
  createFieldSplatScene,
  getFieldForestReferenceRow
} from './_lib/splat-overlap-support';
import {DEFAULT_DENSITY_RADIUS, parameters} from './splat-density.parameters';

const MAXIMUM_DISPLAY_FIELD = 1.6;

function createInputs({aspect, world}: {aspect: number; world: {width: number; height: number}}) {
  const data = createFieldSplatScene(aspect);
  const size = getSplatImageSize(aspect);
  const camera = getSplatOrbitCamera(data, size);
  const referenceRow = getFieldForestReferenceRow(data, 32, -131);
  const referencePoint = [
    data.positions[referenceRow * 3],
    data.positions[referenceRow * 3 + 1],
    data.positions[referenceRow * 3 + 2]
  ] as const;
  const marker = getSplatViewPosition(camera, size, world, referencePoint);
  const depth =
    camera.viewMatrix[2] * referencePoint[0] +
    camera.viewMatrix[6] * referencePoint[1] +
    camera.viewMatrix[10] * referencePoint[2] +
    camera.viewMatrix[14];
  const markerScale = (camera.focalLength[1] * world.height) / (depth * size.height);
  return {data, size, camera, world, referenceRow, marker, markerScale};
}

type Outputs = {
  positions: RunBuffer<'float32x2'>;
  field: RunBuffer<'float32'>;
  candidateOverflow: RunBuffer<'uint32'>;
  invalidCount: RunBuffer<'uint32'>;
};

export default defineOperationRun<ReturnType<typeof createInputs>, Outputs>({
  parameters,
  caption:
    'Field strength at each retained centre in a thinned synthetic survey, using only retained ' +
    'splats. Color goes from blue to red as the field increases. Size and color reach their ' +
    `maximum at a field of ${MAXIMUM_DISPLAY_FIELD}. The ring shows the radius at a forest splat.`,
  createInputs,
  build(builder, {data, size, camera, world}) {
    const scene = uploadSplatScene(builder, data);
    const {neighbors, writeRadius} = addFieldSplatNeighbors(
      builder,
      scene.positions,
      data,
      DEFAULT_DENSITY_RADIUS
    );
    const settings = builder.upload(
      'density-settings',
      'float32',
      getGPUSplatDensityParameterValues({radius: 'neighbors'}, neighbors.capacity)
    );
    const field = builder.allocate('field-densities', 'float32', data.count);
    const status = allocateSplatStatus(builder, 'density', ['candidateOverflow', 'invalidCount']);
    builder.graph.add(
      new GPUSplatDensity({
        scene: scene.scene,
        neighbors,
        parameters: settings.view,
        output: {
          fieldDensities: field.view,
          neighborDensities: builder.allocate('neighbor-densities', 'float32', data.count).view,
          supportCounts: builder.allocate('support-counts', 'uint32', data.count).view,
          rowStatus: builder.allocate('density-row-status', 'uint32', data.count).view,
          status: status.views
        }
      })
    );
    const cameraParameters = builder.upload(
      'density-camera',
      'float32',
      getGPUSplatCameraParameterValues(camera)
    );
    const {positions} = addSplatViewPoints(
      builder,
      'density-view',
      scene.positions,
      cameraParameters,
      size,
      world
    );
    return {
      outputs: {positions, field, ...status.buffers},
      update: current => {
        writeRadius(current['radius']);
        settings.write(
          getGPUSplatDensityParameterValues(
            {radius: 'neighbors', includeSelf: current['includeSelf'] === 1},
            neighbors.capacity
          )
        );
      }
    };
  },
  interaction: bindAxes<ReturnType<typeof createInputs>, Outputs>(parameters, {
    kind: 'pad',
    hint: 'vary radius and self',
    x: 'radius',
    y: 'includeSelf',
    decorate(values, _pointer, {inputs, outputs, peek}) {
      const field = peek(outputs.field)?.[inputs.referenceRow];
      const overflow = peek(outputs.candidateOverflow)?.[0];
      const invalid = peek(outputs.invalidCount)?.[0];
      const loss = overflow ? ' (overflow)' : '';
      const invalidRows = invalid ? ` · ${invalid} invalid` : '';
      return {
        glyphs: inputs.marker
          ? [{shape: 'ring', at: inputs.marker, radius: values['radius'] * inputs.markerScale}]
          : [],
        readout:
          `radius ${values['radius']} m${loss} · fieldDensities ${field?.toFixed(2) ?? '…'}` +
          ` · includeSelf ${values['includeSelf'] === 1}${invalidRows}`
      };
    }
  }),
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.positions, radius: 1.2, alpha: 0.55},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.field,
      ramp: 'diverging',
      range: [0, MAXIMUM_DISPLAY_FIELD],
      radius: 4.4,
      sizeByValue: true
    }
  ]
});
