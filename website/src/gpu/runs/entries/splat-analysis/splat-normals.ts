// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatNormals shows which way the surface faces on a north-up map of the synthetic survey.
// Compare normals blended from the splats' shortest axes with normals estimated from adjacent
// samples of a real GPUSplatDepth raster. Both are drawn in scene space, with one channel per axis.

import {
  getGPUSplatDepthParameterValues,
  getGPUSplatNormalsParameterValues,
  GPUSplatDepth,
  GPUSplatNormals
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {getSplatCellCentre, getSplatPixel} from './_lib/display';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatMapCamera,
  getSplatMapGrid,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {parameters} from './splat-normals.parameters';

const DEGREES_PER_RADIAN = 180 / Math.PI;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic survey. RGB encodes east, north and up. Probe slope and downslope aspect.',
  createInputs: ({aspect, world}) => {
    const data = createSplatSceneData(aspect);
    return {data, world, grid: getSplatMapGrid(data)};
  },
  build(builder, {data, grid}, values) {
    const {scene} = uploadSplatScene(builder, data);
    const {width, height} = grid;
    const frame = addSplatFrame(builder, {
      id: 'frame',
      scene,
      cameraKind: 'orthographic',
      pairsPerRow: 8,
      width,
      height
    });
    frame.writeCamera(getSplatMapCamera(data, grid));

    const pixelCount = width * height;
    const normals = builder.allocate('normals', 'float32x3', pixelCount);
    const validity = builder.allocate('normal-validity', 'uint32', pixelCount);
    const status = allocateSplatStatus(builder, 'normals', ['candidateOverflow']);
    const output = {normals: normals.view, validity: validity.view, status: status.views};
    const outputs = {normals, ...status.buffers};
    if (values['method'] === 1) {
      const depth = builder.allocate('expected-depth', 'float32', pixelCount);
      const depthValidity = builder.allocate('depth-validity', 'uint32', pixelCount);
      const depthStatus = allocateSplatStatus(builder, 'depth', ['candidateOverflow']);
      const settings = builder.upload(
        'depth-settings',
        'float32',
        getGPUSplatDepthParameterValues()
      );
      const producer = new GPUSplatDepth({
        frame: frame.port,
        parameters: settings.view,
        output: {
          expected: {depth: depth.view, validity: depthValidity.view},
          status: depthStatus.views
        }
      });
      builder.graph.add(producer);
      builder.graph.add(
        new GPUSplatNormals({
          method: 'depth',
          space: 'scene',
          depthRaster: producer.port.expected,
          output
        })
      );
      return {
        outputs,
        update: current =>
          settings.write(
            getGPUSplatDepthParameterValues({minimumOpacity: current['minimumOpacity']})
          )
      };
    }

    const settings = builder.upload(
      'normal-settings',
      'float32',
      getGPUSplatNormalsParameterValues()
    );
    builder.graph.add(
      new GPUSplatNormals({
        method: 'covariance',
        space: 'scene',
        frame: frame.port,
        scene,
        parameters: settings.view,
        output
      })
    );
    return {
      outputs,
      update: current =>
        settings.write(
          getGPUSplatNormalsParameterValues({minimumOpacity: current['minimumOpacity']})
        )
    };
  },
  rebuildOn: ['method'],
  buildCache: 2,
  interaction: {
    kind: 'probe',
    hint: 'probe surface slope',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const {grid, world} = inputs;
      const {column, row, index} = getSplatPixel(grid, world, pointer.x, pointer.y);
      const at = getSplatCellCentre(grid, world, column, row);
      const normals = peek(outputs.normals);
      const loss = peek(outputs.candidateOverflow)?.[0] ? ' (overflow)' : '';
      const glyphs = [{shape: 'crosshair', at, size: 6}] as const;
      if (!normals) return {glyphs, readout: `normal …${loss}`};

      const east = normals[index * 3];
      const north = normals[index * 3 + 1];
      const up = normals[index * 3 + 2];
      const horizontal = Math.hypot(east, north);
      if (horizontal === 0 && up === 0) return {glyphs, readout: `normal unavailable${loss}`};

      // Orient the plane's normal upward to report a downslope bearing clockwise from north.
      const sign = up < 0 ? -1 : 1;
      const slope = Math.round(Math.atan2(horizontal, Math.abs(up)) * DEGREES_PER_RADIAN);
      const bearing = Math.round(Math.atan2(sign * east, sign * north) * DEGREES_PER_RADIAN);
      const aspect = horizontal < 1e-6 ? 'flat' : `${(bearing + 360) % 360}°`;
      return {glyphs, readout: `slope ${slope}°${loss} · aspect ${aspect}`};
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'image',
      colors: outputs.normals,
      encoding: 'normal',
      columns: inputs.grid.width,
      rows: inputs.grid.height
    }
  ]
});
