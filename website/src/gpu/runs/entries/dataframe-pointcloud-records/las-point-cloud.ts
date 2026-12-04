// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {LASColumnLoader, LASWriter} from '@loaders.gl/pointclouds/las/bundled';
import {
  getGPUPointCloudSurfacesParameterValues,
  GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH,
  GPUPointCloudSurfaces,
  LASPointCloud
} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell} from '../../pick';
import {parameters} from './las-point-cloud.parameters';

const ORIGIN: [number, number, number] = [800_000, 4_500_000, 120];
const SURVEY_WIDTH = 48;
const SURVEY_HEIGHT = 36;
const GROUND_CLASSES = [2, 1] as const;

function createSurvey(): LASPointCloud {
  const pointCount = SURVEY_WIDTH * SURVEY_HEIGHT * 2;
  const positions = new Float64Array(pointCount * 3);
  const classifications = new Uint8Array(pointCount);
  // As in the composition spec, generate LAS 1.2 with binary-fraction scales and large offsets.
  for (let row = 0; row < SURVEY_HEIGHT; row++) {
    for (let column = 0; column < SURVEY_WIDTH; column++) {
      const point = 2 * (row * SURVEY_WIDTH + column);
      const easting = ORIGIN[0] - SURVEY_WIDTH / 2 + column + 0.375;
      const northing = ORIGIN[1] - SURVEY_HEIGHT / 2 + row + 0.375;
      const elevation = ORIGIN[2] + 3 + 1.6 * Math.sin(column / 7 + row / 9) + Math.cos(row / 5);
      const ridge = 9 * Math.exp(-((column - 13 - row * 0.45) ** 2) / 42);
      positions.set([easting, northing, elevation], point * 3);
      positions.set([easting + 0.25, northing + 0.25, elevation + 0.75 + ridge], (point + 1) * 3);
      classifications.set(GROUND_CLASSES, point);
    }
  }
  const bytes = LASWriter.encodeSync(
    {
      schema: {fields: [], metadata: {}},
      topology: 'point-list',
      mode: 0,
      attributes: {
        POSITION: {value: positions, size: 3},
        classification: {value: classifications, size: 1}
      }
    },
    {
      las: {
        version: '1.2',
        pointDataRecordFormat: 1,
        scale: [1 / 1024, 1 / 512, 1 / 256],
        offset: ORIGIN
      }
    }
  );
  const source = LASColumnLoader.parseSync(bytes, {
    las: {shape: 'arrow', fp64: true, columns: ['classification']}
  });
  return new LASPointCloud(source, {
    origin: ORIGIN,
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters',
      axisMetersPerUnit: [1, 1, 1]
    }
  });
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['cellSize'],
  caption:
    'A synthetic LAS survey feeds GPU surfaces. Swipe between all returns and selected ground.',
  createInputs: ({world}) => {
    const fit = 0.9 * Math.min(world.width / SURVEY_WIDTH, world.height / SURVEY_HEIGHT);
    const width = (SURVEY_WIDTH * fit) / world.width;
    const height = (SURVEY_HEIGHT * fit) / world.height;
    return {
      cloud: createSurvey(),
      panel: [(1 - width) / 2, (1 - height) / 2, (1 + width) / 2, (1 + height) / 2] as const
    };
  },
  build(builder, {cloud}, values) {
    const {cellSize} = values;
    const width = SURVEY_WIDTH / cellSize;
    const height = SURVEY_HEIGHT / cellSize;
    const views = cloud.addToGraph(builder.graph, {
      positions: builder.allocate('las-positions', 'float32x3', cloud.pointCount).view,
      sourceRows: builder.allocate('las-source-rows', 'uint32', cloud.pointCount).view,
      classifications: builder.allocate('las-classes', 'uint32', cloud.pointCount).view
    });
    if (!views.classifications)
      throw new Error('The synthetic LAS survey must include classification.');
    const cellCount = width * height;
    const terrain = builder.allocate('terrain', 'float32', cellCount);
    const surface = builder.allocate('surface', 'float32', cellCount);
    const canopy = builder.allocate('canopy', 'float32', cellCount);
    const surfaceParameters = builder.allocate(
      'surface-parameters',
      'uint32',
      GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH
    );
    builder.graph.add(
      new GPUPointCloudSurfaces({
        positions: views.positions,
        classifications: views.classifications,
        parameters: surfaceParameters.view,
        grid: {
          origin: [-SURVEY_WIDTH / 2, -SURVEY_HEIGHT / 2],
          cellSize,
          width,
          height,
          rowDirection: 'south'
        },
        output: {
          terrain: terrain.view,
          surface: surface.view,
          canopy: canopy.view,
          coverage: builder.allocate('coverage', 'uint32', cellCount).view
        }
      })
    );
    return {
      outputs: {terrain, surface, canopy, width, height},
      update: current =>
        surfaceParameters.write(
          getGPUPointCloudSurfacesParameterValues({
            groundClass: GROUND_CLASSES[current.groundClass]
          })
        )
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'swipe surface and terrain',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const [left, bottom, right, top] = inputs.panel;
      const cell = getRasterCell(
        outputs.width,
        outputs.height,
        [left * world.width, bottom * world.height, right * world.width, top * world.height],
        pointer.x,
        pointer.y
      );
      const height = peek(outputs.canopy)?.[cell.index];
      return {
        curtain: pointer.x,
        glyphs: [{shape: 'curtain', x: pointer.x}],
        readout:
          cell.isInside && height !== undefined
            ? `Surface − terrain ${height.toFixed(2)} m`
            : 'Swipe surface and terrain'
      };
    }
  },
  draw: ({inputs, outputs, interaction, world}) => {
    const curtain = interaction.curtain ?? world.width / 2;
    const look = {
      layer: 'raster' as const,
      columns: outputs.width,
      rows: outputs.height,
      panel: inputs.panel,
      range: [0, 15] as const
    };
    return [
      {...look, values: outputs.surface, clip: {side: 'left', x: curtain}},
      {...look, values: outputs.terrain, clip: {side: 'right', x: curtain}}
    ];
  }
});
