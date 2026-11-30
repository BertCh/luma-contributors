// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// First returns from a rotating scanner on the synthetic mountain. The map shows where
// returns land and how far they travelled. Gaps move as the scanner's pose changes.

import {
  getGPUSplatLiDARRayCount,
  getGPUSplatSimulateLiDARParameterValues,
  GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH,
  GPUSplatSimulateLiDAR
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {addSplatMapPoints} from './_lib/display';
import {allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {createSplatSceneData, getMapOfWorld, getWorldOfMap} from './_lib/scene';
import {
  addLiDARRangeBands,
  addLiDARRayGrid,
  createLiDARContext,
  LIDAR_RANGE_KEY
} from './_lib/splat-simulate-lidar-support';
import {parameters} from './splat-simulate-lidar.parameters';

const SCAN = {pattern: 'spinning', channelCount: 16, azimuthStepCount: 240} as const;
const SCANNER_HEIGHT = 12;
const MAXIMUM_RANGE = 1000;
const RANGE_LEGEND = createLegend({entries: LIDAR_RANGE_KEY});

export default defineOperationRun({
  parameters,
  caption:
    'First returns by range on a synthetic mountain survey. ' +
    'Purple marks returns at 400 m or more. ' +
    'The crosshair marks the scanner 12 m above ground, and neutral dots mark the three huts.',
  createInputs: ({aspect}) => {
    const data = createSplatSceneData(aspect);
    const context = createLiDARContext(data, aspect);
    const scanner: [number, number] = [Math.max(-220, 20 - context.map.extent.halfEast), -275];
    return {data, scanner, ...context};
  },
  build(builder, inputs) {
    const {scene} = uploadSplatScene(builder, inputs.data);
    const rayGrid = addLiDARRayGrid(builder, scene, inputs.data);
    const beamCount = getGPUSplatLiDARRayCount(SCAN);
    const ranges = builder.allocate('first-ranges', 'float32', beamCount);
    const positions = builder.allocate('first-positions', 'float32x3', beamCount);
    const validity = builder.allocate('first-validity', 'uint32', beamCount);
    const status = allocateSplatStatus(builder, 'scan', ['firstReturnCount', 'candidateOverflow']);
    const settings = builder.allocate(
      'scan-settings',
      'float32',
      GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH
    );
    builder.graph.add(
      new GPUSplatSimulateLiDAR({
        ...SCAN,
        scene,
        rayGrid: rayGrid.port,
        parameters: settings.view,
        maximumRayCells: 128,
        maximumCellSplats: 320,
        maximumCellResponses: 96,
        output: {
          ranges: ranges.view,
          positions: positions.view,
          intensities: builder.allocate('first-intensities', 'float32', beamCount).view,
          returnCounts: builder.allocate('return-layers', 'uint32', beamCount).view,
          validity: validity.view,
          status: status.views
        }
      })
    );
    const points = addSplatMapPoints(builder, 'first-returns', inputs.map, positions, validity);
    const rangeBands = addLiDARRangeBands(builder, ranges, validity);
    const terrain = builder.upload('terrain-context', 'float32', inputs.elevations);
    const huts = builder.upload('hut-context', 'float32x2', inputs.huts);
    return {
      outputs: {terrain, huts, points: points.positions, rangeBands, beamCount, ...status.buffers},
      update: current => {
        const [east, north] = inputs.scanner;
        const up = inputs.data.getGroundElevation(east, north) + SCANNER_HEIGHT;
        settings.write(
          getGPUSplatSimulateLiDARParameterValues({
            pattern: SCAN.pattern,
            sensorToSceneMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, east, north, up, 1],
            minimumElevationDegrees: -24,
            maximumElevationDegrees: current.maximumElevationDegrees,
            azimuthStartDegrees: 0,
            azimuthEndDegrees: 360,
            minimumRange: current.minimumRange,
            maximumRange: MAXIMUM_RANGE,
            firstSurfaceOpacity: current.firstSurfaceOpacity
          })
        );
        rayGrid.beginFrame();
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the scanner',
    rest({inputs, world}) {
      const [x, y] = getWorldOfMap(inputs.map, ...inputs.scanner);
      return [x / world.width, 1 - y / world.height];
    },
    resolve(pointer, {inputs, outputs, peek}) {
      const [east, north] = getMapOfWorld(inputs.map, pointer.x, pointer.y).map(Math.round);
      const rerun = east !== inputs.scanner[0] || north !== inputs.scanner[1];
      inputs.scanner = [east, north];
      const firstReturnCount = peek(outputs.firstReturnCount)?.[0];
      const candidateOverflow = peek(outputs.candidateOverflow)?.[0];
      const loss =
        candidateOverflow === undefined ? '(loss ?) ' : candidateOverflow ? '(loss) ' : '';
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: getWorldOfMap(inputs.map, east, north), size: 7}],
        readout:
          `${loss}firstReturnCount ${firstReturnCount ?? '…'}/${outputs.beamCount}` +
          ` · ${east} m east, ${north} m north`
      };
    }
  },
  draw: ({inputs, outputs, theme}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.terrain,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      range: [0, 500],
      hillshade: 0.7,
      elevation: 0.1
    },
    {
      layer: 'dots',
      context: true,
      positions: outputs.huts,
      color: [...theme.ink, 0.75],
      radius: 4.5
    },
    {
      layer: 'dots',
      positions: outputs.points,
      values: outputs.rangeBands,
      range: [0, LIDAR_RANGE_KEY.length - 1],
      categories: LIDAR_RANGE_KEY.map(({swatch}) => theme.categories[swatch]),
      radius: 2.9
    },
    {layer: 'text', ...RANGE_LEGEND}
  ]
});
