// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatElevationProfile measures first-surface elevation under the stations on an east–west
// transect. Moving it north or south rewrites station XY without rebuilding the nadir frame.

import {
  getGPUSplatElevationProfileGridBounds,
  getGPUSplatElevationProfileParameterValues,
  GPU_SPLAT_ELEVATION_PROFILE_STATUS,
  GPUSplatElevationProfile
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {clamp} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatMapCamera,
  getSplatMapGrid,
  uploadSplatScene
} from './_lib/graph';
import {
  addProfileDisplay,
  createProfileInputs,
  getInsetPosition,
  getProfileElevationRange,
  PROFILE_ELEVATION_RANGE,
  PROFILE_PROBE_HEADER_LENGTH,
  PROFILE_RECTANGLE,
  PROFILE_STATION_COUNT
} from './_lib/splat-elevation-profile-support';
import {parameters} from './splat-elevation-profile.parameters';

const MAP_ROWS = 96;
const NORTH_SPAN = 820;

export default defineOperationRun({
  parameters,
  caption:
    'First-surface elevation at each station on a movable east–west transect. ' +
    'Returns can include vegetation and structures in the synthetic mountain scene.',
  createInputs: createProfileInputs,
  build(builder, inputs) {
    const {data, stations} = inputs;
    const {scene} = uploadSplatScene(builder, data);
    const grid = getSplatMapGrid(data, MAP_ROWS);
    const frame = addSplatFrame(builder, {
      id: 'profile-frame',
      scene,
      cameraKind: 'orthographic',
      width: grid.width,
      height: grid.height,
      pairsPerRow: 4
    });
    frame.writeCamera(getSplatMapCamera(data, grid));
    const gridBounds = builder.upload(
      'profile-grid-bounds',
      'float32',
      getGPUSplatElevationProfileGridBounds(grid)
    );
    const stationPositions = builder.upload('profile-stations', 'float32x2', stations.positions);
    const settings = builder.upload(
      'profile-settings',
      'float32',
      getGPUSplatElevationProfileParameterValues()
    );
    const elevations = builder.allocate('profile-elevations', 'float32', PROFILE_STATION_COUNT);
    const opacity = builder.allocate('profile-opacity', 'float32', PROFILE_STATION_COUNT);
    const dispersion = builder.allocate('profile-dispersion', 'float32', PROFILE_STATION_COUNT);
    const rowStatus = builder.allocate('profile-row-status', 'uint32', PROFILE_STATION_COUNT);
    const status = allocateSplatStatus(builder, 'profile', ['validCount', 'candidateOverflow']);
    builder.graph.add(
      new GPUSplatElevationProfile({
        frame: frame.port,
        scene,
        stations: stationPositions.view,
        gridBounds: gridBounds.view,
        parameters: settings.view,
        output: {
          elevations: elevations.view,
          opacity: opacity.view,
          dispersion: dispersion.view,
          rowStatus: rowStatus.view,
          status: status.views
        }
      })
    );
    const display = addProfileDisplay(builder, {
      elevations,
      rowStatus,
      stations: stationPositions,
      settings,
      ...status.buffers
    });
    return {
      outputs: {
        ...display,
        contextPositions: builder.upload('inset-positions', 'float32x2', inputs.contextPositions),
        contextElevations: builder.upload('inset-elevations', 'float32', inputs.contextElevations)
      },
      update(current) {
        settings.write(
          getGPUSplatElevationProfileParameterValues({
            minimumAlpha: current.minimumAlpha / 255,
            firstSurfaceOpacity: current.firstSurfaceOpacity
          })
        );
        stationPositions.write(stations.positions);
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the transect',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const {data, halfWidth, stations} = inputs;
      const north = 2 * Math.round(((0.5 - pointer.unitY) * NORTH_SPAN) / 2);
      const rerun = north !== inputs.north;
      if (rerun) {
        inputs.north = north;
        for (let index = 0; index < PROFILE_STATION_COUNT; index++) {
          stations.positions[2 * index + 1] = north;
        }
      }
      const [left, bottom, right, top] = getChartRectangle(world, PROFILE_RECTANGLE);
      const fraction = (pointer.x - left) / (right - left);
      const index = clamp(
        Math.floor(fraction * PROFILE_STATION_COUNT),
        0,
        PROFILE_STATION_COUNT - 1
      );
      const markerEast = stations.positions[2 * index];
      const markerX = left + ((right - left) * (index + 0.5)) / PROFILE_STATION_COUNT;
      const result = peek(outputs.probe);
      const current =
        result?.[0] === north &&
        result[1] === Math.fround(values.minimumAlpha / 255) &&
        result[2] === Math.fround(values.firstSurfaceOpacity);
      const sampleWord = PROFILE_PROBE_HEADER_LENGTH + 2 * index;
      const code = current ? result[sampleWord + 1] : undefined;
      const elevation = current ? result[sampleWord] : undefined;
      const overflow = current && result[3] ? ' (overflow)' : '';
      const distance = stations.distances[index].toFixed(0);
      const station =
        code === undefined || elevation === undefined
          ? 'sampling…'
          : code === GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID
            ? `elevation ${elevation.toFixed(0)} m at ${distance} m`
            : code === GPU_SPLAT_ELEVATION_PROFILE_STATUS.NO_SURFACE
              ? `no surface at ${distance} m`
              : `status ${code} at ${distance} m`;
      return {
        rerun,
        focus: [current ? result[4] : -1, ...getProfileElevationRange(result)],
        glyphs: [
          {
            shape: 'line',
            from: getInsetPosition(data, world, -halfWidth, north),
            to: getInsetPosition(data, world, halfWidth, north)
          },
          {shape: 'dot', at: getInsetPosition(data, world, markerEast, north)},
          {shape: 'line', from: [markerX, bottom], to: [markerX, top], dashed: true}
        ],
        readout: `north ${north} m${overflow} · ${station}`
      };
    }
  },
  draw: ({inputs, outputs, world, theme, interaction}) => {
    const [validCount, lowerElevation, upperElevation] = Array.isArray(interaction.focus)
      ? interaction.focus
      : [-1, ...PROFILE_ELEVATION_RANGE];
    const elevationRange = [lowerElevation, upperElevation] as const;
    // Pad the axis by half a station spacing so bar centres land on the actual distances.
    const distances = inputs.stations.distances;
    const halfStep = distances[1] / 2;
    const axes = createChartAxes({
      rectangle: getChartRectangle(world, PROFILE_RECTANGLE),
      x: {
        range: [-halfStep, distances[PROFILE_STATION_COUNT - 1] + halfStep],
        title: 'distance (m)'
      },
      y: {
        range: elevationRange,
        ticks: [lowerElevation, 200, 400, 600],
        title: 'elevation (m)'
      },
      references: [{value: 0, label: '0 m'}]
    });
    return [
      {
        layer: 'dots',
        context: true,
        positions: outputs.contextPositions,
        values: outputs.contextElevations,
        range: [0, 300],
        color: [...theme.ink, 0.62],
        radius: 3,
        sizeByValue: true
      },
      {layer: 'text', context: true, rules: inputs.contextBorder},
      {layer: 'text', ...axes.grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.profile,
        range: elevationRange,
        color: [...theme.categories[0], 0.85],
        rectangle: PROFILE_RECTANGLE
      },
      {
        layer: 'text',
        labels:
          validCount === 0
            ? [
                ...(axes.labels ?? []),
                {
                  text: 'No usable surface',
                  at: [0.1 * world.width, 0.62 * world.height],
                  anchor: 'left'
                }
              ]
            : axes.labels,
        rules: axes.rules
      }
    ];
  }
});
