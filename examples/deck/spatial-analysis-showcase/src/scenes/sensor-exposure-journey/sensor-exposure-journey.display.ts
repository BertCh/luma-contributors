// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM, type Color, type Layer} from '@deck.gl/core';
import {PathLayer, PolygonLayer, ScatterplotLayer} from '@deck.gl/layers';
import type {SceneContext, SceneInstance} from '../scene';
import type {SensorExposureLayer} from './sensor-exposure-data';
import {runSensorExposureJourney} from './sensor-exposure-journey.compute';
import {
  SENSOR_EXPOSURE_COLOR_EXTENT,
  SENSOR_EXPOSURE_HIGH_COLOR,
  SENSOR_EXPOSURE_LOW_COLOR,
  SENSOR_EXPOSURE_MISSING_COLOR,
  SENSOR_EXPOSURE_STATION_COLOR
} from './sensor-exposure-style';

// Drawing adapter for the showcase map near the equator. All analysis stays in the local metre frame.
const DEGREES_PER_METER = 0.000009;

function toDisplayPosition([east, north]: [number, number]): [number, number] {
  return [east * DEGREES_PER_METER, north * DEGREES_PER_METER];
}

function getExposureColor(value: number): Color {
  if (!Number.isFinite(value)) return [...SENSOR_EXPOSURE_MISSING_COLOR];
  const [minimum, maximum] = SENSOR_EXPOSURE_COLOR_EXTENT;
  const fraction = Math.max(0, Math.min(1, (value - minimum) / (maximum - minimum)));
  return [
    Math.round(
      SENSOR_EXPOSURE_LOW_COLOR[0] +
        fraction * (SENSOR_EXPOSURE_HIGH_COLOR[0] - SENSOR_EXPOSURE_LOW_COLOR[0])
    ),
    Math.round(
      SENSOR_EXPOSURE_LOW_COLOR[1] +
        fraction * (SENSOR_EXPOSURE_HIGH_COLOR[1] - SENSOR_EXPOSURE_LOW_COLOR[1])
    ),
    Math.round(
      SENSOR_EXPOSURE_LOW_COLOR[2] +
        fraction * (SENSOR_EXPOSURE_HIGH_COLOR[2] - SENSOR_EXPOSURE_LOW_COLOR[2])
    )
  ];
}

export async function createSensorExposureJourney(
  context: SceneContext<{layer: SensorExposureLayer}>
): Promise<SceneInstance<{layer: SensorExposureLayer}>> {
  context.setStatus('Mapping station rows and computing exposure');
  const {fixture, prediction, zones, inequality} = await runSensorExposureJourney(
    context.device,
    context.signal
  );
  const {grid, zoneNames} = fixture;
  const cells = fixture.cells.map(({zone, polygon}, index) => ({
    zone,
    index,
    polygon: polygon.map(toDisplayPosition)
  }));
  const boundaries: [number, number][][] = [];
  for (const {index, zone, polygon} of cells) {
    if (index % grid.width < grid.width - 1 && zone !== cells[index + 1].zone) {
      boundaries.push([polygon[1], polygon[2]]);
    }
    if (index + grid.width < cells.length && zone !== cells[index + grid.width].zone) {
      boundaries.push([polygon[2], polygon[3]]);
    }
  }
  const stations = fixture.stationPositions.map(toDisplayPosition);
  const covered = zones.coveredPopulation.reduce((sum, population) => sum + population, 0);
  const total = zones.totalPopulation.reduce((sum, population) => sum + population, 0);
  let options = context.options;

  context.setReadout('predictionTime', `${fixture.predictionTime} Unix seconds`);
  context.setReadout('coverage', `${covered} / ${total}`);
  context.setReadout(
    'gini',
    Number.isFinite(inequality.gini) ? inequality.gini.toFixed(4) : 'Unavailable'
  );
  context.setStatus('');

  return {
    getCompiledGraphs: () => [],
    encode() {},
    destroy() {},
    setOption(_optionId, _value, state) {
      options = state;
      context.requestLayers();
    },
    getLayers(): Layer[] {
      const {layer} = options;
      const coordinateSystem = COORDINATE_SYSTEM.LNGLAT;
      const overlay = {depthCompare: 'always', depthWriteEnabled: false} as const;
      return [
        new PolygonLayer<(typeof cells)[number]>({
          id: 'sensor-exposure-cells',
          coordinateSystem,
          data: cells,
          getPolygon: cell => cell.polygon,
          getFillColor: ({zone, index}) => {
            if (!prediction.validity[index]) return [...SENSOR_EXPOSURE_MISSING_COLOR];
            return getExposureColor(
              layer === 'prediction' ? prediction.values[index] : zones.mean[zone]
            );
          },
          getLineColor: [255, 255, 255, 230],
          lineWidthMinPixels: 1,
          updateTriggers: {getFillColor: [layer]}
        }),
        new PathLayer<(typeof boundaries)[number]>({
          id: 'sensor-exposure-zone-boundaries',
          coordinateSystem,
          data: boundaries,
          getPath: path => path,
          getColor: [35, 50, 55],
          widthMinPixels: 2,
          parameters: overlay
        }),
        new ScatterplotLayer<(typeof stations)[number]>({
          id: 'sensor-exposure-stations',
          coordinateSystem,
          data: stations,
          getPosition: position => position,
          getRadius: 6,
          radiusUnits: 'pixels',
          getFillColor: [...SENSOR_EXPOSURE_STATION_COLOR],
          parameters: overlay
        })
      ];
    },
    getTooltip({coordinate}) {
      if (!coordinate) return null;
      const displayCellSize = grid.cellSize * DEGREES_PER_METER;
      const column = Math.floor(coordinate[0] / displayCellSize);
      const row = Math.floor(coordinate[1] / displayCellSize);
      if (column < 0 || column >= grid.width || row < 0 || row >= grid.height) return null;
      const index = row * grid.width + column;
      const {zone, population} = fixture.cells[index];
      const cellReading = prediction.validity[index]
        ? `${prediction.values[index].toFixed(2)} µg/m³ · variance ${prediction.variance[index].toFixed(2)} (µg/m³)²`
        : 'No usable cell prediction';
      const coverage = `${zones.coveredPopulation[zone]} / ${zones.totalPopulation[zone]} residents covered in zone`;
      const zoneReading = Number.isFinite(zones.mean[zone])
        ? `Zone mean ${zones.mean[zone].toFixed(2)} µg/m³`
        : 'Zone mean unavailable';
      return `${zoneNames[zone]} · ${population} residents in cell · ${cellReading} · ${zoneReading} · ${coverage}`;
    }
  };
}
