// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM, type Layer} from '@deck.gl/core';
import {PathLayer, PolygonLayer} from '@deck.gl/layers';
import type {SceneContext, SceneInstance} from '../scene';
import {
  getUrbanSunCellBounds,
  getUrbanSunRectangle,
  URBAN_SUN_CANOPY_BOUNDS,
  URBAN_SUN_CELL_COUNT
} from './urban-sun-data';
import {runUrbanSunJourney} from './urban-sun-journey.compute';
import {
  getUrbanSunValueColor,
  projectUrbanSunPosition,
  URBAN_SUN_COLORS,
  type UrbanSunDisplayOptions
} from './urban-sun-style';

function formatExposure(value: {shadowHours: number; insolation: number; skyViewFactor: number}) {
  return `${value.shadowHours.toFixed(2)} h in shadow · ${value.insolation.toFixed(0)} Wh/m² · ${(
    value.skyViewFactor * 100
  ).toFixed(0)}% visible sky`;
}

export async function createUrbanSunJourneyScene(
  context: SceneContext<UrbanSunDisplayOptions>
): Promise<SceneInstance<UrbanSunDisplayOptions>> {
  context.setStatus('Computing surface heights and sun exposure');
  const result = await runUrbanSunJourney(context.device, {signal: context.signal});
  const {raster} = result;
  const cells = Array.from({length: URBAN_SUN_CELL_COUNT}, (_, cell) => ({
    cell,
    polygon: getUrbanSunRectangle(getUrbanSunCellBounds(cell)).map(projectUrbanSunPosition)
  }));
  const roofs = result.roofs.map(roof => ({
    ...roof,
    positions: roof.polygon.map(projectUrbanSunPosition)
  }));
  const streets = result.streets.map(street => ({
    ...street,
    positions: street.path.map(projectUrbanSunPosition)
  }));
  const canopy = getUrbanSunRectangle(URBAN_SUN_CANOPY_BOUNDS).map(projectUrbanSunPosition);
  let options = context.options;
  context.setReadout(
    'daylight',
    `${result.daylightHours.toFixed(2)} h across five sampled intervals`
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
      const {view} = options;
      const coordinateSystem = COORDINATE_SYSTEM.LNGLAT;
      const parameters = {depthCompare: 'always', depthWriteEnabled: false} as const;
      return [
        new PolygonLayer<(typeof cells)[number]>({
          id: 'urban-sun-cells',
          data: cells,
          coordinateSystem,
          parameters,
          pickable: true,
          stroked: false,
          getPolygon: ({polygon}) => polygon,
          getFillColor: ({cell}) => getUrbanSunValueColor(view, raster[view][cell]),
          updateTriggers: {getFillColor: view}
        }),
        new PathLayer<typeof canopy>({
          id: 'urban-sun-canopy',
          data: [canopy],
          coordinateSystem,
          parameters,
          getPath: polygon => polygon,
          getColor: URBAN_SUN_COLORS.canopy,
          widthMinPixels: 3
        }),
        new PolygonLayer<(typeof roofs)[number]>({
          id: 'urban-sun-roofs',
          data: roofs,
          coordinateSystem,
          parameters,
          pickable: true,
          getPolygon: roof => roof.positions,
          getFillColor: roof =>
            view === 'firstSunVisibility'
              ? [0, 0, 0, 0]
              : getUrbanSunValueColor(view, roof[view], 150),
          getLineColor: URBAN_SUN_COLORS.roof,
          lineWidthMinPixels: 3,
          updateTriggers: {getFillColor: view}
        }),
        new PathLayer<(typeof streets)[number]>({
          id: 'urban-sun-street-outline',
          data: streets,
          coordinateSystem,
          parameters,
          getPath: street => street.positions,
          getColor: URBAN_SUN_COLORS.street,
          widthMinPixels: 9
        }),
        new PathLayer<(typeof streets)[number]>({
          id: 'urban-sun-streets',
          data: streets,
          coordinateSystem,
          parameters,
          pickable: true,
          getPath: street => street.positions,
          getColor: street =>
            view === 'firstSunVisibility'
              ? URBAN_SUN_COLORS.roof
              : getUrbanSunValueColor(view, street[view]),
          widthMinPixels: 5,
          updateTriggers: {getColor: view}
        })
      ];
    },
    getTooltip({info}) {
      const {index} = info;
      switch (info.layer?.id) {
        case 'urban-sun-roofs': {
          const roof = roofs[index];
          return roof && roof.validity
            ? `${roof.name} · ${formatExposure(roof)} · ${(roof.energyWattHours / 1000).toFixed(0)} kWh over ${roof.validAreaMetersSquared} m²`
            : null;
        }
        case 'urban-sun-streets': {
          const street = streets[index];
          return street && street.validity
            ? `${street.name} · ${formatExposure(street)} · ${street.validLengthMeters.toFixed(1)} m sampled`
            : null;
        }
        case 'urban-sun-cells': {
          const cell = cells[index]?.cell;
          if (cell === undefined || !raster.validity[cell]) return null;
          return `Surface height ${raster.elevation[cell]} m · ${formatExposure({
            shadowHours: raster.shadowHours[cell],
            insolation: raster.insolation[cell],
            skyViewFactor: raster.skyViewFactor[cell]
          })}`;
        }
        default:
          return null;
      }
    }
  };
}
