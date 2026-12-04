// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM, type Color, type Layer} from '@deck.gl/core';
import {PathLayer, PolygonLayer, ScatterplotLayer} from '@deck.gl/layers';
import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {SceneContext, SceneInstance} from '../scene';
import {runAccessJourney, type AccessJourneyResult} from './access-journey.compute';
import {
  ACCESS_CELL_COUNT,
  ACCESS_GRID,
  ACCESS_JOURNEY_ID,
  getAccessCellCenter,
  type AccessJourneyOptions
} from './access-journey-data';
import {
  ACCESS_APPROACH_LEGEND_MAXIMUM_SECONDS,
  ACCESS_COLORS,
  METERS_PER_DISPLAY_DEGREE
} from './access-journey-style';

type DisplayPosition = [number, number];
type ColorChannels = readonly [number, number, number];

function toDisplayPosition([east, north]: readonly [number, number]): DisplayPosition {
  return [east / METERS_PER_DISPLAY_DEGREE, north / METERS_PER_DISPLAY_DEGREE];
}

function interpolateColor(start: ColorChannels, end: ColorChannels, value: number): Color {
  const fraction = Math.max(0, Math.min(1, value));
  return [
    Math.round(start[0] + (end[0] - start[0]) * fraction),
    Math.round(start[1] + (end[1] - start[1]) * fraction),
    Math.round(start[2] + (end[2] - start[2]) * fraction)
  ];
}

export async function createAccessJourneyScene(
  context: SceneContext<AccessJourneyOptions>
): Promise<SceneInstance<AccessJourneyOptions>> {
  context.setStatus('Computing suitability, approach times and service coverage');
  const result = await runAccessJourney(context.device, context.signal);
  const display = createAccessJourneyDisplay(context, result);
  context.setStatus('');
  return display;
}

/** Bind completed readbacks to the scene's option state and Deck layers. */
export function createAccessJourneyDisplay(
  context: Pick<SceneContext<AccessJourneyOptions>, 'options' | 'setReadout' | 'requestLayers'>,
  result: AccessJourneyResult
): SceneInstance<AccessJourneyOptions> {
  const {inputs, raster} = result;
  for (const [cutoff, plan] of Object.entries(result.plans)) {
    validateRequirement(
      ACCESS_JOURNEY_ID,
      Math.abs(plan.reachableDemand - plan.objective) < 1e-4 &&
        plan.reachableDemandCount + plan.allocationStatus.uncoveredDemandCount ===
          inputs.demand.length,
      `${cutoff} catchment demand must agree with the outbound allocation objective and row counts`
    );
  }
  const cells = Array.from({length: ACCESS_CELL_COUNT}, (_, cell) => {
    const center = getAccessCellCenter({
      column: cell % ACCESS_GRID.width,
      row: Math.floor(cell / ACCESS_GRID.width)
    });
    const halfWidth = ACCESS_GRID.affine[0] / 2;
    const halfHeight = Math.abs(ACCESS_GRID.affine[4]) / 2;
    const [east, north] = center;
    const corners: DisplayPosition[] = [
      [east - halfWidth, north - halfHeight],
      [east + halfWidth, north - halfHeight],
      [east + halfWidth, north + halfHeight],
      [east - halfWidth, north + halfHeight]
    ];
    return {cell, polygon: corners.map(toDisplayPosition)};
  });
  const roads = inputs.roads.map(road => ({...road, positions: road.path.map(toDisplayPosition)}));
  const sites = result.sites.map((site, row) => ({
    ...site,
    position: toDisplayPosition(inputs.sites[row].position)
  }));
  const demand = inputs.demand.map((place, row) => ({
    ...place,
    row,
    position: toDisplayPosition(place.position)
  }));
  const totalDemand = demand.reduce((sum, place) => sum + place.weight, 0);
  const staging = toDisplayPosition(inputs.stagingPosition);
  let options = context.options;
  const updateReadouts = () => {
    const {selectedNodes, reachableDemand} = result.plans[options.serviceCutoff];
    context.setReadout(
      'selectedSites',
      sites
        .filter(site => selectedNodes.includes(site.node))
        .map(site => site.name)
        .join(' and ')
    );
    context.setReadout(
      'reachableDemand',
      `${reachableDemand.toFixed(0)} of ${totalDemand} demand units`
    );
  };
  updateReadouts();

  return {
    getCompiledGraphs: () => [],
    encode() {},
    destroy() {},
    setOption(_optionId, _value, state) {
      options = state;
      updateReadouts();
      context.requestLayers();
    },
    getLayers(): Layer[] {
      const plan = result.plans[options.serviceCutoff];
      const coordinateSystem = COORDINATE_SYSTEM.LNGLAT;
      const parameters = {depthCompare: 'always', depthWriteEnabled: false} as const;
      return [
        new PolygonLayer<(typeof cells)[number]>({
          id: 'access-raster',
          data: cells,
          coordinateSystem,
          parameters,
          pickable: true,
          getPolygon: ({polygon}) => polygon,
          getFillColor: ({cell}) => {
            if (!raster.validity[cell]) return ACCESS_COLORS.barrier;
            return options.surface === 'suitability'
              ? interpolateColor(
                  ACCESS_COLORS.suitabilityLow,
                  ACCESS_COLORS.suitabilityHigh,
                  raster.scores[cell]
                )
              : interpolateColor(
                  ACCESS_COLORS.approachLow,
                  ACCESS_COLORS.approachHigh,
                  raster.approachSeconds[cell] / ACCESS_APPROACH_LEGEND_MAXIMUM_SECONDS
                );
          },
          getLineColor: [255, 255, 255, 190],
          lineWidthMinPixels: 1,
          updateTriggers: {getFillColor: options.surface}
        }),
        new PathLayer<(typeof roads)[number]>({
          id: 'access-roads',
          data: roads,
          coordinateSystem,
          parameters,
          pickable: true,
          getPath: ({positions}) => positions,
          getColor: ({bidirectional}) =>
            bidirectional ? ACCESS_COLORS.road : ACCESS_COLORS.oneWay,
          widthMinPixels: 3
        }),
        new ScatterplotLayer<DisplayPosition>({
          id: 'access-staging',
          data: [staging],
          coordinateSystem,
          parameters,
          pickable: true,
          getPosition: position => position,
          getRadius: 7,
          radiusUnits: 'pixels',
          getFillColor: ACCESS_COLORS.staging
        }),
        new ScatterplotLayer<(typeof sites)[number]>({
          id: 'access-sites',
          data: sites,
          coordinateSystem,
          parameters,
          pickable: true,
          filled: false,
          stroked: true,
          getPosition: site => site.position,
          getRadius: site => (plan.selectedNodes.includes(site.node) ? 15 : 12),
          radiusUnits: 'pixels',
          getLineWidth: site => (plan.selectedNodes.includes(site.node) ? 4 : 2),
          lineWidthUnits: 'pixels',
          getLineColor: site =>
            plan.selectedNodes.includes(site.node)
              ? ACCESS_COLORS.selected
              : site.eligible
                ? ACCESS_COLORS.eligible
                : ACCESS_COLORS.screenedOut,
          updateTriggers: {
            getRadius: options.serviceCutoff,
            getLineWidth: options.serviceCutoff,
            getLineColor: options.serviceCutoff
          }
        }),
        new ScatterplotLayer<(typeof demand)[number]>({
          id: 'access-demand',
          data: demand,
          coordinateSystem,
          parameters,
          pickable: true,
          stroked: true,
          getPosition: place => place.position,
          getRadius: place => 2.8 * Math.sqrt(place.weight),
          radiusUnits: 'pixels',
          getFillColor: place =>
            plan.demandBands[place.row] === 0 ? ACCESS_COLORS.reachable : ACCESS_COLORS.outside,
          getLineColor: [255, 255, 255],
          getLineWidth: 1,
          lineWidthUnits: 'pixels',
          updateTriggers: {getFillColor: options.serviceCutoff}
        })
      ];
    },
    getTooltip({info}) {
      const plan = result.plans[options.serviceCutoff];
      const {index} = info;
      switch (info.layer?.id) {
        case 'access-raster': {
          const cell = cells[index]?.cell;
          if (cell === undefined) return null;
          if (!raster.validity[cell]) return 'Water · excluded';
          return options.surface === 'suitability'
            ? `Suitability ${raster.scores[cell].toFixed(2)}`
            : `Approach ${raster.approachSeconds[cell].toFixed(0)} s`;
        }
        case 'access-roads':
          return roads[index]?.bidirectional
            ? 'Two-way road'
            : 'One way from Central to North Spur';
        case 'access-staging':
          return 'Off-road staging point';
        case 'access-sites': {
          const site = sites[index];
          if (!site) return null;
          const status = plan.selectedNodes.includes(site.node)
            ? 'Selected'
            : site.eligible
              ? 'Eligible'
              : 'Screened out';
          return `${site.name} · ${status} · suitability ${site.score.toFixed(2)} · approach ${site.approachSeconds.toFixed(0)} s`;
        }
        case 'access-demand': {
          const place = demand[index];
          if (!place) return null;
          const seconds = plan.demandTimes[place.row];
          const travelTime = Number.isFinite(seconds)
            ? `${seconds.toFixed(0)} s from selected sites`
            : 'Disconnected';
          return `${place.name} · demand ${place.weight} · ${travelTime}`;
        }
        default:
          return null;
      }
    }
  };
}
