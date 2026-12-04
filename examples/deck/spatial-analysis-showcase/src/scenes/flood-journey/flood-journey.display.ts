// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM, type Layer} from '@deck.gl/core';
import {PathLayer, PolygonLayer, ScatterplotLayer, TextLayer} from '@deck.gl/layers';
import type {SceneContext, SceneInstance} from '../scene';
import {FLOOD_FIXTURE, FLOOD_GRID, getBuildingRing} from './flood-journey-data';
import {type FloodJourneyResult, runFloodJourney} from './flood-journey.compute';
import {FLOOD_COLORS, type FloodJourneyOptions} from './flood-journey.scene';

type Position = [number, number];
const OVERLAY = {depthCompare: 'always', depthWriteEnabled: false} as const;

/** Display the modeled local meters around the equator. Analysis stays in the original plane. */
function toLongitudeLatitude(east: number, north: number): Position {
  return [(east * 180) / (Math.PI * 6_378_137), (north * 180) / (Math.PI * 6_335_439.327)];
}

function toDisplayPolygon(geometry: FloodJourneyResult['runoff']['geometry'], polygon: number) {
  const rings: Position[][] = [];
  for (
    let ring = geometry.polygonOffsets[polygon];
    ring < geometry.polygonOffsets[polygon + 1];
    ring++
  ) {
    const positions: Position[] = [];
    for (
      let vertex = geometry.ringOffsets[ring];
      vertex < geometry.ringOffsets[ring + 1];
      vertex++
    ) {
      positions.push(
        toLongitudeLatitude(geometry.positions[2 * vertex], geometry.positions[2 * vertex + 1])
      );
    }
    rings.push(positions);
  }
  return rings;
}

function formatTravelTime(minutes: number) {
  return Number.isFinite(minutes) ? `${minutes} min` : 'Unreachable';
}

export async function createFloodJourneyScene(
  context: SceneContext<FloodJourneyOptions>
): Promise<SceneInstance<FloodJourneyOptions>> {
  context.setStatus('Computing flood extent and road access');
  const result = await runFloodJourney(context.device, context.signal);
  const nodes = FLOOD_FIXTURE.nodes.map(([east, north]) => toLongitudeLatitude(east, north));
  const roads = FLOOD_FIXTURE.roads.map(({from, to, ...road}) => ({
    ...road,
    path: [nodes[from], nodes[to]]
  }));
  const buildings = FLOOD_FIXTURE.buildings.map(({name, bounds}) => ({
    name,
    polygon: getBuildingRing(bounds).map(([east, north]) => toLongitudeLatitude(east, north))
  }));
  const leveeWest = FLOOD_FIXTURE.leveeColumn * FLOOD_FIXTURE.cellSize;
  const levee = getBuildingRing([
    leveeWest,
    0,
    leveeWest + FLOOD_FIXTURE.cellSize,
    FLOOD_GRID.height * FLOOD_FIXTURE.cellSize
  ]).map(([east, north]) => toLongitudeLatitude(east, north));
  const destinations = FLOOD_FIXTURE.destinations.map(({node, ...destination}) => ({
    ...destination,
    position: nodes[node]
  }));
  const totalDemand = destinations.reduce((sum, destination) => sum + destination.demand, 0);
  const labels = [
    ...destinations,
    {
      name: 'Origin',
      position: nodes[FLOOD_FIXTURE.origin],
      demand: 0
    }
  ];
  const getWater = (scenario: 'runoff' | 'hand') =>
    Array.from({length: result[scenario].geometry.status.count}, (_, row) => ({
      polygon: toDisplayPolygon(result[scenario].geometry, row)
    }));
  const water = {runoff: getWater('runoff'), hand: getWater('hand')};
  let view = context.options.view;

  const getScenario = () => (view === 'before' ? result.routing.baseline : result.routing[view]);
  const getExposed = () =>
    view === 'before'
      ? new Set<number>()
      : new Set(result[view].buildingPairs.map(pair => pair.sourceRow));
  const getClosed = () => (view === 'before' ? [] : result.closedEdges[view]);

  function updateReadouts() {
    const area =
      view === 'before' ? 0 : result[view].geometry.area.reduce((sum, value) => sum + value, 0);
    const routing = getScenario();
    context.setReadout('wet-area', `${area.toLocaleString('en-US')} m²`);
    context.setReadout('exposed', getExposed().size);
    context.setReadout('closed', getClosed().length);
    context.setReadout('reach', `${routing.reachableDemand} of ${totalDemand}`);
    for (const [row, id] of ['shelter', 'clinic', 'outpost'].entries()) {
      context.setReadout(id, formatTravelTime(routing.costs[row]));
    }
  }
  updateReadouts();
  context.setStatus('');

  return {
    getCompiledGraphs: () => [],
    encode() {},
    destroy() {},
    setOption(_option, _value, state) {
      view = state.view;
      updateReadouts();
      context.requestLayers();
    },
    getLayers(): Layer[] {
      const flooded = view === 'before' ? [] : water[view];
      const exposed = getExposed();
      const closed = new Set(getClosed());
      const routing = getScenario();
      const positionProps = {coordinateSystem: COORDINATE_SYSTEM.LNGLAT, parameters: OVERLAY};
      return [
        new PolygonLayer<Position[]>({
          ...positionProps,
          id: 'flood-levee',
          data: [levee],
          getPolygon: polygon => polygon,
          getFillColor: [...FLOOD_COLORS.levee, 100],
          stroked: false
        }),
        new PolygonLayer<(typeof flooded)[number]>({
          ...positionProps,
          id: 'flood-water',
          data: flooded,
          getPolygon: row => row.polygon,
          getFillColor: [...FLOOD_COLORS.water, 139],
          getLineColor: [...FLOOD_COLORS.water],
          lineWidthMinPixels: 1
        }),
        new PathLayer<(typeof roads)[number]>({
          ...positionProps,
          id: 'flood-roads',
          data: roads,
          getPath: road => road.path,
          getColor: (_, {index}) =>
            closed.has(index) ? [...FLOOD_COLORS.closed] : [...FLOOD_COLORS.open],
          getWidth: (_, {index}) => (closed.has(index) ? 5 : 3),
          widthUnits: 'pixels',
          capRounded: true,
          pickable: true,
          updateTriggers: {getColor: [view], getWidth: [view]}
        }),
        new PolygonLayer<(typeof buildings)[number]>({
          ...positionProps,
          id: 'flood-buildings',
          data: buildings,
          getPolygon: row => row.polygon,
          getFillColor: (_, {index}) =>
            exposed.has(index) ? [...FLOOD_COLORS.exposed] : [...FLOOD_COLORS.dry],
          getLineColor: [245, 243, 227],
          lineWidthMinPixels: 1,
          pickable: true,
          updateTriggers: {getFillColor: [view]}
        }),
        new ScatterplotLayer<(typeof labels)[number]>({
          ...positionProps,
          id: 'flood-destinations',
          data: labels,
          getPosition: row => row.position,
          getFillColor: (_, {index}) =>
            index === destinations.length || Number.isFinite(routing.costs[index])
              ? [...FLOOD_COLORS.reachable]
              : [...FLOOD_COLORS.unreachable],
          radiusUnits: 'pixels',
          getRadius: 5,
          pickable: true,
          updateTriggers: {getFillColor: [view]}
        }),
        new TextLayer<(typeof labels)[number]>({
          ...positionProps,
          id: 'flood-labels',
          data: labels,
          getPosition: row => row.position,
          getText: row => row.name,
          getSize: 13,
          getPixelOffset: [0, -11],
          getColor: context.ground() === 'dark' ? [235, 235, 239] : [30, 38, 51]
        })
      ];
    },
    getTooltip({info}) {
      const row = info.index;
      if (info.layer?.id === 'flood-roads' && roads[row]) {
        return {
          title: roads[row].name,
          rows: [
            {
              label: 'Travel time',
              value: getClosed().includes(row) ? 'Closed' : formatTravelTime(roads[row].minutes)
            }
          ]
        };
      }
      if (info.layer?.id === 'flood-buildings' && buildings[row]) {
        return {
          title: buildings[row].name,
          rows: [{label: 'Footprint', value: getExposed().has(row) ? 'Touches wet extent' : 'Dry'}]
        };
      }
      if (info.layer?.id === 'flood-destinations' && destinations[row]) {
        return {
          title: destinations[row].name,
          rows: [
            {label: 'Before rainfall', value: formatTravelTime(result.routing.baseline.costs[row])},
            {label: 'Selected scenario', value: formatTravelTime(getScenario().costs[row])}
          ]
        };
      }
      return null;
    }
  };
}
