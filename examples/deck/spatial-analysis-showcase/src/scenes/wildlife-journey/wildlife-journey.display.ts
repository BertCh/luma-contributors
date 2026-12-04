// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM, type Color, type Layer} from '@deck.gl/core';
import {PathLayer, PolygonLayer, ScatterplotLayer} from '@deck.gl/layers';
import type {SceneContext, SceneInstance} from '../scene';
import {runWildlifeJourney} from './wildlife-journey.compute';
import {getWildlifeGridCells} from './wildlife-grid';
import {
  WILDLIFE_BARRIER_COLOR,
  WILDLIFE_CORRIDOR_COLOR,
  WILDLIFE_HIGH_COLOR,
  WILDLIFE_LOW_COLOR,
  WILDLIFE_SINK_COLOR,
  WILDLIFE_SOURCE_COLOR,
  type WildlifeJourneyOptions
} from './wildlife-journey.style';

// Drawing coordinates on the showcase's blank map. The model stays in unit lengths.
const DEGREES_PER_DISPLAY_UNIT = 0.001;
function toDisplayPosition([easting, northing]: [number, number]): [number, number] {
  return [easting * DEGREES_PER_DISPLAY_UNIT, northing * DEGREES_PER_DISPLAY_UNIT];
}

function getCellColor(value: number): Color {
  const fraction = Math.min(1, Math.max(0, value));
  return [
    Math.round(WILDLIFE_LOW_COLOR[0] + fraction * (WILDLIFE_HIGH_COLOR[0] - WILDLIFE_LOW_COLOR[0])),
    Math.round(WILDLIFE_LOW_COLOR[1] + fraction * (WILDLIFE_HIGH_COLOR[1] - WILDLIFE_LOW_COLOR[1])),
    Math.round(WILDLIFE_LOW_COLOR[2] + fraction * (WILDLIFE_HIGH_COLOR[2] - WILDLIFE_LOW_COLOR[2]))
  ];
}

export async function createWildlifeJourney(
  context: SceneContext<WildlifeJourneyOptions>
): Promise<SceneInstance<WildlifeJourneyOptions>> {
  context.setStatus('Computing the bridge and both barrier scenarios');
  const result = await runWildlifeJourney(context.device, context.signal);
  const cells = getWildlifeGridCells().map(({cell, polygon, center}) => ({
    cell,
    polygon: polygon.map(toDisplayPosition),
    center: toDisplayPosition(center)
  }));
  const {positions, trackOffsets} = result.tracks;
  const fixes = Array.from({length: positions.length / 2}, (_, row) =>
    toDisplayPosition([positions[2 * row], positions[2 * row + 1]])
  );
  const paths = [
    fixes.slice(trackOffsets[0], trackOffsets[1]),
    fixes.slice(trackOffsets[1], trackOffsets[2])
  ];
  let options = context.options;
  const updateReadouts = () => {
    const {circuit} = result[options.barrier];
    const resistance = circuit.status.converged
      ? `${circuit.effectiveResistance.toFixed(3)} resistance units`
      : circuit.status.complete
        ? 'Disconnected'
        : 'Unresolved';
    context.setReadout('effectiveResistance', resistance);
    context.setReadout('corridorCells', String(circuit.corridor.length));
  };
  updateReadouts();
  context.setStatus('');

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
      const {surface, circuit} = result[options.barrier];
      const {layer} = options;
      const coordinateSystem = COORDINATE_SYSTEM.LNGLAT;
      const overlay = {depthCompare: 'always', depthWriteEnabled: false} as const;
      const layers: Layer[] = [
        new PolygonLayer<(typeof cells)[number]>({
          id: 'wildlife-cells',
          coordinateSystem,
          data: cells,
          getPolygon: cell => cell.polygon,
          getFillColor: ({cell}) => {
            if (!surface.validity[cell] && layer !== 'utilization')
              return [...WILDLIFE_BARRIER_COLOR];
            if (layer === 'utilization') return getCellColor(result.density[cell] / surface.peak);
            if (layer === 'resistance') return getCellColor((surface.resistance[cell] - 1) / 8);
            return Number.isFinite(circuit.cellCurrents[cell])
              ? getCellColor(circuit.cellCurrents[cell])
              : [222, 225, 229];
          },
          getLineColor: [255, 255, 255, 180],
          lineWidthMinPixels: 1,
          updateTriggers: {getFillColor: [options.layer, options.barrier]}
        })
      ];

      if (layer === 'utilization') {
        layers.push(
          new PathLayer<(typeof paths)[number]>({
            id: 'wildlife-tracks',
            coordinateSystem,
            data: paths,
            getPath: path => path,
            getColor: [29, 41, 59],
            widthMinPixels: 3,
            parameters: overlay
          })
        );
        layers.push(
          new ScatterplotLayer<(typeof fixes)[number]>({
            id: 'wildlife-fixes',
            coordinateSystem,
            data: fixes,
            getPosition: fix => fix,
            getRadius: 3,
            radiusUnits: 'pixels',
            getFillColor: [255, 255, 255],
            parameters: overlay
          })
        );
      }
      if (layer === 'current') {
        layers.push(
          new PolygonLayer<(typeof cells)[number]>({
            id: 'wildlife-corridor',
            coordinateSystem,
            data: circuit.corridor.map(({cell}) => cells[cell]),
            getPolygon: cell => cell.polygon,
            filled: false,
            getLineColor: [...WILDLIFE_CORRIDOR_COLOR],
            lineWidthMinPixels: 3,
            parameters: overlay
          })
        );
      }
      layers.push(
        new ScatterplotLayer<(typeof cells)[number]>({
          id: 'wildlife-focal-cells',
          coordinateSystem,
          data: [cells[surface.source], cells[surface.sink]],
          getPosition: cell => cell.center,
          getRadius: 7,
          radiusUnits: 'pixels',
          stroked: true,
          getLineWidth: 2,
          lineWidthUnits: 'pixels',
          getLineColor: [255, 255, 255],
          getFillColor: ({cell}) =>
            cell === surface.source ? [...WILDLIFE_SOURCE_COLOR] : [...WILDLIFE_SINK_COLOR],
          parameters: overlay
        })
      );
      return layers;
    },
    getTooltip({coordinate}) {
      if (!coordinate) return null;
      const column = Math.floor(coordinate[0] / DEGREES_PER_DISPLAY_UNIT);
      const row = Math.floor(coordinate[1] / DEGREES_PER_DISPLAY_UNIT);
      if (column < 0 || column >= result.grid.width || row < 0 || row >= result.grid.height)
        return null;
      const cell = row * result.grid.width + column;
      const {surface, circuit} = result[options.barrier];
      const label =
        cell === surface.source ? 'Source' : cell === surface.sink ? 'Sink' : `Cell ${cell}`;
      if (options.layer === 'utilization')
        return `${label} · density ${result.density[cell].toPrecision(3)}`;
      if (!surface.validity[cell]) return `${label} · impassable barrier`;
      if (options.layer === 'resistance')
        return `${label} · resistance ${surface.resistance[cell].toFixed(3)}`;
      return circuit.validity[cell]
        ? `${label} · ${circuit.cellCurrents[cell].toFixed(3)} A`
        : `${label} · current unavailable`;
    }
  };
}
