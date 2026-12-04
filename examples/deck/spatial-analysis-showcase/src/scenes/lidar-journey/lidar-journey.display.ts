// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM, type Layer} from '@deck.gl/core';
import {PathLayer, PolygonLayer, ScatterplotLayer} from '@deck.gl/layers';
import {sampleRamp, TABLEAU10} from '../../engine/ramps';
import type {SceneContext, SceneInstance} from '../scene';
import {exportLidarJourneyRoofs} from './lidar-journey-export';
import {createKingCountyLidarJourneyInput, KING_COUNTY_ORIGIN} from './lidar-journey-input';
import {loadTinyLidarJourneyTile} from './lidar-journey-tile';
import {runLidarJourney} from './lidar-journey.compute';
import type {LidarJourneyViewOptions} from './lidar-journey.scene';

export async function createLidarJourneyScene(
  context: SceneContext<LidarJourneyViewOptions>
): Promise<SceneInstance<LidarJourneyViewOptions>> {
  context.setStatus('Reading LiDAR returns');
  const input = context.forceSynthetic
    ? await loadTinyLidarJourneyTile()
    : createKingCountyLidarJourneyInput(context.datasets.get('lidar-ground'));
  context.setStatus('Computing ground, canopy and roof candidates');
  const result = await runLidarJourney(context.device, input, context.signal);
  const {grid, metrics, crowns, points, roofs, roofWindows} = result;
  const {trees} = crowns;
  const [west, south] = grid.origin;
  const metreOffsets = {
    coordinateSystem: COORDINATE_SYSTEM.METER_OFFSETS,
    coordinateOrigin: [KING_COUNTY_ORIGIN[0], KING_COUNTY_ORIGIN[1], 0] as [number, number, number]
  };
  const cellPolygon = (cell: number): [number, number][] => {
    const east = west + (cell % grid.width) * grid.cellSize;
    const north = south + Math.floor(cell / grid.width) * grid.cellSize;
    return [
      [east, north],
      [east + grid.cellSize, north],
      [east + grid.cellSize, north + grid.cellSize],
      [east, north + grid.cellSize],
      [east, north]
    ];
  };
  const rowData = Array.from(points.sourceRows, (_, row) => row);
  const getReturnPosition = (row: number): [number, number] => [
    points.positions[row * 3],
    points.positions[row * 3 + 1]
  ];
  const getCrownColor = (marker: number) =>
    [...TABLEAU10[(marker - 1) % TABLEAU10.length]] as [number, number, number, number];
  const measuredCells = Array.from(metrics.validity.keys()).filter(
    cell => metrics.validity[cell] !== 0
  );
  const crownCells = Array.from(crowns.validity.keys()).filter(cell => crowns.validity[cell] !== 0);
  const treeRows = Array.from(trees.ids.keys());
  const cells = new PolygonLayer<number>({
    ...metreOffsets,
    id: 'lidar-journey-canopy-cover',
    data: measuredCells,
    pickable: true,
    stroked: false,
    getPolygon: cellPolygon,
    getFillColor: cell => sampleRamp('viridis', metrics.canopyCover[cell])
  });
  const roofLayer = new PolygonLayer<(typeof roofs)[number]>({
    ...metreOffsets,
    id: 'lidar-journey-roof-footprints',
    data: roofs,
    pickable: true,
    getPolygon: roof => roof.ring,
    getFillColor: [229, 132, 52, 164],
    getLineColor: [145, 60, 19],
    lineWidthMinPixels: 2
  });
  const windowLayer = new PathLayer<(typeof input.roofWindows)[number]>({
    ...metreOffsets,
    id: 'lidar-journey-roof-windows',
    data: input.roofWindows.slice(),
    pickable: true,
    getPath: ({bounds: [left, bottom, right, top]}) => [
      [left, bottom],
      [right, bottom],
      [right, top],
      [left, top],
      [left, bottom]
    ],
    getColor: [112, 103, 94],
    widthMinPixels: 1
  });
  const layersByView: Record<LidarJourneyViewOptions['view'], Layer[]> = {
    returns: [
      new ScatterplotLayer<number>({
        ...metreOffsets,
        id: 'lidar-journey-source-returns',
        data: rowData,
        pickable: true,
        getPosition: getReturnPosition,
        getRadius: 1.5,
        radiusUnits: 'pixels',
        getFillColor: row =>
          points.sourceClassifications[row] === 2 ? [48, 125, 94, 190] : [161, 112, 62, 170]
      })
    ],
    ground: [
      new ScatterplotLayer<number>({
        ...metreOffsets,
        id: 'lidar-journey-ground',
        data: rowData,
        pickable: true,
        getPosition: getReturnPosition,
        getRadius: 1.5,
        radiusUnits: 'pixels',
        getFillColor: row =>
          points.groundStatus[row] !== 0
            ? [133, 138, 141, 145]
            : points.classifications[row] === 2
              ? [48, 125, 94, 220]
              : [161, 112, 62, 175]
      })
    ],
    canopy: [cells],
    crowns: [
      new PolygonLayer<number>({
        ...metreOffsets,
        id: 'lidar-journey-crown-cells',
        data: crownCells,
        pickable: true,
        stroked: false,
        getPolygon: cellPolygon,
        getFillColor: cell => getCrownColor(crowns.labels[cell])
      }),
      new ScatterplotLayer<number>({
        ...metreOffsets,
        id: 'lidar-journey-treetops',
        data: treeRows,
        pickable: true,
        getPosition: tree => [trees.positions[tree * 3], trees.positions[tree * 3 + 1]],
        getRadius: 3,
        radiusUnits: 'pixels',
        getFillColor: [29, 42, 37]
      })
    ],
    roofs: [windowLayer, roofLayer]
  };
  if (context.forceSynthetic) {
    const [longitude, latitude] = input.projectToLongitudeLatitude!(6, 4.5);
    context.flyTo({longitude, latitude, zoom: 21}, {transitionMs: 0});
  }
  context.setReadout(
    'rows',
    `${input.sourceRows.length.toLocaleString()} of ${input.sourcePointCount.toLocaleString()}`
  );
  context.setReadout(
    'ground',
    points.classifications.reduce((count, value) => count + Number(value === 2), 0)
  );
  context.setReadout(
    'metrics',
    metrics.status.complete ? measuredCells.length : `${measuredCells.length} available, incomplete`
  );
  context.setReadout(
    'trees',
    crowns.status.complete ? trees.status.count : `${trees.status.count} available, incomplete`
  );
  context.setReadout('roofs', `${roofs.length} across ${roofWindows.length} windows`);
  context.setStatus('');
  let view = context.options.view;
  const computationRecord = {id: 'lidar-journey', runId: crypto.randomUUID()};

  return {
    getCompiledGraphs: () => [],
    encode() {},
    destroy() {},
    setOption(_id, _value, options) {
      view = options.view;
      context.requestLayers();
    },
    getLayers: () => layersByView[view],
    getTooltip({info}) {
      const {index} = info;
      if (index < 0) return null;
      switch (info.layer?.id) {
        case 'lidar-journey-source-returns':
        case 'lidar-journey-ground':
          return `Source row ${points.sourceRows[index]} · original class ${points.sourceClassifications[index]} · ${
            points.groundStatus[index] === 0
              ? `supported class ${points.classifications[index]}`
              : 'incomplete ground support'
          }`;
        case 'lidar-journey-canopy-cover': {
          const cell = measuredCells[index];
          return `Cell ${cell} · ${(metrics.canopyCover[cell] * 100).toFixed(0)}% above 2 m · ${metrics.pointCount[cell]} returns · ${metrics.pointDensity[
            cell
          ].toFixed(
            2
          )} returns/m² · P50 ${metrics.heightPercentile[cell * 2].toFixed(2)} m · P95 ${metrics.heightPercentile[
            cell * 2 + 1
          ].toFixed(2)} m`;
        }
        case 'lidar-journey-crown-cells':
          return `Cell ${crownCells[index]} · crown marker ${crowns.labels[crownCells[index]]}`;
        case 'lidar-journey-treetops':
          return `Crown marker ${trees.ids[index]} · ${trees.pointCount[index]} assigned returns · ${trees.maximum[index].toFixed(2)} m maximum height`;
        case 'lidar-journey-roof-windows':
          return `${roofWindows[index].windowId} · ${roofWindows[index].candidatePointCount} candidates · ${roofWindows[index].outcome.replaceAll('-', ' ')}`;
        case 'lidar-journey-roof-footprints': {
          const roof = roofs[index];
          return `${roof.windowId} · ${roof.areaSquareMetres.toFixed(1)} m² · ${roof.sourceRows.length} inliers · ${roof.rootMeanSquareError.toFixed(
            3
          )} m RMS residual · hull source rows ${Array.from(roof.vertexSourceRows.slice(0, 4)).join(', ')}${
            roof.vertexSourceRows.length > 4 ? ', …' : ''
          }`;
        }
        default:
          return null;
      }
    },
    onAction(action) {
      if (action !== 'downloadArrow' && action !== 'downloadParquet') return;
      const format = action === 'downloadArrow' ? 'arrow' : 'geoparquet';
      const extension = format === 'arrow' ? 'arrow' : 'parquet';
      context.setStatus('Preparing roof download');
      void exportLidarJourneyRoofs(result, {format, computationRecord})
        .then(bytes => {
          if (context.signal.aborted) return;
          const url = URL.createObjectURL(new Blob([bytes], {type: 'application/octet-stream'}));
          const link = document.createElement('a');
          link.href = url;
          link.download = `lidar-journey-roofs.${extension}`;
          link.click();
          setTimeout(() => URL.revokeObjectURL(url), 1000);
          context.setStatus('');
        })
        .catch(error => {
          if (!context.signal.aborted)
            context.setStatus(
              `Roof export: ${error instanceof Error ? error.message : String(error)}`
            );
        });
    }
  };
}
