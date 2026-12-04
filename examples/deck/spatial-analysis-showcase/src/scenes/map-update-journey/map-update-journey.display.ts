// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PolygonLayer} from '@deck.gl/layers';
import type {SceneContext, SceneInstance} from '../scene';
import {createMapUpdateFixture} from './map-update-fixture';
import {runMapUpdateJourney} from './map-update-journey.compute';
import {MAP_UPDATE_COLORS, type MapUpdateSceneOptions} from './map-update-journey.scene';

type Position = [number, number];

export async function createMapUpdateJourneyScene(
  context: SceneContext<MapUpdateSceneOptions>
): Promise<SceneInstance<MapUpdateSceneOptions>> {
  context.setStatus('Comparing imagery and reference footprints');
  const fixture = createMapUpdateFixture();
  const result = await runMapUpdateJourney(context.device, fixture.options, context.signal);
  const [stepX, , originX, , stepY, originY] = result.grid.affine;
  // Place the generated local metres near the equator for the showcase camera.
  const toDisplay = (east: number, north: number): Position => [
    (east - originX) / 111_319.49,
    (north - originY) / 110_574.28
  ];
  const corner = (column: number, row: number) =>
    toDisplay(originX + stepX * column, originY + stepY * row);
  const cells = Array.from(fixture.samples, (sample, index) => {
    const column = index % result.grid.width;
    const row = Math.floor(index / result.grid.width);
    return {
      shape: [
        corner(column, row),
        corner(column + 1, row),
        corner(column + 1, row + 1),
        corner(column, row + 1)
      ],
      sample,
      label: result.labels[index],
      valid: result.validity[index] === 1
    };
  });
  const references = fixture.rings.map(ring => ring.map(([east, north]) => toDisplay(east, north)));
  const features = result.featureTable?.getChild('geometry');
  const predictions = features
    ? (result.objectReport?.predictions ?? []).map((feature, row) => {
        const rings = features.get(row) as Iterable<Iterable<Iterable<number>>>;
        return {
          ...feature,
          shape: Array.from(rings, ring =>
            Array.from(ring, ([east, north]) => toDisplay(east, north))
          )
        };
      })
    : [];
  const counts = result.objectReport?.counts;
  const confusion = result.pixelReport?.confusionMatrix;
  const overallAccuracy = result.pixelReport?.overallAccuracy;
  context.setReadout(
    'matches',
    counts ? `${counts[0]} matched · ${counts[1]} missing · ${counts[2]} extra` : null
  );
  context.setReadout(
    'insufficient-coverage',
    result.objectReport
      ? result.objectReport.unobservedReferenceIds.length +
          result.objectReport.partiallyObservedReferenceIds.length
      : null
  );
  context.setReadout(
    'confusion',
    confusion
      ? `${confusion[3]} true positive · ${confusion[1]} false positive · ${confusion[2]} false negative`
      : null
  );
  context.setReadout(
    'agreement',
    overallAccuracy == null ? null : `${(100 * overallAccuracy).toFixed(1)}%`
  );
  context.setStatus(
    result.status.complete === 1 ? '' : 'A map-update stage could not certify its result.'
  );
  let view = context.options.view;
  let downloadUrl: string | undefined;

  return {
    getCompiledGraphs: () => [],
    encode() {},
    destroy() {
      if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    },
    setOption(_name, _value, state) {
      view = state.view;
      context.requestLayers();
    },
    onAction(action) {
      if (action !== 'download' || !result.geoParquet) return;
      downloadUrl ??= URL.createObjectURL(
        new Blob([result.geoParquet], {type: 'application/octet-stream'})
      );
      const link = document.createElement('a');
      link.href = downloadUrl;
      link.download = 'map-update-footprints.parquet';
      link.click();
    },
    getLayers() {
      if (view !== 'update') {
        return [
          new PolygonLayer<(typeof cells)[number]>({
            id: 'map-update-image-cells',
            data: cells,
            getPolygon: cell => cell.shape,
            getFillColor: cell => {
              if (!cell.valid) return [...MAP_UPDATE_COLORS.unobserved];
              if (view === 'mask')
                return cell.label === 1
                  ? [...MAP_UPDATE_COLORS.building]
                  : [...MAP_UPDATE_COLORS.background];
              const gray = Math.min(233, Math.round(40 + 2 * cell.sample));
              return [gray, gray, gray];
            },
            stroked: false,
            updateTriggers: {getFillColor: [view]}
          })
        ];
      }
      return [
        new PolygonLayer<(typeof predictions)[number]>({
          id: 'map-update-predictions',
          data: predictions,
          getPolygon: feature => feature.shape,
          getFillColor: feature =>
            feature.referenceId === null
              ? [...MAP_UPDATE_COLORS.extra]
              : [...MAP_UPDATE_COLORS.matched],
          getLineColor: [32, 63, 91],
          lineWidthMinPixels: 2,
          pickable: true
        }),
        new PolygonLayer<Position[]>({
          id: 'map-update-reference',
          data: references,
          getPolygon: ring => ring,
          getLineColor: [...MAP_UPDATE_COLORS.survey],
          filled: false,
          lineWidthMinPixels: 2
        })
      ];
    },
    getTooltip({info}) {
      const feature =
        info.layer?.id === 'map-update-predictions' ? predictions[info.index] : undefined;
      return feature
        ? {
            title: feature.referenceId ?? 'Extra footprint',
            rows: [{label: 'Source cell', value: feature.sourceCell}]
          }
        : null;
    }
  };
}
