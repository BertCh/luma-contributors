// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PolygonLayer} from '@deck.gl/layers';
import type {Float64, Vector} from 'apache-arrow';
import {utmToLngLat} from '../../engine/utm-projection';
import type {SceneContext, SceneInstance} from '../scene';
import {runChangeJourney} from './change-journey.compute';
import {loadChangeJourneyDemo} from './change-journey-demo';

type Polygon = [number, number][][];
type PolygonRings = Iterable<Iterable<Pick<Vector<Float64>, 'get'>>>;

export function projectChangeJourneyPolygon(rings: PolygonRings): Polygon {
  return Array.from(rings, ring =>
    Array.from(ring, point => {
      const easting = point.get(0);
      const northing = point.get(1);
      if (easting === null || northing === null) {
        throw new Error('change-journey display polygon must have non-null XY coordinates');
      }
      return utmToLngLat(easting, northing, 10);
    })
  );
}

export async function createChangeJourneyScene(
  context: SceneContext<Record<string, never>>
): Promise<SceneInstance<Record<string, never>>> {
  context.setStatus('Reading dated COG windows');
  const input = await loadChangeJourneyDemo(context.signal);
  context.setStatus('Detecting breaks and measuring changes');
  const result = await runChangeJourney(context.device, input, {signal: context.signal});
  const {exported} = result;
  const polygons = exported?.table.getChild('geometry');
  const objects = (exported?.objects ?? []).map((object, index) => {
    const polygon = projectChangeJourneyPolygon(polygons!.get(index) as PolygonRings);
    return {object, polygon};
  });
  const footprints = result.zones.slice(0, 3).map((zone, index) => {
    const west = result.grid.affine[2] + index * 20;
    const north = result.grid.affine[5];
    const corners =
      index === 0
        ? [
            [0, 40],
            [20, 40],
            [20, 0],
            [10, 0],
            [10, 10],
            [0, 10],
            [0, 40]
          ]
        : [
            [0, 40],
            [20, 40],
            [20, 0],
            [0, 0],
            [0, 40]
          ];
    const polygon: Polygon = [
      corners.map(([eastOffset, southOffset]) =>
        utmToLngLat(west + eastOffset, north - southOffset, 10)
      )
    ];
    return {zone, polygon};
  });
  const firstDate = exported?.objects
    .map(object => object.firstBreakDate)
    .sort()[0]
    ?.slice(0, 10);
  const [centerX, centerY] = [result.grid.affine[2] + 30, result.grid.affine[5] - 20];
  const [longitude, latitude] = utmToLngLat(centerX, centerY, 10);
  context.flyTo({longitude, latitude, zoom: 19}, {transitionMs: 0});
  const readouts = getChangeJourneyObjectReadouts(exported?.objects.length, firstDate);
  context.setReadout('firstBreakDate', readouts.firstBreakDate);
  context.setReadout('objects', readouts.objects);
  context.setReadout(
    'zoneAreas',
    footprints.map(({zone}) => `${zone.id} ${zone.changedArea} m²`).join(' · ')
  );
  context.setStatus(exported ? '' : 'Object geometry is incomplete');

  return {
    getCompiledGraphs: () => [],
    encode() {},
    onAction(action) {
      if (action !== 'downloadObjects' || !exported) return;
      const url = URL.createObjectURL(
        new Blob([exported.file], {type: 'application/vnd.apache.arrow.file'})
      );
      const link = document.createElement('a');
      link.href = url;
      link.download = 'change-journey.arrow';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    },
    getLayers: () => [
      new PolygonLayer<(typeof footprints)[number]>({
        id: 'change-administrative-zones',
        data: footprints,
        getPolygon: entry => entry.polygon,
        getFillColor: [86, 115, 138, 38],
        getLineColor: [86, 115, 138],
        lineWidthMinPixels: 2
      }),
      new PolygonLayer<(typeof objects)[number]>({
        id: 'change-objects',
        data: objects,
        getPolygon: entry => entry.polygon,
        getFillColor: [177, 73, 34, 170],
        getLineColor: [137, 54, 29],
        lineWidthMinPixels: 2,
        pickable: true
      })
    ],
    getTooltip({info}) {
      const entry = info.layer?.id === 'change-objects' ? objects[info.index] : undefined;
      if (!entry) return null;
      const {object} = entry;
      return {
        title: `Change object ${object.id}`,
        rows: [
          {label: 'Area', value: `${object.area} m²`},
          {label: 'First break', value: object.firstBreakDate.slice(0, 10)},
          {label: 'Last break', value: object.lastBreakDate.slice(0, 10)}
        ]
      };
    },
    destroy() {}
  };
}

export function getChangeJourneyObjectReadouts(count?: number, firstBreakDate?: string) {
  return {
    objects: count ?? 'Unavailable',
    firstBreakDate: count === undefined ? 'Unavailable' : (firstBreakDate ?? 'None')
  };
}
