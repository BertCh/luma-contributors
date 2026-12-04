// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM, type Color} from '@deck.gl/core';
import {PolygonLayer} from '@deck.gl/layers';
import type {SceneContext, SceneInstance} from '../scene';
import {TYPOLOGY_INDICATORS} from './typology-journey-data';
import {runTypologyJourney} from './typology-journey.compute';
import {
  TYPOLOGY_CLASS_COLORS,
  TYPOLOGY_MISSING_COLOR,
  TYPOLOGY_UNRESOLVED_COLOR
} from './typology-journey.style';

const POLYGON_LAYER_ID = 'typology-neighborhoods';

export async function createTypologyJourney(
  context: SceneContext<Record<string, never>>
): Promise<SceneInstance<Record<string, never>>> {
  context.setStatus('Joining indicators and computing contiguous classes');
  const result = await runTypologyJourney(context.device, {signal: context.signal});
  const {pca, regionalization, classProfiles, map} = result;
  const retainedVariance = pca.explainedVarianceRatio.reduce((sum, value) => sum + value, 0);
  context.setReadout('joined', `${result.joinedIds.length} of ${map.length} neighborhoods`);
  context.setReadout(
    'variance',
    pca.status.complete && Number.isFinite(retainedVariance)
      ? `${(retainedVariance * 100).toFixed(1)}% with two components`
      : 'Principal subspace unavailable'
  );
  context.setReadout(
    'regions',
    result.status.complete
      ? `${regionalization.regionCount} regions · within-region SSD ${regionalization.objective.toFixed(2)}`
      : 'No certified partition'
  );
  context.setLegendData('complete', result.status.complete === 1);
  if (result.status.complete) {
    context.setChart('profiles', {
      kind: 'matrix',
      title: 'Class mean z-scores',
      description:
        'Average indicator values in population standard deviations from the matched-neighborhood mean.',
      rows: classProfiles.length,
      columns: TYPOLOGY_INDICATORS.length,
      rowLabels: classProfiles.map(profile => `Class ${profile.classIndex + 1} (${profile.count})`),
      columnLabels: TYPOLOGY_INDICATORS,
      values: classProfiles.flatMap(profile => profile.standardizedMean),
      ramp: 'diverging',
      midpoint: 0,
      formatCell: value => value.toFixed(2)
    });
  } else {
    context.setChart('profiles', null);
  }
  context.setStatus('');

  type Neighborhood = (typeof map)[number];
  return {
    getCompiledGraphs: () => [],
    encode() {},
    destroy() {},
    getLayers: () => [
      new PolygonLayer<Neighborhood>({
        id: POLYGON_LAYER_ID,
        coordinateSystem: COORDINATE_SYSTEM.LNGLAT,
        data: map,
        pickable: true,
        getPolygon: neighborhood => neighborhood.polygon,
        getFillColor: ({classIndex, indicators}): Color =>
          classIndex === null
            ? [...(indicators ? TYPOLOGY_UNRESOLVED_COLOR : TYPOLOGY_MISSING_COLOR)]
            : [...TYPOLOGY_CLASS_COLORS[classIndex]],
        getLineColor: [255, 255, 255, 225],
        lineWidthMinPixels: 2
      })
    ],
    getTooltip({info}) {
      if (info.layer?.id !== POLYGON_LAYER_ID || !info.object) return null;
      const {id, classIndex, indicators} = info.object as Neighborhood;
      if (!indicators) return `${id} · Missing indicators`;
      const label = classIndex === null ? 'Class unavailable' : `Class ${classIndex + 1}`;
      const values = indicators.map((value, column) => `${TYPOLOGY_INDICATORS[column]} ${value}`);
      return [`${id} · ${label}`, ...values].join('\n');
    }
  };
}
