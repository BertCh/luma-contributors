// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';
import {
  TYPOLOGY_CLASS_COLORS,
  TYPOLOGY_MISSING_COLOR,
  TYPOLOGY_UNRESOLVED_COLOR
} from './typology-journey.style';

export default defineScene<Record<string, never>>({
  id: 'typology-journey',
  title: 'From neighborhood indicators to contiguous classes',
  chapter: 'regression',
  order: 12,
  summary:
    'Join a shuffled indicator table to neighborhood polygons, reduce it to two principal components, and profile two contiguous classes.',
  contributors: ['GPUVariableStandardization', 'GPUColumnPCA', 'GPURedcapSSDRegions'],
  datasets: [],
  initialView: {longitude: 0.0015, latitude: 0.0015, zoom: 16.8},
  basemap: ground('paperSheet', {labels: 'none'}),
  furniture: {
    credit: 'Original synthetic polygons and indicators',
    caveat:
      'The classes describe this synthetic fixture. Interpretation on real socioeconomic data remains open.'
  },
  options: [],
  readouts: [
    {id: 'joined', label: 'Matched polygons'},
    {id: 'variance', label: 'Indicator variance retained'},
    {id: 'regions', label: 'Regionalization'},
    {id: 'profiles', label: 'Class profiles', kind: 'chart'}
  ],
  legends: (_, data) => [
    {
      kind: 'categories',
      title: 'Neighborhood classes',
      entries: [
        ...(data['complete'] === false
          ? [{label: 'Matched, class unavailable', color: TYPOLOGY_UNRESOLVED_COLOR}]
          : TYPOLOGY_CLASS_COLORS.map((color, index) => ({label: `Class ${index + 1}`, color}))),
        {label: 'Missing indicators', color: TYPOLOGY_MISSING_COLOR}
      ]
    }
  ],
  story: [
    {
      id: 'join',
      title: 'Match by neighborhood ID',
      textAlternative:
        'Seven neighborhood polygons, including Grove in light gray for missing indicators.',
      body: 'The indicator table is shuffled. Matching on ID keeps each value with the same polygon. Grove has no indicator row and remains visible in gray. An indicator row with no polygon is excluded.',
      controls: [],
      readouts: ['joined']
    },
    {
      id: 'components',
      title: 'Put different units on a common scale',
      textAlternative:
        'The readout reports variance retained by the first two components or says the fit is unavailable.',
      body: 'Each matched column is centered and divided by its population standard deviation. The constant column becomes zero. The first two principal components summarize the standardized indicators.',
      controls: [],
      readouts: ['variance']
    },
    {
      id: 'regions',
      title: 'Group neighborhoods that share edges',
      textAlternative:
        'A certified cut colors the northern and southern groups. Without a certified cut, matched polygons are dark gray.',
      body: 'REDCAP uses shared edges and distances in the two-component scores to form two regions of at least two neighborhoods each.',
      controls: [],
      readouts: ['regions']
    },
    {
      id: 'profiles',
      title: 'Read the original indicators by class',
      textAlternative:
        'The chart compares mean indicators by class when the fit is certified. Hover exposes individual indicators even when classes are unavailable.',
      body: 'Class profiles show the average z-score for each original indicator after a certified cut. Hover over a polygon to see its own values.',
      controls: [],
      readouts: ['profiles']
    }
  ],
  create: async context => {
    const {createTypologyJourney} = await import('./typology-journey.display');
    return createTypologyJourney(context);
  }
});
