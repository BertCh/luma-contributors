// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';

export type FloodJourneyOptions = {view: 'before' | 'runoff' | 'hand'};

export const FLOOD_COLORS = {
  water: [38, 116, 178],
  levee: [160, 119, 60],
  exposed: [202, 79, 32],
  dry: [79, 112, 91],
  open: [99, 107, 119],
  closed: [171, 45, 53],
  reachable: [32, 110, 96],
  unreachable: [109, 69, 145]
} as const;

export default defineScene<FloodJourneyOptions>({
  id: 'flood-journey',
  title: 'Flood exposure and lost road access',
  chapter: 'hydrology',
  order: 21,
  summary:
    'Record shallow-water runoff, intersect the wet extent with footprints and roads, then reroute on the remaining streets.',
  contributors: [
    'GPUTerrainShallowWaterRunoff',
    'GPURasterInundationRecord',
    'GPURasterThreshold',
    'GPURasterMaskPolygons',
    'GPUSpatialPredicateJoin',
    'GPUNetworkCostMatrix',
    'GPULinkClosureCriticality',
    'addTerrainStaticInundationRecipe'
  ],
  datasets: [],
  initialView: {longitude: 0.000315, latitude: 0.00025, zoom: 18.9},
  basemap: ground('paperSheet', {labels: 'none'}),
  furniture: {
    scaleBar: {units: 'metric'},
    credit: 'Original synthetic terrain, buildings and directed road network',
    caveat:
      'The rainfall and road closure rule are illustrative. Any contact with the wet extent closes a road, including at its boundary.'
  },
  options: [
    {
      kind: 'select',
      id: 'view',
      label: 'Scenario',
      apply: 'param',
      default: 'runoff',
      options: [
        {value: 'before', label: 'Before rainfall'},
        {value: 'runoff', label: 'Recorded runoff'},
        {value: 'hand', label: 'Static HAND stage'}
      ]
    }
  ],
  readouts: [
    {id: 'wet-area', label: 'Wet area'},
    {id: 'exposed', label: 'Exposed footprints'},
    {id: 'closed', label: 'Closed roads'},
    {id: 'reach', label: 'Reachable demand'},
    {id: 'shelter', label: 'Shelter travel time'},
    {id: 'clinic', label: 'Clinic travel time'},
    {id: 'outpost', label: 'East outpost travel time'}
  ],
  legends: ({view}) => [
    {
      kind: 'categories',
      title: 'Flood and access',
      entries: [
        ...(view === 'before'
          ? []
          : [
              {value: 0, label: 'Wet extent', color: FLOOD_COLORS.water},
              {value: 1, label: 'Exposed footprint', color: FLOOD_COLORS.exposed},
              {value: 2, label: 'Closed road', color: FLOOD_COLORS.closed}
            ]),
        {value: 3, label: 'Levee', color: FLOOD_COLORS.levee},
        {value: 4, label: 'Unexposed footprint', color: FLOOD_COLORS.dry},
        {value: 5, label: 'Unreachable destination', color: FLOOD_COLORS.unreachable}
      ]
    }
  ],
  story: [
    {
      id: 'baseline',
      title: 'Trace the dry network',
      textAlternative:
        'The crossing reaches the shelter and clinic from the west. The outpost has no route.',
      body: 'The shelter and clinic are reachable before rain. The east outpost has no route from the origin.',
      options: {view: 'before'},
      controls: ['view'],
      readouts: ['reach', 'shelter', 'clinic', 'outpost']
    },
    {
      id: 'runoff',
      title: 'Close the flooded crossing',
      textAlternative:
        'Water covers the channel. It cuts the shelter route and sends clinic traffic around the northern bypass.',
      body: 'Maximum recorded depth above 0.20 m marks wet cells, including those that later fall below the threshold. The wet polygon crosses the road and clips the west bank store’s footprint. The house behind the levee stays dry. Assessed dry ground along the northern crest keeps the clinic bypass open.',
      options: {view: 'runoff'},
      controls: ['view'],
      readouts: ['wet-area', 'exposed', 'closed', 'reach', 'shelter', 'clinic']
    },
    {
      id: 'static',
      title: 'Screen a static stage',
      textAlternative: 'The static extent adds a wet ditch around the shed east of the levee.',
      body: 'At 0.375 m above each cell’s assigned drainage, the static HAND screen also reaches the ditch shed. The runoff simulation has rain only in the western channel.',
      options: {view: 'hand'},
      controls: ['view'],
      readouts: ['wet-area', 'exposed', 'closed']
    }
  ],
  create: async context => {
    const {createFloodJourneyScene} = await import('./flood-journey.display');
    return createFloodJourneyScene(context);
  }
});
