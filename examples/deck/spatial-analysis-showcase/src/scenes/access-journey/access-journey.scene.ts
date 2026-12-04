// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';
import {
  ACCESS_COVERAGE_SECONDS,
  ACCESS_GRID,
  ACCESS_JOURNEY_ID,
  type AccessJourneyOptions
} from './access-journey-data';
import {
  ACCESS_APPROACH_LEGEND_MAXIMUM_SECONDS,
  ACCESS_COLORS,
  METERS_PER_DISPLAY_DEGREE
} from './access-journey-style';

const east = (ACCESS_GRID.affine[0] * ACCESS_GRID.width) / METERS_PER_DISPLAY_DEGREE;
const north = ACCESS_GRID.affine[5] / METERS_PER_DISPLAY_DEGREE;

export default defineScene<AccessJourneyOptions>({
  id: ACCESS_JOURNEY_ID,
  title: 'Choose service sites on a hillside',
  chapter: 'networks',
  order: 85,
  summary:
    'Screen sites by land cover and off-road approach time, then choose two that reach the most demand on a hilly road network.',
  contributors: [
    'GPUWeightedOverlay',
    'GPUCostDistance',
    'GPUTerrainEdgeCosts',
    'GPUNetworkCostMatrix',
    'GPULocationAllocation',
    'addDriveTimeCatchmentRecipe'
  ],
  datasets: [],
  basemap: ground('paperSheet', {labels: 'none'}),
  initialView: {longitude: east / 2, latitude: north / 2, zoom: 15.9},
  furniture: {
    credit: 'Original synthetic elevation, cover, roads and demand',
    caveat:
      'Suitability weights are illustrative. Road times model walking using Tobler’s hiking function.'
  },
  options: [
    {
      kind: 'select',
      id: 'surface',
      label: 'Map background',
      apply: 'param',
      default: 'suitability',
      options: [
        {value: 'suitability', label: 'Suitability score'},
        {value: 'approach', label: 'Off-road approach'}
      ]
    },
    {
      kind: 'select',
      id: 'serviceCutoff',
      label: 'Outbound service time',
      apply: 'param',
      default: 'short',
      options: [
        {value: 'short', label: `${ACCESS_COVERAGE_SECONDS.short / 60} minutes`},
        {value: 'long', label: `${ACCESS_COVERAGE_SECONDS.long / 60} minutes`}
      ]
    }
  ],
  legends: ({surface}) => [
    surface === 'suitability'
      ? {
          kind: 'ramp',
          title: 'Suitability score',
          ramp: 'viridis',
          colors: [ACCESS_COLORS.suitabilityLow, ACCESS_COLORS.suitabilityHigh],
          extent: [0, 1]
        }
      : {
          kind: 'ramp',
          title: 'Off-road approach time',
          ramp: 'viridis',
          colors: [ACCESS_COLORS.approachLow, ACCESS_COLORS.approachHigh],
          extent: [0, ACCESS_APPROACH_LEGEND_MAXIMUM_SECONDS],
          unit: 's'
        },
    {
      kind: 'categories',
      title: 'Sites and demand',
      entries: [
        {label: 'Staging point', color: ACCESS_COLORS.staging, shape: 'dot'},
        {label: 'Selected site', color: ACCESS_COLORS.selected, shape: 'ring'},
        {label: 'Eligible site', color: ACCESS_COLORS.eligible, shape: 'ring'},
        {label: 'Screened-out site', color: ACCESS_COLORS.screenedOut, shape: 'ring'},
        {label: 'Demand within cutoff', color: ACCESS_COLORS.reachable, shape: 'dot'},
        {label: 'Demand outside cutoff', color: ACCESS_COLORS.outside, shape: 'dot'},
        {label: 'One-way road', color: ACCESS_COLORS.oneWay, shape: 'line'},
        {label: 'Water', color: ACCESS_COLORS.barrier}
      ]
    }
  ],
  readouts: [
    {id: 'selectedSites', label: 'Selected sites'},
    {id: 'reachableDemand', label: 'Reachable demand'}
  ],
  story: [
    {
      id: 'screen-suitability',
      title: 'Score elevation and land cover together',
      body: 'Meadow scores highest, with lower scores for scrub and woodland. Lower elevations score higher. Water is excluded. Land cover has more influence on the score than elevation.',
      textAlternative:
        'The grid shades cells by suitability. A water strip breaks at the central east–west road.',
      camera: {bounds: [0, 0, east, north]},
      options: {surface: 'suitability', serviceCutoff: 'short'},
      controls: ['surface']
    },
    {
      id: 'screen-approach',
      title: 'Count the off-road approach in seconds',
      body: 'From the staging point, each raster step costs its length in metres times the mean friction of its endpoint cells. Higher suitability gives lower friction. Scrub Ridge fails the minimum suitability score and Far East exceeds the off-road time limit.',
      textAlternative:
        'A purple staging point anchors the approach raster. Gray outlines mark sites that fail the screen.',
      options: {surface: 'approach'},
      controls: ['surface']
    },
    {
      id: 'cover-demand',
      title: 'Choose sites by who they can reach',
      body: 'Road times follow the DEM uphill and downhill, in the direction a service team travels from each site. With the current cutoff, **{{selectedSites}}** reach **{{reachableDemand}}**. Change the cutoff and watch which sites are selected. The disconnected lane stays out of reach.',
      textAlternative:
        'Dark rings identify the selected sites. Filled blue bubbles show the demand reached within the chosen time. The bubble on the isolated lane stays gray.',
      options: {surface: 'suitability', serviceCutoff: 'short'},
      controls: ['serviceCutoff', 'surface'],
      readouts: ['selectedSites', 'reachableDemand']
    }
  ],
  create: async context => {
    const {createAccessJourneyScene} = await import('./access-journey.display');
    return createAccessJourneyScene(context);
  }
});
