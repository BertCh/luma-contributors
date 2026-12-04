// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';

export type TraceFlowJourneyOptions = {view: 'fixes' | 'observed' | 'assigned'};

export const TRACE_FLOW_COLORS = {
  matched: [40, 118, 104],
  removed: [185, 65, 52],
  unmatched: [123, 70, 156],
  observed: [0, 105, 120],
  assigned: [167, 73, 19],
  network: [151, 156, 165]
} as const;

export default defineScene<TraceFlowJourneyOptions>({
  id: 'trace-flow-journey',
  title: 'From walking traces to street flows',
  chapter: 'flows',
  order: 23,
  summary:
    'Clean and match GPS fixes, fit an origin–destination model, then compare observed walks with demand assigned to the shortest routes.',
  contributors: [
    'prepareTrajectoryObservationsFromArrow',
    'GPUTrajectoryOutlierFlags',
    'GPUMapMatching',
    'GPUMapMatchedEdgeVolumes',
    'GPUFlowAggregation',
    'GPUSpatialInteraction',
    'GPUTrafficAssignment'
  ],
  datasets: [],
  initialView: {longitude: 0.0009, latitude: 0.00045, zoom: 17.2},
  basemap: ground('paperSheet', {labels: 'none'}),
  furniture: {
    credit: 'Original synthetic walks and directed street network',
    caveat:
      'The fit uses seven synthetic walks and fixed travel costs. Congestion and empirical demand calibration remain open.'
  },
  options: [
    {
      kind: 'select',
      id: 'view',
      label: 'Map shows',
      apply: 'param',
      default: 'fixes',
      options: [
        {value: 'fixes', label: 'GPS fixes'},
        {value: 'observed', label: 'Observed traversals'},
        {value: 'assigned', label: 'Assigned demand'}
      ]
    }
  ],
  readouts: [
    {id: 'cleaning', label: 'Fixes removed'},
    {id: 'unmatched', label: 'Retained fixes without a match'},
    {id: 'od-summary', label: 'Observed trips'},
    {id: 'od-comparison', label: 'Observed and fitted trips by pair', kind: 'chart'},
    {id: 'coefficient', label: 'Fitted cost coefficient'},
    {id: 'assigned', label: 'Assigned trips'}
  ],
  legends: ({view}) => [
    {
      kind: 'categories',
      title: view === 'fixes' ? 'Fixes' : 'Street segments',
      entries:
        view === 'fixes'
          ? [
              {value: 0, label: 'Matched fix', color: TRACE_FLOW_COLORS.matched},
              {value: 1, label: 'Speed outlier', color: TRACE_FLOW_COLORS.removed},
              {value: 2, label: 'Unmatched fix', color: TRACE_FLOW_COLORS.unmatched}
            ]
          : [
              {value: 0, label: 'Zero volume', color: TRACE_FLOW_COLORS.network},
              {
                value: 1,
                label: view === 'observed' ? 'Observed traversals' : 'Assigned demand',
                color: TRACE_FLOW_COLORS[view]
              }
            ]
    }
  ],
  story: [
    {
      id: 'clean',
      title: 'Clean and match the fixes',
      textAlternative:
        'The street graph has one discarded speed spike and one retained fix beyond any street.',
      body: 'The speed screen removes one isolated spike. Map matching keeps one other fix unmatched because it lies beyond the search radius. A walk needs at least two retained fixes and a continuous match to contribute one trip.',
      options: {view: 'fixes'},
      controls: ['view'],
      readouts: ['cleaning', 'unmatched']
    },
    {
      id: 'observe',
      title: 'Count street traversals and trips',
      textAlternative:
        'The West to East walk uses the northern detour. The trip table has two origins and two destinations.',
      body: 'The West to East walk takes a detour through the upper junction. The matcher recovers street 617 between fixes, so that street still counts one traversal. The trip total counts each accepted walk once, regardless of the number of streets it used.',
      options: {view: 'observed'},
      controls: ['view'],
      readouts: ['od-summary']
    },
    {
      id: 'assign',
      title: 'Fit demand and assign it to streets',
      textAlternative:
        'The assigned West to East demand uses the lower route. The extra detour segment loses its assigned volume.',
      body: 'The gravity fit preserves the observed departures and arrivals for each zone and estimates flows for all four pairs. Assignment loads each fitted pair onto a minimum-cost route. Switch between the two volume maps or hover over a street to compare both values.',
      options: {view: 'assigned'},
      controls: ['view'],
      readouts: ['od-summary', 'od-comparison', 'coefficient', 'assigned']
    }
  ],
  create: async context => {
    const {createTraceFlowJourney} = await import('./trace-flow-journey.display');
    return createTraceFlowJourney(context);
  }
});
