// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readBands, runNetwork} from './network-analysis';
import type {ProcessingTool, ToolField, ToolInput, ToolValues} from './types';

export {networkSamples} from './network-samples';

const facilities: ToolField = {
  key: 'facilities',
  label: 'Facilities',
  type: 'layer',
  kinds: ['point']
};
const demand: ToolField = {key: 'demand', label: 'Demand points', type: 'layer', kinds: ['point']};
const origin: ToolField = {
  key: 'origin',
  label: 'Start row',
  type: 'number',
  min: 1,
  default: 1,
  step: 1,
  hint: 'Row numbers start at 1.'
};
const oneWay: ToolField = {
  key: 'oneWay',
  default: 'oneWay',
  label: 'One-way field',
  type: 'field',
  optional: true,
  hint: '1 or yes for forward, −1 for reverse, 0 or no for both.'
};
const snap: ToolField = {
  key: 'snap',
  label: 'Snap distance (m)',
  type: 'number',
  min: 0,
  max: 10000,
  default: 250,
  hint: 'Selected points must snap to a segment. Travel excludes off-street distance.'
};
const budget: ToolField = {
  key: 'budget',
  label: 'Travel budget (min)',
  type: 'number',
  min: 0,
  default: 5,
  step: 0.1
};
const weight: ToolField = {
  key: 'weight',
  label: 'Demand weight',
  type: 'numeric',
  from: 'demand',
  optional: true,
  hint: 'Leave blank to count each point once.'
};
const travel: ToolField[] = [
  {
    key: 'cost',
    label: 'Travel times',
    type: 'select',
    default: 'speed',
    options: [
      {label: 'Estimate from speed', value: 'speed'},
      {label: 'Use street attributes', value: 'field'}
    ]
  },
  {
    key: 'speed',
    label: 'Speed (km/h)',
    type: 'number',
    default: 30,
    min: 0.1,
    max: 1000,
    step: 0.1,
    when: {key: 'cost', value: 'speed'}
  },
  {
    key: 'minutes',
    label: 'Forward minutes',
    type: 'numeric',
    when: {key: 'cost', value: 'field'},
    hint: 'Total for each street, distributed by segment length.'
  },
  {
    key: 'reverse',
    label: 'Reverse minutes',
    type: 'numeric',
    optional: true,
    when: {key: 'cost', value: 'field'},
    hint: 'Leave blank for the same time in either direction.'
  },
  oneWay,
  snap
];
const common = {group: 'Network', kinds: ['line'], engine: 'CPU'} as const;
const streets = 'Local streets connect at shared vertices only. ';

function checkSelectedStops({layers}: ToolInput, values: ToolValues) {
  const starts = layers.find(layer => layer.id === values['facilities']);
  const destinations = layers.find(layer => layer.id === values['demand']);
  if (starts && Number(values['origin']) > starts.count)
    return 'Choose a start row from 1 to ' + starts.count + '.';
  if (destinations && Number(values['destination']) > destinations.count)
    return 'Choose a destination row from 1 to ' + destinations.count + '.';
  if (starts && starts === destinations && values['origin'] === values['destination'])
    return 'Choose different start and destination rows.';
  return undefined;
}

export const networkTools: ProcessingTool[] = [
  {
    ...common,
    id: 'network-junctions',
    name: 'Street junctions',
    question: 'Where are the dead ends and busy intersections?',
    description: streets + 'Count distinct neighbors and directed links at every vertex.',
    output: 'Nodes with degree, incoming and outgoing links, and dead-end flags.',
    fields: [oneWay],
    contributors: ['GPUStreetStatistics', 'GPUNetworkAudit'],
    run: input => runNetwork('junctions', input)
  },
  {
    ...common,
    id: 'network-route',
    name: 'Fastest route',
    question: 'Which route takes the least time?',
    description:
      streets +
      'Choose one point from each layer. Follow the fastest directed path between their projections onto the streets.',
    output: 'Route line with minutes and distances to the street.',
    fields: [
      {...facilities, label: 'Start points'},
      origin,
      {...demand, label: 'Destination points'},
      {key: 'destination', label: 'Destination row', type: 'number', min: 1, default: 1, step: 1},
      ...travel
    ],
    contributors: ['GPUNetworkReachability', 'GPUNetworkPathExtraction'],
    validate: checkSelectedStops,
    run: input => runNetwork('route', input)
  },
  {
    ...common,
    id: 'network-nearest',
    name: 'Nearest facility by road',
    question: 'Which facility can each person reach fastest?',
    description:
      streets + 'Travel from demand toward facilities. Exact ties favor the earliest facility row.',
    output:
      'Demand points with facility, travel minutes and snap distance. Unreachable times are blank.',
    fields: [facilities, demand, ...travel],
    contributors: ['GPUNetworkServiceAreas', 'GPUNetworkNearestPOIs'],
    run: input => runNetwork('nearest', input)
  },
  {
    ...common,
    id: 'network-reachability',
    name: 'Network reachability',
    engine: 'WebGPU',
    question: 'Which junctions can I reach within my travel budget?',
    description:
      streets +
      'Route outward from one point. Reads one float32 per vertex and snapped location plus a convergence flag, up to 400,008 bytes.',
    output: 'Nodes with travel time, origin and budget flags. Unreachable times are blank.',
    fields: [{...facilities, label: 'Start points'}, origin, budget, ...travel],
    contributors: ['GPUNetworkReachability'],
    validate: checkSelectedStops,
    run: input => runNetwork('reachability', input)
  },
  {
    ...common,
    id: 'network-bands',
    name: 'Drive-time bands',
    question: 'How much demand lies in each travel time band?',
    description:
      streets +
      'Travel outward from all facilities and count each demand point in the first band it reaches. Upper bounds are inclusive.',
    output: 'Demand points colored by upper time limit, with a summary for each band.',
    fields: [
      facilities,
      demand,
      weight,
      {
        key: 'bands',
        label: 'Band limits (min)',
        type: 'text',
        default: '2, 5, 10',
        hint: 'Up to 12 increasing values separated by commas.'
      },
      ...travel
    ],
    templates: ['drive-time-bands'],
    contributors: ['GPUNetworkServiceAreas', 'addDriveTimeCatchmentRecipe'],
    validate: (_input, values) => {
      try {
        readBands(values['bands']);
        return undefined;
      } catch (error) {
        return (error as Error).message;
      }
    },
    run: input => runNetwork('bands', input)
  },
  {
    ...common,
    id: 'network-catchment',
    name: 'Reachable demand',
    question: 'How much demand can each facility reach?',
    description:
      streets +
      'Measure each facility independently. Demand in overlapping catchments counts for every facility within reach.',
    output: 'Facility points with reachable totals and point counts.',
    fields: [facilities, demand, weight, budget, ...travel],
    templates: ['drive-time-catchments'],
    contributors: ['GPUNetworkAccessibility', 'GPUNetworkReachability'],
    run: input => runNetwork('catchment', input)
  },
  {
    ...common,
    id: 'network-disruption',
    name: 'Street closure impact',
    question: 'Who loses access when streets close?',
    description:
      streets +
      'Compare travel toward facilities before and after a closure. Keep snapped locations fixed and distinguish longer trips from a complete loss of access.',
    output: 'Demand points with delay, lost opportunities and cut-off flags.',
    fields: [
      facilities,
      demand,
      {
        key: 'closure',
        default: 'closed',
        label: 'Closure field',
        type: 'field',
        hint: '1 or true closes a street. Use 0 or false for open streets.'
      },
      {
        key: 'opportunities',
        label: 'Facility weight',
        type: 'numeric',
        from: 'facilities',
        optional: true,
        hint: 'Leave blank to count each facility once.'
      },
      budget,
      ...travel
    ],
    templates: ['network-disruption'],
    contributors: ['addNetworkDisruptionRecipe', 'GPUNetworkServiceAreas'],
    run: input => runNetwork('disruption', input)
  }
];
