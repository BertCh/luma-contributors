// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapLayer} from '../session';
import {cloudTools} from './motion-cloud';
import {hexagonTools} from './motion-h3';
import {temporalTools, timeFields} from './motion-time';
import {analyzeTracks} from './motion-tracks';
import type {ProcessingTool, ToolField, ToolInput, ToolValues} from './types';

export {motionSamples} from './motion-samples';

const trackFields: ToolField[] = [
  {key: 'track', label: 'Track identifier', type: 'field', default: 'Track'},
  ...timeFields,
  {key: 'gap', label: 'Maximum gap (minutes)', type: 'number', min: 0.01, step: 0.01, default: 30}
];
const stopFields: ToolField[] = [
  ...trackFields,
  {
    key: 'slow',
    label: 'Maximum stop speed (m/s)',
    type: 'number',
    default: 0.3,
    min: 0,
    step: 0.01
  },
  {
    key: 'minutes',
    label: 'Minimum stop duration (minutes)',
    type: 'number',
    default: 5,
    min: 0,
    step: 0.1
  }
];

// The same selection is checked for all track tools when the workspace browses its tools.
const individualPointSelections = new WeakMap<MapLayer, WeakMap<readonly number[], boolean>>();

function hasIndividualPoints({layer, rows}: ToolInput) {
  let selections = individualPointSelections.get(layer);
  if (!selections) {
    selections = new WeakMap();
    individualPointSelections.set(layer, selections);
  }
  let valid = selections.get(rows);
  if (valid === undefined) {
    valid = rows.every(row => layer.features[row]?.geometry.type === 'Point');
    selections.set(rows, valid);
  }
  return valid;
}

const tracks = {
  group: 'Movement',
  engine: 'CPU',
  kinds: ['point'],
  minimumRows: 2,
  check: (input: ToolInput) => {
    const {layer, rows} = input;
    if (rows.length > 250000) return 'Filter to at most 250,000 observations.';
    if (!hasIndividualPoints(input))
      return 'Tracks require one point per timestamp. Split multipart features first.';
    if (layer.keys.length < 2 || !(layer.dates.length || layer.columns.length))
      return 'Include separate track IDs and timestamps.';
    return undefined;
  },
  validate: (_: ToolInput, values: ToolValues) =>
    values['track'] === values['time'] ? 'Choose separate track IDs and timestamps.' : undefined
} as const;

export const motionTools: ProcessingTool[] = [
  {
    ...tracks,
    id: 'track-quality',
    name: 'Track quality',
    templates: ['track-quality'],
    contributors: ['addTrackQualityRecipe', 'GPUTrajectoryOutlierFlags'],
    question: 'Which observations need checking?',
    description:
      'Sort by track and time. Flag duplicate times (2), excessive great-circle speeds (4) and long gaps (8). Point mode tests both legs at interior fixes and checks endpoints separately.',
    output:
      'Original points with review flags, step metrics, track length, duration, counts and peak speed',
    fields: [
      ...trackFields,
      {
        key: 'maximumSpeed',
        label: 'Maximum plausible speed (m/s)',
        type: 'number',
        min: 0,
        step: 0.1,
        default: 5
      },
      {
        key: 'mode',
        label: 'Speed test',
        type: 'select',
        default: 'point',
        options: [
          {label: 'Point · isolate displaced fixes', value: 'point'},
          {label: 'Step · test every arrival', value: 'step'}
        ]
      }
    ],
    run: input => analyzeTracks(input, 'quality')
  },
  {
    ...tracks,
    id: 'track-paths',
    name: 'Build paths',
    contributors: ['GPUTrajectoryMetrics'],
    question: 'How far and how fast did each track travel?',
    description:
      'Connect observations by timestamp. Tied times and long gaps split paths. Singletons are omitted. Distance is the sum of great-circle steps.',
    output:
      'Lines with elapsed seconds, length and displacement in meters, average and peak speed in m/s',
    fields: trackFields,
    run: input => analyzeTracks(input, 'paths')
  },
  {
    ...tracks,
    id: 'track-stops',
    name: 'Detect stops',
    contributors: ['GPUTrajectoryMetrics'],
    question: 'Where are extended pauses along each route?',
    description:
      'Group consecutive slow steps by elapsed time. Report the average position of each qualifying run. Long gaps and tied timestamps split a run.',
    output: 'Stop centers with UTC arrival and departure, observation count and dwell minutes',
    fields: stopFields,
    run: input => analyzeTracks(input, 'stops')
  },
  {
    ...tracks,
    id: 'fleet-dwell',
    name: 'Dwell by zone',
    templates: ['fleet-dwell'],
    contributors: ['addFleetDwellRecipe', 'addFleetDwellZoneEventsRecipe'],
    question: 'Which zones attract the longest visits?',
    description:
      'Assign the center of each sustained slow run to the first covering polygon in layer order, including boundaries. Ties in time and long gaps split runs. Stop centers outside zones are excluded.',
    output: 'All zones with visits, unique tracks, total and mean dwell minutes',
    fields: [...stopFields, {key: 'zones', label: 'Stop zones', type: 'layer', kinds: ['polygon']}],
    run: input => analyzeTracks(input, 'zones')
  },
  {
    ...tracks,
    id: 'track-resample',
    name: 'Resample tracks',
    contributors: ['GPUTrajectoryResample'],
    question: 'Where was each vehicle at regular intervals?',
    description:
      'Sample from each segment start through the last full interval. Linear interpolation uses the shorter longitude span. Omit singletons and split at long gaps and tied timestamps.',
    output: 'Up to 100,000 timestamped points with interpolation flags and step speeds in m/s',
    fields: [
      ...trackFields,
      {key: 'interval', label: 'Interval (seconds)', type: 'number', min: 1, step: 1, default: 30}
    ],
    run: input => analyzeTracks(input, 'resample')
  },
  ...hexagonTools,
  ...temporalTools,
  ...cloudTools
];
