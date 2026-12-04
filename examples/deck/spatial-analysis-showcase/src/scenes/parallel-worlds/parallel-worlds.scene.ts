// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';
import {
  ARRIVAL_RAMP_RANGE,
  BARRIER_COLOR,
  FREQUENCY_RAMP_RANGE,
  OMITTED_COLOR,
  PARALLEL_WORLDS_BOUNDS,
  PARALLEL_WORLDS_DEFAULT_DEADLINE,
  PARALLEL_WORLDS_ID,
  PARALLEL_WORLDS_MAXIMUM_DEADLINE,
  UNREACHED_COLOR,
  type ParallelWorldsOptions
} from './parallel-worlds-data';

export default defineScene<ParallelWorldsOptions>({
  id: PARALLEL_WORLDS_ID,
  title: 'Parallel Worlds',
  chapter: 'hydrology',
  order: 95,
  summary:
    'Compare fire arrival across three synthetic scenarios and see how a failed run changes the deadline count.',
  contributors: ['GPURasterFireSpreadEnsemble', 'GPURasterFireSpread', 'GPUEnsembleFold'],
  datasets: [],
  basemap: ground('relief'),
  initialView: {longitude: 0, latitude: 0, zoom: 4.5},
  options: [
    {
      kind: 'slider',
      id: 'arrivalDeadline',
      label: 'Arrival deadline',
      apply: 'param',
      min: 0,
      max: PARALLEL_WORLDS_MAXIMUM_DEADLINE,
      step: 0.25,
      default: PARALLEL_WORLDS_DEFAULT_DEADLINE,
      unit: 's',
      help: 'A cell counts as reached when its arrival time is at or before this deadline.'
    }
  ],
  story: [
    {
      id: 'compare-arrivals',
      title: 'Fire reaches the next cell at different times',
      body: 'Each strip uses the same five cells, with an impassable barrier in the middle. The top strip spreads equally in all directions. The east ignition spreads fastest toward the east, so its first step west takes about 13.93 seconds.',
      evidence:
        'The labels show seconds since ignition. A zero marks an ignition, and warmer colors mark earlier arrivals.',
      textAlternative:
        'The west world reaches cells one and two at 0 and 1 second. The east world reaches cells four and five at about 13.93 and 0 seconds.',
      camera: {bounds: PARALLEL_WORLDS_BOUNDS},
      controls: []
    },
    {
      id: 'omitted-world',
      title: 'Two ignitions exceed the frontier capacity',
      body: 'The middle strip starts with two ignitions and has space for one frontier cell. The solver preserves both ignition times, then reports overflow before taking a spread step.',
      evidence:
        'The deadline row omits this entire world. Its provisional zeros still appear in the middle strip.',
      textAlternative:
        'The partial middle strip shows zero seconds in columns one and five, the two ignition cells. The frontier overflows and the entire strip is omitted from the deadline summary.',
      readouts: ['omittedWorlds'],
      controls: []
    },
    {
      id: 'count-by-deadline',
      title: 'The deadline uses two eligible worlds',
      body: 'The bottom strip shows the fraction of eligible worlds that reach each cell by the deadline. Hover a bottom cell to see its denominator. At one second, the cell next to the west ignition counts because arrival exactly at the deadline is included.',
      textAlternative:
        'At the one-second deadline, the five cells show 50%, 50%, 0%, 0% and 50%. Each percentage uses two eligible worlds.',
      readouts: ['eligibleWorlds'],
      options: {arrivalDeadline: PARALLEL_WORLDS_DEFAULT_DEADLINE},
      controls: ['arrivalDeadline']
    },
    {
      id: 'later-arrivals',
      title: 'A later deadline includes the westward step',
      body: 'Lower **Arrival deadline** below from 15 to 13 seconds and watch the second cell from the right. The arrival time in the east strip stays the same while the fraction in the bottom strip changes.',
      textAlternative:
        'Column four in the deadline strip changes from 50% at 15 seconds to 0% at 13 seconds. The east world reaches that column at about 13.93 seconds.',
      caveat:
        'These fractions describe the two eligible synthetic worlds. A forecast would require calibrated inputs and many more scenarios.',
      options: {arrivalDeadline: 15},
      controls: ['arrivalDeadline'],
      readouts: ['eligibleWorlds', 'omittedWorlds']
    }
  ],
  about: {
    what: 'GPURasterFireSpreadEnsemble uses the same head-rate raster and barrier across worlds. Each world has its own ignition mask, spread settings and results.',
    howToRead:
      'The strips are a diagram of the same one-metre cells. Hover for arrival times, the reason for exclusion, or the number of eligible worlds at a cell.'
  },
  legends: () => [
    {
      kind: 'ramp',
      title: 'Arrival time',
      ramp: 'inferno',
      extent: [0, PARALLEL_WORLDS_MAXIMUM_DEADLINE],
      range: ARRIVAL_RAMP_RANGE,
      reverse: true,
      unit: 's'
    },
    {
      kind: 'categories',
      title: 'Cell state',
      entries: [
        {color: BARRIER_COLOR, label: 'Barrier (×)'},
        {color: UNREACHED_COLOR, label: 'Unreached (–)'},
        {color: OMITTED_COLOR, label: 'Partial world'}
      ]
    },
    {
      kind: 'ramp',
      title: 'Eligible worlds reaching a cell by the deadline',
      ramp: 'viridis',
      extent: [0, 1],
      range: FREQUENCY_RAMP_RANGE,
      labels: ['0%', '100%']
    }
  ],
  readouts: [
    {id: 'eligibleWorlds', label: 'Worlds included', format: 'integer'},
    {id: 'omittedWorlds', label: 'Worlds omitted', format: 'text'}
  ],
  create: async context => (await import('./index')).createParallelWorldsScene(context)
});
