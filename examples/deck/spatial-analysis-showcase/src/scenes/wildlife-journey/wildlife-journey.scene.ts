// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';
import {
  WILDLIFE_BARRIER_COLOR,
  WILDLIFE_CORRIDOR_COLOR,
  WILDLIFE_HIGH_COLOR,
  WILDLIFE_LOW_COLOR,
  WILDLIFE_SINK_COLOR,
  WILDLIFE_SOURCE_COLOR,
  type WildlifeJourneyOptions
} from './wildlife-journey.style';

export default defineScene<WildlifeJourneyOptions>({
  id: 'wildlife-journey',
  title: 'From wildlife tracks to a connectivity corridor',
  chapter: 'movement',
  order: 10,
  summary:
    'Estimate utilization from two synthetic tracks, turn it into resistance, and trace the circuit current through a gap in a barrier.',
  contributors: ['GPUBrownianBridgeUtilization', 'addRasterResistanceConnectivityRecipe'],
  datasets: [],
  initialView: {longitude: 0.0025, latitude: 0.0015, zoom: 15.7},
  basemap: ground('paperSheet', {labels: 'none'}),
  furniture: {
    credit: 'Original synthetic tracks and grid',
    caveat:
      'The resistance mapping and corridor cutoff are illustrative. Ecological calibration remains open.'
  },
  options: [
    {
      kind: 'select',
      id: 'layer',
      label: 'Map shows',
      apply: 'param',
      default: 'utilization',
      options: [
        {value: 'utilization', label: 'Bridge utilization'},
        {value: 'resistance', label: 'Modeled resistance'},
        {value: 'current', label: 'Circuit current and corridor'}
      ]
    },
    {
      kind: 'select',
      id: 'barrier',
      label: 'Barrier',
      apply: 'param',
      default: 'opening',
      options: [
        {value: 'opening', label: 'Open gap'},
        {value: 'closed', label: 'Close gap'}
      ]
    }
  ],
  readouts: [
    {id: 'effectiveResistance', label: 'Effective resistance'},
    {id: 'corridorCells', label: 'Corridor cells'}
  ],
  legends: ({layer}) => [
    {
      kind: 'ramp',
      title:
        layer === 'utilization'
          ? 'Utilization / traversable peak'
          : layer === 'resistance'
            ? 'Modeled resistance'
            : 'Cell current (A)',
      ramp: 'viridis',
      colors: [WILDLIFE_LOW_COLOR, WILDLIFE_HIGH_COLOR],
      extent: layer === 'resistance' ? [1, 9] : [0, 1]
    },
    {
      kind: 'categories',
      title: 'Grid features',
      entries: [
        {value: 1, label: 'Source habitat cell', color: WILDLIFE_SOURCE_COLOR},
        {value: 2, label: 'Sink habitat cell', color: WILDLIFE_SINK_COLOR},
        ...(layer === 'utilization'
          ? []
          : [{value: 3, label: 'Impassable barrier', color: WILDLIFE_BARRIER_COLOR}]),
        ...(layer === 'current'
          ? [{value: 4, label: 'Corridor (≥ 0.55 A)', color: WILDLIFE_CORRIDOR_COLOR}]
          : [])
      ]
    }
  ],
  story: [
    {
      id: 'utilization',
      title: 'Estimate where the animals spend time',
      textAlternative: 'Two short tracks over a 5 by 3 grid of sampled bridge density.',
      body: 'A Brownian bridge uses elapsed time and location error to estimate utilization between consecutive fixes. The circles mark fixes. Each grid cell samples the resulting duration-weighted density at its centre.',
      options: {layer: 'utilization', barrier: 'opening'},
      controls: []
    },
    {
      id: 'resistance',
      title: 'Map utilization to positive resistance',
      textAlternative:
        'A resistance gradient runs from low values around the habitat cells to high values near the barrier.',
      body: 'Resistance is **1 + 8 × (1 − density / peak)**, using the maximum density among traversable cells. The source and sink are the density peaks in the western and eastern boundary columns. The barrier removes cells from the circuit. When open, the gap is at the south edge.',
      options: {layer: 'resistance', barrier: 'opening'},
      controls: ['layer']
    },
    {
      id: 'corridor',
      title: 'Follow the current through the opening',
      textAlternative:
        'The open gap carries one amp and anchors the outlined corridor. Closing it clears the current map.',
      body: 'With the gap open, one amp flows between the habitat cells and passes through the opening. Four-neighbour branches use the mean of the two cell resistances. The gold outlines identify cells carrying at least **0.55 A**. Close the gap to remove the through-current and its corridor.',
      options: {layer: 'current', barrier: 'opening'},
      controls: ['layer', 'barrier'],
      readouts: ['effectiveResistance', 'corridorCells']
    },
    {
      id: 'disconnected',
      title: 'Close the gap',
      textAlternative:
        'A continuous barrier separates the habitat cells when closed. Reopening the gap restores the current and corridor.',
      body: 'With the gap closed, the two habitat cells are disconnected. The effective resistance readout reports the disconnection, and the map has no corridor. Reopen the gap to restore through-current.',
      options: {layer: 'current', barrier: 'closed'},
      controls: ['barrier'],
      readouts: ['effectiveResistance', 'corridorCells']
    }
  ],
  create: async context => {
    const {createWildlifeJourney} = await import('./wildlife-journey.display');
    return createWildlifeJourney(context);
  }
});
