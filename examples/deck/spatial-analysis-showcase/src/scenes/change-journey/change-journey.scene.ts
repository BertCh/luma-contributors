// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';

export default defineScene<Record<string, never>>({
  id: 'change-journey',
  title: 'From dated imagery to change objects',
  chapter: 'raster',
  order: 35,
  summary:
    'Track breaks across dated COG windows, then map change objects and count their area by administrative zone.',
  contributors: [
    'GPURasterWindow',
    'GPURasterReprojection',
    'GPURasterCellStatistics',
    'GPURasterBFASTMonitor',
    'GPURasterConnectedComponents',
    'GPURasterMaskPolygons',
    'GPURasterZonalStatistics'
  ],
  datasets: [],
  basemap: ground('paperSheet', {labels: 'none'}),
  furniture: {scaleBar: true, credit: 'Generated COG imagery and administrative zones'},
  initialView: {longitude: -122.99966, latitude: 37.9474, zoom: 19, bearing: 0, pitch: 0},
  options: [{kind: 'button', id: 'downloadObjects', label: 'Download Arrow file'}],
  readouts: [
    {id: 'firstBreakDate', label: 'Earliest break'},
    {id: 'objects', label: 'Change objects', format: 'integer'},
    {id: 'zoneAreas', label: 'Changed area by zone'}
  ],
  legends: () => [
    {
      kind: 'categories',
      title: 'Monitoring results',
      entries: [
        {label: 'Change object', color: [177, 73, 34], shape: 'swatch'},
        {label: 'Administrative zone', color: [86, 115, 138], shape: 'swatch'}
      ]
    }
  ],
  story: [
    {
      id: 'composite-history',
      title: 'Align dated windows',
      textAlternative:
        'Three outlined administrative zones span the tile. Two orange change objects touch only at one corner.',
      body: 'The east COG starts one column farther east. The graph aligns its samples with the west window and averages the valid observations for each date. Four composites form the history. BFAST evaluates the three following composites and skips missing observations.',
      controls: [],
      readouts: ['firstBreakDate']
    },
    {
      id: 'change-objects',
      title: 'Summarize and export',
      textAlternative:
        'The larger change object crosses the West and Central zone boundary. East has no changed cells.',
      body: 'Edge-connected changed cells form an object, even if their first break dates differ. The administrative zones count changed cells on the original analysis grid. The Arrow download contains the object polygons, their break dates, and the zone totals.',
      readouts: ['objects', 'zoneAreas'],
      controls: ['downloadObjects']
    }
  ],
  async create(context) {
    const {createChangeJourneyScene} = await import('./change-journey.display');
    return createChangeJourneyScene(context);
  }
});
