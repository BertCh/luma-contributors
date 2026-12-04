// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createDataCatalog} from '../../../../examples/deck/spatial-analysis-showcase/src/data/catalog';
import {DeckHost} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/deck-host';
import {StoryView} from '../../../../examples/deck/spatial-analysis-showcase/src/shell/story-view';
import {EXPECTED_OBSERVED_TRIPS, solveGravityOddsRatio} from './trace-flow-journey-oracle';

it('renders the four observed and fitted OD pairs on the assignment story step', async () => {
  const host = new DeckHost({
    theme: 'light',
    initialView: {longitude: 0.0009, latitude: 0.00045, zoom: 17.2}
  });
  const story = new StoryView({
    getHost: () => host,
    catalog: createDataCatalog({forceSynthetic: true}),
    hasWebGPU: true
  });
  const root = document.createElement('main');
  root.style.width = '100%';
  root.style.height = '720px';
  document.body.append(root);
  try {
    await story.mount(root, {
      name: 'story',
      sceneId: 'trace-flow-journey',
      stepId: 'assign',
      options: null
    });
    expect(host.state.error).toBeNull();
    const step = root.querySelector('.step-readouts');
    expect(step?.querySelector('[data-readout-value="od-summary"]')?.textContent).toBe(
      '7 trips in 4 pairs'
    );
    const chart = step?.querySelector('[data-readout-id="od-comparison"] .readout-chart');
    expect(chart?.querySelectorAll('g.chart-dumbbell')).toHaveLength(4);
    const table = chart?.querySelector<HTMLDetailsElement>('details.chart-table');
    if (!table) throw new Error('Assignment step is missing its OD values table');
    table.open = true;
    const labels = ['West → East', 'West → North', 'South → East', 'South → North'];
    const {fitted} = solveGravityOddsRatio(-1.75);
    const rows = [...table.querySelectorAll<HTMLTableRowElement>('tbody tr')];
    expect(rows.map(row => [...row.cells].map(cell => cell.textContent))).toEqual(
      labels.map((label, row) => [
        label,
        EXPECTED_OBSERVED_TRIPS[row].toFixed(2),
        fitted[row].toFixed(2)
      ])
    );
  } finally {
    story.unmount();
    host.destroy();
    root.remove();
  }
}, 120_000);
