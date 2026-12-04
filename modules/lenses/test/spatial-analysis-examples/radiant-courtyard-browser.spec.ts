// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {COURTYARD_RECEIVERS} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/radiant-courtyard/courtyard-inputs';
import {getCourtyardTemperatureReference} from './radiant-courtyard-oracle';

const COURTYARD_ENTRY =
  '/examples/deck/spatial-analysis-showcase/src/scenes/radiant-courtyard/index.html';
const DIRECTIONS = ['up', 'north', 'east', 'south', 'west'] as const;
const PANEL_LABELS = ['Up', 'North', 'East', 'South', 'West', 'Down'];
const percentFormat = new Intl.NumberFormat('en', {style: 'percent', maximumFractionDigits: 2});

function expectSurface(cell: HTMLTableCellElement, fraction: number, temperatureKelvin: number) {
  expect(cell.firstChild?.textContent).toBe(percentFormat.format(fraction));
  expect(cell.querySelector('.surface-temperature')?.textContent).toBe(
    fraction > 0 ? `${temperatureKelvin.toFixed(1)} K` : undefined
  );
}

it('opens the direct HTML entry and displays both named receivers and their panel inputs', async () => {
  // Navigate to the real Vite HTML entry so a broken script tag fails the test.
  const frame = document.createElement('iframe');
  frame.title = 'Mean radiant temperature courtyard';
  frame.src = COURTYARD_ENTRY;
  document.body.append(frame);
  try {
    await expect
      .poll(() => frame.contentDocument?.querySelector('[role="status"]')?.textContent, {
        timeout: 45_000
      })
      .toBe('WebGPU · Approximation · 2 of 2 receivers valid');

    const page = frame.contentDocument!;
    expect(page.querySelector('h1')?.textContent).toBe('Mean radiant temperature');
    const cards = Array.from(page.querySelectorAll<HTMLElement>('#receivers > article'));
    expect(cards).toHaveLength(2);
    const temperatures = getCourtyardTemperatureReference();
    for (const [index, name] of ['Shaded receiver', 'Sunlit receiver'].entries()) {
      const card = cards.find(candidate => candidate.querySelector('h3')?.textContent === name);
      if (!card) throw new Error(`Missing receiver card: ${name}`);
      expect(card.querySelector('.receiver-temperature')?.textContent, name).toBe(
        `${temperatures[index].toFixed(1)} °C`
      );
      expect(card.querySelector('.visibility')?.textContent, name).toBe(
        index === 0 ? 'Sun visibility 0%' : 'Sun visibility 100%'
      );

      const rows = Array.from(card.querySelectorAll<HTMLTableRowElement>('tbody tr'));
      expect(
        rows.map(row => row.cells[0]?.textContent),
        name
      ).toEqual(PANEL_LABELS);
      const {surfaces} = COURTYARD_RECEIVERS[index];
      for (const [rowIndex, direction] of DIRECTIONS.entries()) {
        const [terrainFraction, buildingFraction, terrainTemperature, buildingTemperature] =
          surfaces[direction];
        const [, sky, terrain, building, ground] = rows[rowIndex].cells;
        const ceiling = direction === 'up' ? 1 : 0.5;
        expect(sky.textContent).toBe(
          percentFormat.format(ceiling - terrainFraction - buildingFraction)
        );
        expectSurface(terrain, terrainFraction, terrainTemperature);
        expectSurface(building, buildingFraction, buildingTemperature);
        if (direction === 'up') {
          expect(ground.textContent).toBe('—');
        } else {
          expectSurface(ground, 0.5, surfaces.groundTemperatureKelvin);
        }
      }
      const [, sky, terrain, building, ground] = rows[5].cells;
      expect([sky.textContent, terrain.textContent, building.textContent]).toEqual(['—', '—', '—']);
      expectSurface(ground, 1, surfaces.groundTemperatureKelvin);
    }
  } finally {
    frame.remove();
  }
});
