// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma, type Device} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {
  COURTYARD,
  COURTYARD_RECEIVERS,
  COURTYARD_WEATHER,
  RECEIVER_PLANE_SHADOW_LENGTH_METERS,
  UPPER_PANEL_DIRECTIONS,
  getCourtyardPanelSkyFraction,
  getCourtyardSunVisibility,
  runRadiantCourtyard
} from './index';

const plan = document.querySelector<HTMLElement>('#courtyard-plan')!;
const receiverCards = document.querySelector<HTMLElement>('#receivers')!;
const status = document.querySelector<HTMLElement>('#compute-status')!;
const fractionFormat = new Intl.NumberFormat('en', {style: 'percent', maximumFractionDigits: 2});
const temperatureFormat = new Intl.NumberFormat('en', {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1
});

plan.style.setProperty(
  '--shadow-width',
  `${(100 * RECEIVER_PLANE_SHADOW_LENGTH_METERS) / COURTYARD.widthMeters}%`
);
document.querySelector('#courtyard-caption')!.textContent =
  `${COURTYARD.widthMeters} × ${COURTYARD.depthMeters} m courtyard · ` +
  `${COURTYARD.skylineHeightMeters} m walls east and west, terrain banks north and south · ` +
  `Shade shown at the ${COURTYARD.receiverHeightMeters} m receiver height`;

const weatherInputs = document.querySelector<HTMLDListElement>('#weather-inputs')!;
const {
  altitudeDegrees,
  azimuthDegrees,
  diffuseHorizontalIrradiance,
  directNormalIrradiance,
  groundAlbedo,
  groundEmissivity,
  skyEmissivity,
  skyTemperatureKelvin,
  wallAlbedo,
  wallEmissivity
} = COURTYARD_WEATHER;
for (const [label, value] of [
  ['Sun azimuth and elevation', `${azimuthDegrees}° / ${altitudeDegrees}°`],
  ['Direct normal irradiance', `${directNormalIrradiance} W/m²`],
  ['Diffuse horizontal irradiance', `${diffuseHorizontalIrradiance} W/m²`],
  ['Effective open-sky temperature', `${skyTemperatureKelvin} K`],
  ['Sky emissivity', skyEmissivity.toFixed(2)],
  ['Ground emissivity / albedo', `${groundEmissivity} / ${groundAlbedo}`],
  ['Wall emissivity / albedo', `${wallEmissivity} / ${wallAlbedo}`]
]) {
  const term = document.createElement('dt');
  term.textContent = label;
  const description = document.createElement('dd');
  description.textContent = value;
  weatherInputs.append(term, description);
}

function createPanelTable(receiver: (typeof COURTYARD_RECEIVERS)[number]): HTMLTableElement {
  const table = document.createElement('table');
  table.createCaption().textContent = 'Directional surfaces';
  const headings = table.createTHead().insertRow();
  for (const label of ['Panel', 'Sky', 'Terrain', 'Building', 'Ground']) {
    const heading = document.createElement('th');
    heading.scope = 'col';
    heading.textContent = label;
    headings.append(heading);
  }

  const rows = table.createTBody();
  for (const direction of [...UPPER_PANEL_DIRECTIONS, 'down'] as const) {
    const row = rows.insertRow();
    const name = document.createElement('th');
    name.scope = 'row';
    name.textContent = direction.charAt(0).toUpperCase() + direction.slice(1);
    row.append(name);
    if (direction === 'down') {
      row.insertCell().textContent = '—';
      row.insertCell().textContent = '—';
      row.insertCell().textContent = '—';
      writeSurface(row.insertCell(), 1, receiver.surfaces.groundTemperatureKelvin);
    } else {
      const [terrainFraction, buildingFraction, terrainTemperature, buildingTemperature] =
        receiver.surfaces[direction];
      row.insertCell().textContent = fractionFormat.format(
        getCourtyardPanelSkyFraction(receiver.surfaces, direction)
      );
      writeSurface(row.insertCell(), terrainFraction, terrainTemperature);
      writeSurface(row.insertCell(), buildingFraction, buildingTemperature);
      if (direction === 'up') {
        row.insertCell().textContent = '—';
      } else {
        writeSurface(row.insertCell(), 0.5, receiver.surfaces.groundTemperatureKelvin);
      }
    }
  }
  return table;
}

function writeSurface(cell: HTMLTableCellElement, fraction: number, temperatureKelvin: number) {
  cell.textContent = fractionFormat.format(fraction);
  if (fraction > 0) {
    const temperature = document.createElement('span');
    temperature.className = 'surface-temperature';
    temperature.textContent = `${temperatureFormat.format(temperatureKelvin)} K`;
    cell.append(temperature);
  }
}

const temperatureReadouts = COURTYARD_RECEIVERS.map(receiver => {
  const marker = document.createElement('span');
  marker.className = `marker ${receiver.id}`;
  marker.style.left = `${(100 * receiver.eastMeters) / COURTYARD.widthMeters}%`;
  marker.textContent = receiver.id === 'shaded' ? 'Shaded' : 'Sunlit';
  plan.append(marker);

  const card = document.createElement('article');
  card.className = `receiver ${receiver.id}`;
  const heading = document.createElement('h3');
  heading.id = `${receiver.id}-receiver-heading`;
  heading.textContent = receiver.label;
  card.setAttribute('aria-labelledby', heading.id);
  const visibility = document.createElement('p');
  visibility.className = 'visibility';
  visibility.textContent = `Sun visibility ${fractionFormat.format(
    getCourtyardSunVisibility(receiver.eastMeters)
  )}`;
  const readout = document.createElement('p');
  readout.className = 'receiver-temperature';
  readout.textContent = 'Pending';
  card.append(heading, visibility, readout, createPanelTable(receiver));
  receiverCards.append(card);
  return readout;
});

async function showTemperatures() {
  let device: Device | undefined;
  try {
    device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
    const result = await runRadiantCourtyard(device);
    if (result.status.approximation !== 1) {
      throw new Error('Expected the contributor to publish approximation = 1.');
    }
    let validCount = 0;
    for (const [index, readout] of temperatureReadouts.entries()) {
      const temperature = result.temperature[index];
      if (result.validity[index] === 1 && Number.isFinite(temperature)) {
        readout.textContent = `${temperatureFormat.format(temperature)} °C`;
        validCount++;
      } else {
        readout.textContent = 'Invalid';
      }
    }
    status.textContent = `WebGPU · Approximation · ${validCount} of ${COURTYARD_RECEIVERS.length} receivers valid`;
  } catch (error) {
    for (const readout of temperatureReadouts) readout.textContent = 'Unavailable';
    status.textContent = `WebGPU calculation unavailable. ${error instanceof Error ? error.message : String(error)}`;
  } finally {
    device?.destroy();
  }
}

void showTemperatures();
