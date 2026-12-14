// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma, type Device} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {getEarthSimulatorDevice} from './earth-simulator-device';
import {
  getEarthSimulatorDisplay,
  type EarthSimulatorDisplayLedger,
  type EarthSimulatorDisplayPanel
} from './earth-simulator-display-fields';
import {
  createEarthSimulatorInputs,
  EARTH_SIMULATOR_TERRAIN_SOURCE,
  EarthSimulator,
  type EarthSimulatorResult
} from './index';

const form = document.querySelector<HTMLFormElement>('#simulation-controls')!;
const controls = form.querySelector('fieldset')!;
const release = document.querySelector<HTMLSelectElement>('#tracer-release')!;
const requested = document.querySelector<HTMLInputElement>('#time-step')!;
const status = document.querySelector<HTMLParagraphElement>('#simulation-status')!;
const results = document.querySelector<HTMLElement>('#simulation-results')!;
const title = document.querySelector<HTMLHeadingElement>('#accepted-step')!;
const maps = document.querySelector<HTMLElement>('#simulation-maps')!;
const ledgers = document.querySelector<HTMLElement>('#simulation-ledgers')!;
document.querySelector('#terrain-source')!.textContent = EARTH_SIMULATOR_TERRAIN_SOURCE;

const numberFormat = new Intl.NumberFormat('en-US', {maximumSignificantDigits: 5});
function formatNumber(value: number): string {
  return value !== 0 && Math.abs(value) < 0.0001
    ? value.toExponential(2)
    : numberFormat.format(value);
}

function createRaster(
  shape: {width: number; height: number},
  {label, unit, values, validity, colors, minimum, maximum}: EarthSimulatorDisplayPanel
) {
  const figure = document.createElement('figure');
  const caption = document.createElement('figcaption');
  caption.textContent = `${label} (${unit})`;
  const canvas = document.createElement('canvas');
  canvas.width = shape.width;
  canvas.height = shape.height;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', `${label}, ${shape.width} by ${shape.height} cells, north up`);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('The browser could not open a raster canvas.');
  const picture = context.createImageData(shape.width, shape.height);
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (!validity[index] || !Number.isFinite(value)) continue;
    const position = Math.min(1, Math.max(0, (value - minimum) / (maximum - minimum)));
    const rampPosition = position * (colors.length - 1);
    const segment = Math.min(Math.floor(rampPosition), colors.length - 2);
    const fraction = rampPosition - segment;
    const offset = 4 * index;
    for (let component = 0; component < 3; component++) {
      picture.data[offset + component] =
        colors[segment][component] * (1 - fraction) + colors[segment + 1][component] * fraction;
    }
    picture.data[offset + 3] = 255;
  }
  context.putImageData(picture, 0, 0);

  const ramp = document.createElement('div');
  ramp.className = 'ramp';
  const colorStops = colors.map(color => `rgb(${color.join(',')})`).join(',');
  ramp.style.background = `linear-gradient(to right, ${colorStops})`;
  const scale = document.createElement('div');
  scale.className = 'scale';
  for (const value of minimum < 0 ? [minimum, 0, maximum] : [minimum, maximum]) {
    const label = document.createElement('span');
    label.textContent = formatNumber(value);
    scale.append(label);
  }
  figure.append(caption, canvas, ramp, scale);
  return figure;
}

function createLedger({label, rows}: EarthSimulatorDisplayLedger) {
  const section = document.createElement('section');
  section.className = 'ledger';
  const heading = document.createElement('h3');
  heading.textContent = label;
  const table = document.createElement('table');
  table.setAttribute('aria-label', label);
  const body = table.createTBody();
  for (const [rowLabel, value] of rows) {
    const row = body.insertRow();
    const header = document.createElement('th');
    header.scope = 'row';
    header.textContent = rowLabel;
    row.append(header);
    row.insertCell().textContent = formatNumber(value);
  }
  section.append(heading, table);
  return section;
}

function displayResult(result: EarthSimulatorResult) {
  const display = getEarthSimulatorDisplay(result);
  title.textContent = `Accepted step · ${formatNumber(result.timeStep)} s · ${result.width} × ${result.height} cells`;
  maps.replaceChildren(...display.panels.map(panel => createRaster(result, panel)));
  ledgers.replaceChildren(...display.ledgers.map(createLedger));
  results.hidden = false;
}

let device: Device | undefined;
window.addEventListener('pagehide', event => {
  if (!event.persisted) device?.destroy();
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (controls.disabled) return;
  controls.disabled = true;
  results.hidden = true;
  status.textContent = 'Running runoff, sediment, and tracer on the GPU…';
  try {
    const inputs = createEarthSimulatorInputs(
      release.value === 'tributary' ? 'tributary' : 'upstream',
      requested.valueAsNumber
    );
    const simulation = new EarthSimulator(inputs);
    device = await getEarthSimulatorDevice(device, () =>
      luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]})
    );
    const result = await simulation.run(device);
    displayResult(result);
    status.textContent =
      result.timeStep < Math.fround(inputs.timeStep)
        ? 'Runoff shortened the requested step to satisfy its stability bound.'
        : 'All three stages completed the requested step.';
  } catch (error) {
    status.textContent = error instanceof Error ? error.message : String(error);
  } finally {
    controls.disabled = false;
  }
});
