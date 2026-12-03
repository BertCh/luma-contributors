// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {mkdir, writeFile} from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import {parseArgs} from 'node:util';
import {chromium} from 'playwright';
import {
  collectPageDiagnostics,
  probeWebGPU
} from '../../../../scripts/playwright/collect-page-diagnostics.mjs';
import {getPlaywrightLaunchOptions} from '../../../../scripts/playwright/get-playwright-launch-options.mjs';
import {resolveExampleUrl} from '../../../../scripts/playwright/resolve-example-url.mjs';
import {OPEN_FREE_MAP_STYLE_URLS} from '../../openfreemap.ts';

const DEFAULT_URL = 'http://127.0.0.1:5313/';
const DEFAULT_OUTPUT = '/tmp/spatial-analysis-explorer-check';
const COMPLETION_TIMEOUT_MILLISECONDS = 90_000;
const MODE_ID = 'validity';
const READOUT_LABEL = 'Valid polygons';
// The synthetic catalog supplies a 4 by 3 grid, and Validity adds seven valid demo polygons.
const EXPECTED_READOUT = '19 of 19 (12 ZIPs + 7 synthetic)';

const {values: options} = parseArgs({
  options: {
    url: {type: 'string', default: DEFAULT_URL},
    base: {type: 'string'},
    output: {type: 'string', default: DEFAULT_OUTPUT},
    help: {type: 'boolean', short: 'h'}
  }
});
if (options.help) {
  console.log(`Usage: node scripts/check-explorer.mjs [options]

Options:
  --url <url>            Explorer origin or entry URL (default: ${DEFAULT_URL})
  --base <path>          Site path (default: / for an origin URL; overrides an entry path)
  --output <directory>   JSON report directory (default: ${DEFAULT_OUTPUT})

The check waits for the Validity GPU readback on synthetic data and exits nonzero on failure.`);
  process.exit(0);
}
if (!options.output) throw new Error('--output requires a directory.');

const exampleUrl = resolveExampleUrl(options.url, options.base);
exampleUrl.searchParams.set('mode', MODE_ID);
exampleUrl.searchParams.set('data', 'synthetic');
const outputDirectory = path.resolve(options.output);
const reportPath = path.join(outputDirectory, 'report.json');
await mkdir(outputDirectory, {recursive: true});

const report = {
  url: exampleUrl.toString(),
  modeId: MODE_ID,
  expectedReadout: EXPECTED_READOUT,
  observedReadout: null,
  webgpu: null,
  webgpuErrors: [],
  diagnostics: null,
  errors: []
};
try {
  const browser = await chromium.launch(
    getPlaywrightLaunchOptions({headless: true, backend: 'webgpu-core'})
  );
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 960}});
    await checkExplorer(page);
  } finally {
    await browser.close();
  }
} catch (error) {
  report.errors.push(error instanceof Error ? error.message : String(error));
}

await writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`);
console.log(`[check] Report: ${reportPath}`);
if (report.errors.length) {
  for (const error of report.errors) console.error(`[FAIL] ${error}`);
  process.exitCode = 1;
} else {
  console.log(`[PASS] ${READOUT_LABEL}: ${report.observedReadout}`);
}

async function checkExplorer(page) {
  const {diagnostics, dispose} = collectPageDiagnostics(page);
  report.diagnostics = diagnostics;
  try {
    await page.addInitScript(() => {
      const deviceErrors = [];
      globalThis.__explorerWebGPUErrors = deviceErrors;
      const adapterPrototype = globalThis.GPUAdapter?.prototype;
      if (!adapterPrototype) return;
      const requestDevice = adapterPrototype.requestDevice;
      adapterPrototype.requestDevice = async function (...deviceArguments) {
        const device = await requestDevice.apply(this, deviceArguments);
        device.addEventListener('uncapturederror', ({error}) => {
          deviceErrors.push({name: error.name, message: error.message});
        });
        void device.lost.then(({reason, message}) => {
          if (reason !== 'destroyed') deviceErrors.push({name: 'GPUDeviceLost', message});
        });
        return device;
      };
    });
    // Keep the GPU check independent of the third-party basemap service.
    await page.route(OPEN_FREE_MAP_STYLE_URLS.dark, route =>
      route.fulfill({
        headers: {'access-control-allow-origin': '*'},
        json: {version: 8, sources: {}, layers: []}
      })
    );

    const response = await page.goto(exampleUrl.toString(), {waitUntil: 'domcontentloaded'});
    if (!response?.ok()) {
      throw new Error(
        `Explorer entry failed to load (HTTP status ${response?.status() ?? 'unknown'}).`
      );
    }
    const outcome = await page.waitForFunction(
      ({modeId, label}) => {
        const state = globalThis.spatialAnalysisExplorer;
        if (state?.error) return {error: state.error};
        if (state?.modeId !== modeId || !state.ready) return null;
        const row = [...document.querySelectorAll('[data-mode-readouts] > div')].find(
          element => element.firstElementChild?.textContent === label
        );
        const value = row?.lastElementChild?.textContent?.trim();
        return value && value !== '...' ? {value} : null;
      },
      {modeId: MODE_ID, label: READOUT_LABEL},
      {timeout: COMPLETION_TIMEOUT_MILLISECONDS}
    );
    const result = await outcome.jsonValue();
    if (result.error) throw new Error(`Explorer failed: ${result.error}`);
    report.observedReadout = result.value;
    if (result.value !== EXPECTED_READOUT) {
      report.errors.push(`${READOUT_LABEL}: expected ${EXPECTED_READOUT}, got ${result.value}.`);
    }
    report.webgpu = await probeWebGPU(page);
    if (!report.webgpu.adapter) report.errors.push('Browser has no WebGPU adapter.');
  } finally {
    try {
      report.webgpuErrors = await page.evaluate(() => globalThis.__explorerWebGPUErrors ?? []);
    } catch (error) {
      report.errors.push(`Could not collect WebGPU diagnostics: ${String(error)}`);
    }
    if (report.webgpuErrors.length) {
      report.errors.push(`${report.webgpuErrors.length} WebGPU device error(s).`);
    }
    const consoleErrors = diagnostics.consoleMessages.filter(message => message.type === 'error');
    if (consoleErrors.length) {
      report.errors.push(`${consoleErrors.length} browser console error(s).`);
    }
    if (diagnostics.pageErrors.length) {
      report.errors.push(`${diagnostics.pageErrors.length} uncaught page error(s).`);
    }
    dispose();
  }
}
