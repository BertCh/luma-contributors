// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Verifies live operation runs (src/gpu/runs/entries/<group>/<entry id>.ts) on real WebGPU.
//
// Usage (from the website directory):
//   node scripts/verify-runs.mjs                              all runs
//   node scripts/verify-runs.mjs --group spatial-statistics   every run of one group
//   node scripts/verify-runs.mjs local-morans-i raster-arithmetic   specific entry ids
// Options:
//   --port 3301        port of the harness server; started (and stopped) here when not running
//   --themes dark,light   themes to render (the checks run on the first; others must not be blank)
//   --out <dir>        report folder (default: website/.reports/runs)
//   --headed           show the browser
//   --run-timeout-ms <milliseconds>       deadline per run and theme, including retries (180000)
//   --overall-timeout-ms <milliseconds>   deadline for the invocation (7200000)
// The published <out>/<group>.json names the generation holding its full-size screenshots and sheets.
//
// Per run it checks: starts on WebGPU; no GPU validation errors or console errors; canvas not blank;
// the picture changes when parameters move (reports inert sliders); and the picture differs from
// an inputs-only render (the operation's output is what is drawn). It writes <out>/<group>.json and
// the contact sheet for that generation. Exit code 1 when any run fails.

import {spawn} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import {once} from 'node:events';
import {mkdir, mkdtemp, readdir, rename, rm, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {VerificationTimeoutError, withVerificationDeadline} from './run-verification-deadline.mjs';
import {createVerificationBrowserClient, superviseVerification} from './run-verification-supervisor.mjs';

const websiteDirectory = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DEFAULT_OUT = path.join(websiteDirectory, '.reports/runs');
const RUN_TIMEOUT_MILLISECONDS = 180_000;
const OVERALL_TIMEOUT_MILLISECONDS = 7_200_000;
const SETTLEMENT_TIMEOUT_MILLISECONDS = 60_000;
const MAXIMUM_TIMER_MILLISECONDS = 2_147_483_647;
const CHANGE_THRESHOLD = 0.002; // fraction of pixels that must differ
// Pointer gesture: positions across the canvas (0 to 1, y down) the verifier visits.
const POINTER_POSITIONS = [
  [0.25, 0.3],
  [0.75, 0.3],
  [0.5, 0.5],
  [0.25, 0.72],
  [0.75, 0.72]
];
// A moving glyph alone changes about 0.1 to 0.3% of pixels; the picture must change more than that.
const POINTER_CHANGE_THRESHOLD = 0.004;
const BLANK_THRESHOLD = 0.01; // fraction of pixels that must differ from the background

function readTimeout(argument, value) {
  const milliseconds = Number(value);
  if (!Number.isInteger(milliseconds) || milliseconds < 1 || milliseconds > MAXIMUM_TIMER_MILLISECONDS) {
    throw new Error(`verify-runs ${argument} must be an integer from 1 to ${MAXIMUM_TIMER_MILLISECONDS} milliseconds`);
  }
  return milliseconds;
}

export function parseArguments(argv) {
  const options = {
    port: 3301,
    themes: ['dark'],
    out: DEFAULT_OUT,
    group: null,
    ids: [],
    headed: false,
    runTimeoutMilliseconds: RUN_TIMEOUT_MILLISECONDS,
    overallTimeoutMilliseconds: OVERALL_TIMEOUT_MILLISECONDS
  };
  for (let index = 0; index < argv.length; index++) {
    const argument = argv[index];
    if (argument === '--port') options.port = Number(argv[++index]);
    else if (argument === '--group') options.group = argv[++index];
    else if (argument === '--themes') options.themes = argv[++index].split(',');
    else if (argument === '--out') options.out = argv[++index];
    else if (argument === '--headed') options.headed = true;
    else if (argument === '--run-timeout-ms') options.runTimeoutMilliseconds = readTimeout(argument, argv[++index]);
    else if (argument === '--overall-timeout-ms') options.overallTimeoutMilliseconds = readTimeout(argument, argv[++index]);
    else options.ids.push(argument);
  }
  return options;
}

async function isServerUp(port) {
  try {
    const response = await fetch(`http://localhost:${port}/run-harness.html`, {
      signal: AbortSignal.timeout(1000)
    });
    await response.body?.cancel();
    return response.ok;
  } catch {
    return false;
  }
}

async function startServer(port, ownServer) {
  if (await isServerUp(port)) return;
  const child = spawn(
    path.join(websiteDirectory, '../node_modules/.bin/vite'),
    ['dev', '--config', 'scripts/harness.vite.config.ts', '--port', String(port), '--strictPort'],
    {cwd: websiteDirectory, stdio: 'ignore'}
  );
  ownServer(child);
  let launchError;
  child.once('error', error => {
    launchError = error;
  });
  const deadline = performance.now() + 30_000;
  while (performance.now() < deadline) {
    if (launchError) throw launchError;
    if (child.exitCode !== null || child.signalCode !== null) break;
    if (await isServerUp(port)) return;
    await delay(500);
  }
  throw new Error(`Harness server did not start on port ${port}`);
}

// Runs inside the browser: compares two PNG data URLs and measures one.
const IMAGE_TOOLS = `
window.decodeImage = async dataUrl => {
  const image = new Image();
  image.src = dataUrl;
  await image.decode();
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  const context = canvas.getContext('2d', {willReadFrequently: true});
  context.drawImage(image, 0, 0);
  return context.getImageData(0, 0, image.width, image.height).data;
};
window.compareImages = async (firstUrl, secondUrl) => {
  const first = await window.decodeImage(firstUrl);
  const second = await window.decodeImage(secondUrl);
  let different = 0;
  for (let offset = 0; offset < first.length; offset += 4) {
    const delta = Math.abs(first[offset] - second[offset]) + Math.abs(first[offset + 1] - second[offset + 1]) + Math.abs(first[offset + 2] - second[offset + 2]);
    if (delta > 24) different++;
  }
  return different / (first.length / 4);
};
window.measureImage = async dataUrl => {
  const pixels = await window.decodeImage(dataUrl);
  const background = [pixels[0], pixels[1], pixels[2]];
  let different = 0;
  const colors = new Set();
  for (let offset = 0; offset < pixels.length; offset += 4) {
    const delta = Math.abs(pixels[offset] - background[0]) + Math.abs(pixels[offset + 1] - background[1]) + Math.abs(pixels[offset + 2] - background[2]);
    if (delta > 24) different++;
    colors.add(((pixels[offset] >> 4) << 8) | ((pixels[offset + 1] >> 4) << 4) | (pixels[offset + 2] >> 4));
  }
  return {nonBackground: different / (pixels.length / 4), colors: colors.size};
};
`;

async function shoot(page) {
  const buffer = await page.locator('canvas').screenshot();
  return {buffer, url: `data:image/png;base64,${buffer.toString('base64')}`};
}

export async function verifyRun(browser, options, {group, id}, theme, reportPhase = () => {}) {
  const result = {id, group, theme, passed: false, failures: [], warnings: []};
  function checkSettlement(settlement) {
    if (settlement?.status === 'settled') return true;
    result.failures.push(
      settlement?.status === 'pending'
        ? `Run ${settlement.runId} still has pending work at the deadline: ${settlement.pendingWork.join(', ')}`
        : `Run ${id} did not report a settled frame`
    );
    return false;
  }
  let page;
  try {
    reportPhase('opening the page');
    page = await browser.newPage({viewport: {width: 960, height: 540}});
    const started = Date.now();
    reportPhase('starting the scene');
    // An init script survives the reload Vite triggers when a source file changes mid-run.
    await page.addInitScript(IMAGE_TOOLS);
    const query = new URLSearchParams({
      id,
      theme,
      settleMilliseconds: String(SETTLEMENT_TIMEOUT_MILLISECONDS)
    });
    await page.goto(`http://localhost:${options.port}/run-harness.html?${query}`, {timeout: 0});
    await page.waitForFunction(
      () => window.runHarness && window.runHarness.state.status !== 'loading',
      null,
      {timeout: 0}
    );
    const state = await page.evaluate(() => JSON.parse(JSON.stringify(window.runHarness.state)));
    result.startMilliseconds = Date.now() - started;
    result.backend = state.backend;
    result.layers = state.layerKinds;
    result.parameters = state.parameters.map(({id: parameterId}) => parameterId);
    if (state.settlement && !checkSettlement(state.settlement)) return result;
    if (state.status !== 'ready') {
      result.failures.push(`did not start: ${state.error}`);
      return result;
    }
    if (state.backend !== 'webgpu') result.failures.push(`backend is ${state.backend}, not webgpu`);
    if (!state.settlement && !checkSettlement(await page.evaluate(() => window.runHarness.settle()))) {
      return result;
    }

    reportPhase('capturing the default canvas');
    const base = await shoot(page);
    result.screenshot = base.buffer;
    const measured = await page.evaluate(url => window.measureImage(url), base.url);
    result.nonBackground = Number(measured.nonBackground.toFixed(4));
    result.colors = measured.colors;
    if (measured.nonBackground < BLANK_THRESHOLD) result.failures.push('canvas is blank');

    if (theme === options.themes[0]) {
      reportPhase('checking sliders and inputs-only rendering');
      // Parameters: move each to its extremes; at least one must change the picture.
      result.sliders = [];
      for (const parameter of state.parameters.slice(0, 5)) {
        const effects = [];
        for (const value of [parameter.min, parameter.max]) {
          if (value === parameter.default) continue;
          const settlement = await page.evaluate(values => window.runHarness.setParameters(values), {
            [parameter.id]: value
          });
          if (!checkSettlement(settlement)) return result;
          const moved = await shoot(page);
          effects.push(await page.evaluate(([a, b]) => window.compareImages(a, b), [base.url, moved.url]));
        }
        const restoredSettlement = await page.evaluate(values => window.runHarness.setParameters(values), {
          [parameter.id]: parameter.default
        });
        if (!checkSettlement(restoredSettlement)) return result;
        const change = Math.max(0, ...effects);
        result.sliders.push({id: parameter.id, change: Number(change.toFixed(4))});
        if (change < CHANGE_THRESHOLD) result.warnings.push(`slider "${parameter.id}" does not change the picture`);
      }
      if (result.sliders.length > 0 && result.sliders.every(slider => slider.change < CHANGE_THRESHOLD)) {
        result.failures.push('no slider changes the picture');
      }
      const restored = await shoot(page);
      result.restoreDifference = Number(
        (await page.evaluate(([a, b]) => window.compareImages(a, b), [base.url, restored.url])).toFixed(4)
      );
      if (result.restoreDifference > 0.01) result.warnings.push('picture differs after parameters return to defaults');

      // Output must be drawn: the picture differs from the inputs-only render.
      const inputsOnlySettlement = await page.evaluate(() => window.runHarness.setInputsOnly(true));
      if (!checkSettlement(inputsOnlySettlement)) return result;
      const inputsOnly = await shoot(page);
      result.outputShare = Number(
        (await page.evaluate(([a, b]) => window.compareImages(a, b), [base.url, inputsOnly.url])).toFixed(4)
      );
      if (result.outputShare < 0.01) result.failures.push('picture equals the inputs-only render: output is not drawn');
      // Text (labels, legends) is not the operation's output: the run needs a non-text layer that
      // the inputs-only render hides. layerKinds lists the layers of the latest render.
      const inputKinds = await page.evaluate(() => [...window.runHarness.state.layerKinds]);
      const countOutputKinds = kinds => kinds.filter(kind => kind !== 'text').length;
      if (countOutputKinds(state.layerKinds) - countOutputKinds(inputKinds) < 1) {
        result.failures.push('no output layer besides text: labels do not count as drawn output');
      }
      const restoredSettlement = await page.evaluate(() => window.runHarness.setInputsOnly(false));
      if (!checkSettlement(restoredSettlement)) return result;
    }

    if (theme === options.themes[0]) {
      reportPhase('checking pointer interaction');
      if (!state.gesture) {
        result.warnings.push('no interaction declared: the card falls back to the generic x scrub');
      } else {
        // Pointer gesture: visit five positions; the picture must follow, without recompiling.
        const shots = [];
        const readouts = [];
        for (const position of POINTER_POSITIONS) {
          const settlement = await page.evaluate(point => window.runHarness.setPointer(point), position);
          if (!checkSettlement(settlement)) return result;
          shots.push(await shoot(page));
          readouts.push(await page.evaluate(() => window.runHarness.state.readout));
        }
        const compare = (first, second) =>
          page.evaluate(([a, b]) => window.compareImages(a, b), [first.url, second.url]);
        const changes = [];
        for (const shot of shots) changes.push(Number((await compare(base, shot)).toFixed(4)));
        const kept = [];
        for (const shot of shots) {
          let isDistinct = true;
          for (const other of kept) {
            if ((await compare(other, shot)) < POINTER_CHANGE_THRESHOLD) isDistinct = false;
          }
          if (isDistinct) kept.push(shot);
        }
        const pointerState = await page.evaluate(() => JSON.parse(JSON.stringify(window.runHarness.state)));
        if (!checkSettlement(await page.evaluate(() => window.runHarness.resetPointer()))) return result;
        const rested = await shoot(page);
        result.pointer = {
          kind: state.gesture.kind,
          hint: state.gesture.hint,
          changes,
          distinct: kept.length,
          xEffect: Number((await compare(shots[0], shots[1])).toFixed(4)),
          yEffect: Number((await compare(shots[0], shots[3])).toFixed(4)),
          restDifference: Number((await compare(base, rested)).toFixed(4)),
          pointerRebuilds: pointerState.pointerRebuildCount,
          parameters: pointerState.pointerParameterIds,
          readouts
        };
        for (const parameter of state.parameters) {
          if (pointerState.pointerParameterIds.includes(parameter.id) && parameter.label.startsWith('Data: ')) {
            result.warnings.push(`pointer gesture drives the input-data knob "${parameter.id}"`);
          }
        }
        result.pointerShots = [shots[0].buffer, shots[2].buffer, shots[4].buffer];
        if (Math.max(...changes, result.pointer.xEffect, result.pointer.yEffect) < POINTER_CHANGE_THRESHOLD) {
          result.failures.push('pointer gesture does not change the picture');
        } else if (kept.length < 3) {
          result.warnings.push(`pointer gesture gives only ${kept.length} distinct pictures at 5 positions`);
        }
        if (pointerState.pointerRebuildCount > 0) {
          result.failures.push('pointer gesture recompiles the graph: return compile-time parameters in `settle`, not `values`');
        }
        if (result.pointer.restDifference > 0.01) result.warnings.push('picture differs after the pointer returns to rest');
        if (readouts.every(readout => !readout)) result.warnings.push('pointer gesture has no readout');
        for (const parameter of state.parameters) {
          const rest = state.restValues[parameter.id];
          if (rest !== undefined && Math.abs(rest - parameter.default) > parameter.step * 1.5) {
            result.warnings.push(`rest position gives ${parameter.id} ${rest}, not its default ${parameter.default}`);
          }
        }
      }
    }

    reportPhase('reading final diagnostics');
    const final = await page.evaluate(() => JSON.parse(JSON.stringify(window.runHarness.state)));
    result.runCount = final.runCount;
    result.rebuildCount = final.rebuildCount;
    for (const message of final.gpuErrors) result.failures.push(`GPU error: ${message}`);
    for (const message of final.consoleErrors) {
      if (!/favicon/.test(message)) result.failures.push(`console error: ${message}`);
    }
    result.passed = result.failures.length === 0;
  } catch (error) {
    result.failures.push(`harness error: ${String(error).slice(0, 300)}`);
  } finally {
    reportPhase('closing the page');
    try {
      await page?.close();
    } catch (error) {
      result.passed = false;
      result.failures.push(`harness error closing the page: ${String(error).slice(0, 300)}`);
    }
  }
  return result;
}

/**
 * A run/theme and any reload retries share one deadline, including page cleanup.
 * @param {(result: {group: string, id: string, theme: string, screenshot: Buffer, pointerShots?: Buffer[]}, signal: AbortSignal) => Promise<void>} [saveScreenshots]
 */
export async function verifyRunWithDeadline(acquireBrowser, options, run, theme, discardBrowser, saveScreenshots) {
  const label = `Run ${run.group}/${run.id} [${theme}]`;
  let phase = 'acquiring Chromium';
  try {
    return await withVerificationDeadline(
      options.runTimeoutMilliseconds,
      () => `${label} while ${phase}`,
      async (signal, remainingMilliseconds) => {
        const browser = await acquireBrowser(signal, remainingMilliseconds);
        signal.throwIfAborted();
        const verify = () => verifyRun(browser, options, run, theme, value => {
          phase = value;
        });
        let result = await verify();
        // Vite can reload the page after dependency optimization or an edit to a source file.
        for (
          let retry = 0;
          retry < 4 && !signal.aborted &&
          result.failures.some(failure => failure.startsWith('harness error:'));
          retry++
        ) {
          result = await verify();
        }
        signal.throwIfAborted();
        if (saveScreenshots && result.screenshot) {
          phase = 'saving screenshots';
          await saveScreenshots(result, signal);
        }
        return result;
      }
    );
  } catch (error) {
    const timedOut = error instanceof VerificationTimeoutError;
    if (!timedOut && phase !== 'acquiring Chromium') throw error;
    // The supervisor starts cleanup now. A later acquisition waits for the process to exit
    // inside that run's budget, even when Playwright cannot close the old page.
    discardBrowser();
    const failure = timedOut ? error.message : `${label} could not acquire Chromium: ${error.message}`;
    return {...run, theme, passed: false, failures: [failure], warnings: []};
  }
}

async function writeContactSheet(browser, results, file, signal) {
  const cells = results
    .filter(result => result.screenshot)
    .map(
      result => `<figure><img src="data:image/png;base64,${result.screenshot.toString('base64')}"><figcaption style="color:${result.passed ? '#7ddc8a' : '#ff6b6b'}">${result.id} ${result.passed ? '' : '(FAILED)'}<br><small>${(result.layers ?? []).join(' + ')}</small></figcaption></figure>`
    )
    .join('');
  const page = await browser.newPage({viewport: {width: 1300, height: 400}});
  try {
    await page.setContent(
      `<body style="margin:0;background:#101521;font:12px monospace;color:#ccd"><div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;padding:8px">${cells}</div><style>figure{margin:0}img{width:100%;display:block}</style></body>`
    );
    await writeReportFile(file, await page.screenshot({fullPage: true}), signal);
  } finally {
    await page.close();
  }
}

/**
 * One row per run: the picture at three pointer positions, with the gesture and readouts. Written
 * as pages of eight runs (<name>-1.png, <name>-2.png, ...) so each page stays legible when read.
 */
async function writePointerSheet(browser, results, file, signal) {
  const withShots = results.filter(result => result.pointerShots);
  const PAGE_SIZE = 8;
  for (let start = 0; start < withShots.length; start += PAGE_SIZE) {
    signal.throwIfAborted();
    const rows = withShots
      .slice(start, start + PAGE_SIZE)
      .map(result => {
        const images = result.pointerShots
          .map(shot => `<img src="data:image/png;base64,${shot.toString('base64')}">`)
          .join('');
        const readouts = [0, 2, 4].map(index => result.pointer.readouts[index] ?? '(no readout)').join(' | ');
        return `<section><h2>${result.id} <small>${result.pointer.kind}: ${result.pointer.hint} · distinct ${result.pointer.distinct}/5 · x ${(result.pointer.xEffect * 100).toFixed(1)}% y ${(result.pointer.yEffect * 100).toFixed(1)}%</small></h2><div>${images}</div><p>${readouts}</p></section>`;
      })
      .join('');
    const page = await browser.newPage({viewport: {width: 1300, height: 400}});
    try {
      await page.setContent(
        `<body style="margin:0;background:#101521;font:12px monospace;color:#ccd;padding:8px">${rows}<style>section{margin-bottom:10px}h2{font-size:13px;margin:0 0 3px}small{color:#8a93a8;font-weight:normal}div{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}img{width:100%;display:block}p{margin:2px 0 0;color:#8a93a8}</style></body>`
      );
      const destination = file.replace(/\.png$/, `-${start / PAGE_SIZE + 1}.png`);
      await writeReportFile(destination, await page.screenshot({fullPage: true}), signal);
    } finally {
      await page.close();
    }
  }
}

async function writeReportFile(destination, content, signal) {
  const temporary = `${destination}.${randomUUID()}.tmp`;
  try {
    await writeFile(temporary, content, {signal});
    signal?.throwIfAborted();
    await rename(temporary, destination);
  } catch (error) {
    await rm(temporary, {force: true});
    throw error;
  }
}

function summarizeGroup(group, results) {
  return {group, total: results.length, passed: results.filter(result => result.passed).length};
}

async function writeRunProgress(file, group, generation, results, expected) {
  await writeReportFile(file, JSON.stringify({
    ...summarizeGroup(group, results),
    generation,
    total: expected.length,
    complete: false,
    completed: results.length,
    expected,
    results: results.map(({screenshot, pointerShots, ...rest}) => rest)
  }, null, 2));
}

function getRunScreenshotPaths(directory, result) {
  return {
    screenshot: path.posix.join(directory, 'scenes', `${result.id}-${result.theme}.png`),
    pointerShots: (result.pointerShots ?? []).map((_, index) =>
      path.posix.join(directory, 'scenes', `${result.id}-pointer-${index}.png`)
    )
  };
}

async function writeRunScreenshots(stage, result, signal) {
  const files = getRunScreenshotPaths('', result);
  await mkdir(path.join(stage, 'scenes'), {recursive: true});
  await writeReportFile(path.join(stage, files.screenshot), result.screenshot, signal);
  for (const [index, shot] of (result.pointerShots ?? []).entries()) {
    await writeReportFile(path.join(stage, files.pointerShots[index]), shot, signal);
  }
}

async function publishGroupReport(out, stage, group, generation, results) {
  const directory = path.posix.join('run-generations', group, generation);
  const contactSheet = path.posix.join(directory, `${group}.png`);
  const pointerSheets = (await readdir(stage))
    .filter(file => file.startsWith(`${group}-pointer-`) && file.endsWith('.png'))
    .sort((first, second) => first.localeCompare(second, 'en', {numeric: true}))
    .map(file => path.posix.join(directory, file));
  const report = JSON.stringify({
    ...summarizeGroup(group, results),
    generation: {id: generation, directory, contactSheet, pointerSheets},
    results: results.map(result => {
      const {screenshot, pointerShots, ...rest} = result;
      return screenshot ? {...rest, artifacts: getRunScreenshotPaths(directory, result)} : rest;
    })
  }, null, 2);
  const reportName = `${group}.json`;
  await writeReportFile(path.join(stage, reportName), report);
  await rename(stage, path.join(out, directory));
  // The top-level JSON is the commit point. Every path it names is already in this generation.
  await writeReportFile(path.join(out, reportName), report);
}

export async function runVerificationWorker(options) {
  const browser = createVerificationBrowserClient();
  const reportPhase = phase => process.send({type: 'phase', phase}, () => {});
  let server;
  try {
    reportPhase('listing runs');
    const {listRuns} = await import('./run-verification-inventory.mjs');
    const all = await listRuns();
    let selected = all;
    if (options.ids.length > 0) selected = all.filter(run => options.ids.includes(run.id));
    else if (options.group) selected = all.filter(run => run.group === options.group);
    if (selected.length === 0) {
      console.error('No runs match. Runs live in src/gpu/runs/entries/<group>/<entry id>.ts');
      return 2;
    }

    reportPhase('preparing run data');
    const {prepareRunData} = await import('./prepare-run-data.mjs');
    await mkdir(options.out, {recursive: true});
    await prepareRunData(selected.map(run => run.id));
    reportPhase('starting the harness server');
    await startServer(options.port, child => {
      server = child;
    });

    const byGroup = new Map();
    for (const {group, id} of selected) {
      if (!byGroup.has(group)) byGroup.set(group, []);
      const jobs = byGroup.get(group);
      for (const theme of options.themes) jobs.push({id, theme});
    }

    let failed = 0;
    let failedReports = 0;
    for (const [group, jobs] of byGroup) {
      const generation = randomUUID();
      const groupDirectory = path.join(options.out, 'run-generations', group);
      await mkdir(groupDirectory, {recursive: true});
      const stage = await mkdtemp(path.join(groupDirectory, '.pending-'));
      const checkpoint = path.join(options.out, `${group}.progress.json`);
      const results = [];
      try {
        await writeRunProgress(checkpoint, group, generation, results, jobs);
        for (const {id, theme} of jobs) {
          reportPhase(`verifying ${group}/${id} [${theme}]`);
          const result = await verifyRunWithDeadline(
            browser.acquire, options, {id, group}, theme, browser.discard,
            (verified, signal) => writeRunScreenshots(stage, verified, signal)
          );
          reportPhase(`writing progress for ${group}/${id} [${theme}]`);
          results.push(result);
          failed += Number(!result.passed);
          await writeRunProgress(checkpoint, group, generation, results, jobs);
          const flag = result.passed ? 'PASS' : 'FAIL';
          console.log(`${flag} ${group}/${id} [${theme}] ${result.startMilliseconds ?? '-'}ms layers=${(result.layers ?? []).join('+')}${result.failures.length ? '\n   ' + result.failures.join('\n   ') : ''}${result.warnings.length ? '\n   warn: ' + result.warnings.join('; ') : ''}`);
        }

        const phase = `writing ${group} contact sheets`;
        reportPhase(phase);
        const primary = results.filter(result => result.theme === options.themes[0]);
        try {
          await withVerificationDeadline(RUN_TIMEOUT_MILLISECONDS, () => phase, async (signal, remaining) => {
            const reportBrowser = await browser.acquire(signal, remaining);
            await writeContactSheet(reportBrowser, primary, path.join(stage, `${group}.png`), signal);
            await writePointerSheet(reportBrowser, primary, path.join(stage, `${group}-pointer.png`), signal);
          });
          reportPhase(`publishing ${group} reports`);
          await publishGroupReport(options.out, stage, group, generation, results);
          await rm(checkpoint, {force: true});
        } catch (error) {
          console.error(`FAIL ${group} reports: ${error.message}`);
          failedReports++;
          browser.discard();
        }
      } finally {
        await rm(stage, {recursive: true, force: true});
      }
    }

    const total = selected.length * options.themes.length;
    console.log(`\n${total - failed} / ${total} passed. Reports in ${options.out}`);
    return failed > 0 || failedReports > 0 ? 1 : 0;
  } finally {
    reportPhase('shutting down the harness server and browser');
    if (server?.pid && server.exitCode === null && server.signalCode === null) {
      const exited = once(server, 'exit');
      server.kill('SIGKILL');
      await exited;
    }
  }
}

async function main(argv) {
  let options;
  try {
    options = parseArguments(argv);
  } catch (error) {
    console.error(error.message);
    return 2;
  }
  const worker = fileURLToPath(new URL('./run-verification-worker.mjs', import.meta.url));
  return superviseVerification(worker, argv, options.overallTimeoutMilliseconds, options.headed);
}

if (import.meta.main) process.exit(await main(process.argv.slice(2)));
