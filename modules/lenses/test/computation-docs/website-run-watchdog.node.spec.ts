// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {execFile} from 'node:child_process';
import {mkdir, mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {promisify} from 'node:util';
import {expect, test, vi} from 'vitest';
import {listRuns} from '../../../../website/scripts/run-verification-inventory.mjs';
import {superviseVerification} from '../../../../website/scripts/run-verification-supervisor.mjs';
import {parseArguments, verifyRunWithDeadline} from '../../../../website/scripts/verify-runs.mjs';

const executeFile = promisify(execFile);

test('lists only default scene exports in group and filename order', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'website-run-inventory-'));
  try {
    await mkdir(join(directory, 'z-group'));
    await mkdir(join(directory, 'a-group'));
    const direct =
      "import {defineOperationRun} from '../../define-run'; export default defineOperationRun({});";
    const parameters = 'export const parameters = [];';
    const sources = {
      'z-group/last.ts': direct,
      'z-group/last.parameters.ts': parameters,
      'a-group/z.ts':
        "import {defineOperationRun as define} from '../../define-run'; const scene = define({}); export {scene as default};",
      'a-group/z.parameters.ts': parameters,
      'a-group/a.ts': direct,
      'a-group/helper.ts': '// export default noRun;\nexport const value = 1;',
      'a-group/default-object.ts': "export default {label: 'overlay'};",
      'a-group/utility.ts':
        'export default function metersToKilometers(meters: number) { return meters / 1000; }',
      'a-group/fake-factory.ts':
        "import {defineOperationRun} from './utility'; export default defineOperationRun({});",
      'a-group/type-only.ts': 'type Scene = () => void; export type {Scene as default};',
      'a-group/a.parameters.ts': parameters,
      'a-group/ambient.d.ts': 'export default function ambient(): void;'
    };
    await Promise.all(
      Object.entries(sources).map(([file, source]) => writeFile(join(directory, file), source))
    );
    const expected = [
      {group: 'a-group', id: 'a'},
      {group: 'a-group', id: 'z'},
      {group: 'z-group', id: 'last'}
    ];
    expect(await listRuns(directory)).toEqual(expected);

    const missingParameters = join(directory, 'a-group/unregistered.ts');
    await writeFile(missingParameters, direct);
    await expect(listRuns(directory)).rejects.toThrow(
      'Website run a-group/unregistered.ts needs a sibling .parameters.ts registration'
    );
    await rm(missingParameters);

    const shadow = join(directory, 'z-group/a.ts');
    await writeFile(shadow, 'export const helper = 1;');
    expect(await listRuns(directory)).toEqual(expected);
    await writeFile(shadow, direct);
    await expect(listRuns(directory)).rejects.toThrow(
      'Website run z-group/a.ts needs a sibling .parameters.ts registration'
    );
    await writeFile(join(directory, 'z-group/a.parameters.ts'), parameters);
    await expect(listRuns(directory)).rejects.toThrow(
      'Duplicate website run id "a" in a-group/a.ts, z-group/a.ts'
    );

    await rm(shadow);
    await rm(join(directory, 'z-group/a.parameters.ts'));
    await writeFile(join(directory, 'a-group/default-object.parameters.ts'), parameters);
    await expect(listRuns(directory)).rejects.toThrow(
      'Registered website run a-group/default-object.ts must default-export a scene'
    );
  } finally {
    await rm(directory, {force: true, recursive: true});
  }
});

test('the browser and CLI inventories advertise the same executable scene IDs and groups', async () => {
  const inventory = await listRuns();
  const registry = await vi.importActual<
    typeof import('../../../../website/src/gpu/runs/registry')
  >('../../../../website/src/gpu/runs/registry');
  expect(registry.listRunIds()).toEqual(inventory.map(({id}) => id).sort());
  expect(
    Object.fromEntries(registry.listRunIds().map(id => [id, registry.getRunGroup(id)]))
  ).toEqual(Object.fromEntries(inventory.map(({id, group}) => [id, group])));
  const helper = 'spherical-polygon-overlay-status';
  expect(registry.hasRun(helper)).toBe(false);
  expect(registry.getRunScene(helper)).toBeUndefined();
  expect(registry.getRunScene('spherical-polygon-overlay')).toEqual(expect.any(Function));
  expect(inventory).toEqual(
    expect.arrayContaining([
      {group: 'cells-index-join', id: 'h3-cell-identities'},
      {group: 'cells-index-join', id: 'spherical-polygon-overlay'},
      {group: 'geometry-construction-overlay', id: 'polygon-triangulation'},
      {group: 'raster-bands-indices', id: 'view-factor-radiosity'},
      {group: 'regression-weights', id: 'spatial-panel-regression'},
      {group: 'regression-weights', id: 'spatial-lag-maximum-likelihood'}
    ])
  );
});

test.each([
  '--run-timeout-ms',
  '--overall-timeout-ms'
])('validates the Node timer range for %s', option => {
  for (const value of [undefined, '0', '-1', '1.5', 'NaN', '2147483648']) {
    expect(() => parseArguments(value === undefined ? [option] : [option, value])).toThrow(
      `verify-runs ${option} must be an integer from 1 to 2147483647 milliseconds`
    );
  }
});

const OPTIONS = parseArguments(['--themes', 'dark,light', '--run-timeout-ms', '1000']);
const RUN = {group: 'test', id: 'watchdog-fixture'};
const READY = {
  status: 'ready',
  backend: 'webgpu',
  parameters: [],
  layerKinds: ['segments'],
  settlement: {status: 'settled'},
  runCount: 1,
  rebuildCount: 0,
  gpuErrors: [],
  consoleErrors: []
};
const never = () => new Promise<never>(() => {});

function createPage() {
  const screenshot = vi.fn(async () => Buffer.of(12, 34));
  return {
    addInitScript: vi.fn(),
    goto: vi.fn<(url: string) => void>(),
    waitForFunction: vi.fn<() => Promise<void>>().mockResolvedValue(undefined),
    evaluate: vi
      .fn<() => Promise<unknown>>()
      .mockResolvedValueOnce(READY)
      .mockResolvedValueOnce({nonBackground: 0.25, colors: 2})
      .mockResolvedValue(READY),
    locator: vi.fn(() => ({screenshot})),
    screenshot,
    close: vi.fn<() => Promise<void>>().mockResolvedValue(undefined)
  };
}

test('allows slow startup and preserves a successful result and screenshot', async () => {
  vi.useFakeTimers({toFake: ['setTimeout', 'clearTimeout', 'performance']});
  try {
    const page = createPage();
    page.waitForFunction.mockImplementation(() => new Promise(resolve => setTimeout(resolve, 900)));
    const discardBrowser = vi.fn();
    const result = verifyRunWithDeadline(
      async () => ({newPage: async () => page}),
      OPTIONS,
      RUN,
      'light',
      discardBrowser
    );
    await vi.advanceTimersByTimeAsync(900);
    await expect(result).resolves.toMatchObject({
      ...RUN,
      theme: 'light',
      passed: true,
      failures: [],
      warnings: [],
      layers: ['segments'],
      screenshot: Buffer.of(12, 34),
      nonBackground: 0.25,
      colors: 2,
      runCount: 1,
      rebuildCount: 0
    });
    expect(page.goto.mock.calls[0]?.[0]).toContain('settleMilliseconds=60000');
    expect(page.close).toHaveBeenCalledOnce();
    expect(discardBrowser).not.toHaveBeenCalled();
  } finally {
    vi.useRealTimers();
  }
});

test.each([
  ['waitForFunction', 'starting the scene'],
  ['evaluate', 'starting the scene'],
  ['screenshot', 'capturing the default canvas'],
  ['close', 'closing the page']
] as const)('discards Chromium if %s never settles', async (operation, phase) => {
  vi.useFakeTimers({toFake: ['setTimeout', 'clearTimeout', 'performance']});
  try {
    const page = createPage();
    page[operation].mockReset().mockImplementation(never);
    const browser = {newPage: vi.fn(async () => page)};
    const discardBrowser = vi.fn();
    const result = verifyRunWithDeadline(
      async () => browser,
      OPTIONS,
      RUN,
      'light',
      discardBrowser
    );
    await vi.advanceTimersByTimeAsync(1000);
    await expect(result).resolves.toEqual({
      ...RUN,
      theme: 'light',
      passed: false,
      failures: [
        `Run test/watchdog-fixture [light] while ${phase} exceeded its 1000 ms wall-clock deadline`
      ],
      warnings: []
    });
    expect(browser.newPage).toHaveBeenCalledOnce();
    expect(discardBrowser).toHaveBeenCalledOnce();
  } finally {
    vi.useRealTimers();
  }
});

test('reload retries and cleanup share the original deadline', async () => {
  vi.useFakeTimers({toFake: ['setTimeout', 'clearTimeout', 'performance']});
  try {
    const first = createPage();
    first.waitForFunction.mockImplementation(
      () =>
        new Promise((_, reject) => {
          setTimeout(() => reject(new Error('Vite reloaded')), 800);
        })
    );
    const second = createPage();
    second.close.mockImplementation(() => new Promise(resolve => setTimeout(resolve, 300)));
    const newPage = vi
      .fn<() => Promise<ReturnType<typeof createPage>>>()
      .mockResolvedValueOnce(first)
      .mockResolvedValueOnce(second);
    const discardBrowser = vi.fn();
    const result = verifyRunWithDeadline(
      async () => ({newPage}),
      OPTIONS,
      RUN,
      'light',
      discardBrowser
    );
    await vi.advanceTimersByTimeAsync(1000);
    await expect(result).resolves.toMatchObject({
      passed: false,
      failures: [expect.stringContaining('closing the page')]
    });
    await vi.advanceTimersByTimeAsync(100);
    expect(first.close).toHaveBeenCalledOnce();
    expect(second.close).toHaveBeenCalledOnce();
    expect(newPage).toHaveBeenCalledTimes(2);
    expect(discardBrowser).toHaveBeenCalledOnce();
  } finally {
    vi.useRealTimers();
  }
});

test('a stalled screenshot write also consumes the run budget', async () => {
  vi.useFakeTimers({toFake: ['setTimeout', 'clearTimeout', 'performance']});
  try {
    const page = createPage();
    const saveScreenshots = vi.fn(never);
    const result = verifyRunWithDeadline(
      async () => ({newPage: async () => page}),
      OPTIONS,
      RUN,
      'light',
      vi.fn(),
      saveScreenshots
    );
    await vi.advanceTimersByTimeAsync(1000);
    await expect(result).resolves.toMatchObject({
      passed: false,
      failures: [expect.stringContaining('saving screenshots')]
    });
    expect(page.close).toHaveBeenCalledOnce();
    expect(saveScreenshots).toHaveBeenCalledWith(
      expect.objectContaining({screenshot: Buffer.of(12, 34)}),
      expect.objectContaining({aborted: true})
    );
  } finally {
    vi.useRealTimers();
  }
});

test('Chromium replacement and connection share the run budget', async () => {
  vi.useFakeTimers({toFake: ['setTimeout', 'clearTimeout', 'performance']});
  try {
    const newPage = vi.fn(async () => createPage());
    const acquire = vi.fn(async (_signal: AbortSignal, remainingMilliseconds: () => number) => {
      await new Promise(resolve => setTimeout(resolve, 800)); // wait for the previous browser to exit
      expect(remainingMilliseconds()).toBe(200);
      await new Promise(resolve => setTimeout(resolve, 500)); // connect to the replacement
      return {newPage};
    });
    const discard = vi.fn();
    const result = verifyRunWithDeadline(acquire, OPTIONS, RUN, 'light', discard);
    await vi.advanceTimersByTimeAsync(1000);
    await expect(result).resolves.toMatchObject({
      ...RUN,
      theme: 'light',
      passed: false,
      failures: [
        'Run test/watchdog-fixture [light] while acquiring Chromium exceeded its 1000 ms wall-clock deadline'
      ]
    });
    expect(discard).toHaveBeenCalledOnce();
    await vi.advanceTimersByTimeAsync(300);
    expect(newPage).not.toHaveBeenCalled();
  } finally {
    vi.useRealTimers();
  }
});

test('a failed acquisition produces a run result and allows the next acquisition', async () => {
  const acquire = vi
    .fn()
    .mockRejectedValueOnce(new Error('connection refused'))
    .mockResolvedValueOnce({newPage: async () => createPage()});
  const discard = vi.fn();
  await expect(
    verifyRunWithDeadline(acquire, OPTIONS, RUN, 'light', discard)
  ).resolves.toMatchObject({
    ...RUN,
    theme: 'light',
    passed: false,
    failures: ['Run test/watchdog-fixture [light] could not acquire Chromium: connection refused']
  });
  await expect(
    verifyRunWithDeadline(acquire, OPTIONS, RUN, 'light', discard)
  ).resolves.toMatchObject({passed: true});
  expect(discard).toHaveBeenCalledOnce();
});

test.runIf(process.platform !== 'win32')(
  'the supervisor kills a blocked worker and its child',
  async () => {
    const directory = await mkdtemp(join(tmpdir(), 'website-run-supervisor-'));
    try {
      const fixture = join(directory, 'worker.mjs');
      const ready = join(directory, 'started.json');
      await writeFile(
        fixture,
        `
      import {spawn} from 'node:child_process';
      import {writeFileSync} from 'node:fs';
      const child = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 6000)']);
      writeFileSync(process.argv[2], JSON.stringify([process.pid, child.pid]));
      process.send({type: 'phase', phase: 'preparing run data'});
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 6000);
      process.exit(9);
    `
      );
      const started = performance.now();
      await expect(superviseVerification(fixture, [ready], 1500)).resolves.toBe(1);
      expect(performance.now() - started).toBeLessThan(4500);
      const [workerProcessId, childProcessId] = JSON.parse(
        await readFile(ready, 'utf8')
      ) as number[];
      expect(workerProcessId).toBeGreaterThan(0);
      expect(childProcessId).toBeGreaterThan(0);
      await vi.waitFor(async () => {
        const {stdout} = await executeFile('ps', [
          '-o',
          'stat=',
          '-p',
          `${workerProcessId},${childProcessId}`
        ]).catch((error: {code: number; stdout: string}) => {
          if (error.code !== 1) throw error;
          return error;
        });
        const running = stdout
          .trim()
          .split(/\s+/)
          .filter(status => status && !status.startsWith('Z'));
        expect(running).toEqual([]);
      });
    } finally {
      await rm(directory, {force: true, recursive: true});
    }
  },
  8000
);
