// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {execFile} from 'node:child_process';
import {once} from 'node:events';
import {mkdir, mkdtemp, readFile, readdir, rm, writeFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {promisify} from 'node:util';
import {expect, test} from 'vitest';

const executeFile = promisify(execFile);
const verifier = fileURLToPath(
  new URL('../../../../website/scripts/verify-runs.mjs', import.meta.url)
);
const GROUP = 'cells-index-join';
const PREVIOUS_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+nmz8AAAAASUVORK5CYII=',
  'base64'
);

function fixturePage(id: string | null) {
  return `<canvas width="320" height="180"></canvas><script>
    const state = {status: 'loading', backend: 'webgpu', parameters: [], layerKinds: [],
      settlement: {status: 'settled'}, runCount: 1, rebuildCount: 0, gpuErrors: [], consoleErrors: [],
      gesture: ${id === 'cell-topology' ? "{kind: 'probe', hint: 'move'}" : 'null'},
      pointerParameterIds: [], pointerRebuildCount: 0, restValues: {}, readout: null};
    const context = document.querySelector('canvas').getContext('2d');
    let position = null;
    function draw(inputsOnly) {
      context.fillStyle = 'black';
      context.fillRect(0, 0, 320, 180);
      if (!inputsOnly) {
        context.fillStyle = 'white';
        context.fillRect(20, 20, 180, 90);
        if (position) {
          context.fillStyle = 'red';
          context.fillRect(Math.round(320 * position[0]) - 12, Math.round(180 * position[1]) - 12, 24, 24);
        }
      }
      state.layerKinds = inputsOnly ? [] : ['segments'];
    }
    function setPointer(point) {
      position = point;
      state.readout = point ? 'Point ' + point.join(', ') : null;
      draw(false);
      return state.settlement;
    }
    window.runHarness = {state, setPointer, resetPointer: () => setPointer(null),
      setInputsOnly(inputsOnly) {draw(inputsOnly); return state.settlement;}};
    setTimeout(() => { draw(false); state.status = 'ready'; }, 200);
    ${
      id === 'h3-cell-identities'
        ? `window.measureImage = async () => {
      await fetch('/measurement-started');
      while (true) {}
    };`
        : ''
    }
  </script>`;
}

test.runIf(process.env['GRID_LIGHT_VERIFY_BROWSER'] === '1').each([
  {
    interrupt: false,
    name: 'replaces Chromium after a renderer stalls and preserves ordered reports'
  },
  {
    interrupt: true,
    name: 'keeps the previous report and the incomplete checkpoint after the overall timeout'
  }
])(
  '$name',
  async ({interrupt}) => {
    const directory = await mkdtemp(join(tmpdir(), 'website-run-watchdog-'));
    const reportPath = join(directory, `${GROUP}.json`);
    const sheetPath = join(directory, `${GROUP}.png`);
    const checkpointPath = join(directory, `${GROUP}.progress.json`);
    const previousScene = join(directory, GROUP, 'cell-topology-dark.png');
    const previousPointer = join(directory, GROUP, 'cell-topology-pointer-0.png');
    const readEvidence = () =>
      Promise.all([
        readFile(reportPath, 'utf8'),
        readFile(sheetPath),
        readFile(checkpointPath, 'utf8'),
        readFile(previousScene),
        readFile(previousPointer)
      ] as const);
    const observations: {duringStall?: ReturnType<typeof readEvidence>} = {};
    const server = createServer((request, response) => {
      const url = new URL(request.url ?? '/', 'http://localhost');
      if (url.pathname === '/measurement-started') {
        const duringStall = readEvidence();
        observations.duringStall = duringStall;
        // Capture the files while the second run is in progress, before it starts its infinite loop.
        void duringStall.then(
          () => response.writeHead(204).end(),
          () => response.writeHead(500).end()
        );
      } else if (url.pathname === '/run-harness.html') {
        response.writeHead(200, {'Content-Type': 'text/html'});
        response.end(fixturePage(url.searchParams.get('id')));
      } else {
        response.writeHead(404).end();
      }
    });

    try {
      await writeFile(reportPath, '{"previous":true}');
      await writeFile(sheetPath, PREVIOUS_PNG);
      await mkdir(join(directory, GROUP));
      await writeFile(previousScene, PREVIOUS_PNG);
      await writeFile(previousPointer, PREVIOUS_PNG);
      server.listen(0);
      await once(server, 'listening');
      const address = server.address();
      if (!address || typeof address === 'string') throw new Error('Expected a test HTTP port');
      const exit = await executeFile(
        process.execPath,
        [
          verifier,
          '--port',
          String(address.port),
          '--out',
          directory,
          '--run-timeout-ms',
          interrupt ? '45000' : '8000',
          '--overall-timeout-ms',
          interrupt ? '25000' : '30000',
          'spherical-polygon-overlay',
          'spherical-polygon-overlay-status',
          'h3-cell-identities',
          'cell-topology'
        ],
        {timeout: 32_000}
      ).then(
        result => ({...result, code: 0}),
        (error: {code: number | string; stdout: string; stderr: string}) => error
      );
      expect(exit.code, `${exit.stderr}\n${exit.stdout}`).toBe(1);
      const duringStall = observations.duringStall;
      if (!duringStall) throw new Error('The fixture never entered stalled measurement');
      const [previousReport, previousSheet, checkpoint, sceneDuringStall, pointerDuringStall] =
        await duringStall;
      expect(previousReport).toBe('{"previous":true}');
      expect(previousSheet).toEqual(PREVIOUS_PNG);
      expect(sceneDuringStall).toEqual(PREVIOUS_PNG);
      expect(pointerDuringStall).toEqual(PREVIOUS_PNG);
      const progress = JSON.parse(checkpoint);
      expect(progress).toEqual({
        group: GROUP,
        generation: expect.any(String),
        complete: false,
        total: 3,
        completed: 1,
        passed: 1,
        expected: [
          {id: 'cell-topology', theme: 'dark'},
          {id: 'h3-cell-identities', theme: 'dark'},
          {id: 'spherical-polygon-overlay', theme: 'dark'}
        ],
        results: [expect.objectContaining({id: 'cell-topology', passed: true})]
      });
      if (interrupt) {
        expect(exit.stderr).toContain(
          'verifying cells-index-join/h3-cell-identities [dark] exceeded its 25000 ms wall-clock deadline'
        );
        expect(exit.stdout).not.toContain('PASS cells-index-join/spherical-polygon-overlay');
        expect(await readFile(reportPath, 'utf8')).toBe(previousReport);
        expect(await readFile(sheetPath)).toEqual(previousSheet);
        expect(await readFile(previousScene)).toEqual(sceneDuringStall);
        expect(await readFile(previousPointer)).toEqual(pointerDuringStall);
        expect(await readFile(checkpointPath, 'utf8')).toBe(checkpoint);
        expect(await readdir(join(directory, 'run-generations', GROUP))).not.toContain(
          progress.generation
        );
        return;
      }
      expect(exit.stdout).toContain('2 / 3 passed');

      const launches = [...exit.stdout.matchAll(/Chromium started \(pid (\d+)\)/g)];
      expect(launches).toHaveLength(2);
      const [stalled, replacement] = launches;
      expect(replacement[1]).not.toBe(stalled[1]);
      const previousExit = exit.stdout.indexOf(`Chromium exited (pid ${stalled[1]})`);
      expect(previousExit).toBeGreaterThan(stalled.index ?? -1);
      expect(previousExit).toBeLessThan(replacement.index ?? -1);
      expect(
        exit.stdout.indexOf('PASS cells-index-join/spherical-polygon-overlay')
      ).toBeGreaterThan(replacement.index ?? -1);

      await expect(readFile(checkpointPath)).rejects.toMatchObject({code: 'ENOENT'});
      const published = await readFile(reportPath, 'utf8');
      const generation = `run-generations/${GROUP}/${progress.generation}`;
      const contactSheet = `${generation}/${GROUP}.png`;
      const pointerSheet = `${generation}/${GROUP}-pointer-1.png`;
      const scene = `${generation}/scenes/cell-topology-dark.png`;
      const pointerShots = [0, 1, 2].map(
        index => `${generation}/scenes/cell-topology-pointer-${index}.png`
      );
      const lastScene = `${generation}/scenes/spherical-polygon-overlay-dark.png`;
      expect(JSON.parse(published)).toEqual({
        group: GROUP,
        total: 3,
        passed: 2,
        generation: {
          id: progress.generation,
          directory: generation,
          contactSheet,
          pointerSheets: [pointerSheet]
        },
        results: [
          expect.objectContaining({
            id: 'cell-topology',
            passed: true,
            nonBackground: 0.2813,
            outputShare: 0.2813,
            artifacts: {screenshot: scene, pointerShots}
          }),
          expect.objectContaining({
            id: 'h3-cell-identities',
            passed: false,
            failures: [
              'Run cells-index-join/h3-cell-identities [dark] while capturing the default canvas exceeded its 8000 ms wall-clock deadline'
            ]
          }),
          expect.objectContaining({
            id: 'spherical-polygon-overlay',
            passed: true,
            nonBackground: 0.2813,
            outputShare: 0.2813,
            artifacts: {screenshot: lastScene, pointerShots: []}
          })
        ]
      });
      expect(await readFile(join(directory, generation, `${GROUP}.json`), 'utf8')).toBe(published);
      expect(await readFile(previousScene)).toEqual(PREVIOUS_PNG);
      expect(await readFile(previousPointer)).toEqual(PREVIOUS_PNG);
      for (const file of [scene, lastScene, contactSheet, pointerSheet, ...pointerShots]) {
        const png = await readFile(join(directory, file));
        expect(png.subarray(0, 8)).toEqual(Buffer.of(137, 80, 78, 71, 13, 10, 26, 10));
        expect(png).not.toEqual(PREVIOUS_PNG);
      }
    } finally {
      server.closeAllConnections();
      await new Promise<void>(resolve => server.close(() => resolve()));
      await rm(directory, {recursive: true, force: true});
    }
  },
  40_000
);
