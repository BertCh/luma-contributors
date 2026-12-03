// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Run from the repository root:
// node website/scripts/snapshot-workflow-intermediates.mjs [drainage-network|emerging-hot-spots]
// Requires a real WebGPU browser. Captures one chained run and publishes both themes per stage.
import {createHash} from 'node:crypto';
import {mkdir, readFile, rename, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {chromium} from 'playwright';
import {createServer} from 'vite';
import {PNG} from 'pngjs';

const templateId = process.argv[2] ?? 'drainage-network';
const websiteDirectory = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const publicDirectory = path.join(websiteDirectory, 'public');
const manifestPath = path.join(websiteDirectory, 'src/gpu/runs/workflow-intermediates.manifest.json');
const port = 3304;
const hashBytes = bytes => createHash('sha256').update(bytes).digest('hex');
const server = await createServer({
  configFile: path.join(websiteDirectory, 'scripts/harness.vite.config.ts'),
  server: {port, strictPort: true},
  plugins: [{
    name: 'workflow-intermediate-capture-page',
    configureServer(server) {
      server.middlewares.use((request, response, next) => {
        if (request.url !== '/workflow-intermediates.html') return next();
        response.setHeader('Content-Type', 'text/html');
        response.end(`<!doctype html><html><body><canvas width="640" height="360"></canvas>
<script type="module">
import {captureWorkflowIntermediates} from '/src/gpu/runs/workflow-intermediates.ts';
window.workflowCapture = {status: 'loading'};
try {
  window.workflowCapture.result = await captureWorkflowIntermediates(
    document.querySelector('canvas'),
    ${JSON.stringify(templateId)}
  );
  window.workflowCapture.status = 'ready';
} catch (error) {
  window.workflowCapture.error = error.stack || String(error);
  window.workflowCapture.status = 'error';
}
</script></body></html>`);
      });
    }
  }]
});
let browser;
try {
  const {WORKFLOW_CAPTURE_TEMPLATES, verifyWorkflowPublication} = await server.ssrLoadModule(
    '/src/gpu/runs/workflow-intermediates.ts'
  );
  if (!WORKFLOW_CAPTURE_TEMPLATES.includes(templateId) || process.argv.length > 3) {
    throw new Error(`Expected one of ${WORKFLOW_CAPTURE_TEMPLATES.join(', ')}`);
  }
  await server.listen();
  browser = await chromium.launch({
    args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist',
      ...(process.platform === 'darwin' ? ['--use-angle=metal'] : [])]
  });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`http://localhost:${port}/workflow-intermediates.html`);
  await page.waitForFunction(() => window.workflowCapture?.status !== 'loading' && window.workflowCapture, null, {timeout: 300000});
  const capture = await page.evaluate(() => window.workflowCapture);
  if (capture.status !== 'ready') throw new Error(capture.error);
  if (errors.length) throw new Error(errors.join('\n'));
  const {run, images} = capture.result;
  const decodedImages = images.map(({path: picturePath, dataUrl}) => {
    const prefix = 'data:image/png;base64,';
    if (!dataUrl.startsWith(prefix)) throw new Error(`PNG encoding failed: ${picturePath}`);
    const bytes = Buffer.from(dataUrl.slice(prefix.length), 'base64');
    return {path: picturePath, bytes, sha256: hashBytes(bytes), pixels: PNG.sync.read(bytes)};
  });
  await verifyWorkflowPublication(templateId, run, decodedImages);
  const existing = JSON.parse(await readFile(manifestPath, 'utf8'));
  const directory = path.join(publicDirectory, 'workflow-intermediates', run.runId);
  await mkdir(directory, {recursive: true});
  for (const {path: picturePath, bytes} of decodedImages) {
    await writeFile(path.join(publicDirectory, picturePath), bytes, {flag: 'wx'});
  }
  const recordPath = `workflow-intermediates/${run.runId}/record.json`;
  const record = `${JSON.stringify(run)}\n`;
  await writeFile(path.join(publicDirectory, recordPath), record, {flag: 'wx'});
  const manifest = {
    schemaVersion: 1,
    runs: [
      ...existing.runs.filter(candidate => candidate.templateId !== run.templateId),
      {
        runId: run.runId,
        templateId: run.templateId,
        ...(run.inputRevision && {inputRevision: run.inputRevision}),
        recordPath,
        recordSha256: hashBytes(record),
        pictures: run.pictures
      }
    ]
  };
  const temporaryManifest = `${manifestPath}.${process.pid}.tmp`;
  await writeFile(temporaryManifest, `${JSON.stringify(manifest, null, 2)}\n`, {flag: 'wx'});
  await rename(temporaryManifest, manifestPath);
  console.log(`Captured ${run.runId}: ${images.length} pictures from one chained submission.`);
  console.log(
    'Run the workflow intermediate provenance specs and review both themes on /workflows. ' +
      'Set LUMA_CONTRIBUTORS_REQUIRE_EMERGING_CAPTURE=1 for emerging acceptance.'
  );
} finally {
  await browser?.close();
  await server.close();
}
