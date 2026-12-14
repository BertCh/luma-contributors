// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {strict as assert} from 'node:assert';
import {readFile} from 'node:fs/promises';
import {chromium} from 'playwright';
import {createServer} from 'vite';

// Run from this example. A cold dev server also catches first-use dependency reloads.
const server = await createServer({
  server: {host: '127.0.0.1', port: 0, open: false},
  optimizeDeps: {force: true},
  logLevel: 'warn'
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    channel: 'chromium',
    args: [
      '--enable-unsafe-webgpu',
      '--ignore-gpu-blocklist',
      '--enable-experimental-web-platform-features'
    ]
  });
  const page = await browser.newPage({locale: 'en-US', viewport: {width: 1320, height: 850}});
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('dialog', dialog => dialog.accept());
  const dialog = page.locator('.gis-lab');
  const click = name => page.getByRole('button', {name, exact: true}).click();
  const capture = async name => {
    if (process.env.SCREENSHOT)
      await page.screenshot({path: process.env.SCREENSHOT.replace('.png', '-' + name + '.png')});
  };
  const call = (name, args = {}) =>
    page.evaluate(
      async ([name, args]) => {
        const response = await navigator.modelContextTesting.executeTool(
          name,
          JSON.stringify(args)
        );
        return JSON.parse(response);
      },
      [name, args]
    );
  const list = args => call('list_analysis_tools', args);
  const prepare = args => call('prepare_analysis_tool', args);
  const open = async (button = 'Processing toolbox', allowRows = false) => {
    await click(button);
    if (button === 'Processing toolbox') await click('Assistant');
    await page.getByText('Data access & settings', {exact: true}).click();
    assert.deepEqual(await page.evaluate(() => navigator.modelContextTesting.listTools()), []);
    if (allowRows) await page.getByRole('checkbox', {name: 'Allow row reads'}).check();
    await page.getByRole('checkbox', {name: 'Enable WebMCP'}).check();
    if (button === 'Processing toolbox') await click('Toolbox');
    await page.waitForFunction(() => navigator.modelContextTesting.listTools().some(tool => tool.name === 'run_analysis_pipeline'));
  };
  const reset = async sample => {
    await page.goto(server.resolvedUrls.local[0]);
    await page.locator('.gis-tally').waitFor();
    assert.ok(
      await page.evaluate(() => Boolean(navigator.modelContextTesting)),
      'Chromium WebMCP testing API required'
    );
    if (sample) {
      await click('Add data');
      await page.getByText(sample, {exact: true}).first().click();
      await page.locator('.luma-map-layers li').nth(1).waitFor();
    }
  };
  const verifyRainfallExport = async (engine, outputCount) => {
    assert.ok(engine === 'WebGPU' || engine === 'CPU', `Unexpected rainfall engine ${engine}.`);
    await page.locator('.luma-map-layers li').nth(2).waitFor();
    await click('Export');
    const download = page.waitForEvent('download');
    await click('Geometry · GeoJSON');
    const {features} = JSON.parse(await readFile(await (await download).path(), 'utf8'));
    assert.equal(features.length, outputCount);
    // Independent ray crossing against the bundled Buncombe County polygon and Sep 27 stations.
    const county = features.find(feature => feature.properties.FIPS === '37021').properties;
    const stationCount = 44;
    const expectedMean = 6365 / stationCount;
    const float32 = engine === 'WebGPU';
    // Allow rounding of the packed inputs, the float32 additions, and the final division.
    const meanTolerance = float32 ? expectedMean * (stationCount + 2) * 2 ** -24 : 1e-8;
    assert.equal(county.count, stationCount);
    assert.equal(county.validCount, stationCount);
    assert.equal(county.min, 0);
    assert.equal(county.max, float32 ? Math.fround(276.1) : 276.1);
    assert.ok(
      Math.abs(county.mean - (float32 ? Math.fround(expectedMean) : expectedMean)) <= meanTolerance,
      `Unexpected ${engine} rainfall mean ${county.mean}.`
    );
    assert.ok(
      features.some(feature => feature.properties.count === 0 && feature.properties.mean === null)
    );
  };

  await reset();
  await page.locator('.gis-classes button').first().click();
  await open();
  const filtered = await list({query: 'spatial join'});
  assert.equal(filtered.input.rowCount, 444);
  assert.equal(filtered.input.totalRows, 3109);
  assert.ok(filtered.unavailable.some(tool => tool.id === 'join' && /point/.test(tool.issue)));
  assert.equal(filtered.tools.length, 0);
  const compatible = dialog.getByRole('checkbox', {name: /Compatible/});
  await compatible.check();
  await dialog.getByText(/Some need additional settings/).waitFor();
  await dialog.getByLabel('Search processing tools').fill('heatmap');
  await click('Show unavailable tools');
  await dialog.locator('[data-tool="density-surface"]').waitFor();
  await click('Use all rows');
  assert.equal((await list()).input.rowCount, 3109);
  await click('Use filtered rows');
  const search = dialog.getByLabel('Search processing tools');
  await search.fill('How do I make a buffer?');
  await search.press('Enter');
  const distance = dialog.getByLabel('Distance (m)', {exact: true});
  await distance.fill('420');
  assert.ok((await prepare({toolId: 'buffer', values: {meters: -10}})).error);
  assert.equal(await distance.inputValue(), '420');
  assert.equal((await prepare({toolId: 'extract'})).input.rowCount, 444);
  await click('Restore previous settings');
  assert.equal(await distance.inputValue(), '420');
  await distance.fill('-1');
  await click('Reset settings');
  assert.equal(await distance.inputValue(), '1000');
  await click('Close analysis');

  await reset('Helene rainfall');
  await open('Analysis chat');
  const stations = await list({query: 'spatial join'});
  assert.equal(stations.tools[0].id, 'join-areas');
  const layerId = (await call('list_analysis_layers')).layers.find(layer => layer.kind === 'polygon').layerId;
  const counties = await list({layerId, query: 'spatial join'});
  assert.equal(counties.tools[0].id, 'join');
  assert.equal((await list()).input.rowCount, 6135);
  assert.ok((await prepare({toolId: 'measure', layerId: 'missing'})).error);
  assert.equal((await prepare({toolId: 'measure', layerId})).input.rowCount, 3109);
  const selector = dialog.getByLabel('Input layer', {exact: true});
  await dialog.locator('.lab-prepared').waitFor();
  assert.equal(await selector.inputValue(), layerId);
  await click('Return to map');
  await page.getByRole('region', {name: 'Analysis chat'}).waitFor();
  await click('Hide analysis chat');

  for (const [sample, toolId, inputCount, outputCount] of [
    ['US counties', 'local-moran', 3109, 3109],
    ['Helene rainfall', 'join-areas', 6135, 3109],
    ['Japan earthquakes', 'dbscan', 3930, 3930],
    ['Chicago census tracts', 'measure', 791, 791],
    ['Bridge district', 'network-disruption', 56, 20],
    ['Harbor fleet', 'fleet-dwell', 240, 2],
    ['Canopy returns', 'cloud-surfaces', 832, 540],
    ['Valley terrain', 'drainage-network', 2080, 2080]
  ]) {
    await reset(sample === 'US counties' ? undefined : sample);
    await open('Processing toolbox', true);
    const catalog = await list();
    assert.equal(catalog.input.fields, undefined);
    assert.equal(catalog.layers, undefined);
    assert.ok(catalog.tools.length <= 12);
    while (catalog.tools.length < catalog.total) {
      const next = await list({offset:catalog.tools.length});
      assert.ok(next.tools.length);
      catalog.tools.push(...next.tools);
    }
    assert.equal(catalog.input.rowCount, inputCount);
    assert.ok(catalog.tools.some(tool => tool.id === toolId));
    // Exercise each registered method's description without changing the user's form.
    const ids = await dialog
      .locator('[data-tool]')
      .evaluateAll(items => items.map(item => item.dataset.tool));
    assert.ok(ids.length >= 83);
    let needsSettings = 0;
    for (const id of ids) {
      const settings = await call('describe_analysis_tool', {toolId: id});
      assert.equal(settings.id, id, settings.error);
      assert.equal(settings.input.rowCount, inputCount);
      assert.deepEqual(
        Object.keys(settings.defaults).sort(),
        settings.fields
          .filter(field => field.active)
          .map(field => field.key)
          .sort()
      );
      if (settings.issue && catalog.tools.some(tool => tool.id === id)) needsSettings++;
    }
    process.stdout.write(
      sample +
        ' · ' +
        ids.length +
        ' descriptions · ' +
        catalog.tools.length +
        ' compatible · ' +
        needsSettings +
        ' need settings' +
        '\n'
    );
    if (toolId === 'join-areas') {
      await page.setViewportSize({width: 390, height: 844});
      await search.fill('spatial join');
      await selector.selectOption((await call('list_analysis_layers')).layers.find(layer => layer.kind === 'polygon').layerId);
      assert.equal(await dialog.locator('[data-tool]').first().getAttribute('data-tool'), 'join');
      const suggestion = await call('describe_analysis_tool', {toolId});
      assert.equal(suggestion.suggestedLayerId, catalog.input.layerId);
      await dialog.locator('[data-tool="join-areas"]').click();
      await click('Use Helene rainfall');
      assert.equal(await selector.inputValue(), catalog.input.layerId);
      await click('Tools');
      assert.equal(await dialog.locator('[data-tool]').first().getAttribute('data-tool'), toolId);
      await capture('mobile-search');
    }
    const description = await call('describe_analysis_tool', {
      toolId,
      values: toolId === 'join-areas' ? {field: 'Sep 27 (mm)'} : {}
    });
    assert.equal(description.issue, undefined);
    const proposal = await prepare({toolId, values: description.defaults});
    assert.deepEqual(proposal.values, description.defaults, proposal.error);
    await dialog.locator('.lab-prepared').waitFor();
    await capture(toolId);
    const run = await call('run_analysis_tool', {toolId, values:description.defaults});
    assert.equal(run.layers?.[0].rowCount, outputCount, run.error);
    assert.ok(!run.steps[0].findings);
    const findings = await call('read_analysis_findings', {runId:run.steps[0].runId});
    assert.equal(findings.inputCount, inputCount);
    assert.equal(findings.outputId, run.layers[0].layerId);
    assert.equal((await list()).input.layerId, findings.outputId);
    const counts = inputCount.toLocaleString('en-US') + ' → ' + outputCount.toLocaleString('en-US');
    await click('Close analysis');
    if (toolId === 'join-areas') {
      await page.setViewportSize({width: 1320, height: 850});
      await verifyRainfallExport(run.steps[0].engine, outputCount);
      await click('Undo layer change');
      assert.match(await page.locator('.gis-tally').innerText(), /6,135/);

      await reset(sample);
      await open('Processing toolbox', true);
      const cpuRun = await call('run_analysis_tool', {
        toolId,
        engine: 'CPU',
        values: {field: 'Sep 27 (mm)'}
      });
      assert.equal(cpuRun.layers?.[0].rowCount, outputCount, cpuRun.error);
      assert.equal(cpuRun.steps[0].engine, 'CPU');
      await click('Close analysis');
      await verifyRainfallExport('CPU', outputCount);
    }
    await page.waitForFunction(() => !navigator.modelContextTesting.listTools().length);
    process.stdout.write(sample + ' · ' + toolId + ' · ' + counts + '\n');
  }
  assert.deepEqual(errors, []);
} finally {
  await browser?.close();
  await server.close();
}
