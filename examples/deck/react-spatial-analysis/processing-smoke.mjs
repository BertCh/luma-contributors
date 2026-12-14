// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {strict as assert} from 'node:assert';

export async function checkProcessing({page, click, downloadBytes, capture, counters}) {
  await page.reload();
  const dialog = page.locator('.gis-lab');
  const press = name => dialog.getByRole('button', {name, exact: true}).click();
  const choose = async id => {
    await click('Processing toolbox');
    await dialog.locator('[data-tool="' + id + '"]').click();
  };
  const review = async () => {
    await dialog.waitFor({state:'hidden', timeout:45000});
    assert.equal(await page.locator('.result-preview').count(), 0);
    await page.locator('.gis-viewport canvas').first().waitFor();
  };
  const layers = page.locator('.luma-map-layers li');
  await page.locator('.gis-attributes summary').click();
  await page.getByLabel('Filter field', {exact: true}).selectOption('FIPS');
  await page.getByLabel('Filter condition').selectOption('startsWith');
  await page.getByLabel('Filter value', {exact: true}).fill('01');
  await click('Add rule');
  await page.getByText(/67 \/ 3,109/).first().waitFor();
  await choose('local-moran');
  assert.ok(await dialog.locator('[data-tool]').count() >= 80);
  await dialog.getByText(/67 of 3,109 rows/).waitFor();
  await press('Pin tool');
  await capture('tools');
  const before = await counters();
  await press('Run tool');
  await review();
  const after = await counters();
  assert.ok(after.moranDispatches > before.moranDispatches);
  assert.ok(after.moranCopies > before.moranCopies);
  await capture('result');
  await layers.nth(1).waitFor();
  await click('Export');
  const localResult = JSON.parse(await downloadBytes('Geometry · GeoJSON'));
  assert.equal(localResult.features.length, 67);
  assert.ok(localResult.features.every(feature => feature.properties.FIPS.startsWith('01')));
  const scores = localResult.features.map(feature => feature.properties['Local Moran’s I']);
  assert.ok(new Set(scores.filter(Number.isFinite)).size > 1, 'Moran should publish varying finite scores');
  assert.ok(localResult.features.some(({properties}) =>
    Number.isFinite(properties['Local Moran’s I']) &&
    Number.isFinite(properties['BH adjusted p']) &&
    properties['BH adjusted p'] >= 0 &&
    properties['BH adjusted p'] <= 1
  ), 'At least one Alabama county should have an inferential result');
  await click('Processing history');
  await dialog.getByRole('button', {name: 'Preview', exact: true}).first().click();
  await dialog.getByText(/67 → 67 features/).waitFor();
  await dialog.locator('.result-preview').getByText(/67 features · polygon/).waitFor();
  await capture('filtered-preview');
  await press('Close analysis');
  await click('Undo layer change');
  await click('Model builder');
  await dialog.getByLabel('Workflow preset').selectOption({label: 'Area and perimeter'});
  await capture('model');
  await press('Run workflow');
  await review();
  await layers.nth(2).waitFor();
  await click('Undo layer change');
  await layers.nth(1).waitFor({state:'detached'});
  await click('Export');
  const buffer = await downloadBytes('Save project');
  const {processing} = JSON.parse(buffer);
  assert.equal(processing.workflow.steps.length, 3);
  assert.deepEqual(processing.pinned, ['local-moran']);
  const recorded = processing.history.find(record => record.toolId === 'local-moran');
  assert.equal(recorded?.inputCount, 67);
  assert.equal(recorded.outputCount, 67);
  assert.equal(recorded.rows.length, 67);
  assert.equal(recorded.engine, 'WebGPU');
  await page.reload();
  await page.getByLabel('Open map data').setInputFiles({
    name: 'analysis.lumaproject', mimeType: 'application/json', buffer
  });
  await page.getByRole('button', {name:'Processing history'}).click();
  await dialog.getByRole('button', {name:'Restore settings'}).last().click();
  await dialog.getByLabel('Unpin tool').waitFor();
  await press('SQL');
  await dialog.getByLabel('SQL query', {exact:true}).fill(
    'SELECT state, SUM("Population") AS residents FROM active GROUP BY state ORDER BY residents DESC'
  );
  await press('Run query');
  await review();
  await page.locator('.gis-result-engine').filter({hasText: 'Engine · CPU'}).waitFor();
  await capture('query');
  await click('View analysis summary');
  const analysisTable = dialog.getByRole('table', {name:'Analysis table'});
  const alabama = analysisTable.getByRole('row').filter({
    has: page.getByRole('cell', {name: 'AL', exact: true})
  });
  await alabama.getByRole('cell', {name: '5028092', exact: true}).waitFor();
  assert.equal(await analysisTable.getByRole('row').count(), 2);
  await press('Close analysis');
  await click('Undo layer change');
  await click('Clear filters');
  await click('Processing toolbox');
  await press('Discover');
  const search = dialog.getByLabel('Search workflows, operators and helpers');
  await search.fill('GPUKernelDensity');
  await search.press('Enter');
  const adapter = dialog.locator('.discovery-tools').getByText('Kernel density', {exact:true});
  await adapter.waitFor();
  await capture('discover');
  await adapter.click();
  assert.ok(await dialog.locator('.lab-run').isDisabled());
  await press('Close analysis');
  for (const [sample, tool] of [['Bridge district', 'network-disruption'], ['Valley terrain', 'raster-fill']]) {
    await click('Add data');
    await page.getByText(sample, {exact:true}).first().click();
    await choose(tool);
    await press('Run tool');
    await review();
    if (tool === 'network-disruption') assert.match(await page.locator('.gis-tally').innerText(), /20/);
    await capture(tool);
    await click('Undo layer change');
  }
  const initialCount = await layers.count();
  await choose('measure');
  await dialog.locator('.lab-batch summary').click();
  await dialog.getByRole('checkbox', {name:/US counties/}).check();
  await press('Run 2 layers');
  await review();
  await layers.nth(initialCount + 1).waitFor();
  await click('Processing history');
  await dialog.getByRole('button', {name:'Preview', exact:true}).nth(1).click();
  await dialog.getByLabel('Compare with run').selectOption({index:1});
  await dialog.getByRole('table', {name:'Scenario comparison'}).waitFor();
  await capture('comparison');
  await press('Close analysis');
  await layers.nth(initialCount + 1).waitFor();
  await click('Undo layer change');
  await layers.nth(initialCount).waitFor({state:'detached'});
  await page.setViewportSize({width:390, height:844});
  await choose('terrain-derivatives');
  await capture('mobile-tools');
  assert.ok(await dialog.evaluate(element => element.scrollWidth <= element.clientWidth));
  await press('Run tool');
  await review();
  await capture('mobile-result');
  await page.setViewportSize({width:1370, height:900});
}
