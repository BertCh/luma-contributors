// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {strict as assert} from 'node:assert';
import {chromium} from 'playwright';
import {build, preview} from 'vite';
import {checkProcessing} from './processing-smoke.mjs';

await build({logLevel: 'error'});
const server = await preview({preview: {host: '127.0.0.1', port: 0}});
let browser;
try {
  browser = await chromium.launch({
    channel: 'chromium',
    args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist']
  });
  const page = await browser.newPage({viewport: {width: 1370, height: 900}});
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.stack));
  page.on('console', message => {
    if (message.type() === 'error' || message.type() === 'warning') {
      process.stderr.write(message.text().slice(0, 2000) + '\n');
      if (message.type() === 'error' || /validation error|invalid .*buffer/i.test(message.text()))
        errors.push(message.text());
    }
  });
  // Observe the actual WebGPU boundary. Never instrument application code or download its columns.
  await page.addInitScript(() => {
    const counters = (window.counters = {
      devices: 0,
      geometry: 0,
      columns: 0,
      reads: [],
      dispatches: 0,
      moranDispatches: 0,
      moranCopies: 0,
      densityDispatches: 0,
      interpolationCopies: [],
      rankDispatches: 0
    });
    const wrap = (prototype, method, before) => {
      const original = prototype[method];
      prototype[method] = function (...args) {
        before.call(this, ...args);
        return original.apply(this, args);
      };
    };
    wrap(GPUAdapter.prototype, 'requestDevice', () => counters.devices++);
    wrap(GPUDevice.prototype, 'createBuffer', ({label}) => {
      if (label === 'moran-vertices') counters.geometry++;
    });
    wrap(GPUQueue.prototype, 'writeBuffer', buffer => {
      if (buffer.label === 'moran-values') counters.columns++;
    });
    wrap(GPUBuffer.prototype, 'mapAsync', function (mode, offset = 0, size = this.size - offset) {
      if (mode === GPUMapMode.READ) counters.reads.push(size);
    });
    const groups = new WeakMap();
    const passes = new WeakMap();
    const computePipelines = new WeakMap();
    const moranScoreLabel = 'moran-local-i';
    const rankLabel = /rank-(?:observations|partition|valid|parameters)/;
    const createBindGroup = GPUDevice.prototype.createBindGroup;
    GPUDevice.prototype.createBindGroup = function (descriptor) {
      const group = createBindGroup.call(this, descriptor);
      groups.set(group, descriptor.entries.map(entry => entry.resource?.buffer?.label ?? ''));
      return group;
    };
    wrap(GPUComputePassEncoder.prototype, 'setBindGroup', function (index, group) {
      const bindings = passes.get(this) ?? new Map();
      bindings.set(index, groups.get(group) ?? []);
      passes.set(this, bindings);
    });
    wrap(GPUComputePassEncoder.prototype, 'setPipeline', function (pipeline) {
      // Group slots are reused by the next pipeline, which binds its own arguments.
      passes.delete(this);
      computePipelines.set(this, pipeline.label);
    });
    function trackDispatch() {
      counters.dispatches++;
      const labels = [...(passes.get(this)?.values() ?? [])].flat();
      if (labels.includes(moranScoreLabel)) counters.moranDispatches++;
      if (labels.some(label => rankLabel.test(label))) counters.rankDispatches++;
      if (computePipelines.get(this)?.includes('demo-kernel-density-')) counters.densityDispatches++;
    }
    wrap(GPUComputePassEncoder.prototype, 'dispatchWorkgroups', trackDispatch);
    wrap(GPUComputePassEncoder.prototype, 'dispatchWorkgroupsIndirect', trackDispatch);
    wrap(GPUCommandEncoder.prototype, 'copyBufferToBuffer', (source, _sourceOffset, _destination, _destinationOffset, size) => {
      if (source.label === moranScoreLabel) counters.moranCopies++;
      if (/interpolation-(?:prediction|diagnostic)/.test(source.label)) counters.interpolationCopies.push(size);
    });
  });
  const counters = () => page.evaluate(() => window.counters);
  const settle = () =>
    page.evaluate(
      () =>
        new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
    );
  try {
    const capture=async name=>{
      if(process.env.SCREENSHOT)await page.screenshot({path:process.env.SCREENSHOT.replace('.png','-'+name+'.png')});
    };
    const click=name=>page.getByRole('button',{name,exact:true}).click();
    await page.goto(server.resolvedUrls.local[0]);
    const tally=page.locator('.gis-tally');
    await tally.waitFor();
    assert.match(await tally.innerText(),/3,109/);
    await page.locator('.gis-viewport[data-renderer="webgpu"]').waitFor({timeout: 45_000});
    assert.equal(await page.getByRole('status', {name: 'Map renderer'}).innerText(), 'WebGPU');
    assert.equal((await counters()).devices, 1);
    const map = page.getByLabel('Interactive map', {exact: true});
    const bounds=await map.boundingBox();
    await capture('workspace');
    const input=page.getByLabel('Open map data');
    const downloadBytes = async name => {
      const waiting = page.waitForEvent('download');
      await click(name);
      return (await import('node:fs/promises')).readFile(await (await waiting).path());
    };
    await click('Map navigation');
    await page.getByLabel('Bookmark name').fill('Start');
    await click('Save bookmark');
    await page.getByLabel('Go to coordinates').fill('Tokyo');
    await capture('navigate');
    await click('Go to location');
    await click('Map navigation');
    await click('Show bookmark Start');
    await click('Quick find');
    await page.getByLabel('Search the map workspace').fill('data profile');
    await page.keyboard.press('Enter');
    await click('Profile Population');
    await capture('profile');
    await page.locator('.gp-bins button[aria-disabled=false]').first().click();
    assert.match(await tally.innerText(),/\/ 3,109/);
    await click('Clear filters');
    await page.locator('.gis-attributes summary').click();
    await page.getByLabel('Filter field', {exact:true}).selectOption('FIPS');
    await page.getByLabel('Filter condition').selectOption('startsWith');
    await page.getByLabel('Filter value', {exact:true}).fill('01');
    await click('Add rule');
    assert.match(await tally.innerText(),/67 \/ 3,109/);
    await click('Compare fields');
    await page.getByLabel('Comparison divider').press('ArrowLeft');
    await click('Export');
    const project=await downloadBytes('Save project');
    await click('Clear filters');
    await input.setInputFiles({name:'county.lumaproject',mimeType:'application/json',buffer:project});
    await page.getByText(/67 \/ 3,109/).first().waitFor();
    assert.equal(await page.getByLabel('Comparison divider').inputValue(),'49');
    await click('Export');
    await click('Create map report');
    await page.getByLabel('Report title').fill('County comparison');
    await page.locator('canvas.gis-report-sheet').waitFor();
    await capture('report');
    const png = await downloadBytes('Download report PNG');
    assert.equal(png.readUInt32BE(16),1920);
    await click('Close map report');
    await click('Compare fields');
    await click('Recipes');
    await click('Move step 2 up');
    assert.ok(await page.getByRole('button',{name:'Run recipe'}).isDisabled());
    await click('Move step 1 down');
    await click('Run recipe');
    await page.locator('.gis-studio').waitFor({state:'hidden'});
    await capture('recipe');
    await page.locator('.layer-name').filter({hasText:'Rank by area'}).first().waitFor();
    await click('Undo layer change');
    assert.match(await tally.innerText(),/67 \/ 3,109/);
    await click('Clear filters');
    await click('Compare fields');
    await page.getByLabel('Comparison divider').press('ArrowLeft');
    assert.equal(await page.getByLabel('Comparison divider').inputValue(),'49');
    await click('Compare fields');
    await click('Box select');
    await page.mouse.move(bounds.x+bounds.width*.35,bounds.y+bounds.height*.4);
    await page.mouse.down();
    await page.mouse.move(bounds.x+bounds.width*.65,bounds.y+bounds.height*.58,{steps:7});
    await page.mouse.up();
    assert.match(await tally.innerText(),/^[1-9].*\/ 3,109/);
    await click('Clear filters');
    await click('Measure distance');
    await map.click({position:{x:145,y:210}});
    await map.click({position:{x:280,y:210}});
    await click('Finish');
    assert.match(await page.locator('.gis-guidebar').innerText(),/km/);
    await click('Exit map tool');
    await click('Draw point');
    await map.click({position:{x:205,y:250}});
    await page.getByText('Sketches',{exact:true}).waitFor();
    await click('Undo layer change');
    await page.getByLabel('Filter features',{exact:true}).fill('Autauga');
    await click('Table');
    await page.locator('.gis-table tbody tr').first().click();
    await page.locator('.gis-properties').waitFor();
    await click('Table');
    await click('Deselect feature');
    await click('Clear filters');
    await page.locator('.gis-classes button').first().click();
    assert.match(await tally.innerText(),/444 \/ 3,109/);
    await click('Clear filters');
    assert.equal((await counters()).devices, 1);
    await click('Quick find');
    const search = page.getByLabel('Search the map workspace');
    await search.fill('spatial join');
    assert.equal(await page.locator('.gis-find [role=option]').count(),0);
    assert.match(await page.locator('.gis-find [role=status]').innerText(),/Add a point layer/);
    await search.fill('suitability');
    await search.press('Enter');
    const operation = page.getByRole('combobox',{name:'Operation',exact:true});
    assert.equal(await operation.inputValue(),'suitability');
    assert.ok(await operation.evaluate(element=>element===document.activeElement));
    assert.equal(await operation.locator('option[value=grid]').count(),0);
    await page.getByText(/Top scores/).waitFor();
    await capture('suitability');
    await click('Run analysis');
    await page.locator('.layer-name').filter({hasText:/Suitability/i}).first().waitFor();
    await click('Undo layer change');
    await click('Analyze');
    const beforeMoran = await counters();
    await click('Calculate statistic');
    await page.locator('.gis-statistics [role=alert],.luma-map-layers li:nth-child(2)').first().waitFor({timeout:45000});
    assert.equal(await page.locator('.gis-statistics [role=alert]').count(),0,await page.locator('.gis-left').innerText());
    assert.match(await page.locator('.layer-name').first().innerText(),/Local Moran/);
    await page.locator('.gis-result-engine').filter({hasText: 'Engine · WebGPU'}).waitFor();
    const processed=await counters();
    assert.ok(processed.moranDispatches > beforeMoran.moranDispatches);
    assert.ok(processed.moranCopies > beforeMoran.moranCopies);
    assert.equal(await page.getByRole('combobox',{name:'Classification'}).inputValue(),'symmetric');
    await capture('moran');
    await click('Export');
    const moranLayer = JSON.parse(await downloadBytes('Geometry · GeoJSON'));
    assert.ok(moranLayer.features.some(({properties}) =>
      properties.Neighbors > 0 && properties.Neighbors < 4 &&
      Number.isFinite(properties['Local Moran’s I']) && properties['Pattern (BH 5%)'] === 'Untested'
    ));
    await page.locator('.gis-patterns button').first().click();
    assert.match(await tally.innerText(),/\/ 3,109/);
    await click('Clear result filter');
    await page.getByRole('combobox',{name:'Classification'}).selectOption('equal');
    await settle();
    const restyled = await counters();
    for (const metric of ['moranDispatches', 'moranCopies']) assert.equal(restyled[metric], processed[metric]);
    await click('Analyze');
    await page.locator('.gis-statistics').getByLabel('Statistic').selectOption('hot');
    await click('Calculate statistic');
    await page.locator('.gis-statistics [role=alert]').filter({hasText: /already has.*Pattern/}).waitFor();
    assert.equal((await counters()).moranDispatches, processed.moranDispatches);
    await click('Style');
    await click('Add data');
    await page.getByText('Chicago census tracts',{exact:true}).click();
    await page.locator('.layer-name').filter({hasText:'Chicago census tracts'}).waitFor();
    assert.match(await tally.innerText(),/791/);
    await capture('chicago');
    await click('Analyze');
    await page.getByRole('combobox',{name:'Statistic'}).selectOption('hot');
    await click('Calculate statistic');
    await page.locator('.layer-name').filter({hasText:'Gi* z-score'}).first().waitFor({timeout:45000});
    await page.getByLabel('Filter features',{exact:true}).fill('Hot spot');
    assert.match(await tally.innerText(),/^[1-9].*\/ 791/);
    await click('Clear filters');
    await click('Add data');
    await page.getByText('Japan earthquakes',{exact:true}).click();
    await page.locator('.layer-name').filter({hasText: 'Japan earthquakes'}).first().waitFor();
    await click('Export');
    const earthquakes = JSON.parse(await downloadBytes('Geometry · GeoJSON'));
    assert.equal(earthquakes.features.length, 3930);
    assert.equal(earthquakes.features[7].properties.Day, '2020-01-06');
    assert.equal(earthquakes.features[7].properties['Elapsed days'], 4);
    await click('Timeline');
    await click('Play');
    await click('Pause');
    assert.match(await tally.innerText(),/\/ 3,930/);
    await capture('timeline');
    await click('Analyze');
    assert.equal(await operation.inputValue(),'grid');
    assert.equal(await operation.locator('option[value=join]').count(),1);
    assert.equal(await operation.locator('option[value=measure]').count(),0);
    await capture('point-tools');
    await click('Quick find');
    await search.fill('spatial join');
    await search.press('Enter');
    assert.equal(await operation.inputValue(),'join');
    assert.ok(await page.getByRole('combobox',{name:'Polygon layer',exact:true}).inputValue());
    await page.getByText(/Every polygon will have a count of zero/).waitFor();
    await operation.selectOption('grid');
    await click('Run analysis');
    await page.locator('.layer-name').filter({hasText:/Grid/}).first().waitFor();
    await click('Add data');
    await page.getByText('Helene rainfall',{exact:true}).click();
    await page.locator('.layer-name').filter({hasText:'Helene rainfall'}).first().waitFor();
    await click('Analyze');
    const beforeSurface = await counters();
    await click('Interpolate surface');
    await page.locator('.layer-name').filter({hasText:/IDW ·/}).first().waitFor({timeout:45000});
    await page.locator('.gis-result-engine').filter({hasText: 'Engine · WebGPU'}).waitFor();
    const surfaceCounters=await counters();
    assert.deepEqual(surfaceCounters.interpolationCopies.slice(beforeSurface.interpolationCopies.length), [8832, 8832]);
    await capture('surface');
    await input.setInputFiles({name:'sites.csv',mimeType:'text/csv',buffer:Buffer.from('lon,lat,rank,name\n-71,42,1,Boston\n-75,40,2,Philadelphia')});
    await page.getByRole('button',{name:'Import layer',exact:true}).waitFor();
    await capture('import');
    await click('Import layer');
    await page.getByText('sites',{exact:true}).waitFor();
    await click('Analyze');
    await page.getByRole('combobox',{name:'Operation',exact:true}).selectOption('nearest');
    await click('Run analysis');
    await page.locator('.layer-name').filter({hasText:'Nearest · sites'}).first().waitFor();
    await click('Export');
    const nearest=JSON.parse(await downloadBytes('Geometry · GeoJSON'));
    assert.deepEqual(nearest.features.map(feature=>feature.properties.nearestIndex),[1,0]);
    await click('Undo layer change');
    await click('Analyze');
    await page.getByRole('combobox',{name:'Operation'}).selectOption('buffer');
    await click('Run analysis');
    await page.locator('.layer-name').filter({hasText:/Buffer/}).first().waitFor();
    await click('Export');
    const waiting=page.waitForEvent('download');
    await click('Save layers and styles');
    const download=await waiting;
    const count=await page.locator('.layer-name').count();
    await click('Undo layer change');
    await input.setInputFiles({name:'test.lumamap',mimeType:'application/json',buffer:await (await import('node:fs/promises')).readFile(await download.path())});
    await page.locator('.layer-name').filter({hasText:/Buffer/}).first().waitFor();
    assert.equal(await page.locator('.layer-name').count(),count);
    await click('Pipeline');
    await page.locator('.pp-start button:visible').first().click();
    await page.locator('.pp-node').first().waitFor();
    await capture('pipeline');
    await page.getByRole('button',{name:/Inspect ↗/}).click();
    await page.locator('.catalog-heading').waitFor();
    await page.locator('.analysis-dialog-bar').getByText('Pipeline').click();
    await page.locator('.pp-node').first().waitFor();
    assert.equal(await page.locator('.pp-node').count(),1);
    await page.getByRole('button',{name:/Inspect ↗/}).click();
    await page.getByRole('button',{name:/Add to pipeline/}).click();
    await page.locator('.pp-node').nth(1).waitFor();
    await click('Back to map');
    assert.equal(await page.locator('.layer-name').count(),count);
    await page.setViewportSize({width:390,height:844});
    await settle();
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),390);
    await capture('mobile');
    for (const name of ['Profile','Recipes']) {
      await click(name);
      const dialog = page.locator('.gis-studio');
      await dialog.waitFor();
      assert.ok(await dialog.evaluate(element=>element.scrollWidth<=element.clientWidth));
      await capture('mobile-'+name);
      await page.keyboard.press('Escape');
      await dialog.waitFor({state:'hidden'});
    }
    await input.setInputFiles([
      {name:'custom.tsv',mimeType:'text/plain',buffer:Buffer.from('east\tnorth\tcode\n-71\t42\t007\n-72\t99\t010')},
      {name:'second.csv',mimeType:'text/csv',buffer:Buffer.from('lon,lat\n-70,43')}
    ]);
    await page.getByLabel('Longitude column').selectOption('east');
    await page.getByLabel('Latitude column').selectOption('north');
    const confirm=page.getByRole('button',{name:'Import 2 layers'});
    assert.ok(await confirm.isDisabled());
    await page.getByRole('checkbox',{name:/Skip 1 invalid record/}).check();
    await capture('mobile-import');
    await confirm.click();
    await click('Export');
    const imported=JSON.parse(await downloadBytes('Geometry · GeoJSON'));
    assert.equal(imported.features.length,1);
    assert.equal(imported.features[0].properties.code,'007');
    await click('More tools');
    await click('Undo layer change');
    assert.equal(await tally.innerText(),'2');
    await click('More tools');
    await capture('mobile-menu');
    await click('Contributors');
    await page.locator('.catalog-results').waitFor({state:'attached'});
    if(await page.locator('.catalog-back').isVisible())await page.locator('.catalog-back').click();
    const choose = async name => {
      await page.getByRole('searchbox', {name: 'Search operators'}).fill(name);
      await page.locator('[data-operator="' + name + '"]').click();
    };
    await choose('GPUKShortestPaths');
    await page.getByLabel('routeCount').fill('4');
    await page.getByLabel('topology', {exact: false}).first().fill('streets');
    const article = page.getByRole('article');
    await article.getByText('View draft JSON').click();
    const draft = JSON.parse(await article.locator('.luma-input-draft pre').innerText());
    assert.equal(draft.operator.exportName, 'GPUKShortestPaths');
    assert.equal(draft.values.routeCount, 4);
    assert.equal(draft.bindings.topology, 'streets');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    await capture('draft');
    await page.getByText('Back to results', {exact: false}).click();
    await page.setViewportSize({width: 1370, height: 900});
    let savedBandwidth;
    for (const name of ['GPUKernelDensity', 'GPUNetworkIsochrones', 'GPUSplatDensity', 'GPULocalMoran']) {
      await choose(name);
      if (name === 'GPUKernelDensity') {
        await page.getByText('Configure inputs').click();
        await page.getByLabel('positions', {exact: false}).first().fill('earthquakes');
        await page.getByText('Configure inputs').click();
      }
      await page.getByRole('button', {name: 'Run example'}).click();
      await page.locator('.gpu-canvas[data-ready=true]').waitFor({timeout: 45000});
      await settle();
      await capture(name);
      if (name === 'GPUKernelDensity') {
        await click('Save A');
        const densityMoments = page.getByRole('region', {name: 'GPUKernelDensity results'})
          .locator('.contributor-moments strong[title]');
        await click('Capture chart snapshot');
        await densityMoments.first().waitFor();
        const readMoments = () => densityMoments.evaluateAll(items =>
          items.map(item => Number(item.getAttribute('title')))
        );
        const initialMoments = await readMoments();
        assert.equal(initialMoments.length, 5);
        assert.ok(initialMoments.every(Number.isFinite));
        const before = await counters();
        await page.getByRole('slider', {name: 'Bandwidth'}).press('End');
        await page.waitForFunction(count => window.counters.densityDispatches > count, before.densityDispatches);
        savedBandwidth = await page.getByRole('slider', {name: 'Bandwidth'}).inputValue();
        assert.notEqual(savedBandwidth, '6');
        await click('Refresh chart snapshot');
        await page.getByRole('button', {name: 'Refresh chart snapshot', exact: true}).waitFor();
        const changedMoments = await readMoments();
        assert.equal(changedMoments.length, initialMoments.length);
        assert.ok(changedMoments.every(Number.isFinite));
        assert.notDeepEqual(changedMoments, initialMoments);
        await click('Save B');
        await click('Save run');
        await page.getByLabel('Run name').fill('Bandwidth study');
        await capture('notebook');
        await click('Close notebook');
        await click('Restore A');
        assert.equal(await page.getByRole('slider', {name: 'Bandwidth'}).inputValue(), '6');
      }
      if (name === 'GPUNetworkIsochrones' || name === 'GPULocalMoran') {
        await click('Capture chart snapshot');
        await page.getByText('Display snapshot · Refresh after changing the example.').waitFor();
      }
      await page.getByRole('button', {name: 'Stop example'}).click();
      if (name === 'GPUKernelDensity') {
        await page.getByText('Configure inputs').click();
        assert.equal(await page.getByLabel('positions', {exact: false}).first().inputValue(), 'earthquakes');
      }
    }
    const toolsDialog = page.getByRole('dialog', {name: 'Workspace tools'});
    await toolsDialog.getByRole('button', {name: 'Pipeline', exact: true}).click();
    await toolsDialog.getByRole('button', {name: 'Contributors', exact: true}).click();
    await choose('GPUKShortestPaths');
    assert.equal(await page.getByLabel('routeCount').inputValue(), '4');
    await choose('GPUQueryScope');
    await page.getByText('Input metadata unavailable for this export.').waitFor();
    await click('Run notebook');
    await click('Recall settings');
    await page.locator('.gpu-canvas[data-ready=true]').waitFor({timeout:45000});
    assert.equal(await page.getByRole('slider', {name: 'Bandwidth'}).inputValue(), savedBandwidth);
    await click('Stop example');
    assert.deepEqual(errors, []);
    await click('Back to map');
    const workspaceFilter = page.getByLabel('Filter features', {exact: true});
    const savedFilter = await workspaceFilter.inputValue();
    await click('Export');
    const replacement = await downloadBytes('Save project');
    await workspaceFilter.fill('No match for project-generation check');
    await input.setInputFiles({
      name: 'editor-reset.lumaproject', mimeType: 'application/json', buffer: replacement
    });
    await page.waitForFunction(expected => document.querySelector('[aria-label="Filter features"]')?.value === expected, savedFilter);
    await click('Pipeline');
    await page.locator('.pp-start button:visible').first().waitFor();
    assert.equal(await page.locator('.pp-node').count(), 0);
    await toolsDialog.getByRole('button', {name: 'Contributors', exact: true}).click();
    await choose('GPUKShortestPaths');
    assert.equal(await page.getByLabel('routeCount').inputValue(), '');
    await click('Run notebook');
    await page.getByRole('button', {name: 'Recall settings', exact: true}).waitFor();
    await click('Close notebook');
    await click('Back to map');
    const workspaceTally = await tally.innerText();
    await click('GPU examples');
    const examples = page.getByRole('dialog', {name: 'GPU examples'});
    await examples.getByRole('img', {name: 'Chicago census tract map'}).waitFor();
    const tractPoint = await examples.getByRole('img', {name: 'Chicago census tract map'}).evaluate(svg => {
      const bounds = svg.getBoundingClientRect();
      for (let y = bounds.top + 8; y < bounds.bottom; y += 8) {
        for (let x = bounds.left + 8; x < bounds.right; x += 8) {
          const path = document.elementFromPoint(x, y);
          if (path?.hasAttribute('data-row') && svg.contains(path)) return {x, y};
        }
      }
      throw new Error('No visible tract to select');
    });
    await page.mouse.click(tractPoint.x, tractPoint.y);
    const tract = await examples.locator('.tract-detail small').innerText();
    await examples.getByRole('button', {name: 'Explore neighbors'}).click();
    await examples.getByRole('region', {name: 'Spatial clusters'}).waitFor();
    await examples.getByText(tract.replace(/ · Outside filter.*/, ''), {exact: true}).waitFor();
    await examples.getByRole('button', {name: 'Chicago explorer', exact: true}).click();

    for (const [name, heading] of [
      ['Spatial clusters', /Chicago · .* census tracts/],
      ['Point-in-polygon join', 'Field survey'],
      ['Walking range', 'Walking range'],
      ['Terrain surfaces', 'Elevation source']
    ]) {
      await examples.getByRole('button', {name, exact: true}).click();
      await examples.getByRole('heading', {name: heading}).waitFor({timeout: 45_000});
      await examples.locator('canvas').first().waitFor();
      await examples.getByText('WebGPU', {exact: true}).first().waitFor({timeout: 45_000});
      switch (name) {
        case 'Spatial clusters':
          await examples.getByRole('button', {name: 'Show values', exact: true}).click();
          await examples.getByRole('button', {name: 'Show clusters', exact: true, pressed: true}).waitFor();
          break;
        case 'Point-in-polygon join': {
          const canvas = examples.locator('canvas').first();
          const {width, height} = await canvas.boundingBox();
          await canvas.click({position: {x: width / 2 + 8, y: height / 2 + 8}});
          const clear = examples.getByRole('button', {name: 'Clear selection'});
          await clear.click();
          await clear.waitFor({state: 'hidden'});
          break;
        }
        case 'Walking range':
          await examples.getByRole('button', {name: 'Reset view', exact: true}).click();
          break;
        case 'Terrain surfaces':
          await examples.getByRole('button', {name: 'Cross-section', exact: true}).click();
          await examples.getByRole('button', {name: 'Read profile', exact: true}).click();
          await examples.getByLabel(/profile distance/).waitFor();
          break;
      }
    }
    await examples.getByRole('button', {name: 'Back to workspace'}).click();
    await examples.waitFor({state: 'hidden'});
    assert.equal(await tally.innerText(), workspaceTally);
    await checkSharedProcessingEngines(page, click, counters, downloadBytes);
    await checkProcessing({page, click, downloadBytes, capture, counters});
    assert.deepEqual(errors, []);
    await checkChunkFailure(browser, server.resolvedUrls.local[0]);
    await checkUntestableMoran(browser, server.resolvedUrls.local[0]);
    await checkPointFieldSelection(browser, server.resolvedUrls.local[0]);
    await checkDeckRetry(browser, server.resolvedUrls.local[0]);
    await checkProcessingChunkFailure(browser, server.resolvedUrls.local[0]);
    process.stdout.write(JSON.stringify(processed)+'\n');
  } finally {
    if (process.env.SCREENSHOT) await page.screenshot({path: process.env.SCREENSHOT});
    if (errors.length) process.stderr.write(errors.join('\n').slice(0, 3000));
  }
} finally {
  await browser?.close();
  await server.close();
}

async function checkSharedProcessingEngines(page, click, counters, downloadBytes) {
  await page.reload();
  await page.locator('.gis-viewport[data-renderer="webgpu"]').waitFor({timeout: 45_000});
  await page.locator('.gis-attributes summary').click();
  await page.getByLabel('Filter field', {exact: true}).selectOption('FIPS');
  await page.getByLabel('Filter condition').selectOption('startsWith');
  await page.getByLabel('Filter value', {exact: true}).fill('01');
  await click('Add rule');
  await page.locator('.gis-tally').filter({hasText: /67 \/ 3,109/}).waitFor();
  const initial = await counters();
  assert.equal(initial.devices, 1);
  const toolbox = page.locator('.gis-lab');
  for (const engine of ['WebGPU', 'CPU']) {
    await click('Processing toolbox');
    await toolbox.locator('[data-tool="rank"]').click();
    await toolbox.getByLabel('Value', {exact: true}).selectOption('Population');
    await toolbox.getByLabel('Engine', {exact: true}).selectOption(engine);
    const before = await counters();
    await toolbox.getByRole('button', {name: 'Run tool', exact: true}).click();
    await toolbox.waitFor({state: 'hidden', timeout: 45_000});
    await page.locator('.gis-result-engine').filter({hasText: 'Engine · ' + engine}).waitFor();
    const current = await counters();
    assert.equal(current.devices, initial.devices);
    if (engine === 'WebGPU') assert.ok(current.rankDispatches > before.rankDispatches);
    else assert.equal(current.rankDispatches, before.rankDispatches);
    await click('Export');
    const {features} = JSON.parse(await downloadBytes('Geometry · GeoJSON'));
    assert.equal(features.length, 67);
    const population = features.map(feature => feature.properties.Population).sort((first, second) => first - second);
    for (const {properties} of features) {
      const first = population.indexOf(properties.Population);
      const last = population.lastIndexOf(properties.Population);
      assert.equal(properties['Rank · Population'], 1 + (first + last) / 2);
    }
    await click('Undo layer change');
  }
}

async function checkPointFieldSelection(browser, url) {
  const page = await browser.newPage({viewport: {width: 1370, height: 900}});
  try {
    await page.goto(url);
    const features = Array.from({length: 4}, (_, index) => ({
      type: 'Feature',
      properties: {
        name: index < 2 ? 'Wet gauge' : 'Dry gauge',
        Rain: index < 2 ? 10 + index : null,
        Temperature: 20 + index,
        'Mean  income': 100 + index,
        'Mean income': 200 + index
      },
      geometry: {type: 'Point', coordinates: [-84 + index / 2, 34 + index / 2]}
    }));
    await page.getByLabel('Open map data').setInputFiles({
      name: 'sparse-gauges.geojson',
      mimeType: 'application/geo+json',
      buffer: Buffer.from(JSON.stringify({type: 'FeatureCollection', features}))
    });
    await page.getByRole('button', {name: 'Import layer', exact: true}).click();
    await page.getByRole('button', {name: 'Analyze', exact: true}).click();
    const field = page.getByRole('combobox', {name: 'Surface field'});
    await field.waitFor();
    assert.equal(await field.inputValue(), 'Rain');
    const filter = page.getByLabel('Filter features', {exact: true});
    await filter.fill('Dry gauge');
    await page.getByText(/0 sample locations\. Include at least two/).waitFor();
    assert.equal(await field.inputValue(), 'Rain');
    await field.selectOption('Temperature');
    assert.ok(await page.getByRole('button', {name: 'Interpolate surface'}).isEnabled());
    await field.selectOption({value: 'Mean  income'});
    assert.equal(await field.inputValue(), 'Mean  income');
    await field.selectOption({value: 'Mean income'});
    assert.equal(await field.inputValue(), 'Mean income');
  } finally {
    await page.close();
  }
}

async function checkDeckRetry(browser, url) {
  const page = await browser.newPage({viewport: {width: 1370, height: 900}});
  try {
    await page.goto(url);
    await page.locator('.gis-viewport[data-renderer="webgpu"]').waitFor({timeout: 45_000});
    await page.getByLabel('Filter features', {exact: true}).fill('Autauga');
    await page.getByText(/1 \/ 3,109/).first().waitFor();
    await page.getByRole('button', {name: 'GPU examples', exact: true}).click();
    const examples = page.getByRole('dialog', {name: 'GPU examples'});
    await examples.getByRole('img', {name: 'Chicago census tract map'}).waitFor();
    for (const name of ['Walking range', 'Point-in-polygon join']) {
      await page.evaluate(() => {
        delete document.documentElement.dataset.exampleDeviceFailed;
        const original = GPUAdapter.prototype.requestDevice;
        GPUAdapter.prototype.requestDevice = function (...args) {
          GPUAdapter.prototype.requestDevice = original;
          document.documentElement.dataset.exampleDeviceFailed = 'true';
          return Promise.reject(new Error('Simulated Deck device startup failure'));
        };
      });
      await examples.getByRole('button', {name, exact: true}).click();
      await examples.getByRole('alert').filter({
        hasText: /requestDevice|Simulated Deck device startup failure/i
      }).waitFor();
      assert.equal(await page.locator('html').getAttribute('data-example-device-failed'), 'true');
      await examples.getByRole('button', {name: 'Retry', exact: true}).click();
      await examples.getByText('WebGPU', {exact: true}).first().waitFor({timeout: 45_000});
    }
    await examples.getByRole('button', {name: 'Back to workspace'}).click();
    await examples.waitFor({state: 'hidden'});
    assert.equal(await page.getByLabel('Filter features', {exact: true}).inputValue(), 'Autauga');
  } finally {
    await page.close();
  }
}

async function checkProcessingChunkFailure(browser, url) {
  const page = await browser.newPage({viewport: {width: 1370, height: 900}});
  try {
    await page.route(/\/assets\/(?:processing-)?lab-[^/]+\.js$/, route => route.abort());
    await page.goto(url);
    const viewport = page.locator('.gis-viewport[data-renderer="webgpu"]');
    const map = await viewport.elementHandle();
    const layers = await page.locator('.layer-name').allTextContents();
    assert.ok(layers.includes('US counties'));
    const filter = page.getByLabel('Filter features', {exact: true});
    await filter.fill('Autauga');
    await page.getByText(/1 \/ 3,109/).first().waitFor();
    await page.getByRole('button', {name: 'Processing toolbox', exact: true}).click();
    await page.getByRole('alert').filter({hasText: /processing|analysis|toolbox/i}).waitFor();
    await page.getByRole('button', {name: /Close (?:analysis|processing|toolbox)/i}).click();
    assert.ok(await map.evaluate(element => element.isConnected));
    assert.deepEqual(await page.locator('.layer-name').allTextContents(), layers);
    assert.equal(await filter.inputValue(), 'Autauga');
    assert.match(await page.locator('.gis-tally').innerText(), /1 \/ 3,109/);
  } finally {
    await page.close();
  }
}

async function checkChunkFailure(browser, url) {
  for (const failInputEditor of [false, true]) {
    const page = await browser.newPage({viewport: {width: 1370, height: 900}});
    try {
      const chunk = failInputEditor ? /\/assets\/input-draft-[^/]+\.js$/ : /\/assets\/catalog-[^/]+\.js$/;
      await page.route(chunk, route => route.abort());
      await page.goto(url);
      const filter = page.getByLabel('Filter features', {exact: true});
      await filter.fill('Autauga');
      const tally = page.locator('.gis-tally');
      await page.getByText(/1 \/ 3,109/).first().waitFor();
      await page.getByRole('button', {name: 'Contributors', exact: true}).click();
      if (failInputEditor) {
        await page.getByRole('searchbox', {name: 'Search operators'}).fill('GPUKShortestPaths');
        await page.locator('[data-operator="GPUKShortestPaths"]').click();
        await page.getByRole('button', {name: 'Close input editor'}).click();
        await page.getByRole('button', {name: 'Back to map'}).click();
      } else {
        await page.getByRole('button', {name: 'Close catalog'}).click();
      }
      assert.match(await tally.innerText(), /1 \/ 3,109/);
      assert.equal(await filter.inputValue(), 'Autauga');
    } finally {
      await page.close();
    }
  }
}

async function checkUntestableMoran(browser, url) {
  const page = await browser.newPage({viewport: {width: 1370, height: 900}});
  try {
    await page.goto(url);
    const features = [[1, 1], [1, 0], [0, 1], [1, 2], [2, 1]].map(
      ([longitude, latitude], index) => ({
        type: 'Feature',
        properties: {value: index === 0 ? 5 : index},
        geometry: {
          type: 'Polygon',
          coordinates: [[
            [longitude, latitude], [longitude + 1, latitude], [longitude + 1, latitude + 1],
            [longitude, latitude + 1], [longitude, latitude]
          ]]
        }
      })
    );
    await page.getByLabel('Open map data').setInputFiles({
      name: 'rook-cross.geojson',
      mimeType: 'application/geo+json',
      buffer: Buffer.from(JSON.stringify({type: 'FeatureCollection', features}))
    });
    const importLayer = page.getByRole('button', {name: 'Import layer', exact: true});
    await importLayer.click();
    await page.getByRole('button', {name: 'Analyze', exact: true}).click();
    await page.locator('.gis-statistics').getByLabel('Neighbors').selectOption('rook');
    const layersBefore = await page.locator('.luma-map-layers li').count();
    await page.getByRole('button', {name: 'Calculate statistic', exact: true}).click();
    await page.locator('.gis-statistics [role=alert]').filter({hasText: /No testable areas/})
      .waitFor({timeout: 45_000});
    assert.equal(await page.locator('.luma-map-layers li').count(), layersBefore);
  } finally {
    await page.close();
  }
}
