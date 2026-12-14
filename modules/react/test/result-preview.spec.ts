// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test} from 'vitest';
import {parseMapFeatures} from '../src/map';
import type {MapDataset} from '../src/workspace/session';
import {ResultPreview} from '../src/workspace/processing/result-preview';
import '../src/workspace/workspace.css';

test('review a result on a narrow screen, publish edited symbology or matched differences', () => {
  const host = document.createElement('div');
  host.className = 'gis-shell';
  host.style.cssText =
    'width:360px;height:640px;--lab-line:#ddd;--lab-ink:#222;--lab-accent:#514be1;--lab-paper:#eee;--lab-muted:#555';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const published: MapDataset[] = [];
  const dataset: MapDataset = {
    name: 'Stations',
    features: parseMapFeatures('lon,lat,name,initial,reading\n1,2,South,10,5\n1,3,North,20,13'),
    summary: [{label: 'Valid stations', value: 2}],
    table: [
      {period: 'April', count: 1},
      {period: 'May', count: 1}
    ]
  };
  function render(baseline?: MapDataset) {
    flushSync(() =>
      root.render(
        createElement(ResultPreview, {
          key: baseline ? 'comparison' : 'result',
          dataset,
          baseline,
          onPublish: result => published.push(result)
        })
      )
    );
  }
  function find(selector: string) {
    return host.querySelector<HTMLElement>(selector)!;
  }
  function click(label: string) {
    const button = Array.from(host.querySelectorAll('button')).find(
      item => item.textContent?.trim() === label
    );
    flushSync(() => button!.click());
  }
  function change(label: string, value: string) {
    const field = find('[aria-label="' + label + '"]');
    const input = field instanceof HTMLInputElement;
    const prototype = input ? HTMLInputElement.prototype : HTMLSelectElement.prototype;
    Object.getOwnPropertyDescriptor(prototype, 'value')!.set!.call(field, value);
    flushSync(() => field.dispatchEvent(new Event(input ? 'input' : 'change', {bubbles: true})));
  }
  render();
  expect(find('.result-map canvas').clientHeight).toBeGreaterThan(0);
  const body = find('.result-body');
  expect(body.scrollWidth).toBe(body.clientWidth);
  change('Result color field', 'reading');
  change('Result classification', 'equal');
  expect(find('.result-statistics').textContent).toContain('Mean9');
  flushSync(() => find('.result-bars button').click());
  expect(find('.result-bars button').getAttribute('aria-pressed')).toBe('true');
  click('Table');
  change('Search result rows', 'North');
  expect(find('tbody').textContent).not.toContain('South');
  click('North');
  expect(find('.result-selection').textContent).toContain('North');
  click('Summary');
  expect(find('.result-measures').textContent).toContain('Valid stations');
  expect(find('[aria-label="Analysis table"]').textContent).toContain('May');
  change('Result layer name', 'Reviewed');
  click('Publish layer');
  expect(published[0]).toMatchObject({
    name: 'Reviewed',
    style: {field: 'reading', method: 'equal'}
  });
  expect(published[0].features).toBe(dataset.features);

  render({
    name: 'Before',
    features: parseMapFeatures('lon,lat,name,reading\n1,3,North,9\n1,2,South,8')
  });
  expect(find('[aria-label="Comparison divider"]')).toBeTruthy();
  expect(find('[aria-label="Run summaries"]').textContent).toContain('Valid stations');
  click('Publish change');
  expect(published[1].features.map(item => item.properties['Δ reading'])).toEqual([-3, 4]);
});
