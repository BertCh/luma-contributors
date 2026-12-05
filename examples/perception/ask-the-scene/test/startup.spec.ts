// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';

it('starts without requesting the photo module, handles self queries, and clears an old reference on replay', async () => {
  const iframe = document.createElement('iframe');
  iframe.width = '960';
  iframe.height = '650';
  iframe.src = new URL('../index.html', import.meta.url).href;
  document.body.append(iframe);
  try {
    const find = (id: string) => iframe.contentDocument?.getElementById(id);
    const pick = (id: string) => find(id) as HTMLSelectElement;
    const button = (id: string) => find(id) as HTMLButtonElement;
    await expect
      .poll(() => find('answer-value')?.textContent, {timeout: 60_000})
      .toContain('2 observed chair');
    const urls = iframe.contentWindow?.performance
      .getEntriesByType('resource')
      .map(entry => entry.name);
    expect(urls?.some(url => /\/src\/photo(?:-weights)?\.ts(?:\?|$)/.test(url))).toBe(false);
    expect([...pick('query-class').options].map(option => option.value)).toEqual([
      'Table',
      'Chair',
      'Lamp'
    ]);
    expect(find('stage-detail')?.textContent).toContain('reduce-class-count');

    const notify = (control: HTMLElement) =>
      control.dispatchEvent(new Event('change', {bubbles: true}));
    const first = pick('first-object');
    const second = pick('second-object');
    const kind = pick('query-kind');
    kind.value = 'measure';
    notify(kind);
    second.value = first.value;
    notify(second);
    expect(button('submit-query').disabled).toBe(false);
    button('submit-query').click();
    await expect
      .poll(() => find('answer-value')?.textContent, {timeout: 30_000})
      .toContain('0.000 m');

    kind.value = 'relate';
    notify(kind);
    expect(button('submit-query').disabled).toBe(true);
    first.selectedIndex = 1;
    notify(first);
    expect(button('submit-query').disabled).toBe(false);
    second.value = first.value;
    notify(second);
    expect(button('submit-query').disabled).toBe(true);

    const input = find('reference-file') as HTMLInputElement;
    const transfer = new DataTransfer();
    transfer.items.add(
      new File(
        [
          JSON.stringify({
            type: 'text',
            text: 'Stored reference for the old scene',
            multi_modal: []
          })
        ],
        'scene.json',
        {type: 'application/json'}
      )
    );
    input.files = transfer.files;
    notify(input);
    await expect.poll(() => find('reference-result')?.textContent).toContain('Stored reference');
    button('replay-room').click();
    await expect
      .poll(() => find('answer-value')?.textContent, {timeout: 60_000})
      .toBe('Choose a query to inspect this scene.');
    expect(input.files?.length).toBe(0);
    expect(find('reference-result')?.textContent).toBe('');
  } finally {
    iframe.remove();
  }
}, 120_000);
