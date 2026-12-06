// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import asymmetricPhoto from './asymmetric-photo.base64?raw';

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

it('preserves device-loss diagnosis after a pending photo load unwinds and reports explicit cancellation separately', async () => {
  const source = new URL('../index.html', import.meta.url);
  const response = await fetch(source);
  expect(response.ok).toBe(true);
  const html = await response.text();
  const iframe = document.createElement('iframe');
  iframe.width = '960';
  iframe.height = '650';
  iframe.srcdoc = html.replace(
    '<head>',
    `<head><base href="${source.href}"><script>
    // Vitest transforms the example's imports too. This iframe runs without its test runner.
    globalThis.__vitest_browser_runner__ ??= {wrapDynamicImport: loadModule => loadModule()};
    const requestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      const device = await requestDevice.apply(this, args);
      window.testLoseDevice = () => device.destroy();
      return device;
    };
    window.testSubmitPhoto = (encodedPhoto, readManifest) => {
      function selectFile(id, file) {
        const input = document.getElementById(id);
        const transfer = new DataTransfer();
        transfer.items.add(file);
        input.files = transfer.files;
        const selected = input.files[0];
        if (!(selected instanceof File) || selected.name !== file.name || selected.size !== file.size) {
          throw new Error('Could not select ' + file.name + ' in the example frame.');
        }
        return selected;
      }
      const bytes = Uint8Array.from(atob(encodedPhoto), character => character.charCodeAt(0));
      selectFile('photo-file', new File([bytes], 'photo.png', {type: 'image/png'}));
      const manifest = selectFile(
        'manifest-file', new File(['{}'], 'deferred-manifest.json', {type: 'application/json'})
      );
      Object.defineProperty(manifest, 'arrayBuffer', {value: readManifest});
      const form = document.getElementById('photo-form');
      const submit = document.getElementById('submit-photo');
      form.closest('details').open = true;
      if (submit.disabled || !form.checkValidity()) throw new Error('Photo form is not ready.');
      form.requestSubmit(submit);
    };
  </script>`
  );
  document.body.append(iframe);
  try {
    const element = <Type extends HTMLElement>(id: string) =>
      iframe.contentDocument?.getElementById(id) as Type | undefined;
    await expect
      .poll(() => element('answer-value')?.textContent, {timeout: 60_000})
      .toContain('2 observed chair');
    const realm = iframe.contentWindow as Window & {
      testLoseDevice(): void;
      testSubmitPhoto(photo: string, readManifest: () => Promise<ArrayBuffer>): void;
    };
    const cancel = element<HTMLButtonElement>('cancel-photo')!;
    const message = element('operation-message')!;
    const submit = element<HTMLButtonElement>('submit-photo')!;
    for (const loseDevice of [false, true]) {
      let enteredRead = false;
      let releaseRead!: (bytes: ArrayBuffer) => void;
      const pendingRead = new Promise<ArrayBuffer>(resolve => {
        releaseRead = resolve;
      });
      // Select and instrument the actual File in the same realm that reads it.
      realm.testSubmitPhoto(asymmetricPhoto.trim(), () => {
        enteredRead = true;
        return pendingRead;
      });
      expect(cancel.hidden).toBe(false);
      await expect.poll(() => enteredRead || cancel.hidden, {timeout: 20_000}).toBe(true);
      expect(enteredRead, `Photo failed before reading the manifest: ${message.textContent}`).toBe(
        true
      );
      if (loseDevice) {
        realm.testLoseDevice();
        await expect.poll(() => element('scene-summary')?.textContent).toBe('WebGPU device lost.');
      } else {
        cancel.click();
      }
      const diagnosis = message.textContent;
      releaseRead(new TextEncoder().encode('{}').buffer);
      await expect.poll(() => cancel.hidden).toBe(true);
      if (loseDevice) {
        expect(message.textContent).toBe(diagnosis);
        expect(diagnosis?.length).toBeGreaterThan(0);
        expect(element('scene-summary')?.textContent).toBe('WebGPU device lost.');
        expect(submit.disabled).toBe(true);
      } else {
        expect(message.textContent).toBe('Photo load cancelled.');
        expect(submit.disabled).toBe(false);
      }
    }
  } finally {
    iframe.remove();
  }
}, 90_000);
