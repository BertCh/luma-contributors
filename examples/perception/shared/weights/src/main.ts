// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {parseNeuralSafetensors} from '@luma-contributors/analysis/analysis-core';
import {PerceptionWeightCache, preflightPerceptionWeights} from '../index';

const syntheticResult = document.querySelector<HTMLElement>('#synthetic-result')!;
const form = document.querySelector<HTMLFormElement>('#checkpoint-form')!;
const loadButton = document.querySelector<HTMLButtonElement>('#load')!;
const cancelButton = document.querySelector<HTMLButtonElement>('#cancel')!;
const progress = document.querySelector<HTMLProgressElement>('#progress')!;
const status = document.querySelector<HTMLElement>('#status')!;
const sourceLabels = {
  network: 'Downloading',
  'cache-storage': 'Cache Storage',
  opfs: 'Origin private file system'
};

const synthetic = preflightPerceptionWeights(
  [
    {id: 'stub-depth', buffers: [{byteLength: 64, maximumBindingBytes: 32}, {byteLength: 24}]},
    {id: 'stub-mask', buffers: [{byteLength: 16}]}
  ],
  {maxBufferSize: 64, maxStorageBufferBindingSize: 32},
  104
);
syntheticResult.textContent =
  `Two stub models fit in ${synthetic.residentWeightBytes} bytes across ${synthetic.bufferCount} ` +
  `buffers with a ${synthetic.largestBufferBytes}-byte buffer limit and a ` +
  `${synthetic.largestStorageBindingBytes}-byte storage binding limit.`;

let activeDownload: AbortController | undefined;
cancelButton.addEventListener('click', () => activeDownload?.abort());
form.addEventListener('submit', event => {
  event.preventDefault();
  if (!activeDownload) void loadCheckpoint();
});

async function loadCheckpoint(): Promise<void> {
  const fields = new FormData(form);
  const controller = new AbortController();
  activeDownload = controller;
  loadButton.disabled = true;
  cancelButton.disabled = false;
  progress.hidden = true;
  status.textContent = 'Checking the local cache…';
  try {
    const cache = new PerceptionWeightCache({
      version: 'preview-v1',
      models: [
        {
          id: 'checkpoint',
          url: String(fields.get('url')),
          sha256: String(fields.get('sha256')),
          bytes: Number(fields.get('bytes')),
          licence: String(fields.get('licence')),
          dtype: String(fields.get('dtype'))
        }
      ]
    });
    const bytes = await cache.load('checkpoint', {
      signal: controller.signal,
      onProgress: ({source, loadedBytes, totalBytes}) => {
        progress.max = totalBytes;
        progress.value = loadedBytes;
        progress.hidden = false;
        status.textContent = `${sourceLabels[source]} · ${loadedBytes} of ${totalBytes} bytes`;
      }
    });
    const checkpoint = parseNeuralSafetensors(bytes);
    status.textContent = `Verified ${bytes.byteLength} bytes and read ${checkpoint.tensors.size} tensors.`;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    status.textContent = controller.signal.aborted ? 'Download cancelled.' : message;
  } finally {
    activeDownload = undefined;
    loadButton.disabled = false;
    cancelButton.disabled = true;
  }
}
