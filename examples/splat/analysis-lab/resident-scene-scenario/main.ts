// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma} from '@luma.gl/core/api';
import {WebGPUDevice} from '@luma.gl/core/webgpu';
import {element} from '../src/lab-controls';
import {getLabDeviceOptions, withLabValidation} from '../src/lab-runtime';
import {runResidentSceneScenario} from './index';

const status = element('status');
const summary = element<HTMLTableElement>('summary');
const transfer = element<HTMLDetailsElement>('transfer');
const numberFormat = new Intl.NumberFormat(undefined, {maximumFractionDigits: 8});

function appendRow(table: HTMLTableElement, label: string, ...values: number[]): void {
  const row = table.tBodies[0].insertRow();
  const heading = document.createElement('th');
  heading.scope = 'row';
  heading.textContent = label;
  row.append(heading);
  for (const value of values) {
    row.insertCell().textContent = Number.isFinite(value)
      ? numberFormat.format(value)
      : 'Unavailable';
  }
}

async function showScenario(): Promise<void> {
  const reportError = (reason: unknown) => {
    status.textContent = reason instanceof Error ? reason.message : String(reason);
  };
  if (!navigator.gpu) throw new Error('Open this example in a WebGPU-enabled browser.');
  let deviceError: Error | undefined;
  const device = await luma.createDevice(
    getLabDeviceOptions(true, error => {
      deviceError ??= error;
    })
  );
  try {
    if (!(device instanceof WebGPUDevice)) throw new Error('A WebGPU device could not be created.');
    device.handle.addEventListener('uncapturederror', event => {
      deviceError ??= new Error(event.error.message);
      reportError(deviceError);
    });
    const report = await withLabValidation(
      device.handle,
      () => runResidentSceneScenario(device),
      reportError
    );
    if (deviceError) throw deviceError;
    const {values} = report;
    for (const [name, label] of [
      ['baseline', 'No rain'],
      ['rainfall', 'Rainfall']
    ]) {
      appendRow(
        summary,
        label,
        values[`${name}.runoff.massBalance.stored`],
        values[`${name}.camera.acceptedValidity`] ? values[`${name}.camera.depth`] : NaN
      );
    }
    const transferTable = transfer.querySelector('table')!;
    for (const word of report.transfer.words) {
      appendRow(transferTable, word.name, word.byteOffset, values[word.name]);
    }
    summary.hidden = false;
    transfer.hidden = false;
    const outcome = report.complete ? 'Complete' : 'Incomplete';
    status.textContent = `${outcome}. One final readback transferred ${report.transfer.byteLength} bytes.`;
  } catch (error) {
    reportError(error);
  } finally {
    device.destroy();
  }
}

void showScenario().catch(reason => {
  status.textContent = reason instanceof Error ? reason.message : String(reason);
});
