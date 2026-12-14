// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {toRecordedLensFile} from './registry';
import {getLensScenarioPresentation} from './scenario-presentations';
import type {
  LensScenarioDescriptor,
  LensScenarioResult,
  LensScenarioRunOptions,
  RecordedLensFile
} from './types';

/** Describes the adapter a record was captured on, for the recorded envelope. */
export function getLensAdapterLabel(device: Device): string {
  const {renderer, vendor, type, gpuBackend} = device.info;
  return `${renderer || vendor || type}${gpuBackend ? ` (${gpuBackend})` : ''}`;
}

/** Skip stale loads and wait for any submitted work to clean up before discarding stale results. */
export async function runLensScenario(
  scenario: Pick<LensScenarioDescriptor, 'load'>,
  device: Device,
  options?: LensScenarioRunOptions
): Promise<LensScenarioResult> {
  const signal = options?.signal;
  signal?.throwIfAborted();
  const loaded = await scenario.load();
  signal?.throwIfAborted();
  const result = await loaded.run(device, options);
  signal?.throwIfAborted();
  return result;
}

/**
 * Runs a scenario and returns the encoded file written to docs/lens-records. Decode it with
 * fromRecordedLensFile before accessing graphs or numeric capture values.
 */
export async function captureLensScenarioRecord(
  scenario: Pick<LensScenarioDescriptor, 'id' | 'load' | 'presentation'>,
  device: Device,
  options?: {signal?: AbortSignal; recordedAt?: string}
): Promise<RecordedLensFile> {
  const result = await runLensScenario(scenario, device, options);
  return toRecordedLensFile(result, {
    scenarioId: scenario.id,
    recordedAt: options?.recordedAt ?? new Date().toISOString(),
    adapterLabel: getLensAdapterLabel(device),
    variant: result.adapter.variant,
    presentation: scenario.presentation ?? getLensScenarioPresentation(scenario.id)
  });
}
