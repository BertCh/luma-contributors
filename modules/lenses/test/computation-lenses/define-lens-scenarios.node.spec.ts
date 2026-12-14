// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {
  DEFAULT_LENS_RUNGS,
  createLensScenarioDescriptor
} from '../../src/computation-lenses/define-lens-scenarios';
import {runLensScenario} from '@luma-contributors/lenses/computation-lenses';

test('defineLensScenario derives entry, audience, rungs and defaultRung from a data row', () => {
  const descriptor = createLensScenarioDescriptor({
    id: 'define-test.row-defaults',
    element: 'RowDefaults',
    title: 'Row defaults',
    load: async () => ({run: async () => ({}) as never})
  });
  expect(descriptor?.entry).toBe('define-test');
  expect(descriptor?.audience).toBe('analyst');
  expect(descriptor?.rungs).toEqual(DEFAULT_LENS_RUNGS);
  expect(descriptor?.defaultRung).toBe('result');
});

test('runLensScenario honours an aborted signal before loading', async () => {
  const controller = new AbortController();
  controller.abort();
  let loaded = false;
  await expect(
    runLensScenario(
      {
        load: async () => {
          loaded = true;
          return {run: async () => ({}) as never};
        }
      },
      {} as never,
      {signal: controller.signal}
    )
  ).rejects.toBeTruthy();
  expect(loaded).toBe(false);
});

test('cancelling a pending import skips execution even for a scenario that ignores options', async () => {
  const controller = new AbortController();
  const run = vi.fn(async () => ({}) as never);
  const pending = runLensScenario({load: async () => ({run})}, {} as never, {
    signal: controller.signal
  });
  controller.abort(new Error('selection changed'));
  await expect(pending).rejects.toBe(controller.signal.reason);
  expect(run).not.toHaveBeenCalled();
});

test('cancellation during execution discards a completed record after scenario cleanup', async () => {
  const controller = new AbortController();
  const reason = new Error('selection changed');
  let released = false;
  const run = async () => {
    controller.abort(reason);
    await Promise.resolve();
    released = true;
    return {} as never;
  };
  await expect(
    runLensScenario({load: async () => ({run})}, {} as never, {signal: controller.signal})
  ).rejects.toBe(reason);
  expect(released).toBe(true);
});
