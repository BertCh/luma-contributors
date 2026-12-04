// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DeviceLostInfo} from '@luma.gl/core';
import {expect, test, vi} from 'vitest';
import {ResidentPanelView} from '../../../examples/deck/kepler-compute/src/resident-panel-request';
import {ResidentTooltipPins} from '../../../examples/deck/kepler-compute/src/resident-tooltip-pin';

function makeDevice() {
  let notifyLoss!: (information: DeviceLostInfo) => void;
  return {
    isLost: false,
    lost: new Promise<DeviceLostInfo>(resolve => {
      notifyLoss = resolve;
    }),
    dispose() {
      this.isLost = true;
      notifyLoss({reason: 'destroyed', message: 'Fixture disposed'});
    }
  };
}

test('closing a split view invalidates its captured requests on shared compute', () => {
  const device = makeDevice();
  const primary = new ResidentPanelView();
  const secondary = new ResidentPanelView();
  primary.bindDevice(device);
  secondary.bindDevice(device);
  const primaryRevision = primary.getRevision();
  const secondaryRevision = secondary.getRevision();
  secondary.dispose();
  expect(secondary.isCurrent(secondaryRevision)).toBe(false);
  expect(primary.isCurrent(primaryRevision)).toBe(true);
  secondary.mount();
  expect(secondary.isCurrent(secondaryRevision)).toBe(false);
  expect(secondary.isCurrent()).toBe(true);
});

test('device disposal invalidates before loss notification and an older device cannot retire its replacement', async () => {
  const view = new ResidentPanelView();
  const device = makeDevice();
  view.bindDevice(device);
  const listener = vi.fn();
  const unsubscribe = view.subscribe(listener);
  const revision = view.getRevision();
  device.dispose();
  expect(view.isCurrent(revision)).toBe(false);
  await device.lost;
  expect(listener).toHaveBeenCalledTimes(1);

  const intermediate = makeDevice();
  const replacement = makeDevice();
  view.bindDevice(intermediate);
  view.bindDevice(replacement);
  const replacementRevision = view.getRevision();
  intermediate.dispose();
  await intermediate.lost;
  expect(view.isCurrent(replacementRevision)).toBe(true);
  expect(listener).toHaveBeenCalledTimes(3);
  unsubscribe();
  view.dispose();
  expect(listener).toHaveBeenCalledTimes(3);
});

test('pin retirement releases closed views and replaced sources without clearing a newer sibling click', async () => {
  const listeners = new Set<() => void>();
  const notify = () => listeners.forEach(listener => listener());
  let clicked: object | undefined;
  let source = {};
  const clearClicked = vi.fn(() => {
    clicked = undefined;
    notify();
  });
  const pins = new ResidentTooltipPins({
    getClicked: () => clicked,
    clearClicked,
    resolve: () => ({source, revision: 'dataset:1'}),
    subscribe: listener => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    }
  });
  const click = (view: ResidentPanelView, pick: object) => {
    pins.capture(
      {
        datasetId: 'dataset',
        datasetRevision: 1,
        layerId: 'points',
        layerType: 'point',
        layerIndex: 0,
        sourceRowIndex: 2
      },
      view,
      pick
    );
    clicked = pick;
    notify();
  };
  const secondary = new ResidentPanelView();
  click(secondary, {index: 2});
  const initial = pins.current;
  expect(initial?.getRevision()).toBe('dataset:1');
  secondary.dispose();
  expect(pins.current).toBeUndefined();
  expect(listeners.size).toBe(0);
  await Promise.resolve();
  expect(clicked).toBeUndefined();
  expect(clearClicked).toHaveBeenCalledTimes(1);

  secondary.mount();
  click(secondary, {index: 2});
  secondary.dispose();
  const primary = new ResidentPanelView();
  const newerClick = {index: 2};
  click(primary, newerClick);
  await Promise.resolve();
  expect(clicked).toBe(newerClick);
  expect(pins.current?.view).toBe(primary);
  expect(clearClicked).toHaveBeenCalledTimes(1);

  // Replacement can reset the revision number, so the original source identity must match too.
  const primaryPin = pins.current;
  source = {};
  notify();
  expect(primaryPin?.getRevision()).toBeNull();
  expect(pins.current).toBeUndefined();
  expect(listeners.size).toBe(0);
  await Promise.resolve();
  expect(clicked).toBeUndefined();
  expect(clearClicked).toHaveBeenCalledTimes(2);
});
