// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Deck, Layer} from '@deck.gl/core';
import type {Device} from '@luma.gl/core/api';

type LossSignal = Pick<Device, 'lost' | 'isLost'>;
type LossWatcher = {
  error?: Error;
  listeners: Set<(error: Error) => void>;
};
const watchers = new WeakMap<LossSignal, LossWatcher>();

function reportLoss(watcher: LossWatcher, message?: string) {
  const error = new Error(message || 'The workspace WebGPU device was lost.');
  watcher.error = error;
  const activeListeners = [...watcher.listeners];
  watcher.listeners.clear();
  for (const listener of activeListeners) listener(error);
}

/** Keep a single promise callback for a device that can outlive many Deck roots. */
export function watchMapDevice(device: LossSignal, listener: (error: Error) => void) {
  let watcher = watchers.get(device);
  if (!watcher) {
    const created: LossWatcher = {listeners: new Set()};
    watchers.set(device, created);
    void device.lost.then(({message}) => {
      if (!created.error) reportLoss(created, message);
    });
    watcher = created;
  }
  watcher.listeners.add(listener);
  if (watcher.error || device.isLost) {
    const activeWatcher = watcher;
    queueMicrotask(() => {
      if (!activeWatcher.listeners.has(listener)) return;
      if (activeWatcher.error) {
        activeWatcher.listeners.delete(listener);
        listener(activeWatcher.error);
      } else reportLoss(activeWatcher);
    });
  }
  return () => {
    watcher.listeners.delete(listener);
  };
}

const rootLayers = new WeakMap<Deck, Map<Layer, Layer>>();

/** A descriptor owns Deck state once consumed. Its data can survive across root lifetimes. */
export function getRootLayers(root: Deck, templates: readonly Layer[]): Layer[] {
  const previous = rootLayers.get(root);
  const current = new Map<Layer, Layer>();
  const layers = templates.map(template => {
    const layer = previous?.get(template) ?? template.clone({});
    current.set(template, layer);
    return layer;
  });
  rootLayers.set(root, current);
  return layers;
}
