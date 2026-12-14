// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {WalkaroundWeightSource} from '../../walkaround/src/weights';
import {LiveRig, loadLiveWeights} from './live';
import type {MediaSource} from './media';

/** Verify optional weights before opening the live sources. */
export async function openLiveRig(
  device: Device,
  sources: MediaSource[],
  weightSource: WalkaroundWeightSource | undefined,
  signal: AbortSignal,
  report: (message: string) => void,
  loadWeights = loadLiveWeights
): Promise<LiveRig> {
  const weights = weightSource
    ? await loadWeights(weightSource, device.limits, signal, report)
    : undefined;
  signal.throwIfAborted();
  report('Opening four local video sources…');
  return LiveRig.open(device, sources, weights, signal);
}
