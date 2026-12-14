// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {SynthesisElement} from './synthesis-engine-types';

const ID = 'SynthesisEngine';

/** Packs channel row offsets followed by emitter indices, in ascending emitter order. @internal */
export function prepareSynthesisChannels(
  emitterIds: readonly string[],
  elements: ReadonlyMap<string, SynthesisElement>,
  outputChannels: Readonly<Record<string, number>> | undefined,
  requestedCount: number | undefined
): {channelCount: number; channelRoutes?: Uint32Array<ArrayBuffer>} {
  if (outputChannels === undefined) {
    validateRequirement(
      ID,
      requestedCount === undefined || requestedCount === emitterIds.length,
      'channelCount must equal emitterIds.length without outputChannels'
    );
    return {channelCount: emitterIds.length};
  }

  let minimumCount = 0;
  const channelById = new Map<string, number>();
  for (const [id, channel] of Object.entries(outputChannels)) {
    const element = elements.get(id);
    if (!element) throw new RangeError(`${ID} outputChannels refers to unknown element "${id}"`);
    if (element.kind === 'string')
      throw new RangeError(
        `${ID} outputChannels cannot map string "${id}". Map its bodyId instead.`
      );
    validateCapacity(ID, `outputChannels[${id}]`, channel, 0, 0xfffffffe);
    channelById.set(id, channel);
    minimumCount = Math.max(minimumCount, channel + 1);
  }
  const channelCount = requestedCount ?? minimumCount;
  validateCapacity(ID, 'channelCount', channelCount, minimumCount, 0xfffffffe - emitterIds.length);
  const channelRoutes = new Uint32Array(channelCount + 1 + emitterIds.length);
  const offsets = new Uint32Array(channelCount);
  const channels = emitterIds.map(id => {
    const channel = channelById.get(id);
    if (channel === undefined)
      throw new RangeError(`${ID} outputChannels is missing emitter "${id}"`);
    offsets[channel]++;
    return channel;
  });
  let offset = channelCount + 1;
  for (let channel = 0; channel < channelCount; channel++) {
    channelRoutes[channel] = offset;
    const count = offsets[channel];
    offsets[channel] = offset;
    offset += count;
  }
  channelRoutes[channelCount] = offset;
  for (const [emitterIndex, channel] of channels.entries()) {
    channelRoutes[offsets[channel]++] = emitterIndex;
  }
  return {channelCount, channelRoutes};
}

/** Sums element-major dry pressure with one float32 addition per route, as on the GPU. @internal */
export function sumSynthesisChannels(
  routes: Uint32Array,
  blockFrames: number,
  emitterPressure: Float32Array,
  output: Float32Array
): void {
  const channelCount = output.length / blockFrames;
  for (let channel = 0; channel < channelCount; channel++) {
    const channelOffset = channel * blockFrames;
    for (let frameIndex = 0; frameIndex < blockFrames; frameIndex++) {
      let pressure = 0;
      for (let route = routes[channel]; route < routes[channel + 1]; route++) {
        pressure = Math.fround(
          pressure + emitterPressure[routes[route] * blockFrames + frameIndex]
        );
      }
      output[channelOffset + frameIndex] = pressure;
    }
  }
}
