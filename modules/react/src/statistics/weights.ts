// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import type {GPUSpatialWeightsInformation} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {destroyResources, rollbackResources} from '../core/resources';
import type {Criterion, PolygonDataset} from './types';
import {buildWeights} from './commands';

/** Verified, row-standardized CSR storage. All buffers are borrowed and read-only. */
export type ContiguityWeights = Readonly<{
  offsets: Buffer;
  neighbors: Buffer;
  weights: Buffer;
  information?: GPUSpatialWeightsInformation;
}>;

type SharedWeights = {
  ready: Promise<ContiguityWeights>;
  owned: Buffer[];
  references: number;
};

// Two live statistics may analyze different variables on exactly the same geometry.
// Share the pending build as well as the completed buffers, never writable outputs.
const devices = new WeakMap<Device, WeakMap<PolygonDataset, Map<Criterion, SharedWeights>>>();

export async function acquireContiguityWeights(
  device: Device,
  data: PolygonDataset,
  criterion: Criterion
) {
  let datasets = devices.get(device);
  if (!datasets) {
    datasets = new WeakMap();
    devices.set(device, datasets);
  }
  let entries = datasets.get(data);
  if (!entries) {
    entries = new Map();
    datasets.set(data, entries);
  }
  let entry = entries.get(criterion);
  if (!entry) {
    const owned: Buffer[] = [];
    entry = {owned, references: 0, ready: buildWeights(device, owned, data, criterion)};
    entries.set(criterion, entry);
  }
  const shared = entry;
  shared.references++;
  let released = false;
  const destroy = () => {
    if (released) return;
    released = true;
    shared.references--;
    if (shared.references === 0) {
      entries.delete(criterion);
      destroyResources('Contiguity weights', shared.owned);
    }
  };
  try {
    const result = await shared.ready;
    return {run: () => result, destroy};
  } catch (cause) {
    rollbackResources('Contiguity weights', [{destroy}], cause);
  }
}
