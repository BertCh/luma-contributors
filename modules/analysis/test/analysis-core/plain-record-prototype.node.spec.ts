// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  isPlainRecordPrototype,
  isRootObjectPrototype
} from '../../src/analysis-core/kernels/construction-snapshot';
import {isGPUComputationParameterMap} from '../../src/computation-record/computation-identity-validation';
import {getNetworkViews} from '../../src/gpu-network/network-view-utils';
import {getTrajectoryBindingViews} from '../../src/gpu-spatial-analysis/trajectory-analysis/trajectory-binding-validation';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

it('recognizes plain-record prototypes of any realm and null', () => {
  const foreignRoot = Object.getPrototypeOf(runInNewContext('({})')) as object;
  expect(foreignRoot).not.toBe(Object.prototype);
  expect(isRootObjectPrototype(foreignRoot)).toBe(true);
  expect(isRootObjectPrototype(Object.prototype)).toBe(true);
  expect(isPlainRecordPrototype(null)).toBe(true);
  expect(isPlainRecordPrototype(foreignRoot)).toBe(true);
  expect(isPlainRecordPrototype(Array.prototype)).toBe(false);
  class Bag {}
  expect(isPlainRecordPrototype(Bag.prototype)).toBe(false);
  expect(isRootObjectPrototype(Object.create(null))).toBe(false);
});

it('collects views from null-prototype and foreign-realm bags', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const first = createTransientView(graph, 'first', 'uint32', 1);
    const second = createTransientView(graph, 'second', 'float32', 1);
    const nullPrototypeBag = Object.assign(Object.create(null), {
      first,
      nested: Object.assign(Object.create(null), {second})
    });
    const foreignBag = runInNewContext('({first, nested: {second}})', {first, second}) as object;
    for (const bag of [nullPrototypeBag, foreignBag]) {
      expect(getNetworkViews(bag)).toEqual([first, second]);
      expect(Object.values(getTrajectoryBindingViews(bag))).toEqual([first, second]);
    }
  } finally {
    device.destroy();
  }
});

it('accepts null-prototype and foreign-realm parameter maps', () => {
  expect(isGPUComputationParameterMap(Object.create(null))).toBe(true);
  expect(isGPUComputationParameterMap(runInNewContext('({radius: 2})'))).toBe(true);
  expect(isGPUComputationParameterMap([])).toBe(false);
  expect(isGPUComputationParameterMap(new (class Parameters {})())).toBe(false);
});
