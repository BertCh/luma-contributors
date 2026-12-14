// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {strict as assert} from 'node:assert';
import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {Model} from '@luma.gl/engine';
import {test, vi} from 'vitest';
import {DotLayer} from '../../../../website/src/gpu/demos/kit';

function createLayerFixture() {
  const device = new NullDevice({});
  Object.defineProperties(device, {
    type: {value: 'webgpu'},
    info: {value: {...device.info, shadingLanguage: 'wgsl', shadingLanguageVersion: 100}}
  });
  const data = device.createBuffer({byteLength: 8, usage: Buffer.STORAGE});
  const allocate = vi.spyOn(device, 'createBuffer');
  return {
    data,
    device,
    getUniformBuffer: () => allocate.mock.results[0]?.value,
    construct: () => new DotLayer(device, data, data, 1)
  };
}

test('a failed demo model constructor releases the allocated layer buffer', () => {
  const {data, device, getUniformBuffer, construct} = createLayerFixture();
  const failure = new Error('Model construction failed');
  vi.spyOn(device, 'createRenderPipeline').mockImplementationOnce(() => {
    throw failure;
  });
  try {
    assert.throws(construct, error => error === failure);
    assert.equal(getUniformBuffer()?.destroyed, true);
    assert.equal(data.destroyed, false);
    assert.equal(device.isLost, false);
  } finally {
    data.destroy();
    device.destroy();
  }
});

test('a throwing demo model destructor still releases the layer buffer', () => {
  const {data, device, getUniformBuffer, construct} = createLayerFixture();
  const failure = new Error('Model destruction failed');
  const destroy = Model.prototype.destroy;
  try {
    const layer = construct();
    const destroyModel = vi.spyOn(Model.prototype, 'destroy').mockImplementationOnce(function (
      this: Model
    ) {
      destroy.call(this);
      throw failure;
    });
    try {
      assert.throws(
        () => layer.destroy(),
        error => error === failure
      );
      assert.equal(destroyModel.mock.calls.length, 1);
      assert.equal(getUniformBuffer()?.destroyed, true);
      assert.equal(data.destroyed, false);
      assert.equal(device.isLost, false);
    } finally {
      destroyModel.mockRestore();
    }
  } finally {
    data.destroy();
    device.destroy();
  }
});
