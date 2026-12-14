// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck} from '@deck.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {Buffer} from '@luma.gl/core';
import {GPUVector, getGPUVectorBuffer} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createRouteMidpoints} from '../../../../../examples/deck/spatial-analysis-showcase/great-circle-pairs/analysis';

it('draws and picks resident great-circle results in a stock Deck layer across updates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const upload = (name: string, values: number[]) =>
    new GPUVector({
      name,
      type: 'buffer',
      format: 'float32x2',
      length: values.length / 2,
      buffer: device.createBuffer({
        data: Float32Array.from(values),
        usage: Buffer.STORAGE | Buffer.COPY_DST
      }),
      ownsBuffer: true
    });
  // At zoom 3, 1.40625 degrees along the equator spans 16 pixels.
  const origins = upload('origins', [-1.90625, 0, 0.40625, 0]);
  const targets = upload('targets', [-0.90625, 0, 2.40625, 0]);
  const parent = document.createElement('div');
  document.body.append(parent);
  let deck: Deck | undefined;
  let scene: Awaited<ReturnType<typeof createRouteMidpoints>> | undefined;
  let failure: Error | undefined;
  try {
    scene = await createRouteMidpoints(device, {origins, targets});
    const attributes = scene.layer.props.data.attributes;
    const positions = attributes?.['getPosition'];
    const radii = attributes?.['getRadius'];
    if (!(positions instanceof GPUVector) || !(radii instanceof GPUVector))
      throw new Error('Expected live GPU vectors');
    const buffers = [positions, radii].map(getGPUVectorBuffer);
    const reads = buffers.map(buffer => vi.spyOn(buffer, 'readAsync'));
    deck = new Deck({
      device,
      parent,
      width: 64,
      height: 64,
      useDevicePixels: false,
      initialViewState: {longitude: 0, latitude: 0, zoom: 3},
      layers: [scene.layer],
      onError: error => {
        failure = error;
      }
    });
    await vi.waitFor(
      () => {
        if (failure) throw failure;
        expect(scene?.layer.getModels()[0]?.pipeline.linkStatus).toBe('success');
      },
      {timeout: 5000}
    );
    const pick = async (x: number) => (await deck!.pickObjectAsync({x, y: 32}))?.index;
    expect(await pick(16)).toBe(0);
    expect(await pick(22)).toBeUndefined();
    expect(await pick(48)).toBe(1);
    expect(await pick(54)).toBe(1);
    getGPUVectorBuffer(targets).write(Float32Array.of(1.90625, 0, 2.40625, 0));
    await scene.update({origins, targets});
    deck.redraw('updated routes');
    expect(await pick(32)).toBe(0);
    expect(await pick(48)).toBe(1);
    // The third frame puts the first midpoint back in view but too close to antipodal.
    getGPUVectorBuffer(origins).write(Float32Array.of(-89.95, 0, 0.40625, 0));
    getGPUVectorBuffer(targets).write(Float32Array.of(89.95, 0, 2.40625, 0));
    await scene.update({origins, targets});
    deck.redraw('near-antipodal route');
    expect(await pick(32)).toBeUndefined();
    expect(await pick(48)).toBe(1);
    expect(failure).toBeUndefined();
    for (const read of reads) expect(read).not.toHaveBeenCalled();
    deck.finalize();
    deck = undefined;
    for (const buffer of buffers) expect(buffer.destroyed).toBe(false);
    scene.destroy();
    scene = undefined;
    for (const buffer of buffers) expect(buffer.destroyed).toBe(true);
    for (const vector of [origins, targets])
      expect(getGPUVectorBuffer(vector).destroyed).toBe(false);
  } finally {
    vi.restoreAllMocks();
    deck?.finalize();
    scene?.destroy();
    origins.destroy();
    targets.destroy();
    parent.remove();
  }
}, 15000);
