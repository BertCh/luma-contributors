// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck, OrthographicView} from '@deck.gl/core';
import {ScatterplotLayer} from '@deck.gl/layers';
import {Buffer, Texture} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {
  getNetworkPositions,
  REACHABILITY_EXTENSIONS,
  type ReachabilityStyleProps
} from '../src/network/extension';
import {createNetworkReachabilitySession} from '../src/network/gpu';

// The cheaper path from 0 to 2 goes through 1. Node 4 is isolated.
const network = {
  offsets: new Uint32Array([0, 2, 3, 4, 4, 4]),
  neighbors: new Uint32Array([1, 2, 2, 3]),
  weights: new Float32Array([2, 9, 3, 0])
};

it('reuses resident CSR and costs across directed searches and inspects only selected words', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Network reachability requires WebGPU');
  const weights = device.createBuffer({
    data: network.weights,
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const weightsRead = vi.spyOn(weights, 'readAsync');
  const session = await createNetworkReachabilitySession(device, {network: {...network, weights}});
  try {
    const first = await session.run(0);
    expect(first.isCurrent()).toBe(true);
    const costsRead = vi.spyOn(first.costs, 'readAsync');
    expect(await first.readCost(2)).toBe(5);
    expect(costsRead).toHaveBeenCalledWith(8, 4);
    await expect(first.readCost(5)).rejects.toThrow(RangeError);
    await expect(session.run(-1)).rejects.toThrow(RangeError);
    expect(first.isCurrent()).toBe(true);
    weights.write(new Float32Array([2, 9, 7, 0]));
    const updated = await session.run(0);
    expect(first.isCurrent()).toBe(false);
    expect(updated.revision).toBe(first.revision + 1);
    expect(updated.costs).toBe(first.costs);
    expect(await updated.readCost(2)).toBe(9);
    const next = await session.run(1);
    expect(updated.isCurrent()).toBe(false);
    expect(next.revision).toBe(updated.revision + 1);
    expect(next.costs).toBe(first.costs);
    await expect(first.readCost(2)).rejects.toThrow('no longer current');
    expect(costsRead).toHaveBeenCalledTimes(2);
    expect(weightsRead).not.toHaveBeenCalled();
    expect(await next.readCost(0)).toBe(Infinity);
    expect(await next.readCost(1)).toBe(0);
    expect(await next.readCost(3)).toBe(7);
    expect(await next.readCost(4)).toBe(Infinity);
    const release = next.retain();
    session.destroy();
    expect(next.isCurrent()).toBe(false);
    expect(next.costs.destroyed).toBe(false);
    await expect(next.readCost(1)).rejects.toThrow('no longer current');
    await expect(session.run(0)).rejects.toThrow('unavailable');
    release();
    release();
    expect(next.costs.destroyed).toBe(true);
    expect(weights.destroyed).toBe(false);
    costsRead.mockRestore();
  } finally {
    session.destroy();
    weightsRead.mockRestore();
    weights.destroy();
  }
}, 30000);

it('releases all owned network buffers even when the last lease encounters a throwing destructor', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Network reachability requires WebGPU');
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const session = await createNetworkReachabilitySession(device, {network});
    try {
      const result = await session.run(0);
      const origin = allocate.mock.results.find(
        ({value}) => value?.id === 'network-reachability-origin'
      )?.value;
      if (!origin) throw new Error('Expected a network origin buffer');
      const costDestroy = result.costs.destroy.bind(result.costs);
      vi.spyOn(result.costs, 'destroy').mockImplementationOnce(() => {
        costDestroy();
        throw new Error('Cost cleanup failed');
      });
      const release = result.retain();
      session.destroy();
      expect(origin.destroyed).toBe(false);
      expect(release).toThrow(AggregateError);
      expect(origin.destroyed).toBe(true);
      expect(release).not.toThrow();
      expect(result.retain).toThrow('resources have been released');
    } finally {
      session.destroy();
    }
  } finally {
    allocate.mockRestore();
  }
}, 30000);

it('rejects malformed CSR and incomplete travel costs', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Network reachability requires WebGPU');
  await expect(
    createNetworkReachabilitySession(device, {
      network: {...network, weights: new Float32Array(1)}
    })
  ).rejects.toThrow('matching edge columns');
  const count = 128;
  const session = await createNetworkReachabilitySession(device, {
    network: {
      offsets: Uint32Array.from({length: count + 1}, (_, index) => Math.min(index, count - 1)),
      neighbors: Uint32Array.from({length: count - 1}, (_, index) => index + 1),
      weights: new Float32Array(count - 1).fill(1)
    },
    maximumIterations: 1
  });
  try {
    await expect(session.run(0)).rejects.toThrow('Increase maximumIterations');
    expect(await (await session.run(count - 1)).readCost(count - 1)).toBe(0);
  } finally {
    session.destroy();
  }
}, 30000);

it('renders costs and picks a new origin without downloading either map column', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Network reachability requires WebGPU');
  const session = await createNetworkReachabilitySession(device, {network});
  const result = await session.run(0);
  const positions = device.createBuffer({
    data: new Float32Array([-24, 0, -12, 0, 0, 0, 12, 0, 24, 0]),
    usage: Buffer.VERTEX | Buffer.COPY_DST
  });
  const reads = [positions, result.costs].map(buffer => vi.spyOn(buffer, 'readAsync'));
  const layer = new ScatterplotLayer<unknown, ReachabilityStyleProps>({
    id: 'network-picking',
    coordinateSystem: 'cartesian',
    data: getNetworkPositions(positions, result.count, result.costs),
    getRadius: 4,
    radiusUnits: 'pixels',
    extensions: REACHABILITY_EXTENSIONS,
    retainAnalysis: result.retain,
    reachability: {startNode: result.startNode, maximumCost: 5, nodeCosts: result.costs},
    pickable: true
  });
  const parent = document.createElement('div');
  document.body.append(parent);
  const color = device.createTexture({
    width: 64,
    height: 64,
    format: 'rgba8unorm',
    usage: Texture.RENDER | Texture.COPY_SRC
  });
  const framebuffer = device.createFramebuffer({
    width: 64,
    height: 64,
    colorAttachments: [color],
    depthStencilAttachment: 'depth24plus'
  });
  const staging = device.createBuffer({
    byteLength: 64 * 64 * 4,
    usage: Buffer.COPY_DST | Buffer.MAP_READ
  });
  let deck: Deck<OrthographicView> | undefined;
  let failure: Error | undefined;
  try {
    deck = new Deck({
      device,
      parent,
      width: 64,
      height: 64,
      useDevicePixels: false,
      _framebuffer: framebuffer,
      views: new OrthographicView({id: 'map'}),
      initialViewState: {target: [0, 0], zoom: 0},
      layers: [layer],
      onError: error => {
        failure = error;
      }
    });
    await vi.waitFor(
      () => {
        if (failure) throw failure;
        expect(layer.state && layer.getModels()[0]?.pipeline.linkStatus).toBe('success');
      },
      {timeout: 10000}
    );
    const model = layer.getModels()[0];
    const centerRed = async () => {
      deck?.redraw('check reachability color');
      color.readBuffer({width: 64, height: 64}, staging);
      const pixels = await staging.readAsync();
      return pixels[(32 * 64 + 32) * 4];
    };
    // Node 2 is dark blue at the inclusive threshold and gray below it.
    expect(await centerRed()).toBeLessThan(60);
    expect((await deck.pickObjectAsync({x: 32, y: 32}))?.index).toBe(2);
    const updated = layer.clone({
      reachability: {...layer.props.reachability, maximumCost: 4}
    });
    deck.setProps({layers: [updated]});
    await vi.waitFor(() => expect(updated.state).toBeDefined());
    expect(await centerRed()).toBeGreaterThan(150);
    expect(updated.getModels()[0]).toBe(model);
    expect(failure).toBeUndefined();
    for (const read of reads) expect(read).not.toHaveBeenCalled();
    session.destroy();
    expect(result.costs.destroyed).toBe(false);
    deck.finalize();
    deck = undefined;
    expect(result.costs.destroyed).toBe(true);
    expect(positions.destroyed).toBe(false);
  } finally {
    deck?.finalize();
    session.destroy();
    for (const read of reads) read.mockRestore();
    positions.destroy();
    framebuffer.destroy();
    color.destroy();
    staging.destroy();
    parent.remove();
  }
}, 30000);
