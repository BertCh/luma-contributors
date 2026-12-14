// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUNetworkReachability,
  recommendReachabilityIterations
} from '@luma-contributors/analysis/gpu-network';
import {definePipeline} from '../core/pipeline';
import {createLeases, destroyResources, rollbackResources} from '../core/resources';

/** Directed, packed CSR. A GPU column is borrowed for the lifetime of the session. */
export type NetworkDataset = {
  offsets: Uint32Array | Buffer;
  neighbors: Uint32Array | Buffer;
  weights: Float32Array | Buffer;
};

export type NetworkReachabilitySetup = {
  network: NetworkDataset;
  /** Increase for long chains. By default the contributor estimates a grid's diameter. */
  maximumIterations?: number;
};

export type NetworkReachabilityResult = {
  count: number;
  startNode: number;
  /** Advances with each search, even when the origin and cost buffer are unchanged. */
  revision: number;
  /** Whether this result can still be inspected, independent of retained storage. */
  isCurrent(): boolean;
  /** One float32 per node. Unreachable nodes have positive infinity. */
  costs: Buffer;
  /** Explicit four-byte inspection. Rejects after the next search or disposal. */
  readCost(node: number): Promise<number>;
  /** Keep the buffer alive until its Deck layer is finalized. Contents are mutable. */
  retain(): () => void;
};

export type NetworkReachabilitySession = {
  run(startNode: number): Promise<NetworkReachabilityResult>;
  destroy(): void;
};

function checkNode(node: number, count: number) {
  if (!Number.isInteger(node) || node < 0 || node >= count) {
    throw new RangeError(`Network reachability requires a node in [0, ${count})`);
  }
}

/** Compile once per topology and device. A new origin writes one uint32. */
export async function createNetworkReachabilitySession(
  device: Device,
  {network, maximumIterations}: NetworkReachabilitySetup
): Promise<NetworkReachabilitySession> {
  if (device.type !== 'webgpu' || device.isLost) {
    throw new Error('Network reachability requires a live WebGPU device');
  }
  const {offsets, neighbors, weights} = network;
  const count = offsets.byteLength / 4 - 1;
  if (
    count < 1 ||
    !Number.isInteger(count) ||
    !neighbors.byteLength ||
    neighbors.byteLength % 4 ||
    neighbors.byteLength !== weights.byteLength ||
    (offsets instanceof Uint32Array &&
      (offsets[0] !== 0 || offsets[count] > neighbors.byteLength / 4))
  ) {
    throw new Error('Network reachability requires packed CSR offsets and matching edge columns');
  }

  const graph = new GPUCommandGraph(device, {id: 'react-network-reachability'});
  const owned: Buffer[] = [];
  const {retain, release} = createLeases('Network reachability', () =>
    destroyResources('Network reachability', owned.splice(0))
  );
  let compiled: CompiledGPUCommandGraph | undefined;
  let destroyed = false;
  let revision = 0;

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    const resources = [{destroy: release}];
    if (compiled) resources.push(compiled);
    destroyResources('Network reachability', resources);
  }

  function allocate(id: string, source: number | Uint32Array | Float32Array, usage = 0) {
    const buffer = device.createBuffer({
      id: `network-reachability-${id}`,
      usage: Buffer.STORAGE | usage,
      ...(typeof source === 'number' ? {byteLength: 4 * source} : {data: source})
    });
    owned.push(buffer);
    return buffer;
  }

  // Give each logical slot its own graph key, even when borrowed buffers share a debug label.
  function bind<Format extends 'uint32' | 'float32'>(
    id: string,
    source: Buffer | Uint32Array | Float32Array,
    format: Format
  ) {
    const buffer = source instanceof Buffer ? source : allocate(id, source);
    if (buffer.device !== device || buffer.destroyed || !(buffer.usage & Buffer.STORAGE)) {
      throw new Error(`Network ${id} requires a live STORAGE buffer on the analysis device`);
    }
    const {byteLength, usage} = buffer;
    return graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
      format,
      length: byteLength / 4
    });
  }

  try {
    const topology = {
      offsets: bind('offsets', offsets, 'uint32'),
      neighbors: bind('neighbors', neighbors, 'uint32'),
      weights: bind('weights', weights, 'float32')
    };
    const budget =
      maximumIterations ??
      recommendReachabilityIterations({nodeCount: count, localIterations: 32}).maximumIterations;
    const origin = allocate('origin', 1, Buffer.COPY_DST);
    const costs = allocate('costs', count, Buffer.COPY_SRC | Buffer.VERTEX);
    const converged = allocate('converged', 1, Buffer.COPY_SRC);
    graph.add(
      new GPUNetworkReachability({
        topology,
        startNodes: bind('origin', origin, 'uint32'),
        maximumIterations: budget,
        localIterations: 32,
        output: {
          costs: bind('costs', costs, 'float32'),
          status: {converged: bind('converged', converged, 'uint32')}
        }
      })
    );
    const executable = await graph.compileAsync();
    compiled = executable;
    const originValue = new Uint32Array(1);
    return {
      destroy,
      async run(startNode) {
        if (destroyed || device.isLost)
          throw new Error('Network reachability session is unavailable');
        checkNode(startNode, count);
        const current = ++revision;
        function isCurrent() {
          return !destroyed && !device.isLost && current === revision;
        }
        function checkCurrent() {
          if (!isCurrent()) throw new Error('Network reachability result is no longer current');
        }
        originValue[0] = startNode;
        origin.write(originValue);
        const encoder = device.createCommandEncoder();
        try {
          executable.encode(encoder, {parameters: undefined});
          device.submit(encoder.finish());
        } catch (error) {
          encoder.destroy();
          throw error;
        }
        const status = await converged.readAsync();
        checkCurrent();
        if (!new Uint32Array(status.buffer, status.byteOffset, 1)[0]) {
          throw new Error(
            `Network search stopped after ${budget} rounds. Increase maximumIterations.`
          );
        }
        return {
          count,
          startNode,
          revision: current,
          isCurrent,
          costs,
          retain,
          async readCost(node) {
            checkCurrent();
            checkNode(node, count);
            const bytes = await costs.readAsync(node * 4, 4);
            checkCurrent();
            return new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0];
          }
        };
      }
    };
  } catch (error) {
    rollbackResources('Network reachability', [{destroy}], error);
  }
}

export const networkReachabilityPipeline = definePipeline<
  NetworkReachabilitySetup,
  number,
  NetworkReachabilityResult
>({
  setupKey: ({network, maximumIterations}) => [
    network.offsets,
    network.neighbors,
    network.weights,
    maximumIterations
  ],
  create: createNetworkReachabilitySession
});
