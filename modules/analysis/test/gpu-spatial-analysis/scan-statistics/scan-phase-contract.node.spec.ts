// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {
  GPUCommandGraph,
  GraphDataView,
  createTransientView,
  type GPUCommandNode,
  type GraphBufferUse
} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUSpatialScanStatistic} from '../../../src/gpu-spatial-analysis/scan-statistics/gpu-spatial-scan-statistic';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

function getPhaseContract(
  nodes: readonly GPUCommandNode[],
  kernels: ReturnType<typeof getGPUCommandNodeKernelSources>
) {
  const describeBuffer = (bound: GraphBufferUse['buffer']) => {
    const buffer = bound instanceof GraphDataView ? bound.buffer : bound;
    return {
      buffer: buffer.id,
      allocationBytes: buffer.byteLength,
      ...(bound instanceof GraphDataView
        ? {
            format: bound.format,
            byteOffset: bound.byteOffset,
            byteStride: bound.byteStride,
            length: bound.length,
            rowByteLength: bound.rowByteLength
          }
        : {})
    };
  };
  return {
    nodes: nodes.map(node => {
      const gate = node.condition;
      if (gate) expect(gate).toMatchObject({source: 'gpu', mode: 'indirect'});
      return {
        id: node.id,
        resources: node.resources?.map(resource => {
          if (!('buffer' in resource)) throw Error('unexpected non-buffer scan resource');
          return {usage: resource.usage, ...describeBuffer(resource.buffer)};
        }),
        gate:
          gate && gate.source === 'gpu' && gate.mode === 'indirect'
            ? {
                source: gate.source,
                mode: gate.mode,
                byteOffset: gate.byteOffset ?? 0,
                ...describeBuffer(gate.buffer)
              }
            : null
      };
    }),
    kernels
  };
}

for (const model of ['poisson', 'bernoulli', 'space-time-permutation'] as const)
  for (const parallelDraws of [false, true])
    it(`preserves phase order, shader text and dispatch constants: ${model}, parallel=${parallelDraws} (PTS-145)`, () => {
      const device = createNullWebGPUDevice();
      const graph = new GPUCommandGraph(device);
      let serial = 0;
      const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
        format: Format,
        length: number
      ) => createTransientView(graph, `phase-${serial++}`, format, length);
      try {
        const props = {
          id: 'phase-scan',
          model,
          parallelDraws,
          positions: view('float32x2', 3),
          cases: view('uint32', 6),
          ...(model === 'poisson'
            ? {baseline: view('float32', 6)}
            : model === 'bernoulli'
              ? {controls: view('uint32', 6)}
              : {}),
          parameters: view('uint32', 8),
          timeBuckets: 2,
          maximumWindowZones: 1,
          maximumPermutations: 2,
          maximumClusters: 2,
          output: {
            clusterIndices: view('uint32', 8),
            clusterStatistics: view('float32', 16),
            statistics: view('float32', 3),
            summary: view('uint32', 4)
          }
        } as const;
        const scan = new GPUSpatialScanStatistic(props);
        const nodes = scan.getCommandNodes(graph);
        // Reviewed phase contract, refreshed for B1/B2's exact fraction comparison and scoring.
        // Digests refreshed 2026-12-02: the contract JSON is byte-identical between bed78b077 and the
        // release pass; the old digests predate the luma.gl 10.0.0 graph (already stale at base).
        // Pins resources/gates as well as node order, complete WGSL and dispatch constants.
        const kernels = getGPUCommandNodeKernelSources(nodes);
        const contract = getPhaseContract(nodes, kernels);
        const signature = (candidate: readonly GPUCommandNode[]) =>
          JSON.stringify(getPhaseContract(candidate, kernels));
        const gated = nodes.find(node => node.condition)!;
        expect(gated).toBeDefined();
        expect(
          signature(
            nodes.map(node => (node === gated ? {...node, condition: undefined} : node))
          ) !== signature(nodes)
        ).toBe(true);
        const gate = gated.condition!;
        if (gate.source !== 'gpu' || gate.mode !== 'indirect')
          throw Error('expected indirect gate');
        expect(
          signature(
            nodes.map(node => {
              if (node !== gated) return node;
              // Indirect dispatch gates belong to compute nodes. Narrow the discriminant
              // before rebuilding the node, preserving the public command-node union.
              if (node.type !== 'compute') throw Error('expected gated compute node');
              return {...node, condition: {...gate, byteOffset: (gate.byteOffset ?? 0) + 12}};
            })
          ) !== signature(nodes)
        ).toBe(true);
        let swapped = false;
        const misbound = nodes.map(node => {
          if (swapped) return node;
          const resources = [...(node.resources ?? [])];
          for (let first = 0; first < resources.length; first++) {
            const left = resources[first];
            if (!('buffer' in left) || !(left.buffer instanceof GraphDataView)) continue;
            for (let second = first + 1; second < resources.length; second++) {
              const right = resources[second];
              if (!('buffer' in right) || !(right.buffer instanceof GraphDataView)) continue;
              if (
                left.buffer.format === right.buffer.format &&
                left.buffer.length === right.buffer.length &&
                left.buffer.buffer !== right.buffer.buffer
              ) {
                resources[first] = {...left, buffer: right.buffer};
                resources[second] = {...right, buffer: left.buffer};
                swapped = true;
                return {...node, resources};
              }
            }
          }
          return node;
        });
        expect(swapped).toBe(true);
        expect(signature(misbound) !== signature(nodes)).toBe(true);
        const digest = createHash('sha256').update(JSON.stringify(contract)).digest('hex');
        const expected = {
          poisson: [
            '9b653c648f92e981acd73e9754a92571cdfdca41eb63f598e5212f4b0596a472',
            '9b653c648f92e981acd73e9754a92571cdfdca41eb63f598e5212f4b0596a472'
          ],
          bernoulli: [
            'a8730db0d37e9abacf9f471fe6a274b5ac8b84501f1af2c94e7da86e01916dd4',
            '9756d856bac365a2906019b8d93425b64b83ef5093b9309669c1406a2fb71efa'
          ],
          'space-time-permutation': [
            '590de5ac5ee187c43a0bb570ebbcd8a31e484607e874b38be623e588689be78b',
            '371fc90ffad16910b07296f327dfa7b1a68accbdeaf1ef11aae57acbf1c0f41c'
          ]
        };
        expect(digest).toBe(expected[model][Number(parallelDraws)]);
      } finally {
        device.destroy();
      }
    });
