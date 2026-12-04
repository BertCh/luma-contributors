// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUNetworkInhomogeneousK} from '../../src/gpu-network/network-point-process/gpu-network-inhomogeneous-k';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {createStatusOracleHarness} from './network-analysis/network-status-oracles-harness';

it('R5 radius-order bit is per row and clears after repairing the radii', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createStatusOracleHarness(device);
  const radii = harness.input('float32', Float32Array.of(4, 3));
  const status = harness.output('uint32', 2);
  // All data describe a valid length-4 edge. Only the second radius violates
  // increasing order: its complete diagnostic word is bit 16, with bits
  // 1/2/4/8/32 absent. The first radius must remain exactly zero.
  await harness.run(
    new GPUNetworkInhomogeneousK({
      eventNodeIds: harness.input('uint32', Uint32Array.of(0, 1)),
      intensity: harness.input('float32', Float32Array.of(1, 2)),
      nodeDistances: harness.input('float32', Float32Array.of(0, 4, 4, 0)),
      nodeCount: 2,
      edgeNodes: harness.input('uint32x2', Uint32Array.of(0, 1)),
      edgeLengths: harness.input('float32', Float32Array.of(4)),
      radii,
      correction: 'none',
      output: {
        k: harness.output('float32', 2),
        numerator: harness.output('float32', 2),
        normalization: harness.output('float32', 3),
        status
      }
    }),
    [
      read => {
        expect(read(status)).toEqual([0, 16]);
        harness.rewrite(radii, Float32Array.of(3, 4));
      },
      read => expect(read(status)).toEqual([0, 0])
    ]
  );
});

it('reports malformed distances outside accepted pairs and clears the flag on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const {correction, events, lengths, edges, bad, repaired, expected} of [
    {
      correction: 'ang',
      events: [0],
      lengths: [1],
      edges: [0, 1],
      bad: [0, NaN],
      repaired: [0, 1],
      expected: 0
    },
    {
      correction: 'none',
      events: [0, 1],
      lengths: [1, 1],
      edges: [0, 1, 1, 2],
      bad: [0, 1, NaN, 1, 0, 1],
      repaired: [0, 1, 2, 1, 0, 1],
      expected: 2
    }
  ] as const) {
    const harness = createStatusOracleHarness(device);
    const nodeDistances = harness.input('float32', Float32Array.from(bad));
    const status = harness.output('uint32', 1);
    const numerator = harness.output('float32', 1);
    await harness.run(
      new GPUNetworkInhomogeneousK({
        eventNodeIds: harness.input('uint32', Uint32Array.from(events)),
        intensity: harness.input('float32', new Float32Array(events.length).fill(1)),
        nodeCount: lengths.length + 1,
        nodeDistances,
        edgeNodes: harness.input('uint32x2', Uint32Array.from(edges)),
        edgeLengths: harness.input('float32', Float32Array.from(lengths)),
        radii: harness.input('float32', Float32Array.of(1)),
        correction,
        output: {
          k: harness.output('float32', 1),
          numerator,
          normalization: harness.output('float32', 3),
          status
        }
      }),
      [
        read => {
          expect(read(status), correction).toEqual([4]);
          expect(read(numerator), correction).toEqual([NaN]);
          harness.rewrite(nodeDistances, Float32Array.from(repaired));
        },
        read => {
          expect(read(status), correction).toEqual([0]);
          expect(read(numerator), correction).toEqual([expected]);
        }
      ]
    );
  }
});

it('preserves valid Ang results across radii when many short spokes require deduplication', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The forward sphere at 1000 contains only the hub, and the reverse sphere only node 0.
  // Each short spoke nominates a distinct leaf within tolerance. With 362 spokes the rescan
  // takes 362*363/2 = 65,703 probes, enough to expose the former cutoff on both radii.
  const leafCount = 362;
  const harness = createStatusOracleHarness(device);
  const edges = [0, 1];
  const lengths = [1000];
  const fromSource = [0, 1000];
  const fromHub = [1000, 0];
  for (let leaf = 0; leaf < leafCount; leaf++) {
    edges.push(1, leaf + 2);
    lengths.push(1 / 256);
    fromSource.push(1000 + 1 / 256);
    fromHub.push(1 / 256);
  }
  const numerator = harness.output('float32', 2);
  const status = harness.output('uint32', 2);
  await harness.run(
    new GPUNetworkInhomogeneousK({
      eventNodeIds: harness.input('uint32', Uint32Array.of(0, 1)),
      intensity: harness.input('float32', Float32Array.of(1, 1)),
      nodeCount: leafCount + 2,
      nodeDistances: harness.input('float32', Float32Array.from([...fromSource, ...fromHub])),
      edgeNodes: harness.input('uint32x2', Uint32Array.from(edges)),
      edgeLengths: harness.input('float32', Float32Array.from(lengths)),
      radii: harness.input('float32', Float32Array.of(999, 1000)),
      output: {
        k: harness.output('float32', 2),
        numerator,
        normalization: harness.output('float32', 3),
        status
      }
    }),
    [
      read => {
        expect(read(status)).toEqual([0, 0]);
        expect(read(numerator)).toEqual([0, 2]);
      }
    ]
  );
});

it('reports an uncorrected reciprocal product outside float32 before Ang division', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createStatusOracleHarness(device);
  const tinyIntensity = 2 ** -64;
  const intensity = harness.input('float32', Float32Array.of(tinyIntensity, tinyIntensity));
  const numerator = harness.output('float32', 1);
  const status = harness.output('uint32', 1);
  // Each event node has four locations at distance 1: the other event and its own three leaves.
  // The corrected numerator 2^127 fits, but the uncorrected product 2^128 does not.
  // Doubling both intensities makes the uncorrected product 2^126 and the numerator 2^125.
  await harness.run(
    new GPUNetworkInhomogeneousK({
      eventNodeIds: harness.input('uint32', Uint32Array.of(0, 1)),
      intensity,
      nodeCount: 8,
      nodeDistances: harness.input(
        'float32',
        Float32Array.of(0, 1, 1, 1, 1, 2, 2, 2, 1, 0, 2, 2, 2, 1, 1, 1)
      ),
      edgeNodes: harness.input(
        'uint32x2',
        Uint32Array.of(0, 1, 0, 2, 0, 3, 0, 4, 1, 5, 1, 6, 1, 7)
      ),
      edgeLengths: harness.input('float32', new Float32Array(7).fill(1)),
      radii: harness.input('float32', Float32Array.of(1)),
      output: {
        k: harness.output('float32', 1),
        numerator,
        normalization: harness.output('float32', 3),
        status
      }
    }),
    [
      read => {
        expect(read(status)).toEqual([32]);
        expect(read(numerator)).toEqual([NaN]);
        harness.rewrite(intensity, Float32Array.of(2 * tinyIntensity, 2 * tinyIntensity));
      },
      read => {
        expect(read(status)).toEqual([0]);
        expect(read(numerator)).toEqual([2 ** 125]);
      }
    ]
  );
});
