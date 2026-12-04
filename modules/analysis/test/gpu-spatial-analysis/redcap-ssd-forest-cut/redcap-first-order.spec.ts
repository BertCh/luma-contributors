// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPURedcapSSDRegions,
  type GPURedcapSSDRegionsProps
} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-regions/index';
import {createRedcapFirstOrderNodes} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-regions/redcap-first-order-nodes';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {WeightsRig} from '../spatial-weights/spatial-weights-harness';
import {makeContiguity} from '../stx08-redcap/redcap-ssd-oracle';
import {
  enumerateForestCuts,
  makeForestFixture,
  makePathEdges,
  TIE_EDGES
} from './redcap-ssd-forest-cut-oracle';

function makeOutputs(rig: WeightsRig, rows: number) {
  const labels = rig.output('uint32', rows);
  const objective = rig.output('float32', 1);
  const regionCount = rig.output('uint32', 1);
  const complete = rig.output('uint32', 1);
  const inputIncomplete = rig.output('uint32', 1);
  const invalidCount = rig.output('uint32', 1);
  const unresolvedCount = rig.output('uint32', 1);
  return {
    views: {
      labels: labels.view,
      objective: objective.view,
      regionCount: regionCount.view,
      status: {
        complete: complete.view,
        inputIncomplete: inputIncomplete.view,
        invalidCount: invalidCount.view,
        unresolvedCount: unresolvedCount.view
      }
    },
    async read() {
      const status = await Promise.all(
        [complete, inputIncomplete, invalidCount, unresolvedCount].map(({buffer}) =>
          readUint32(buffer, 1)
        )
      );
      return {
        labels: await readUint32(labels.buffer, rows),
        count: (await readUint32(regionCount.buffer, 1))[0],
        objective: (await readFloat32(objective.buffer, 1))[0],
        status: status.flat()
      };
    }
  };
}

it('matches reference labels and every status on the same tied CSR and on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const csr = makeContiguity(4, TIE_EDGES);
    const certificate = rig.input(Uint32Array.of(1), 'uint32', 1);
    const parameters = rig.input(Uint32Array.of(2, 1), 'uint32', 2);
    const values = rig.input(Float32Array.of(0, 0, 0, 0), 'float32', 4);
    const weights = {
      offsets: rig.input(Uint32Array.from(csr.offsets), 'uint32', 5),
      neighbors: rig.input(Uint32Array.from(csr.neighbors), 'uint32', 6),
      weights: rig.input(Float32Array.from(csr.weights), 'float32', 6),
      status: {complete: certificate}
    };
    const reference = makeOutputs(rig, 4);
    const scalable = makeOutputs(rig, 4);
    const props: GPURedcapSSDRegionsProps = {
      id: 'reference-tied-star',
      weights,
      values,
      parameters,
      standardize: false,
      constraint: 'first-order',
      linkage: 'single',
      output: reference.views
    };
    rig.graph.add(new GPURedcapSSDRegions(props));
    // Force the scalable kernels on the same four rows, below their production crossover.
    rig.graph.add({
      getCommandNodes: <Parameters>(graph: GPUCommandGraph<Parameters>) =>
        createRedcapFirstOrderNodes(
          graph,
          'scalable-tied-star',
          {...props, output: scalable.views},
          4
        )
    });
    const compiled = await rig.graph.compileAsync();
    try {
      const compare = async (
        labels: number[],
        count: number,
        status: number[],
        objective: number
      ) => {
        submitGraph(device, compiled, undefined);
        expect(await reference.read()).toEqual({labels, count, status, objective});
        expect(await scalable.read()).toEqual({labels, count, status, objective});
      };
      const missing = new Array(4).fill(0xffffffff);
      await compare([0, 1, 1, 1], 2, [1, 0, 0, 0], 0);
      rig.bufferOf(parameters).write(Uint32Array.of(2, 2));
      await compare(missing, 0, [0, 0, 0, 0], NaN);
      rig.bufferOf(parameters).write(Uint32Array.of(2, 1));
      rig.bufferOf(certificate).write(Uint32Array.of(0));
      await compare(missing, 0, [0, 1, 0, 0], NaN);
      rig.bufferOf(certificate).write(Uint32Array.of(1));
      rig.bufferOf(values).write(Float32Array.of(0, 0, NaN, 0));
      await compare(missing, 0, [0, 0, 1, 0], NaN);
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it('routes seventeen CSR rows through the tiled scorer and suppresses asymmetric replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  const edges = [...makePathEdges(0, 14), [15, 16] as const];
  const csr = makeContiguity(17, edges);
  const raw = Array.from({length: 17}, (_, row) => [
    row < 8 ? 0 : row < 15 ? 8 : row === 15 ? 20 : 22
  ]);
  const forest = makeForestFixture(17, edges);
  const oracle = enumerateForestCuts(raw, edges, forest.orderedEdges, 3, 2);
  try {
    const neighbors = rig.input(Uint32Array.from(csr.neighbors), 'uint32', csr.neighbors.length);
    const parameters = rig.input(Uint32Array.of(3, 2), 'uint32', 2);
    const attributes = rig.input(Float32Array.from(raw.flat()), 'float32', 17);
    const output = makeOutputs(rig, 17);
    rig.graph.add(
      new GPURedcapSSDRegions({
        weights: {
          offsets: rig.input(Uint32Array.from(csr.offsets), 'uint32', 18),
          neighbors,
          weights: rig.input(Float32Array.from(csr.weights), 'float32', csr.weights.length)
        },
        values: attributes,
        parameters,
        standardize: false,
        constraint: 'first-order',
        linkage: 'single',
        output: output.views
      })
    );
    const compiled = await rig.graph.compileAsync();
    try {
      submitGraph(device, compiled, undefined);
      const result = await output.read();
      expect(result).toEqual({
        labels: oracle?.labels,
        count: 3,
        objective: 2,
        status: [1, 0, 0, 0]
      });
      const changed = Uint32Array.from(csr.neighbors);
      // Row zero lists row two. Row two still lists only one and three.
      changed[0] = 2;
      rig.bufferOf(neighbors).write(changed);
      submitGraph(device, compiled, undefined);
      expect(await output.read()).toEqual({
        labels: new Array(17).fill(0xffffffff),
        count: 0,
        objective: NaN,
        status: [0, 1, 0, 0]
      });
      rig.bufferOf(neighbors).write(Uint32Array.from(csr.neighbors));
      rig.bufferOf(parameters).write(Uint32Array.of(4, 1));
      submitGraph(device, compiled, undefined);
      expect(await output.read()).toEqual({
        labels: new Array(17).fill(0xffffffff),
        count: 0,
        objective: NaN,
        status: [0, 0, 0, 0]
      });
      rig.bufferOf(parameters).write(Uint32Array.of(3, 2));
      const outOfRange = Float32Array.from(raw.flat());
      outOfRange[0] = 2 ** 61;
      rig.bufferOf(attributes).write(outOfRange);
      submitGraph(device, compiled, undefined);
      expect(await output.read()).toEqual({
        labels: new Array(17).fill(0xffffffff),
        count: 0,
        objective: NaN,
        status: [0, 0, 0, 1]
      });
      rig.bufferOf(attributes).write(Float32Array.from(raw.flat()));
      submitGraph(device, compiled, undefined);
      expect(await output.read()).toEqual(result);
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});
