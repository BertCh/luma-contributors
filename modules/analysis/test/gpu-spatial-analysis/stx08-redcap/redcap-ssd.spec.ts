// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPURedcapSSDParameterValues,
  GPURedcapSSDRegions
} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-regions/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {WeightsRig} from '../spatial-weights/spatial-weights-harness';
import {
  COMPLETE_BRIDGE_EDGES,
  COMPLETE_BRIDGE_VALUES,
  FOUR_ROW_CYCLE,
  makeContiguity,
  PATH_WITH_ISLAND,
  referenceRedcapSSD,
  SIX_ROW_PATH,
  WARD_SELECTION_VALUES
} from './redcap-ssd-oracle';

function uploadContiguity(rig: WeightsRig, csr: ReturnType<typeof makeContiguity>) {
  return {
    offsets: rig.input(Uint32Array.from(csr.offsets), 'uint32', csr.offsets.length),
    neighbors: rig.input(Uint32Array.from(csr.neighbors), 'uint32', csr.neighbors.length),
    weights: rig.input(Float32Array.from(csr.weights), 'float32', csr.weights.length)
  };
}

it('matches the exact reference cuts of different contiguity-constrained trees', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // B–C is geometrically close but is deliberately missing from the original adjacency.
  const values = [
    [0, 0],
    [2, 0],
    [3.9, 0],
    [2.5, 2.65]
  ].map(row => row.map(Math.fround));
  const csr = makeContiguity(values.length, FOUR_ROW_CYCLE);
  const rig = new WeightsRig(device);
  try {
    const outputs = [];
    const weights = uploadContiguity(rig, csr);
    const valuesView = rig.input(Float32Array.from(values.flat()), 'float32', 8);
    const parameters = rig.input(
      getGPURedcapSSDParameterValues({regionCount: 2, minimumRegionSize: 2}),
      'uint32',
      2
    );
    for (const [constraint, linkage] of [
      ['full-order', 'single'],
      ['full-order', 'average'],
      ['full-order', 'complete'],
      ['full-order', 'ward'],
      ['first-order', 'average']
    ] as const) {
      const labels = rig.output('uint32', 4);
      const objective = rig.output('float32', 1);
      rig.graph.add(
        new GPURedcapSSDRegions({
          id: `redcap-${constraint}-${linkage}`,
          linkage,
          constraint,
          weights,
          values: valuesView,
          columnCount: 2,
          standardize: false,
          parameters,
          output: {labels: labels.view, objective: objective.view}
        })
      );
      outputs.push({constraint, linkage, labels, objective});
    }
    const compiled = await rig.graph.compileAsync();
    try {
      submitGraph(device, compiled, undefined);
      for (const {constraint, linkage, labels, objective} of outputs) {
        const oracle = referenceRedcapSSD(values, FOUR_ROW_CYCLE, linkage, constraint, 2, 2).best;
        expect(oracle, `${constraint}-${linkage}`).toBeDefined();
        expect(await readUint32(labels.buffer, 4)).toEqual(oracle?.labels);
        expect((await readFloat32(objective.buffer, 1))[0]).toBeCloseTo(oracle!.objective, 5);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it.each([
  {
    name: 'Ward on the cycle',
    linkage: 'ward',
    constraint: 'full-order',
    values: WARD_SELECTION_VALUES,
    edges: FOUR_ROW_CYCLE,
    labels: [0, 1, 0, 1],
    objective: (3.9 ** 2 + 3.1 ** 2) / 2
  },
  {
    name: 'complete linkage on the same cycle',
    linkage: 'complete',
    constraint: 'full-order',
    values: WARD_SELECTION_VALUES,
    edges: FOUR_ROW_CYCLE,
    labels: [0, 0, 2, 2],
    objective: (4 + 1.9 ** 2 + 3.1 ** 2) / 2
  },
  {
    name: 'first-order complete on the Guo bridge fixture',
    linkage: 'complete',
    constraint: 'first-order',
    values: COMPLETE_BRIDGE_VALUES,
    edges: COMPLETE_BRIDGE_EDGES,
    labels: [0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff],
    objective: NaN
  },
  {
    name: 'full-order complete on the same bridge fixture',
    linkage: 'complete',
    constraint: 'full-order',
    values: COMPLETE_BRIDGE_VALUES,
    edges: COMPLETE_BRIDGE_EDGES,
    labels: [0, 1, 1, 0],
    objective: 54.5
  },
  {
    name: 'a small island in a four-row input',
    linkage: 'single',
    constraint: 'first-order',
    values: [[0], [1], [9], [10]],
    edges: PATH_WITH_ISLAND,
    labels: [0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff],
    objective: NaN
  }
] as const)('publishes the hand-computed result for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const labels = rig.output('uint32', 4);
    const objective = rig.output('float32', 1);
    const complete = rig.output('uint32', 1);
    const columnCount = fixture.values[0].length;
    rig.run(
      new GPURedcapSSDRegions({
        linkage: fixture.linkage,
        constraint: fixture.constraint,
        weights: uploadContiguity(rig, makeContiguity(4, fixture.edges)),
        values: rig.input(Float32Array.from(fixture.values.flat()), 'float32', 4 * columnCount),
        columnCount,
        standardize: false,
        parameters: rig.input(Uint32Array.of(2, 2), 'uint32', 2),
        output: {labels: labels.view, objective: objective.view, status: {complete: complete.view}}
      })
    );
    expect(await readUint32(labels.buffer, 4)).toEqual(fixture.labels);
    const available = Number.isFinite(fixture.objective);
    expect(await readUint32(complete.buffer, 1)).toEqual([Number(available)]);
    const [actual] = await readFloat32(objective.buffer, 1);
    if (available) expect(actual).toBeCloseTo(fixture.objective, 5);
    else expect(actual).toBeNaN();
  } finally {
    rig.destroy();
  }
});

it('uses population standardization by default and preserves the requested raw metric', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const weights = uploadContiguity(rig, makeContiguity(2, [[0, 1]]));
    const values = rig.input(Float32Array.of(0, 4), 'float32', 2);
    const parameters = rig.input(Uint32Array.of(1, 1), 'uint32', 2);
    const standardized = rig.output('float32', 1);
    const raw = rig.output('float32', 1);
    rig.run(
      new GPURedcapSSDRegions({
        id: 'default-standardization',
        weights,
        values,
        parameters,
        output: {labels: rig.output('uint32', 2).view, objective: standardized.view}
      }),
      new GPURedcapSSDRegions({
        id: 'raw-metric',
        weights,
        values,
        parameters,
        standardize: false,
        output: {labels: rig.output('uint32', 2).view, objective: raw.view}
      })
    );
    expect((await readFloat32(standardized.buffer, 1))[0]).toBeCloseTo(2, 6);
    expect((await readFloat32(raw.buffer, 1))[0]).toBeCloseTo(8, 6);
  } finally {
    rig.destroy();
  }
});

it('withholds a raw cut when a huge constant column erases representable differences', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const values = rig.input(Float32Array.of(2 ** 100, 0, 2 ** 100, 1, 2 ** 100, 10), 'float32', 6);
    const labels = rig.output('uint32', 3);
    const objective = rig.output('float32', 1);
    const complete = rig.output('uint32', 1);
    const unresolvedCount = rig.output('uint32', 1);
    rig.graph.add(
      new GPURedcapSSDRegions({
        weights: uploadContiguity(rig, makeContiguity(3, PATH_WITH_ISLAND)),
        values,
        columnCount: 2,
        standardize: false,
        parameters: rig.input(Uint32Array.of(2, 1), 'uint32', 2),
        output: {
          labels: labels.view,
          objective: objective.view,
          status: {complete: complete.view, unresolvedCount: unresolvedCount.view}
        }
      })
    );
    const compiled = await rig.graph.compileAsync();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readUint32(labels.buffer, 3)).toEqual([0xffffffff, 0xffffffff, 0xffffffff]);
      expect(await readUint32(complete.buffer, 1)).toEqual([0]);
      expect(await readUint32(unresolvedCount.buffer, 1)).toEqual([3]);
      expect((await readFloat32(objective.buffer, 1))[0]).toBeNaN();

      rig.bufferOf(values).write(Float32Array.of(0, 0, 0, 1, 0, 10));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(labels.buffer, 3)).toEqual([0, 0, 2]);
      expect(await readUint32(complete.buffer, 1)).toEqual([1]);
      expect(await readUint32(unresolvedCount.buffer, 1)).toEqual([0]);
      expect((await readFloat32(objective.buffer, 1))[0]).toBeCloseTo(0.5, 6);
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it('publishes exact multiway SSD cuts and clears unavailable results across replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  const csr = makeContiguity(6, SIX_ROW_PATH);
  const disconnectedEdges = SIX_ROW_PATH.filter(([left]) => left !== 2);
  const disconnected = makeContiguity(6, disconnectedEdges);
  const values = [[0], [1], [2], [3], [4], [5]];
  try {
    const offsets = rig.input(Uint32Array.from(csr.offsets), 'uint32', csr.offsets.length);
    const neighbors = rig.input(Uint32Array.from(csr.neighbors), 'uint32', csr.neighbors.length);
    const certificate = rig.input(Uint32Array.of(1), 'uint32', 1);
    const parameters = rig.input(Uint32Array.of(3, 2), 'uint32', 2);
    const attributes = rig.input(Float32Array.from(values.flat()), 'float32', 6);
    const labels = rig.output('uint32', 6);
    const regionCount = rig.output('uint32', 1);
    const objective = rig.output('float32', 1);
    const complete = rig.output('uint32', 1);
    const inputIncomplete = rig.output('uint32', 1);
    const invalidCount = rig.output('uint32', 1);
    rig.graph.add(
      new GPURedcapSSDRegions({
        linkage: 'single',
        constraint: 'first-order',
        standardize: false,
        weights: {
          offsets,
          neighbors,
          weights: rig.input(Float32Array.from(csr.weights), 'float32', csr.weights.length),
          status: {complete: certificate}
        },
        values: attributes,
        parameters,
        output: {
          labels: labels.view,
          regionCount: regionCount.view,
          objective: objective.view,
          status: {
            complete: complete.view,
            inputIncomplete: inputIncomplete.view,
            invalidCount: invalidCount.view
          }
        }
      })
    );
    const compiled = await rig.graph.compileAsync();
    try {
      const inspect = async (
        regions: number,
        floor: number,
        certified: number,
        malformed: boolean,
        invalid: boolean,
        split = false
      ) => {
        rig.bufferOf(parameters).write(Uint32Array.of(regions, floor));
        rig.bufferOf(certificate).write(Uint32Array.of(certified));
        const topology = split ? disconnected : csr;
        rig
          .bufferOf(offsets)
          .write(Uint32Array.from(malformed ? [0, 1, 3, 5, 7, 9, 11] : topology.offsets));
        rig.bufferOf(neighbors).write(Uint32Array.from(topology.neighbors));
        rig.bufferOf(attributes).write(Float32Array.of(invalid ? NaN : 0, 1, 2, 3, 4, 5));
        submitGraph(device, compiled, undefined);
        const oracle =
          certified && !malformed && !invalid
            ? referenceRedcapSSD(
                values,
                split ? disconnectedEdges : SIX_ROW_PATH,
                'single',
                'first-order',
                regions,
                floor
              ).best
            : undefined;
        expect(await readUint32(labels.buffer, 6)).toEqual(
          oracle?.labels ?? new Array(6).fill(0xffffffff)
        );
        expect(await readUint32(regionCount.buffer, 1)).toEqual([oracle ? regions : 0]);
        expect(await readUint32(complete.buffer, 1)).toEqual([Number(Boolean(oracle))]);
        expect(await readUint32(inputIncomplete.buffer, 1)).toEqual([
          Number(!certified || malformed)
        ]);
        expect(await readUint32(invalidCount.buffer, 1)).toEqual([Number(invalid)]);
        const [actual] = await readFloat32(objective.buffer, 1);
        if (oracle) expect(actual).toBeCloseTo(oracle.objective, 6);
        else expect(actual).toBeNaN();
      };
      await inspect(3, 2, 1, false, false);
      await inspect(3, 3, 1, false, false);
      await inspect(3, 2, 0, false, false);
      await inspect(3, 2, 1, true, false);
      await inspect(3, 2, 1, false, true);
      await inspect(1, 1, 1, false, false, true);
      await inspect(2, 3, 1, false, false, true);
      await inspect(2, 2, 1, false, false);
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});
