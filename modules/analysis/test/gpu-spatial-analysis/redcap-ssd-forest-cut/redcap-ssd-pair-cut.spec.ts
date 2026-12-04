// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPURedcapSSDForestCutParameterValues,
  GPURedcapSSDForestCut,
  type GPURedcapSSDForestCutProps
} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-forest-cut/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {WeightsRig} from '../spatial-weights/spatial-weights-harness';
import {
  enumerateForestCuts,
  makeForestFixture,
  makePathEdges
} from './redcap-ssd-forest-cut-oracle';
import {enumerateForestPairCuts, FOREST_PAIR_CASES} from './redcap-ssd-pair-cut-oracle';

function uploadForest(rig: WeightsRig, forest: ReturnType<typeof makeForestFixture>) {
  const rowCount = forest.rowOrder.length;
  return {
    rowOrder: rig.input(Uint32Array.from(forest.rowOrder), 'uint32', rowCount),
    parentPositions: rig.input(Uint32Array.from(forest.parentPositions), 'uint32', rowCount),
    subtreeEnds: rig.input(Uint32Array.from(forest.subtreeEnds), 'uint32', rowCount)
  };
}

function addScorer(rig: WeightsRig, props: Omit<GPURedcapSSDForestCutProps, 'output'>) {
  const rowCount = props.forest.rowOrder.length;
  const labels = rig.output('uint32', rowCount);
  const objective = rig.output('float32', 1);
  const regionCount = rig.output('uint32', 1);
  const complete = rig.output('uint32', 1);
  const candidateOverflow = rig.output('uint32', 1);
  const inputIncomplete = rig.output('uint32', 1);
  const invalidCount = rig.output('uint32', 1);
  const unresolvedCount = rig.output('uint32', 1);
  rig.graph.add(
    new GPURedcapSSDForestCut({
      ...props,
      output: {
        labels: labels.view,
        objective: objective.view,
        regionCount: regionCount.view,
        status: {
          complete: complete.view,
          candidateOverflow: candidateOverflow.view,
          inputIncomplete: inputIncomplete.view,
          invalidCount: invalidCount.view,
          unresolvedCount: unresolvedCount.view
        }
      }
    })
  );
  return {
    objective: objective.buffer,
    async compare(
      expected: {labels: number[]; objective: number} | undefined,
      requested: number,
      overflow = 0,
      incomplete = 0,
      unresolved = 0
    ) {
      expect(await readUint32(labels.buffer, rowCount)).toEqual(
        expected?.labels ?? new Array(rowCount).fill(0xffffffff)
      );
      expect(await readUint32(regionCount.buffer, 1)).toEqual([expected ? requested : 0]);
      expect(await readUint32(complete.buffer, 1)).toEqual([Number(Boolean(expected))]);
      expect(await readUint32(candidateOverflow.buffer, 1)).toEqual([overflow]);
      expect(await readUint32(inputIncomplete.buffer, 1)).toEqual([incomplete]);
      expect(await readUint32(invalidCount.buffer, 1)).toEqual([0]);
      expect(await readUint32(unresolvedCount.buffer, 1)).toEqual([unresolved]);
      const [actual] = await readFloat32(objective.buffer, 1);
      if (expected) {
        expect(Number.isFinite(actual)).toBe(true);
        expect(Math.abs(actual - expected.objective)).toBeLessThanOrEqual(
          2e-5 * Math.max(1, expected.objective)
        );
      } else {
        expect(actual).toBeNaN();
      }
    }
  };
}

it.each(FOREST_PAIR_CASES)('matches the exhaustive two-cut oracle for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  const {
    values,
    edges,
    firstRoot,
    regionCount,
    minimumRegionSize,
    expectedUnresolvedCount = 0
  } = fixture;
  const forest = makeForestFixture(values.length, edges, firstRoot);
  const expected = enumerateForestPairCuts(values, edges, forest.orderedEdges, minimumRegionSize);
  const columnCount = values[0].length;
  try {
    const outputs = addScorer(rig, {
      forest: uploadForest(rig, forest),
      values: rig.input(Float32Array.from(values.flat()), 'float32', values.length * columnCount),
      columnCount,
      parameters: rig.input(
        getGPURedcapSSDForestCutParameterValues({regionCount, minimumRegionSize}),
        'uint32',
        2
      ),
      maximumPairCount: (edges.length * (edges.length - 1)) / 2
    });
    const compiled = await rig.graph.compileAsync();
    try {
      submitGraph(device, compiled, undefined);
      await outputs.compare(
        expectedUnresolvedCount ? undefined : expected,
        regionCount,
        0,
        0,
        expectedUnresolvedCount
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it('replays an exact-fit budget, overflow, invalid input and legacy zero- and one-cut requests', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  const values = [[0], [0], [10], [20], [20], [20], [99]];
  const connected = makeForestFixture(7, makePathEdges(0, 6));
  const separatedEdges = makePathEdges(0, 5);
  const separated = makeForestFixture(7, separatedEdges);
  try {
    const forest = uploadForest(rig, connected);
    const parameters = rig.input(Uint32Array.of(3, 1), 'uint32', 2);
    const attributes = rig.input(Float32Array.from(values.flat()), 'float32', 7);
    const budgeted = addScorer(rig, {forest, parameters, values: attributes, maximumPairCount: 10});
    const legacy = addScorer(rig, {
      id: 'legacy-forest-cut',
      forest,
      parameters,
      values: attributes
    });
    const compiled = await rig.graph.compileAsync();
    try {
      // Six edges need 15 pairs, even if the earlier-scored subset could produce a feasible cut.
      submitGraph(device, compiled, undefined);
      await budgeted.compare(undefined, 3, 1);
      rig.bufferOf(parameters).write(Uint32Array.of(3, 3));
      submitGraph(device, compiled, undefined);
      await budgeted.compare(undefined, 3);

      // Five edges need exactly ten pairs. The sixth occupied row in the path is followed by an island.
      rig.bufferOf(forest.parentPositions).write(Uint32Array.from(separated.parentPositions));
      rig.bufferOf(forest.subtreeEnds).write(Uint32Array.from(separated.subtreeEnds));
      rig.bufferOf(parameters).write(Uint32Array.of(4, 1));
      submitGraph(device, compiled, undefined);
      await budgeted.compare(
        enumerateForestPairCuts(values, separatedEdges, separated.orderedEdges, 1),
        4
      );
      await legacy.compare(undefined, 4, 1);

      rig.bufferOf(forest.parentPositions).write(Uint32Array.of(0, 0, 1, 2, 3, 4, 7));
      submitGraph(device, compiled, undefined);
      await budgeted.compare(undefined, 4, 0, 1);
      rig.bufferOf(forest.parentPositions).write(Uint32Array.from(separated.parentPositions));
      for (const count of [2, 3]) {
        rig.bufferOf(parameters).write(Uint32Array.of(count, 1));
        submitGraph(device, compiled, undefined);
        const expected = enumerateForestCuts(
          values,
          separatedEdges,
          separated.orderedEdges,
          count,
          1
        );
        await budgeted.compare(expected, count);
        await legacy.compare(expected, count);
        expect(await readUint32(budgeted.objective, 1)).toEqual(
          await readUint32(legacy.objective, 1)
        );
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it('replays forests with equal rows and edges but different per-component floor bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  const infeasible = makeForestFixture(12, [
    ...makePathEdges(0, 2),
    ...makePathEdges(3, 5),
    ...makePathEdges(6, 8),
    ...makePathEdges(9, 11)
  ]);
  const feasibleEdges = [
    ...makePathEdges(0, 1),
    ...makePathEdges(2, 3),
    ...makePathEdges(4, 5),
    ...makePathEdges(6, 11)
  ];
  const feasible = makeForestFixture(12, feasibleEdges);
  try {
    const forest = uploadForest(rig, infeasible);
    const parameters = rig.input(Uint32Array.of(6, 2), 'uint32', 2);
    const values = rig.input(new Float32Array(12), 'float32', 12);
    const output = addScorer(rig, {forest, parameters, values, maximumPairCount: 1});
    const compiled = await rig.graph.compileAsync();
    try {
      // Both frames have twelve rows and eight live edges. The four size-three
      // components allow at most four regions. The size-six path allows three on its own.
      for (const [layout, overflow] of [
        [infeasible, 0],
        [feasible, 1],
        [infeasible, 0]
      ] as const) {
        rig.bufferOf(forest.parentPositions).write(Uint32Array.from(layout.parentPositions));
        rig.bufferOf(forest.subtreeEnds).write(Uint32Array.from(layout.subtreeEnds));
        submitGraph(device, compiled, undefined);
        await output.compare(undefined, 6, overflow);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it('preserves independently pinned zero-cut and one-cut objective words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const forest = uploadForest(rig, makeForestFixture(4, makePathEdges(0, 3)));
    const parameters = rig.input(Uint32Array.of(1, 1), 'uint32', 2);
    const values = rig.input(Float32Array.of(0, 0, 2, 2), 'float32', 4);
    const output = addScorer(rig, {forest, parameters, values, maximumPairCount: 3});
    const compiled = await rig.graph.compileAsync();
    try {
      submitGraph(device, compiled, undefined);
      await output.compare({labels: [0, 0, 0, 0], objective: 4}, 1);
      expect(await readUint32(output.objective, 1)).toEqual([0x40800000]);
      rig.bufferOf(parameters).write(Uint32Array.of(2, 1));
      submitGraph(device, compiled, undefined);
      await output.compare({labels: [0, 0, 2, 2], objective: 0}, 2);
      expect(await readUint32(output.objective, 1)).toEqual([0x00000000]);
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});
