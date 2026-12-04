// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPURedcapSSDForestCutParameterValues,
  GPURedcapSSDForestCut
} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-forest-cut/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {WeightsRig} from '../spatial-weights/spatial-weights-harness';
import {
  BRANCHED_EDGES,
  enumerateForestCuts,
  ISLAND_EDGES,
  makeForestFixture,
  makePathEdges,
  TIE_EDGES
} from './redcap-ssd-forest-cut-oracle';

type ForestCase = {
  name: string;
  values: number[][];
  edges: readonly (readonly [number, number])[];
  regions: number;
  minimumRegionSize: number;
  firstRoot?: number;
  expectedLabels?: number[];
  expectedObjective?: number;
  unresolvedCandidates?: number;
};

const cases: ForestCase[] = [
  {
    name: 'original-row attributes on the same nonidentity preorder',
    values: [[0], [9], [1], [0]],
    edges: TIE_EDGES,
    firstRoot: 3,
    regions: 2,
    minimumRegionSize: 1,
    expectedLabels: [0, 1, 0, 0]
  },
  {
    name: 'a split that removes an origin large enough to erase the retained variance',
    values: [[100000000], [1], [2]],
    edges: makePathEdges(0, 2),
    regions: 2,
    minimumRegionSize: 1,
    expectedLabels: [0, 1, 1],
    expectedObjective: 0.5
  },
  {
    name: 'an uncut path with variance inside merged tiles',
    values: Array.from({length: 64}, (_, row) => [row % 2 === 0 ? -1 : 1]),
    edges: makePathEdges(0, 63),
    regions: 1,
    minimumRegionSize: 1,
    expectedObjective: 64
  },
  {
    name: 'a better path cut whose residual is obscured by an unchanged high-SSD island',
    values: [[0], [0], [0], [2], [2], [0], [2 ** 29]],
    edges: [...makePathEdges(0, 4), [5, 6]],
    regions: 3,
    minimumRegionSize: 2,
    expectedLabels: [0, 0, 0, 3, 3, 5, 5],
    expectedObjective: 2 ** 57
  },
  {
    name: 'nonzero mean gaps whose squares would vanish',
    values: [[0], [2], [1], [1], [1 + 2 ** -20], [0], [2 ** 60]],
    edges: [...makePathEdges(0, 4), [5, 6]],
    regions: 3,
    minimumRegionSize: 2,
    expectedLabels: [0, 0, 0, 3, 3, 5, 5],
    unresolvedCandidates: 2
  },
  {
    name: 'a 69-row branch crossing full tiles and both fringes, with a two-row island',
    values: Array.from({length: 69}, (_, row) => {
      if (row >= 67) return row === 67 ? [1, -1] : [3, 1];
      return row >= 19 && row <= 64 ? [10, 20] : [0, 0];
    }),
    edges: BRANCHED_EDGES,
    regions: 3,
    minimumRegionSize: 2
  },
  {
    name: 'competing cuts from two original components',
    values: [[0], [1], [1], [100], [100], [120]],
    edges: [...makePathEdges(0, 2), ...makePathEdges(3, 5)],
    regions: 3,
    minimumRegionSize: 1
  },
  {
    name: 'a positive gain tie with original rows in reverse preorder',
    values: [[0], [-3], [3], [0]],
    edges: TIE_EDGES,
    firstRoot: 3,
    regions: 2,
    minimumRegionSize: 1
  },
  {
    name: 'zero gain remains an eligible cut',
    values: [[0], [0], [0], [0]],
    edges: TIE_EDGES,
    firstRoot: 3,
    regions: 2,
    minimumRegionSize: 1
  },
  {
    name: 'the floor on the remainder when the smallest row is the outlier',
    values: [[100], [2], [2], [1], [0], [0]],
    edges: makePathEdges(0, 5),
    regions: 2,
    minimumRegionSize: 2
  },
  {
    name: 'no eligible edge in a star even when the total size can meet both floors',
    values: [[0], [-3], [3], [0]],
    edges: TIE_EDGES,
    firstRoot: 3,
    regions: 2,
    minimumRegionSize: 2
  },
  {
    name: 'a singleton forest without a cut',
    values: [[3]],
    edges: [],
    regions: 1,
    minimumRegionSize: 1
  }
];

it.each(cases)('checks the exhaustive cut or numerical refusal for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  const {values, edges, regions, minimumRegionSize, firstRoot} = fixture;
  const rowCount = values.length;
  const forest = makeForestFixture(rowCount, edges, firstRoot);
  const oracle = enumerateForestCuts(
    values,
    edges,
    forest.orderedEdges,
    regions,
    minimumRegionSize
  );
  if (fixture.expectedLabels) expect(oracle?.labels).toEqual(fixture.expectedLabels);
  if (fixture.expectedObjective !== undefined) {
    expect(oracle?.objective).toBe(fixture.expectedObjective);
  }
  const available = fixture.unresolvedCandidates ? undefined : oracle;
  try {
    const labels = rig.output('uint32', rowCount);
    const objective = rig.output('float32', 1);
    const regionCount = rig.output('uint32', 1);
    const complete = rig.output('uint32', 1);
    const unresolvedCount = rig.output('uint32', 1);
    rig.graph.add(
      new GPURedcapSSDForestCut({
        forest: {
          rowOrder: rig.input(Uint32Array.from(forest.rowOrder), 'uint32', rowCount),
          parentPositions: rig.input(Uint32Array.from(forest.parentPositions), 'uint32', rowCount),
          subtreeEnds: rig.input(Uint32Array.from(forest.subtreeEnds), 'uint32', rowCount)
        },
        columnCount: values[0].length,
        values: rig.input(Float32Array.from(values.flat()), 'float32', rowCount * values[0].length),
        parameters: rig.input(
          getGPURedcapSSDForestCutParameterValues({regionCount: regions, minimumRegionSize}),
          'uint32',
          2
        ),
        output: {
          labels: labels.view,
          objective: objective.view,
          regionCount: regionCount.view,
          status: {complete: complete.view, unresolvedCount: unresolvedCount.view}
        }
      })
    );
    const compiled = await rig.graph.compileAsync();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readUint32(labels.buffer, rowCount)).toEqual(
        available?.labels ?? new Array(rowCount).fill(0xffffffff)
      );
      expect(await readUint32(regionCount.buffer, 1)).toEqual([available ? regions : 0]);
      expect(await readUint32(complete.buffer, 1)).toEqual([Number(Boolean(available))]);
      expect(await readUint32(unresolvedCount.buffer, 1)).toEqual([
        fixture.unresolvedCandidates ?? 0
      ]);
      const [actual] = await readFloat32(objective.buffer, 1);
      if (available) {
        expect(Number.isFinite(actual)).toBe(true);
        const expectedObjective = fixture.expectedObjective ?? available.objective;
        expect(Math.abs(actual - expectedObjective)).toBeLessThanOrEqual(
          2e-5 * Math.max(1, expectedObjective)
        );
      } else {
        expect(actual).toBeNaN();
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it('replays both request modes and clears output on loss, malformed topology, and bad attributes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  const base = makeForestFixture(6, ISLAND_EDGES);
  const withSingletons = makeForestFixture(6, ISLAND_EDGES.slice(0, -1));
  const validValues = [
    [0, 0],
    [0, 0],
    [8, 0],
    [8, 0],
    [100, 0],
    [102, 0]
  ];
  try {
    const forest = {
      rowOrder: rig.input(Uint32Array.from(base.rowOrder), 'uint32', 6),
      parentPositions: rig.input(Uint32Array.from(base.parentPositions), 'uint32', 6),
      subtreeEnds: rig.input(Uint32Array.from(base.subtreeEnds), 'uint32', 6),
      status: {
        complete: rig.input(Uint32Array.of(1), 'uint32', 1),
        overflow: rig.input(Uint32Array.of(0), 'uint32', 1),
        candidateOverflow: rig.input(Uint32Array.of(0), 'uint32', 1),
        inputIncomplete: rig.input(Uint32Array.of(0), 'uint32', 1)
      }
    };
    const parameters = rig.input(Uint32Array.of(3, 2), 'uint32', 2);
    const values = rig.input(Float32Array.from(validValues.flat()), 'float32', 12);
    const labels = rig.output('uint32', 6);
    const objective = rig.output('float32', 1);
    const regionCount = rig.output('uint32', 1);
    const complete = rig.output('uint32', 1);
    const inputIncomplete = rig.output('uint32', 1);
    const invalidCount = rig.output('uint32', 1);
    const unresolvedCount = rig.output('uint32', 1);
    rig.graph.add(
      new GPURedcapSSDForestCut({
        forest,
        columnCount: 2,
        values,
        parameters,
        output: {
          labels: labels.view,
          objective: objective.view,
          regionCount: regionCount.view,
          status: {
            complete: complete.view,
            inputIncomplete: inputIncomplete.view,
            invalidCount: invalidCount.view,
            unresolvedCount: unresolvedCount.view
          }
        }
      })
    );
    const compiled = await rig.graph.compileAsync();
    try {
      const inspect = async (
        expectedLabels: readonly number[] | undefined,
        count = 0,
        expectedObjective = NaN,
        incomplete = 0,
        invalid = 0,
        unresolved = 0
      ) => {
        submitGraph(device, compiled, undefined);
        expect(await readUint32(labels.buffer, 6)).toEqual(
          expectedLabels ?? new Array(6).fill(0xffffffff)
        );
        expect(await readUint32(regionCount.buffer, 1)).toEqual([count]);
        expect(await readUint32(complete.buffer, 1)).toEqual([Number(Boolean(expectedLabels))]);
        expect(await readUint32(inputIncomplete.buffer, 1)).toEqual([incomplete]);
        expect(await readUint32(invalidCount.buffer, 1)).toEqual([invalid]);
        expect(await readUint32(unresolvedCount.buffer, 1)).toEqual([unresolved]);
        const [actual] = await readFloat32(objective.buffer, 1);
        if (expectedLabels) {
          expect(Number.isFinite(actual)).toBe(true);
          expect(actual).toBeCloseTo(expectedObjective, 5);
        } else {
          expect(actual).toBeNaN();
        }
      };
      await inspect([0, 0, 2, 2, 4, 4], 3, 2);
      rig.bufferOf(parameters).write(Uint32Array.of(2, 2));
      await inspect([0, 0, 0, 0, 4, 4], 2, 66);
      rig.bufferOf(parameters).write(Uint32Array.of(4, 1));
      await inspect(undefined);
      rig.bufferOf(parameters).write(Uint32Array.of(3, 0));
      await inspect(undefined);
      rig.bufferOf(parameters).write(Uint32Array.of(3, 2));
      for (const [name, view] of Object.entries(forest.status)) {
        rig.bufferOf(view).write(Uint32Array.of(Number(name !== 'complete')));
        await inspect(undefined, 0, NaN, 1);
        rig.bufferOf(view).write(Uint32Array.of(Number(name === 'complete')));
      }

      rig.bufferOf(forest.rowOrder).write(Uint32Array.of(0, 1, 2, 3, 4, 4));
      await inspect(undefined, 0, NaN, 1);
      rig.bufferOf(forest.rowOrder).write(Uint32Array.of(0, 1, 2, 3, 4, 0xffffffff));
      await inspect(undefined, 0, NaN, 1);
      rig.bufferOf(forest.rowOrder).write(Uint32Array.from(base.rowOrder));
      rig.bufferOf(forest.subtreeEnds).write(Uint32Array.of(4, 2, 4, 4, 6, 6));
      await inspect(undefined, 0, NaN, 1);
      rig.bufferOf(forest.subtreeEnds).write(Uint32Array.from(base.subtreeEnds));
      rig.bufferOf(forest.parentPositions).write(Uint32Array.of(0, 0, 3, 2, 4, 4));
      await inspect(undefined, 0, NaN, 1);

      rig.bufferOf(forest.parentPositions).write(Uint32Array.from(withSingletons.parentPositions));
      rig.bufferOf(forest.subtreeEnds).write(Uint32Array.from(withSingletons.subtreeEnds));
      // Both the zero-cut and one-cut requests must reject an uncut singleton below the floor.
      await inspect(undefined);
      rig.bufferOf(parameters).write(Uint32Array.of(4, 2));
      await inspect(undefined);

      rig.bufferOf(forest.parentPositions).write(Uint32Array.from(base.parentPositions));
      rig.bufferOf(forest.subtreeEnds).write(Uint32Array.from(base.subtreeEnds));
      rig.bufferOf(parameters).write(Uint32Array.of(3, 2));
      const nonfinite = Float32Array.from(validValues.flat());
      nonfinite[0] = NaN;
      nonfinite[9] = Infinity;
      rig.bufferOf(values).write(nonfinite);
      await inspect(undefined, 0, NaN, 0, 2);
      const tiny = Float32Array.from(validValues.flat());
      tiny[11] = 2 ** -100;
      rig.bufferOf(values).write(tiny);
      await inspect(undefined, 0, NaN, 0, 0, 1);
      // A large column constant within each component must leave the varying column intact.
      rig
        .bufferOf(values)
        .write(
          Float32Array.from(
            validValues.flatMap(([value], row) => [value, row < 4 ? 2 ** 100 : -(2 ** 100)])
          )
        );
      await inspect([0, 0, 2, 2, 4, 4], 3, 2);
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});
