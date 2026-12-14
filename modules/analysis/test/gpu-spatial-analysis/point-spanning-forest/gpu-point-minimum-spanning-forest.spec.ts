// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUPointMinimumSpanningForestParameterValues,
  GPUPointMinimumSpanningForest,
  type GPUPointMinimumSpanningForestInput,
  type GPUPointMinimumSpanningForestSettings
} from '../../../src/gpu-spatial-analysis/point-spanning-forest/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  COLLINEAR_POINTS,
  createForestOutput,
  DUPLICATES_AND_CLUSTERS,
  MISSING_CHEAPER_CHORD,
  ROUNDED_LENGTH,
  ROUNDED_LENGTH_CUTOFF,
  ROUNDED_NEIGHBOR_BOUNDARY,
  ROUNDED_TRIANGLE,
  TINY_SPACING,
  TWO_ROUND_POINTS,
  UNSORTED_EDGES
} from './point-spanning-forest-fixtures';
import {
  getNearestEdges,
  type Point,
  runKruskal,
  verifyRadiusCut,
  type WeightedEdge
} from './point-spanning-forest-oracle';

const UNSIGNED_CANARY = 987654;
const FLOAT_CANARY = -987654;

type SceneInput =
  | {points: readonly Point[]; neighborCount: number; verify?: boolean}
  | {vertexCount: number; edges: readonly WeightedEdge[]};

type ForestReplay = {
  parameterValues?: Float32Array;
  points?: readonly Point[];
};

type ForestReadback = {
  ids: number[];
  endpoints: number[];
  weights: number[];
  persistencePairs: number[];
  clusterLabels: number[];
  status: Record<string, number>;
};

async function withForest(
  scene: SceneInput,
  capacity: number,
  maximumIterations: number | undefined,
  run: (
    submit: (
      settings?: GPUPointMinimumSpanningForestSettings,
      replay?: ForestReplay
    ) => Promise<ForestReadback>
  ) => Promise<void>
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'point-spanning-forest-test'});
  const buffers = new Map<GraphDataView, Buffer>();
  const view = <Format extends 'uint32' | 'uint32x2' | 'float32' | 'float32x2'>(
    format: Format,
    length: number,
    values?: Uint32Array | Float32Array
  ) => {
    const components = format.endsWith('x2') ? 2 : 1;
    const words = components * length;
    const buffer = createOutputBuffer(device, Math.max(length, 1) * components);
    const graphView = importGraphBuffer(graph, `buffer-${buffers.size}`, buffer, format, length);
    buffers.set(graphView, buffer);
    if (words) {
      buffer.write(
        values ??
          (format.startsWith('float')
            ? new Float32Array(words).fill(FLOAT_CANARY)
            : new Uint32Array(words).fill(UNSIGNED_CANARY))
      );
    }
    return graphView;
  };
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'forest-parameters',
    format: 'float32',
    length: 2
  });
  try {
    const verify = 'points' in scene && scene.verify === true;
    const vertexCount = 'points' in scene ? scene.points.length : scene.vertexCount;
    const input: GPUPointMinimumSpanningForestInput =
      'points' in scene
        ? {
            kind: 'points',
            positions: view('float32x2', vertexCount, Float32Array.from(scene.points.flat())),
            neighborCount: scene.neighborCount,
            ...(verify ? {verification: 'radius-cut'} : {})
          }
        : {
            kind: 'edges',
            vertexCount,
            endpoints: view(
              'uint32x2',
              scene.edges.length,
              Uint32Array.from(scene.edges.flatMap(([first, second]) => [first, second]))
            ),
            weights: view(
              'float32',
              scene.edges.length,
              Float32Array.from(scene.edges.map(([, , weight]) => weight))
            )
          };
    const output = createForestOutput(view, vertexCount, capacity, verify);
    graph.add(
      new GPUPointMinimumSpanningForest({
        input,
        output,
        maximumIterations,
        parameters: parameterBuffer.importToGraph(graph)
      })
    );
    const compiled = graph.compile();
    try {
      await run(async (settings, replay) => {
        if (replay?.points) {
          if (input.kind !== 'points' || replay.points.length !== vertexCount) {
            throw new Error('Replay must preserve the compiled point shape');
          }
          buffers.get(input.positions)!.write(Float32Array.from(replay.points.flat()));
        }
        parameterBuffer.write(
          replay?.parameterValues ?? getGPUPointMinimumSpanningForestParameterValues(settings)
        );
        submitGraph(device, compiled, undefined);
        const readWords = (port: GraphDataView, length: number) =>
          length ? readUint32(buffers.get(port)!, length) : Promise.resolve([]);
        const readFloats = (port: GraphDataView, length: number) =>
          length ? readFloat32(buffers.get(port)!, length) : Promise.resolve([]);
        const [ids, endpoints, weights, persistencePairs, clusterLabels, status] =
          await Promise.all([
            readWords(output.ids, capacity),
            readWords(output.endpoints, 2 * capacity),
            readFloats(output.weights, capacity),
            readFloats(output.persistencePairs, 2 * capacity),
            readWords(output.clusterLabels, vertexCount),
            Promise.all(
              Object.entries(output.status).map(
                async ([name, port]) => [name, (await readWords(port, 1))[0]] as const
              )
            )
          ]);
        return {
          ids,
          endpoints,
          weights,
          persistencePairs,
          clusterLabels,
          status: Object.fromEntries(status)
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    parameterBuffer.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
  }
}

/** Absolute distance tolerance for the float32 arithmetic in these fixed small scenes. */
const WEIGHT_TOLERANCE = 2e-6;

function expectKruskalParity(
  forest: ForestReadback,
  oracle: ReturnType<typeof runKruskal>,
  capacity: number
) {
  const count = Math.min(oracle.edges.length, capacity);
  const expectedEdges = oracle.edges.slice(0, count);
  expect(forest.status).toMatchObject({
    count,
    requiredCount: oracle.edges.length,
    componentCount: oracle.componentCount,
    overflow: Number(oracle.edges.length > capacity),
    candidateOverflow: 0
  });
  expect(forest.ids.slice(0, count)).toEqual(oracle.sourceRows.slice(0, count));
  expect(forest.clusterLabels).toEqual(oracle.clusterLabels);
  expect(forest.endpoints.slice(0, 2 * count)).toEqual(
    expectedEdges.flatMap(([first, second]) => [first, second])
  );
  for (let index = 0; index < count; index++) {
    const weight = expectedEdges[index][2];
    expect(Number.isFinite(forest.weights[index])).toBe(true);
    expect(Math.abs(forest.weights[index] - weight)).toBeLessThanOrEqual(WEIGHT_TOLERANCE);
    expect(forest.persistencePairs[2 * index]).toBe(0);
    expect(Number.isFinite(forest.persistencePairs[2 * index + 1])).toBe(true);
    expect(Math.abs(forest.persistencePairs[2 * index + 1] - weight)).toBeLessThanOrEqual(
      WEIGHT_TOLERANCE
    );
  }
}

it('takes the union of one-sided kNN links, keeps ties deterministic, and certifies the Euclidean MST', async () => {
  const candidates = getNearestEdges(COLLINEAR_POINTS, 1);
  await withForest(
    {points: COLLINEAR_POINTS, neighborCount: 1, verify: true},
    4,
    undefined,
    async submit => {
      const full = await submit({distanceThreshold: 1, verificationRadius: 1});
      expectKruskalParity(full, runKruskal(4, candidates, 1), 4);
      expect(full.status).toMatchObject({
        iterationCount: 1,
        converged: 1,
        iterationLimitReached: 0,
        invalidCount: 0,
        approximation: 0,
        complete: 1,
        cutPropertyVerified: 1,
        euclideanMinimumSpanningTreeVerified: 1
      });
      expect(full.ids[3]).toBe(UNSIGNED_CANARY);
      expect(full.weights[3]).toBe(FLOAT_CANARY);
      expect(full.endpoints.slice(6)).toEqual([UNSIGNED_CANARY, UNSIGNED_CANARY]);
      expect(full.persistencePairs.slice(6)).toEqual([FLOAT_CANARY, FLOAT_CANARY]);

      const narrow = await submit({distanceThreshold: 0.5, verificationRadius: 0.5});
      expectKruskalParity(narrow, runKruskal(4, candidates, 0.5), 4);
      expect(narrow.status).toMatchObject({
        cutPropertyVerified: 1,
        euclideanMinimumSpanningTreeVerified: 0,
        approximation: 1
      });
    }
  );
});

it('emits a real zero-weight edge and detects a missing bridge when the probe radius widens', async () => {
  const points = DUPLICATES_AND_CLUSTERS;
  await withForest({points, neighborCount: 1, verify: true}, 4, undefined, async submit => {
    for (const radius of [1, 4, 1]) {
      const oracle = runKruskal(points.length, getNearestEdges(points, 1), 0);
      const forest = await submit({distanceThreshold: 0, verificationRadius: radius});
      expectKruskalParity(forest, oracle, 4);
      expect(forest.weights[0]).toBe(0);
      expect(forest.persistencePairs.slice(0, 2)).toEqual([0, 0]);
      expect(forest.status).toMatchObject({
        cutPropertyVerified: Number(verifyRadiusCut(points, oracle.edges, radius)),
        euclideanMinimumSpanningTreeVerified: 0,
        approximation: 1,
        complete: 1
      });
    }
  });
});

it('refuses to certify a connected kNN tree with a heavier path than an omitted Euclidean edge', async () => {
  const points = MISSING_CHEAPER_CHORD;
  await withForest({points, neighborCount: 2, verify: true}, 6, undefined, async submit => {
    const oracle = runKruskal(points.length, getNearestEdges(points, 2), Infinity);
    const forest = await submit({verificationRadius: 12});
    expectKruskalParity(forest, oracle, 6);
    expect(forest.status).toMatchObject({
      componentCount: 1,
      complete: 1,
      approximation: 1,
      cutPropertyVerified: 0,
      euclideanMinimumSpanningTreeVerified: 0
    });
  });
});

it('sorts and clamps caller edge rows while labeling the complete incumbent across dropped output rows', async () => {
  await withForest({vertexCount: 4, edges: UNSORTED_EDGES}, 1, undefined, async submit => {
    const oracle = runKruskal(4, UNSORTED_EDGES, 1);
    const forest = await submit({distanceThreshold: 1});
    expectKruskalParity(forest, oracle, 1);
    expect(forest.ids).toEqual(oracle.sourceRows.slice(0, 1));
    expect(forest.status).toMatchObject({
      iterationCount: 2,
      converged: 1,
      iterationLimitReached: 0,
      approximation: 0,
      complete: 0
    });
  });
});

it('publishes the first-round forest on exhaustion and reaches the bridge with the full budget', async () => {
  const points = TWO_ROUND_POINTS;
  const candidates = getNearestEdges(points, 2);
  await withForest({points, neighborCount: 2}, 4, 1, async submit => {
    const partial = await submit();
    const incumbent = runKruskal(
      4,
      candidates.map(([first, second, weight]) => [
        first,
        second,
        weight === 1 ? weight : Infinity
      ]),
      Infinity
    );
    expectKruskalParity(partial, incumbent, 4);
    expect(partial.ids.slice(0, 2)).toEqual([0, 5]);
    expect(partial.endpoints.slice(0, 4)).toEqual([0, 1, 2, 3]);
    expect(partial.status).toMatchObject({
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1,
      complete: 0
    });
  });
  await withForest({points, neighborCount: 2}, 4, undefined, async submit => {
    const forest = await submit();
    expectKruskalParity(forest, runKruskal(4, candidates, Infinity), 4);
    expect(forest.status).toMatchObject({
      iterationCount: 2,
      converged: 1,
      iterationLimitReached: 0,
      complete: 1
    });
  });
});

it('keeps isolates with empty edge input and distinguishes zero budget from exhaustion', async () => {
  await withForest({vertexCount: 3, edges: []}, 0, 0, async submit => {
    const forest = await submit();
    expectKruskalParity(forest, runKruskal(3, [], Infinity), 0);
    expect(forest.status).toMatchObject({
      iterationCount: 0,
      converged: 1,
      iterationLimitReached: 0,
      complete: 1
    });
  });
  await withForest({vertexCount: 3, edges: [[0, 1, 1]]}, 0, 0, async submit => {
    const forest = await submit();
    expectKruskalParity(forest, runKruskal(3, [], Infinity), 0);
    expect(forest.status).toMatchObject({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1,
      complete: 0
    });
  });
});

it('counts malformed input rows without conflating zero edges or ignored self loops with invalidity', async () => {
  const edges: readonly WeightedEdge[] = [
    [0, 1, 0],
    [1, 1, 2],
    [0, 3, 4],
    [1, 2, -1],
    [1, 2, NaN]
  ];
  await withForest({vertexCount: 3, edges}, 3, undefined, async submit => {
    const forest = await submit();
    expectKruskalParity(forest, runKruskal(3, edges, Infinity), 3);
    expect(forest.status).toMatchObject({invalidCount: 3, converged: 1, complete: 0, overflow: 0});
  });
});

it('breaks equal-weight cycle ties by canonical endpoints', async () => {
  const points: readonly Point[] = [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1]
  ];
  await withForest({points, neighborCount: 2}, 3, undefined, async submit => {
    const forest = await submit({distanceThreshold: 1});
    const oracle = runKruskal(4, getNearestEdges(points, 2), 1);
    expectKruskalParity(forest, oracle, 3);
    expect(forest.endpoints).toEqual([0, 1, 0, 2, 1, 3]);
  });
});

it('withholds the Euclidean certificate when rounded lengths hide a strictly shorter chord', async () => {
  await withForest(
    {points: ROUNDED_TRIANGLE, neighborCount: 2, verify: true},
    2,
    undefined,
    async submit => {
      const forest = await submit({verificationRadius: 4097});
      expect(Math.hypot(4096, 1)).toBeGreaterThan(4096);
      expectKruskalParity(forest, runKruskal(3, getNearestEdges(ROUNDED_TRIANGLE, 2), Infinity), 2);
      expect(forest.endpoints).toEqual([1, 2, 0, 1]);
      expect(forest.weights).toEqual([1, 4096]);
      expect(forest.status).toMatchObject({
        complete: 1,
        cutPropertyVerified: 0,
        euclideanMinimumSpanningTreeVerified: 0,
        approximation: 1
      });
    }
  );
});

it('withholds completeness when a rounded k=1 search key omits the actual nearest neighbor', async () => {
  const points = ROUNDED_NEIGHBOR_BOUNDARY;
  await withForest({points, neighborCount: 1}, 2, undefined, async submit => {
    const forest = await submit();
    expect(getNearestEdges(points, 1)[0].slice(0, 2)).toEqual([0, 2]);
    expect(forest.endpoints).toEqual([1, 2, 0, 1]);
    expect(forest.status).toMatchObject({count: 2, converged: 1, complete: 0});
  });
});

it('publishes the rounded two-point length above the inclusive threshold', async () => {
  const points = ROUNDED_NEIGHBOR_BOUNDARY.slice(0, 2);
  await withForest({points, neighborCount: 1}, 1, undefined, async submit => {
    const forest = await submit({distanceThreshold: ROUNDED_LENGTH_CUTOFF});
    expect(forest.weights).toEqual([ROUNDED_LENGTH]);
    expect(forest.persistencePairs).toEqual([0, ROUNDED_LENGTH]);
    expect(forest.clusterLabels).toEqual([0, 1]);
  });
});

it('keeps a positive H0 death for points separated by 2^-80 at threshold zero', async () => {
  const points: readonly Point[] = [
    [0, 0],
    [TINY_SPACING, 0]
  ];
  await withForest({points, neighborCount: 1, verify: true}, 1, undefined, async submit => {
    const forest = await submit({distanceThreshold: 0, verificationRadius: TINY_SPACING});
    expectKruskalParity(forest, runKruskal(2, getNearestEdges(points, 1), 0), 1);
    expect(forest.weights).toEqual([TINY_SPACING]);
    expect(forest.persistencePairs).toEqual([0, TINY_SPACING]);
    expect(forest.clusterLabels).toEqual([0, 1]);
    expect(forest.status).toMatchObject({
      cutPropertyVerified: 1,
      euclideanMinimumSpanningTreeVerified: 1
    });
  });
});

it('selects tiny-scale nearest neighbors by separation instead of row order', async () => {
  const points: readonly Point[] = [
    [0, 0],
    [3 * TINY_SPACING, 0],
    [TINY_SPACING, 0],
    [4 * TINY_SPACING, 0]
  ];
  await withForest({points, neighborCount: 1, verify: true}, 2, undefined, async submit => {
    const forest = await submit({
      distanceThreshold: TINY_SPACING,
      verificationRadius: TINY_SPACING
    });
    expectKruskalParity(forest, runKruskal(4, getNearestEdges(points, 1), TINY_SPACING), 2);
    expect(forest.endpoints).toEqual([0, 2, 1, 3]);
    expect(forest.weights).toEqual([TINY_SPACING, TINY_SPACING]);
    expect(forest.status).toMatchObject({componentCount: 2, cutPropertyVerified: 1});
  });
});

it('publishes CSR source slots after neighbor-ID ordering instead of sorted edge ranks', async () => {
  const points: readonly Point[] = [
    [0, 0],
    [4, 0],
    [1, 0]
  ];
  await withForest({points, neighborCount: 2}, 2, undefined, async submit => {
    const forest = await submit();
    expectKruskalParity(forest, runKruskal(3, getNearestEdges(points, 2), Infinity), 2);
    expect(forest.ids).toEqual([1, 3]);
  });
});

it('refreshes labels, invalid counts and both certificates after invalid data and recovery', async () => {
  await withForest(
    {points: COLLINEAR_POINTS, neighborCount: 1, verify: true},
    3,
    undefined,
    async submit => {
      const settings = {distanceThreshold: 1, verificationRadius: 2};
      const original = await submit(settings);
      expect(original.clusterLabels).toEqual([0, 0, 0, 0]);
      expect(original.status).toMatchObject({
        complete: 1,
        invalidCount: 0,
        cutPropertyVerified: 1,
        euclideanMinimumSpanningTreeVerified: 1
      });

      const invalidThreshold = await submit(settings, {parameterValues: Float32Array.of(NaN, 2)});
      expect(invalidThreshold.clusterLabels).toEqual([
        0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff
      ]);
      expect(invalidThreshold.status).toMatchObject({complete: 0, invalidCount: 0});
      expect(await submit(settings)).toEqual(original);

      const invalidPoint = await submit(settings, {
        points: [
          [0, 0],
          [1, 0],
          [2 ** 62, 0],
          [3, 0]
        ]
      });
      expect(invalidPoint.clusterLabels).toEqual([0, 0, 2, 3]);
      expect(invalidPoint.status).toMatchObject({
        complete: 0,
        invalidCount: 1,
        cutPropertyVerified: 0,
        euclideanMinimumSpanningTreeVerified: 0
      });
      expect(await submit(settings, {points: COLLINEAR_POINTS})).toEqual(original);
    }
  );
});

it('withholds completeness and exact certificates when sparse kNN cannot share a safe scale', async () => {
  const points: readonly Point[] = [
    [0, 0],
    [2 ** -100, 0],
    [2 ** 60, 0]
  ];
  await withForest({points, neighborCount: 1, verify: true}, 2, undefined, async submit => {
    const forest = await submit({verificationRadius: 2 ** 61});
    expect(forest.status).toMatchObject({
      invalidCount: 0,
      complete: 0,
      cutPropertyVerified: 0,
      euclideanMinimumSpanningTreeVerified: 0
    });
  });
});
