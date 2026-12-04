// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUForestInference} from '../../../src/dataframe-analysis/forest-inference/gpu-forest-inference';
import {
  GPUForestTraining,
  getGPUForestTrainingParameterValues
} from '../../../src/dataframe-analysis/forest-training/index';
import sklearnFixtures from '../../gpu-dataframe/forest-inference/sklearn-fixtures.json';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  MISSING,
  computeReferenceForest,
  getSeededReferenceRows,
  makeClassTieFixture,
  makeMulticlassFixture,
  makeSeededFixture,
  makeSmallGainFixture,
  makeZeroGainFixture,
  type ForestTrainingFixture
} from './forest-training-reference';

const GUARD = 12345;
const UNWRITTEN = 6789;
type Seed = readonly [number, number];
type Result = ReturnType<typeof computeReferenceForest>;
type GPUResult = Result & {rootDispatch?: number[]};
type Replay = {
  seed?: Seed;
  bootstrapRows?: Uint32Array;
  labels?: Uint32Array;
  binEdges?: Float32Array;
};

async function withForestGraph(
  fixture: ForestTrainingFixture,
  check: (run: (replay?: Replay) => Promise<GPUResult>) => Promise<void>,
  options: {
    seed?: Seed;
    observeRootDispatch?: boolean;
    packTreeAndParameters?: boolean;
    binEdges?: Float32Array;
  } = {}
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Hoisted helpers below do not see the assertion narrowing.
  const testDevice: NonNullable<typeof device> = device;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const {featureBins, labels, bootstrapRows, queryFeatures, ...shape} = fixture;
  const {seed, observeRootDispatch, packTreeAndParameters} = options;
  const nodeCount = shape.treeCount * (2 ** (shape.maximumDepth + 1) - 1);
  const queryRowCount = queryFeatures.length / shape.featureCount;

  function upload<Format extends 'uint32' | 'float32'>(
    values: Uint32Array | Float32Array,
    format: Format
  ) {
    const guarded =
      format === 'uint32'
        ? new Uint32Array(values.length + 2)
        : new Float32Array(values.length + 2);
    guarded.fill(GUARD);
    guarded.set(values, 1);
    const buffer = testDevice.createBuffer({
      data: guarded,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const imported = importGraphBuffer(graph, `forest-buffer-${buffers.length}`, buffer, format);
    const view = graph.createDataView(imported.buffer, {
      format,
      byteOffset: 4,
      length: values.length
    });
    return {buffer, view};
  }

  function destination<Format extends 'uint32' | 'float32'>(format: Format, length: number) {
    const values = format === 'uint32' ? new Uint32Array(length) : new Float32Array(length);
    return upload(values.fill(UNWRITTEN), format);
  }

  try {
    const trainingBins = upload(featureBins, 'uint32');
    const trainingLabels = upload(labels, 'uint32');
    const trainingEdges = options.binEdges && upload(options.binEdges, 'float32');
    const explicitRows = seed ? undefined : upload(bootstrapRows, 'uint32');
    const seedWords = seed
      ? upload(getGPUForestTrainingParameterValues(...seed), 'uint32')
      : undefined;
    const nodes = destination('uint32', nodeCount * 6);
    const treeWordCount = shape.treeCount * 4;
    const parameterCount = shape.outputCount + 1;
    const packedModel = packTreeAndParameters
      ? destination('uint32', treeWordCount + parameterCount)
      : undefined;
    const treeStorage = packedModel ?? destination('uint32', treeWordCount);
    const parameterStorage = packedModel ? undefined : destination('float32', parameterCount);
    const trees = packedModel
      ? graph.createDataView(packedModel.view.buffer, {
          format: 'uint32',
          byteOffset: packedModel.view.byteOffset,
          length: treeWordCount
        })
      : treeStorage.view;
    const parameters = packedModel
      ? graph.createDataView(packedModel.view.buffer, {
          format: 'float32',
          byteOffset: packedModel.view.byteOffset + treeWordCount * 4,
          length: parameterCount
        })
      : parameterStorage!.view;
    const leafValues = destination('float32', nodeCount * shape.outputCount);
    const complete = destination('uint32', 1);
    const invalidCount = destination('uint32', 1);
    const trainer = new GPUForestTraining({
      ...shape,
      featureBins: trainingBins.view,
      binEdges: trainingEdges?.view,
      labels: trainingLabels.view,
      bootstrapRows: explicitRows?.view,
      parameters: seedWords?.view,
      output: {
        nodes: nodes.view,
        trees,
        leafValues: leafValues.view,
        parameters,
        status: {complete: complete.view, invalidCount: invalidCount.view}
      }
    });
    let rootDispatchBuffer: Buffer | undefined;
    graph.add({
      getCommandNodes(currentGraph) {
        const trainingNodes = trainer.getCommandNodes(currentGraph);
        if (!observeRootDispatch) return trainingNodes;
        const route = trainingNodes.find(node => node.id === `${trainer.id}-route-draws-depth-0`);
        if (route?.type !== 'compute' || route.condition?.source !== 'gpu') {
          throw new Error('Expected a GPU-written root routing dispatch');
        }
        const gate = currentGraph.createDataView(route.condition.buffer, {
          format: 'uint32',
          length: route.condition.buffer.byteLength / Uint32Array.BYTES_PER_ELEMENT
        });
        const snapshot = destination('uint32', gate.length);
        rootDispatchBuffer = snapshot.buffer;
        // Capture the exact triples consumed by later indirect commands before the next level
        // can disarm them again. A zero x dimension launches zero workgroups.
        const snapshotNode = createWGSLKernelNode(currentGraph, {
          id: 'snapshot-root-dispatch',
          operation: 'ForestTrainingTest',
          invocationCount: gate.length,
          bindings: [
            getWGSLKernelBinding('rootGate', gate),
            getWGSLKernelBinding('snapshot', snapshot.view, 'read_write')
          ],
          body: 'snapshot[snapshotOffset + index] = rootGate[rootGateOffset + index];'
        });
        return trainingNodes.flatMap(node =>
          node.id === `${trainer.id}-advance-level-depth-0` ? [node, snapshotNode] : [node]
        );
      }
    });

    const features = upload(queryFeatures, 'float32');
    const predictions = destination('float32', queryRowCount);
    const scores = destination('float32', queryRowCount * shape.outputCount);
    const validity = destination('uint32', queryRowCount);
    const leafIndices = destination('uint32', queryRowCount * shape.treeCount);
    graph.add(
      new GPUForestInference({
        model: trainer.model,
        nodes: nodes.view,
        trees,
        leafValues: leafValues.view,
        parameters,
        rowCount: queryRowCount,
        features: features.view,
        output: {
          predictions: predictions.view,
          scores: scores.view,
          validity: validity.view,
          leafIndices: leafIndices.view
        }
      })
    );

    const compiled = graph.compile();
    try {
      await check(async replay => {
        if (replay?.seed) {
          seedWords!.buffer.write(getGPUForestTrainingParameterValues(...replay.seed), 4);
        }
        if (replay?.bootstrapRows) explicitRows!.buffer.write(replay.bootstrapRows, 4);
        if (replay?.labels) trainingLabels.buffer.write(replay.labels, 4);
        if (replay?.binEdges) trainingEdges!.buffer.write(replay.binEdges, 4);
        const encoding = submitGraph(device, compiled);
        if (observeRootDispatch) {
          const route = encoding.stats.nodes.find(
            node => node.id === `${trainer.id}-route-draws-depth-0`
          );
          expect(route?.condition?.outcome).toBe('gpu-resolved');
        }
        const treeWords = readUint32(treeStorage.buffer);
        const parameterWords = parameterStorage
          ? readFloat32(parameterStorage.buffer)
          : treeWords.then(words => {
              const sharedWords = Uint32Array.from(words.slice(treeWordCount + 1, -1));
              return [words[0], ...new Float32Array(sharedWords.buffer), words[words.length - 1]];
            });
        const arrays = await Promise.all([
          readUint32(nodes.buffer),
          treeWords,
          readFloat32(leafValues.buffer),
          parameterWords,
          readUint32(complete.buffer),
          readUint32(invalidCount.buffer),
          readFloat32(predictions.buffer),
          readFloat32(scores.buffer),
          readUint32(validity.buffer),
          readUint32(leafIndices.buffer)
        ]);
        for (const array of arrays) {
          expect(array[0]).toBe(GUARD);
          expect(array.at(-1)).toBe(GUARD);
        }
        const [
          packedNodes,
          packedTrees,
          probabilities,
          packedParameters,
          completion,
          invalid,
          predictedClasses,
          predictedScores,
          predictionValidity,
          predictedLeaves
        ] = arrays.map(array => array.slice(1, -1));
        let rootDispatch: number[] | undefined;
        if (rootDispatchBuffer) {
          const words = await readUint32(rootDispatchBuffer);
          expect(words[0]).toBe(GUARD);
          expect(words.at(-1)).toBe(GUARD);
          rootDispatch = words.slice(1, -1);
        }
        return {
          nodes: packedNodes,
          trees: packedTrees.slice(0, treeWordCount),
          leafValues: probabilities,
          parameters: packedParameters,
          complete: completion[0],
          invalidCount: invalid[0],
          predictions: predictedClasses,
          scores: predictedScores,
          validity: predictionValidity,
          leafIndices: predictedLeaves,
          rootDispatch
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectFloatArray(actual: number[], expected: number[]): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      // Inference accumulates float32 weighted probabilities. The oracle converts exact votes once.
      expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(2e-6);
    }
  }
}

function expectReference(actual: Result, expected: Result, outputCount: number): void {
  expect(actual.nodes).toEqual(expected.nodes);
  expect(actual.trees).toEqual(expected.trees);
  expect(actual.complete).toBe(expected.complete);
  expect(actual.invalidCount).toBe(expected.invalidCount);
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.leafIndices).toEqual(expected.leafIndices);
  expectFloatArray(actual.leafValues, expected.leafValues);
  expect(actual.parameters).toEqual(expected.parameters);
  expectFloatArray(actual.scores, expected.scores);
  expect(actual.predictions).toHaveLength(expected.predictions.length);
  for (const [row, prediction] of actual.predictions.entries()) {
    if (expected.validity[row] === 0) {
      expect(prediction).toBeNaN();
    } else {
      // The inference contract selects the first maximum of its published float32 scores.
      const scores = actual.scores.slice(row * outputCount, (row + 1) * outputCount);
      expect(prediction).toBe(scores.indexOf(Math.max(...scores)));
    }
  }
}

it('matches every packed split at the 2048-draw bound and infers from the same GPU buffers', async () => {
  // Replication leaves all true gains and ties unchanged but forces 64-bit cross-products.
  const fixture = makeMulticlassFixture(256);
  await withForestGraph(fixture, async run => {
    expectReference(await run(), computeReferenceForest(fixture), fixture.outputCount);
  });
});

it('uses the low word when a positive gain differs by only two', async () => {
  const fixture = makeSmallGainFixture();
  const expected = computeReferenceForest(fixture);
  // The cross-products are 8,568,979,450 and 8,568,979,452. Both have high word 1.
  expect(expected.nodes.slice(0, 6)).toEqual([0, 1, 2, 0, 2, MISSING]);
  await withForestGraph(fixture, async run => {
    expectReference(await run(), expected, fixture.outputCount);
  });
});

it('splits and publishes both edge classes of a 32-class histogram', async () => {
  const fixture: ForestTrainingFixture = {
    rowCount: 6,
    featureCount: 1,
    binCount: 2,
    outputCount: 32,
    treeCount: 1,
    maximumDepth: 1,
    bootstrapRowCount: 6,
    featureBins: Uint32Array.of(0, 0, 0, 1, 1, 1),
    labels: Uint32Array.of(0, 0, 31, 0, 31, 31),
    bootstrapRows: Uint32Array.of(0, 1, 2, 3, 4, 5),
    queryFeatures: Float32Array.of(0, 1)
  };
  await withForestGraph(fixture, async run => {
    const actual = await run();
    expectReference(actual, computeReferenceForest(fixture), fixture.outputCount);
    expect(actual.nodes.slice(0, 6)).toEqual([0, 1, 2, 0, 2, MISSING]);
    expectFloatArray(
      [actual.scores[0], actual.scores[31], actual.scores[32], actual.scores[63]],
      [2 / 3, 1 / 3, 1 / 3, 2 / 3]
    );
  });
});

it('gates a no-gain frontier, rejects bad draws and clears both on replay', async () => {
  const fixture = makeZeroGainFixture();
  // One routing triple, four for each nonterminal depth and three for the terminal depth.
  // Every dispatch on this fixture fits in one workgroup.
  const dispatch = (workgroupCount: number) =>
    Array.from({length: 16}, () => [workgroupCount, 1, 1]).flat();
  await withForestGraph(
    fixture,
    async run => {
      const noGain = await run();
      expectReference(noGain, computeReferenceForest(fixture), fixture.outputCount);
      expect(noGain.rootDispatch).toEqual(dispatch(0));
      const splitLabels = Uint32Array.of(0, 0, 1, 1);
      const split = await run({labels: splitLabels});
      expectReference(
        split,
        computeReferenceForest({...fixture, labels: splitLabels}),
        fixture.outputCount
      );
      expect(split.rootDispatch).toEqual(dispatch(1));

      const oneBadRow = Uint32Array.of(0, 1, 2, 99);
      const rejected = await run({bootstrapRows: oneBadRow});
      expect(rejected.invalidCount).toBe(1);
      expect(rejected.trees.slice(0, 2)).toEqual([0, 0]);
      expectReference(
        rejected,
        computeReferenceForest({...fixture, labels: splitLabels, bootstrapRows: oneBadRow}),
        fixture.outputCount
      );

      const labels = Uint32Array.of(MISSING, 0, 1, 1);
      const bootstrapRows = Uint32Array.of(0, 0, 2, 99);
      const invalid = await run({labels, bootstrapRows});
      expect(invalid.invalidCount).toBe(3);
      expectReference(
        invalid,
        computeReferenceForest({...fixture, labels, bootstrapRows}),
        fixture.outputCount
      );
      const allInvalidRows = Uint32Array.of(99, 99, 99, 99);
      expectReference(
        await run({bootstrapRows: allInvalidRows}),
        computeReferenceForest({...fixture, labels, bootstrapRows: allInvalidRows}),
        fixture.outputCount
      );
      const restored = await run({labels: fixture.labels, bootstrapRows: fixture.bootstrapRows});
      expectReference(restored, computeReferenceForest(fixture), fixture.outputCount);
      expect(restored.rootDispatch).toEqual(dispatch(0));
    },
    {observeRootDispatch: true, packTreeAndParameters: true}
  );
});

it('refits with replayed Philox seeds on a non-power-of-two population', async () => {
  const fixture = makeSeededFixture();
  const firstSeed = [9, 0] as const;
  const secondSeed = [0xffffffff, 41] as const;
  const firstFit = computeReferenceForest(fixture);
  const secondFit = computeReferenceForest({
    ...fixture,
    bootstrapRows: getSeededReferenceRows(fixture, secondSeed)
  });
  expect(secondFit.leafValues).not.toEqual(firstFit.leafValues);
  await withForestGraph(
    fixture,
    async run => {
      expectReference(await run(), firstFit, fixture.outputCount);
      expectReference(await run({seed: secondSeed}), secondFit, fixture.outputCount);
      expectReference(await run({seed: firstSeed}), firstFit, fixture.outputCount);
    },
    {seed: firstSeed}
  );
});

it('selects the first maximum of the published scores for a mathematical class tie', async () => {
  const fixture = makeClassTieFixture();
  const expected = computeReferenceForest(fixture);
  expect(expected.scores).toEqual([0.5, 0.5]);
  await withForestGraph(fixture, async run => {
    expectReference(await run(), expected, fixture.outputCount);
  });
});

it('writes a depth-zero forest and rejects a bad draw in its second tree', async () => {
  const fixture = {...makeMulticlassFixture(), maximumDepth: 0};
  await withForestGraph(fixture, async run => {
    const reference = computeReferenceForest(fixture);
    expectReference(await run(), reference, fixture.outputCount);

    const bootstrapRows = fixture.bootstrapRows.slice();
    bootstrapRows[fixture.bootstrapRowCount] = fixture.rowCount;
    const rejected = await run({bootstrapRows});
    expect(rejected.invalidCount).toBe(1);
    expect(rejected.trees.slice(0, 2)).toEqual([0, 1]);
    expect(rejected.trees.slice(4, 6)).toEqual([1, 1]);
    expectReference(
      rejected,
      computeReferenceForest({...fixture, bootstrapRows}),
      fixture.outputCount
    );

    expectReference(
      await run({bootstrapRows: fixture.bootstrapRows}),
      reference,
      fixture.outputCount
    );
  });
});

it('reproduces the fixed scikit-learn missing-versus-present classification fixture', async () => {
  const oracle = sklearnFixtures.cases.find(
    entry => entry.name === 'random-forest-classification-missing-only'
  );
  if (!oracle) throw new Error('Missing the committed scikit-learn classification fixture');
  // Same synthetic rows as export_sklearn_forest.py. sklearn's +Infinity cutoff and our last
  // bin cutoff partition the fixed bin domain identically, with the missing rows on the right.
  const fixture: ForestTrainingFixture = {
    rowCount: 6,
    featureCount: 1,
    binCount: 4,
    outputCount: 2,
    treeCount: 1,
    maximumDepth: 1,
    bootstrapRowCount: 6,
    featureBins: Uint32Array.of(0, 1, 2, 3, MISSING, MISSING),
    labels: Uint32Array.of(0, 0, 0, 0, 1, 1),
    bootstrapRows: Uint32Array.of(0, 1, 2, 3, 4, 5),
    queryFeatures: Float32Array.from(oracle.features.flat(), value => value ?? NaN)
  };
  await withForestGraph(fixture, async run => {
    const actual = await run();
    expectReference(actual, computeReferenceForest(fixture), fixture.outputCount);
    expect(actual.predictions).toEqual(oracle.predictions);
    expect(actual.leafIndices).toEqual(oracle.leafIndices.flat());
    expectFloatArray(actual.scores, oracle.scores.flat());
  });
});

it('feeds raw features to inference with lower-inclusive training bin edges', async () => {
  const boundary = -(2 ** -149);
  const fixture = {
    rowCount: 3,
    featureCount: 1,
    binCount: 2,
    outputCount: 2,
    treeCount: 1,
    maximumDepth: 1,
    bootstrapRowCount: 3,
    featureBins: Uint32Array.of(0, 1, 2),
    labels: Uint32Array.of(0, 1, 1),
    bootstrapRows: Uint32Array.of(0, 1, 2),
    queryFeatures: Float32Array.of(2 * boundary, boundary, 10, NaN)
  };
  await withForestGraph(
    fixture,
    async run => {
      const fit = await run();
      expect(fit.complete).toBe(1);
      expect(fit.validity).toEqual([1, 1, 1, 1]);
      expect(fit.predictions).toEqual([0, 1, 1, 1]);
      expect((await run({binEdges: Float32Array.of(NaN)})).complete).toBe(0);
      expect((await run({binEdges: Float32Array.of(boundary)})).predictions).toEqual([0, 1, 1, 1]);
    },
    {binEdges: Float32Array.of(boundary)}
  );
});
