// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
import {GPUSpatialCrossValidation} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation';
import {
  GPURasterEmbeddingHead,
  getGPURasterEmbeddingHeadLayout
} from '../../../src/raster-analysis/embedding-head/index';
import {
  GPURasterTrainingFold,
  GPURasterTrainingSamples,
  getGPURasterTrainingSamplesParameterValues,
  type GPURasterTrainingSamplesOutput
} from '../../../src/raster-analysis/training-samples/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  CLASS_COUNT,
  FOLD_COUNT,
  MISSING,
  TRAINING_GRID,
  TRAINING_PARAMETERS,
  cell,
  enumerateTrainingSamples,
  getFootprint,
  makeTrainingRaster
} from './training-samples-reference';

const CONSUMER_GRID = {...TRAINING_GRID, width: 3, height: 1};

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Oracle = ReturnType<typeof enumerateTrainingSamples>;

function makeInputs(fixture: Fixture, raster: ReturnType<typeof makeTrainingRaster>) {
  const labels = fixture.view('uint32', raster.labels, 8);
  const labelValidity = fixture.view('uint32', raster.labelValidity, 12);
  const blockIds = fixture.view('uint32', raster.blocks, 4);
  const firstFeatureValidity = fixture.view('uint32', raster.featureValidity, 28);
  const features = raster.features.map((band, index) =>
    fixture.view('float32', band, 16 + index * 4)
  );
  const parameters = fixture.view(
    'uint32',
    getGPURasterTrainingSamplesParameterValues(TRAINING_PARAMETERS),
    20
  );
  return {
    labels,
    labelValidity,
    firstFeatureValidity,
    features,
    parameters,
    bindings: {
      grid: TRAINING_GRID,
      classCount: CLASS_COUNT,
      foldCount: FOLD_COUNT,
      blockIds: blockIds.view,
      parameters: parameters.view,
      labelBand: {
        id: 'classes',
        format: 'uint32',
        storage: {kind: 'buffer', values: labels.view},
        validity: labelValidity.view
      } as const,
      featureBands: features.map(
        ({view}, index) =>
          ({
            id: `band-${index}`,
            format: 'float32',
            storage: {kind: 'buffer', values: view},
            validity: index === 0 ? firstFeatureValidity.view : undefined
          }) as const
      )
    }
  };
}

function makeOutput(fixture: Fixture, capacity: number, featureCount: number) {
  const words = (length: number, offset: number) =>
    fixture.view('uint32', new Uint32Array(length).fill(91), offset);
  const ids = words(capacity, 12);
  const labels = words(capacity, 16);
  const blockIds = words(capacity, 20);
  const foldIds = words(capacity, 24);
  const validity = words(capacity, 28);
  const groupCount = CLASS_COUNT * FOLD_COUNT;
  const packedCounts = words(groupCount + 1, 32);
  const countView = (length: number, wordOffset: number) => ({
    buffer: packedCounts.buffer,
    view: fixture.graph.createDataView(packedCounts.view.buffer, {
      format: 'uint32',
      length,
      byteOffset: packedCounts.view.byteOffset + 4 * wordOffset
    })
  });
  // Both bindings start in the same alignment window, but their kernels are separate.
  const classCounts = countView(groupCount, 0);
  const count = countView(1, groupCount);
  const requiredCount = words(1, 40);
  const overflow = words(1, 44);
  const complete = words(1, 48);
  const features = fixture.view('float32', new Float32Array(capacity * featureCount).fill(-91), 52);
  const output: GPURasterTrainingSamplesOutput = {
    ids: ids.view,
    labels: labels.view,
    blockIds: blockIds.view,
    foldIds: foldIds.view,
    validity: validity.view,
    classCounts: classCounts.view,
    features: features.view,
    status: {
      count: count.view,
      requiredCount: requiredCount.view,
      overflow: overflow.view,
      complete: complete.view
    }
  };
  const read = async ({buffer, view}: typeof ids) =>
    (await readIntegers(buffer, view.byteOffset)).slice(0, view.length);
  return {
    output,
    readFolds: () => read(foldIds),
    readValidity: () => read(validity),
    async readAndCompare(expected: Oracle) {
      const sourceRows = await read(ids);
      const folds = await read(foldIds);
      const sampleBlocks = await read(blockIds);
      const padding = new Array<number>(capacity - expected.rows.length).fill(MISSING);
      expect(sourceRows).toEqual([...expected.rows.map(row => row.source), ...padding]);
      expect(await read(labels)).toEqual([...expected.rows.map(row => row.label), ...padding]);
      expect(sampleBlocks).toEqual([...expected.rows.map(row => row.block), ...padding]);
      expect(folds).toEqual([...expected.rows.map(row => row.fold), ...padding]);
      expect(await read(validity)).toEqual([
        ...new Array<number>(expected.rows.length).fill(1),
        ...padding.map(() => 0)
      ]);
      expect(await read(classCounts)).toEqual(expected.classCounts);
      // Exact binary32 features, including padding. Array equality also rejects unexpected NaN.
      expect(await readFloats(features.buffer, features.view.byteOffset)).toEqual([
        ...expected.rows.flatMap(row => row.features),
        ...new Array<number>(padding.length * featureCount).fill(0)
      ]);
      expect(await read(count)).toEqual([expected.status.count]);
      expect(await read(requiredCount)).toEqual([expected.status.requiredCount]);
      expect(await read(overflow)).toEqual([expected.status.overflow]);
      expect(await read(complete)).toEqual([expected.status.complete]);
      return sourceRows.slice(0, expected.status.count).map((source, index) => ({
        source,
        block: sampleBlocks[index],
        fold: folds[index]
      }));
    }
  };
}

function expectGroupedIsolation(
  rows: readonly {source: number; block: number; fold: number}[],
  blocks: Uint32Array,
  blockFolds: Uint32Array,
  radius: number
) {
  const observedBlocks = new Map<number, number>();
  const observedFeatureCells = new Map<number, number>();
  for (const {source, block, fold} of rows) {
    expect(block).toBe(blocks[source]);
    expect(fold).toBe(blockFolds[block]);
    expect(observedBlocks.get(block) ?? fold).toBe(fold);
    observedBlocks.set(block, fold);
    const footprint = getFootprint(source, radius);
    expect(footprint).toBeDefined();
    for (const featureCell of footprint!) {
      expect(blocks[featureCell]).toBe(block);
      expect(observedFeatureCells.get(featureCell) ?? fold).toBe(fold);
      observedFeatureCells.set(featureCell, fold);
    }
  }
}

it('extracts quota-ranked patches, excludes feature halos, and resets every table column on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const raster = makeTrainingRaster();
    const inputs = makeInputs(fixture, raster);
    const folds = Uint32Array.of(0, 1, 1);
    const blockFolds = fixture.view('uint32', folds, 8);
    const capacity = 11;
    const table = makeOutput(fixture, capacity, 18);
    fixture.graph.add(
      new GPURasterTrainingSamples({
        ...inputs.bindings,
        patchRadius: 1,
        blockFolds: blockFolds.view,
        output: table.output
      })
    );

    const initial = enumerateTrainingSamples(raster, folds, 1, TRAINING_PARAMETERS, capacity);
    expect(initial.classCounts).toEqual([5, 2, 0, 4, 3, 0]);
    await fixture.run();
    const initialRows = await table.readAndCompare(initial);
    expect(initialRows.slice(0, 2).map(row => row.source)).toEqual([17, 57]);
    expectGroupedIsolation(initialRows, raster.blocks, folds, 1);
    await fixture.run();
    expect(await table.readAndCompare(initial)).toEqual(initialRows);

    // Changing labels in the held-out fold must leave fold zero's random sample unchanged.
    for (const [source, block] of raster.blocks.entries()) {
      if (folds[block] === 1) raster.labels[source] = MISSING;
    }
    inputs.labels.buffer.write(raster.labels, inputs.labels.view.byteOffset);
    await fixture.run();
    const oneFold = enumerateTrainingSamples(raster, folds, 1, TRAINING_PARAMETERS, capacity);
    expect(await table.readAndCompare(oneFold)).toEqual(initialRows.filter(row => row.fold === 0));
    expect(oneFold.status.count).toBe(4);

    const zeroQuota = {...TRAINING_PARAMETERS, samplesPerClass: 0};
    inputs.parameters.buffer.write(
      getGPURasterTrainingSamplesParameterValues(zeroQuota),
      inputs.parameters.view.byteOffset
    );
    await fixture.run();
    const empty = enumerateTrainingSamples(raster, folds, 1, zeroQuota, capacity);
    expect(empty.classCounts).toEqual([5, 2, 0, 0, 0, 0]);
    expect(await table.readAndCompare(empty)).toEqual([]);

    raster.labels.fill(MISSING);
    inputs.labels.buffer.write(raster.labels, inputs.labels.view.byteOffset);
    inputs.parameters.buffer.write(
      getGPURasterTrainingSamplesParameterValues(TRAINING_PARAMETERS),
      inputs.parameters.view.byteOffset
    );
    await fixture.run();
    const noLabels = enumerateTrainingSamples(raster, folds, 1, TRAINING_PARAMETERS, capacity);
    expect(noLabels.classCounts).toEqual([0, 0, 0, 0, 0, 0]);
    expect(await table.readAndCompare(noLabels)).toEqual([]);

    // Retain the same graph but change both the fold and counter keys, and repair feature halos.
    const replayRaster = makeTrainingRaster();
    replayRaster.features[0][cell(13, 6)] = -0;
    replayRaster.features[1][cell(9, 5)] = 2 ** -149;
    replayRaster.featureValidity[cell(6, 6)] = 3;
    const replayFolds = Uint32Array.of(MISSING, 0, 1);
    const replayParameters = {seed: 0x80000000, scenario: 0xffffffff, samplesPerClass: 3};
    inputs.labels.buffer.write(replayRaster.labels, inputs.labels.view.byteOffset);
    inputs.firstFeatureValidity.buffer.write(
      replayRaster.featureValidity,
      inputs.firstFeatureValidity.view.byteOffset
    );
    for (const [index, feature] of inputs.features.entries()) {
      feature.buffer.write(replayRaster.features[index], feature.view.byteOffset);
    }
    blockFolds.buffer.write(replayFolds, blockFolds.view.byteOffset);
    inputs.parameters.buffer.write(
      getGPURasterTrainingSamplesParameterValues(replayParameters),
      inputs.parameters.view.byteOffset
    );
    await fixture.run();
    const replay = enumerateTrainingSamples(
      replayRaster,
      replayFolds,
      1,
      replayParameters,
      capacity
    );
    expect(replay.classCounts).toEqual([4, 3, 0, 0, 4, 0]);
    expectGroupedIsolation(await table.readAndCompare(replay), replayRaster.blocks, replayFolds, 1);
  } finally {
    fixture.destroy();
  }
});

it('uses GPUSpatialCrossValidation block folds directly and clamps the cell table at capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const raster = makeTrainingRaster();
    const inputs = makeInputs(fixture, raster);
    const positionWords = fixture.view(
      'float32',
      Float32Array.of(105, 189.5, 115, 189.5, 124, 189.5)
    );
    const positions = fixture.graph.createDataView(positionWords.view.buffer, {
      format: 'float32x2',
      length: 3
    });
    const blockRows = fixture.view('uint32', Uint32Array.of(0, 1, 2));
    const blockFolds = fixture.view('uint32', new Uint32Array(3).fill(MISSING), 12);
    fixture.graph.add(
      new GPUSpatialCrossValidation({
        id: 'block-design',
        positions,
        blocks: blockRows.view,
        foldCount: FOLD_COUNT,
        seed: 17,
        output: {
          folds: blockFolds.view,
          training: fixture.view('uint32', new Uint32Array(6)).view,
          testing: fixture.view('uint32', new Uint32Array(6)).view,
          counts: fixture.view('uint32', new Uint32Array(6)).view,
          status: fixture.view('uint32', new Uint32Array(2)).view
        }
      })
    );

    const capacity = 5;
    const table = makeOutput(fixture, capacity, 2);
    fixture.graph.add(
      new GPURasterTrainingSamples({
        ...inputs.bindings,
        blockFolds: blockFolds.view,
        output: table.output
      })
    );
    await fixture.run();
    const folds = Uint32Array.from(
      await readIntegers(blockFolds.buffer, blockFolds.view.byteOffset)
    );
    expect([...folds].sort()).toEqual([0, 0, 1]);
    const expected = enumerateTrainingSamples(raster, folds, 0, TRAINING_PARAMETERS, capacity);
    expect(expected.status.requiredCount).toBeGreaterThan(capacity);
    expect(expected.status).toMatchObject({count: capacity, complete: 0, overflow: 1});
    const rows = await table.readAndCompare(expected);
    expectGroupedIsolation(rows, raster.blocks, folds, 0);
  } finally {
    fixture.destroy();
  }
});

function addTwoBlockCellTable(
  fixture: Fixture,
  blockFolds: GPURasterTrainingSamplesOutput['foldIds']
) {
  const table = makeOutput(fixture, 3, 2);
  fixture.graph.add(
    new GPURasterTrainingSamples({
      grid: CONSUMER_GRID,
      labelBand: {
        id: 'classes',
        format: 'uint32',
        storage: {kind: 'buffer', values: fixture.view('uint32', Uint32Array.of(0, 1, 0)).view}
      },
      featureBands: [Float32Array.of(1, 3, 9), Float32Array.of(2, 4, 8)].map((band, index) => ({
        id: `band-${index}`,
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: fixture.view('float32', band).view}
      })),
      blockIds: fixture.view('uint32', Uint32Array.of(0, 0, 1)).view,
      blockFolds,
      classCount: CLASS_COUNT,
      foldCount: FOLD_COUNT,
      parameters: fixture.view(
        'uint32',
        getGPURasterTrainingSamplesParameterValues(TRAINING_PARAMETERS)
      ).view,
      output: table.output
    })
  );
  return table;
}

it('projects a buffered design training mask even when the other block has a different fold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = fixture.graph.createDataView(
      fixture.view('float32', Float32Array.of(0, 0, 1, 0)).view.buffer,
      {format: 'float32x2', length: 2}
    );
    const blockFolds = fixture.view('uint32', Uint32Array.of(MISSING, MISSING), 8);
    const blockTraining = fixture.view('uint32', new Uint32Array(4).fill(91), 12);
    fixture.graph.add(
      new GPUSpatialCrossValidation({
        positions,
        blocks: fixture.view('uint32', Uint32Array.of(0, 1)).view,
        foldCount: 2,
        bufferDistance: 2,
        output: {
          folds: blockFolds.view,
          training: blockTraining.view,
          testing: fixture.view('uint32', new Uint32Array(4)).view,
          counts: fixture.view('uint32', new Uint32Array(6)).view,
          status: fixture.view('uint32', new Uint32Array(2)).view
        }
      })
    );
    const table = addTwoBlockCellTable(fixture, blockFolds.view);
    const validity = fixture.view('uint32', new Uint32Array(3).fill(91), 16);
    const labels = fixture.view('uint32', new Uint32Array(3).fill(91), 20);
    fixture.graph.add(
      new GPURasterTrainingFold({
        samples: table.output,
        blockTraining: blockTraining.view,
        foldCount: 2,
        heldOutFold: fixture.view('uint32', Uint32Array.of(0), 24).view,
        output: {validity: validity.view, labels: labels.view}
      })
    );
    await fixture.run();
    const folds = await readIntegers(blockFolds.buffer, blockFolds.view.byteOffset);
    expect([...folds].sort()).toEqual([0, 1]);
    expect(await table.readValidity()).toEqual([1, 1, 1]);
    const sampleFolds = await table.readFolds();
    expect(sampleFolds).toEqual(folds[0] === 0 ? [0, 0, 1] : [0, 1, 1]);
    expect(sampleFolds.filter(fold => fold !== 0).length).toBeGreaterThan(0);
    expect(await readIntegers(blockTraining.buffer, blockTraining.view.byteOffset)).toEqual([
      0, 0, 0, 0
    ]);
    expect(await readIntegers(validity.buffer, validity.view.byteOffset)).toEqual([0, 0, 0]);
    expect(await readIntegers(labels.buffer, labels.view.byteOffset)).toEqual([
      MISSING,
      MISSING,
      MISSING
    ]);
  } finally {
    fixture.destroy();
  }
});

it('writes feature-major forest codes and passes the same fold to a packed embedding head', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {output: samples} = addTwoBlockCellTable(
      fixture,
      fixture.view('uint32', Uint32Array.of(0, 1)).view
    );
    const validity = fixture.view('uint32', new Uint32Array(3), 8);
    const labels = fixture.view('uint32', new Uint32Array(3), 12);
    const featureBins = fixture.view('uint32', new Uint32Array(6), 16);
    const boundaries = fixture.view('float32', Float32Array.of(1, 2, 3, 4, 0, 1, 1.5, 4), 20);
    const heldOutFold = fixture.view('uint32', Uint32Array.of(1), 24);
    fixture.graph.add(
      new GPURasterTrainingFold({
        samples,
        blockTraining: fixture.view('uint32', Uint32Array.of(0, 1, 1, 0), 28).view,
        foldCount: 2,
        heldOutFold: heldOutFold.view,
        binning: {features: samples.features, boundaries: boundaries.view, binCount: 5},
        output: {validity: validity.view, labels: labels.view, featureBins: featureBins.view}
      })
    );

    const model = {kind: 'classification', dimensions: 2, classCount: 2} as const;
    const layout = getGPURasterEmbeddingHeadLayout(model);
    const weights = new Float32Array(layout.parameterCount);
    weights[layout.layers[0].weightOffset] = 1;
    weights[layout.layers[0].weightOffset + 3] = 0.5;
    const scalar = () => fixture.view('uint32', Uint32Array.of(91));
    const complete = scalar();
    const invalidCount = scalar();
    const history = fixture.view('float32', Float32Array.of(-91), 32);
    fixture.graph.add(
      new GPURasterEmbeddingHead({
        mode: 'fit',
        grid: CONSUMER_GRID,
        model,
        vectors: samples.features,
        validity: validity.view,
        pixelRows: fixture.view('uint32', Uint32Array.of(0, 1, 2)).view,
        targets: labels.view,
        initialWeights: fixture.view('float32', weights).view,
        adamParameters: fixture.view('float32', getGPUAdamStepParameterValues()).view,
        maximumIterations: 0,
        output: {
          weights: fixture.view('float32', new Float32Array(weights.length)).view,
          lossHistory: history.view,
          status: {
            complete: complete.view,
            invalidCount: invalidCount.view,
            iterationCount: scalar().view,
            converged: scalar().view,
            iterationLimitReached: scalar().view
          }
        }
      })
    );

    const readBins = () => readIntegers(featureBins.buffer, featureBins.view.byteOffset);
    await fixture.run();
    expect(await readIntegers(validity.buffer, validity.view.byteOffset)).toEqual([1, 1, 0]);
    expect(await readIntegers(labels.buffer, labels.view.byteOffset)).toEqual([0, 1, MISSING]);
    // Rows [1, 2], [3, 4], [9, 8] and different feature boundaries distinguish transposition,
    // per-feature boundary lookup, ties going to the higher bin and the excluded-row code.
    expect(await readBins()).toEqual([1, 3, 5, 3, 4, 5]);
    expect(await readIntegers(complete.buffer)).toEqual([1]);
    expect(await readIntegers(invalidCount.buffer)).toEqual([1]);
    // The retained rows have logits [1, 1] for class 0 and [3, 2] for class 1.
    const [initialLoss] = await readFloats(history.buffer, history.view.byteOffset);
    expect(initialLoss).toBeCloseTo((Math.log(2) + Math.log1p(Math.exp(1))) / 2, 5);

    boundaries.buffer.write(
      Float32Array.of(1, 2, 3, 4, 0, NaN, 1.5, 4),
      boundaries.view.byteOffset
    );
    await fixture.run();
    expect(await readBins()).toEqual([1, 3, 5, 5, 5, 5]);

    heldOutFold.buffer.write(Uint32Array.of(2), heldOutFold.view.byteOffset);
    await fixture.run();
    expect(await readBins()).toEqual([5, 5, 5, 5, 5, 5]);
    expect(await readIntegers(complete.buffer)).toEqual([0]);
    expect(await readIntegers(invalidCount.buffer)).toEqual([3]);
  } finally {
    fixture.destroy();
  }
});
