// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUAreaAdjustedAccuracy} from '../../../src/dataframe-analysis/area-adjusted-accuracy/index';
import {GPUClassificationAgreement} from '../../../src/dataframe-analysis/classification-agreement/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeAreaAccuracyOracle,
  countSamplePairs,
  OLOFSSON_STRATA,
  UNEQUAL_AREA_STRATA
} from './area-adjusted-accuracy-oracle';

const GUARD = 773;
const GUARD_WORD_COUNT = 4;
const COMPLETE = {validity: 3, complete: 1, invalidCount: 0, inputIncomplete: 0, approximation: 1};
const NO_RESULT = {validity: 0, complete: 0, invalidCount: 1, inputIncomplete: 0, approximation: 0};

it.each([
  {name: 'Olofsson worked calculation', strata: OLOFSSON_STRATA, classOrder: [17, 4, 92, 11]},
  {name: 'enumerated unequal areas', strata: UNEQUAL_AREA_STRATA, classOrder: [17, 4]}
])('matches the independent CPU oracle for $name', async ({strata, classOrder}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, classOrder.length);
  const {graph, upload, output} = harness;
  try {
    const contributor = new GPUAreaAdjustedAccuracy({
      strata: strata.map(({observations}, stratumIndex) => ({
        classOrder,
        confusionMatrix: upload(
          stratumIndex % 2 === 0 ? 'float32' : 'uint32',
          countSamplePairs(classOrder.length, observations)
        ).view
      })),
      mappedAreas: upload(
        'float32',
        strata.map(stratum => stratum.area)
      ).view,
      output
    });
    graph.add(contributor);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(contributor.classOrder).toEqual(classOrder);
      await harness.checkValues(computeAreaAccuracyOracle(classOrder.length, strata));
      await harness.checkStatus(COMPLETE);
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it.each([
  {order: 'largest first', largestFirst: true},
  {order: 'smallest first', largestFirst: false}
])('retains sub-ULP stratum areas with $order', async ({largestFirst}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const classOrder = [17, 4];
  const harness = createHarness(device, classOrder.length);
  const {graph, upload, output} = harness;
  const largeArea = 65_536;
  const smallArea = 1 / 512;
  const smallStratumCount = 63;
  const totalArea = largeArea + smallStratumCount * smallArea;
  const accuracy = largeArea / totalArea; // 33554432 / 33554495
  // The error from dropping the small strata is about 1.88e-6 in proportions.
  const tolerance = 2e-7;
  try {
    const largeCounts = upload('uint32', [2, 0, 0, 0]);
    const smallCounts = upload('uint32', [0, 2, 0, 0]);
    const largeStratum = {area: largeArea, confusionMatrix: largeCounts.view};
    const smallStrata = Array.from({length: smallStratumCount}, () => ({
      area: smallArea,
      confusionMatrix: smallCounts.view
    }));
    const strata = largestFirst ? [largeStratum, ...smallStrata] : [...smallStrata, largeStratum];
    graph.add(
      new GPUAreaAdjustedAccuracy({
        strata: strata.map(({confusionMatrix}) => ({classOrder, confusionMatrix})),
        mappedAreas: upload(
          'float32',
          strata.map(stratum => stratum.area)
        ).view,
        output
      })
    );
    const compiled = graph.compile();
    try {
      const classProportions = [1, 0, 1, 1, 0, 0, 0, 0];
      const classAreas = [totalArea, 0, totalArea, totalArea, 0, 0, 0, 0];
      submitGraph(device, compiled);
      await harness.checkValues(
        {
          areaProportions: [accuracy, (smallStratumCount * smallArea) / totalArea, 0, 0],
          classProportions,
          classAreas,
          overallAccuracy: [accuracy, 0, accuracy, accuracy]
        },
        tolerance
      );
      await harness.checkStatus(COMPLETE);

      // Place all the area in one off-diagonal cell to exercise compensation of its numerator.
      largeCounts.write([0, 2, 0, 0]);
      submitGraph(device, compiled);
      await harness.checkValues(
        {
          areaProportions: [0, 1, 0, 0],
          classProportions,
          classAreas,
          overallAccuracy: [0, 0, 0, 0]
        },
        tolerance
      );
      await harness.checkStatus(COMPLETE);
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it('consumes agreement counts in the same graph and suppresses an incomplete replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const classOrder = [17, 4];
  const harness = createHarness(device, classOrder.length);
  const {graph, upload, floatOutput, statusOutput, output} = harness;
  try {
    const references = UNEQUAL_AREA_STRATA.map(stratum =>
      upload(
        'uint32',
        stratum.observations.map(([referenceClass]) => classOrder[referenceClass])
      )
    );
    const agreements = UNEQUAL_AREA_STRATA.map(({observations}, stratumIndex) => {
      const agreement = new GPUClassificationAgreement({
        id: `area-agreement-${stratumIndex}`,
        classOrder,
        columns: {
          referenceLabels: {values: references[stratumIndex].view},
          predictedLabels: {
            values: upload(
              'uint32',
              observations.map(([, mappedClass]) => classOrder[mappedClass])
            ).view
          }
        },
        output: {
          confusionMatrix: floatOutput('float32', 4).view,
          support: floatOutput('float32', 2).view,
          precision: floatOutput('float32', 2).view,
          recall: floatOutput('float32', 2).view,
          f1: floatOutput('float32', 2).view,
          intersectionOverUnion: floatOutput('float32', 2).view,
          validity: statusOutput(classOrder.length).view,
          overallAccuracy: floatOutput('float32', 1).view,
          kappa: floatOutput('float32', 1).view,
          status: {
            validCount: statusOutput().view,
            invalidCount: statusOutput().view,
            complete: statusOutput().view,
            code: statusOutput().view
          }
        }
      });
      graph.add(agreement);
      return agreement;
    });
    graph.add(
      new GPUAreaAdjustedAccuracy({
        strata: agreements.map(agreement => ({
          classOrder: agreement.classOrder,
          ...agreement.output
        })),
        mappedAreas: upload('float32', [75, 25]).view,
        output
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      await harness.checkValues(computeAreaAccuracyOracle(2, UNEQUAL_AREA_STRATA));
      await harness.checkStatus(COMPLETE);
      references[1].write([17, 17, 999]);
      submitGraph(device, compiled);
      await harness.checkNoResult();
      await harness.checkStatus({...NO_RESULT, inputIncomplete: 1});
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it('replays singleton, empty, invalid area, invalid count and incomplete-design cases', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Hoisted helpers below do not see the assertion narrowing.
  const testDevice: NonNullable<typeof device> = device;
  const classOrder = [17, 4];
  const harness = createHarness(device, classOrder.length);
  const {graph, upload, output} = harness;
  try {
    const areas = upload('float32', [75, 25]);
    const firstCounts = upload('float32', [1, 1, 0, 2]);
    const secondCounts = upload('uint32', [1, 1, 1, 0]);
    const complete = upload('uint32', [1]);
    const invalidCount = upload('uint32', [0]);
    const validCount = upload('uint32', [3]);
    graph.add(
      new GPUAreaAdjustedAccuracy({
        strata: [
          {classOrder, confusionMatrix: firstCounts.view},
          {
            classOrder,
            confusionMatrix: secondCounts.view,
            status: {
              complete: complete.view,
              invalidCount: invalidCount.view,
              validCount: validCount.view
            }
          }
        ],
        mappedAreas: areas.view,
        output
      })
    );
    const compiled = graph.compile();
    try {
      const completeExpected = computeAreaAccuracyOracle(2, UNEQUAL_AREA_STRATA);
      submitGraph(device, compiled);
      await harness.checkValues(completeExpected);
      await harness.checkStatus(COMPLETE);

      secondCounts.write([1, 0, 0, 0]);
      validCount.write([1]);
      submitGraph(device, compiled);
      await harness.checkValues(
        computeAreaAccuracyOracle(2, [UNEQUAL_AREA_STRATA[0], {area: 25, observations: [[0, 0]]}])
      );
      await harness.checkStatus({...COMPLETE, validity: 1, complete: 0, approximation: 0});

      secondCounts.write([0, 0, 0, 0]);
      validCount.write([0]);
      await checkInvalid();

      areas.write([75, -0]);
      submitGraph(device, compiled);
      await harness.checkValues(computeAreaAccuracyOracle(2, [UNEQUAL_AREA_STRATA[0]]));
      await harness.checkStatus(COMPLETE);

      firstCounts.write([0, 0, 0, 0]);
      areas.write([0, 0]);
      await checkInvalid({...NO_RESULT, invalidCount: 0});

      firstCounts.write([1, 1, 0, 2]);
      secondCounts.write([1, 1, 1, 0]);
      areas.write([75, 25]);
      // Integer cells alone do not prove the matrix represents unweighted counts.
      await checkInvalid();
      validCount.write([3]);

      complete.write([0]);
      await checkInvalid({...NO_RESULT, inputIncomplete: 1});
      complete.write([1]);
      invalidCount.write([7]);
      await checkInvalid({...NO_RESULT, inputIncomplete: 1});
      invalidCount.write([0]);

      for (const area of [NaN, Infinity, -1, 2 ** -17, 2 ** 65, 0]) {
        areas.write([75, area]);
        await checkInvalid();
      }
      areas.write([75, 25]);

      for (const count of [NaN, Infinity, -1, 0.5, 1.25, 2 ** -149]) {
        firstCounts.write([1, 1, count, 2]);
        await checkInvalid();
      }
      firstCounts.write([1, 1, 0, 2]);
      secondCounts.write([2 ** 24, 0, 1, 0]);
      validCount.write([2 ** 24]);
      await checkInvalid();
      secondCounts.write([0xffffffff, 0, 0, 0]);
      await checkInvalid();
      secondCounts.write([1, 1, 1, 0]);
      validCount.write([3]);

      areas.write([NaN, 25]);
      firstCounts.write([1, 1, 1.25, 2]);
      complete.write([0]);
      await checkInvalid({...NO_RESULT, invalidCount: 2, inputIncomplete: 1});

      areas.write([75, 25]);
      firstCounts.write([1, 1, 0, 2]);
      complete.write([1]);
      submitGraph(device, compiled);
      await harness.checkValues(completeExpected);
      await harness.checkStatus(COMPLETE);

      async function checkInvalid(expected = NO_RESULT) {
        submitGraph(testDevice, compiled);
        await harness.checkNoResult();
        await harness.checkStatus(expected);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it.each([
  2 ** 24,
  3 * 2 ** 22
])('preserves one disagreement in %i observations at the area limit', async sampleCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, 2);
  const {graph, upload, output} = harness;
  const mappedArea = 2 ** 64;
  try {
    graph.add(
      new GPUAreaAdjustedAccuracy({
        strata: [
          {
            classOrder: [17, 4],
            confusionMatrix: upload('float32', [sampleCount - 1, 0, 1, 0]).view
          }
        ],
        mappedAreas: upload('float32', [mappedArea]).view,
        output
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const classAreas = await harness.readGuardedFloat(harness.floatResults.classAreas.buffer);
      const accuracy = await harness.readGuardedFloat(harness.floatResults.overallAccuracy.buffer);
      // For one disagreement the exact standard error is 1 / sampleCount. At 3 * 2^22,
      // subtracting the rounded match fraction from one loses 25% of the complement.
      expect(classAreas[5] / (mappedArea / sampleCount)).toBeCloseTo(1, 5);
      expect(accuracy[1] * sampleCount).toBeCloseTo(1, 5);
      await harness.checkStatus(COMPLETE);
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

function createHarness(device: Device, classCount: number) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];

  function upload<Format extends 'float32' | 'float32x4' | 'uint32'>(
    format: Format,
    values: ArrayLike<number>
  ) {
    const wordCount = values.length;
    const scalarFormat = format === 'uint32' ? 'uint32' : 'float32';
    const guarded =
      scalarFormat === 'uint32'
        ? new Uint32Array(wordCount + 2 * GUARD_WORD_COUNT)
        : new Float32Array(wordCount + 2 * GUARD_WORD_COUNT);
    guarded.fill(GUARD);
    guarded.set(values, GUARD_WORD_COUNT);
    const buffer = device.createBuffer({
      data: guarded,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const imported = importGraphBuffer(
      graph,
      `area-test-buffer-${buffers.length}`,
      buffer,
      scalarFormat
    );
    const view = graph.createDataView(imported.buffer, {
      format,
      byteOffset: GUARD_WORD_COUNT * 4,
      length: wordCount / (format === 'float32x4' ? 4 : 1)
    });
    return {
      buffer,
      view,
      write(next: ArrayLike<number>) {
        expect(next.length).toBe(wordCount);
        guarded.set(next, GUARD_WORD_COUNT);
        buffer.write(guarded);
      }
    };
  }

  function floatOutput<Format extends 'float32' | 'float32x4'>(format: Format, count: number) {
    return upload(format, new Float32Array(count * (format === 'float32x4' ? 4 : 1)).fill(GUARD));
  }

  function statusOutput(count = 1) {
    return upload('uint32', new Uint32Array(count).fill(GUARD));
  }

  const floatResults = {
    areaProportions: floatOutput('float32', classCount ** 2),
    classProportions: floatOutput('float32x4', classCount),
    classAreas: floatOutput('float32x4', classCount),
    overallAccuracy: floatOutput('float32x4', 1)
  };
  const statusResults = {
    validity: statusOutput(),
    complete: statusOutput(),
    invalidCount: statusOutput(),
    inputIncomplete: statusOutput(),
    approximation: statusOutput()
  };
  const output = {
    areaProportions: floatResults.areaProportions.view,
    classProportions: floatResults.classProportions.view,
    classAreas: floatResults.classAreas.view,
    overallAccuracy: floatResults.overallAccuracy.view,
    validity: statusResults.validity.view,
    status: {
      complete: statusResults.complete.view,
      invalidCount: statusResults.invalidCount.view,
      inputIncomplete: statusResults.inputIncomplete.view,
      approximation: statusResults.approximation.view
    }
  };
  const resultNames = [
    'areaProportions',
    'classProportions',
    'classAreas',
    'overallAccuracy'
  ] as const;
  async function readGuardedFloat(buffer: Buffer) {
    return checkGuards(await readFloat32(buffer));
  }
  return {
    graph,
    upload,
    floatOutput,
    statusOutput,
    output,
    floatResults,
    readGuardedFloat,
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    },
    async checkValues(expected: ReturnType<typeof computeAreaAccuracyOracle>, tolerance = 4e-6) {
      for (const name of resultNames) {
        const values = await readGuardedFloat(floatResults[name].buffer);
        expect(values).toHaveLength(expected[name].length);
        expected[name].forEach((value, position) => {
          if (Number.isNaN(value)) {
            expect(values[position], `${name}[${position}]`).toBeNaN();
          } else {
            const absoluteTolerance = tolerance * Math.max(1, Math.abs(value));
            expect(Math.abs(values[position] - value), `${name}[${position}]`).toBeLessThan(
              absoluteTolerance
            );
          }
        });
      }
    },
    async checkNoResult() {
      for (const name of resultNames) {
        const values = await readGuardedFloat(floatResults[name].buffer);
        expect(values.every(Number.isNaN), name).toBe(true);
      }
    },
    async checkStatus(expected: typeof COMPLETE) {
      for (const name of [
        'validity',
        'complete',
        'invalidCount',
        'inputIncomplete',
        'approximation'
      ] as const) {
        expect(checkGuards(await readUint32(statusResults[name].buffer)), name).toEqual([
          expected[name]
        ]);
      }
    }
  };
}

function checkGuards(values: number[]): number[] {
  const guards = Array<number>(GUARD_WORD_COUNT).fill(GUARD);
  expect(values.slice(0, GUARD_WORD_COUNT)).toEqual(guards);
  expect(values.slice(-GUARD_WORD_COUNT)).toEqual(guards);
  return values.slice(GUARD_WORD_COUNT, -GUARD_WORD_COUNT);
}
