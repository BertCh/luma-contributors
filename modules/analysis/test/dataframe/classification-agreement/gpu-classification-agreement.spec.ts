// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand, GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUClassificationAgreement,
  GPU_CLASSIFICATION_AGREEMENT_STATUS,
  type GPUClassificationAgreementProps
} from '../../../src/dataframe-analysis/classification-agreement/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  ASYMMETRIC_AGREEMENT,
  computeAgreementOracle,
  WEIGHTED_AGREEMENT,
  type AgreementFixture
} from './classification-agreement-oracle';

const FLOAT_GUARD = -777;
const UNSIGNED_GUARD = 777;

it('preserves the declared class order and confusion orientation on unweighted label columns', async () => {
  await checkAgreement(ASYMMETRIC_AGREEMENT);
});

it('distinguishes an unweighted missing pair from an undeclared label', async () => {
  const fixture = {
    classOrder: [17, 4],
    reference: Uint32Array.of(17, 0xffffffff, 999),
    prediction: Uint32Array.of(4, 4, 4)
  };
  await checkAgreement(fixture, {
    expected: {
      ...computeAgreementOracle(fixture),
      confusionMatrix: [0, 1, 0, 0],
      status: {
        validCount: 1,
        invalidCount: 1,
        complete: 0,
        code: GPU_CLASSIFICATION_AGREEMENT_STATUS.success
      }
    }
  });
});

it('sums fractional weights within each pair bin', async () => {
  await checkAgreement(WEIGHTED_AGREEMENT);
});

it('keeps both evidence keys distinct in the radix route and publishes exact row counts', async () => {
  const rowCount = 519;
  const present = [17, 4];
  // 16 classes make the exclusion key 256 and the invalid key 257.
  const classOrder = [...present, ...Array.from({length: 14}, (_, index) => 100 + index)];
  const reference = Uint32Array.from({length: rowCount}, (_, row) => present[row % 2]);
  const prediction = Uint32Array.from({length: rowCount}, (_, row) => present[row % 3 ? 0 : 1]);
  const weights = Float32Array.from({length: rowCount}, (_, row) => ((row % 11) + 1) / 8);
  reference[512] = 0xffffffff;
  reference[513] = 999;
  await checkAgreement({classOrder, reference, prediction, weights});
});

it('reads co-registered raster validity and raw nodata before checking weights and class IDs', async () => {
  const highClass = 0x80000001;
  const rowCount = 16;
  const referenceMask = new Uint32Array(rowCount).fill(2);
  const predictionMask = new Uint32Array(rowCount).fill(3);
  const mask = new Uint32Array(rowCount).fill(4);
  referenceMask[8] = 0;
  predictionMask[13] = 0;
  mask[15] = 0;
  await checkAgreement(
    {
      classOrder: [highClass, -3, 4, 0, 92],
      reference: Uint32Array.of(
        highClass,
        4,
        4,
        0,
        99,
        4,
        4,
        0xffffffff,
        77,
        4,
        4,
        4,
        444,
        4,
        4,
        4
      ),
      prediction: Float32Array.of(-3, 4, -3, -0, 4, -999, NaN, 4, 4, 4, 4, 4, 4, 96, 4, 4),
      referenceNoData: 99,
      predictionNoData: -999,
      referenceMask,
      predictionMask,
      mask,
      weights: Float32Array.of(1.25, 2, 0.5, 3, 1, 1, 1, 1, 1, -1, NaN, 0, 1, 1, Infinity, 2)
    },
    {raster: true, replayWithEmptyMask: true}
  );
});

it.each([
  {
    name: 'signed labels and a class present on only one axis',
    fixture: {
      classOrder: [-0x80000000, -1, 0, 7],
      reference: Int32Array.of(-0x80000000, -1, -1, 0),
      prediction: Int32Array.of(-1, -1, 7, 0)
    }
  },
  {
    name: 'empty columns',
    fixture: {classOrder: [17, 4], reference: Uint32Array.of(), prediction: Uint32Array.of()}
  },
  {
    name: 'zero-weight pairs',
    fixture: {
      classOrder: [17, 4],
      reference: Uint32Array.of(17, 4),
      prediction: Uint32Array.of(4, 17),
      weights: Float32Array.of(0, -0)
    }
  },
  {
    name: 'degenerate kappa with perfect one-class agreement',
    fixture: {classOrder: [17], reference: Uint32Array.of(17), prediction: Uint32Array.of(17)}
  },
  {
    name: 'negative kappa for swapped identities',
    fixture: {
      classOrder: [17, 4],
      reference: Uint32Array.of(17, 4),
      prediction: Uint32Array.of(4, 17)
    }
  },
  {
    name: 'nonzero chance disagreement below one float32 unit in the dominant margin',
    fixture: {
      classOrder: [17, 4],
      reference: Uint32Array.of(17, 17, 4),
      prediction: Uint32Array.of(17, 4, 4),
      weights: Float32Array.of(2 ** 28, 1, 1)
    }
  },
  {
    name: 'asymmetric weights at the upper end of the supported range',
    fixture: {
      classOrder: [17, 4],
      reference: Uint32Array.of(17, 17, 4),
      prediction: Uint32Array.of(17, 4, 4),
      weights: Float32Array.of(2 ** 32, 2 ** 31, 2 ** 31)
    }
  }
])('handles $name', async ({fixture}) => {
  await checkAgreement(fixture);
});

it.each([
  2 ** -32,
  1,
  2 ** 32
])('preserves perfect two-class agreement at weight %s', async weight => {
  const fixture = {
    classOrder: [17, 4],
    reference: Uint32Array.of(17, 4),
    prediction: Uint32Array.of(17, 4),
    weights: Float32Array.of(weight, weight)
  };
  await checkAgreement(fixture, {
    expected: {
      ...computeAgreementOracle(fixture),
      overallAccuracy: [1],
      kappa: [1],
      status: {
        validCount: 2,
        invalidCount: 0,
        complete: 1,
        code: GPU_CLASSIFICATION_AGREEMENT_STATUS.success
      }
    }
  });
});

it.each([
  {name: 'two weights that would overflow a matrix cell', weight: 2 ** 127},
  {name: 'two weights whose chance terms could flush to zero', weight: 2 ** -126},
  {name: 'the float32 weight immediately below the lower bound', weight: 2 ** -32 - 2 ** -56},
  {name: 'the float32 weight immediately above the upper bound', weight: 2 ** 32 + 2 ** 9}
])('counts $name as invalid before accumulation', async ({weight}) => {
  const differentClasses = weight < 1;
  const fixture = {
    classOrder: [17, 4],
    reference: Uint32Array.of(17, differentClasses ? 4 : 17),
    prediction: Uint32Array.of(17, differentClasses ? 4 : 17),
    weights: Float32Array.of(weight, weight)
  };
  await checkAgreement(fixture, {
    expected: {
      ...computeAgreementOracle(fixture),
      confusionMatrix: [0, 0, 0, 0],
      status: {
        validCount: 0,
        invalidCount: 2,
        complete: 0,
        code: GPU_CLASSIFICATION_AGREEMENT_STATUS.empty
      }
    }
  });
});

async function checkAgreement(
  fixture: AgreementFixture,
  options: {
    raster?: boolean;
    replayWithEmptyMask?: boolean;
    expected?: ReturnType<typeof computeAgreementOracle>;
  } = {}
) {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];

  function upload<Format extends GPURasterScalarFormat>(
    format: Format,
    values: Uint32Array | Int32Array | Float32Array
  ) {
    const guarded =
      format === 'uint32'
        ? new Uint32Array(values.length + 2).fill(UNSIGNED_GUARD)
        : format === 'sint32'
          ? new Int32Array(values.length + 2).fill(FLOAT_GUARD)
          : new Float32Array(values.length + 2).fill(FLOAT_GUARD);
    guarded.set(values, 1);
    const buffer = device.createBuffer({
      data: guarded,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const imported = importGraphBuffer(graph, `agreement-buffer-${buffers.length}`, buffer, format);
    return {
      view: graph.createDataView(imported.buffer, {format, byteOffset: 4, length: values.length}),
      buffer
    };
  }

  function uploadLabels(values: AgreementFixture['reference']) {
    const format: GPURasterScalarFormat =
      values instanceof Uint32Array
        ? 'uint32'
        : values instanceof Int32Array
          ? 'sint32'
          : 'float32';
    return upload(format, values).view;
  }

  function floatOutput(length: number) {
    return upload('float32', new Float32Array(length).fill(FLOAT_GUARD));
  }

  function unsignedOutput(length: number) {
    return upload('uint32', new Uint32Array(length).fill(UNSIGNED_GUARD));
  }

  try {
    const {classOrder, reference, prediction, referenceMask, predictionMask, weights, mask} =
      fixture;
    const classCount = classOrder.length;
    const referenceValues = uploadLabels(reference);
    const predictionValues = uploadLabels(prediction);
    const referenceValidity = referenceMask && upload('uint32', referenceMask).view;
    const predictionValidity = predictionMask && upload('uint32', predictionMask).view;
    const rowMask = mask && upload('uint32', mask);
    const floatOutputs = {
      confusionMatrix: floatOutput(classCount ** 2),
      support: floatOutput(classCount),
      precision: floatOutput(classCount),
      recall: floatOutput(classCount),
      f1: floatOutput(classCount),
      intersectionOverUnion: floatOutput(classCount),
      overallAccuracy: floatOutput(1),
      kappa: floatOutput(1)
    };
    const validity = unsignedOutput(classCount);
    const statusOutputs = {
      validCount: unsignedOutput(1),
      invalidCount: unsignedOutput(1),
      complete: unsignedOutput(1),
      code: unsignedOutput(1)
    };
    const outputs = {
      confusionMatrix: floatOutputs.confusionMatrix.view,
      support: floatOutputs.support.view,
      precision: floatOutputs.precision.view,
      recall: floatOutputs.recall.view,
      f1: floatOutputs.f1.view,
      intersectionOverUnion: floatOutputs.intersectionOverUnion.view,
      overallAccuracy: floatOutputs.overallAccuracy.view,
      kappa: floatOutputs.kappa.view,
      validity: validity.view,
      status: {
        validCount: statusOutputs.validCount.view,
        invalidCount: statusOutputs.invalidCount.view,
        complete: statusOutputs.complete.view,
        code: statusOutputs.code.view
      }
    };
    const inputs: Pick<GPUClassificationAgreementProps, 'columns' | 'rasterPair'> = options.raster
      ? {
          rasterPair: {
            grid: {
              width: 4,
              height: 4,
              affine: [30, 3, 500, 4, -25, 1000],
              pixelInterpretation: 'area'
            },
            referenceBand: {
              id: 'reference',
              format: referenceValues.format,
              storage: {kind: 'buffer', values: referenceValues},
              validity: referenceValidity,
              noDataValue: fixture.referenceNoData
            } as GPURasterBand,
            predictedBand: {
              id: 'prediction',
              format: predictionValues.format,
              storage: {kind: 'buffer', values: predictionValues},
              validity: predictionValidity,
              noDataValue: fixture.predictionNoData
            } as GPURasterBand
          }
        }
      : {
          columns: {
            referenceLabels: {values: referenceValues, mask: referenceValidity},
            predictedLabels: {values: predictionValues, mask: predictionValidity}
          }
        };
    const props = {
      ...inputs,
      classOrder,
      mask: rowMask?.view,
      weights: weights && upload('float32', weights).view,
      output: outputs
    } as GPUClassificationAgreementProps;
    const contributor = new GPUClassificationAgreement(props);
    expect(contributor.classOrder).toEqual(classOrder);
    graph.add(contributor);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      await compare(options.expected ?? computeAgreementOracle(fixture));
      if (options.replayWithEmptyMask && rowMask) {
        const guardedMask = new Uint32Array(reference.length + 2);
        guardedMask[0] = UNSIGNED_GUARD;
        guardedMask[guardedMask.length - 1] = UNSIGNED_GUARD;
        rowMask.buffer.write(guardedMask);
        submitGraph(device, compiled);
        await compare(
          computeAgreementOracle({...fixture, mask: new Uint32Array(reference.length)})
        );
      }
    } finally {
      compiled.destroy();
    }

    async function compare(expected: ReturnType<typeof computeAgreementOracle>) {
      for (const name of [
        'confusionMatrix',
        'support',
        'precision',
        'recall',
        'f1',
        'intersectionOverUnion',
        'overallAccuracy',
        'kappa'
      ] as const) {
        const values = await readFloat32(floatOutputs[name].buffer);
        expect(values[0], name).toBe(FLOAT_GUARD);
        expect(values.at(-1), name).toBe(FLOAT_GUARD);
        expected[name].forEach((value, index) => {
          const actual = values[index + 1];
          const tolerance =
            name === 'confusionMatrix' || name === 'support' ? 2e-6 * Math.abs(value) : 2e-6;
          expect(Number.isFinite(actual), `${name}[${index}]`).toBe(true);
          expect(Math.abs(actual - value), `${name}[${index}]`).toBeLessThanOrEqual(tolerance);
        });
      }
      expect(await readUint32(validity.buffer)).toEqual([
        UNSIGNED_GUARD,
        ...expected.validity,
        UNSIGNED_GUARD
      ]);
      for (const name of ['validCount', 'invalidCount', 'complete', 'code'] as const) {
        expect(await readUint32(statusOutputs[name].buffer), name).toEqual([
          UNSIGNED_GUARD,
          expected.status[name],
          UNSIGNED_GUARD
        ]);
      }
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}
