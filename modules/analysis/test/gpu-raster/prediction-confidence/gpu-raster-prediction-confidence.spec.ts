// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Buffer, type Device, Texture} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterPredictionConfidence} from '../../../src/raster-analysis/prediction-confidence/gpu-raster-prediction-confidence';
import {getGPURasterPredictionConfidenceParameterValues} from '../../../src/raster-analysis/prediction-confidence/prediction-confidence-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  type ConfidenceReferenceCell,
  referenceCalibration,
  referenceConfidence,
  referenceNegativeLogLikelihood
} from './prediction-confidence-reference';
import {makeConfidenceOutput} from './prediction-confidence-test-outputs';

const MISSING_CLASS = 0xffffffff;
const INTEGER_GUARD = 0xa5a5a5a5;
const FLOAT_GUARD = -12345;
/** Float32 softmax, entropy and deterministic tree reductions vs float64 formulas. */
const SURFACE_TOLERANCE = 3e-6;
type RgbaChannel = 0 | 1 | 2 | 3;
type PredictionCell = readonly (readonly number[])[];

function compareNumbers(
  actual: number[],
  expected: number[],
  name: string,
  tolerance = SURFACE_TOLERANCE
): void {
  expect(actual, name).toHaveLength(expected.length);
  for (let index = 0; index < expected.length; index++) {
    const label = `${name}[${index}]`;
    if (Number.isNaN(expected[index])) {
      expect(actual[index], label).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), label).toBe(true);
      expect(Math.abs(actual[index] - expected[index]), label).toBeLessThanOrEqual(tolerance);
    }
  }
}

function makeScene(
  device: Device,
  options: ({cells: readonly PredictionCell[]} | {uniformCell: PredictionCell}) & {
    width: number;
    height: number;
    inputKind: 'probability' | 'logit';
    membershipValidity?: {member: number; classIndex: number; values: Uint32Array};
    inputNoData?: number;
    ensemble?: boolean;
    rgbaPrediction?: {member: number; classIndex: number; channel: RgbaChannel};
    calibration?: {
      labels: readonly number[];
      binCount: number;
      validity?: Uint32Array;
      maximumIterations?: number;
      rgbaChannel?: RgbaChannel;
    };
  }
) {
  const {width, height, inputKind, calibration, membershipValidity} = options;
  const cellCount = width * height;
  const roundCell = (cell: PredictionCell) => cell.map(member => member.map(Math.fround));
  const cells =
    'cells' in options
      ? options.cells.map(roundCell)
      : Array<PredictionCell>(cellCount).fill(roundCell(options.uniformCell));
  const classCount = cells[0][0].length;
  const memberCount = cells[0].length;
  const ensemble = options.ensemble ?? memberCount > 1;
  expect(cells).toHaveLength(cellCount);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const textures: Texture[] = [];
  const outputBuffers = new Map<string, {buffer: Buffer; length: number}>();
  function importBuffer(buffer: Buffer, id: string) {
    buffers.push(buffer);
    return graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer);
  }
  function upload<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device, values);
    return {
      buffer,
      view: graph.createDataView(importBuffer(buffer, id), {format, length: values.length})
    };
  }
  function uploadRgba<Format extends 'rgba32float' | 'rgba32uint'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array,
    channel: RgbaChannel
  ) {
    const usage = Texture.SAMPLE | Texture.COPY_DST;
    const texture = device.createTexture({format, width, height, usage});
    textures.push(texture);
    const packed =
      format === 'rgba32float'
        ? new Float32Array(values.length * 4).fill(77)
        : new Uint32Array(values.length * 4).fill(77);
    for (const [index, value] of values.entries()) packed[index * 4 + channel] = value;
    texture.writeData(packed);
    return {
      kind: 'texture' as const,
      view: graph.createTextureView(
        graph.importTexture({id, format, width, height, usage}, texture)
      ),
      channel
    };
  }
  const memberValidity =
    membershipValidity && upload('member-validity', 'uint32', membershipValidity.values);
  const input = cells[0].map((member, memberIndex) =>
    member.map((_, classIndex): GPURasterBand<'float32'> => {
      const id = `member-${memberIndex}-class-${classIndex}`;
      const values = Float32Array.from(cells, cell => cell[memberIndex][classIndex]);
      const rgba = options.rgbaPrediction;
      const band = {
        id,
        format: 'float32' as const,
        noDataValue: options.inputNoData,
        validity:
          membershipValidity?.member === memberIndex && membershipValidity.classIndex === classIndex
            ? memberValidity?.view
            : undefined
      };
      if (rgba?.member === memberIndex && rgba.classIndex === classIndex) {
        return {...band, storage: uploadRgba(id, 'rgba32float', values, rgba.channel)};
      }
      return {...band, storage: {kind: 'buffer', values: upload(id, 'float32', values).view}};
    })
  );
  const labelValues = calibration && Uint32Array.from(calibration.labels);
  const labelSource =
    labelValues && calibration?.rgbaChannel === undefined
      ? upload('reference', 'uint32', labelValues)
      : undefined;
  const labelValidity =
    calibration?.validity && upload('reference-validity', 'uint32', calibration.validity);
  const labelBand = {
    id: 'labels',
    format: 'uint32' as const,
    validity: labelValidity?.view,
    noDataValue: MISSING_CLASS
  };
  const reference: GPURasterBand<'uint32'> | undefined = labelSource
    ? {...labelBand, storage: {kind: 'buffer', values: labelSource.view}}
    : labelValues && calibration?.rgbaChannel !== undefined
      ? {
          ...labelBand,
          storage: uploadRgba('reference', 'rgba32uint', labelValues, calibration.rgbaChannel)
        }
      : undefined;
  const fit = calibration?.maximumIterations !== undefined;
  const parameters = fit
    ? new GPUParameterBuffer(device, {id: 'temperature-parameters', format: 'float32', length: 3})
    : undefined;

  function allocate<Format extends 'float32' | 'uint32'>(
    format: Format,
    length: number,
    name: string
  ) {
    const buffer = createOutputBuffer(device, length + 2);
    const initial =
      format === 'float32'
        ? new Float32Array(length + 2).fill(FLOAT_GUARD)
        : new Uint32Array(length + 2).fill(INTEGER_GUARD);
    buffer.write(initial);
    outputBuffers.set(name, {buffer, length});
    return graph.createDataView(importBuffer(buffer, name), {format, byteOffset: 4, length});
  }
  const output = makeConfidenceOutput(
    allocate,
    cellCount,
    classCount,
    ensemble,
    calibration?.binCount,
    fit
  );

  graph.add(
    new GPURasterPredictionConfidence({
      grid: {width, height, affine: [3, 0.5, 42, -0.2, -2, -19], pixelInterpretation: 'area'},
      input,
      inputKind,
      calibration:
        calibration && reference
          ? {
              binCount: calibration.binCount,
              reference,
              temperatureScaling: parameters
                ? {
                    parameters: parameters.importToGraph(graph),
                    maximumIterations: calibration.maximumIterations
                  }
                : undefined
            }
          : undefined,
      output
    })
  );
  const compiled = graph.compile();
  const referenceCells =
    'uniformCell' in options && !membershipValidity && options.inputNoData === undefined
      ? cells
      : cells.map((cell, cellIndex) =>
          cell.map((member, memberIndex) =>
            member.map((value, classIndex) => {
              const masked =
                membershipValidity?.member === memberIndex &&
                membershipValidity.classIndex === classIndex &&
                !membershipValidity.values[cellIndex];
              return masked || value === options.inputNoData ? NaN : value;
            })
          )
        );

  async function floats(name: string): Promise<number[]> {
    const {buffer, length} = outputBuffers.get(name)!;
    const result = await readFloat32(buffer);
    expect([result[0], result[length + 1]], `${name} guard words`).toEqual([
      FLOAT_GUARD,
      FLOAT_GUARD
    ]);
    return result.slice(1, length + 1);
  }
  async function integers(name: string): Promise<number[]> {
    const {buffer, length} = outputBuffers.get(name)!;
    const result = await readUint32(buffer);
    expect([result[0], result[length + 1]], `${name} guard words`).toEqual([
      INTEGER_GUARD,
      INTEGER_GUARD
    ]);
    return result.slice(1, length + 1);
  }

  async function compareSurfaces(temperature = 1) {
    const expected = referenceCells.map(cell => referenceConfidence(cell, inputKind, temperature));
    expect(await integers('argmaxClass')).toEqual(expected.map(cell => cell.argmaxClass));
    expect(await integers('validity')).toEqual(expected.map(cell => cell.validity));
    for (const name of ['maximumProbability', 'margin', 'normalizedEntropy'] as const) {
      compareNumbers(
        await floats(name),
        expected.map(cell => cell[name]),
        name
      );
    }
    if (ensemble) {
      const mean = Array.from({length: classCount}, (_, classIndex) =>
        expected.map(cell => cell.meanProbability[classIndex])
      ).flat();
      compareNumbers(await floats('meanProbability'), mean, 'meanProbability');
      for (const name of [
        'predictiveEntropy',
        'expectedEntropy',
        'mutualInformation',
        'variationRatio'
      ] as const) {
        compareNumbers(
          await floats(name),
          expected.map(cell => cell[name]),
          name
        );
      }
    }
    return expected;
  }

  async function compareCalibration(expected: ConfidenceReferenceCell[], labels?: number[]) {
    if (!calibration) throw new Error('fixture requires reference labels');
    const usableLabels =
      labels ??
      calibration.labels.map((label, index) =>
        calibration.validity && !calibration.validity[index] ? MISSING_CLASS : label
      );
    const result = referenceCalibration(
      expected,
      usableLabels,
      calibration.binCount,
      await floats('maximumProbability')
    );
    expect(await integers('binCounts')).toEqual(result.binCounts);
    expect(await integers('validCount')).toEqual([result.validCount]);
    for (const name of ['meanConfidence', 'accuracy'] as const) {
      compareNumbers(await floats(name), result[name], name);
    }
    for (const name of [
      'expectedCalibrationError',
      'maximumCalibrationError',
      'brierScore'
    ] as const) {
      compareNumbers(await floats(name), [result[name]], name);
    }
  }

  async function checkFit(
    expectedTemperature: number,
    expectedLoss: number,
    validity: number,
    iterationCount: number,
    converged: number,
    iterationLimitReached: number
  ) {
    compareNumbers(await floats('temperature'), [expectedTemperature], 'temperature', 0.004);
    compareNumbers(
      await floats('negativeLogLikelihood'),
      [expectedLoss],
      'negativeLogLikelihood',
      Math.max(3e-5, Math.abs(expectedLoss) * 2e-7)
    );
    expect(await integers('fitValidity')).toEqual([validity]);
    expect(await integers('iterationCount')).toEqual([iterationCount]);
    expect(await integers('converged')).toEqual([converged]);
    expect(await integers('iterationLimitReached')).toEqual([iterationLimitReached]);
  }

  return {
    referenceCells,
    parameters,
    labelBuffer: labelSource?.buffer,
    submit: () => submitGraph(device, compiled),
    floats,
    integers,
    compareSurfaces,
    compareCalibration,
    checkFit,
    destroy() {
      compiled.destroy();
      parameters?.destroy();
      buffers.forEach(buffer => buffer.destroy());
      textures.forEach(texture => texture.destroy());
    }
  };
}

it('matches a float64 oracle for uniform, one-hot, tied and invalid probability cells and reliability endpoints', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene(device, {
    width: 5,
    height: 2,
    inputKind: 'probability',
    cells: [
      [[0.25, 0.25, 0.25, 0.25]],
      [[0, 1, 0, 0]],
      [[0, 0.5, 0.5, 0]],
      [[0.75, 0.25, 0, 0]],
      [[0, 0, 0, 0]],
      [[0, 1, 0, 0]],
      [[0, 1, -99, 0]],
      [[0, 1, 0, 0]],
      [[Math.fround(0.7), 1 - Math.fround(0.7), 0, 0]],
      [[0.7000000476837158, 0.2999999523162842, 0, 0]]
    ],
    membershipValidity: {
      member: 0,
      classIndex: 2,
      values: new Uint32Array([1, 1, 1, 1, 1, 0, 1, 1, 1, 1])
    },
    inputNoData: -99,
    calibration: {
      labels: [2, 1, 1, 1, 0, 1, 1, 1, 0, 0],
      binCount: 10,
      validity: new Uint32Array([1, 1, 2, 1, 1, 1, 1, 0, 1, 1])
    }
  });
  try {
    scene.submit();
    const expected = await scene.compareSurfaces();
    await scene.compareCalibration(expected);
    expect(await scene.integers('binCounts')).toEqual([0, 0, 1, 0, 0, 1, 1, 2, 0, 1]);
  } finally {
    scene.destroy();
  }
});

it('separates ensemble disagreement from an identical predictive mean and uses modal votes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene(device, {
    width: 4,
    height: 1,
    inputKind: 'probability',
    cells: [
      [
        [0.5, 0.5, 0],
        [0.5, 0.5, 0]
      ],
      [
        [1, 0, 0],
        [0, 1, 0]
      ],
      [
        [0.375, 0.3125, 0.3125],
        [0, 0.5, 0.5]
      ],
      [
        [1, 0, 0],
        [NaN, 1, 0]
      ]
    ]
  });
  try {
    scene.submit();
    await scene.compareSurfaces();
    compareNumbers(
      await scene.floats('mutualInformation').then(values => values.slice(0, 2)),
      [0, Math.LN2],
      'equal mean BALD'
    );
    compareNumbers(await scene.floats('variationRatio'), [0, 0.5, 0.5, NaN], 'member voting');
    expect(await scene.integers('argmaxClass')).toEqual([0, 0, 1, MISSING_CLASS]);
  } finally {
    scene.destroy();
  }
});

it('uses stable softmax for large offsets and for opposite-sign logits with a super-float32 difference', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene(device, {
    width: 4,
    height: 1,
    inputKind: 'logit',
    cells: [[[10000, 9999]], [[-9999, -10000]], [[-3e38, 3e38]], [[9000, 9000]]]
  });
  try {
    scene.submit();
    await scene.compareSurfaces();
    const maxima = await scene.floats('maximumProbability');
    expect(maxima[0]).toBe(maxima[1]);
    expect(maxima.slice(2)).toEqual([1, 0.5]);
  } finally {
    scene.destroy();
  }
});

it('fits a known temperature across two reduction levels and clears statuses on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 17;
  const height = 17;
  const cells = Array.from({length: width * height}, (_, index) => [
    [10000 + (index % 4) + 2, 10000 + (index % 4)]
  ]);
  // Support spans workgroups and crosses a radix-sort block boundary. The optimum is
  // confidence 3/4 and T = 2/ln(3) because three of the four identical winners are correct.
  const labels = cells.map((_, index) =>
    index === 0 || index === 255 || index === 256 ? 0 : index === 288 ? 1 : MISSING_CLASS
  );
  const scene = makeScene(device, {
    width,
    height,
    cells,
    inputKind: 'logit',
    calibration: {labels, binCount: 5, maximumIterations: 24}
  });
  try {
    const pack = getGPURasterPredictionConfidenceParameterValues;
    const minimumTemperature = 0.25;
    const maximumTemperature = 6;
    const tolerance = 0.002;
    scene.parameters!.write(pack({minimumTemperature, maximumTemperature, tolerance}));
    scene.submit();
    const [temperature] = await scene.floats('temperature');
    const optimum = 2 / Math.log(3);
    const rounds = Math.ceil(
      Math.log(tolerance / (maximumTemperature - minimumTemperature)) /
        Math.log((Math.sqrt(5) - 1) / 2)
    );
    await scene.checkFit(
      optimum,
      referenceNegativeLogLikelihood(scene.referenceCells, labels, optimum),
      1,
      rounds,
      1,
      0
    );
    const expected = await scene.compareSurfaces(temperature);
    await scene.compareCalibration(expected);
    const repeatProbability = await scene.floats('maximumProbability');
    const repeatBrierScore = await scene.floats('brierScore');
    scene.submit();
    expect(await scene.floats('maximumProbability')).toEqual(repeatProbability);
    expect(await scene.floats('temperature')).toEqual([temperature]);
    expect(await scene.floats('brierScore')).toEqual(repeatBrierScore);

    scene.parameters!.write(pack({minimumTemperature: 2, maximumTemperature: 2}));
    scene.submit();
    await scene.checkFit(
      2,
      referenceNegativeLogLikelihood(scene.referenceCells, labels, 2),
      1,
      0,
      1,
      0
    );
    await scene.compareCalibration(await scene.compareSurfaces(2));

    // Raw parameter writes can bypass the packer. Fall back at runtime and keep ordinary scores.
    scene.parameters!.write(new Float32Array([2, 1, tolerance]));
    scene.submit();
    await scene.checkFit(NaN, NaN, 0, 0, 0, 0);
    const baseline = await scene.compareSurfaces();
    await scene.compareCalibration(baseline);

    scene.parameters!.write(pack());
    scene.labelBuffer!.write(Uint32Array.from(labels, () => MISSING_CLASS));
    scene.submit();
    await scene.checkFit(NaN, NaN, 0, 0, 0, 0);
    await scene.compareCalibration(
      await scene.compareSurfaces(),
      labels.map(() => MISSING_CLASS)
    );
  } finally {
    scene.destroy();
  }
});

it.each([
  0, 1
])('evaluates mixture NLL without underflow and exhausts a budget of %s', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const labels = [1, 1];
  const scene = makeScene(device, {
    width: 2,
    height: 1,
    cells: [
      [
        [1000, -1000],
        [-1000, 1000]
      ],
      [
        [1000, -1000],
        [500, -1500]
      ]
    ],
    inputKind: 'logit',
    calibration: {labels, binCount: 4, maximumIterations}
  });
  try {
    scene.parameters!.write(
      getGPURasterPredictionConfidenceParameterValues({
        minimumTemperature: 0.5,
        maximumTemperature: 1.5
      })
    );
    scene.submit();
    // The upper endpoint is better than any interior candidate for these labeled cells.
    const expectedTemperature = 1.5;
    await scene.checkFit(
      expectedTemperature,
      referenceNegativeLogLikelihood(scene.referenceCells, labels, expectedTemperature),
      1,
      maximumIterations,
      0,
      1
    );
    await scene.compareCalibration(await scene.compareSurfaces(expectedTemperature));
  } finally {
    scene.destroy();
  }
});

it.each([
  {maximumTemperature: 1 / 16, description: 'fixed bounds'},
  {maximumTemperature: 1.5, description: 'distinct candidates with overflowing public losses'}
])('keeps a valid temperature for $description when NLL exceeds float32 range', async ({
  maximumTemperature
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const minimumTemperature = 1 / 16;
  const fixed = minimumTemperature === maximumTemperature;
  const labels = [1];
  const scene = makeScene(device, {
    width: 1,
    height: 1,
    cells: [[[3e38, -3e38]]],
    inputKind: 'logit',
    calibration: {labels, binCount: 2, maximumIterations: 0}
  });
  try {
    scene.parameters!.write(
      getGPURasterPredictionConfidenceParameterValues({
        minimumTemperature,
        maximumTemperature
      })
    );
    scene.submit();
    const loss = referenceNegativeLogLikelihood(scene.referenceCells, labels, maximumTemperature);
    expect(Number.isFinite(loss)).toBe(true);
    expect(Math.fround(loss)).toBe(Infinity);
    if (!fixed) {
      const baseline = referenceNegativeLogLikelihood(scene.referenceCells, labels, 1);
      expect(Math.fround(baseline)).toBe(Infinity);
      expect(loss).toBeLessThan(baseline);
    }
    expect(await scene.floats('negativeLogLikelihood')).toEqual([Infinity]);
    expect(await scene.floats('temperature')).toEqual([maximumTemperature]);
    expect(await scene.integers('fitValidity')).toEqual([1]);
    expect(await scene.integers('iterationCount')).toEqual([0]);
    expect(await scene.integers('converged')).toEqual([Number(fixed)]);
    expect(await scene.integers('iterationLimitReached')).toEqual([Number(!fixed)]);
    await scene.compareCalibration(await scene.compareSurfaces(maximumTemperature));
  } finally {
    scene.destroy();
  }
});

it.each([
  {inputKind: 'logit', cell: [[0, 2 ** -27]]},
  {
    inputKind: 'logit',
    cell: [
      [0, 2 ** -27],
      [0, 2 ** -27]
    ]
  },
  {
    inputKind: 'probability',
    cell: [
      [1, 0],
      [0, 1],
      [0.5 - 2 ** -24, 0.5 + 2 ** -24]
    ]
  }
] as const)('preserves the winning class and calibration accuracy for a close $inputKind result', async ({
  inputKind,
  cell
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene(device, {
    width: 1,
    height: 1,
    cells: [cell],
    inputKind,
    calibration: {labels: [1], binCount: 1}
  });
  try {
    scene.submit();
    await scene.compareCalibration(await scene.compareSurfaces());
    expect(await scene.integers('argmaxClass')).toEqual([1]);
    expect(await scene.integers('binCounts')).toEqual([1]);
    expect(await scene.floats('accuracy')).toEqual([1]);
    const [margin] = await scene.floats('margin');
    expect(margin).toBeGreaterThan(0);
    if (inputKind === 'logit') {
      expect(Math.abs(margin / 2 ** -28 - 1)).toBeLessThan(3e-5);
    }
  } finally {
    scene.destroy();
  }
});

it('has zero disagreement for sixteen identical uniform distributions over 32 classes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const member = Array<number>(32).fill(1 / 32);
  const scene = makeScene(device, {
    width: 1,
    height: 1,
    cells: [Array<readonly number[]>(16).fill(member)],
    inputKind: 'probability'
  });
  try {
    scene.submit();
    for (const name of ['predictiveEntropy', 'expectedEntropy']) {
      compareNumbers(await scene.floats(name), [Math.log(32)], name);
    }
    expect(await scene.floats('mutualInformation')).toEqual([0]);
  } finally {
    scene.destroy();
  }
});

it.each([
  1, 2
])('retains the true-class Brier and entropy terms for %i confident members', async memberCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tail = Math.exp(-18);
  const losingProbability = tail / (1 + tail);
  const expectedBrier = 2 * losingProbability ** 2;
  const logNormalizer = Math.log1p(tail);
  const expectedEntropy = (logNormalizer + 18 * losingProbability) / Math.log(2);
  const scene = makeScene(device, {
    width: 1,
    height: 1,
    cells: [Array<readonly number[]>(memberCount).fill([0, -18])],
    inputKind: 'logit',
    calibration: {labels: [0], binCount: 1}
  });
  try {
    scene.submit();
    expect(await scene.floats('maximumProbability')).toEqual([1]);
    const [brier] = await scene.floats('brierScore');
    const [entropy] = await scene.floats('normalizedEntropy');
    expect(Math.abs(brier / expectedBrier - 1)).toBeLessThan(3e-5);
    expect(Math.abs(entropy / expectedEntropy - 1)).toBeLessThan(3e-5);
  } finally {
    scene.destroy();
  }
});

it('preserves small calibration gaps for clustered and interleaved correctness', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 1600;
  const height = 1600;
  const cellCount = width * height;
  const confidence = Math.fround(0.9);
  const gap = Math.abs(0.9 - confidence);
  for (const [layout, isIncorrect] of [
    ['clustered', (index: number) => index >= 0.9 * cellCount],
    ['interleaved', (index: number) => Math.floor(index / 256) % 10 === 9]
  ] as const) {
    const scene = makeScene(device, {
      width,
      height,
      uniformCell: [[confidence, Math.fround(1 - confidence)]],
      inputKind: 'probability',
      calibration: {
        labels: Array.from({length: cellCount}, (_, index) => Number(isIncorrect(index))),
        binCount: 1
      }
    });
    try {
      scene.submit();
      expect(await scene.integers('binCounts')).toEqual([cellCount]);
      for (const name of ['expectedCalibrationError', 'maximumCalibrationError']) {
        compareNumbers(await scene.floats(name), [gap], `${layout} ${name}`, gap * 1e-5);
      }
    } finally {
      scene.destroy();
    }
  }
});

it('keeps the lower endpoint when golden-section narrowing heads toward a worse ensemble temperature', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const labels = [0];
  const scene = makeScene(device, {
    width: 1,
    height: 1,
    cells: [
      [
        [4, 0],
        [-16, 0]
      ]
    ],
    inputKind: 'logit',
    calibration: {labels, binCount: 1, maximumIterations: 24}
  });
  try {
    scene.parameters!.write(getGPURasterPredictionConfidenceParameterValues());
    scene.submit();
    const [temperature] = await scene.floats('temperature');
    const [loss] = await scene.floats('negativeLogLikelihood');
    const lower = 1 / 16;
    const upper = 16;
    const candidates = [lower, 1, upper].map(candidate =>
      referenceNegativeLogLikelihood(scene.referenceCells, labels, candidate)
    );
    expect(temperature).toBe(lower);
    compareNumbers([loss], [candidates[0]], 'retained minimum loss', 2e-6);
    expect(loss).toBeLessThan(candidates[1]);
    expect(loss).toBeLessThan(candidates[2]);
    expect(await scene.integers('converged')).toEqual([1]);
    await scene.compareCalibration(await scene.compareSurfaces(temperature));
    // One minus the stronger member's class-one probability is negligible here.
    // The class-one mean exceeds the class-zero mean by the weaker member's tail.
    const margin = Math.exp(-4 / lower);
    expect(await scene.integers('argmaxClass')).toEqual([1]);
    expect(await scene.floats('accuracy')).toEqual([0]);
    compareNumbers(await scene.floats('margin'), [margin], 'small ensemble margin', margin * 3e-5);
  } finally {
    scene.destroy();
  }
});

it('preserves small confidence deficits through a populated reliability bin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 512;
  const height = 256;
  const cellCount = width * height;
  const exact = [[1, 0]];
  const nearlyCertain = [[1 - 2 ** -17, 2 ** -17]];
  const scene = makeScene(device, {
    width,
    height,
    cells: Array.from({length: cellCount}, (_, index) =>
      index < cellCount / 2 ? exact : nearlyCertain
    ),
    inputKind: 'probability',
    calibration: {labels: Array<number>(cellCount).fill(0), binCount: 1}
  });
  try {
    scene.submit();
    expect(await scene.integers('binCounts')).toEqual([cellCount]);
    expect(await scene.integers('validCount')).toEqual([cellCount]);
    expect(await scene.floats('accuracy')).toEqual([1]);
    expect(await scene.floats('meanConfidence')).toEqual([1 - 2 ** -18]);
    expect(await scene.floats('expectedCalibrationError')).toEqual([2 ** -18]);
    expect(await scene.floats('maximumCalibrationError')).toEqual([2 ** -18]);
  } finally {
    scene.destroy();
  }
});

it('uses the published confidence for binning and tests probability mass before near-one rounding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene(device, {
    width: 3,
    height: 1,
    cells: [
      [[0.75, 0.25 + 2 ** -25]],
      [[1, Math.fround(0.00009999)]],
      [[1, Math.fround(0.00010001)]]
    ],
    inputKind: 'probability',
    calibration: {labels: [0, 0, 0], binCount: 4}
  });
  try {
    scene.submit();
    const expected = await scene.compareSurfaces();
    expect(expected[0].maximumProbability).toBeLessThan(0.75);
    expect((await scene.floats('maximumProbability'))[0]).toBe(0.75);
    expect(await scene.integers('validity')).toEqual([1, 1, 0]);
    expect(await scene.integers('validCount')).toEqual([2]);
    expect(await scene.integers('binCounts')).toEqual([0, 0, 0, 2]);
    await scene.compareCalibration(expected);
  } finally {
    scene.destroy();
  }
});

it.each([
  {cell: [[0, -40]], expected: Math.log1p(Math.exp(-40))},
  {
    cell: [
      [0, -40],
      [0, -41]
    ],
    expected: -Math.log1p(
      -(Math.exp(-40) / (1 + Math.exp(-40)) + Math.exp(-41) / (1 + Math.exp(-41))) / 2
    )
  }
])('retains a positive near-zero NLL of $expected', async ({cell, expected}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene(device, {
    width: 1,
    height: 1,
    cells: [cell],
    inputKind: 'logit',
    calibration: {labels: [0], binCount: 1, maximumIterations: 0}
  });
  try {
    scene.parameters!.write(
      getGPURasterPredictionConfidenceParameterValues({
        minimumTemperature: 1,
        maximumTemperature: 1
      })
    );
    scene.submit();
    const [loss] = await scene.floats('negativeLogLikelihood');
    expect(Number.isFinite(loss)).toBe(true);
    expect(loss).toBeGreaterThan(0);
    expect(Math.abs(loss / expected - 1)).toBeLessThan(3e-5);
    expect(await scene.integers('fitValidity')).toEqual([1]);
  } finally {
    scene.destroy();
  }
});

it('reports extreme fit-loss underflow when unlabeled padding makes the scaled loss round to zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = getGPURasterPredictionConfidenceParameterValues({
    minimumTemperature: 1,
    maximumTemperature: 1
  });
  for (const side of [1, 1024]) {
    const labels = Array<number>(side * side).fill(MISSING_CLASS);
    labels[0] = 0;
    const scene = makeScene(device, {
      width: side,
      height: side,
      uniformCell: [[0, -86]],
      inputKind: 'logit',
      calibration: {labels, binCount: 1, maximumIterations: 0}
    });
    try {
      scene.parameters!.write(parameters);
      scene.submit();
      expect(await scene.integers('validCount')).toEqual([1]);
      expect(await scene.integers('fitValidity')).toEqual([1]);
      expect(await scene.floats('temperature')).toEqual([1]);
      const [loss] = await scene.floats('negativeLogLikelihood');
      if (side === 1 && Number.isFinite(loss)) {
        expect(Math.abs(loss / Math.log1p(Math.exp(-86)) - 1)).toBeLessThan(3e-5);
      } else {
        // The unpadded kernel can also reach the backend's subnormal range after scaling by 1/64.
        expect(loss).toBeNaN();
      }
    } finally {
      scene.destroy();
    }
  }
});

it('reads nonzero RGBA channels for prediction and reference raster bands', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeScene(device, {
    width: 2,
    height: 2,
    cells: [[[0.875, 0.125]], [[0.25, 0.75]], [[0.5, 0.5]], [[0.625, 0.375]]],
    inputKind: 'probability',
    rgbaPrediction: {member: 0, classIndex: 0, channel: 2},
    calibration: {labels: [0, 1, 1, 0], binCount: 4, rgbaChannel: 3}
  });
  try {
    scene.submit();
    await scene.compareCalibration(await scene.compareSurfaces());
    expect(await scene.integers('argmaxClass')).toEqual([0, 1, 0, 0]);
    expect(await scene.integers('binCounts')).toEqual([0, 0, 2, 2]);
    expect((await scene.floats('accuracy')).slice(2)).toEqual([0.5, 1]);
  } finally {
    scene.destroy();
  }
});

it('retains the admissible temperature of one when it beats both bounds and the midpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const labels = [0, 0, 0, 1];
  const scene = makeScene(device, {
    width: 4,
    height: 1,
    cells: labels.map(() => [[Math.log(3), 0]]),
    inputKind: 'logit',
    calibration: {labels, binCount: 1, maximumIterations: 0}
  });
  try {
    scene.parameters!.write(
      getGPURasterPredictionConfidenceParameterValues({
        minimumTemperature: 0.25,
        maximumTemperature: 6
      })
    );
    scene.submit();
    const baseline = referenceNegativeLogLikelihood(scene.referenceCells, labels, 1);
    await scene.checkFit(1, baseline, 1, 0, 0, 1);
    expect(await scene.floats('temperature')).toEqual([1]);
  } finally {
    scene.destroy();
  }
});
