// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {GPUChangeDetection} from '../../../src/raster-analysis/change-detection/gpu-change-detection';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {detectChangeOnCPU} from './change-detection-cpu';

const round = Math.fround;
const words = (...values: number[]) =>
  Array.from(new Uint32Array(Float32Array.from(values).buffer));

function welchWords(
  firstContribution: number,
  secondContribution: number,
  meanDifference: number,
  guard: boolean,
  groupSizes: readonly [number, number] = [3, 4]
): number[] {
  const maximum = Math.max(firstContribution, secondContribution);
  let standardError: number;
  if (guard && (maximum < 2 ** -59 || maximum > 2 ** 62)) {
    const scale = maximum < 1 ? 2 ** 64 : 2 ** -64;
    const scaledMaximum = round(maximum * scale);
    firstContribution = round(round(firstContribution * scale) / scaledMaximum);
    secondContribution = round(round(secondContribution * scale) / scaledMaximum);
    standardError = round(
      round(Math.sqrt(maximum)) * round(Math.sqrt(round(firstContribution + secondContribution)))
    );
  } else {
    standardError = round(Math.sqrt(round(firstContribution + secondContribution)));
  }
  const sum = round(firstContribution + secondContribution);
  // The unchanged downstream p-value and classification use these t/df words.
  const denominator = round(
    round(round(firstContribution * firstContribution) / (groupSizes[0] - 1)) +
      round(round(secondContribution * secondContribution) / (groupSizes[1] - 1))
  );
  return words(round(meanDifference / standardError), round(round(sum * sum) / denominator));
}

function welchSamples(first: number[], second: number[], guard: boolean): number[] {
  const maximumDifference = Math.max(
    ...[first, second].flatMap(group => group.map(value => Math.abs(round(value - group[0]))))
  );
  const power =
    guard &&
    (maximumDifference > 2 ** 55 || (maximumDifference > 0 && maximumDifference < 2 ** -53))
      ? Math.min(-Math.floor(Math.log2(maximumDifference)) - 1, 126)
      : 0;
  const center = (value: number, origin: number) => round(round(value - origin) * 2 ** power);
  const moments = (group: number[]) => {
    const centered = group.map(value => center(value, group[0]));
    const mean = round(centered.reduce((sum, value) => round(sum + value), 0) / group.length);
    const squares = centered.reduce((sum, value) => {
      const residual = round(value - mean);
      return round(sum + round(residual * residual));
    }, 0);
    return {mean, errorSquared: round(round(squares / (group.length - 1)) / group.length)};
  };
  const before = moments(first);
  const after = moments(second);
  const meanDifference = round(center(second[0], first[0]) + round(after.mean - before.mean));
  return welchWords(before.errorSquared, after.errorSquared, meanDifference, true, [
    first.length,
    second.length
  ]);
}

function percentChange(before: number, after: number, guard: boolean): number {
  const halfDifference = round(round(after * 0.5) - round(before * 0.5));
  if (guard && Math.abs(halfDifference) >= round(round(3.4028234663852886e38) / 200)) {
    return round(100 * round(round(halfDifference * 2 ** -7) / round(Math.abs(before) * 2 ** -8)));
  }
  return round(round(100 * round(after - before)) / Math.abs(before));
}

function magnitude(differences: number[], guard: boolean): number {
  const maximum = Math.max(...differences.map(Math.abs));
  const scale =
    guard && (maximum < 2 ** -63 || maximum > 2 ** 60) ? (maximum < 1 ? 2 ** 90 : 2 ** -90) : 1;
  const squares = differences.reduce((sum, difference) => {
    const scaled = round(difference * scale);
    return round(sum + round(scaled * scaled));
  }, 0);
  return round(round(Math.sqrt(squares)) / scale);
}

it('preserves ordinary float32 words for change detection and recovers extreme results', () => {
  const {device, graph, view} = createKernelAuditContext('change-detection-release');
  try {
    const singleBand = new GPUChangeDetection({
      slices: view('float32', 7),
      parameters: view('float32', 5),
      cellCount: 1,
      sliceCount: 7,
      output: {
        percentChange: view('float32', 1),
        tStatistic: view('float32', 1),
        tDegreesOfFreedom: view('float32', 1),
        tPValue: view('float32', 1)
      }
    });
    const multiband = new GPUChangeDetection({
      slices: view('float32', 6),
      parameters: view('float32', 5),
      cellCount: 1,
      sliceCount: 2,
      bandCount: 3,
      output: {changeMagnitude: view('float32', 1)}
    });
    const [percentKernel, welchKernel, magnitudeKernel] = getGPUCommandNodeKernelSources([
      ...singleBand.getCommandNodes(graph),
      ...multiband.getCommandNodes(graph)
    ]);
    for (const kernel of [percentKernel, welchKernel, magnitudeKernel]) {
      expect(new WgslReflect(kernel.source).entry.compute).toHaveLength(1);
    }
    expect(percentKernel.source).toContain('100.0 * (after - before) / abs(before)');
    expect(welchKernel.source).toContain('standardError = sqrt(errorSquared1 + errorSquared2)');
    expect(welchKernel.source).toContain(
      'let residual = scaleWelchDifference(value, origin1, differencePower) - mean1'
    );
    expect(welchKernel.source).toContain('let pValue = studentTTwoSidedP(t, degreesOfFreedom)');
    expect(magnitudeKernel.source).toContain(
      'squaredNorm += differences[band] * differences[band]'
    );

    const ordinaryWelch = welchWords(0.75, 0.2578125, 6.25, false);
    expect(welchWords(0.75, 0.2578125, 6.25, true)).toEqual(ordinaryWelch);
    const ordinaryBefore = [0.125, 1.3, 3.25].map(round);
    const ordinaryAfter = [7.125, 9.69, 11.2, 12.125].map(round);
    expect(welchSamples(ordinaryBefore, ordinaryAfter, true)).toEqual(
      welchSamples(ordinaryBefore, ordinaryAfter, false)
    );
    for (const exponent of [-40, 40]) {
      const scaled = welchWords(
        0.75 * 2 ** (2 * exponent),
        0.2578125 * 2 ** (2 * exponent),
        6.25 * 2 ** exponent,
        true
      );
      // Normalizing introduces at most a few ULPs on this unequal-contribution case.
      for (let index = 0; index < scaled.length; index++) {
        expect(Math.abs(scaled[index] - ordinaryWelch[index])).toBeLessThanOrEqual(3);
      }
    }

    expect(words(percentChange(2.25, 6.25, true))).toEqual(words(percentChange(2.25, 6.25, false)));
    expect(words(percentChange(2.25, 6.25, true))).not.toEqual(words(round(100 * round(4 / 2.25))));
    expect(percentChange(2 ** 122, 2 ** 123, true)).toBe(100);
    expect(percentChange(2 ** 123, 2 ** 122, true)).toBe(-50);
    expect(percentChange(-(2 ** 127), 2 ** 127, true)).toBe(200);

    const differences = [1.875, 6.075, 1.06].map(round);
    expect(words(magnitude(differences, true))).toEqual(words(magnitude(differences, false)));
    expect(magnitude([2 ** -80, 0], true)).toBe(2 ** -80);
    expect(magnitude([3 * 2 ** 80, -4 * 2 ** 80], true)).toBe(5 * 2 ** 80);
  } finally {
    device.destroy();
  }
});

it.each([-80, 70])('rescales Welch residuals at 2^%s before squaring', exponent => {
  const scale = 2 ** exponent;
  const first = [0, scale];
  const second = [10 * scale, 11 * scale];
  const expected = detectChangeOnCPU({
    slices: Float32Array.of(...first, ...second),
    cellCount: 1,
    sliceCount: 4,
    beforeSlice: 0,
    afterSlice: 3,
    splitSlice: 2
  });
  expect(expected.significance[0]).toBe(1);
  expect(expected.tDegreesOfFreedom[0]).toBe(2);
  expect(expected.tStatistic[0]).toBeCloseTo(14.1421356, 6);
  expect(welchSamples(first, second, true)).toEqual(
    words(expected.tStatistic[0], expected.tDegreesOfFreedom[0])
  );
});

it('keeps the original change-detection date binding and metadata after construction', () => {
  const {device, graph, view} = createKernelAuditContext('change-date-snapshot');
  try {
    const acquisitionTimes = view('uint32x2', 3);
    const temporalContext = {
      encoding: 'int64-words' as const,
      unit: 'second' as 'second' | 'millisecond',
      epoch: 0n,
      axis: {kind: 'irregular' as const}
    };
    const dateAxis = {acquisitionTimes, temporalContext};
    const contributor = new GPUChangeDetection({
      slices: view('float32', 3),
      parameters: view('float32', 5),
      cellCount: 1,
      sliceCount: 3,
      dateAxis,
      output: {senSlope: view('float32', 1)}
    });
    dateAxis.acquisitionTimes = view('uint32x2', 1);
    temporalContext.unit = 'millisecond';
    expect(contributor.props.dateAxis?.acquisitionTimes).toBe(acquisitionTimes);
    expect(contributor.props.dateAxis?.temporalContext.unit).toBe('second');
    expect(contributor.getCommandNodes(graph)).toHaveLength(1);
  } finally {
    device.destroy();
  }
});
