// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  computeRasterGeometricMedianCompositeOnCPU,
  CPURasterGeometricMedianCompositeOperation
} from '../../../src/raster-analysis/raster-time-series/cpu-raster-geometric-median-composite-operation';
import {
  getGPURasterGeometricMedianCompositeParameterValues,
  GPURasterGeometricMedianComposite
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-geometric-median-composite';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';

const round = Math.fround;

it('F6 CPU twin retains the one-iteration estimate and step at 2^-80', () => {
  const scale = 2 ** -80;
  const result = computeRasterGeometricMedianCompositeOnCPU(
    Float32Array.of(0, 0, 3 * scale),
    getGPURasterGeometricMedianCompositeParameterValues({distanceEpsilon: 2 ** -90}),
    {cellCount: 1, sliceCount: 3, bandCount: 1, iterationCount: 1}
  );
  expect(result.composite[0]).toBe(round(0.6 * scale));
  expect(result.lastStep[0]).toBe(round(0.4 * scale));
  expect(result.status[0]).toBe(0);
});

function distance(differences: number[], guard: boolean): number {
  const maximum = Math.max(...differences.map(Math.abs));
  const scale =
    guard && (maximum < 2 ** -63 || maximum > 2 ** 60) ? (maximum < 1 ? 2 ** 90 : 2 ** -90) : 1;
  const squared = differences.reduce((sum, difference) => {
    const scaled = round(difference * scale);
    return round(sum + round(scaled * scaled));
  }, 0);
  return round(round(Math.sqrt(squared)) / scale);
}

/** Float32 replay of the fixed-count recurrence, with and without the magnitude gates. */
function runIterations(
  values: number[][],
  guard: boolean,
  iterationCount = 3,
  distanceEpsilon = 1e-5
): Float32Array {
  const estimate = values[0].map((origin, band) => {
    let exponent = 0;
    let sum = 0;
    for (const observation of values) {
      const value = observation[band];
      if (guard && Math.abs(value) > 2 ** 118) {
        const nextExponent = Math.floor(Math.log2(Math.abs(value))) + 1;
        if (nextExponent > exponent) {
          sum = round(sum * 2 ** (exponent - nextExponent));
          exponent = nextExponent;
        }
      }
      const difference = round(round(value * 2 ** -exponent) - round(origin * 2 ** -exponent));
      sum = round(sum + difference);
    }
    return round(
      round(round(origin * 2 ** -exponent) + round(sum / values.length)) * 2 ** exponent
    );
  });
  let lastStep = 0;
  for (let iteration = 0; iteration < iterationCount; iteration++) {
    const numerator = estimate.map(() => 0);
    let weightSum = 0;
    for (const observation of values) {
      const differences = observation.map((value, band) => round(value - estimate[band]));
      const denominator = Math.max(distance(differences, guard), round(distanceEpsilon));
      if (guard) expect(denominator).toBeGreaterThanOrEqual(values.length * 2 ** -126);
      const weight = round(1 / denominator);
      weightSum = round(weightSum + weight);
      differences.forEach((difference, band) => {
        numerator[band] = round(numerator[band] + round(weight * difference));
      });
    }
    const displacement = estimate.map((value, band) => {
      const next = round(value + round(numerator[band] / weightSum));
      estimate[band] = next;
      return round(next - value);
    });
    lastStep = distance(displacement, guard);
  }
  return Float32Array.of(...estimate, lastStep);
}

it('scales the initial mean for four 2^126 terms and keeps the final step', () => {
  const scale = 2 ** 126;
  const values = [0, scale, scale, scale, scale];
  const expected = computeRasterGeometricMedianCompositeOnCPU(
    Float32Array.from(values),
    getGPURasterGeometricMedianCompositeParameterValues({distanceEpsilon: 1}),
    {cellCount: 1, sliceCount: 5, bandCount: 1, iterationCount: 1}
  );
  expect(expected.status[0]).toBe(0);
  expect(expected.composite[0] / scale).toBeCloseTo(16 / 17, 7);
  expect(expected.lastStep[0] / scale).toBeCloseTo(12 / 85, 7);
  const [composite, lastStep] = runIterations(
    values.map(value => [value]),
    true,
    1,
    1
  );
  expect(composite / scale).toBeCloseTo(expected.composite[0] / scale, 6);
  expect(lastStep / scale).toBeCloseTo(expected.lastStep[0] / scale, 6);
});

it('F6 preserves ordinary composite and last-step words through fixed iterations', () => {
  const {device, graph, view} = createKernelAuditContext('geometric-median-release');
  try {
    const values = [
      [0.375, 1.125],
      [2.3, -3.5],
      [9.65, -4.25],
      [2.85, 1.75]
    ].map(row => row.map(round));
    const contributor = new GPURasterGeometricMedianComposite({
      cellCount: 1,
      sliceCount: 4,
      bandCount: 2,
      iterationCount: 3,
      values: view('float32', values.flat().length),
      parameters: view('float32', 1),
      output: {
        composite: view('float32', 2),
        status: view('uint32', 1),
        lastStep: view('float32', 1)
      }
    });
    const [kernel] = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    expect(new WgslReflect(kernel.source).entry.compute).toHaveLength(1);
    expect(kernel.source).toContain('squared += differences[band] * differences[band]');
    expect(kernel.source).toContain('estimate[band] += value - origin;');
    expect(kernel.source).toContain(
      'estimate[band] += ldexp(value, -exponent) - ldexp(origin, -exponent);'
    );
    expect(kernel.source).toContain('let weight = 1.0 / distance;');
    expect(kernel.source).toContain('numerator[band] += weight * differences[band]');
    expect(kernel.source).toContain('let next = estimate[band] + numerator[band] / weightSum');
    expect(kernel.source).toContain('iteration < 3u');
    expect(new Uint32Array(runIterations(values, true).buffer)).toEqual(
      new Uint32Array(runIterations(values, false).buffer)
    );
  } finally {
    device.destroy();
  }
});

it('captures inherited geometric-median fields and nested outputs before validation', () => {
  const {device, graph, view} = createKernelAuditContext('median-snapshot');
  try {
    const composite = view('float32', 1);
    const values = view('float32', 3);
    const initial = {
      cellCount: 1,
      sliceCount: 3,
      bandCount: 1,
      iterationCount: 2,
      values,
      parameters: view('float32', 1),
      output: {composite, status: view('uint32', 1)}
    };
    const inherited = {...initial, output: Object.create(initial.output) as typeof initial.output};
    const median = new GPURasterGeometricMedianComposite(
      Object.create(inherited) as typeof inherited
    );
    inherited.iterationCount = 65;
    inherited.values = view('float32', 1);
    initial.output.composite = view('float32', 2);
    expect(median.props.values).toBe(values);
    expect(median.props.output.composite).toBe(composite);
    const [kernel] = getGPUCommandNodeKernelSources(median.getCommandNodes(graph));
    expect(kernel.source).toContain('iteration < 2u');
  } finally {
    device.destroy();
  }

  const output = {composite: 'median', status: 'support', lastStep: 'step'};
  const input = {
    cellCount: 1,
    sliceCount: 3,
    bandCount: 1,
    iterationCount: 1,
    values: 'stack',
    parameters: 'parameters',
    output: Object.create(output) as typeof output
  };
  expect(
    () => new CPURasterGeometricMedianCompositeOperation(Object.create(input) as typeof input)
  ).not.toThrow();
});
