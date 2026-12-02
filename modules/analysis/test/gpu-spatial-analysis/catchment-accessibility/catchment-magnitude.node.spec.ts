// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUCatchmentAccessibility,
  type GPUCatchmentMethod
} from '../../../src/gpu-spatial-analysis/catchment-accessibility/gpu-catchment-accessibility';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

function runCatchment(
  method: GPUCatchmentMethod,
  supplies: number[],
  demands: number[],
  facilityValues: number[],
  demandValues: number[],
  contactsPerRow: number
) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  const floats = (name: string, values: number[]) => {
    const view = createTransientView(graph, name, 'float32', values.length);
    memory.write(view, Float32Array.from(values));
    return view;
  };
  const integers = (name: string, values: number[]) => {
    const view = createTransientView(graph, name, 'uint32', values.length);
    memory.write(view, Uint32Array.from(values));
    return view;
  };
  // A sequence of disjoint square blocks, each fully connected.
  const weights = (name: string, rowCount: number, values: number[]) => ({
    offsets: integers(
      `${name}-offsets`,
      Array.from({length: rowCount + 1}, (_, row) => row * contactsPerRow)
    ),
    neighbors: integers(
      `${name}-neighbors`,
      values.map(
        (_, slot) =>
          Math.floor(slot / contactsPerRow ** 2) * contactsPerRow + (slot % contactsPerRow)
      )
    ),
    weights: floats(`${name}-weights`, values)
  });
  try {
    const ratios = createTransientView(graph, 'ratios', 'float32', supplies.length);
    const accessibility = createTransientView(graph, 'accessibility', 'float32', demands.length);
    const nodes = new GPUCatchmentAccessibility({
      method,
      supply: floats('supply', supplies),
      demand: floats('demand', demands),
      facilityWeights: weights('facility', supplies.length, facilityValues),
      demandWeights: weights('demand', demands.length, demandValues),
      output: {ratios, accessibility}
    }).getCommandNodes(graph);
    executeCommandNodesOnCPU(nodes, memory);
    return {ratios: memory.readUint32(ratios), accessibility: memory.readUint32(accessibility)};
  } finally {
    device.destroy();
  }
}

function words(values: number[]): Uint32Array {
  return new Uint32Array(Float32Array.from(values).buffer);
}

it('preserves 3SFCA results when squaring the weight underflows', () => {
  expect(runCatchment('3sfca', [1], [1], [2 ** -80], [2 ** -80], 1)).toEqual({
    ratios: words([2 ** 80]),
    accessibility: words([1])
  });
});

it('preserves 2SFCA results when demand times weight underflows', () => {
  expect(runCatchment('2sfca', [2 ** -100], [2 ** -80], [2 ** -80], [2 ** -80], 1)).toEqual({
    ratios: words([2 ** 60]),
    accessibility: words([2 ** -20])
  });
});

it.each(['2sfca', '3sfca'] as const)('uses an overflowing %s ratio in the score pass', method => {
  expect(runCatchment(method, [1], [2 ** -80], [2 ** -80], [2 ** -80], 1)).toEqual({
    ratios: words([Infinity]),
    accessibility: words([2 ** 80])
  });
});

it('keeps the facility numerator and demand selection total independent on the scaled path', () => {
  expect(runCatchment('3sfca', [1], [1], [2 ** -79], [2 ** -80], 1)).toEqual({
    ratios: words([2 ** 78]),
    accessibility: words([0.25])
  });
});

it('keeps scaled selection sums whose unscaled total would overflow', () => {
  const weight = 2 ** 127;
  expect(
    runCatchment('3sfca', [2, 2], [1, 1], Array(4).fill(weight), Array(4).fill(weight), 2)
  ).toEqual({
    ratios: words([2 ** -126, 2 ** -126]),
    accessibility: words([2, 2])
  });
});

it.each(['2sfca', '3sfca'] as const)('keeps ordinary %s ratio and accessibility words', method => {
  const round = Math.fround;
  const supplies: number[] = [];
  const demands: number[] = [];
  const facilityValues: number[] = [];
  const demandValues: number[] = [];
  const expectedRatios: number[] = [];
  const expectedScores: number[] = [];
  for (let exponent = -12; exponent <= 12; exponent++) {
    const scale = 2 ** exponent;
    const supply = [round(1.23 * scale), round(0.81 / scale)];
    const demand = [round(0.73 / scale), round(1.07 * scale)];
    const facilityWeights = [0.13, 0.79, 0.91, 0.43].map(value => round(value * scale));
    const demandWeights = [0.31, 0.48, 0.19, 0.62].map(value => round(value * scale));
    const totals = [
      round(demandWeights[0] + demandWeights[1]),
      round(demandWeights[2] + demandWeights[3])
    ];
    const ratios = supply.map((available, facility) => {
      const terms = demand.map((value, partner) => {
        const weight = facilityWeights[2 * facility + partner];
        const weighted = round(value * weight);
        return method === '3sfca' ? round(round(weighted * weight) / totals[partner]) : weighted;
      });
      return round(available / round(terms[0] + terms[1]));
    });
    const scores = demand.map((_, row) => {
      const terms = ratios.map((ratio, partner) => {
        const weight = demandWeights[2 * row + partner];
        return round((method === '3sfca' ? round(weight * weight) : weight) * ratio);
      });
      const sum = round(terms[0] + terms[1]);
      return method === '3sfca' ? round(sum / totals[row]) : sum;
    });
    supplies.push(...supply);
    demands.push(...demand);
    facilityValues.push(...facilityWeights);
    demandValues.push(...demandWeights);
    expectedRatios.push(...ratios);
    expectedScores.push(...scores);
  }
  expect(runCatchment(method, supplies, demands, facilityValues, demandValues, 2)).toEqual({
    ratios: words(expectedRatios),
    accessibility: words(expectedScores)
  });
});
