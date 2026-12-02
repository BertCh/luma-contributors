// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  ENSEMBLE_RELIABILITY_VERDICT,
  getGPUEnsembleReliabilityParameterValues,
  getGPUEnsembleReliabilityProbabilityBins,
  GPUEnsembleReliability,
  type GPUEnsembleReliabilityProps
} from '../../../src/dataframe-analysis/ensemble-reliability';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeEnsembleReliabilityOracle,
  getLocationShiftEnsembleReliabilityFixture,
  getReliabilityCellFixture,
  getSlopedEnsembleReliabilityFixture,
  getSmallEnsembleReliabilityFixture,
  getSpreadEdgeEnsembleReliabilityFixture,
  getSyntheticEnsembleReliabilityFixture,
  getTiedEnsembleReliabilityFixture,
  RELIABILITY_CANCELLATION_CASES
} from './ensemble-reliability-oracle';
import {createEnsembleReliabilityOutputViews} from './ensemble-reliability-test-utils';

function createFixture(cellCount = 8, memberCount = 2, binCount = 4) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) =>
    graph.createDataView(
      graph.importBuffer({id: name, byteLength: length * 4, usage: Buffer.STORAGE}),
      {format, length}
    );
  const shape = {cellCount, memberCount, spreadBinCount: binCount, probabilityBinCount: binCount};
  const props = {
    ...shape,
    ensemble: view('ensemble', 'float32', cellCount * memberCount),
    observations: view('observations', 'float32', cellCount),
    mask: view('mask', 'uint32', cellCount),
    parameters: view('parameters', 'uint32', 4),
    output: createEnsembleReliabilityOutputViews(shape, view)
  };
  return {graph, props, view};
}

it('validates named construction limits, packed ports and status fields', () => {
  const {graph, props, view} = createFixture();
  const refuse = (patch: Partial<GPUEnsembleReliabilityProps>, error: RegExp) =>
    expect(() => new GPUEnsembleReliability({...props, ...patch})).toThrow(error);
  refuse({memberCount: 1}, /^ensemble-reliability memberCount .*\[2, 128\]/);
  refuse({memberCount: 129}, /^ensemble-reliability memberCount .*\[2, 128\]/);
  refuse({cellCount: 0}, /^ensemble-reliability cellCount .*\[1, 1048576\]/);
  refuse({cellCount: 1048577}, /^ensemble-reliability cellCount .*\[1, 1048576\]/);
  refuse({spreadBinCount: 0}, /^ensemble-reliability spreadBinCount .*\[1, 64\]/);
  refuse({probabilityBinCount: 65}, /^ensemble-reliability probabilityBinCount .*\[1, 64\]/);
  refuse(
    {ensemble: view('short-ensemble', 'float32', 15)},
    /^ensemble-reliability ensemble must have 16 rows/
  );
  refuse(
    {observations: props.mask as unknown as typeof props.observations},
    /^ensemble-reliability observations .*packed.*float32/
  );
  refuse(
    {
      observations: graph.createDataView(props.ensemble.buffer, {
        format: 'float32',
        length: 8,
        byteStride: 8
      })
    },
    /^ensemble-reliability observations .*packed.*float32/
  );
  refuse({mask: view('short-mask', 'uint32', 7)}, /^ensemble-reliability mask must have 8 rows/);
  refuse(
    {parameters: view('short-parameters', 'uint32', 3)},
    /^ensemble-reliability parameters must have 4 rows/
  );
  refuse(
    {output: {...props.output, rankHistogram: view('short-rank-histogram', 'uint32', 2)}},
    /^ensemble-reliability output.rankHistogram must have 3 rows/
  );
  refuse(
    {
      output: {
        ...props.output,
        spreadSkill: {
          ...props.output.spreadSkill,
          rootMeanSquareSpread: view('short-spread', 'float32', 3)
        }
      }
    },
    /^ensemble-reliability output.spreadSkill.rootMeanSquareSpread must have 4 rows/
  );
  refuse(
    {
      output: {
        ...props.output,
        reliability: {
          ...props.output.reliability,
          cellCount: view('short-probabilities', 'uint32', 3)
        }
      }
    },
    /^ensemble-reliability output.reliability.cellCount must have 4 rows/
  );
  refuse(
    {output: {...props.output, pValue: view('long-p-value', 'float32', 2)}},
    /^ensemble-reliability output.pValue must have 1 rows/
  );
  refuse(
    {
      output: {
        ...props.output,
        status: {...props.output.status, verdict: view('long-verdict', 'uint32', 2)}
      }
    },
    /^ensemble-reliability output.status.verdict must have 1 rows/
  );
  const extraStatus = {...props.output.status, overflow: props.output.status.validCount};
  refuse(
    {output: {...props.output, status: extraStatus}},
    /^ensemble-reliability output.status.overflow is unsupported/
  );
  refuse(
    {output: {...props.output, mean: props.observations}},
    /^ensemble-reliability .*output.mean conflicts with observations/
  );
  refuse(
    {output: {...props.output, mean: props.output.gaussianCRPS}},
    /^ensemble-reliability .*output.(mean|gaussianCRPS).*output.(mean|gaussianCRPS)/
  );
  const otherGraph = new GPUCommandGraph(createNullWebGPUDevice());
  expect(() => otherGraph.add(new GPUEnsembleReliability(props))).toThrow(
    /^ensemble-reliability views must belong to the target graph/
  );
});

it('validates replay settings and labels the exact rational probability intervals', () => {
  const settings = {threshold: 0.125, spreadBinWidth: 1.5, significance: 0.02, seed: 0xffffffff};
  const words = getGPUEnsembleReliabilityParameterValues(settings);
  expect(new Float32Array(words.buffer).slice(0, 3)).toEqual(
    Float32Array.of(settings.threshold, settings.spreadBinWidth, settings.significance)
  );
  expect(words[3]).toBe(settings.seed);
  const refuse = (patch: Partial<typeof settings>, error: RegExp) =>
    expect(() => getGPUEnsembleReliabilityParameterValues({...settings, ...patch})).toThrow(error);
  refuse({threshold: Number.MAX_VALUE}, /^ensemble-reliability threshold .*finite number/);
  refuse({spreadBinWidth: 0}, /^ensemble-reliability spreadBinWidth .*finite number in \[/);
  refuse({spreadBinWidth: 2 ** 51}, /^ensemble-reliability spreadBinWidth .*finite number in \[/);
  refuse({significance: 1 - 1e-9}, /^ensemble-reliability significance .*\[.*, 1\)/);
  refuse({significance: 0}, /^ensemble-reliability significance .*\[.*, 1\)/);
  refuse({seed: 0.5}, /^ensemble-reliability seed .*\[0, 4294967295\]/);
  expect(() => getGPUEnsembleReliabilityProbabilityBins(0)).toThrow(
    /^ensemble-reliability probabilityBinCount .*\[1, 64\]/
  );
  expect(getGPUEnsembleReliabilityProbabilityBins(3)).toEqual([
    {name: '[0/3, 1/3)', minimum: 0, maximum: 1 / 3, maximumInclusive: false},
    {name: '[1/3, 2/3)', minimum: 1 / 3, maximum: 2 / 3, maximumInclusive: false},
    {name: '[2/3, 3/3]', minimum: 2 / 3, maximum: 1, maximumInclusive: true}
  ]);
});

it('refuses oversized private bindings before reserving scratch IDs on the graph', () => {
  const {graph, props} = createFixture(1, 63, 1);
  Object.defineProperty(graph.device.limits, 'maxStorageBufferBindingSize', {value: 256});
  expect(() => new GPUEnsembleReliability(props).getCommandNodes(graph)).toThrow(
    /^ensemble-reliability private rank histogram .*260.*256/
  );
  const corrected = new GPUEnsembleReliability({
    ...props,
    memberCount: 62,
    ensemble: graph.createDataView(props.ensemble.buffer, {format: 'float32', length: 62}),
    output: {
      ...props.output,
      rankHistogram: graph.createDataView(props.output.rankHistogram.buffer, {
        format: 'uint32',
        length: 63
      })
    }
  });
  expect(() => graph.add(corrected)).not.toThrow();
});

it('binds shared diagram output subviews only as writable storage in each publication', () => {
  const {graph, props} = createFixture(2, 2, 2);
  const buffer = graph.importBuffer({
    id: 'diagram-columns',
    byteLength: 6 * 256,
    usage: Buffer.STORAGE
  });
  const counts = (column: number) =>
    graph.createDataView(buffer, {format: 'uint32', length: 2, byteOffset: column * 256});
  const values = (column: number) =>
    graph.createDataView(buffer, {format: 'float32', length: 2, byteOffset: column * 256});
  const spreadSkill = {
    cellCount: counts(0),
    rootMeanSquareSpread: values(1),
    rootMeanSquaredError: values(2)
  };
  const reliability = {
    cellCount: counts(3),
    meanProbability: values(4),
    observedFrequency: values(5)
  };
  const contributor = new GPUEnsembleReliability({
    ...props,
    output: {...props.output, spreadSkill, reliability}
  });
  const nodes = contributor.getCommandNodes(graph);
  for (const [diagram, columns] of [
    ['spread-skill', spreadSkill],
    ['reliability', reliability]
  ] as const) {
    const publication = nodes.find(node => node.id === `ensemble-reliability-${diagram}-publish`);
    expect(
      publication?.resources
        ?.filter(
          resource =>
            'buffer' in resource && Object.values(columns).some(view => resource.buffer === view)
        )
        .map(resource => resource.usage)
    ).toEqual(['storage-read-write', 'storage-read-write', 'storage-read-write']);
  }
});

it('uses the uploaded threshold and value words directly for ordered exceedance keys', () => {
  const {graph, props} = createFixture(1, 2, 2);
  const nodes = new GPUEnsembleReliability(props).getCommandNodes(graph);
  const perCell = getGPUCommandNodeKernelSources(nodes).find(
    kernel => kernel.id === 'ensemble-reliability-cells'
  );
  const words = getGPUEnsembleReliabilityParameterValues({
    threshold: -(2 ** -149),
    spreadBinWidth: 1
  });
  expect(words[0]).toBe(0x80000001);
  expect(perCell?.source).toContain('getReliabilityValueKey(parameters[parametersOffset])');
  expect(perCell?.source).toMatch(/var<storage, read> ensemble: array<u32>/);
  expect(perCell?.source).toMatch(/var<storage, read> observations: array<u32>/);
});

it('snapshots getter-backed ports and reflects bounded kernels including the radix-sort route', () => {
  const {graph, props} = createFixture(257, 128, 64);
  let verdict = props.output.status.verdict;
  const output = {
    ...props.output,
    status: {
      ...props.output.status,
      get verdict() {
        return verdict;
      }
    }
  };
  const mutable = {...props, output};
  const contributor = new GPUEnsembleReliability(mutable);
  mutable.memberCount = 1;
  mutable.cellCount = 1;
  verdict = props.output.status.validCount;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  const perCell = kernels.find(kernel => kernel.id.includes('ensemble-reliability-cells'));
  const score = kernels.find(kernel => kernel.id.includes('ensemble-reliability-empirical-crps'));
  const rankTest = kernels.find(kernel => kernel.id.includes('ensemble-reliability-rank-test'));
  expect(perCell?.source).toContain('const MEMBER_COUNT: u32 = 128u;');
  expect(perCell?.source).toContain('const CELL_COUNT: u32 = 257u;');
  expect(perCell?.source).toContain('philox4x32(vec4<u32>(cell, 0u, 0u, 0u)');
  expect(score?.source).toContain('scoreTotals[lane][limb] += scoreTotals[lane + stride][limb];');
  expect(score?.source).toContain(
    'score = getReliabilityQuotient(&numerator, f32(MEMBER_COUNT * MEMBER_COUNT));'
  );
  expect(rankTest?.source).toContain('const RANK_COUNT: u32 = 129u;');
  expect(rankTest?.constants['INVOCATION_COUNT']).toBe(256);
  expect(rankTest?.source).toContain('@workgroup_size(256)');
  expect(rankTest?.source).toContain('let rank = localInvocationIndex;');
  expect(rankTest?.source).toContain('getChiSquareSurvivalValue(contrastStatistic, 1.0)');
  expect(rankTest?.source).toContain('getChiSquareSurvivalValue(linearStatistic, 1.0)');
  const ownNodes = kernels.filter(kernel =>
    /ensemble-reliability-(cells|empirical-crps|publish-cells|prepare-spread-bins|classify-bins|scale-spread-terms|rank-test|publish-status|spread-skill-publish|reliability-publish)/.test(
      kernel.id
    )
  );
  expect(ownNodes).toHaveLength(10);
  for (const kernel of ownNodes) {
    expect(new WgslReflect(kernel.source).entry.compute).toHaveLength(1);
  }
  const largest = createFixture(2 ** 20, 2, 64);
  const largestContributor = new GPUEnsembleReliability(largest.props);
  expect(largestContributor.getCommandNodes(largest.graph).length).toBeLessThanOrEqual(
    largestContributor.estimatedCommandNodeCount
  );
});

it('matches hand-computed population spread, CRPS, threshold bins and run completeness', () => {
  const result = computeEnsembleReliabilityOracle(
    getSmallEnsembleReliabilityFixture(),
    getGPUEnsembleReliabilityParameterValues({threshold: 1, spreadBinWidth: 1, seed: 13})
  );
  expect(result.validity).toEqual([1, 1, 1, 1, 1, 1, 0, 0, 0, 0]);
  expect(result.mean).toEqual([1, 2, 2, -2, -2, 1, NaN, NaN, NaN, NaN]);
  expect(result.standardDeviation).toEqual([1, 0, 1, 2, 1, 0, NaN, NaN, NaN, NaN]);
  expect(result.empiricalCRPS).toEqual([0.5, 1, 0.5, 1, 2.5, 0, NaN, NaN, NaN, NaN]);
  expect(result.gaussianCRPS[0]).toBeCloseTo((Math.SQRT2 - 1) / Math.sqrt(Math.PI), 14);
  expect(result.gaussianCRPS[1]).toBe(1);
  // Closed form for standard normal forecast one standard deviation from the observation.
  expect(result.gaussianCRPS[2]).toBeCloseTo(0.6024413576276163, 8);
  expect(result.spreadSkill.cellCount).toEqual([2, 3, 1, 0]);
  expect(result.spreadSkill.rootMeanSquareSpread).toEqual([0, 1, 2, NaN]);
  expect(result.spreadSkill.rootMeanSquaredError).toEqual([
    Math.sqrt(0.5),
    Math.sqrt(10 / 3),
    2,
    NaN
  ]);
  expect(result.reliability).toEqual({
    cellCount: [3, 0, 2, 1],
    meanProbability: [0, NaN, 0.5, 1],
    observedFrequency: [0, NaN, 0.5, 0]
  });
  expect(result.pValue).toEqual([NaN]);
  expect(result.status).toEqual({
    validCount: 6,
    invalidCount: 3,
    complete: 0,
    approximation: 1,
    verdict: ENSEMBLE_RELIABILITY_VERDICT.insufficientData
  });
});

it('distinguishes exchangeable draws, a U shape, a center peak and a pure rank tilt', () => {
  const settings = getGPUEnsembleReliabilityParameterValues({
    threshold: 0.25,
    spreadBinWidth: 0.37
  });
  const flat = computeEnsembleReliabilityOracle(
    getSyntheticEnsembleReliabilityFixture(1),
    settings
  );
  expect(flat.status.verdict).toBe(ENSEMBLE_RELIABILITY_VERDICT.calibrated);
  expect(Math.max(...flat.rankHistogram) - Math.min(...flat.rankHistogram)).toBeLessThan(55);
  const under = computeEnsembleReliabilityOracle(
    getSyntheticEnsembleReliabilityFixture(0.18),
    settings
  );
  expect(under.rankHistogram[0] + under.rankHistogram[8]).toBeGreaterThan(700);
  expect(under.status.verdict).toBe(ENSEMBLE_RELIABILITY_VERDICT.underDispersed);
  const over = computeEnsembleReliabilityOracle(
    getSyntheticEnsembleReliabilityFixture(6),
    settings
  );
  expect(over.rankHistogram[0] + over.rankHistogram[8]).toBeLessThan(65);
  expect(over.status.verdict).toBe(ENSEMBLE_RELIABILITY_VERDICT.overDispersed);
  const sloped = computeEnsembleReliabilityOracle(getSlopedEnsembleReliabilityFixture(), settings);
  expect(sloped.rankHistogram).toEqual([35, 25, 15]);
  expect(sloped.chiSquareStatistic).toEqual([8]);
  expect(sloped.pValue[0]).toBeCloseTo(Math.exp(-4), 12);
  expect(sloped.status.verdict).toBe(ENSEMBLE_RELIABILITY_VERDICT.otherMiscalibration);
});

it('uses the seed for all tied ranks and allows both endpoints of the tied interval', () => {
  const fixture = getTiedEnsembleReliabilityFixture();
  const evaluate = (seed: number) =>
    computeEnsembleReliabilityOracle(
      fixture,
      getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1, seed})
    ).rankHistogram;
  const first = evaluate(868);
  // Independently generated with 64-bit multiplication and the Philox4x32-10 specification.
  expect(first).toEqual([324, 355, 345]);
  expect(evaluate(868)).toEqual(first);
  expect(evaluate(869)).toEqual([307, 359, 358]);
});

it.each(RELIABILITY_CANCELLATION_CASES)('retains the mean and residual for $name', fixture => {
  const result = computeEnsembleReliabilityOracle(
    getReliabilityCellFixture(fixture.members, [fixture.observation]),
    getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1})
  );
  expect(result.validity).toEqual([1]);
  expect(result.mean).toEqual([fixture.mean]);
  expect(result.spreadSkill.rootMeanSquaredError).toEqual([fixture.error]);
});

it('pins RMS spread, the tiny residual, rounded edge assignments and equal-variance shift', () => {
  const settings = getGPUEnsembleReliabilityParameterValues({threshold: 0, spreadBinWidth: 1.1});
  const matched = computeEnsembleReliabilityOracle(
    getReliabilityCellFixture(
      [
        [0, -4],
        [0, 4]
      ],
      [0, 4]
    ),
    settings
  );
  expect(matched.spreadSkill.rootMeanSquareSpread).toEqual([Math.sqrt(8)]);
  expect(matched.spreadSkill.rootMeanSquaredError).toEqual([Math.sqrt(8)]);
  const tiny = computeEnsembleReliabilityOracle(
    getReliabilityCellFixture([[0], [0]], [2 ** -80]),
    settings
  );
  expect(tiny.spreadSkill.rootMeanSquaredError).toEqual([2 ** -80]);
  const edges = computeEnsembleReliabilityOracle(
    getSpreadEdgeEnsembleReliabilityFixture(),
    settings
  );
  expect(edges.spreadSkill.cellCount).toEqual([0, 0, 1, 2]);
  const shifted = computeEnsembleReliabilityOracle(
    getLocationShiftEnsembleReliabilityFixture(),
    settings
  );
  expect(shifted.rankHistogram).toEqual([75, 0, 0]);
  expect(shifted.chiSquareStatistic).toEqual([150]);
  expect(shifted.status.verdict).toBe(ENSEMBLE_RELIABILITY_VERDICT.otherMiscalibration);
});
