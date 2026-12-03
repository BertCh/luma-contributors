// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_PLANAR_SPATIAL_CONTEXT,
  type GPUSpatialContext
} from '../../../src/analysis-core/contracts/spatial-context';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  computePointPatternEnvelopeOnCPU,
  CPUPointPatternEnvelopeOperation,
  type CPUPointPatternEnvelopeOptions
} from '../../../src/gpu-spatial-analysis/point-process/cpu-point-pattern-envelope-operation';
import {
  GPUInhomogeneousPointPattern,
  type GPUInhomogeneousPointPatternProps
} from '../../../src/gpu-spatial-analysis/point-process/gpu-inhomogeneous-point-pattern';
import {
  GPUPointPatternEnvelope,
  type GPUPointPatternEnvelopeProps
} from '../../../src/gpu-spatial-analysis/point-process/gpu-point-pattern-envelope';
import {
  GPUPointPatternEnvelopeOperation,
  type PointPatternEnvelopeOperationProps
} from '../../../src/gpu-spatial-analysis/point-process/gpu-point-pattern-envelope-operation';
import {GPUStudyWindowPreparation} from '../../../src/gpu-spatial-analysis/study-window/gpu-study-window-preparation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  ADJACENT_RADII_FIXTURE,
  BOUNDARY_CASES,
  computeIsotropicPatternOracle,
  computeRankLengthOracle,
  getRankLengthFixture,
  RECTANGLE_WINDOW,
  ROUNDED_DISTANCE_FIXTURE,
  WINDOW_WITH_HOLE
} from './point-pattern-refinements-oracle';

const RANK_LENGTH_OPTIONS = {
  statistic: 'extreme-rank',
  rankTieBreaker: 'extreme-rank-length',
  significanceLevel: 0.6,
  nullModel: 'exchangeable fixture',
  fittedParameters: 'none'
} satisfies CPUPointPatternEnvelopeOptions;

function createInhomogeneousProps(
  graph: GPUCommandGraph,
  windowContext?: GPUSpatialContext
): GPUInhomogeneousPointPatternProps {
  const studyWindow = new GPUStudyWindowPreparation({
    spatialContext: windowContext,
    positions: createTransientView(graph, 'window-positions', 'float32x2', 5),
    ringOffsets: createTransientView(graph, 'rings', 'uint32', 2),
    polygonOffsets: createTransientView(graph, 'polygons', 'uint32', 2),
    featureOffsets: createTransientView(graph, 'features', 'uint32', 2),
    samplingGrid: [8, 8]
  });
  graph.add(studyWindow);
  return {
    studyWindow,
    suppliedIntensity: createTransientView(graph, 'lambda', 'float32', 2),
    positions: createTransientView(graph, 'positions', 'float32x2', 2),
    radii: createTransientView(graph, 'radii', 'float32', 3),
    edgeCorrection: 'isotropic',
    output: {
      intensity: createTransientView(graph, 'intensity', 'float32', 2),
      k: createTransientView(graph, 'k', 'float32', 3),
      pairCorrelation: createTransientView(graph, 'correlation', 'float32', 3),
      status: createTransientView(graph, 'status', 'uint32', 3)
    }
  };
}

it('PP01 includes both directed arc fractions, area, radius equality and annular differencing', () => {
  const result = computeIsotropicPatternOracle({
    window: RECTANGLE_WINDOW,
    positions: [
      [1, 5],
      [3, 5],
      [-1, 5]
    ],
    intensity: [2, 4, NaN],
    radii: [1, 2, 3]
  });
  // At separation 2, the left edge removes 120 degrees around (1,5) and none around (3,5).
  const expected = (3 / 2 + 1) / (100 * 2 * 4);
  expect(result.status).toEqual([0, 0, 0]);
  expect(result.intensity).toEqual([2, 4, NaN]);
  expect(result.k[0]).toBe(0);
  expect(result.k[1]).toBeCloseTo(expected, 13);
  expect(result.k[2]).toBe(result.k[1]);
  expect(result.pairCorrelation[1]).toBeCloseTo(expected / (3 * Math.PI), 13);
  expect(result.pairCorrelation[2]).toBe(0);
});

it('PP01 accounts for a hole and retains distinct coincident events', () => {
  const hole = computeIsotropicPatternOracle({
    window: WINDOW_WITH_HOLE,
    positions: [
      [3, 5],
      [3, 7]
    ],
    intensity: [2, 4],
    radii: [2]
  });
  // The hole removes 60 degrees about the first centre and 30 about the second.
  expect(hole.k[0]).toBeCloseTo((6 / 5 + 12 / 11) / (96 * 2 * 4), 13);
  const coincident = computeIsotropicPatternOracle({
    window: WINDOW_WITH_HOLE,
    positions: [
      [3, 5],
      [3, 5]
    ],
    intensity: [2, 4],
    radii: [1, 2]
  });
  expect(coincident.k).toEqual([2 / (96 * 2 * 4), 2 / (96 * 2 * 4)]);
  expect(coincident.pairCorrelation[1]).toBe(0);
});

it('PP01 counts only the eligible annulus for rounded distance and exact equality', () => {
  const rounded = computeIsotropicPatternOracle(ROUNDED_DISTANCE_FIXTURE);
  expect(Math.fround(Math.sqrt(1 + 2 ** -26))).toBe(1);
  expect(rounded.k).toEqual([0, 2 / 100]);
  const adjacent = computeIsotropicPatternOracle(ADJACENT_RADII_FIXTURE);
  expect(adjacent.k).toEqual([0, 2 / 100]);
  const trueSquaredRadiusDifference = 3 * 2 ** -23 - 2 ** -46;
  expect(adjacent.pairCorrelation[1]).toBeCloseTo(
    0.02 / (Math.PI * trueSquaredRadiusDifference),
    10
  );
});

for (const {name, fixture, boundaryIncluded, k} of BOUNDARY_CASES) {
  it(`PP01 oracle classifies a point on the ${name} by the window's boundary rule`, () => {
    const result = computeIsotropicPatternOracle(fixture);
    expect(result.intensity[0]).toBe(boundaryIncluded ? 1 : NaN);
    expect(result.status).toEqual([Number.isNaN(k) ? 2 : 0]);
    if (Number.isNaN(k)) expect(result.k[0]).toBeNaN();
    else expect(result.k[0]).toBeCloseTo(k, 13);
  });
}

it('PP01 validates the correction and keeps smoothed pair correlation translation-only', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createInhomogeneousProps(graph);
    expect(
      () =>
        new GPUInhomogeneousPointPattern({
          ...props,
          edgeCorrection: 'rotation' as GPUInhomogeneousPointPatternProps['edgeCorrection']
        })
    ).toThrow(
      "inhomogeneous-point-pattern edgeCorrection must be 'border', 'translation' or 'isotropic'"
    );
    expect(
      () =>
        new GPUInhomogeneousPointPattern({
          ...props,
          pairCorrelation: {kernel: 'epanechnikov', bandwidth: 1}
        })
    ).toThrow(
      "inhomogeneous-point-pattern pairCorrelation needs edgeCorrection 'translation' and the 'epanechnikov' kernel"
    );
    expect(() => new GPUInhomogeneousPointPattern({...props, maximumPairCount: 0})).toThrow(
      'inhomogeneous-point-pattern maximumPairCount must be an integer of at least rows * (rows - 1) / 2'
    );
    const contributor = new GPUInhomogeneousPointPattern(props);
    props.edgeCorrection = 'border';
    recordWGSLKernelNodes(graph);
    const nodes = contributor.getCommandNodes(graph);
    const geometry = getWGSLKernelNodeRecord(graph, `${contributor.id}-isotropic-weights`);
    expect(geometry?.invocationCount).toBe(1);
    expect(geometry?.source).toContain('getStudyWindowCircleFraction(first, separation)');
    expect(geometry?.source).toContain('getStudyWindowCircleFraction(second, separation)');
    expect(geometry?.source).toContain('spatialInteger(first.x)');
    expect(geometry?.source).toContain('pairs[pairsOffset + 2u * index] = f32(lowerRadius)');
    expect(nodes.some(node => node.id.endsWith('-isotropic-annular'))).toBe(true);
  } finally {
    device.destroy();
  }
});

it('PP01 refuses explicitly different event and polygon frame IDs at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const windowContext: GPUSpatialContext = {
      ...GPU_PLANAR_SPATIAL_CONTEXT,
      frame: {kind: 'local-azimuthal-equidistant', id: 'window-origin', origin: [0, 0]}
    };
    const props = createInhomogeneousProps(graph, windowContext);
    expect(
      () => new GPUInhomogeneousPointPattern({...props, spatialContext: windowContext})
    ).not.toThrow();
    expect(
      () =>
        new GPUInhomogeneousPointPattern({
          ...props,
          spatialContext: {
            ...windowContext,
            frame: {kind: 'local-azimuthal-equidistant', id: 'event-origin', origin: [1, 0]}
          }
        })
    ).toThrow(
      'inhomogeneous-point-pattern studyWindow incompatible spatial contexts: planar frames differ (window-origin and event-origin)'
    );
  } finally {
    device.destroy();
  }
});

it('PP02 breaks a tie at the fourth sorted rank and retains equal full vectors as a group', () => {
  const input = getRankLengthFixture(2);
  const oracle = computeRankLengthOracle(input.observed, input.simulations, 0.6);
  expect([...oracle.statistics]).toEqual([1, Math.fround(0.6), Math.fround(0.2), 4]);
  expect([...oracle.pValueInterval]).toEqual([Math.fround(0.4), Math.fround(0.6)]);
  expect([...oracle.lower]).toEqual([0, 1, 1, 1]);
  expect([...oracle.upper]).toEqual([4, 3, 2, 2]);
  expect(computePointPatternEnvelopeOnCPU(input, RANK_LENGTH_OPTIONS)).toEqual(oracle);
  const legacy = computePointPatternEnvelopeOnCPU(input, {
    ...RANK_LENGTH_OPTIONS,
    rankTieBreaker: undefined
  });
  expect([...legacy.pValueInterval]).toEqual([0, 1]);
  expect([...legacy.lower]).toEqual([0, 0, 0, 0]);
  expect([...legacy.upper]).toEqual([4, 4, 4, 4]);

  const tiedInput = getRankLengthFixture(0);
  const tied = computePointPatternEnvelopeOnCPU(tiedInput, {
    ...RANK_LENGTH_OPTIONS,
    significanceLevel: 0.8
  });
  expect([...tied.pValueInterval]).toEqual([Math.fround(0.6), 1]);
  expect([...tied.lower]).toEqual([0, 1, 1, 1]);
  expect([...tied.upper]).toEqual([4, 3, 2, 2]);
});

it('PP02 validates the new option across direct and graph-value entry points', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props: GPUPointPatternEnvelopeProps = {
      ...RANK_LENGTH_OPTIONS,
      observed: createTransientView(graph, 'observed', 'float32', 4),
      simulations: createTransientView(graph, 'simulations', 'float32', 16),
      output: {
        lower: createTransientView(graph, 'lower', 'float32', 4),
        upper: createTransientView(graph, 'upper', 'float32', 4),
        statistics: createTransientView(graph, 'statistics', 'float32', 4),
        status: createTransientView(graph, 'status', 'uint32', 1)
      }
    };
    const named: PointPatternEnvelopeOperationProps = {
      ...RANK_LENGTH_OPTIONS,
      observed: 'observed',
      simulations: 'simulations',
      curveRowCount: 4,
      output: {lower: 'lower', upper: 'upper', statistics: 'statistics', status: 'status'}
    };
    const invalidTieBreaker = 'arbitrary' as GPUPointPatternEnvelopeProps['rankTieBreaker'];
    const invalidMessage =
      "point-pattern-envelope rankTieBreaker must be 'extreme-rank-length' when provided";
    const wrongMode = "point-pattern-envelope rankTieBreaker needs statistic 'extreme-rank'";
    const invalidLevel = 'point-pattern-envelope significanceLevel must lie in (0, 1)';
    expect(
      () => new GPUPointPatternEnvelope({...props, rankTieBreaker: invalidTieBreaker})
    ).toThrow(invalidMessage);
    expect(() => new GPUPointPatternEnvelope({...props, statistic: 'maximum-deviation'})).toThrow(
      wrongMode
    );
    for (const Operation of [GPUPointPatternEnvelopeOperation, CPUPointPatternEnvelopeOperation]) {
      expect(() => new Operation({...named, rankTieBreaker: invalidTieBreaker})).toThrow(
        invalidMessage
      );
      expect(() => new Operation({...named, statistic: 'maximum-deviation'})).toThrow(wrongMode);
      expect(() => new Operation({...named, significanceLevel: 1})).toThrow(invalidLevel);
    }
    expect(() =>
      computePointPatternEnvelopeOnCPU(getRankLengthFixture(0), {
        ...RANK_LENGTH_OPTIONS,
        rankTieBreaker: invalidTieBreaker
      })
    ).toThrow(invalidMessage);
    expect(() => new GPUPointPatternEnvelope({...props, significanceLevel: 1})).toThrow(
      invalidLevel
    );
    expect(
      () =>
        new GPUPointPatternEnvelope({
          ...props,
          observed: createTransientView(graph, 'large-observed', 'float32', 4096),
          simulations: createTransientView(graph, 'large-simulations', 'float32', 4096 * 64),
          output: {
            ...props.output,
            lower: createTransientView(graph, 'large-lower', 'float32', 4096),
            upper: createTransientView(graph, 'large-upper', 'float32', 4096)
          }
        })
    ).toThrow(
      'point-pattern-envelope (simulationCount + 1)^2 * observed rows must not exceed 16777216'
    );

    const contributor = new GPUPointPatternEnvelope(props);
    props.rankTieBreaker = undefined;
    recordWGSLKernelNodes(graph);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const pointwise = getWGSLKernelNodeRecord(graph, `${contributor.id}-rank-length-pointwise`);
    expect(pointwise?.invocationCount).toBe(20);
    expect(pointwise?.source).toContain('2u * min(less, greater) + equal + 1u');
    expect(pointwise?.source).toContain('getOrderedKey(bitcast<f32>(canonicalBits))');
    expect(nodes.some(node => node.id.includes('-rank-length-sort-'))).toBe(true);
  } finally {
    device.destroy();
  }
});

it('PP02 orders finite negative ordinates by value', () => {
  const input = {observed: Float32Array.of(-1), simulations: Float32Array.of(-2, 1)};
  const oracle = computeRankLengthOracle(input.observed, input.simulations, 2 / 3);
  expect([...oracle.statistics]).toEqual([2, 1, Math.fround(1 / 3), 2]);
  expect([...oracle.pValueInterval]).toEqual([Math.fround(2 / 3), 1]);
  expect([...oracle.lower]).toEqual([-1]);
  expect([...oracle.upper]).toEqual([-1]);
  expect(
    computePointPatternEnvelopeOnCPU(input, {
      ...RANK_LENGTH_OPTIONS,
      significanceLevel: 2 / 3
    })
  ).toEqual(oracle);
});
