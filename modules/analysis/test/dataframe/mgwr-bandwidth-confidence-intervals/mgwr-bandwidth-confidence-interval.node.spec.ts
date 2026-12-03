// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getGPUMGWRBandwidthConfidenceIntervalParameterValues,
  type GPUMGWRBandwidthConfidenceInterval
} from '../../../src/gpu-spatial-analysis/spatial-regression/mgwr-bandwidth-confidence-intervals/index';
import {getMGWRBandwidthConfidenceBounds} from '../../../src/gpu-spatial-analysis/spatial-regression/mgwr-bandwidth-confidence-intervals/mgwr-bandwidth-confidence-interval-on-cpu';
import {computeMultiscaleGeographicallyWeightedRegressionOnCPU} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-multiscale-geographically-weighted-regression-operation';
import {
  GPUMultiscaleGeographicallyWeightedRegression,
  type GPUMultiscaleGeographicallyWeightedRegressionProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  getReferenceBandwidthBounds,
  getTwoClusterInterceptEvaluations,
  LOCAL_BANDWIDTH,
  makeTwoClusterInput,
  makeWeightedBandwidthEvaluations,
  ROW_COUNT,
  SHARED_BANDWIDTH
} from './mgwr-bandwidth-confidence-interval-oracle';

const CONTRIBUTOR_ID = 'multiscale-geographically-weighted-regression';

function withProps(
  check: (
    graph: GPUCommandGraph,
    props: GPUMultiscaleGeographicallyWeightedRegressionProps,
    interval: GPUMGWRBandwidthConfidenceInterval
  ) => void
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const interval: GPUMGWRBandwidthConfidenceInterval = {
      parameters: createTransientView(graph, 'level', 'float32', 1),
      output: {
        bounds: createTransientView(graph, 'bounds', 'float32x2', 2),
        validity: createTransientView(graph, 'validity', 'uint32', 2)
      }
    };
    check(
      graph,
      {
        positions: createTransientView(graph, 'positions', 'float32x2', ROW_COUNT),
        predictors: createTransientView(graph, 'predictors', 'float32', ROW_COUNT),
        response: createTransientView(graph, 'response', 'float32', ROW_COUNT),
        parameters: createTransientView(graph, 'parameters', 'float32', 3),
        bandwidthCandidates: createTransientView(graph, 'candidates', 'float32', 4),
        bandwidthCandidateCount: 2,
        bandwidthSelection: {criterion: 'AICc'},
        bandwidthConfidenceInterval: interval,
        predictorCount: 1,
        maximumIterations: 2,
        output: {
          coefficients: createTransientView(graph, 'coefficients', 'float32', ROW_COUNT * 2),
          fitted: createTransientView(graph, 'fitted', 'float32', ROW_COUNT),
          status: {
            codes: createTransientView(graph, 'codes', 'uint32', ROW_COUNT),
            iterationCount: createTransientView(graph, 'iterations', 'uint32', 1)
          }
        }
      },
      interval
    );
  } finally {
    device.destroy();
  }
}

it('validates the float32 confidence level packer', () => {
  expect(getGPUMGWRBandwidthConfidenceIntervalParameterValues()).toEqual(Float32Array.of(0.95));
  expect(getGPUMGWRBandwidthConfidenceIntervalParameterValues(1)).toEqual(Float32Array.of(1));
  for (const level of [0, -0.1, 1.1, NaN, Infinity, Number.MIN_VALUE]) {
    expect(() => getGPUMGWRBandwidthConfidenceIntervalParameterValues(level)).toThrow(
      `${CONTRIBUTOR_ID} bandwidthConfidenceInterval confidenceLevel must be finite in (0, 1] and positive in float32`
    );
  }
});

it('names missing candidates, unsupported scores, invalid view formats and invalid lengths', () => {
  withProps((graph, props, interval) => {
    for (const options of [
      {
        bandwidthCandidates: undefined,
        bandwidthCandidateCount: undefined,
        bandwidthSelection: undefined
      },
      {bandwidthSelection: {criterion: 'leave-one-out' as const}},
      {bandwidthSelection: undefined}
    ]) {
      expect(
        () => new GPUMultiscaleGeographicallyWeightedRegression({...props, ...options})
      ).toThrow(
        `${CONTRIBUTOR_ID} bandwidthConfidenceInterval requires bandwidthCandidates and bandwidthSelection.criterion AICc`
      );
    }
    expect(
      () =>
        new GPUMultiscaleGeographicallyWeightedRegression({
          ...props,
          bandwidthConfidenceInterval: {output: undefined as never}
        })
    ).toThrow(
      `${CONTRIBUTOR_ID} bandwidthConfidenceInterval.output requires bounds and validity views`
    );
    const scalar = createTransientView(graph, 'scalar', 'float32', 2);
    const word = createTransientView(graph, 'word', 'uint32', 1);
    const shortBounds = createTransientView(graph, 'short-bounds', 'float32x2', 1);
    for (const [override, message] of [
      [{parameters: word as never}, 'parameters must be packed, uint32-aligned float32 GPU data'],
      [{parameters: scalar}, 'parameters.length must be an integer in [1, 1]'],
      [
        {output: {...interval.output, bounds: scalar as never}},
        'output.bounds must be packed, uint32-aligned float32x2 GPU data'
      ],
      [
        {output: {...interval.output, bounds: shortBounds}},
        'output.bounds.length must be an integer in [2, 2]'
      ],
      [
        {output: {...interval.output, validity: scalar as never}},
        'output.validity must be packed, uint32-aligned uint32 GPU data'
      ],
      [
        {output: {...interval.output, validity: word}},
        'output.validity.length must be an integer in [2, 2]'
      ]
    ] as const) {
      expect(
        () =>
          new GPUMultiscaleGeographicallyWeightedRegression({
            ...props,
            bandwidthConfidenceInterval: {...interval, ...override}
          })
      ).toThrow(`${CONTRIBUTOR_ID} bandwidthConfidenceInterval.${message}`);
    }
  });
});

it('rejects interval outputs that overlap existing outputs or share an input buffer', () => {
  withProps((graph, props, interval) => {
    const codes = graph.createDataView(props.output.status.codes.buffer, {
      format: 'uint32',
      length: 2
    });
    const positions = graph.createDataView(props.positions.buffer, {
      format: 'float32x2',
      length: 2
    });
    const partialResponses = createTransientView(
      graph,
      'partial-responses',
      'float32',
      ROW_COUNT * 2
    );
    const overlappingLevel = graph.createDataView(partialResponses.buffer, {
      format: 'float32',
      length: 1
    });
    expect(
      () =>
        new GPUMultiscaleGeographicallyWeightedRegression({
          ...props,
          bandwidthConfidenceInterval: {...interval, output: {...interval.output, validity: codes}}
        })
    ).toThrow(
      `${CONTRIBUTOR_ID} status and bandwidthConfidenceInterval.output.validity logical writable byte ranges must not overlap`
    );
    expect(
      () =>
        new GPUMultiscaleGeographicallyWeightedRegression({
          ...props,
          bandwidthConfidenceInterval: {
            ...interval,
            output: {...interval.output, bounds: positions}
          }
        })
    ).toThrow(
      `${CONTRIBUTOR_ID} outputs must not share buffers with inputs: bandwidthConfidenceInterval.output.bounds conflicts with positions`
    );
    expect(
      () =>
        new GPUMultiscaleGeographicallyWeightedRegression({
          ...props,
          output: {...props.output, partialResponses},
          bandwidthConfidenceInterval: {...interval, parameters: overlappingLevel}
        })
    ).toThrow(
      `${CONTRIBUTOR_ID} outputs must not share buffers with inputs: partialResponses conflicts with bandwidthConfidenceInterval.parameters`
    );
  });
});

it('snapshots ports and adds one capture per column and sweep plus one bounded rank pass', () => {
  const selection = {
    criterion: 'AICc',
    searchMethod: 'golden-section',
    maximumSearchIterations: 4
  } as const;
  let baselineCount = 0;
  let baselineEstimate = 0;
  withProps((graph, props) => {
    const plain = new GPUMultiscaleGeographicallyWeightedRegression({
      ...props,
      bandwidthSelection: selection,
      bandwidthConfidenceInterval: undefined
    });
    baselineCount = plain.getCommandNodes(graph).length;
    baselineEstimate = plain.estimatedCommandNodeCount;
  });
  withProps((graph, props, interval) => {
    const enabled = new GPUMultiscaleGeographicallyWeightedRegression({
      ...props,
      bandwidthSelection: selection
    });
    const originalBounds = interval.output.bounds;
    interval.output.bounds = createTransientView(graph, 'replacement', 'float32x2', 1);
    expect(enabled.props.bandwidthConfidenceInterval?.output.bounds).toBe(originalBounds);
    expect(enabled.estimatedCommandNodeCount - baselineEstimate).toBe(5);
    const nodes = enabled.getCommandNodes(graph);
    expect(nodes.length - baselineCount).toBe(5);
    expect(nodes.length).toBeLessThanOrEqual(enabled.estimatedCommandNodeCount);
    const sources = getGPUCommandNodeKernelSources(nodes);
    for (const capture of nodes.filter(node => node.id.endsWith('-capture-interval'))) {
      expect(capture).toMatchObject({condition: {source: 'gpu', mode: 'indirect'}});
    }
    const initialization = sources.find(source => source.id.endsWith('-initialize'))!;
    expect(initialization.source).toContain('dispatch[dispatchOffset + 0u] = 1u');
    const convergence = sources.find(source => source.id.endsWith('-convergence-decide-0'))!;
    expect(convergence.source).toContain(
      'state[stateOffset] = 0u; dispatch[dispatchOffset + 0u] = 0u'
    );
    const captures = sources.filter(source => source.id.endsWith('-capture-interval'));
    expect(captures).toHaveLength(4);
    expect(captures[0].source).toContain('index * 3u');
    expect(captures[1].source).toContain('evaluationsOffset + 12u + index * 2u');
    const publication = sources.find(source =>
      source.id.endsWith('-bandwidth-confidence-interval')
    )!;
    expect(publication.source).toContain('ranked: array<vec2<f32>, 6>');
    expect(new WgslReflect(publication.source).storage).toHaveLength(6);
    expect(new WgslReflect(captures[0].source).storage).toHaveLength(2);
  });
});

it('ranks by score, includes the crossing model, and counts each valid distance once', () => {
  // Relative weights for 40, 60, 20, 100 are 1, 0.5, 0.25, 0.125. The third model
  // crosses 0.9 and expands the lower bound, while the fourth adds an excluded upper extreme.
  const fixture = makeWeightedBandwidthEvaluations();
  const evaluations = fixture.map(([bandwidth, score]) => ({bandwidth, score}));
  const reference = getReferenceBandwidthBounds(fixture, 0.9);
  expect(reference).toEqual([20, 60]);
  expect(getMGWRBandwidthConfidenceBounds(evaluations, 0.9)).toEqual(reference);
  expect(getMGWRBandwidthConfidenceBounds(evaluations, 0.75)).toEqual([40, 60]);
  expect(getMGWRBandwidthConfidenceBounds(evaluations, 1)).toEqual([20, 100]);
  expect(
    getMGWRBandwidthConfidenceBounds(
      [
        {bandwidth: 2, score: -1e300},
        {bandwidth: 3, score: 1e300}
      ],
      1
    )
  ).toEqual([2, 3]);
  expect(getMGWRBandwidthConfidenceBounds([{bandwidth: 1, score: Infinity}], 0.95)).toBeUndefined();
});

it('includes the selected bandwidth ahead of equal-score candidates at default coverage', () => {
  const evaluations = Array.from({length: 32}, (_, index) => ({bandwidth: 32 - index, score: 100}));
  expect(getMGWRBandwidthConfidenceBounds(evaluations, 0.95, 32)).toEqual([1, 32]);
});

it('uses the last completed sweep in the CPU twin and leaves the fit bit-identical', () => {
  const input = {
    ...makeTwoClusterInput(),
    bandwidthConfidenceIntervalParameters: Float32Array.of(0.8)
  };
  const options = {
    predictorCount: 1,
    kernel: 'bisquare' as const,
    bandwidthCandidateCount: 2,
    bandwidthSelection: {criterion: 'AICc' as const}
  };
  for (const sweep of [1, 2] as const) {
    const result = computeMultiscaleGeographicallyWeightedRegressionOnCPU(input, {
      ...options,
      maximumIterations: sweep,
      computeBandwidthConfidenceInterval: true
    });
    const baseline = computeMultiscaleGeographicallyWeightedRegressionOnCPU(input, {
      ...options,
      maximumIterations: sweep
    });
    const {bandwidthConfidenceInterval, ...fit} = result;
    expect(fit).toEqual(baseline);
    const expected = getReferenceBandwidthBounds(getTwoClusterInterceptEvaluations(sweep), 0.8);
    const best = sweep === 1 ? SHARED_BANDWIDTH : LOCAL_BANDWIDTH;
    expect(expected).toEqual([best, best]);
    expect(bandwidthConfidenceInterval?.bounds).toEqual(Float32Array.of(...expected, 1, 1));
    expect(bandwidthConfidenceInterval?.validity).toEqual(Uint32Array.of(1, 1));
    expect(result.iterationCount).toEqual(Uint32Array.of(sweep));
    expect(result.codes).toEqual(new Uint32Array(ROW_COUNT).fill(3));
  }
});

it('validates the CPU parameter shape and marks an unusable level without changing fit status', () => {
  const input = makeTwoClusterInput();
  const options = {
    predictorCount: 1,
    kernel: 'bisquare' as const,
    bandwidthCandidateCount: 2,
    bandwidthSelection: {criterion: 'AICc' as const},
    maximumIterations: 1,
    computeBandwidthConfidenceInterval: true
  };
  expect(() =>
    computeMultiscaleGeographicallyWeightedRegressionOnCPU(
      {...input, bandwidthConfidenceIntervalParameters: new Float32Array(0)},
      options
    )
  ).toThrow(
    'computeMultiscaleGeographicallyWeightedRegressionOnCPU bandwidthConfidenceIntervalParameters.length must be an integer in [1, 1]'
  );
  const result = computeMultiscaleGeographicallyWeightedRegressionOnCPU(
    {...input, bandwidthConfidenceIntervalParameters: Float32Array.of(NaN)},
    options
  );
  expect(result.bandwidthConfidenceInterval?.bounds).toEqual(new Float32Array(4).fill(NaN));
  expect(result.bandwidthConfidenceInterval?.validity).toEqual(new Uint32Array(2));
  expect(result.codes).toEqual(new Uint32Array(ROW_COUNT).fill(3));
});
