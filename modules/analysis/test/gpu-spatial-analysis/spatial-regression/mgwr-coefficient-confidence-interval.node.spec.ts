// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  computeMultiscaleGeographicallyWeightedRegressionOnCPU,
  CPUMultiscaleGeographicallyWeightedRegressionOperation
} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-multiscale-geographically-weighted-regression-operation';
import {
  GPUMultiscaleGeographicallyWeightedRegression,
  type GPUMultiscaleGeographicallyWeightedRegressionProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression';
import {GPUMultiscaleGeographicallyWeightedRegressionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression-operation';
import {getGPUMGWRCoefficientConfidenceIntervalParameterValues} from '../../../src/gpu-spatial-analysis/spatial-regression/mgwr-coefficient-confidence-intervals/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  createMGWRBetweenSweepResponse,
  createMGWRMissingResponseScene,
  createMGWRReselectionScene,
  getMGWRReselectionReferenceBounds,
  refitMGWRReselectionOnCPU
} from './mgwr-reselection-reference';

const ID = 'mgwr-coefficient-validation';

function createProps(graph: GPUCommandGraph, rowCount = 9) {
  let sequence = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) =>
    createTransientView(graph, `coefficient-confidence-${rowCount}-${sequence++}`, format, length);
  const responses = [
    view('float32', rowCount),
    view('float32', rowCount),
    view('float32', rowCount)
  ];
  const props = {
    id: ID,
    positions: view('float32x2', rowCount),
    predictors: view('float32', rowCount),
    predictorCount: 1,
    response: view('float32', rowCount),
    parameters: view('float32', 3),
    bandwidthCandidates: view('float32', 4),
    bandwidthCandidateCount: 2,
    bandwidthSelection: {criterion: 'AICc'},
    maximumIterations: 3,
    coefficientConfidenceInterval: {
      responses,
      parameters: view('float32', 1),
      output: {
        bounds: view('float32x2', rowCount * 2),
        validity: view('uint32', rowCount * 2),
        validCount: view('uint32', rowCount * 2),
        status: {iterationLimitReached: view('uint32', 1)}
      }
    },
    output: {
      coefficients: view('float32', rowCount * 2),
      fitted: view('float32', rowCount),
      status: {codes: view('uint32', rowCount), iterationCount: view('uint32', 1)}
    }
  } satisfies GPUMultiscaleGeographicallyWeightedRegressionProps;
  return {props, view, responses};
}

it('validates all coefficient interval ports and keeps caller output buffers disjoint', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props, responses, view} = createProps(graph);
    const interval = props.coefficientConfidenceInterval;
    const reject = (
      changes: Partial<GPUMultiscaleGeographicallyWeightedRegressionProps>,
      error: string
    ) =>
      expect(
        () => new GPUMultiscaleGeographicallyWeightedRegression({...props, ...changes})
      ).toThrow(new RegExp(`^${ID}.*${error}`));
    reject(
      {bandwidthCandidates: undefined},
      'coefficientConfidenceInterval requires bandwidthCandidates'
    );
    for (const count of [1, 33]) {
      reject(
        {
          coefficientConfidenceInterval: {
            ...interval,
            responses: new Array(count).fill(responses[0])
          }
        },
        'coefficientConfidenceInterval\\.responses\\.length.*\\[2, 32\\]'
      );
    }
    reject(
      {coefficientConfidenceInterval: {...interval, responses: undefined!}},
      'responses must be an array'
    );
    reject(
      {coefficientConfidenceInterval: {...interval, responses: [responses[0], view('float32', 8)]}},
      'responses\\[1\\]\\.length.*\\[9, 9\\]'
    );
    reject(
      {coefficientConfidenceInterval: {...interval, responses: [responses[0], undefined!]}},
      'responses\\[1\\] must be one packed view'
    );
    const wrongFormat = view('uint32', 9) as unknown as GraphDataView<'float32'>;
    reject(
      {coefficientConfidenceInterval: {...interval, responses: [responses[0], wrongFormat]}},
      'responses\\[1\\] must be packed, uint32-aligned float32 GPU data'
    );
    reject(
      {coefficientConfidenceInterval: {...interval, parameters: view('float32', 2)}},
      'parameters\\.length.*\\[1, 1\\]'
    );
    reject(
      {coefficientConfidenceInterval: {...interval, output: undefined!}},
      'output requires bounds'
    );
    reject(
      {
        coefficientConfidenceInterval: {
          ...interval,
          output: {...interval.output, status: undefined!}
        }
      },
      'output\\.status requires iterationLimitReached'
    );
    const unsupported = {...interval.output.status, converged: view('uint32', 1)};
    reject(
      {
        coefficientConfidenceInterval: {
          ...interval,
          output: {...interval.output, status: unsupported}
        }
      },
      'output\\.status\\.converged has no writer'
    );
    for (const [field, wrongSize] of [
      ['bounds', view('float32x2', 17)],
      ['validity', view('uint32', 17)],
      ['validCount', view('uint32', 17)]
    ] as const) {
      reject(
        {
          coefficientConfidenceInterval: {
            ...interval,
            output: {...interval.output, [field]: wrongSize}
          }
        },
        `output\\.${field}\\.length.*\\[18, 18\\]`
      );
    }
    const wrongBoundsFormat = view('float32', 18) as unknown as GraphDataView<'float32x2'>;
    reject(
      {
        coefficientConfidenceInterval: {
          ...interval,
          output: {...interval.output, bounds: wrongBoundsFormat}
        }
      },
      'output\\.bounds must be packed, uint32-aligned float32x2 GPU data'
    );
    reject(
      {
        coefficientConfidenceInterval: {
          ...interval,
          output: {...interval.output, status: {iterationLimitReached: view('uint32', 2)}}
        }
      },
      'output\\.status\\.iterationLimitReached\\.length.*\\[1, 1\\]'
    );
    reject(
      {
        coefficientConfidenceInterval: {
          ...interval,
          output: {...interval.output, validity: interval.output.validCount}
        }
      },
      'validity.*validCount.*must not overlap'
    );
    const overlappingInput = graph.createDataView(interval.output.bounds.buffer, {
      format: 'float32',
      length: 9
    });
    reject(
      {coefficientConfidenceInterval: {...interval, responses: [responses[0], overlappingInput]}},
      'output\\.bounds conflicts with coefficientConfidenceInterval\\.responses\\[1\\]'
    );
    reject(
      {
        maximumIterations: 32,
        bandwidthSelection: {
          criterion: 'AICc',
          searchMethod: 'golden-section',
          maximumSearchIterations: 64
        }
      },
      'estimated command node count.*32768'
    );
    const large = createProps(graph, 512).props;
    expect(
      () => new GPUMultiscaleGeographicallyWeightedRegression({...large, maximumIterations: 64})
    ).toThrow(new RegExp(`^${ID}.*coefficientConfidenceInterval work.*268435456`));
  } finally {
    device.destroy();
  }
});

function createMutatingIntervalStatus<Destination>(iterationLimitReached: Destination) {
  return {
    get iterationLimitReached() {
      Object.defineProperty(this, 'complete', {value: iterationLimitReached, enumerable: true});
      return iterationLimitReached;
    }
  };
}

const STATUS_MUTATION =
  /^mgwr-coefficient-validation.*coefficientConfidenceInterval\.output\.status\.complete was added or removed/;

it('preserves cross-realm interval status views and refuses a destination added during capture', () => {
  const device = createNullWebGPUDevice();
  try {
    const {props} = createProps(new GPUCommandGraph(device));
    const interval = props.coefficientConfidenceInterval;
    const {iterationLimitReached} = interval.output.status;
    const construct = (status: typeof interval.output.status) =>
      new GPUMultiscaleGeographicallyWeightedRegression({
        ...props,
        coefficientConfidenceInterval: {...interval, output: {...interval.output, status}}
      });
    const foreign = runInNewContext('({iterationLimitReached})', {
      iterationLimitReached
    }) as typeof interval.output.status;
    expect(
      construct(foreign).props.coefficientConfidenceInterval?.output.status.iterationLimitReached
    ).toBe(iterationLimitReached);
    expect(() => construct(createMutatingIntervalStatus(iterationLimitReached))).toThrow(
      STATUS_MUTATION
    );
  } finally {
    device.destroy();
  }
});

it('applies the writable status capture policy to GPU and CPU operation graph names', () => {
  for (const Operation of [
    GPUMultiscaleGeographicallyWeightedRegressionOperation,
    CPUMultiscaleGeographicallyWeightedRegressionOperation
  ]) {
    const construct = (status: {iterationLimitReached: string}) =>
      new Operation({
        id: ID,
        rowCount: 9,
        predictorCount: 1,
        positions: 'positions',
        predictors: 'predictors',
        response: 'response',
        parameters: 'parameters',
        bandwidthCandidates: 'candidates',
        bandwidthCandidateCount: 1,
        output: {
          coefficients: 'coefficients',
          fitted: 'fitted',
          status: {codes: 'codes', iterationCount: 'iterations'}
        },
        coefficientConfidenceInterval: {
          responses: ['first', 'second'],
          output: {bounds: 'bounds', validity: 'validity', validCount: 'validCount', status}
        }
      });
    const foreign = runInNewContext('({iterationLimitReached: "hitLimit"})') as {
      iterationLimitReached: string;
    };
    expect(() => construct(foreign)).not.toThrow();
    expect(() => construct(createMutatingIntervalStatus('hitLimit'))).toThrow(STATUS_MUTATION);
  }
});

it('snapshots draw ports and emits fresh backfits with a bounded percentile kernel', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const {props, responses} = createProps(graph);
    const firstResponse = responses[0];
    const bounds = props.coefficientConfidenceInterval.output.bounds;
    const producer = new GPUMultiscaleGeographicallyWeightedRegression(props);
    responses.reverse();
    props.coefficientConfidenceInterval.output.bounds = undefined!;
    expect(producer.props.coefficientConfidenceInterval?.responses[0]).toBe(firstResponse);
    expect(producer.props.coefficientConfidenceInterval?.output.bounds).toBe(bounds);
    const nodes = producer.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
    const sweepWork = /-(?:snapshot-\d+|prepare-\d+-\d+|sweep-\d+-column-\d+|convergence-\d+)$/;
    for (let draw = 0; draw < responses.length; draw++) {
      const prefix = `${ID}-coefficient-resample-${draw}`;
      const refitNodes = nodes.filter(node => node.id.startsWith(prefix));
      const ids = refitNodes.map(node => node.id);
      expect(ids).toContain(`${prefix}-initialize`);
      expect(ids).toContain(`${prefix}-parameters`);
      expect(ids.filter(id => /selection-\d+-\d+-publish$/.test(id))).toHaveLength(6);
      expect(ids.at(-1)).toBe(`${prefix}-capture`);
      const dispatched = refitNodes.filter(node => sweepWork.test(node.id));
      expect(dispatched).toHaveLength(18);
      for (const node of dispatched) {
        expect(node.condition, node.id).toMatchObject({source: 'gpu', mode: 'indirect'});
      }
      const decision = getWGSLKernelNodeRecord(graph, `${prefix}-convergence-decide-0`);
      expect(decision?.indirect).toBe(false);
      expect(decision?.body).toMatch(
        /maximumChange <= tolerance.*state\[stateOffset\] = 0u; dispatch\[dispatchOffset \+ 0u\] = 0u; dispatch\[dispatchOffset \+ 3u\] = 0u; dispatch\[dispatchOffset \+ 6u\] = 0u;/
      );
      expect(refitNodes.find(node => node.id === `${prefix}-capture`)?.condition).toBeUndefined();
    }
    for (const node of nodes.filter(
      node => !node.id.includes('-resample-') && sweepWork.test(node.id)
    ))
      expect(node.condition, node.id).toBeUndefined();
    const recorded = getGPUCommandNodeKernelSources(
      nodes.filter(node =>
        /(?:resample-\d+-capture|coefficient-confidence-interval)$/.test(node.id)
      )
    );
    expect(recorded).toHaveLength(4);
    for (const kernel of recorded)
      expect(new WgslReflect(kernel.source).storage.length).toBeLessThanOrEqual(8);
    expect(recorded.at(-1)!.source).toContain('var sorted: array<f32, 3>');
    expect(recorded.at(-1)!.source).toContain('count != 3u');
  } finally {
    device.destroy();
  }
});

it('snapshots the response entries before an output getter can shorten their array', () => {
  const device = createNullWebGPUDevice();
  try {
    const {props, responses} = createProps(new GPUCommandGraph(device));
    const interval = props.coefficientConfidenceInterval;
    const originalResponses = responses.slice(0, 2);
    const callerResponses = [...originalResponses];
    const producer = new GPUMultiscaleGeographicallyWeightedRegression({
      ...props,
      coefficientConfidenceInterval: {
        ...interval,
        responses: callerResponses,
        output: {
          ...interval.output,
          get bounds() {
            callerResponses.pop();
            return interval.output.bounds;
          }
        }
      }
    });
    expect(callerResponses).toHaveLength(1);
    expect(producer.props.coefficientConfidenceInterval?.responses).toEqual(originalResponses);
  } finally {
    device.destroy();
  }
});

it('packs the confidence level in (0, 1], including the full-range endpoint', () => {
  const pack = getGPUMGWRCoefficientConfidenceIntervalParameterValues;
  expect(pack()[0]).toBe(Math.fround(0.95));
  expect(pack(1)[0]).toBe(1);
  for (const invalid of [0, Number.MIN_VALUE, -0.5, 1.01, NaN, Infinity])
    expect(() => pack(invalid)).toThrow(
      /^multiscale-geographically-weighted-regression.*coefficientConfidenceInterval confidenceLevel.*\(0, 1\]/
    );
});

it('exchanges preferred bandwidths and refits the coupled components before taking percentiles', () => {
  const scene = createMGWRReselectionScene();
  const draws = scene.responses.map(response => refitMGWRReselectionOnCPU(scene, response));
  expect(draws.map(draw => draw.selectedBandwidths)).toEqual([
    [1, 4],
    [4, 1],
    [1, 4]
  ]);
  expect(draws.every(draw => draw.converged)).toBe(true);
  const firstSweep = refitMGWRReselectionOnCPU(scene, scene.responses[1], {maximumIterations: 1});
  expect(firstSweep.converged).toBe(false);
  expect(Math.abs(firstSweep.coefficients[1] - draws[1].coefficients[1])).toBeGreaterThan(0.02);
  const frozen = refitMGWRReselectionOnCPU(scene, scene.responses[1], {fixedBandwidths: [1, 4]});
  expect(Math.abs(frozen.coefficients[1] - draws[1].coefficients[1])).toBeGreaterThan(4);

  const expected = getMGWRReselectionReferenceBounds(
    draws.map(draw => draw.coefficients),
    0.5
  );
  // True surfaces at the two locations: (8,3), (-2,8), (0,-1) and (-8,3), (-2,-8), (-8,-1).
  for (const [row, closedForm] of [
    [0, [-1, 4, 1, 5.5]],
    [4, [-8, -5, -4.5, 1]]
  ] as const)
    closedForm.forEach((value, index) => expect(expected[4 * row + index]).toBeCloseTo(value, 4));

  const fitInput = {...scene, response: scene.responses[0]};
  const options = {
    kernel: 'bisquare',
    predictorCount: 1,
    bandwidthSelection: {criterion: 'AICc'},
    bandwidthCandidateCount: 2,
    maximumIterations: 8,
    computeBandwidthConfidenceInterval: true
  } as const;
  const ordinary = computeMultiscaleGeographicallyWeightedRegressionOnCPU(fitInput, options);
  const {coefficientConfidenceInterval: interval, ...fit} =
    computeMultiscaleGeographicallyWeightedRegressionOnCPU(
      {
        ...fitInput,
        coefficientConfidenceInterval: {
          responses: scene.responses,
          parameters: Float32Array.of(0.5)
        }
      },
      options
    );
  expect(fit).toEqual(ordinary);
  expect(interval!.validCount).toEqual(
    Uint32Array.from({length: 18}, (_, index) => (index < 16 ? 3 : 0))
  );
  expect(interval!.validity).toEqual(
    Uint32Array.from({length: 18}, (_, index) => Number(index < 16))
  );
  expect(interval!.status.iterationLimitReached[0]).toBe(0);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) expect(interval!.bounds[index]).toBeNaN();
    else expect(interval!.bounds[index]).toBeCloseTo(value, 5);
  });
});

it('reselects after the initial sweep and changes the upper intercept percentile', () => {
  const scene = createMGWRReselectionScene();
  const response = createMGWRBetweenSweepResponse(scene);
  const switched = refitMGWRReselectionOnCPU(scene, response);
  expect(switched.converged).toBe(true);
  // In sweep one the slope variation dominates the intercept score. After removing it,
  // the two sites prefer separate intercepts, and the slope keeps its narrow bandwidth.
  expect(switched.bandwidthHistory.slice(0, 2)).toEqual([
    [4, 1],
    [1, 1]
  ]);
  expect(switched.selectedBandwidths).toEqual([1, 1]);
  const frozen = refitMGWRReselectionOnCPU(scene, response, {
    fixedBandwidths: switched.bandwidthHistory[0]
  });
  const responses = [scene.responses[0], scene.responses[1], response];
  const otherDraws = responses
    .slice(0, 2)
    .map(draw => refitMGWRReselectionOnCPU(scene, draw).coefficients);
  const expected = getMGWRReselectionReferenceBounds([...otherDraws, switched.coefficients], 0.5);
  const frozenBounds = getMGWRReselectionReferenceBounds([...otherDraws, frozen.coefficients], 0.5);
  expect(expected[1]).toBeCloseTo(5, 4);
  expect(expected[1] - frozenBounds[1]).toBeGreaterThan(0.6);

  const result = computeMultiscaleGeographicallyWeightedRegressionOnCPU(
    {
      ...scene,
      response: scene.responses[0],
      coefficientConfidenceInterval: {responses, parameters: Float32Array.of(0.5)}
    },
    {
      kernel: 'bisquare',
      predictorCount: 1,
      bandwidthSelection: {criterion: 'AICc'},
      bandwidthCandidateCount: 2,
      maximumIterations: 8
    }
  );
  expect(result.coefficientConfidenceInterval?.bounds[1]).toBeCloseTo(expected[1], 5);
});

it('keeps the CPU ensemble budget status independent of the converged original fit', () => {
  const scene = createMGWRReselectionScene();
  const rowCount = scene.mask.length;
  const responses = [new Float32Array(rowCount).fill(1), scene.responses[0].slice()];
  const fit = () =>
    computeMultiscaleGeographicallyWeightedRegressionOnCPU(
      {
        ...scene,
        response: new Float32Array(rowCount),
        bandwidthCandidates: Float32Array.of(1, 1),
        coefficientConfidenceInterval: {responses, parameters: Float32Array.of(1)}
      },
      {
        kernel: 'bisquare',
        predictorCount: 1,
        bandwidthSelection: {criterion: 'AICc'},
        bandwidthCandidateCount: 1,
        maximumIterations: 1
      }
    );
  const first = fit();
  const limited = first.coefficientConfidenceInterval!;
  expect(first.codes[0]).toBe(0);
  expect(limited.status.iterationLimitReached[0]).toBe(1);
  expect(limited.validCount[0]).toBe(1);
  expect(limited.validity[0]).toBe(0);
  expect(Array.from(limited.bounds).every(Number.isNaN)).toBe(true);

  responses[1].fill(2);
  const complete = fit().coefficientConfidenceInterval!;
  expect(complete.status.iterationLimitReached[0]).toBe(0);
  expect(complete.validCount[0]).toBe(2);
  expect(complete.validity[0]).toBe(1);
  expect(Array.from(complete.bounds.subarray(0, 2))).toEqual([1, 2]);
});

it('uses the original complete-case sample for every CPU draw', () => {
  const scene = createMGWRMissingResponseScene();
  const fit = (second: Float32Array) =>
    computeMultiscaleGeographicallyWeightedRegressionOnCPU(
      {
        ...scene,
        bandwidthCandidates: Float32Array.of(1, 1),
        coefficientConfidenceInterval: {
          responses: [scene.first, second],
          parameters: Float32Array.of(1)
        }
      },
      {
        kernel: 'bisquare',
        predictorCount: 1,
        bandwidthSelection: {criterion: 'AICc'},
        bandwidthCandidateCount: 1,
        maximumIterations: 8
      }
    );
  const complete = fit(scene.second);
  expect(complete.codes[0]).toBe(1);
  expect(complete.codes[1]).toBe(0);
  const interval = complete.coefficientConfidenceInterval!;
  const included = Array.from({length: 18}, (_, index) => Number(index >= 2 && index < 16));
  expect(Array.from(interval.validCount)).toEqual(included.map(keep => 2 * keep));
  expect(Array.from(interval.validity)).toEqual(included);
  expect(Array.from(interval.bounds.subarray(0, 4))).toEqual([NaN, NaN, NaN, NaN]);
  expect(Array.from(interval.bounds.subarray(4, 6))).toEqual([2, 4]);

  const incomplete = fit(scene.incomplete).coefficientConfidenceInterval!;
  expect(Array.from(incomplete.validCount)).toEqual(included);
  expect(Array.from(incomplete.validity)).toEqual(new Array(18).fill(0));
  expect(Array.from(incomplete.bounds).every(Number.isNaN)).toBe(true);
  expect(incomplete.status.iterationLimitReached[0]).toBe(0);
});
