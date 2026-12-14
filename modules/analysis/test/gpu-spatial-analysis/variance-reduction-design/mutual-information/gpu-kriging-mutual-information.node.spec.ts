// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {WgslReflect} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  computeKrigingMutualInformationOnCPU,
  GPUKrigingMutualInformation,
  getGPUKrigingMutualInformationParameterValues,
  type GPUKrigingMutualInformationProps
} from '../../../../src/gpu-spatial-analysis/variance-reduction-design/mutual-information/index';
import {computeKrigingVarianceReductionOnCPU} from '../../../../src/gpu-spatial-analysis/variance-reduction-design/cpu-kriging-variance-reduction-operation';
import {getGPUKrigingVarianceReductionParameterValues} from '../../../../src/gpu-spatial-analysis/variance-reduction-design/variance-reduction-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  CORRELATED_TARGETS_DESIGN,
  DIFFERENT_OBJECTIVE_DESIGN,
  EXACT_REVELATION_DESIGN,
  NOISELESS_FINITE_DESIGN,
  PLANAR_REVELATION_DESIGN,
  makeKnownTargetDesign,
  makeWeakGaussianDesign,
  REDUNDANT_AND_INDEPENDENT_DESIGN,
  SMALL_PIVOT_DESIGN,
  refactorMutualInformationDesign,
  type MutualInformationDesign
} from './mutual-information-reference';

const CONTRIBUTOR_ID = 'kriging-mutual-information';
const MISSING_ROW = 0xffffffff;

function makeProps({view}: KernelAuditContext): GPUKrigingMutualInformationProps {
  return {
    observationPositions: view('float32x2', 2),
    candidatePositions: view('float32x2', 3),
    targetPositions: view('float32x2', 2),
    parameters: view('float32', 8),
    maximumIterations: 2,
    output: {
      mutualInformation: view('float32', 3),
      selectedCandidateRows: view('uint32', 2),
      selectedMutualInformation: view('float32', 2),
      validity: view('uint32', 1),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}

type Refusal = readonly [
  string,
  string,
  (props: GPUKrigingMutualInformationProps, context: KernelAuditContext) => void
];

const refusals: Refusal[] = [
  ['output', 'caller-owned views', props => Object.assign(props, {output: undefined})],
  [
    'output.status',
    'three iteration scalars',
    props => Object.assign(props.output, {status: undefined})
  ],
  [
    'output.status.complete',
    'has no writer',
    props => Object.assign(props.output.status, {complete: props.output.validity})
  ],
  [
    'spatialContext.coordinateSpace',
    'planar',
    props => Object.assign(props, {spatialContext: {coordinateSpace: 'geographic'}})
  ],
  [
    'observationPositions',
    'packed, uint32-aligned float32x2',
    (props, {view}) => {
      props.observationPositions = view('float32', 2) as unknown as GraphDataView<'float32x2'>;
    }
  ],
  [
    'candidatePositions',
    'packed, uint32-aligned float32x2',
    (props, {view}) => {
      props.candidatePositions = view('uint32', 3) as unknown as GraphDataView<'float32x2'>;
    }
  ],
  [
    'targetPositions',
    'packed, uint32-aligned float32x2',
    (props, {view}) => {
      props.targetPositions = view('float32', 2) as unknown as GraphDataView<'float32x2'>;
    }
  ],
  [
    'parameters',
    'packed, uint32-aligned float32',
    (props, {view}) => {
      props.parameters = view('uint32', 8) as unknown as GraphDataView<'float32'>;
    }
  ],
  [
    'parameters',
    '8 rows',
    (props, {view}) => {
      props.parameters = view('float32', 7);
    }
  ],
  [
    'observationPositions.length',
    '32',
    (props, {view}) => {
      props.observationPositions = view('float32x2', 33);
    }
  ],
  [
    'candidatePositions.length',
    '128',
    (props, {view}) => {
      props.candidatePositions = view('float32x2', 129);
    }
  ],
  [
    'candidatePositions.length',
    '1, 128',
    (props, {view}) => {
      props.candidatePositions = view('float32x2', 0);
    }
  ],
  [
    'targetPositions.length',
    '256',
    (props, {view}) => {
      props.targetPositions = view('float32x2', 257);
    }
  ],
  [
    'targetPositions.length',
    '1, 256',
    (props, {view}) => {
      props.targetPositions = view('float32x2', 0);
    }
  ],
  [
    'maximumIterations',
    '0, 3',
    props => {
      props.maximumIterations = -1;
    }
  ],
  [
    'maximumIterations',
    '3',
    props => {
      props.maximumIterations = 4;
    }
  ],
  [
    'maximumIterations',
    '32',
    (props, {view}) => {
      props.candidatePositions = view('float32x2', 33);
      props.maximumIterations = 33;
    }
  ],
  [
    'output.validity',
    '1 rows',
    (props, {view}) => {
      props.output.validity = view('uint32', 2);
    }
  ],
  [
    'output.status.converged',
    '1 rows',
    (props, {view}) => {
      props.output.status.converged = view('uint32', 2);
    }
  ],
  [
    'output.mutualInformation.length',
    'at least 3',
    (props, {view}) => {
      props.output.mutualInformation = view('float32', 2);
    }
  ],
  [
    'output.selectedCandidateRows.length',
    'at least 2',
    (props, {view}) => {
      props.output.selectedCandidateRows = view('uint32', 1);
    }
  ],
  [
    'output.selectedMutualInformation.length',
    'at least 2',
    (props, {view}) => {
      props.output.selectedMutualInformation = view('float32', 1);
    }
  ],
  [
    'output.selectedMutualInformation',
    'packed, uint32-aligned float32',
    props => {
      props.output.selectedMutualInformation = props.output
        .selectedCandidateRows as unknown as GraphDataView<'float32'>;
    }
  ],
  [
    'output.mutualInformation',
    'parameters',
    props => {
      props.output.mutualInformation = props.parameters;
    }
  ],
  [
    'output.mutualInformation',
    'output.selectedMutualInformation',
    props => {
      props.output.selectedMutualInformation = props.output.mutualInformation;
    }
  ]
];

it.each(refusals)('refuses invalid %s with %s', (path, limit, modify) => {
  const context = createKernelAuditContext(CONTRIBUTOR_ID);
  try {
    const props = makeProps(context);
    modify(props, context);
    expect(() => new GPUKrigingMutualInformation(props)).toThrow(
      expect.objectContaining({
        message: expect.stringMatching(
          new RegExp(`^${CONTRIBUTOR_ID}.*${path}.*${limit}|^${CONTRIBUTOR_ID}.*${limit}.*${path}`)
        )
      })
    );
  } finally {
    context.device.destroy();
  }
});

it.each([
  [
    'storage binding count',
    {maxStorageBuffersPerShaderStage: 7},
    /^kriging-mutual-information device maxStorageBuffersPerShaderStage must be at least 8/
  ],
  [
    'workgroup width',
    {maxComputeWorkgroupSizeX: 63},
    /^kriging-mutual-information workgroupSize must be at most 63/
  ],
  [
    'workgroup invocations',
    {maxComputeInvocationsPerWorkgroup: 63},
    /^kriging-mutual-information workgroupSize must be at most 63/
  ],
  [
    'workgroup storage',
    {maxComputeWorkgroupStorageSize: 31},
    /^kriging-mutual-information device maxComputeWorkgroupStorageSize must be at least 32 bytes/
  ],
  [
    'dispatch capacity',
    {maxComputeWorkgroupsPerDimension: 1},
    /^kriging-mutual-information requires 2 workgroups, exceeding the 3D dispatch limit \(maxComputeWorkgroupsPerDimension 1\)/
  ]
] as const)('refuses insufficient %s before registering graph resources', (_, patch, message) => {
  const context = createKernelAuditContext(CONTRIBUTOR_ID);
  try {
    const {device, graph, view} = context;
    const props = makeProps(context);
    // Nine sites require two workgroups for the joint covariance.
    props.targetPositions = view('float32x2', 4);
    const contributor = new GPUKrigingMutualInformation(props);
    const before = getAuditResourceCounts(context);
    const {limits} = device;
    Object.defineProperty(device, 'limits', {value: {...limits, ...patch}, configurable: true});

    for (let attempt = 0; attempt < 2; attempt++) {
      expect(() => graph.add(contributor)).toThrow(message);
      expect(getAuditResourceCounts(context)).toEqual(before);
    }

    Object.defineProperty(device, 'limits', {value: limits, configurable: true});
    graph.add(contributor);
    const after = getAuditResourceCounts(context);
    expect(after.nodes - before.nodes).toBe(contributor.estimatedCommandNodeCount);
    expect(after.buffers).toBeGreaterThan(before.buffers);
  } finally {
    context.device.destroy();
  }
});

it('captures layouts and emits the exact node budget with only eight storage bindings at most', () => {
  const context = createKernelAuditContext(CONTRIBUTOR_ID);
  try {
    const props = makeProps(context);
    props.maximumIterations = 3;
    props.output.selectedCandidateRows = context.view('uint32', 3);
    props.output.selectedMutualInformation = context.view('float32', 3);
    recordWGSLKernelNodes(context.graph);
    const contributor = new GPUKrigingMutualInformation(props);
    props.maximumIterations = 0;
    props.targetPositions = context.view('float32x2', 30);
    props.output.status.converged = context.view('uint32', 2);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(23);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const records = nodes.map(node => {
      const record = getWGSLKernelNodeRecord(context.graph, node.id);
      if (!record) {
        throw new Error(`Missing kernel record for ${node.id}`);
      }
      return record;
    });
    expect(records.filter(record => record.id.includes('-prepare-observation-'))).toHaveLength(2);
    expect(records.filter(record => record.id.includes('-choose-'))).toHaveLength(3);
    expect(
      records.find(record => record.id.endsWith('-prepare-observation-3'))?.constants
    ).toMatchObject({
      CONDITIONING_ROW: 3
    });
    for (const record of records) {
      expect(record.bindings.length).toBeLessThanOrEqual(8);
      expect(new WgslReflect(record.source).entry.compute).toHaveLength(1);
    }
    for (const node of nodes.filter(node =>
      /-(?:condition|choose|update|factor|score)-\d+$/.test(node.id)
    )) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    const choices = nodes.filter(node => /-choose-\d+$/.test(node.id));
    const choiceDispatches = choices.map(node => {
      const condition = node.condition;
      if (condition?.source !== 'gpu' || condition.mode !== 'indirect') {
        throw new Error(`Missing indirect choice gate for ${node.id}`);
      }
      const kernel = getWGSLKernelNodeRecord(context.graph, node.id);
      const writer = kernel?.bindings.find(binding => binding.name === 'dispatch');
      expect(writer?.access).toBe('read_write');
      expect(writer?.view.buffer).not.toBe(condition.buffer);
      return {buffer: condition.buffer, byteOffset: condition.byteOffset};
    });
    expect(choiceDispatches[0].buffer).not.toBe(choiceDispatches[1].buffer);
    expect(choiceDispatches[0].buffer).toBe(choiceDispatches[2].buffer);
    expect(choiceDispatches[0].byteOffset).not.toBe(choiceDispatches[2].byteOffset);
  } finally {
    context.device.destroy();
  }
});

it('audits the WGSL modules at all four reference-tier limits', () => {
  const context = createKernelAuditContext('mutual-information-maximum');
  try {
    const {graph, view} = context;
    const props = makeProps(context);
    props.observationPositions = view('float32x2', 32);
    props.candidatePositions = view('float32x2', 128);
    props.targetPositions = view('float32x2', 256);
    props.maximumIterations = 32;
    props.output.mutualInformation = view('float32', 128);
    props.output.selectedCandidateRows = view('uint32', 32);
    props.output.selectedMutualInformation = view('float32', 32);
    recordWGSLKernelNodes(graph);
    const nodes = new GPUKrigingMutualInformation(props).getCommandNodes(graph);
    expect(nodes).toHaveLength(199);
    const auditedSources = new Set<string>();
    for (const node of nodes) {
      const kernel = getWGSLKernelNodeRecord(graph, node.id);
      if (!kernel) {
        throw new Error(`Missing kernel record for ${node.id}`);
      }
      if (auditedSources.has(kernel.source)) {
        continue;
      }
      auditedSources.add(kernel.source);
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
  } finally {
    context.device.destroy();
  }
});

function runCPU(design: MutualInformationDesign) {
  const parameters = getGPUKrigingMutualInformationParameterValues(
    {model: design.model ?? 'spherical', range: 1, sill: 1, nugget: design.nugget},
    design.measurementErrorVariance
  );
  return computeKrigingMutualInformationOnCPU({
    observationPositions: Float32Array.from(design.observations.flat()),
    candidatePositions: Float32Array.from(design.candidates.flat()),
    targetPositions: Float32Array.from(design.targets.flat()),
    maximumIterations: design.maximumIterations,
    parameters
  });
}

it('reuses the exact variance-reduction parameter layout', () => {
  const covariance = {model: 'matern-3/2', sill: 3, nugget: 1, range: 5} as const;
  expect(getGPUKrigingMutualInformationParameterValues(covariance, 2)).toEqual(
    Float32Array.of(6, 1 / 3, 1, 0, 3, 1 / 6, 1 / 2, 5)
  );
});

it.each([
  REDUNDANT_AND_INDEPENDENT_DESIGN,
  CORRELATED_TARGETS_DESIGN,
  NOISELESS_FINITE_DESIGN,
  {...REDUNDANT_AND_INDEPENDENT_DESIGN, maximumIterations: 0},
  SMALL_PIVOT_DESIGN
])('matches every dense determinant gain and greedy pick on a fixed design', design => {
  const expected = refactorMutualInformationDesign(design);
  const result = runCPU(design);
  expect(result.validity[0]).toBe(1);
  expect(Array.from(result.selectedCandidateRows)).toEqual([
    ...expected.selectedRows,
    ...new Array(design.maximumIterations - expected.selectedRows.length).fill(MISSING_ROW)
  ]);
  expect(result.status.iterationCount[0]).toBe(expected.selectedRows.length);
  expect(result.status.converged[0]).toBe(Number(expected.converged));
  expect(result.status.iterationLimitReached[0]).toBe(Number(!expected.converged));
  for (const [index, expectedGain] of expected.initialGains.entries()) {
    expect(result.mutualInformation[index]).toBeCloseTo(expectedGain, 6);
  }
  for (const [index, expectedGain] of expected.selectedGains.entries()) {
    expect(result.selectedMutualInformation[index]).toBeCloseTo(expectedGain, 6);
  }
});

it('re-ranks noisy repeats after estimating the first independent region', () => {
  const result = runCPU(REDUNDANT_AND_INDEPENDENT_DESIGN);
  // The spherical correlation at lag 1/2 is 5/16. The observation at 1/2
  // has variance 2, so the latent variance left at 0 is 1 - (5/16)^2 / 2.
  const latentVariance = 1 - (5 / 16) ** 2 / 2;
  expect(result.selectedCandidateRows).toEqual(Uint32Array.of(0, 2, 1, 3, MISSING_ROW));
  expect(result.mutualInformation[0]).toBeCloseTo(Math.log1p(latentVariance) / 2, 6);
  expect(result.mutualInformation[4]).toBe(0);
  expect(result.selectedMutualInformation[2]).toBeCloseTo(
    Math.log1p(latentVariance / (1 + latentVariance)) / 2,
    6
  );
});

it('gives an exact revelation infinite gain and skips noiseless duplicate sites', () => {
  const result = runCPU(EXACT_REVELATION_DESIGN);
  expect(result.mutualInformation).toEqual(Float32Array.of(Infinity, Infinity, 0, 0));
  expect(result.selectedCandidateRows).toEqual(
    Uint32Array.of(0, MISSING_ROW, MISSING_ROW, MISSING_ROW)
  );
  expect(result.selectedMutualInformation).toEqual(Float32Array.of(Infinity, NaN, NaN, NaN));
  expect(result.validity[0]).toBe(1);
  expect(result.status.converged[0]).toBe(1);
});

it('selects fractional uncertainty reduction even when absolute variance favors the other site', () => {
  const design = DIFFERENT_OBJECTIVE_DESIGN;
  const result = runCPU(design);
  const varianceDesign = computeKrigingVarianceReductionOnCPU({
    observationPositions: Float32Array.from(design.observations.flat()),
    candidatePositions: Float32Array.from(design.candidates.flat()),
    targetPositions: Float32Array.from(design.targets.flat()),
    maximumIterations: design.maximumIterations,
    parameters: getGPUKrigingVarianceReductionParameterValues(
      {model: 'spherical', range: 1, sill: 1},
      design.measurementErrorVariance
    )
  });
  const firstReduction = 1 / 3 - 1 / 4;
  const secondCorrelation = 1 - 1.5 * 0.25 + 0.5 * 0.25 ** 3;
  const secondReduction = secondCorrelation ** 2 / 2;
  expect(secondReduction).toBeGreaterThan(firstReduction);
  expect(secondReduction).toBeLessThan(firstReduction / (1 / 3));
  expect(result.mutualInformation[0]).toBeCloseTo(0.5 * Math.log(4 / 3), 6);
  expect(result.selectedCandidateRows).toEqual(Uint32Array.of(0));
  expect(result.status.iterationLimitReached[0]).toBe(1);
  expect(varianceDesign.selectedCandidateRows).toEqual(Uint32Array.of(1));
});

it.each([
  false,
  true
])('publishes exact zero once the sole target is observed (reverse: %s)', reverse => {
  const result = runCPU(makeKnownTargetDesign(2 ** -15, reverse));
  expect(result.mutualInformation).toEqual(Float32Array.of(0));
  expect(result.selectedCandidateRows).toEqual(Uint32Array.of(MISSING_ROW));
  expect(result.selectedMutualInformation).toEqual(Float32Array.of(NaN));
  expect(result.validity).toEqual(Uint32Array.of(1));
  expect(result.status.iterationCount).toEqual(Uint32Array.of(0));
  expect(result.status.converged).toEqual(Uint32Array.of(1));
  expect(result.status.iterationLimitReached).toEqual(Uint32Array.of(0));
});

it.each([2, 3])('picks the site for a weak Gaussian cross-covariance at lag %s', distance => {
  const result = runCPU(makeWeakGaussianDesign(distance));
  const expected = -0.5 * Math.log1p(-Math.exp(-6 * distance ** 2));
  for (const gain of [result.mutualInformation[0], result.selectedMutualInformation[0]]) {
    expect(gain).toBeGreaterThan(0);
    expect(Math.abs(gain / expected - 1)).toBeLessThan(1e-6);
  }
  expect(result.selectedCandidateRows).toEqual(Uint32Array.of(0));
  expect(result.validity[0]).toBe(1);
  expect(result.status.iterationCount[0]).toBe(1);
  expect(result.status.converged[0]).toBe(1);
  expect(result.status.iterationLimitReached[0]).toBe(0);
});

it('continues after infinity to select a second target separated along y', () => {
  const result = runCPU(PLANAR_REVELATION_DESIGN);
  const correlation = 1 - 1.5 * 0.25 + 0.5 * 0.25 ** 3;
  const expected = -0.5 * Math.log1p(-(correlation ** 2));
  expect(result.selectedCandidateRows).toEqual(Uint32Array.of(0, 1));
  expect(result.selectedMutualInformation[0]).toBe(Infinity);
  expect(result.selectedMutualInformation[1]).toBeCloseTo(expected, 6);
  expect(result.validity[0]).toBe(1);
  expect(result.status.iterationCount[0]).toBe(2);
  expect(result.status.converged[0]).toBe(1);
  expect(result.status.iterationLimitReached[0]).toBe(0);
});
