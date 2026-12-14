// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {WgslReflect} from 'wgsl_reflect';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  computeKrigingVarianceReductionOnCPU,
  CPUKrigingVarianceReductionOperation,
  GPUKrigingVarianceReduction,
  GPUKrigingVarianceReductionOperation,
  getGPUKrigingVarianceReductionParameterValues,
  GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH,
  type GPUKrigingVarianceReductionProps
} from '../../../src/gpu-spatial-analysis/variance-reduction-design/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {
  DUPLICATE_DESIGN,
  KNOWN_TARGET_DESIGN,
  LARGE_NOISE_DESIGN,
  LARGE_SILL_TAIL_DESIGN,
  NEAR_DUPLICATE_DESIGN,
  NOISY_DESIGN,
  SMALL_PIVOT_DESIGN,
  refactorVarianceDesign,
  type VarianceDesign
} from './variance-reduction-reference';

function createProps(context: KernelAuditContext): GPUKrigingVarianceReductionProps {
  return {
    observationPositions: context.view('float32x2', 2),
    candidatePositions: context.view('float32x2', 5),
    targetPositions: context.view('float32x2', 4),
    parameters: context.view('float32', GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH),
    maximumIterations: 3,
    output: {
      varianceReduction: context.view('float32', 5),
      selectedCandidateRows: context.view('uint32', 3),
      selectedVarianceReduction: context.view('float32', 3),
      validity: context.view('uint32', 1),
      status: {
        iterationCount: context.view('uint32', 1),
        converged: context.view('uint32', 1),
        iterationLimitReached: context.view('uint32', 1)
      }
    }
  };
}

describe('GPUKrigingVarianceReduction', () => {
  it('refuses wrong layouts, lengths, budgets, aliases and coordinate contexts at construction', () => {
    const context = createKernelAuditContext('variance-reduction-validation');
    try {
      const props = createProps(context);
      const {output} = props;
      const expectRefusal = (patch: Partial<GPUKrigingVarianceReductionProps>, message: string) =>
        expect(() => new GPUKrigingVarianceReduction({...props, ...patch})).toThrow(
          `kriging-variance-reduction ${message}`
        );
      expectRefusal(
        {observationPositions: context.view('float32x2', 33)},
        'observationPositions.length must be an integer in [0, 32]'
      );
      for (const length of [0, 129]) {
        expectRefusal(
          {candidatePositions: context.view('float32x2', length)},
          'candidatePositions.length must be an integer in [1, 128]'
        );
      }
      for (const length of [0, 257]) {
        expectRefusal(
          {targetPositions: context.view('float32x2', length)},
          'targetPositions.length must be an integer in [1, 256]'
        );
      }
      for (const budget of [-1, 1.5, 6]) {
        expectRefusal(
          {maximumIterations: budget},
          'maximumIterations must be an integer in [0, 5]'
        );
      }
      expectRefusal(
        {candidatePositions: context.view('float32x2', 40), maximumIterations: 33},
        'maximumIterations must be an integer in [0, 32]'
      );
      expectRefusal(
        {candidatePositions: context.view('float32', 5) as unknown as GraphDataView<'float32x2'>},
        'candidatePositions must be packed, uint32-aligned float32x2 GPU data'
      );
      expectRefusal({parameters: context.view('float32', 7)}, 'parameters must have 8 rows');
      expectRefusal(
        {output: {...output, varianceReduction: context.view('float32', 4)}},
        'output.varianceReduction.length must be at least 5'
      );
      expectRefusal(
        {output: {...output, selectedCandidateRows: context.view('uint32', 2)}},
        'output.selectedCandidateRows.length must be at least 3'
      );
      expectRefusal(
        {output: {...output, selectedVarianceReduction: context.view('float32', 2)}},
        'output.selectedVarianceReduction.length must be at least 3'
      );
      expectRefusal(
        {output: {...output, validity: context.view('uint32', 2)}},
        'output.validity must have 1 rows'
      );
      expectRefusal(
        {
          output: {...output, status: {...output.status, iterationCount: context.view('uint32', 2)}}
        },
        'output.status.iterationCount must have 1 rows'
      );
      const unsupportedStatus = {...output.status, complete: context.view('uint32', 1)};
      expectRefusal(
        {output: {...output, status: unsupportedStatus}},
        'output.status.complete has no writer'
      );
      expectRefusal(
        {output: {...output, selectedVarianceReduction: output.varianceReduction}},
        'output.'
      );
      expectRefusal(
        {output: {...output, varianceReduction: props.parameters}},
        'outputs must not share buffers with inputs: output.varianceReduction conflicts with parameters'
      );
      expect(
        () =>
          new GPUKrigingVarianceReduction({
            ...props,
            spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
          })
      ).toThrow(/kriging-variance-reduction.*spatialContext.*planar/);
    } finally {
      context.device.destroy();
    }
  });

  it('packs the shared process nugget and separate independent measurement error', () => {
    const covariance = {model: 'gaussian', sill: 3, nugget: 1, range: 2} as const;
    expect(Array.from(getGPUKrigingVarianceReductionParameterValues(covariance))).toEqual([
      4, 0, 0, 0, 2, 0.25, 0.75, 2
    ]);
    expect(Array.from(getGPUKrigingVarianceReductionParameterValues(covariance, 4))).toEqual([
      8, 0.5, 1, 0, 2, 0.125, 0.375, 2
    ]);
    expect(() => getGPUKrigingVarianceReductionParameterValues(covariance, -1)).toThrow(
      'measurementErrorVariance must be a finite number'
    );
    expect(() => getGPUKrigingVarianceReductionParameterValues(covariance, 1e-50)).toThrow(
      'measurementErrorVariance must be zero or positive after float32 encoding'
    );
    expect(() => getGPUKrigingVarianceReductionParameterValues(covariance, 1e-40)).toThrow(
      'measurementErrorVariance must be a normal float32 fraction of the total observed variance'
    );
    expect(() =>
      getGPUKrigingVarianceReductionParameterValues(covariance, 0, new Float32Array(7))
    ).toThrow('destination must have 8 rows');
    for (const [patch, limit] of [
      [{range: 0}, 'covariance.range must be finite and positive'],
      [{sill: -1}, 'covariance.sill must be finite and nonnegative'],
      [{nugget: -1}, 'covariance.nugget must be finite and nonnegative'],
      [{sill: 0, nugget: 0}, 'covariance.sill plus covariance.nugget must be positive'],
      [
        {sill: 3e38, nugget: 3e38},
        'covariance.sill + covariance.nugget + measurementErrorVariance must be a finite number'
      ],
      [{model: 'matern'} as const, 'covariance.smoothness must be 0.5, 1.5 or 2.5']
    ] as const) {
      expect(() =>
        getGPUKrigingVarianceReductionParameterValues({...covariance, ...patch})
      ).toThrow(`getGPUKrigingVarianceReductionParameterValues ${limit}`);
    }
  });

  it('preserves the contributor instance and port in structured view diagnostics', () => {
    const context = createKernelAuditContext('variance-reduction-structured-refusals');
    try {
      const props = {...createProps(context), id: 'survey'};
      const wrongFormat = context.view('uint32', 5);
      expect(
        () =>
          new GPUKrigingVarianceReduction({
            ...props,
            candidatePositions: wrongFormat as unknown as GraphDataView<'float32x2'>
          })
      ).toThrow(
        expect.objectContaining({code: 'VIEW_FORMAT', id: 'survey', path: 'candidatePositions'})
      );
      expect(
        () =>
          new GPUKrigingVarianceReduction({
            ...props,
            output: {
              ...props.output,
              varianceReduction: wrongFormat as unknown as GraphDataView<'float32'>
            }
          })
      ).toThrow(
        expect.objectContaining({
          code: 'VIEW_FORMAT',
          id: 'survey',
          path: 'output.varianceReduction'
        })
      );
    } finally {
      context.device.destroy();
    }
  });

  it('preflights an unbindable output prefix without mutation and accepts a retry with spare capacity', () => {
    const context = createKernelAuditContext('variance-reduction-binding-retry');
    try {
      const props = createProps(context);
      props.observationPositions = context.view('float32x2', 0);
      props.candidatePositions = context.view('float32x2', 1);
      props.targetPositions = context.view('float32x2', 1);
      props.maximumIterations = 1;
      const oversized = context.view('float32', 100);
      props.output.varianceReduction = context.graph.createDataView(oversized.buffer, {
        format: 'float32',
        byteOffset: 128,
        length: 1
      });
      Object.assign(context.device.limits, {maxStorageBufferBindingSize: 128});
      const refused = new GPUKrigingVarianceReduction(props);
      const before = getAuditResourceCounts(context);
      expect(() => context.graph.add(refused)).toThrow(
        /kriging-variance-reduction.*output\.varianceReduction.*128/
      );
      expect(getAuditResourceCounts(context)).toEqual(before);
      recordWGSLKernelNodes(context.graph);
      props.output.varianceReduction = oversized;
      expect(() => context.graph.add(new GPUKrigingVarianceReduction(props))).not.toThrow();
      const initialScores = getWGSLKernelNodeRecord(
        context.graph,
        'kriging-variance-reduction-initial-scores'
      );
      const prefix = initialScores?.bindings.find(
        binding => binding.name === 'initialScores'
      )?.view;
      expect(prefix?.length).toBe(1);
      expect(prefix?.buffer).toBe(oversized.buffer);
    } finally {
      context.device.destroy();
    }
  });

  it('factors once, declares its node budget and gates the numerical work of each round', () => {
    const context = createKernelAuditContext('variance-reduction-structure');
    try {
      const props = createProps(context);
      const contributor = new GPUKrigingVarianceReduction(props);
      props.maximumIterations = 0;
      const previousOutput = props.output.varianceReduction;
      props.output.varianceReduction = context.view('float32', 1);
      expect(contributor.props.output.varianceReduction).toBe(previousOutput);
      const nodes = contributor.getCommandNodes(context.graph);
      expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
      expect(nodes.length).toBe(14);
      const sources = getGPUCommandNodeKernelSources(nodes);
      expect(
        sources.filter(({source}) => source.includes('var factor = factorDenseLU_2'))
      ).toHaveLength(1);
      expect(sources.filter(({source}) => source.includes('left * (right / pivot)'))).toHaveLength(
        3
      );
      for (const node of nodes.filter(({id}) => /-(score|update)-/.test(id))) {
        expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
      }
    } finally {
      context.device.destroy();
    }
  });

  it('parses and audits the shader modules at the maximum supported dimensions', () => {
    const context = createKernelAuditContext('variance-reduction-audit');
    try {
      recordWGSLKernelNodes(context.graph);
      const props = createProps(context);
      props.observationPositions = context.view('float32x2', 32);
      props.candidatePositions = context.view('float32x2', 128);
      props.targetPositions = context.view('float32x2', 256);
      props.maximumIterations = 32;
      props.output.varianceReduction = context.view('float32', 128);
      props.output.selectedCandidateRows = context.view('uint32', 32);
      props.output.selectedVarianceReduction = context.view('float32', 32);
      const nodes = new GPUKrigingVarianceReduction(props).getCommandNodes(context.graph);
      expect(nodes).toHaveLength(101);
      const auditedSources = new Set<string>();
      for (const node of nodes) {
        const kernel = getWGSLKernelNodeRecord(context.graph, node.id);
        if (!kernel) throw new Error(`Missing kernel record for ${node.id}`);
        if (auditedSources.has(kernel.source)) continue;
        auditedSources.add(kernel.source);
        expect(new WgslReflect(kernel.source).entry.compute).toHaveLength(1);
        expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      }
    } finally {
      context.device.destroy();
    }
  });
});

describe('float64 full-refactorization reference', () => {
  it('picks the first of two equal candidates, then a new site past the initial-score duplicate', () => {
    const result = refactorVarianceDesign(DUPLICATE_DESIGN);
    expect(result.initialGains[0]).toBe(0);
    expect(result.initialGains[4]).toBe(0);
    expect(result.initialGains[1]).toBe(result.initialGains[2]);
    expect(result.initialGains[2]).toBeGreaterThan(result.initialGains[3]);
    expect(result.selectedRows).toEqual([1, 3]);
    expect(result.selectedGains[1]).toBeLessThan(result.initialGains[3]);
    expect(result.converged).toBe(true);
  });

  it('matches the hand-computed gains from repeat noisy measurements', () => {
    const result = refactorVarianceDesign(NOISY_DESIGN);
    // Unit prior and independent unit error. After n repeats, latent variance is 1 / (1 + n).
    expect(result.initialGains[0]).toBeCloseTo(1 / 2 - 1 / 3, 14);
    expect(result.initialGains[1]).toBe(result.initialGains[0]);
    expect(result.selectedRows).toEqual([0, 1]);
    expect(result.selectedGains[1]).toBeCloseTo(1 / 3 - 1 / 4, 14);
    expect(
      refactorVarianceDesign({...NOISY_DESIGN, measurementErrorVariance: 0}).initialGains
    ).toEqual([0, 0, 0]);
  });

  it('changes the runner-up even when the redundant candidate is at a different location', () => {
    const result = refactorVarianceDesign(NEAR_DUPLICATE_DESIGN);
    expect(result.initialGains[1]).toBeGreaterThan(result.initialGains[2]);
    expect(result.initialGains[2]).toBeGreaterThan(result.initialGains[3]);
    expect(result.selectedRows).toEqual([1, 3]);
    expect(result.converged).toBe(false);
  });

  it('retains a representable gain much smaller than the total prior variance', () => {
    const result = refactorVarianceDesign(LARGE_SILL_TAIL_DESIGN);
    const expected = 1e25 * Math.exp(-54);
    expect(result.initialGains[0] / expected).toBeCloseTo(1, 14);
    expect(result.selectedRows).toEqual([0]);
    expect(result.selectedGains[0]).toBe(result.initialGains[0]);
  });
});

function runCPUTwin(
  design: VarianceDesign,
  parameters = getGPUKrigingVarianceReductionParameterValues(
    {...design, model: design.model ?? 'gaussian'},
    design.measurementErrorVariance
  )
) {
  return computeKrigingVarianceReductionOnCPU({
    observationPositions: Float32Array.from(design.observations.flat()),
    candidatePositions: Float32Array.from(design.candidates.flat()),
    targetPositions: Float32Array.from(design.targets.flat()),
    parameters,
    maximumIterations: design.maximumIterations
  });
}

it.each([
  DUPLICATE_DESIGN,
  KNOWN_TARGET_DESIGN,
  LARGE_NOISE_DESIGN,
  LARGE_SILL_TAIL_DESIGN,
  NEAR_DUPLICATE_DESIGN,
  NOISY_DESIGN,
  SMALL_PIVOT_DESIGN,
  {...DUPLICATE_DESIGN, maximumIterations: 0}
])('matches the float64 refactorization oracle in the CPU twin', design => {
  const result = runCPUTwin(design);
  const expected = refactorVarianceDesign(design);
  const unused = design.maximumIterations - expected.selectedRows.length;
  expect(Array.from(result.varianceReduction)).toEqual(
    expected.initialGains.map(gain => expect.closeTo(gain, 5))
  );
  expect(Array.from(result.selectedCandidateRows)).toEqual([
    ...expected.selectedRows,
    ...new Array(unused).fill(0xffffffff)
  ]);
  expect(Array.from(result.selectedVarianceReduction)).toEqual([
    ...expected.selectedGains.map(gain => expect.closeTo(gain, 5)),
    ...new Array(unused).fill(NaN)
  ]);
  expect(result.validity[0]).toBe(1);
  expect(result.status.iterationCount[0]).toBe(expected.selectedRows.length);
  expect(result.status.converged[0]).toBe(Number(expected.converged));
  expect(result.status.iterationLimitReached[0]).toBe(Number(!expected.converged));
});

it('resolves the small positive pivot in float64 and fails closed below its numerical floor', () => {
  const exact = refactorVarianceDesign(SMALL_PIVOT_DESIGN);
  expect(exact.initialGains[0]).toBeCloseTo(0.335, 3);
  expect(exact.selectedRows).toEqual([0]);
  const unresolved = runCPUTwin({...SMALL_PIVOT_DESIGN, candidates: [[2 ** -28, 0]]});
  expect(unresolved.varianceReduction[0]).toBeNaN();
  expect(unresolved.selectedCandidateRows[0]).toBe(0xffffffff);
  expect([unresolved.validity[0], unresolved.status.converged[0]]).toEqual([0, 0]);
});

it('reports singular existing observations in the CPU twin', () => {
  const result = runCPUTwin({
    ...DUPLICATE_DESIGN,
    observations: [
      [0, 0],
      [0, 0]
    ]
  });
  expect(result.varianceReduction.every(Number.isNaN)).toBe(true);
  expect(Array.from(result.selectedCandidateRows)).toEqual([0xffffffff, 0xffffffff, 0xffffffff]);
  expect(result.selectedVarianceReduction.every(Number.isNaN)).toBe(true);
  expect([
    result.validity[0],
    result.status.iterationCount[0],
    result.status.converged[0],
    result.status.iterationLimitReached[0]
  ]).toEqual([0, 0, 0, 0]);
});

it('maps the graph ports through the CPU twin for an empty observation set and zero picks', async () => {
  const context = createKernelAuditContext('variance-reduction-cpu-operation');
  try {
    const props = {
      observationPositions: 'observations',
      candidatePositions: 'candidates',
      targetPositions: 'targets',
      parameters: 'covariance',
      observationCount: 0,
      candidateCount: 1,
      targetCount: 1,
      maximumIterations: 0,
      output: {
        varianceReduction: 'gain',
        selectedCandidateRows: 'selected',
        selectedVarianceReduction: 'marginal',
        validity: 'validity',
        status: {iterationCount: 'picks', converged: 'converged', iterationLimitReached: 'limit'}
      }
    };
    const gpu = new GPUKrigingVarianceReductionOperation(props);
    expect(gpu.outputs['selectedCandidateRows']?.length).toBe(0);
    const result = await runOperationGraph(context.device, {
      inputs: {
        observations: {format: 'float32x2', values: new Float32Array(0)},
        candidates: {format: 'float32x2', values: Float32Array.of(4, 8)},
        targets: {format: 'float32x2', values: Float32Array.of(4, 8)},
        covariance: {
          format: 'float32',
          values: getGPUKrigingVarianceReductionParameterValues(
            {
              model: 'gaussian',
              sill: 3,
              range: 2
            },
            1
          )
        }
      },
      operations: [new CPUKrigingVarianceReductionOperation(props)],
      outputs: ['gain', 'selected', 'marginal', 'validity', 'picks', 'converged', 'limit']
    });
    expect(Array.from(result['gain'])).toEqual([9 / 4]);
    expect(result['selected']).toHaveLength(0);
    expect(result['marginal']).toHaveLength(0);
    expect(['validity', 'picks', 'converged', 'limit'].map(name => result[name][0])).toEqual([
      1, 0, 0, 1
    ]);
  } finally {
    context.device.destroy();
  }
});

const UNIT_DESIGN = {
  observations: [],
  candidates: [[0, 0]],
  targets: [[0, 0]],
  range: 1,
  sill: 1,
  nugget: 0,
  maximumIterations: 1
} as const satisfies VarianceDesign;

function runInterpretedDesign(
  design: VarianceDesign,
  parameters = getGPUKrigingVarianceReductionParameterValues(
    {...design, model: design.model ?? 'gaussian'},
    design.measurementErrorVariance
  )
) {
  const context = createKernelAuditContext('variance-reduction-interpreted');
  try {
    const props = createProps(context);
    props.observationPositions = context.view('float32x2', design.observations.length);
    props.candidatePositions = context.view('float32x2', design.candidates.length);
    props.targetPositions = context.view('float32x2', design.targets.length);
    props.maximumIterations = design.maximumIterations;
    props.output.varianceReduction = context.view('float32', design.candidates.length);
    props.output.selectedCandidateRows = context.view('uint32', design.maximumIterations);
    props.output.selectedVarianceReduction = context.view('float32', design.maximumIterations);
    const memory = createCPUGraphMemory();
    memory.write(props.observationPositions, design.observations.flat());
    memory.write(props.candidatePositions, design.candidates.flat());
    memory.write(props.targetPositions, design.targets.flat());
    memory.write(props.parameters, parameters);
    executeCommandNodesOnCPU(
      new GPUKrigingVarianceReduction(props).getCommandNodes(context.graph),
      memory
    );
    const {output} = props;
    return {
      varianceReduction: Array.from(memory.readFloat32(output.varianceReduction)),
      selectedCandidateRows: Array.from(memory.readUint32(output.selectedCandidateRows)),
      selectedVarianceReduction: Array.from(memory.readFloat32(output.selectedVarianceReduction)),
      validity: memory.readUint32(output.validity)[0],
      iterationCount: memory.readUint32(output.status.iterationCount)[0],
      converged: memory.readUint32(output.status.converged)[0],
      iterationLimitReached: memory.readUint32(output.status.iterationLimitReached)[0]
    };
  } finally {
    context.device.destroy();
  }
}

it.each([
  {name: 'noiseless duplicates', design: {...DUPLICATE_DESIGN, observations: []}},
  {name: 'near duplicates', design: {...NEAR_DUPLICATE_DESIGN, observations: []}},
  {name: 'noisy repeats', design: {...NOISY_DESIGN, observations: []}}
])('preserves valid selections for $name in WGSL', ({design}) => {
  const expected = refactorVarianceDesign(design);
  const result = runInterpretedDesign(design);
  expect(result.validity).toBe(1);
  expect(result.iterationCount).toBe(expected.selectedRows.length);
  expect(result.selectedCandidateRows.slice(0, result.iterationCount)).toEqual(
    expected.selectedRows
  );
});

it('reports an unresolved second ranking above the conditional pivot floor', () => {
  const design: VarianceDesign = {
    ...UNIT_DESIGN,
    candidates: [
      [0, 0],
      [Math.fround(0.00043), 0],
      [Math.fround(0.68), 0]
    ],
    targets: [
      [0, 0],
      [0, 0.125],
      [-0.5, 0],
      [0.5, 0]
    ],
    maximumIterations: 2
  };
  expect(refactorVarianceDesign(design).selectedRows).toEqual([0, 2]);
  const result = runInterpretedDesign(design);
  expect(result).toMatchObject({
    selectedCandidateRows: [0, 0xffffffff],
    validity: 0,
    iterationCount: 1,
    converged: 0,
    iterationLimitReached: 0
  });
});

it('still picks a close candidate above the pivot floor with a separated gain', () => {
  const design: VarianceDesign = {
    ...UNIT_DESIGN,
    candidates: [
      [0, 0],
      [Math.fround(0.00043), 0],
      [20, 20]
    ],
    targets: [
      [0, 0],
      [0, 0.125],
      [-0.5, 0],
      [0.5, 0]
    ],
    maximumIterations: 2
  };
  expect(refactorVarianceDesign(design).selectedRows).toEqual([0, 1]);
  expect(runInterpretedDesign(design)).toMatchObject({
    selectedCandidateRows: [0, 1],
    validity: 1,
    iterationCount: 2
  });
});

it('selects the same site when many small spherical gains move before the unit gain', () => {
  const head = [
    [3, 0],
    [0, 0]
  ] as const;
  const tail = Array.from({length: 200}, (_, index) => [0.99, index / 65536] as const);
  for (const targets of [
    [...head, ...tail],
    [...tail, ...head]
  ]) {
    const result = runInterpretedDesign({
      ...UNIT_DESIGN,
      model: 'spherical',
      candidates: head,
      targets
    });
    expect(result.validity).toBe(1);
    expect(result.varianceReduction[1]).toBeGreaterThan(result.varianceReduction[0]);
    expect(result.selectedCandidateRows).toEqual([1]);
  }
});

it('selects a spherical candidate immediately inside the support cutoff', () => {
  const lag = 1 - 2 ** -16;
  const result = runInterpretedDesign({
    ...UNIT_DESIGN,
    model: 'spherical',
    candidates: [
      [lag, 0],
      [1, 0],
      [1 + 2 ** -16, 0]
    ]
  });
  const expected = ((1 - lag) ** 2 * (1 + lag / 2)) ** 2;
  expect(result.varianceReduction[0] / expected).toBeCloseTo(1, 5);
  expect(result.varianceReduction.slice(1)).toEqual([0, 0]);
  expect(result.selectedCandidateRows).toEqual([0]);
  expect(result.validity).toBe(1);
});

it('converges without a pick when an exponential observation screens the candidate', () => {
  const design: VarianceDesign = {
    ...UNIT_DESIGN,
    model: 'exponential',
    observations: [[0, 0]],
    candidates: [[0.5, 0]],
    targets: [[-0.5, 0]]
  };
  expect(refactorVarianceDesign(design)).toMatchObject({
    initialGains: [0],
    selectedRows: [],
    converged: true
  });
  const result = runCPUTwin(design);
  expect(Array.from(result.varianceReduction)).toEqual([0]);
  expect(Array.from(result.selectedCandidateRows)).toEqual([0xffffffff]);
  expect([result.status.iterationCount[0], result.validity[0], result.status.converged[0]]).toEqual(
    [0, 1, 1]
  );

  const offAxis: VarianceDesign = {...design, targets: [[-0.5, 2 ** -12]]};
  expect(refactorVarianceDesign(offAxis).selectedRows).toEqual([0]);
  const positive = runCPUTwin(offAxis);
  expect(positive.varianceReduction[0]).toBeGreaterThan(0);
  expect(positive.selectedCandidateRows[0]).toBe(0);
});

it('allows inactive selection views to share a four-byte buffer and still checks their formats', () => {
  const context = createKernelAuditContext('variance-reduction-zero-pick-alias');
  try {
    const props = createProps(context);
    props.maximumIterations = 0;
    props.output.selectedCandidateRows = context.view('uint32', 0);
    props.output.selectedVarianceReduction = context.graph.createDataView(
      props.output.selectedCandidateRows.buffer,
      {format: 'float32', length: 0}
    );
    recordWGSLKernelNodes(context.graph);
    expect(() => context.graph.add(new GPUKrigingVarianceReduction(props))).not.toThrow();
    const publish = getWGSLKernelNodeRecord(context.graph, 'kriging-variance-reduction-publish');
    const bindingNames = publish?.bindings.map(binding => binding.name);
    expect(bindingNames).toBeDefined();
    expect(bindingNames).not.toContain('pickedRows');
    expect(bindingNames).not.toContain('pickedGains');
    props.output.selectedVarianceReduction = props.output
      .selectedCandidateRows as unknown as GraphDataView<'float32'>;
    expect(() => new GPUKrigingVarianceReduction(props)).toThrow(
      expect.objectContaining({code: 'VIEW_FORMAT', path: 'output.selectedVarianceReduction'})
    );
  } finally {
    context.device.destroy();
  }
});

it('rejects replay words with no latent variance in WGSL', () => {
  const parameters = Float32Array.of(1, 1, 1, 0, 2, 0, 0, 1);
  expect(runInterpretedDesign(UNIT_DESIGN, parameters)).toMatchObject({
    varianceReduction: [NaN],
    selectedCandidateRows: [0xffffffff],
    validity: 0,
    iterationCount: 0,
    converged: 0,
    iterationLimitReached: 0
  });
});

it('rejects replay words with no latent variance on the CPU', () => {
  const result = runCPUTwin(UNIT_DESIGN, Float32Array.of(1, 1, 1, 0, 2, 0, 0, 1));
  expect([result.validity[0], result.status.converged[0]]).toEqual([0, 0]);
  expect(result.varianceReduction[0]).toBeNaN();
});

it('accepts positive latent variance from a nugget alone', () => {
  const design = {...UNIT_DESIGN, sill: 0, nugget: 1, measurementErrorVariance: 1};
  expect(runInterpretedDesign(design)).toMatchObject({
    varianceReduction: [expect.closeTo(0.5, 6)],
    selectedCandidateRows: [0],
    validity: 1
  });
  expect(runCPUTwin(design).validity[0]).toBe(1);
});

it('refuses to pack a latent variance erased by float32 normalization', () => {
  const destination = new Float32Array(8).fill(17);
  expect(() =>
    getGPUKrigingVarianceReductionParameterValues(
      {model: 'gaussian', range: 1, sill: 1e-20},
      1e30,
      destination
    )
  ).toThrow(/latent variance.*positive/);
  expect(Array.from(destination)).toEqual(new Array(8).fill(17));
});
