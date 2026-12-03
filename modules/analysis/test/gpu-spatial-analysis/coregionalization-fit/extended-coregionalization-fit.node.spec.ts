// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUCoregionalizationFitParameterValues,
  getGPUCoregionalizationFitParameterValues,
  type CoregionalizationFitOptions,
  type CoregionalizationStructure
} from '../../../src/dataframe-analysis/pair-statistics/coregionalization-parameters';
import {
  CPUCoregionalizationFitOperation,
  computeCoregionalizationFitOnCPU,
  fitLinearModelOfCoregionalization
} from '../../../src/dataframe-analysis/pair-statistics/cpu-coregionalization-fit-operation';
import {
  GPUCoregionalizationFitOperation,
  type CoregionalizationFitOperationProps
} from '../../../src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit-operation';
import {
  GPUCoregionalizationFit,
  type GPUCoregionalizationFitProps
} from '../../../src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit';
import {
  createKernelAuditContext,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  EXTENDED_SWEEP_CASES,
  getExtendedFitMaximumError,
  getExtendedMixedScaleCase,
  getExtendedOverflowCase,
  getExtendedProjectionCase,
  getExtendedSweepCase,
  reconstructExtendedFitMatrices
} from './extended-coregionalization-oracle';

function createExtendedProps({view}: KernelAuditContext): GPUCoregionalizationFitProps {
  return {
    id: 'large-fit',
    layout: 'extended',
    variableCount: 8,
    structureCount: 8,
    maximumIterations: 4,
    distances: view('float32', 2),
    pairCounts: view('uint32', 2),
    semivariances: view('float32', 72),
    parameters: view('float32', 33),
    output: {
      matrices: view('float32', 512),
      loadings: view('float32', 512),
      diagnostics: view('float32x4', 1),
      status: {
        validity: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  };
}

it('declares all extended squares and triangles with the captured shape and gated budget', () => {
  const context = createKernelAuditContext('extended-fit');
  try {
    const props = createExtendedProps(context);
    const fit = new GPUCoregionalizationFit(props);
    props.layout = 'standard';
    props.variableCount = 2;
    props.structureCount = 1;
    props.maximumIterations = 0;
    expect(fit.props.layout).toBe('extended');
    const nodes = fit.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(11);
    expect(fit.estimatedCommandNodeCount).toBe(nodes.length);
    const sweeps = nodes.filter(node => node.id.startsWith('large-fit-sweep-'));
    expect(sweeps).toHaveLength(4);
    for (const sweep of sweeps) {
      expect(sweep.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    const [kernel] = getGPUCommandNodeKernelSources(sweeps);
    expect(kernel.source).toContain('const VARIABLE_COUNT: u32 = 8u;');
    expect(kernel.source).toContain('const STRUCTURE_COUNT: u32 = 8u;');
    expect(kernel.source).toContain('const TRIANGLE_COUNT: u32 = 36u;');
    expect(kernel.source).toContain('const COEFFICIENT_COUNT: u32 = 512u;');
    expect(kernel.source).toContain('getSymmetricEigen_8(&matrix, &vectors, VARIABLE_COUNT');
    expect(kernel.source).toContain('hasResolvedCoregionalizationPairs(&matrix)');
  } finally {
    context.device.destroy();
  }
});

it('refuses invalid layouts, out-of-range counts, malformed ports and output aliasing', () => {
  const context = createKernelAuditContext('extended-fit-refusals');
  try {
    const props = createExtendedProps(context);
    const {output} = props;
    const cases: [Partial<GPUCoregionalizationFitProps>, RegExp][] = [
      [
        {layout: 'unknown' as CoregionalizationFitOptions['layout']},
        /layout must be standard or extended/
      ],
      [{layout: undefined}, /variableCount must be an integer in \[2, 4\]/],
      [{layout: 'standard', variableCount: 4}, /structureCount must be an integer in \[1, 4\]/],
      [{variableCount: 9}, /variableCount must be an integer in \[2, 8\]/],
      [{structureCount: 9}, /structureCount must be an integer in \[1, 8\]/],
      [{maximumIterations: 1025}, /maximumIterations must be an integer in \[0, 1024\]/],
      [{distances: context.view('float32', 257)}, /distances.length must be an integer/],
      [
        {
          distances: context.view(
            'uint32',
            2
          ) as unknown as GPUCoregionalizationFitProps['distances']
        },
        /distances must be packed, uint32-aligned float32 GPU data/
      ],
      [{pairCounts: context.view('uint32', 1)}, /pairCounts.length must equal distances.length/],
      [{semivariances: context.view('float32', 71)}, /semivariances.length must equal/],
      [{parameters: context.view('float32', 32)}, /parameters.length must be at least 1 \+ 4/],
      [
        {output: {...output, matrices: context.view('float32', 511)}},
        /output matrices and loadings lengths/
      ],
      [
        {output: {...output, diagnostics: context.view('float32x4', 0)}},
        /output diagnostics and status views must contain at least one row$/
      ],
      [{output: {...output, loadings: output.matrices}}, /output views must use distinct buffers/],
      [{parameters: output.matrices}, /outputs must not share buffers with inputs/]
    ];
    for (const [overrides, message] of cases) {
      expect(() => new GPUCoregionalizationFit({...props, ...overrides})).toThrow(
        new RegExp(`^large-fit ${message.source}`)
      );
    }
  } finally {
    context.device.destroy();
  }
});

it('rejects extra or missing writable status views before declaring the GPU graph', () => {
  const context = createKernelAuditContext('extended-fit-status');
  try {
    const props = createExtendedProps(context);
    const {output} = props;
    const extraStatus = {...output.status, complete: context.view('uint32', 1)};
    expect(
      () => new GPUCoregionalizationFit({...props, output: {...output, status: extraStatus}})
    ).toThrow(/large-fit output\.status\.complete has no writer/);
    const missingStatus: Partial<typeof output.status> = {...output.status};
    delete missingStatus.invalidCount;
    expect(
      () =>
        new GPUCoregionalizationFit({
          ...props,
          output: {...output, status: missingStatus as typeof output.status}
        })
    ).toThrow(/large-fit output\.status\.invalidCount must be a uint32 view/);
  } finally {
    context.device.destroy();
  }
});

it.each([
  ['GPU', GPUCoregionalizationFitOperation],
  ['CPU', CPUCoregionalizationFitOperation]
] as const)('%s operation rejects extra or missing writable status names at construction', (_backend, Operation) => {
  const props: CoregionalizationFitOperationProps = {
    id: 'large-fit',
    layout: 'extended',
    variableCount: 6,
    structureCount: 8,
    distances: 'distances',
    pairCounts: 'pairCounts',
    semivariances: 'semivariances',
    parameters: 'parameters',
    output: {
      matrices: 'matrices',
      loadings: 'loadings',
      diagnostics: 'diagnostics',
      status: {
        validity: 'validity',
        iterationCount: 'iterationCount',
        converged: 'converged',
        iterationLimitReached: 'iterationLimitReached',
        invalidCount: 'invalidCount'
      }
    }
  };
  const {output} = props;
  const extraStatus = {...output.status, complete: 'complete'};
  expect(() => new Operation({...props, output: {...output, status: extraStatus}})).toThrow(
    /large-fit output\.status\.complete has no writer/
  );
  const missingStatus: Partial<typeof output.status> = {...output.status};
  delete missingStatus.invalidCount;
  expect(
    () =>
      new Operation({
        ...props,
        output: {...output, status: missingStatus as typeof output.status}
      })
  ).toThrow(/large-fit output\.status\.invalidCount must be a non-empty graph value name/);
});

it('rejects different writable handles imported from one physical buffer', () => {
  const context = createKernelAuditContext('extended-fit-physical-alias');
  const buffer = context.device.createBuffer({byteLength: 512 * 4, usage: Buffer.STORAGE});
  try {
    const props = createExtendedProps(context);
    const matrices = importGraphBuffer(context.graph, 'matrix-import', buffer, 'float32', 512);
    const loadings = importGraphBuffer(context.graph, 'factor-import', buffer, 'float32', 512);
    expect(matrices.buffer).not.toBe(loadings.buffer);
    expect(
      () =>
        new GPUCoregionalizationFit({
          ...props,
          output: {...props.output, matrices, loadings}
        })
    ).toThrow(/large-fit output views must use distinct buffers/);
  } finally {
    buffer.destroy();
    context.device.destroy();
  }
});

it('packs the eighth structure, preserving padding and leaving the target intact on refusal', () => {
  const nugget: CoregionalizationStructure = {model: 'spherical', range: 1, sill: 0, nugget: 1};
  const structures: CoregionalizationStructure[] = [
    ...Array.from({length: 7}, (_, index) => ({...nugget, range: index + 1})),
    {model: 'spherical', range: 2, sill: 1}
  ];
  const destination = new Float32Array(34).fill(-777);
  const before = destination.slice();
  expect(() => getGPUCoregionalizationFitParameterValues(structures, 1e-5, destination)).toThrow(
    /coregionalization-fit.*structures.length.*\[1, 4\]/
  );
  expect(() =>
    getGPUCoregionalizationFitParameterValues(
      [...structures, nugget],
      1e-5,
      destination,
      'extended'
    )
  ).toThrow(/coregionalization-fit.*structures.length.*\[1, 8\]/);
  expect(() =>
    getGPUCoregionalizationFitParameterValues(
      [...structures.slice(0, 7), {...structures[7], range: 0}],
      1e-5,
      destination,
      'extended'
    )
  ).toThrow(/coregionalization-fit.*structures\[7\].*range must be positive/);
  expect(destination).toEqual(before);
  expect(getGPUCoregionalizationFitParameterValues(structures, 1e-5, destination, 'extended')).toBe(
    destination
  );
  expect(destination.subarray(0, 33)).toEqual(getExtendedSweepCase(1).input.parameters);
  expect(destination[33]).toBe(-777);
});

it.each([0, 1, 4])('CPU projects a signed 8×8 matrix with a %i-sweep budget', maximumIterations => {
  const fixture = getExtendedProjectionCase(maximumIterations);
  const result = computeCoregionalizationFitOnCPU(fixture.input, fixture.options);
  expect(getExtendedFitMaximumError(result.matrices, fixture.matrices)).toBeLessThan(1e-6);
  expect(
    getExtendedFitMaximumError(reconstructExtendedFitMatrices(result.loadings, 8), fixture.matrices)
  ).toBeLessThan(1e-6);
  expect(result.diagnostics[0]).toBeCloseTo(fixture.residual, 6);
  expect(result.diagnostics[1]).toBeCloseTo(fixture.relativeChange, 6);
  expect(Array.from(result.diagnostics.subarray(2))).toEqual([2, 4]);
  expect(result.validity[0]).toBe(1);
  expect(result.invalidCount[0]).toBe(1);
  expect(result.iterationCount[0]).toBe(fixture.iterationCount);
  expect(result.converged[0]).toBe(fixture.converged);
  expect(result.iterationLimitReached[0]).toBe(fixture.iterationLimitReached);
});

it.each(
  EXTENDED_SWEEP_CASES
)('CPU updates %i sweeps with the spherical block in slot %i', (maximumIterations, sphericalSlot) => {
  const fixture = getExtendedSweepCase(maximumIterations, sphericalSlot);
  const result = computeCoregionalizationFitOnCPU(fixture.input, fixture.options);
  expect(getExtendedFitMaximumError(result.matrices, fixture.matrices)).toBeLessThan(1e-6);
  expect(
    getExtendedFitMaximumError(reconstructExtendedFitMatrices(result.loadings, 6), fixture.matrices)
  ).toBeLessThan(1e-6);
  expect(result.diagnostics[0]).toBeCloseTo(fixture.residual, 6);
  expect(result.diagnostics[1]).toBeCloseTo(fixture.relativeChange, 6);
  expect(result.validity[0]).toBe(1);
  expect(result.invalidCount[0]).toBe(0);
  expect(result.iterationCount[0]).toBe(maximumIterations);
  expect(result.converged[0]).toBe(0);
  expect(result.iterationLimitReached[0]).toBe(1);
});

it('retains both mixed-scale cross entries with zero residual to numerical precision on CPU', () => {
  const fixture = getExtendedMixedScaleCase();
  const result = computeCoregionalizationFitOnCPU(fixture.input, fixture.options);
  expect(result.matrices[55]).toBeCloseTo(1, 6);
  expect(result.matrices[62]).toBeCloseTo(1, 6);
  expect(result.diagnostics[0]).toBeCloseTo(0, 10);
  expect(result.validity[0]).toBe(1);
  expect(result.converged[0]).toBe(1);
  expect(result.iterationCount[0]).toBe(2);
});

it('retains the standard result words in both CPU layouts', () => {
  const input = {
    distances: Float32Array.of(1),
    pairCounts: Uint32Array.of(10),
    semivariances: Float32Array.of(2, -1, 3),
    parameters: Float32Array.of(1e-5, 0, 0, 1, 1)
  };
  const options = {variableCount: 2, structureCount: 1};
  // Pre-change two-variable Jacobi result for [[2, -1], [-1, 3]], including the small
  // float64 reconstruction residual before rounding the output matrices to float32.
  const words = (values: Float32Array) => Array.from(new Uint32Array(values.buffer));
  for (const layout of [undefined, 'extended'] as const) {
    const result = computeCoregionalizationFitOnCPU(input, {...options, layout});
    expect(words(result.matrices)).toEqual([0x40000000, 0xbf800000, 0xbf800000, 0x40400000]);
    expect(words(result.loadings)).toEqual([0x3f800000, 0xbf800000, 0x3f1e377a, 0x3fcf1bbd]);
    expect(words(result.diagnostics)).toEqual([0x0da80000, 0, 0x3f800000, 0x41200000]);
    expect(result.validity[0]).toBe(1);
    expect(result.iterationCount[0]).toBe(2);
    expect(result.converged[0]).toBe(1);
    expect(result.iterationLimitReached[0]).toBe(0);
    expect(result.invalidCount[0]).toBe(0);
  }
});

it('keeps kriging-compatible limits even when an options variable carries the extended layout', () => {
  const options = {
    layout: 'extended' as const,
    variableCount: 5,
    structures: [{model: 'spherical' as const, range: 1, sill: 0, nugget: 1}]
  };
  expect(() =>
    fitLinearModelOfCoregionalization(
      {
        distances: Float32Array.of(1),
        pairCounts: Uint32Array.of(1),
        semivariances: Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1)
      },
      options
    )
  ).toThrow(/coregionalization-fit variableCount must be an integer in \[2, 4\]/);
});

it('packs and fits a nine-variable, nine-structure CPU layout and checks its own bounds', () => {
  const nugget: CoregionalizationStructure = {model: 'spherical', range: 1, sill: 0, nugget: 1};
  const structures = Array<CoregionalizationStructure>(9).fill(nugget);
  const parameters = getCPUCoregionalizationFitParameterValues(
    structures,
    1e-5,
    undefined,
    'extended'
  );
  expect(parameters).toHaveLength(37);
  expect(Array.from(parameters.subarray(33))).toEqual([0, 1, 0, 1]);
  const semivariances = new Float32Array(45);
  let diagonal = 0;
  for (let row = 0; row < 9; row++) {
    semivariances[diagonal] = 1;
    diagonal += 9 - row;
  }
  const input = {
    distances: Float32Array.of(1),
    pairCounts: Uint32Array.of(1),
    semivariances,
    parameters
  };
  const options = {layout: 'extended' as const, variableCount: 9, structureCount: 9};
  const result = computeCoregionalizationFitOnCPU(input, options);
  const expected = Array.from({length: 729}, (_, index) => Number(index < 81 && index % 10 === 0));
  expect(Array.from(result.matrices)).toEqual(expected);
  expect(reconstructExtendedFitMatrices(result.loadings, 9)).toEqual(expected);
  expect(Array.from(result.diagnostics)).toEqual([0, 0, 1, 1]);
  expect(result.validity[0]).toBe(1);
  expect(result.converged[0]).toBe(1);
  expect(() => computeCoregionalizationFitOnCPU(input, {...options, variableCount: 33})).toThrow(
    /coregionalization-fit variableCount must be an integer in \[2, 32\]/
  );
  expect(() => computeCoregionalizationFitOnCPU(input, {...options, structureCount: 65})).toThrow(
    /coregionalization-fit structureCount must be an integer in \[1, 64\]/
  );
  expect(() =>
    computeCoregionalizationFitOnCPU(
      {...input, distances: new Float32Array(16_385)},
      {...options, structureCount: 64}
    )
  ).toThrow(/coregionalization-fit distances\.length must be an integer in \[0, 16384\]/);
  expect(() =>
    getCPUCoregionalizationFitParameterValues(
      Array<CoregionalizationStructure>(65).fill(nugget),
      1e-5,
      undefined,
      'extended'
    )
  ).toThrow(/coregionalization-fit structures\.length must be an integer in \[1, 64\]/);
});

it('rejects a float32-overflowing total sill in raw CPU parameters and the packer', () => {
  const {input, options} = getExtendedOverflowCase();
  const result = computeCoregionalizationFitOnCPU(input, options);
  expect(result.validity[0]).toBe(0);
  expect(result.iterationCount[0]).toBe(0);
  expect(result.converged[0]).toBe(0);
  expect(result.iterationLimitReached[0]).toBe(0);
  expect(result.invalidCount[0]).toBe(0);
  expect(result.matrices.every(Number.isNaN)).toBe(true);
  expect(result.loadings.every(Number.isNaN)).toBe(true);
  expect(Array.from(result.diagnostics)).toEqual([Number.NaN, Number.NaN, 1, 1]);
  const nugget: CoregionalizationStructure = {model: 'spherical', range: 1, sill: 0, nugget: 1};
  const structures = [
    ...Array<CoregionalizationStructure>(7).fill(nugget),
    {...nugget, nugget: 2 ** 127, sill: 2 ** 127}
  ];
  expect(() =>
    getCPUCoregionalizationFitParameterValues(structures, 1e-5, undefined, 'extended')
  ).toThrow(/coregionalization-fit structures\[7\].*float32-finite total/);
});
