// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {afterAll, expect, it} from 'vitest';
import {
  GPULocalKriging,
  type GPULocalKrigingProps
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging';
import {
  GPU_LOCAL_KRIGING_PARAMETER_LENGTH,
  getGPULocalKrigingParameterLength,
  getGPULocalKrigingParameterValues
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/prediction-covariance';
import {
  GPULocalKrigingOperation,
  type LocalKrigingOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging-operation';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  getCokrigingFixture,
  getLegacyCokrigingFixture,
  solveCokrigingOnCPU
} from './extended-local-cokriging-oracle';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function getViews() {
  const graph = new GPUCommandGraph(device);
  const positions = createTransientView(graph, 'positions', 'float32x2', 16);
  const observations = createTransientView(graph, 'observations', 'float32x4', 16);
  const supports = createTransientView(graph, 'supports', 'float32x2', 1);
  const values = createTransientView(graph, 'values', 'float32x4', 1);
  const status = createTransientView(graph, 'status', 'uint32', 1);
  const parameters = createTransientView(graph, 'fit-models', 'float32', 33);
  const matrices = createTransientView(graph, 'fit-matrices', 'float32', 512);
  const fit = {
    variableCount: 8,
    structureCount: 8,
    parameters,
    output: {
      matrices,
      status: {
        validity: createTransientView(graph, 'fit-validity', 'uint32', 1),
        converged: createTransientView(graph, 'fit-converged', 'uint32', 1),
        iterationLimitReached: createTransientView(graph, 'fit-limit', 'uint32', 1)
      }
    }
  };
  const props = {
    id: 'check-lmc',
    mode: 'co-kriging',
    layout: 'extended',
    positions,
    observations,
    supports,
    coKrigingMean: 'ordinary',
    neighborCount: 16,
    targetVariable: 7,
    output: {values, status},
    coregionalizationFit: fit
  } satisfies GPULocalKrigingProps;
  return {graph, props, fit};
}

it('bounds the layouts, sources and matrix dimensions at construction', () => {
  const {graph, props, fit} = getViews();
  const packed = createTransientView(graph, 'packed', 'float32', 548);
  const shortPacked = createTransientView(graph, 'short-packed', 'float32', 547);
  const raw = {...props, coregionalizationFit: undefined, parameters: packed};
  const cases = [
    [{...props, layout: 'other' as never}, 'layout must be standard or extended'],
    [{...props, mode: 'ordinary'}, "layout 'extended' requires mode 'co-kriging'"],
    [{...props, layout: undefined}, "coregionalizationFit requires layout 'extended'"],
    [{...props, parameters: packed}, 'coregionalizationFit must be the only covariance source'],
    [{...props, coregionalizationFit: null as never}, 'coregionalizationFit must be a fit port'],
    [
      {...props, coregionalizationFit: {...fit, output: undefined as never}},
      'coregionalizationFit.output must provide matrices and status'
    ],
    [
      {
        ...props,
        coregionalizationFit: {...fit, output: {...fit.output, status: undefined as never}}
      },
      'coregionalizationFit.output.status must provide validity, converged and iterationLimitReached'
    ],
    [{...raw, variableCount: 9}, 'variableCount must be an integer in [2, 8]'],
    [
      {...raw, covarianceStructureCount: 9},
      'covarianceStructureCount must be an integer in [1, 8]'
    ],
    [
      {...raw, variableCount: 8, covarianceStructureCount: 8, parameters: shortPacked},
      'parameters.length must be at least 548'
    ],
    [
      {...raw, layout: undefined, variableCount: 8, targetVariable: 0},
      'variableCount must be an integer in [2, 4]'
    ],
    [{...props, variableCount: 7}, 'coregionalizationFit.variableCount must match variableCount'],
    [
      {...props, covarianceStructureCount: 7},
      'coregionalizationFit.structureCount must match covarianceStructureCount'
    ]
  ] satisfies readonly (readonly [GPULocalKrigingProps, string])[];
  for (const [options, message] of cases) {
    expect(() => new GPULocalKriging(options)).toThrow(`check-lmc ${message}`);
  }
  const legacyOverLimit = () =>
    new GPULocalKriging({
      ...raw,
      layout: undefined,
      targetVariable: 0,
      covarianceStructureCount: 8
    });
  expect(legacyOverLimit).toThrow(/^check-lmc parameters must be float32/);
  expect(legacyOverLimit).toThrow('covarianceStructureCount must be an integer in [1, 4]');
  expect(
    () =>
      new GPULocalKriging({
        ...props,
        coregionalizationFit: {
          ...fit,
          parameters: createTransientView(graph, 'short-models', 'float32', 32)
        }
      })
  ).toThrow('check-lmc coregionalizationFit.parameters.length must be at least 33');
  expect(
    () =>
      new GPULocalKriging({
        ...props,
        coregionalizationFit: {
          ...fit,
          output: {
            ...fit.output,
            matrices: createTransientView(graph, 'short-matrices', 'float32', 511)
          }
        }
      })
  ).toThrow('check-lmc coregionalizationFit.output.matrices.length must be at least 512');
  const wrongValidity = fit.parameters as unknown as GraphDataView<'uint32'>;
  expect(
    () =>
      new GPULocalKriging({
        ...props,
        coregionalizationFit: {
          ...fit,
          output: {...fit.output, status: {...fit.output.status, validity: wrongValidity}}
        }
      })
  ).toThrow('check-lmc coregionalizationFit.output.status.validity must have format uint32');
  expect(
    () =>
      new GPULocalKriging({
        ...props,
        output: {...props.output, status: fit.output.status.validity}
      })
  ).toThrow('check-lmc outputs must not share buffers with inputs');
});

it('captures the live fit views and specializes the eight-variable matrix and drift strides', () => {
  const {graph, props, fit} = getViews();
  const originalMatrices = fit.output.matrices;
  const originalConverged = fit.output.status.converged;
  const contributor = new GPULocalKriging(props);
  fit.variableCount = 2;
  fit.structureCount = 1;
  fit.output.matrices = fit.parameters;
  fit.output.status.converged = fit.output.status.validity;
  expect(contributor.props.coregionalizationFit?.output.matrices).toBe(originalMatrices);
  expect(contributor.props.coregionalizationFit?.output.status.converged).toBe(originalConverged);
  expect(contributor.solver).toBe('private');
  const nodes = contributor.getCommandNodes(graph);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  expect(kernels).toHaveLength(2);
  expect(kernels[0].source).toContain('@workgroup_size(32)');
  expect(kernels[0].source).toContain('if (index >= INVOCATION_COUNT)');
  expect(kernels[0].constants['INVOCATION_COUNT']).toBe(1);
  expect(kernels[0].source).not.toContain('4294967296u');
  expect(kernels[0].source).toContain('MATRIX_STRIDE: u32 = 64u');
  expect(kernels[0].source).toContain('COEFFICIENT_OFFSET: u32 = 36u');
  expect(kernels[0].source).toContain('fitParametersOffset + 1u + 4u * structure');
  expect(kernels[0].source).toContain('matricesOffset + coefficientIndex');
  expect(kernels[1].source).not.toContain('var<private> crossCoefficients');
  expect(kernels[1].source).toContain(
    'params[paramsOffset + 36u + structure * 64u + firstVariable * 8u + secondVariable]'
  );
  expect(kernels[1].source).toContain('floor(values.x) != values.x');
  expect(kernels[1].source).toContain('!isFiniteValue(totalSill)');
  expect(kernels[1].source).toContain('DRIFT_COUNT: u32 = 8u');
  expect(kernels[1].source).toContain('factorDenseLU_24(');
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
});

it('audits memory for a private solve with 32 neighbors and eight ordinary constraints', () => {
  const {graph, props} = getViews();
  const contributor = new GPULocalKriging({
    ...props,
    positions: createTransientView(graph, 'full-positions', 'float32x2', 32),
    observations: createTransientView(graph, 'full-observations', 'float32x4', 32),
    neighborCount: 32
  });
  const [, kernel] = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
  expect(kernel.source).toContain('factorDenseLU_40(');
  expect(kernel.source).toContain('DRIFT_COUNT: u32 = 8u');
  const memoryFindings = auditWGSLModule(kernel.source, kernel.constants).filter(({check}) =>
    ['private bytes', 'function bytes', 'unresolved memory layout'].includes(check)
  );
  expect(memoryFindings).toEqual([]);
});

it('packs all eight structures after the unchanged header and accepts eight-variable updates', () => {
  const {graph, props} = getViews();
  const {structures} = getCokrigingFixture();
  const options = {variableCount: 8, coregionalizationModels: structures};
  const length = getGPULocalKrigingParameterLength(8, 8);
  expect(GPU_LOCAL_KRIGING_PARAMETER_LENGTH).toBe(8);
  expect(getGPULocalKrigingParameterLength(4, 4)).toBe(84);
  expect(length).toBe(548);
  const destination = new Float32Array(length + 1).fill(99);
  expect(getGPULocalKrigingParameterValues({...options, layout: 'extended'}, destination)).toBe(
    destination
  );
  expect(Array.from(destination.slice(0, 4))).toEqual([2.25, 0, 0, 0]);
  expect(Array.from(destination.slice(32, 36))).toEqual([0, 0.125, 1, 5.5]);
  expect(destination[36 + 7 * 64 + 7]).toBe(-1);
  expect(destination[547]).toBe(2);
  expect(destination[548]).toBe(99);
  expect(() => getGPULocalKrigingParameterValues(options)).toThrow(
    'coregionalizationModels must contain 1..4 structures'
  );
  expect(() =>
    getGPULocalKrigingParameterValues({...options, layout: 'extended', variableCount: 9})
  ).toThrow('getGPULocalKrigingParameterValues variableCount must be an integer in [2, 8]');
  expect(() =>
    getGPULocalKrigingParameterValues({
      ...options,
      layout: 'extended',
      coregionalizationModels: [...structures, structures[0]]
    })
  ).toThrow(
    'getGPULocalKrigingParameterValues coregionalizationModels.length must be an integer in [1, 8]'
  );
  const contributor = new GPULocalKriging({...props, ...options, coregionalizationFit: undefined});
  expect(() => contributor.setCovariance({...options, layout: 'standard'})).toThrow(
    'check-lmc setCovariance must preserve layout'
  );
  expect(() => contributor.setCovariance(options)).not.toThrow();
  expect(getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph))[0].source).toContain(
    'params[paramsOffset + 36u + structure * 64u + firstVariable * 8u + secondVariable]'
  );
});

it('pins every standard four-by-four parameter word to the hand-packed model', () => {
  const {structures, legacyParameters} = getLegacyCokrigingFixture();
  const packed = getGPULocalKrigingParameterValues({
    variableCount: 4,
    coregionalizationModels: structures
  });
  expect(new Uint32Array(packed.buffer)).toEqual(new Uint32Array(legacyParameters.buffer));
});

it('refuses an extended model when the float32 total sill overflows before loading', () => {
  const options = {
    variableCount: 2,
    coregionalizationModels: [
      {
        covariance: {model: 'spherical' as const, range: 1, sill: 2e38, nugget: 2e38},
        loadings: [0.5, 0, 0, 0.5]
      }
    ]
  };
  expect(Number.isFinite(getGPULocalKrigingParameterValues(options)[0])).toBe(true);
  expect(() => getGPULocalKrigingParameterValues({...options, layout: 'extended'})).toThrow(
    'getGPULocalKrigingParameterValues coregionalizationModels[0] nugget plus sill must be positive and finite in float32'
  );
});

it('checks both update counts from one snapshot even when the packed lengths match', () => {
  const {props} = getViews();
  const initial = getCokrigingFixture(6, 1);
  const replacement = getCokrigingFixture(4, 2);
  expect(getGPULocalKrigingParameterLength(1, 6)).toBe(getGPULocalKrigingParameterLength(2, 4));
  const contributor = new GPULocalKriging({
    ...props,
    coregionalizationFit: undefined,
    variableCount: initial.variableCount,
    targetVariable: initial.targetVariable,
    coregionalizationModels: initial.structures
  });
  let countReads = 0;
  expect(() =>
    contributor.setCovariance({
      coregionalizationModels: replacement.structures,
      get variableCount() {
        countReads++;
        return countReads === 1 ? 4 : 6;
      }
    })
  ).toThrow('check-lmc setCovariance must preserve covarianceStructureCount and variableCount');
  expect(countReads).toBe(1);
  expect(() =>
    contributor.setCovariance({
      variableCount: initial.variableCount,
      coregionalizationModels: initial.structures
    })
  ).not.toThrow();
});

it('captures named fit ports and declares exact operation output lengths', () => {
  const props: LocalKrigingOperationProps = {
    mode: 'co-kriging',
    layout: 'extended',
    positions: 'positions',
    observations: 'observations',
    supports: 'supports',
    queryCount: 2,
    neighborCount: 16,
    coregionalizationFit: {
      variableCount: 8,
      structureCount: 8,
      parameters: 'models',
      output: {
        matrices: 'matrices',
        status: {validity: 'validity', converged: 'converged', iterationLimitReached: 'limit'}
      }
    },
    output: {values: 'predictions', status: 'status', weights: 'weights'}
  };
  const operation = new GPULocalKrigingOperation(props);
  props.coregionalizationFit!.output.status.converged = 'mutated';
  expect(operation.inputs).toMatchObject({
    fitParameters: 'models',
    fitMatrices: 'matrices',
    fitConverged: 'converged'
  });
  expect(operation.getOutput('weights')).toEqual({value: 'weights', format: 'float32', length: 32});
  expect(() => new GPULocalKrigingOperation({...props, queryCount: -1})).toThrow(
    'local-kriging queryCount must be an integer in [0,'
  );
  expect(() => new GPULocalKrigingOperation({...props, supportCount: 65})).toThrow(
    'local-kriging supportCount must be an integer in [1, 64]'
  );
  expect(() => new GPULocalKrigingOperation({...props, neighborCount: 33})).toThrow(
    'local-kriging neighborCount must be an integer in [1, 32]'
  );
  expect(
    () => new GPULocalKrigingOperation({...props, output: {...props.output, status: 'matrices'}})
  ).toThrow(
    'local-kriging outputs.status must name a graph value ("matrices") that no other port uses'
  );
  const unsupported = {complete: 'candidateComplete', overflow: 'candidateOverflow'};
  expect(() => new GPULocalKrigingOperation({...props, neighborhoodStatus: unsupported})).toThrow(
    'local-kriging neighborhoodStatus.complete requires a completeness-aware consumer'
  );
  const withOverflow = new GPULocalKrigingOperation({
    ...props,
    neighborhoodStatus: {overflow: 'candidateOverflow'}
  });
  expect(withOverflow.inputs['neighborhoodOverflow']).toBe('candidateOverflow');
});

it('solves a hand-computed signed cross and rejects duplicate zero-error observations', () => {
  const {variableCount, targetVariable} = getCokrigingFixture();
  const matrix = new Array<number>(64).fill(0);
  matrix[0] = 2;
  matrix[7] = matrix[56] = -1;
  matrix[63] = 3;
  const observation = {position: [0, 0] as const, value: 10, variable: 0, error: 0.5};
  const input = {
    variableCount,
    targetVariable,
    means: [2, 0, 0, 0, 0, 0, 0, 7],
    observations: [observation],
    supports: [{position: [0.5, 0] as const, weight: 1}],
    structures: [{matrix, sill: 1, nugget: 0, range: 1}]
  };
  // Spherical correlation 5/16 and total observation variance 5/2 give weight -1/8.
  expect(solveCokrigingOnCPU(input)).toEqual({
    status: 0,
    prediction: 6,
    variance: 3 - 5 / 128,
    weights: [-1 / 8]
  });
  const duplicate = {...observation, error: 0};
  expect(solveCokrigingOnCPU({...input, observations: [duplicate, duplicate]}).status).toBe(2);
  expect(solveCokrigingOnCPU({...input, observations: []}).status).toBe(1);
});
