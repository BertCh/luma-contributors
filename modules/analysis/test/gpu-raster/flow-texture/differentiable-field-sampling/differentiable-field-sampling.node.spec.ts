// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {createGPULocalSpatialFrame} from '../../../../src/analysis-core/contracts/spatial-frame';
import {
  getGPUDifferentiableFieldSamplingParameterValues,
  getGPUFlowParameterInverseParameterValues,
  GPUDifferentiableFieldSampling,
  GPUFlowParameterInverse,
  type GPUDifferentiableFieldSamplingProps,
  type GPUFlowParameterInverseProps
} from '../../../../src/raster-analysis/flow-texture/differentiable-field-sampling/index';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../../analysis-core/kernel-audit/kernel-audit-context';
import {
  AFFINE_FIELD,
  computeVectorLoss,
  differenceVelocity,
  FIT_DIRECTIONS,
  FIT_POSITIONS,
  fitAffineLag,
  interpolateVelocity,
  predictVelocities,
  PRODUCT_FIELD,
  SIGNED_FIELD
} from './differentiable-field-sampling-oracle';

type ViewFactory = ReturnType<typeof createKernelAuditContext>['view'];

function createSamplingProps(view: ViewFactory): GPUDifferentiableFieldSamplingProps {
  return {
    velocities: view('float32x2', 6),
    fieldValidity: view('uint32', 6),
    fieldWidth: 3,
    fieldHeight: 2,
    positions: view('float32x2', 2),
    parameters: view('float32', 4),
    output: {
      velocities: view('float32x2', 2),
      jacobians: view('float32x4', 2),
      validity: view('uint32', 2)
    }
  };
}

function createInverseProps(view: ViewFactory): GPUFlowParameterInverseProps {
  const sampling = createSamplingProps(view);
  return {
    ...sampling,
    directions: view('float32x2', 2),
    observedVelocities: view('float32x2', 2),
    parameters: view('float32', 9),
    mask: view('uint32', 2),
    maximumIterations: 2,
    output: {
      fittedParameter: view('float32', 1),
      gradient: view('float32', 1),
      residual: view('float32', 1),
      sensitivity: view('float32', 1),
      lossHistory: view('float32', 3),
      validity: view('uint32', 1),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1),
        unresolvedCount: view('uint32', 1)
      }
    }
  };
}

it('checks signed affine interpolation, clamping, support and both position derivatives', () => {
  expect(interpolateVelocity(SIGNED_FIELD, 12, 17)).toEqual([6, -4]);
  expect(differenceVelocity(SIGNED_FIELD, 12, 17)).toEqual([2, -1.5, -3, 0.5]);
  expect(interpolateVelocity(SIGNED_FIELD, 10, 17)).toEqual([4, -2.5]);
  expect(differenceVelocity(SIGNED_FIELD, 10.5, 17)).toEqual([0, 0, -3, 0.5]);
  expect(interpolateVelocity(SIGNED_FIELD, 15, 14)).toEqual([21, -10]);
  expect(interpolateVelocity(SIGNED_FIELD, 16, 17)).toEqual([NaN, NaN]);
  expect(interpolateVelocity(SIGNED_FIELD, 11, 12)).toEqual([NaN, NaN]);
  expect(
    interpolateVelocity(
      {
        ...SIGNED_FIELD,
        validity: Uint32Array.of(1, 0, 1, 1, 1, 1)
      },
      11,
      18
    )
  ).toEqual([NaN, NaN]);
  expect(differenceVelocity(PRODUCT_FIELD, 0.75, 1.125)).toEqual([0.625, 0, 0.25, 0]);
});

it('checks the inverse normal equation and the backtracking fixture by hand', () => {
  const observations = predictVelocities(AFFINE_FIELD, FIT_POSITIONS, FIT_DIRECTIONS, 0.5);
  const loss = (parameter: number) =>
    computeVectorLoss(
      predictVelocities(AFFINE_FIELD, FIT_POSITIONS, FIT_DIRECTIONS, parameter),
      observations
    );
  expect(fitAffineLag(observations, 0, 1)).toBe(0.5);
  expect(fitAffineLag(observations, 0, 0.375)).toBe(0.375);
  expect(loss(0.25)).toBe(0.162109375);
  expect((loss(0.25 + 1 / 1024) - loss(0.25 - 1 / 1024)) * 512).toBe(-1.296875);
  expect(interpolateVelocity(PRODUCT_FIELD, 0.625, 0.625)).toEqual([1 / 64, 0]);
  expect(
    computeVectorLoss(interpolateVelocity(PRODUCT_FIELD, 1.375, 1.375), [0.25, 0])
  ).toBeGreaterThan(computeVectorLoss([1 / 64, 0], [0.25, 0]));
  expect(interpolateVelocity(PRODUCT_FIELD, 1, 1)).toEqual([0.25, 0]);
});

it('packs signed placement in a local frame and refuses invalid packed fit arguments', () => {
  const fieldPlacement = {origin: [1e8 + 10, -1e8 + 20], cellSize: [2, -4]} as const;
  const sampling = {fieldPlacement, localOrigin: [1e8, -1e8] as const};
  expect(getGPUDifferentiableFieldSamplingParameterValues(sampling)).toEqual(
    Float32Array.of(10, 20, 2, -4)
  );
  const settings = {...sampling, initialParameter: 0.25, minimumParameter: 0, maximumParameter: 1};
  expect(getGPUFlowParameterInverseParameterValues(settings)).toEqual(
    Float32Array.of(10, 20, 2, -4, 0.25, 0, 1, 1e-5, 1e-12)
  );
  for (const [overrides, message] of [
    [{maximumParameter: 1e7}, 'maximumParameter must be a finite number in [-1000000, 1000000]'],
    [
      {minimumParameter: 1 - 1e-9},
      'minimumParameter must be less than maximumParameter in float32'
    ],
    [{initialParameter: 2}, 'initialParameter must be in [minimumParameter, maximumParameter]'],
    [{lossTolerance: NaN}, 'lossTolerance must be a finite number'],
    [{minimumSensitivity: 0}, 'minimumSensitivity must be a finite number']
  ] as const) {
    expect(() => getGPUFlowParameterInverseParameterValues({...settings, ...overrides})).toThrow(
      `flow-parameter-inverse ${message}`
    );
  }
  expect(() =>
    getGPUDifferentiableFieldSamplingParameterValues({
      fieldPlacement: {origin: [0, 0], cellSize: [1, 0]}
    })
  ).toThrow(
    'differentiable-field-sampling fieldPlacement absolute cell height must be a finite number'
  );
});

it('validates sampling shapes, context, formats and aliasing at construction', () => {
  const {view, graph, device} = createKernelAuditContext('differentiable-field-construction');
  try {
    const props = createSamplingProps(view);
    const {output} = props;
    const wrongFormat = view('uint32x2', 2) as unknown as GraphDataView<'float32x2'>;
    const refusals: [Partial<GPUDifferentiableFieldSamplingProps>, string][] = [
      [{fieldWidth: 0}, 'fieldWidth must be an integer in [1, 65535]'],
      [{fieldHeight: 1.5}, 'fieldHeight must be an integer in [1, 65535]'],
      [
        {fieldWidth: 65535, fieldHeight: 65535},
        'fieldWidth * fieldHeight must be an integer in [1, 16777216]'
      ],
      [{velocities: view('float32x2', 5)}, 'velocities must have 6 rows'],
      [{fieldValidity: view('uint32', 5)}, 'fieldValidity must have 6 rows'],
      [{positions: view('float32x2', 0)}, 'positions.length must be an integer in [1, 1048576]'],
      [{positions: wrongFormat}, 'positions must be packed, uint32-aligned float32x2 GPU data'],
      [{parameters: view('float32', 3)}, 'parameters must have 4 rows'],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
        'does not support longitude-latitude coordinates'
      ],
      [
        {output: {...output, velocities: view('float32x2', 1)}},
        'output.velocities must have 2 rows'
      ],
      [{output: {...output, jacobians: view('float32x4', 1)}}, 'output.jacobians must have 2 rows'],
      [{output: {...output, validity: view('uint32', 1)}}, 'output.validity must have 2 rows'],
      [
        {output: {...output, velocities: props.positions}},
        'output.velocities conflicts with positions'
      ]
    ];
    const before = getAuditResourceCounts({graph, device});
    for (const [overrides, message] of refusals) {
      expect(() => new GPUDifferentiableFieldSampling({...props, ...overrides})).toThrow(message);
    }
    expect(getAuditResourceCounts({graph, device})).toEqual(before);

    const wrongOutputFormat = view('uint32', 2) as unknown as GraphDataView<'float32x4'>;
    expect(
      () =>
        new GPUDifferentiableFieldSampling({
          ...props,
          output: {...output, jacobians: wrongOutputFormat}
        })
    ).toThrow(
      'differentiable-field-sampling output.jacobians must be packed, uint32-aligned float32x4 GPU data'
    );
    const stridedPositions = graph.createDataView(props.velocities.buffer, {
      format: 'float32x2',
      length: 2,
      byteStride: 12
    });
    expect(
      () => new GPUDifferentiableFieldSampling({...props, positions: stridedPositions})
    ).toThrow(
      'differentiable-field-sampling positions must be packed, uint32-aligned float32x2 GPU data'
    );
  } finally {
    device.destroy();
  }
});

it('validates inverse ports, refuses unsupported status and snapshots the graph budget', () => {
  const {view, graph, device} = createKernelAuditContext('flow-inverse-construction');
  try {
    const props = createInverseProps(view);
    const {output} = props;
    const refusals: [Partial<GPUFlowParameterInverseProps>, string][] = [
      [{maximumIterations: 129}, 'maximumIterations must be an integer in [0, 128]'],
      [{maximumIterations: -1}, 'maximumIterations must be an integer in [0, 128]'],
      [{maximumIterations: 0.25}, 'maximumIterations must be an integer in [0, 128]'],
      [{positions: view('float32x2', 0)}, 'positions.length must be an integer in [1, 16384]'],
      [{directions: view('float32x2', 1)}, 'directions must have 2 rows'],
      [{observedVelocities: view('float32x2', 1)}, 'observedVelocities must have 2 rows'],
      [{mask: view('uint32', 1)}, 'mask must have 2 rows'],
      [{parameters: view('float32', 8)}, 'parameters must have 9 rows'],
      [
        {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
        'does not support the none metric'
      ],
      [
        {output: {...output, lossHistory: view('float32', 2)}},
        'output.lossHistory must have 3 rows'
      ],
      [{output: {...output, validity: view('uint32', 2)}}, 'output.validity must have 1 rows'],
      [
        {output: {...output, gradient: output.residual}},
        'aligned binding byte ranges must not overlap'
      ]
    ];
    for (const [overrides, message] of refusals) {
      expect(() => new GPUFlowParameterInverse({...props, ...overrides})).toThrow(message);
    }
    for (const name of ['fittedParameter', 'gradient', 'residual', 'sensitivity'] as const) {
      expect(
        () =>
          new GPUFlowParameterInverse({
            ...props,
            output: {...output, [name]: view('float32', 2)}
          })
      ).toThrow(`flow-parameter-inverse output.${name} must have 1 rows`);
    }
    for (const name of Object.keys(output.status)) {
      expect(
        () =>
          new GPUFlowParameterInverse({
            ...props,
            output: {...output, status: {...output.status, [name]: view('uint32', 2)}}
          })
      ).toThrow(`flow-parameter-inverse output.status.${name} must have 1 rows`);
    }
    const unsupported = {...output.status, complete: view('uint32', 1)};
    expect(
      () =>
        new GPUFlowParameterInverse({
          ...props,
          output: {...output, status: unsupported}
        })
    ).toThrow('flow-parameter-inverse output.status.complete has no writer');
    expect(
      () =>
        new GPUFlowParameterInverse({
          ...props,
          output: {...output, validity: view('float32', 1) as unknown as GraphDataView<'uint32'>}
        })
    ).toThrow(
      'flow-parameter-inverse output.validity must be packed, uint32-aligned uint32 GPU data'
    );
    expect(
      () =>
        new GPUFlowParameterInverse({
          ...props,
          mask: props.parameters as unknown as GraphDataView<'uint32'>
        })
    ).toThrow('flow-parameter-inverse mask must be packed, uint32-aligned uint32 GPU data');
    const initialHistory = output.lossHistory;
    const initialCount = output.status.iterationCount;
    const contributor = new GPUFlowParameterInverse(props);
    props.fieldWidth = 4;
    props.maximumIterations = 9;
    output.lossHistory = view('float32', 10);
    output.status.iterationCount = view('uint32', 1);
    recordWGSLKernelNodes(graph);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(19);
    expect(contributor.props.output.lossHistory).toBe(initialHistory);
    expect(contributor.props.output.status.iterationCount).toBe(initialCount);
    const prediction = getWGSLKernelNodeRecord(graph, 'flow-parameter-inverse-iteration-0-predict');
    expect(prediction?.declarations).toContain('const FIELD_WIDTH: u32 = 3u;');
    expect(prediction?.body).toContain('let forward = sampleField(position, extent);');
    expect(prediction?.body).toContain('getLagDerivative(local, extent.zw, direction, -1.0)');
    expect(prediction?.body).toContain('getLagDerivative(local, extent.zw, direction, 1.0)');
    const contribution = getWGSLKernelNodeRecord(
      graph,
      'flow-parameter-inverse-iteration-0-contribute'
    );
    expect(contribution?.body).toContain('dot(predicted - accepted, error + acceptedError)');
    for (let iteration = 0; iteration <= 2; iteration++) {
      for (const suffix of ['predict', 'contribute', 'sum', 'accept-and-arm']) {
        expect(
          nodes.find(node => node.id.endsWith(`iteration-${iteration}-${suffix}`))?.condition
        ).toMatchObject({source: 'gpu', mode: 'indirect'});
      }
    }
    const initial = nodes.find(node => node.id.endsWith('iteration-0-accept-and-arm'));
    const second = nodes.find(node => node.id.endsWith('iteration-1-accept-and-arm'));
    if (initial?.condition?.source === 'gpu' && second?.condition?.source === 'gpu') {
      expect(initial.condition.buffer).not.toBe(second.condition.buffer);
      const successor = getWGSLKernelNodeRecord(graph, initial.id)?.bindings.find(
        binding => binding.name === 'nextDispatch'
      );
      expect(successor?.view.buffer).toBe(second.condition.buffer);
    }
  } finally {
    device.destroy();
  }
});

it('accepts a planar Lambert equal-area frame for both position readers', () => {
  const {view, device} = createKernelAuditContext('flow-sampling-lambert-frame');
  try {
    const frame = createGPULocalSpatialFrame({kind: 'lambert-equal-area', origin: [10, 20]});
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters',
      frame
    } as const;
    const sampler = new GPUDifferentiableFieldSampling({
      ...createSamplingProps(view),
      spatialContext
    });
    const inverse = new GPUFlowParameterInverse({...createInverseProps(view), spatialContext});
    expect(sampler.props.spatialContext).toEqual(spatialContext);
    expect(inverse.props.spatialContext).toEqual(spatialContext);
  } finally {
    device.destroy();
  }
});

it('names missing output records before inspecting any output fields', () => {
  const {view, device} = createKernelAuditContext('flow-sampling-missing-output-map');
  try {
    const {output: samplingOutput, ...samplingWithoutOutput} = createSamplingProps(view);
    const {output: inverseOutput, ...inverseWithoutOutput} = createInverseProps(view);
    expect(
      () =>
        new GPUDifferentiableFieldSampling(
          samplingWithoutOutput as GPUDifferentiableFieldSamplingProps
        )
    ).toThrow('differentiable-field-sampling output must be a map of caller-owned graph views');
    expect(
      () =>
        new GPUDifferentiableFieldSampling({
          ...samplingWithoutOutput,
          output: {...samplingOutput, validity: undefined}
        } as unknown as GPUDifferentiableFieldSamplingProps)
    ).toThrow('differentiable-field-sampling output.validity must be one packed view');
    expect(
      () => new GPUFlowParameterInverse(inverseWithoutOutput as GPUFlowParameterInverseProps)
    ).toThrow('flow-parameter-inverse output must be a map of caller-owned graph views');
    const inverseWithoutStatus: Partial<GPUFlowParameterInverseProps['output']> = {
      ...inverseOutput
    };
    delete inverseWithoutStatus.status;
    expect(
      () =>
        new GPUFlowParameterInverse({
          ...inverseWithoutOutput,
          output: inverseWithoutStatus
        } as GPUFlowParameterInverseProps)
    ).toThrow('flow-parameter-inverse output.status must be a map of named scalar views');
  } finally {
    device.destroy();
  }
});

it('requires all declared views to belong to the command graph before reserving scratch', () => {
  const owner = createKernelAuditContext('flow-inverse-owner');
  const other = createKernelAuditContext('flow-inverse-other');
  try {
    const fit = new GPUFlowParameterInverse(createInverseProps(owner.view));
    const before = getAuditResourceCounts(other);
    expect(() => fit.getCommandNodes(other.graph)).toThrow(
      'flow-parameter-inverse views must belong to the target graph'
    );
    expect(getAuditResourceCounts(other)).toEqual(before);
  } finally {
    owner.device.destroy();
    other.device.destroy();
  }
});
