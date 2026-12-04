// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as bindView
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUDifferentiableFieldSamplingParameterValues,
  getGPUFlowParameterInverseParameterValues,
  GPUDifferentiableFieldSampling,
  GPUFlowParameterInverse,
  type GPUFlowParameterInverseSettings
} from '../../../../src/raster-analysis/flow-texture/differentiable-field-sampling/index';
import {
  AdjointDotProductCheck,
  FiniteDifferenceGradientCheck,
  TwinExperiment
} from '../../../../src/testing/inverse-problem/index';
import {requireTestDevice} from '../../../../src/testing/require-test-device';
import {
  getFieldSamplingWGSL,
  sampleFieldOnCPU
} from '../../../../src/raster-analysis/vector-field-common/vector-field-sampling';
import {
  expectClose,
  GraphRig
} from '../../../gpu-spatial-analysis/areal-interpolation/areal-interpolation-harness';
import {
  AFFINE_FIELD,
  computeVectorLoss,
  differenceVelocity,
  FIT_DIRECTIONS,
  FIT_POSITIONS,
  fitAffineLag,
  interpolateVelocity,
  type OracleField,
  predictVelocities,
  PRODUCT_FIELD,
  SIGNED_FIELD
} from './differentiable-field-sampling-oracle';

function fieldPlacement(field: OracleField) {
  const [originX, originY, cellWidth, cellHeight] = field.extent;
  return {origin: [originX, originY], cellSize: [cellWidth, cellHeight]} as const;
}

function fieldPorts(rig: GraphRig, field: OracleField) {
  return {
    fieldWidth: field.width,
    fieldHeight: field.height,
    velocities: rig.input(field.velocities, 'float32x2', field.width * field.height),
    fieldValidity: field.validity ? rig.input(field.validity, 'uint32') : undefined
  };
}

function vectorOutput<Format extends 'float32x2' | 'float32x4'>(
  rig: GraphRig,
  format: Format,
  rowCount: number
) {
  const componentCount = format === 'float32x2' ? 2 : 4;
  const wordCount = rowCount * componentCount;
  const guard = 12345;
  const output = rig.output('float32', wordCount + 2);
  output.buffer.write(new Float32Array(wordCount + 2).fill(guard));
  // Start each vector view one scalar into a caller-owned buffer to exercise binding offsets.
  const view = rig.graph.createDataView(output.view.buffer, {
    format,
    length: rowCount,
    byteOffset: Float32Array.BYTES_PER_ELEMENT
  });
  return {
    view,
    read: async () => {
      const values = await output.readFloat32();
      expect([values[0], values[wordCount + 1]]).toEqual([guard, guard]);
      return values.slice(1, -1);
    }
  };
}

it('samples the unchanged forward words and signed position derivatives across corners and edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'field-position-jacobian');
  try {
    const positions = Float32Array.of(12, 17, 10.5, 17, 15, 14, 11, 18, 16, 17, 11, 12, NaN, 17);
    const rowCount = positions.length / 2;
    const velocities = vectorOutput(rig, 'float32x2', rowCount);
    const jacobians = vectorOutput(rig, 'float32x4', rowCount);
    const validity = rig.output('uint32', rowCount);
    const parameters = rig.input(
      getGPUDifferentiableFieldSamplingParameterValues({
        fieldPlacement: fieldPlacement(SIGNED_FIELD)
      }),
      'float32'
    );
    rig.run(
      new GPUDifferentiableFieldSampling({
        ...fieldPorts(rig, SIGNED_FIELD),
        positions: rig.input(positions, 'float32x2', rowCount),
        parameters,
        output: {velocities: velocities.view, jacobians: jacobians.view, validity: validity.view}
      })
    );
    const validVelocities: number[] = [];
    for (let row = 0; row < 4; row++) {
      const x = positions[2 * row];
      const y = positions[2 * row + 1];
      const ordinary = sampleFieldOnCPU(SIGNED_FIELD, x, y, SIGNED_FIELD.extent);
      expect(ordinary).toEqual(interpolateVelocity(SIGNED_FIELD, x, y));
      validVelocities.push(...interpolateVelocity(SIGNED_FIELD, x, y));
    }
    expect(await velocities.read()).toEqual([...validVelocities, NaN, NaN, NaN, NaN, NaN, NaN]);
    const result = await jacobians.read();
    expectClose(result.slice(0, 4), differenceVelocity(SIGNED_FIELD, 12, 17), 'interior Jacobian');
    expectClose(result.slice(4, 8), differenceVelocity(SIGNED_FIELD, 10.5, 17), 'clamped Jacobian');
    expect(result.slice(8, 12)).toEqual([0, 0, 0, 0]);
    expect(result.slice(12, 16)).toEqual([2, -1.5, -3, 0.5]);
    expect(result.slice(16)).toEqual(new Array(12).fill(NaN));
    expect(await validity.readUint32()).toEqual([1, 1, 1, 1, 0, 0, 0]);

    // Use the independent finite-difference JVP and the transpose of the GPU columns.
    const independent = differenceVelocity(SIGNED_FIELD, 12, 17);
    const adjoint = await new AdjointDotProductCheck({
      parameterProbe: [0.75, -0.5],
      observationProbe: [-1.25, 2],
      applyJacobian: probe => [
        independent[0] * probe[0] + independent[2] * probe[1],
        independent[1] * probe[0] + independent[3] * probe[1]
      ],
      applyAdjoint: probe => [
        result[0] * probe[0] + result[1] * probe[1],
        result[2] * probe[0] + result[3] * probe[1]
      ],
      absoluteTolerance: 1e-6,
      relativeTolerance: 1e-6
    }).run();
    expect(adjoint.status).toEqual({complete: true, passed: true});
    expect(adjoint.adjointDotProduct).toBe(-6.5);
  } finally {
    rig.destroy();
  }
});

it('chooses the forward index segment at a knot and rejects a missing zero-weight corner', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'field-knot-and-nodata');
  try {
    const field: OracleField = {
      width: 4,
      height: 1,
      extent: [0, 0, 1, 1],
      velocities: Float32Array.of(0, 1, 1, 2, 5, 3, 7, 4),
      validity: Uint32Array.of(1, 1, 1, 0)
    };
    const positions = Float32Array.of(1.5, 0.25, 2.5, 0.75, 0.125, 0.25);
    const velocities = vectorOutput(rig, 'float32x2', 3);
    const jacobians = vectorOutput(rig, 'float32x4', 3);
    const validity = rig.output('uint32', 3);
    rig.run(
      new GPUDifferentiableFieldSampling({
        ...fieldPorts(rig, field),
        positions: rig.input(positions, 'float32x2', 3),
        parameters: rig.input(
          getGPUDifferentiableFieldSamplingParameterValues({fieldPlacement: fieldPlacement(field)}),
          'float32'
        ),
        output: {velocities: velocities.view, jacobians: jacobians.view, validity: validity.view}
      })
    );
    expect(await velocities.read()).toEqual([1, 2, NaN, NaN, 0, 1]);
    expect(await jacobians.read()).toEqual([4, 1, 0, 0, NaN, NaN, NaN, NaN, 0, 0, 0, 0]);
    expect(await validity.readUint32()).toEqual([1, 0, 1]);
  } finally {
    rig.destroy();
  }
});

it('uses distinct horizontal and vertical fractions to differentiate the product field', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'field-product-jacobian');
  try {
    const velocities = vectorOutput(rig, 'float32x2', 1);
    const jacobians = vectorOutput(rig, 'float32x4', 1);
    const validity = rig.output('uint32', 1);
    rig.run(
      new GPUDifferentiableFieldSampling({
        ...fieldPorts(rig, PRODUCT_FIELD),
        positions: rig.input(Float32Array.of(0.75, 1.125), 'float32x2', 1),
        parameters: rig.input(
          getGPUDifferentiableFieldSamplingParameterValues({
            fieldPlacement: fieldPlacement(PRODUCT_FIELD)
          }),
          'float32'
        ),
        output: {velocities: velocities.view, jacobians: jacobians.view, validity: validity.view}
      })
    );
    expect(await validity.readUint32()).toEqual([1]);
    expect(await velocities.read()).toEqual([0.15625, 0]);
    expect(await jacobians.read()).toEqual([0.625, 0, 0.25, 0]);
  } finally {
    rig.destroy();
  }
});

it('preserves the ordinary GPU sampler words on a rounding-sensitive lerp', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'field-same-forward-words');
  try {
    const field: OracleField = {
      width: 2,
      height: 1,
      extent: [0, 0, 1, 1],
      velocities: Float32Array.of(1, 0, 2 ** -25, 0)
    };
    const ports = fieldPorts(rig, field);
    const positions = rig.input(Float32Array.of(1.25, 0.5), 'float32x2', 1);
    const parameters = rig.input(
      getGPUDifferentiableFieldSamplingParameterValues({fieldPlacement: fieldPlacement(field)}),
      'float32'
    );
    const ordinary = rig.output('float32', 2);
    const differentiable = rig.output('float32', 2);
    const differentiablePairs = rig.graph.createDataView(differentiable.view.buffer, {
      format: 'float32x2',
      length: 1
    });
    const jacobians = vectorOutput(rig, 'float32x4', 1);
    const validity = rig.output('uint32', 1);
    rig.graph.add(
      createWGSLKernelNode(rig.graph, {
        id: 'ordinary-forward',
        operation: 'FieldSamplerParityFixture',
        invocationCount: 1,
        bindings: [
          bindView('velocities', ports.velocities),
          bindView('positions', positions),
          bindView('parameters', parameters),
          bindView('ordinary', ordinary.view, 'read_write')
        ],
        declarations: getFieldSamplingWGSL('velocities', field.width, field.height),
        body: `
  let position = vec2f(positions[positionsOffset], positions[positionsOffset + 1u]);
  let extent = vec4f(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  let result = sampleField(position, extent);
  ordinary[ordinaryOffset] = result.x;
  ordinary[ordinaryOffset + 1u] = result.y;`
      })
    );
    rig.run(
      new GPUDifferentiableFieldSampling({
        ...ports,
        positions,
        parameters,
        output: {
          velocities: differentiablePairs,
          jacobians: jacobians.view,
          validity: validity.view
        }
      })
    );
    const ordinaryWords = await ordinary.readUint32();
    expect(ordinaryWords).toEqual([0x3e800001, 0]);
    expect(await differentiable.readUint32()).toEqual(ordinaryWords);
    expect(await validity.readUint32()).toEqual([1]);
  } finally {
    rig.destroy();
  }
});

it('reports invalid corner magnitudes above the derivative envelope', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'field-derivative-corner-envelope');
  try {
    const field: OracleField = {
      width: 4,
      height: 1,
      extent: [0, 0, 4, 1],
      velocities: Float32Array.of(-(2 ** 127), 0, 2 ** 127, 0, -(2 ** 126), 0, 2 ** 126, 0)
    };
    const velocities = vectorOutput(rig, 'float32x2', 2);
    const jacobians = vectorOutput(rig, 'float32x4', 2);
    const validity = rig.output('uint32', 2);
    rig.run(
      new GPUDifferentiableFieldSampling({
        ...fieldPorts(rig, field),
        positions: rig.input(Float32Array.of(4, 0.5, 12, 0.5), 'float32x2', 2),
        parameters: rig.input(
          getGPUDifferentiableFieldSamplingParameterValues({fieldPlacement: fieldPlacement(field)}),
          'float32'
        ),
        output: {velocities: velocities.view, jacobians: jacobians.view, validity: validity.view}
      })
    );
    expect(await validity.readUint32()).toEqual([0, 1]);
    expectClose(await velocities.read(), [NaN, NaN, 0, 0], 'corner envelope velocity');
    expectClose(
      await jacobians.read(),
      [NaN, NaN, NaN, NaN, 2 ** 125, 0, 0, 0],
      'corner envelope Jacobian'
    );
  } finally {
    rig.destroy();
  }
});

type FitFixture = {
  field: OracleField;
  positions: Float32Array;
  directions: Float32Array;
  observations: Float32Array;
  mask?: Uint32Array;
};
type FitSettings = Omit<GPUFlowParameterInverseSettings, 'fieldPlacement'>;

function createFit(
  rig: GraphRig,
  fixture: FitFixture,
  settings: FitSettings,
  maximumIterations: number
) {
  const {field, positions, directions, observations, mask} = fixture;
  const packed = getGPUFlowParameterInverseParameterValues({
    ...settings,
    fieldPlacement: fieldPlacement(field)
  });
  // Retain the raw parameter buffer so replay can replace its words.
  const parameters = rig.output('float32', packed.length);
  parameters.buffer.write(packed);
  const fittedParameter = rig.output('float32', 1);
  const gradient = rig.output('float32', 1);
  const residual = rig.output('float32', 1);
  const sensitivity = rig.output('float32', 1);
  const lossHistory = rig.output('float32', maximumIterations + 1);
  const validity = rig.output('uint32', 1);
  const status = {
    iterationCount: rig.output('uint32', 1),
    converged: rig.output('uint32', 1),
    iterationLimitReached: rig.output('uint32', 1),
    invalidCount: rig.output('uint32', 1),
    unresolvedCount: rig.output('uint32', 1)
  };
  const rowCount = positions.length / 2;
  rig.run(
    new GPUFlowParameterInverse({
      ...fieldPorts(rig, field),
      positions: rig.input(positions, 'float32x2', rowCount),
      directions: rig.input(directions, 'float32x2', rowCount),
      observedVelocities: rig.input(observations, 'float32x2', rowCount),
      parameters: parameters.view,
      mask: mask ? rig.input(mask, 'uint32') : undefined,
      maximumIterations,
      output: {
        fittedParameter: fittedParameter.view,
        gradient: gradient.view,
        residual: residual.view,
        sensitivity: sensitivity.view,
        lossHistory: lossHistory.view,
        validity: validity.view,
        status: {
          iterationCount: status.iterationCount.view,
          converged: status.converged.view,
          iterationLimitReached: status.iterationLimitReached.view,
          invalidCount: status.invalidCount.view,
          unresolvedCount: status.unresolvedCount.view
        }
      }
    })
  );
  return {
    parameters,
    packed,
    async read() {
      const [parameter] = await fittedParameter.readFloat32();
      const [lossGradient] = await gradient.readFloat32();
      const [rootMeanSquaredError] = await residual.readFloat32();
      const [meanSquaredSensitivity] = await sensitivity.readFloat32();
      const flags = await Promise.all(
        Object.entries({...status, validity}).map(
          async ([name, port]) => [name, (await port.readUint32())[0]] as const
        )
      );
      return {
        parameter,
        gradient: lossGradient,
        residual: rootMeanSquaredError,
        sensitivity: meanSquaredSensitivity,
        history: await lossHistory.readFloat32(),
        status: Object.fromEntries(flags)
      };
    }
  };
}

function affineFixture(observations: ArrayLike<number>): FitFixture {
  return {
    field: AFFINE_FIELD,
    positions: Float32Array.of(...FIT_POSITIONS, NaN, NaN),
    directions: Float32Array.of(...FIT_DIRECTIONS, NaN, NaN),
    observations: Float32Array.of(...Array.from(observations), NaN, NaN),
    mask: Uint32Array.of(1, 2, 0)
  };
}

it('matches a central-difference objective gradient and the closed-form bounded twin experiment', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const forward = (parameter: number) =>
    predictVelocities(AFFINE_FIELD, FIT_POSITIONS, FIT_DIRECTIONS, parameter);
  const observations = forward(0.5);
  const initialSettings = {initialParameter: 0.25, minimumParameter: 0, maximumParameter: 1};
  const initialRig = new GraphRig(device, 'flow-inverse-zero-budget');
  try {
    const fit = createFit(initialRig, affineFixture(observations), initialSettings, 0);
    const result = await fit.read();
    expectClose(
      [result.parameter, result.gradient, result.sensitivity, result.residual],
      [0.25, -1.296875, 5.1875, Math.sqrt(2 * 0.162109375)],
      'initial fit'
    );
    expect(result.history).toEqual([0.162109375]);
    expect(result.status).toEqual({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1,
      invalidCount: 0,
      unresolvedCount: 0,
      validity: 1
    });
    const check = await new FiniteDifferenceGradientCheck({
      objective: ([parameter]) => computeVectorLoss(forward(parameter), observations),
      gradient: () => [result.gradient],
      parameters: [0.25],
      absoluteTolerance: 1e-6,
      relativeTolerance: 1e-6,
      minimumStepSize: 1 / 1024,
      maximumStepSize: 1 / 256
    }).run();
    expect(check.status.passed).toBe(true);
  } finally {
    initialRig.destroy();
  }

  const twin = await new TwinExperiment({
    forward: ([parameter]) => forward(parameter),
    trueParameters: [0.5],
    recoveryTolerance: 1e-5,
    parameterRelativeTolerance: 1e-5,
    invert: async values => {
      const rig = new GraphRig(device, 'flow-inverse-twin-experiment');
      try {
        const result = await createFit(rig, affineFixture(values), initialSettings, 4).read();
        expectClose([result.parameter], [fitAffineLag(values, 0, 1)], 'known affine fit');
        expectClose(result.history, [0.162109375, 0, NaN, NaN, NaN], 'converged history');
        expect(result.status).toEqual({
          iterationCount: 1,
          converged: 1,
          iterationLimitReached: 0,
          invalidCount: 0,
          unresolvedCount: 0,
          validity: 1
        });
        return [result.parameter];
      } finally {
        rig.destroy();
      }
    }
  }).run();
  expect(twin.status.passed).toBe(true);

  const boundedRig = new GraphRig(device, 'flow-inverse-upper-bound');
  try {
    const result = await createFit(
      boundedRig,
      affineFixture(observations),
      {...initialSettings, maximumParameter: 0.375},
      3
    ).read();
    expectClose([result.parameter], [fitAffineLag(observations, 0, 0.375)], 'constrained fit');
    expectClose([result.gradient], [-5.1875 / 8], 'nonzero gradient at bound');
    expect(result.status).toMatchObject({iterationCount: 1, converged: 1, unresolvedCount: 0});
  } finally {
    boundedRig.destroy();
  }
});

it('rejects a worse bilinear trial, accepts the half step and clears gate/history on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'flow-inverse-backtracking');
  try {
    const fixture = {
      field: PRODUCT_FIELD,
      positions: Float32Array.of(0.5, 0.5),
      directions: Float32Array.of(1, 1),
      observations: Float32Array.of(0.25, 0)
    };
    const fit = createFit(
      rig,
      fixture,
      {initialParameter: 0.125, minimumParameter: 0, maximumParameter: 0.875},
      4
    );
    const result = await fit.read();
    const initialLoss = computeVectorLoss(
      interpolateVelocity(PRODUCT_FIELD, 0.625, 0.625),
      fixture.observations
    );
    expectClose(result.history, [initialLoss, initialLoss, 0, NaN, NaN], 'accepted loss history');
    expectClose(
      [result.parameter, result.residual, result.sensitivity],
      [0.5, 0, 1],
      'backtracked fit'
    );
    expect(result.status).toMatchObject({iterationCount: 2, converged: 1, validity: 1});

    const badParameters = fit.packed.slice();
    badParameters[2] = 0;
    fit.parameters.buffer.write(badParameters);
    rig.resubmit();
    const invalid = await fit.read();
    expectClose(invalid.history, new Array(5).fill(NaN), 'invalid replay history');
    expectClose(
      [invalid.parameter, invalid.gradient, invalid.residual, invalid.sensitivity],
      [NaN, NaN, NaN, NaN],
      'invalid replay scalars'
    );
    expect(invalid.status).toEqual({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      invalidCount: 0,
      unresolvedCount: 1,
      validity: 0
    });

    const solvedParameters = fit.packed.slice();
    solvedParameters[4] = 0.5;
    fit.parameters.buffer.write(solvedParameters);
    rig.resubmit();
    const solved = await fit.read();
    expectClose(solved.history, [0, NaN, NaN, NaN, NaN], 'already solved replay');
    expect(solved.status).toMatchObject({iterationCount: 0, converged: 1, validity: 1});
  } finally {
    rig.destroy();
  }
});

it('keeps a fixed observation set and detects zero local rank', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const field: OracleField = {
    width: 3,
    height: 1,
    extent: [0, 0, 1, 1],
    velocities: Float32Array.of(0, 0, 1, 0, 2, 0),
    validity: Uint32Array.of(1, 1, 0)
  };
  const fixture = {
    field,
    positions: Float32Array.of(0.5, 0.75, 0.75, 0.75),
    directions: Float32Array.of(1, 0, 0, 0),
    observations: Float32Array.of(2, 0, 0.25, 0)
  };
  const settings = {initialParameter: 0.125, minimumParameter: 0, maximumParameter: 2};
  const rig = new GraphRig(device, 'flow-inverse-fixed-observations');
  try {
    // Lag 2 loses only the first row, which has all the error. The remaining row
    // fits exactly at every lag, so dropping just one row would falsely certify a fit.
    const result = await createFit(rig, fixture, settings, 1).read();
    const initialLoss = (2 - 0.125) ** 2 / 4;
    expectClose(result.history, [initialLoss, initialLoss], 'reject partial observation loss');
    expect(result.parameter).toBe(0.125);
    expect(result.status).toEqual({
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1,
      invalidCount: 0,
      unresolvedCount: 0,
      validity: 1
    });
  } finally {
    rig.destroy();
  }

  const flatRig = new GraphRig(device, 'flow-inverse-local-rank');
  try {
    const result = await createFit(
      flatRig,
      {...fixture, directions: Float32Array.of(0, 0, 0, 0)},
      settings,
      3
    ).read();
    expectClose(
      [result.parameter, result.gradient, result.sensitivity, result.residual],
      [0.125, 0, 0, Math.sqrt(2)],
      'unobservable lag'
    );
    expect(result.status).toEqual({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      invalidCount: 0,
      unresolvedCount: 1,
      validity: 1
    });
  } finally {
    flatRig.destroy();
  }

  const invalidRig = new GraphRig(device, 'flow-inverse-invalid-observation');
  try {
    const invalid = await createFit(
      invalidRig,
      fixture,
      {...settings, initialParameter: 1.25},
      3
    ).read();
    expectClose(invalid.history, [NaN, NaN, NaN, NaN], 'invalid initial observation');
    expect(invalid.status).toEqual({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      invalidCount: 1,
      unresolvedCount: 1,
      validity: 0
    });
  } finally {
    invalidRig.destroy();
  }

  const maskedRig = new GraphRig(device, 'flow-inverse-all-masked');
  try {
    const masked = await createFit(
      maskedRig,
      {...fixture, mask: Uint32Array.of(0, 0)},
      settings,
      3
    ).read();
    expectClose(masked.history, [NaN, NaN, NaN, NaN], 'all rows masked');
    expectClose(
      [masked.parameter, masked.gradient, masked.residual, masked.sensitivity],
      [NaN, NaN, NaN, NaN],
      'all-masked fit'
    );
    expect(masked.status).toEqual({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      invalidCount: 0,
      unresolvedCount: 1,
      validity: 0
    });
  } finally {
    maskedRig.destroy();
  }
});

it('takes the feasible downhill derivative when lag starts on a field knot and a bound', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'flow-inverse-feasible-knot-derivative');
  try {
    const fixture: FitFixture = {
      field: {
        width: 3,
        height: 1,
        extent: [0, 0, 1, 1],
        velocities: Float32Array.of(0, 0, 1, 0, 0, 0)
      },
      positions: Float32Array.of(1.5, 0.5),
      directions: Float32Array.of(-1, 0),
      observations: Float32Array.of(0, 0)
    };
    const result = await createFit(
      rig,
      fixture,
      {initialParameter: 0, minimumParameter: 0, maximumParameter: 1},
      1
    ).read();
    // At the lower bound, increasing lag enters the preceding cell and predicts 1 - lag.
    expect(result.history).toEqual([0.5, 0]);
    expectClose([result.parameter, result.gradient, result.sensitivity], [1, 0, 1], 'bound fit');
    expect(result.status).toEqual({
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      invalidCount: 0,
      unresolvedCount: 0,
      validity: 1
    });
  } finally {
    rig.destroy();
  }
});

it('finds ranked descent on the other side of an interior knot next to a clamped strip', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'flow-inverse-interior-knot-derivative');
  try {
    const fixture: FitFixture = {
      field: {
        width: 2,
        height: 1,
        extent: [2, 0, -1, 1],
        velocities: Float32Array.of(0, 0, 1, 0)
      },
      positions: Float32Array.of(0.5, 0.5),
      directions: Float32Array.of(-1, 0),
      observations: Float32Array.of(0.25, 0)
    };
    // Increasing lag enters the constant strip. Decreasing lag enters the last
    // interpolation cell of the reversed grid, with prediction 1 + lag.
    const result = await createFit(
      rig,
      fixture,
      {initialParameter: 0, minimumParameter: -1, maximumParameter: 0.25},
      1
    ).read();
    expect(result.history).toEqual([0.28125, 0]);
    expectClose([result.parameter, result.sensitivity], [-0.75, 1], 'ranked interior descent');
    expect(result.status).toMatchObject({
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      unresolvedCount: 0,
      validity: 1
    });
  } finally {
    rig.destroy();
  }
});

it('accepts a strict componentwise improvement hidden by rounded total losses', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'flow-inverse-rounded-total-loss');
  try {
    const fixture: FitFixture = {
      field: {
        width: 2,
        height: 1,
        extent: [-0.5, 0, 1, 1],
        velocities: Float32Array.of(0, 1024, 1, 1024)
      },
      positions: Float32Array.of(0, 0.5),
      directions: Float32Array.of(1, 0),
      observations: Float32Array.of(0.125, 0)
    };
    const result = await createFit(
      rig,
      fixture,
      {initialParameter: 0, minimumParameter: 0, maximumParameter: 1},
      1
    ).read();
    expect(result.history).toEqual([524288, 524288]);
    expectClose(
      [result.parameter, result.gradient, result.residual],
      [0.125, 0, 1024],
      'hidden improvement'
    );
    expect(result.status).toMatchObject({
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0
    });
  } finally {
    rig.destroy();
  }
});

it('compares each trial with the latest accepted prediction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'flow-inverse-accepted-prediction');
  try {
    const fixture: FitFixture = {
      field: {
        width: 4,
        height: 1,
        extent: [0, 0, 1, 1],
        velocities: Float32Array.of(0, 0, 2, 0, 2.25, 0, 5, 0)
      },
      positions: Float32Array.of(0.5, 0.5),
      directions: Float32Array.of(1, 0),
      observations: Float32Array.of(3, 0)
    };
    // Lag 1.5 improves the squared error from 9 to (7/8)^2. The following trial
    // at lag 3 has squared error 4, an improvement only over the initial iterate.
    const result = await createFit(
      rig,
      fixture,
      {initialParameter: 0, minimumParameter: 0, maximumParameter: 3},
      2
    ).read();
    expect(result.parameter).toBe(1.5);
    expect(result.history).toEqual([4.5, 0.3828125, 0.3828125]);
    expect(result.status).toMatchObject({
      iterationCount: 2,
      converged: 0,
      iterationLimitReached: 1
    });
  } finally {
    rig.destroy();
  }
});

it('takes the exact projected endpoint on a full step when subtracting and adding would miss it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'flow-inverse-projected-endpoint');
  try {
    const fixture: FitFixture = {
      field: {
        width: 3,
        height: 1,
        extent: [-2, 0, 1, 1],
        velocities: Float32Array.of(-0.5, 0, 0.5, 0, 1.5, 0)
      },
      positions: Float32Array.of(0, 0.5),
      directions: Float32Array.of(1, 0),
      observations: Float32Array.of(2, 0)
    };
    const upper = Math.fround(0.01);
    expect(Math.fround(-1 + Math.fround(upper + 1))).not.toBe(upper);
    const result = await createFit(
      rig,
      fixture,
      {initialParameter: -1, minimumParameter: -1, maximumParameter: upper},
      1
    ).read();
    expect(result.parameter).toBe(upper);
    expectClose([result.gradient, result.residual], [upper - 1, 1 - upper], 'projected fit');
    expect(result.status).toMatchObject({
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0
    });
  } finally {
    rig.destroy();
  }
});

it('refuses a residual below the supported range and retains a normal loss at the cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const field: OracleField = {
    width: 1,
    height: 1,
    extent: [0, 0, 1, 1],
    velocities: Float32Array.of(0, 0)
  };
  const settings = {
    initialParameter: 0,
    minimumParameter: 0,
    maximumParameter: 1,
    lossTolerance: 0
  };
  const tinyRig = new GraphRig(device, 'flow-inverse-residual-underflow');
  const cutoffRig = new GraphRig(device, 'flow-inverse-residual-cutoff');
  try {
    const inputs = {field, positions: Float32Array.of(0.5, 0.5), directions: Float32Array.of(0, 0)};
    const tiny = await createFit(
      tinyRig,
      {...inputs, observations: Float32Array.of(2 ** -80, 0)},
      settings,
      1
    ).read();
    expect(tiny.residual).toBeNaN();
    expect(tiny.history).toEqual([NaN, NaN]);
    expect(tiny.status).toMatchObject({invalidCount: 1, converged: 0, validity: 0});

    const cutoff = await createFit(
      cutoffRig,
      {...inputs, observations: Float32Array.of(2 ** -50, 0)},
      settings,
      1
    ).read();
    expect(cutoff.residual).toBe(2 ** -50);
    expect(cutoff.history).toEqual([2 ** -101, NaN]);
    expect(cutoff.status).toMatchObject({invalidCount: 0, converged: 0, validity: 1});
  } finally {
    cutoffRig.destroy();
    tinyRig.destroy();
  }
});

it('includes the row beyond the first reduction workgroup in every statistic', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'flow-inverse-last-reduction-row');
  try {
    const rowCount = 257;
    const positions = new Float32Array(2 * rowCount);
    const directions = new Float32Array(2 * rowCount);
    const observations = new Float32Array(2 * rowCount);
    // Rows 0 through 255 have neither residual nor derivative. In the last row, x moves
    // with unit speed, so its lag Jacobian is (2, 1). Its residual at the initial lag is (4, -2).
    for (let row = 0; row < rowCount; row++) {
      positions.set([1, 2], 2 * row);
      observations.set([-3, 7], 2 * row);
    }
    directions.set([1, 0], 512);
    observations.set([-7, 9], 512);
    const result = await createFit(
      rig,
      {field: AFFINE_FIELD, positions, directions, observations},
      {initialParameter: 0, minimumParameter: -0.25, maximumParameter: 0.25},
      0
    ).read();
    expectClose(result.history, [10 / rowCount], 'last-row loss');
    expectClose(
      [result.gradient, result.sensitivity],
      [6 / rowCount, 5 / rowCount],
      'last-row adjoint'
    );
    expect(result.status).toMatchObject({
      iterationLimitReached: 1,
      unresolvedCount: 0,
      validity: 1
    });
  } finally {
    rig.destroy();
  }
});
