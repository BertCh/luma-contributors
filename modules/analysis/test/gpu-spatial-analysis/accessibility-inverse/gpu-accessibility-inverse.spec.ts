// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUAccessibilityInverseParameterValues,
  GPUAccessibilityInverse,
  type GPUAccessibilityInverseOutput
} from '../../../src/gpu-spatial-analysis/accessibility-inverse/index';
import {GPUDistanceField} from '../../../src/raster-analysis/distance-field/gpu-distance-field';
import {getGPUDistanceFieldParameterValues} from '../../../src/raster-analysis/distance-field/distance-field-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {requireTestDevice} from '../../utils/require-test-device';
import {expectClose, GraphRig} from '../areal-interpolation/areal-interpolation-harness';
import {
  computeAccessibilityLossOnCPU,
  createAccessibilityTwinExperiment,
  differentiateAccessibilityLossOnCPU,
  fitAccessibilityOnCPU,
  predictAccessibilityOnCPU
} from './accessibility-inverse-oracle';

const GUARD_VALUE = 12345;

function createPairOutput(rig: GraphRig, facilityCount: number) {
  const port = rig.output('float32', 2 * facilityCount + 2);
  port.buffer.write(new Float32Array(2 * facilityCount + 2).fill(GUARD_VALUE));
  const view = rig.graph.createDataView(port.view.buffer, {
    format: 'float32x2',
    length: facilityCount,
    byteOffset: Float32Array.BYTES_PER_ELEMENT
  });
  return {
    view,
    async read() {
      const values = await port.readFloat32();
      expect([values[0], values[values.length - 1]]).toEqual([GUARD_VALUE, GUARD_VALUE]);
      return values.slice(1, -1);
    }
  };
}

function createOutput(rig: GraphRig, facilityCount: number, maximumIterations: number) {
  const facilities = createPairOutput(rig, facilityCount);
  const gradients = createPairOutput(rig, facilityCount);
  const residual = rig.output('float32', 1);
  const lossHistory = rig.output('float32', maximumIterations + 1);
  const validity = rig.output('uint32', 1);
  const status = {
    iterationCount: rig.output('uint32', 1),
    converged: rig.output('uint32', 1),
    iterationLimitReached: rig.output('uint32', 1),
    invalidCount: rig.output('uint32', 1),
    unresolvedCount: rig.output('uint32', 1),
    approximation: rig.output('uint32', 1)
  };
  const output: GPUAccessibilityInverseOutput = {
    facilities: facilities.view,
    gradients: gradients.view,
    residual: residual.view,
    lossHistory: lossHistory.view,
    validity: validity.view,
    status: {
      iterationCount: status.iterationCount.view,
      converged: status.converged.view,
      iterationLimitReached: status.iterationLimitReached.view,
      invalidCount: status.invalidCount.view,
      unresolvedCount: status.unresolvedCount.view,
      approximation: status.approximation.view
    }
  };
  return {
    output,
    facilities,
    gradients,
    residual,
    lossHistory,
    readFlags: async () =>
      Object.fromEntries(
        await Promise.all(
          Object.entries({...status, validity}).map(
            async ([name, port]) => [name, (await port.readUint32())[0]] as const
          )
        )
      )
  };
}

it('matches central differences for both facilities and crosses a reduction lane boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-gradient');
  try {
    const rowCount = 257;
    const patternPositions = [-2, -0.5, -1, 0.5, 0.25, 0, 1.75, 1.1, 3, -1];
    const patternObservations = [1.7, 0.9, 2, 1.1, 2.2];
    const positions = Float32Array.from(
      {length: 2 * rowCount},
      (_, index) => patternPositions[index % patternPositions.length]
    );
    const observations = Float32Array.from(
      {length: rowCount},
      (_, observation) => patternObservations[observation % patternObservations.length]
    );
    // The 257th row must participate in the same segments as the first 256.
    positions.set([2.5, -0.9], 512);
    observations[256] = 50;
    observations[4] = NaN;
    observations[5] = NaN;
    const mask = new Uint32Array(rowCount).fill(2);
    mask[5] = 0;
    const facilities = Float32Array.of(-1, 0.5, 1.5, -0.5);
    const distanceSmoothing = 0.125;
    const temperature = 0.75;
    const input = {positions, observations, facilities, mask, temperature, distanceSmoothing};
    const result = createOutput(rig, 2, 0);
    rig.run(
      new GPUAccessibilityInverse({
        positions: rig.input(positions, 'float32x2', rowCount),
        observedAccessibility: rig.input(observations, 'float32'),
        mask: rig.input(mask, 'uint32'),
        initialFacilities: rig.input(facilities, 'float32x2', 2),
        maximumIterations: 0,
        parameters: rig.input(
          getGPUAccessibilityInverseParameterValues({distanceSmoothing, temperature}),
          'float32'
        ),
        output: result.output
      })
    );
    const finiteDifferences = differentiateAccessibilityLossOnCPU(input);
    const expectedLoss = computeAccessibilityLossOnCPU(input);
    expectClose(
      await result.gradients.read(),
      finiteDifferences,
      'central differences',
      3e-4,
      1e-5
    );
    expectClose(await result.lossHistory.readFloat32(), [expectedLoss], 'initial loss', 2e-5);
    expectClose(await result.residual.readFloat32(), [Math.sqrt(2 * expectedLoss)], 'initial RMSE');
    expect(await result.facilities.read()).toEqual(Array.from(facilities));
    expect(await result.readFlags()).toEqual({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1,
      invalidCount: 1,
      unresolvedCount: 0,
      approximation: 1,
      validity: 1
    });
  } finally {
    rig.destroy();
  }
});

it('retains the high-temperature mean and reports underdetermined coordinates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-high-temperature');
  try {
    // Smoothed distances are 1 and 2. At T=1e10 the normalized soft minimum is 1.5
    // to float32 precision even though both ordinary exponential weights round to one.
    const result = createOutput(rig, 2, 0);
    rig.run(
      new GPUAccessibilityInverse({
        positions: rig.input(Float32Array.of(0, 0), 'float32x2', 1),
        observedAccessibility: rig.input(Float32Array.of(0), 'float32'),
        initialFacilities: rig.input(Float32Array.of(0, 0, Math.sqrt(3), 0), 'float32x2', 2),
        parameters: rig.input(
          getGPUAccessibilityInverseParameterValues({distanceSmoothing: 1, temperature: 1e10}),
          'float32'
        ),
        maximumIterations: 0,
        output: result.output
      })
    );
    expectClose(await result.residual.readFloat32(), [1.5], 'high-temperature RMSE', 2e-6);
    expectClose(
      await result.gradients.read(),
      [0, 0, (1.5 * 0.5 * Math.sqrt(3)) / 2, 0],
      'high-temperature gradient',
      2e-6
    );
    expect(await result.readFlags()).toMatchObject({
      unresolvedCount: 3,
      iterationLimitReached: 1,
      validity: 1
    });
  } finally {
    rig.destroy();
  }
});

it('detects duplicate facility sensitivities with enough observations by count', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-coincident-facilities');
  try {
    const result = createOutput(rig, 2, 0);
    // Each site is three units from the coincident facilities. Both distance derivatives in
    // each facility's coordinate block are identical, even with four usable observations.
    rig.run(
      new GPUAccessibilityInverse({
        positions: rig.input(Float32Array.of(3, 0, 0, 3, -3, 0, 0, -3), 'float32x2', 4),
        observedAccessibility: rig.input(Float32Array.of(5, 5, 5, 5), 'float32'),
        initialFacilities: rig.input(Float32Array.of(0, 0, 0, 0), 'float32x2', 2),
        parameters: rig.input(
          getGPUAccessibilityInverseParameterValues({distanceSmoothing: 4}),
          'float32'
        ),
        maximumIterations: 0,
        output: result.output
      })
    );
    expect(await result.residual.readFloat32()).toEqual([0]);
    expectClose(await result.gradients.read(), [0, 0, 0, 0], 'coincident gradients', 0, 0);
    expect(await result.readFlags()).toMatchObject({
      unresolvedCount: 2,
      converged: 1,
      iterationLimitReached: 0,
      validity: 1
    });
  } finally {
    rig.destroy();
  }
});

it.each([
  {
    name: 'repeated observations at a perfect fit',
    positions: [0, 0, 0, 0],
    facilities: [3, 4],
    observations: [13, 13],
    distanceSmoothing: 12,
    residual: 0,
    gradients: [0, 0],
    unresolvedCount: 1
  },
  {
    name: 'a tied prediction with nonzero residual',
    positions: [3, 0],
    facilities: [0, 0, 0, 0],
    observations: [3],
    distanceSmoothing: 4,
    residual: 2,
    gradients: [-0.6, 0, -0.6, 0],
    unresolvedCount: 3
  }
])('uses prediction derivatives for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-derivatives');
  try {
    const facilityCount = fixture.facilities.length / 2;
    const result = createOutput(rig, facilityCount, 0);
    rig.run(
      new GPUAccessibilityInverse({
        positions: rig.input(
          Float32Array.from(fixture.positions),
          'float32x2',
          fixture.observations.length
        ),
        observedAccessibility: rig.input(Float32Array.from(fixture.observations), 'float32'),
        initialFacilities: rig.input(
          Float32Array.from(fixture.facilities),
          'float32x2',
          facilityCount
        ),
        parameters: rig.input(
          getGPUAccessibilityInverseParameterValues({distanceSmoothing: fixture.distanceSmoothing}),
          'float32'
        ),
        maximumIterations: 0,
        output: result.output
      })
    );
    expectClose(await result.residual.readFloat32(), [fixture.residual], 'RMSE');
    expectClose(await result.gradients.read(), fixture.gradients, 'shared derivative');
    expect(await result.readFlags()).toMatchObject({
      unresolvedCount: fixture.unresolvedCount,
      converged: Number(fixture.residual === 0),
      validity: 1
    });
  } finally {
    rig.destroy();
  }
});

it('keeps a smoothing residual smaller than the distance representation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-small-residual');
  try {
    const result = createOutput(rig, 1, 0);
    const distanceSmoothing = 2 ** -12;
    rig.run(
      new GPUAccessibilityInverse({
        positions: rig.input(Float32Array.of(0, 0), 'float32x2', 1),
        observedAccessibility: rig.input(Float32Array.of(4), 'float32'),
        initialFacilities: rig.input(Float32Array.of(4, 0), 'float32x2', 1),
        parameters: rig.input(
          getGPUAccessibilityInverseParameterValues({distanceSmoothing, lossTolerance: 1e-9}),
          'float32'
        ),
        maximumIterations: 0,
        output: result.output
      })
    );
    const radius = Math.hypot(4, distanceSmoothing);
    const residual = distanceSmoothing ** 2 / (radius + 4);
    expectClose(await result.residual.readFloat32(), [residual], 'nonzero RMSE', 3e-6, 0);
    expectClose(await result.lossHistory.readFloat32(), [0.5 * residual ** 2], 'loss', 3e-6, 0);
    expectClose(await result.gradients.read(), [(residual * 4) / radius, 0], 'gradient', 3e-6, 0);
    expect(await result.readFlags()).toMatchObject({
      converged: 0,
      iterationLimitReached: 1,
      validity: 1
    });
  } finally {
    rig.destroy();
  }
});

it('refuses a nonzero residual whose half-squared loss is subnormal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-subnormal-loss');
  try {
    const result = createOutput(rig, 1, 0);
    const distanceSmoothing = 2 ** -39;
    rig.run(
      new GPUAccessibilityInverse({
        positions: rig.input(Float32Array.of(0, 0), 'float32x2', 1),
        observedAccessibility: rig.input(Float32Array.of(distanceSmoothing - 2 ** -63), 'float32'),
        initialFacilities: rig.input(Float32Array.of(0, 0), 'float32x2', 1),
        parameters: rig.input(
          getGPUAccessibilityInverseParameterValues({distanceSmoothing, lossTolerance: 0}),
          'float32'
        ),
        maximumIterations: 0,
        output: result.output
      })
    );
    expect(await result.residual.readFloat32()).toEqual([NaN]);
    expect(await result.lossHistory.readFloat32()).toEqual([NaN]);
    expect(await result.readFlags()).toMatchObject({
      invalidCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      validity: 0
    });
  } finally {
    rig.destroy();
  }
});

it.each([
  0, 5_000_000
])('recovers the facility with a projected translation of %i', async translation => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-translated');
  try {
    const maximumIterations = 112;
    const positions = Float32Array.of(translation - 3, 0, translation, 3, translation, -3);
    const truth = [translation + 4, 0];
    const initial = Float32Array.of(translation + 2, 0);
    const settings = {temperature: 1, distanceSmoothing: 0.125, lossTolerance: 0.025};
    const observations = Float32Array.from(predictAccessibilityOnCPU(positions, truth, settings));
    const parameters = rig.output('float32', 4);
    parameters.buffer.write(getGPUAccessibilityInverseParameterValues(settings));
    const result = createOutput(rig, 1, maximumIterations);
    rig.run(
      new GPUAccessibilityInverse({
        positions: rig.input(positions, 'float32x2', 3),
        observedAccessibility: rig.input(observations, 'float32'),
        initialFacilities: rig.input(initial, 'float32x2', 1),
        parameters: parameters.view,
        maximumIterations,
        output: result.output
      })
    );
    expectClose(await result.facilities.read(), truth, 'projected fit', 0, 0.035);
    expect((await result.residual.readFloat32())[0]).toBeLessThanOrEqual(settings.lossTolerance);
    const fittedFlags = await result.readFlags();
    expect(fittedFlags).toMatchObject({converged: 1, validity: 1});
    expect(fittedFlags['iterationCount']).toBeGreaterThan(2);

    // Several records in both dispatch buffers were armed on the first submission.
    parameters.buffer.write(
      getGPUAccessibilityInverseParameterValues({...settings, lossTolerance: 3})
    );
    rig.resubmit();
    expect(await result.facilities.read()).toEqual(Array.from(initial));
    const history = await result.lossHistory.readFloat32();
    expect(history[0]).toBeGreaterThan(1);
    expect(history.slice(1)).toEqual(new Array(maximumIterations).fill(NaN));
    expect(await result.readFlags()).toMatchObject({iterationCount: 0, converged: 1, validity: 1});
  } finally {
    rig.destroy();
  }
});

it('recovers the seed cell center from the exact forward distance field', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-exact-field');
  try {
    const grid = makeGPURasterMetadata({width: 3, height: 3, cellSize: 1, rowDirection: 'north'});
    const positions = new Float32Array(18);
    for (let cell = 0; cell < 9; cell++) {
      positions.set([(cell % 3) + 0.5, Math.floor(cell / 3) + 0.5], 2 * cell);
    }
    const firstDistances = rig.output('float32', 9);
    const secondDistances = rig.output('float32', 9);
    const forwardParameters = rig.input(getGPUDistanceFieldParameterValues({}, grid), 'float32');
    const maximumIterations = 96;
    const result = createOutput(rig, 1, maximumIterations);
    rig.run(
      new GPUDistanceField({
        id: 'first-seed',
        grid,
        mode: 'exact',
        parameters: forwardParameters,
        seedPositions: rig.input(Float32Array.of(0.1, 0.1), 'float32x2', 1),
        output: {distances: firstDistances.view}
      }),
      new GPUDistanceField({
        id: 'second-seed',
        grid,
        mode: 'exact',
        parameters: forwardParameters,
        seedPositions: rig.input(Float32Array.of(0.9, 0.9), 'float32x2', 1),
        output: {distances: secondDistances.view}
      }),
      new GPUAccessibilityInverse({
        positions: rig.input(positions, 'float32x2', 9),
        observedAccessibility: firstDistances.view,
        initialFacilities: rig.input(Float32Array.of(1, 0.75), 'float32x2', 1),
        parameters: rig.input(
          getGPUAccessibilityInverseParameterValues({
            distanceSmoothing: 0.002,
            lossTolerance: 0.01
          }),
          'float32'
        ),
        maximumIterations,
        output: result.output
      })
    );
    const distances = await firstDistances.readFloat32();
    expectClose(
      distances,
      Array.from({length: 9}, (_, cell) => Math.hypot(cell % 3, Math.floor(cell / 3))),
      'center-to-center distances'
    );
    expect(await secondDistances.readFloat32()).toEqual(distances);
    expectClose(await result.facilities.read(), [0.5, 0.5], 'recovered cell center', 0, 0.02);
    expect((await result.residual.readFloat32())[0]).toBeLessThanOrEqual(0.01);
    expect(await result.readFlags()).toMatchObject({converged: 1, unresolvedCount: 0, validity: 1});
  } finally {
    rig.destroy();
  }
});

it('recovers two hidden facilities and matches the full CPU Adam loss history', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-twin');
  try {
    const maximumIterations = 64;
    const input = createAccessibilityTwinExperiment();
    const expected = fitAccessibilityOnCPU(input, input.learningRate, maximumIterations);
    const result = createOutput(rig, 2, maximumIterations);
    rig.run(
      new GPUAccessibilityInverse({
        positions: rig.input(input.positions, 'float32x2', input.observations.length),
        observedAccessibility: rig.input(input.observations, 'float32'),
        initialFacilities: rig.input(input.facilities, 'float32x2', 2),
        parameters: rig.input(
          getGPUAccessibilityInverseParameterValues({...input, lossTolerance: 0}),
          'float32'
        ),
        maximumIterations,
        output: result.output
      })
    );
    const actual = await result.facilities.read();
    const actualLoss = await result.lossHistory.readFloat32();
    expectClose(actual, expected.facilities, 'CPU Adam locations', 5e-5, 5e-5);
    expectClose(actual, input.truth, 'synthetic locations', 0, 0.03);
    expectClose(actualLoss, expected.lossHistory, 'CPU Adam history', 5e-4, 1e-6);
    expect(actualLoss[maximumIterations]).toBeLessThan(actualLoss[0] * 0.02);
    const finalInput = {...input, facilities: actual};
    expectClose(
      await result.residual.readFloat32(),
      [Math.sqrt(2 * computeAccessibilityLossOnCPU(finalInput))],
      'residual at the returned weights',
      3e-4,
      1e-6
    );
    expectClose(
      await result.gradients.read(),
      differentiateAccessibilityLossOnCPU(finalInput),
      'gradient at the returned weights',
      3e-4,
      2e-6
    );
    expect(await result.readFlags()).toEqual({
      iterationCount: maximumIterations,
      converged: 0,
      iterationLimitReached: 1,
      invalidCount: 0,
      unresolvedCount: 0,
      approximation: 1,
      validity: 1
    });
  } finally {
    rig.destroy();
  }
});

it('replays a one-step budget, initial convergence, all masked rows, and invalid parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'inverse-accessibility-replay');
  try {
    const result = createOutput(rig, 1, 1);
    const settings = {distanceSmoothing: 12, learningRate: 0.25, lossTolerance: 0};
    const parameters = rig.output('float32', 4);
    const mask = rig.output('uint32', 1);
    const observations = rig.output('float32', 1);
    parameters.buffer.write(getGPUAccessibilityInverseParameterValues(settings));
    mask.buffer.write(Uint32Array.of(1));
    observations.buffer.write(Float32Array.of(11));
    rig.run(
      new GPUAccessibilityInverse({
        positions: rig.input(Float32Array.of(0, 0), 'float32x2', 1),
        observedAccessibility: observations.view,
        mask: mask.view,
        initialFacilities: rig.input(Float32Array.of(3, 4), 'float32x2', 1),
        parameters: parameters.view,
        maximumIterations: 1,
        output: result.output
      })
    );
    // Radius 13 minus observed 11 gives positive gradients in both coordinates.
    // On the first bias-corrected Adam update they each decrease by the learning rate.
    const updatedResidual = Math.hypot(2.75, 3.75, 12) - 11;
    expectClose(await result.facilities.read(), [2.75, 3.75], 'one Adam update', 0, 1e-6);
    expectClose(
      await result.lossHistory.readFloat32(),
      [2, 0.5 * updatedResidual ** 2],
      'initial and updated losses'
    );
    expect(await result.readFlags()).toMatchObject({
      iterationCount: 1,
      iterationLimitReached: 1,
      converged: 0,
      unresolvedCount: 1,
      validity: 1
    });

    parameters.buffer.write(
      getGPUAccessibilityInverseParameterValues({...settings, lossTolerance: 1.95})
    );
    rig.resubmit();
    expect(await result.readFlags()).toMatchObject({
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      validity: 1
    });

    parameters.buffer.write(
      getGPUAccessibilityInverseParameterValues({...settings, lossTolerance: 2})
    );
    rig.resubmit();
    expect(await result.facilities.read()).toEqual([3, 4]);
    expect(await result.lossHistory.readFloat32()).toEqual([2, NaN]);
    expect(await result.readFlags()).toMatchObject({
      iterationCount: 0,
      converged: 1,
      iterationLimitReached: 0,
      validity: 1
    });

    const invalidFlags = {
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      invalidCount: 0,
      unresolvedCount: 0,
      approximation: 0,
      validity: 0
    };
    const expectInvalidFloats = async () => {
      expect(await result.facilities.read()).toEqual([NaN, NaN]);
      expect(await result.gradients.read()).toEqual([NaN, NaN]);
      expect(await result.lossHistory.readFloat32()).toEqual([NaN, NaN]);
      expect(await result.residual.readFloat32()).toEqual([NaN]);
    };

    // Transition directly from finite output. The invalid temperature cannot hide the bad row.
    observations.buffer.write(Float32Array.of(-1));
    parameters.buffer.write(Float32Array.of(0, 12, 0.25, 2));
    rig.resubmit();
    await expectInvalidFloats();
    expect(await result.readFlags()).toEqual({...invalidFlags, invalidCount: 1});

    mask.buffer.write(Uint32Array.of(0));
    parameters.buffer.write(getGPUAccessibilityInverseParameterValues(settings));
    rig.resubmit();
    await expectInvalidFloats();
    expect(await result.readFlags()).toEqual(invalidFlags);

    mask.buffer.write(Uint32Array.of(1));
    observations.buffer.write(Float32Array.of(11));
    rig.resubmit();
    expectClose(await result.facilities.read(), [2.75, 3.75], 'restored fit', 0, 1e-6);
    expect(await result.readFlags()).toMatchObject({iterationCount: 1, validity: 1});
  } finally {
    rig.destroy();
  }
});
