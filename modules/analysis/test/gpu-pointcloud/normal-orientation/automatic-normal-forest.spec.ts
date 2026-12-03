// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUPointCloudNormalOrientation,
  type GPUPointCloudAutomaticNormalOrientationProps,
  type GPUPointCloudNormalOrientationProps,
  type GPUPointCloudNormalOrientationStatus
} from '../../../src/pointcloud-analysis/normal-orientation/gpu-pointcloud-normal-orientation';
import {
  getGPUPointCloudNormalOrientationParameterValues,
  NORMAL_ORIENTATION_STATUS_FIELDS
} from '../../../src/pointcloud-analysis/normal-orientation/normal-orientation-parameters';
import {
  GPU_POINT_CLOUD_FEATURES_STATUS_NOT_CONVERGED,
  GPU_POINT_CLOUD_FEATURES_STATUS_TRUNCATED
} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-features';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {
  makeAutomaticForestInput,
  makeEndpointOrderInput,
  makeRoundedDistanceTieInput,
  orientAutomaticNormalsOnCPU
} from './automatic-normal-forest-reference';
import {makeTiedOrientationInput, orientNormalsOnCPU} from './normal-orientation-reference';

type OrientationInputs =
  | Omit<GPUPointCloudAutomaticNormalOrientationProps, 'output'>
  | Omit<GPUPointCloudNormalOrientationProps, 'output'>;
type ExpectedRows = Pick<
  ReturnType<typeof orientAutomaticNormalsOnCPU>,
  'normals' | 'componentRows' | 'validity' | 'inputIncomplete' | 'candidateOverflow'
>;

function addOrientation(fixture: ReturnType<typeof makeSpatialFixture>, inputs: OrientationInputs) {
  const pointCount = inputs.normals.length;
  const normals = fixture.view('float32x3', new Float32Array(pointCount * 3).fill(NaN), 12);
  const validity = fixture.view('uint32', new Uint32Array(pointCount).fill(73), 8);
  const componentRows = fixture.view('uint32', new Uint32Array(pointCount).fill(73), 16);
  const statusBuffers = NORMAL_ORIENTATION_STATUS_FIELDS.map(
    field => [field, fixture.view('uint32', Uint32Array.of(73), 4)] as const
  );
  const status = Object.fromEntries(
    statusBuffers.map(([field, scalar]) => [field, scalar.view])
  ) as GPUPointCloudNormalOrientationStatus;
  fixture.graph.add(
    new GPUPointCloudNormalOrientation({
      ...inputs,
      output: {
        normals: normals.view,
        validity: validity.view,
        componentRows: componentRows.view,
        status
      }
    })
  );
  return async (
    expected: ExpectedRows,
    iterationCount: number,
    converged = 1
  ) => {
    const {candidateOverflow, inputIncomplete} = expected;
    const expectedStatus = {
      complete: Number(Boolean(converged) && !inputIncomplete && !candidateOverflow),
      converged,
      iterationCount,
      iterationLimitReached: 1 - converged,
      candidateOverflow,
      inputIncomplete
    };
    const [actualNormals, actualValidity, actualComponents, ...actualStatus] = await Promise.all([
      readIntegers(normals.buffer, 12),
      readIntegers(validity.buffer, 8),
      readIntegers(componentRows.buffer, 16),
      ...statusBuffers.map(([, scalar]) => readIntegers(scalar.buffer, 4))
    ]);
    const expectedWords = new Uint32Array(
      expected.normals.buffer,
      expected.normals.byteOffset,
      expected.normals.length
    );
    expect(actualNormals.slice(0, pointCount * 3)).toEqual(Array.from(expectedWords));
    expect(actualValidity.slice(0, pointCount)).toEqual(Array.from(expected.validity));
    expect(actualComponents.slice(0, pointCount)).toEqual(Array.from(expected.componentRows));
    expect(actualStatus).toEqual(
      NORMAL_ORIENTATION_STATUS_FIELDS.map(field => [expectedStatus[field]])
    );
  };
}

it('matches 3D Kruskal on tied and disconnected support and rebuilds the forest on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeAutomaticForestInput();
    const positions = fixture.view('float32x3', input.positions, 24);
    const normals = fixture.view('float32x3', input.normals, 12);
    const mask = fixture.view('uint32', input.mask, 8);
    const featureStatus = new Uint32Array(input.mask.length);
    const features = fixture.view('uint32', featureStatus, 4);
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudNormalOrientationParameterValues(input),
      8
    );
    const expectOrientation = addOrientation(fixture, {
      positions: positions.view,
      normals: normals.view,
      mask: mask.view,
      featureStatus: features.view,
      parameters: parameters.view
    });

    await fixture.run();
    await expectOrientation(orientAutomaticNormalsOnCPU(input), 1);

    // Both radius-length links through row 6 are needed to join the first two trees.
    input.mask[6] = 2;
    mask.buffer.write(input.mask, 8);
    await fixture.run();
    await expectOrientation(orientAutomaticNormalsOnCPU(input), 2);

    // The zero radius keeps only coincident rows. Malformed masked data has no loss flags.
    input.radius = 0;
    input.mask[6] = 0;
    input.positions[18] = NaN;
    input.positions[21] = 0;
    input.normals[18] = NaN;
    featureStatus[6] = 14;
    parameters.buffer.write(getGPUPointCloudNormalOrientationParameterValues(input), 8);
    mask.buffer.write(input.mask, 8);
    positions.buffer.write(input.positions, 24);
    normals.buffer.write(input.normals, 12);
    features.buffer.write(featureStatus, 4);
    await fixture.run();
    await expectOrientation(orientAutomaticNormalsOnCPU({...input, featureStatus}), 1);

    // A live coordinate above the supported range is excluded and clears completeness.
    input.positions[8] = 2 ** 62;
    positions.buffer.write(input.positions, 24);
    await fixture.run();
    await expectOrientation(orientAutomaticNormalsOnCPU({...input, featureStatus}), 1);

    // The same compiled graph recovers after repairing the coordinate and restoring the radius.
    input.positions[8] = 3;
    input.radius = 3;
    positions.buffer.write(input.positions, 24);
    parameters.buffer.write(getGPUPointCloudNormalOrientationParameterValues(input), 8);
    await fixture.run();
    await expectOrientation(orientAutomaticNormalsOnCPU({...input, featureStatus}), 2);
  } finally {
    fixture.destroy();
  }
});

it('breaks a tied rectangle bridge by the lower endpoint and distinguishes one-ULP weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeEndpointOrderInput();
    const positions = fixture.view('float32x3', input.positions);
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudNormalOrientationParameterValues(input)
    );
    const expectOrientation = addOrientation(fixture, {
      positions: positions.view,
      normals: fixture.view('float32x3', input.normals).view,
      parameters: parameters.view
    });
    await fixture.run();
    // Both length-one edges win first. Bridge 0–3 has a positive dot. Choosing 1–2
    // after sorting by the higher endpoint first would flip both rows of the second tree.
    const expected = {
      normals: input.normals,
      validity: Uint32Array.of(1, 1, 1, 1),
      componentRows: Uint32Array.of(0, 0, 0, 0),
      inputIncomplete: 0,
      candidateOverflow: 0
    };
    expect(orientAutomaticNormalsOnCPU(input)).toMatchObject(expected);
    await expectOrientation(expected, 2);

    // The competing cross edges are 0–3 at 2^24 + 2 and 1–2 at 2^24. Both pass
    // the radius check. If key arithmetic drops the two unit contributions, the
    // resulting tie wrongly favors 0–3 and leaves the second component's signs unchanged.
    input.positions.set([0, 0, 0, 0, 4, 0, 4096, 4, 0, 4096, 1, 1]);
    input.radius = Infinity;
    positions.buffer.write(input.positions);
    parameters.buffer.write(getGPUPointCloudNormalOrientationParameterValues(input));
    const expectedShorterBridge = {
      ...expected,
      normals: Float32Array.of(1, 0, 0, 1, 2, 0, -1, 2, -0, -1, -0, -0)
    };
    await fixture.run();
    expect(orientAutomaticNormalsOnCPU(input)).toMatchObject(expectedShorterBridge);
    await expectOrientation(expectedShorterBridge, 2);
  } finally {
    fixture.destroy();
  }
});

it('uses rounded ties for edge order and exact distances for radius admission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeRoundedDistanceTieInput();
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudNormalOrientationParameterValues(input)
    );
    const expectOrientation = addOrientation(fixture, {
      positions: fixture.view('float32x3', input.positions).view,
      normals: fixture.view('float32x3', input.normals).view,
      parameters: parameters.view
    });
    const expected = {
      // 1–2 and 0–1 both have positive dots. Row 2 keeps its negative X sign.
      normals: Float32Array.of(1, 0, 0, 1, 2, 0, -1, 2, 0),
      validity: Uint32Array.of(1, 1, 1),
      componentRows: Uint32Array.of(0, 0, 0),
      inputIncomplete: 0,
      candidateOverflow: 0
    };
    await fixture.run();
    expect(orientAutomaticNormalsOnCPU(input)).toMatchObject(expected);
    await expectOrientation(expected, 1);

    // The exact cutoff excludes 0–1. The negative dot on 0–2 flips both non-anchor rows.
    input.radius = 1;
    parameters.buffer.write(getGPUPointCloudNormalOrientationParameterValues(input));
    const cutoff = {
      ...expected,
      normals: Float32Array.of(1, 0, 0, -1, -2, -0, 1, -2, -0)
    };
    await fixture.run();
    expect(orientAutomaticNormalsOnCPU(input)).toMatchObject(cutoff);
    await expectOrientation(cutoff, 1);
  } finally {
    fixture.destroy();
  }
});

it('rejects exact radius excesses and keeps the exact normal sign after a tiny translation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = {
      positions: Float32Array.of(0, 0, 0, 4096, 1, 1),
      normals: Float32Array.of(1, -(2 ** -27), -1, 1, 2 ** -27, 1),
      radius: 4096
    };
    const positions = fixture.view('float32x3', input.positions, 12);
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudNormalOrientationParameterValues(input)
    );
    const expectOrientation = addOrientation(fixture, {
      positions: positions.view,
      normals: fixture.view('float32x3', input.normals).view,
      parameters: parameters.view
    });
    const separate = {
      normals: input.normals,
      validity: Uint32Array.of(1, 1),
      componentRows: Uint32Array.of(0, 1),
      inputIncomplete: 0,
      candidateOverflow: 0
    };
    const joined = {
      ...separate,
      normals: Float32Array.of(1, -(2 ** -27), -1, -1, -(2 ** -27), -1),
      componentRows: Uint32Array.of(0, 0)
    };
    // The squared length is 2^24 + 2, strictly outside the radius.
    await fixture.run();
    expect(orientAutomaticNormalsOnCPU(input)).toMatchObject(separate);
    await expectOrientation(separate, 0);

    // The squared length is 1 + 2^-54 and rounds to 1 even in JavaScript.
    input.positions.set([1, 2 ** -27, 0], 3);
    input.radius = 1;
    positions.buffer.write(input.positions, 12);
    parameters.buffer.write(getGPUPointCloudNormalOrientationParameterValues(input));
    await fixture.run();
    expect(orientAutomaticNormalsOnCPU(input)).toMatchObject(separate);
    await expectOrientation(separate, 0);

    // Exactly at the radius, the negative dot flips row 1. Translation leaves that result intact.
    for (const offset of [0, 2 ** -40]) {
      input.positions.set([0, offset, 0, 1, offset, 0]);
      positions.buffer.write(input.positions, 12);
      await fixture.run();
      expect(orientAutomaticNormalsOnCPU(input)).toMatchObject(joined);
      await expectOrientation(joined, 1);
    }
  } finally {
    fixture.destroy();
  }
});

it('reports live fit loss and an invalid radius independently, then clears each on repair', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = {
      positions: Float32Array.of(0, 0, 0, 1, 0, 0),
      normals: Float32Array.of(1, -0, 0, -1, 0, 0),
      featureStatus: Uint32Array.of(0, 0),
      radius: 1
    };
    const features = fixture.view('uint32', input.featureStatus);
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudNormalOrientationParameterValues(input)
    );
    const expectOrientation = addOrientation(fixture, {
      positions: fixture.view('float32x3', input.positions).view,
      normals: fixture.view('float32x3', input.normals).view,
      featureStatus: features.view,
      parameters: parameters.view
    });
    const healthy = {
      normals: Float32Array.of(1, -0, 0, 1, -0, -0),
      validity: Uint32Array.of(1, 1),
      componentRows: Uint32Array.of(0, 0),
      inputIncomplete: 0,
      candidateOverflow: 0
    };
    await fixture.run();
    await expectOrientation(healthy, 1);

    input.featureStatus[1] = GPU_POINT_CLOUD_FEATURES_STATUS_TRUNCATED;
    features.buffer.write(input.featureStatus);
    await fixture.run();
    await expectOrientation({...healthy, candidateOverflow: 1}, 1);

    input.featureStatus[1] = 0;
    features.buffer.write(input.featureStatus);
    await fixture.run();
    await expectOrientation(healthy, 1);

    input.featureStatus[1] = GPU_POINT_CLOUD_FEATURES_STATUS_NOT_CONVERGED;
    features.buffer.write(input.featureStatus);
    await fixture.run();
    await expectOrientation(
      {
        ...healthy,
        normals: Float32Array.of(1, -0, 0, 0, 0, 0),
        validity: Uint32Array.of(1, 0),
        componentRows: Uint32Array.of(0, 0xffffffff),
        inputIncomplete: 1
      },
      0
    );

    input.featureStatus[1] = 0;
    features.buffer.write(input.featureStatus);
    await fixture.run();
    await expectOrientation(healthy, 1);

    parameters.buffer.write(Float32Array.of(-1));
    await fixture.run();
    await expectOrientation(
      {
        ...healthy,
        normals: input.normals,
        componentRows: Uint32Array.of(0, 1),
        inputIncomplete: 1
      },
      0
    );

    parameters.buffer.write(getGPUPointCloudNormalOrientationParameterValues(input));
    await fixture.run();
    await expectOrientation(healthy, 1);
  } finally {
    fixture.destroy();
  }
});

it('publishes zero- and one-round forests before the last bridge and handles an empty replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = {
      positions: Float32Array.of(0, 0, 0, 0, 0, 1, 0, 0, 4, 0, 0, 5),
      normals: Float32Array.of(1, -0, 0, -1, 0, 0, -1, -0, 0, 1, 0, 0)
    };
    const ports = {
      positions: fixture.view('float32x3', input.positions).view,
      normals: fixture.view('float32x3', input.normals).view
    };
    const expectZero = addOrientation(fixture, {...ports, id: 'zero', maximumIterations: 0});
    const expectPartial = addOrientation(fixture, {...ports, id: 'partial', maximumIterations: 1});
    const expectFull = addOrientation(fixture, {...ports, id: 'full'});
    const emptyInput = {positions: new Float32Array(0), normals: new Float32Array(0)};
    const parameters = fixture.view('float32', Float32Array.of(NaN));
    const expectEmpty = addOrientation(fixture, {
      id: 'empty',
      positions: fixture.view('float32x3', emptyInput.positions).view,
      normals: fixture.view('float32x3', emptyInput.normals).view,
      parameters: parameters.view
    });

    await fixture.run();
    // Two length-one edges win the first round, then the length-three bridge wins the second.
    await expectZero(orientAutomaticNormalsOnCPU({...input, radius: 0}), 0, 0);
    await expectPartial(orientAutomaticNormalsOnCPU({...input, radius: 1}), 1, 0);
    await expectFull(orientAutomaticNormalsOnCPU(input), 2);
    await expectEmpty(orientAutomaticNormalsOnCPU({...emptyInput, radius: NaN}), 0);

    parameters.buffer.write(Float32Array.of(Infinity));
    await fixture.run();
    await expectEmpty(orientAutomaticNormalsOnCPU(emptyInput), 0);
  } finally {
    fixture.destroy();
  }
});

it('preserves the supplied graph tie order, anchor and signed-zero bits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeTiedOrientationInput();
    input.normals[2] = -0;
    const expectOrientation = addOrientation(fixture, {
      normals: fixture.view('float32x3', input.normals).view,
      neighbors: {
        counts: fixture.view('uint32', input.counts).view,
        indices: fixture.view('uint32', input.indices).view,
        capacity: input.capacity
      }
    });
    await fixture.run();
    await expectOrientation(orientNormalsOnCPU(input), 1);
  } finally {
    fixture.destroy();
  }
});
