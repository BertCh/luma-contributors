// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUPointCloudNormalOrientation,
  type GPUPointCloudAutomaticNormalOrientationProps,
  type GPUPointCloudNormalOrientationStatus
} from '../../../src/pointcloud-analysis/normal-orientation/gpu-pointcloud-normal-orientation';
import {getGPUPointCloudNormalOrientationParameterValues} from '../../../src/pointcloud-analysis/normal-orientation/normal-orientation-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {orientAutomaticNormalsOnCPU} from './automatic-normal-forest-reference';
import {
  makeIndexedAxisSelectionInput,
  makeIndexedEndpointTieInput,
  makeIndexedRadiusBudgetInput,
  makeSparseIndexedOrientationInput
} from './indexed-normal-orientation-reference';

type ExpectedRows = Omit<ReturnType<typeof orientAutomaticNormalsOnCPU>, 'selectedEdges'>;

function addOrientation(
  fixture: ReturnType<typeof makeSpatialFixture>,
  inputs: Omit<GPUPointCloudAutomaticNormalOrientationProps, 'output'>
) {
  const pointCount = inputs.normals.length;
  const normals = fixture.view('float32x3', new Float32Array(3 * pointCount).fill(NaN), 12);
  const componentRows = fixture.view('uint32', new Uint32Array(pointCount).fill(73), 8);
  const validity = fixture.view('uint32', new Uint32Array(pointCount).fill(73), 16);
  type StatusField = keyof GPUPointCloudNormalOrientationStatus;
  const statusReadbacks: Array<() => Promise<[StatusField, number]>> = [];
  const scalar = (field: StatusField) => {
    const {buffer, view} = fixture.view('uint32', Uint32Array.of(73), 4);
    statusReadbacks.push(async () => [field, (await readIntegers(buffer, 4))[0]]);
    return view;
  };
  const status: GPUPointCloudNormalOrientationStatus = {
    complete: scalar('complete'),
    converged: scalar('converged'),
    iterationCount: scalar('iterationCount'),
    iterationLimitReached: scalar('iterationLimitReached'),
    candidateOverflow: scalar('candidateOverflow'),
    inputIncomplete: scalar('inputIncomplete')
  };
  fixture.graph.add(
    new GPUPointCloudNormalOrientation({
      ...inputs,
      output: {
        normals: normals.view,
        componentRows: componentRows.view,
        validity: validity.view,
        status
      }
    })
  );
  return async (
    expected: ExpectedRows,
    iterationCount: number,
    convergence: {converged: number; iterationLimitReached: number} = {
      converged: 1,
      iterationLimitReached: 0
    }
  ) => {
    const {candidateOverflow, inputIncomplete} = expected;
    const expectedStatus = {
      complete: Number(Boolean(convergence.converged) && !candidateOverflow && !inputIncomplete),
      ...convergence,
      iterationCount,
      candidateOverflow,
      inputIncomplete
    };
    const [normalWords, components, valid, ...statusWords] = await Promise.all([
      readIntegers(normals.buffer, 12),
      readIntegers(componentRows.buffer, 8),
      readIntegers(validity.buffer, 16),
      ...statusReadbacks.map(read => read())
    ]);
    expect(normalWords.slice(0, 3 * pointCount)).toEqual(
      Array.from(
        new Uint32Array(
          expected.normals.buffer,
          expected.normals.byteOffset,
          expected.normals.length
        )
      )
    );
    expect(components.slice(0, pointCount)).toEqual(Array.from(expected.componentRows));
    expect(valid.slice(0, pointCount)).toEqual(Array.from(expected.validity));
    expect(Object.fromEntries(statusWords)).toEqual(expectedStatus);
  };
}

it('matches exhaustive and exact Kruskal outputs across radius, tie and mask replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = {...makeIndexedEndpointTieInput(), mask: Uint32Array.of(1, 1, 1, 1)};
    const positions = fixture.view('float32x3', input.positions, 24);
    const normals = fixture.view('float32x3', input.normals, 12);
    const mask = fixture.view('uint32', input.mask, 16);
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudNormalOrientationParameterValues(input),
      8
    );
    const inputs = {
      positions: positions.view,
      normals: normals.view,
      mask: mask.view,
      parameters: parameters.view
    };
    const expectIndexed = addOrientation(fixture, {...inputs, id: 'indexed', candidateCapacity: 3});
    const expectExhaustive = addOrientation(fixture, {...inputs, id: 'exhaustive'});
    const checkReplay = async (iterationCount: number) => {
      positions.buffer.write(input.positions, 24);
      normals.buffer.write(input.normals, 12);
      mask.buffer.write(input.mask, 16);
      parameters.buffer.write(getGPUPointCloudNormalOrientationParameterValues(input), 8);
      await fixture.run();
      const expected = orientAutomaticNormalsOnCPU(input);
      await expectIndexed(expected, iterationCount);
      await expectExhaustive(expected, iterationCount);
    };
    // Both bridges sit exactly at radius 3. The canonical bridge comes later in slot order.
    await checkReplay(2);

    input.radius = 0;
    input.positions.set([-0, 0, -0, 0, 0, 0, 2, 0, 0, 2, 0, 2 ** -149]);
    // The first two positions coincide. The last pair's subnormal Z separation is nonzero.
    await checkReplay(1);

    input.positions.set([0, 0, 0, 1, 2 ** -13, 0, 1, 0, 0, NaN, 0, 0]);
    input.normals.set([1, 0, 0, 1, 2, 0, -1, 2, 0, NaN, 0, 0]);
    input.mask[3] = 0;
    // Both distances to row zero round to 1. Exactly one passes the finite inclusive cutoff.
    input.radius = Infinity;
    await checkReplay(1);
    input.radius = 1;
    await checkReplay(1);

    input.mask.fill(0);
    await checkReplay(0);
  } finally {
    fixture.destroy();
  }
});

it('chooses the exact wider axis and keeps the zero-radius pair within one slot', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeIndexedAxisSelectionInput();
    const expectOrientation = addOrientation(fixture, {
      positions: fixture.view('float32x3', input.positions).view,
      normals: fixture.view('float32x3', input.normals).view,
      parameters: fixture.view('float32', getGPUPointCloudNormalOrientationParameterValues(input))
        .view,
      candidateCapacity: 1
    });
    // Y spans 1 + 2^-25 and orders rows [1, 0, 2, 3]. X spans 1 and orders [0, 1, 2, 3].
    // Only the Y order places the coincident rows next to each other with this capacity.
    const expected = {
      componentRows: Uint32Array.of(0, 1, 0, 3),
      normals: Float32Array.of(1, -0, 0, 1, 0, 0, 1, -0, 0, 1, 0, 0),
      validity: Uint32Array.of(1, 1, 1, 1),
      candidateOverflow: 0,
      inputIncomplete: 0
    };
    await fixture.run();
    await expectOrientation(expected, 1, {converged: 1, iterationLimitReached: 0});
  } finally {
    fixture.destroy();
  }
});

it('reports an omitted radius candidate separately from a known residual cut and resets on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = {...makeIndexedRadiusBudgetInput(), mask: Uint32Array.of(1, 0, 1, 1, 1)};
    const positions = fixture.view('float32x3', input.positions);
    const mask = fixture.view('uint32', input.mask);
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudNormalOrientationParameterValues(input)
    );
    const inputs = {
      positions: positions.view,
      normals: fixture.view('float32x3', input.normals).view,
      mask: mask.view,
      parameters: parameters.view
    };
    const expectBounded = addOrientation(fixture, {...inputs, id: 'bounded', candidateCapacity: 1});
    const expectZeroRounds = addOrientation(fixture, {
      ...inputs,
      id: 'zero-rounds',
      candidateCapacity: 1,
      maximumIterations: 0
    });
    const expectFull = addOrientation(fixture, {...inputs, id: 'full', candidateCapacity: 4});
    const empty = new Float32Array(0);
    const expectEmpty = addOrientation(fixture, {
      id: 'empty',
      positions: fixture.view('float32x3', empty).view,
      normals: fixture.view('float32x3', empty).view,
      parameters: parameters.view,
      candidateCapacity: 1
    });

    // With the false slab candidate masked, row 0 can reach row 2 with one slot.
    await fixture.run();
    const masked = orientAutomaticNormalsOnCPU(input);
    expect(masked.selectedEdges).toEqual([
      [0, 2],
      [3, 4]
    ]);
    await expectBounded(
      {...masked, componentRows: Uint32Array.of(0, 0xffffffff, 0, 3, 3), candidateOverflow: 0},
      1
    );

    input.mask[1] = 1;
    mask.buffer.write(input.mask);
    await fixture.run();
    // 0–1 fits the X slab but fails XYZ. It uses the only slot, so 0–2 is unexamined.
    // Moving row 2 to X = 4 removes 0–2 from the independent Kruskal graph as well.
    const retainedPositions = input.positions.slice();
    retainedPositions[6] = 4;
    const retained = orientAutomaticNormalsOnCPU({...input, positions: retainedPositions});
    const singletons = orientAutomaticNormalsOnCPU({...input, radius: 0});
    await expectBounded({...retained, candidateOverflow: 1}, 1, {
      converged: 0,
      iterationLimitReached: 0
    });
    await expectZeroRounds({...singletons, candidateOverflow: 1}, 0, {
      converged: 0,
      iterationLimitReached: 1
    });
    await expectFull(orientAutomaticNormalsOnCPU(input), 1);
    await expectEmpty(orientAutomaticNormalsOnCPU({positions: empty, normals: empty}), 0);

    // Moving only row 0 makes the first omitted axial distance exactly 1 + 2^-25.
    // A float32 subtraction rounds it back to the radius and falsely reports candidate loss.
    input.positions[0] = -(2 ** -25);
    positions.buffer.write(input.positions);
    await fixture.run();
    const justOutside = orientAutomaticNormalsOnCPU(input);
    await expectBounded(justOutside, 1);
    await expectZeroRounds(singletons, 0, {converged: 0, iterationLimitReached: 1});
    await expectFull(justOutside, 1);

    parameters.buffer.write(Float32Array.of(NaN));
    await fixture.run();
    const invalid = orientAutomaticNormalsOnCPU({...input, radius: NaN});
    await expectBounded(invalid, 0);
    await expectZeroRounds(invalid, 0);
    await expectFull(invalid, 0);
    await expectEmpty(
      orientAutomaticNormalsOnCPU({positions: empty, normals: empty, radius: NaN}),
      0
    );

    input.radius = 0.5;
    parameters.buffer.write(getGPUPointCloudNormalOrientationParameterValues(input));
    await fixture.run();
    const separate = orientAutomaticNormalsOnCPU(input);
    await expectBounded(separate, 0);
    await expectZeroRounds(separate, 0);
    await expectFull(separate, 0);
  } finally {
    fixture.destroy();
  }
});

it('sorts 1025 Z rows whose partners are separated by 512 source rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = makeSparseIndexedOrientationInput();
    const expectOrientation = addOrientation(fixture, {
      positions: fixture.view('float32x3', input.positions).view,
      normals: fixture.view('float32x3', input.normals).view,
      parameters: fixture.view('float32', getGPUPointCloudNormalOrientationParameterValues(input))
        .view,
      candidateCapacity: 1,
      maximumIterations: 1
    });
    await fixture.run();
    await expectOrientation(input.expected, 1);
  } finally {
    fixture.destroy();
  }
});
