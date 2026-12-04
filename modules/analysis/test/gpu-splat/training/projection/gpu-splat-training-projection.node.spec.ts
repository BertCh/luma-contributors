// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplatTrainingProjection,
  GPUSplatTrainingProjectionAdjoint,
  type GPUSplatTrainingProjectionAdjointProps,
  type GPUSplatTrainingProjectionProps
} from '../../../../src/splat-analysis/training/projection/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../../utils/gpu-contributor-test-utils';
import {
  differenceProjectionAdjoint,
  evaluateProjectionReference,
  type ProjectionReferenceScene
} from './splat-training-projection-reference';

function makeDeclarationFixture(rowCount = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  function view<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `test-${nextView++}`, format, length);
  }
  const status = () => ({
    complete: view('uint32', 1),
    invalidCount: view('uint32', 1),
    approximation: view('uint32', 1)
  });
  const scene = {
    positions: view('float32x3', rowCount),
    covariances: view('float32', rowCount * 6),
    camera: view('float32', 24)
  };
  const projection: GPUSplatTrainingProjectionProps = {
    ...scene,
    appearance: view('float32x4', rowCount),
    output: {
      depths: view('float32', rowCount),
      weights: view('float32', rowCount * 9),
      validity: view('uint32', rowCount),
      status: status()
    }
  };
  const adjoint: GPUSplatTrainingProjectionAdjointProps = {
    ...scene,
    projectionValidity: projection.output.validity,
    projectedGradients: view('float32', rowCount * 9),
    depthAdjoints: view('float32', rowCount),
    output: {
      gradients: view('float32', rowCount * 9),
      cameraGradients: view('float32', 10),
      status: status()
    }
  };
  return {device, graph, view, projection, adjoint};
}

it('derives the pinhole and symmetric covariance derivatives by hand', () => {
  const scene: ProjectionReferenceScene = {
    positions: [1, -2, 4],
    covariances: [2, 0.25, -0.5, 3, 0.75, 4],
    camera: {
      kind: 'perspective',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      focalLength: [4, 6],
      principalPoint: [1, 2],
      near: 0.5,
      far: 8
    }
  };
  // J rows are (1, 0, -1/4) and (0, 3/2, 3/4). Contracting with this covariance gives:
  expect(Array.from(evaluateProjectionReference(scene))).toEqual([
    2, -1, 2.5, -1.03125, 10.6875, 4
  ]);
  const derivative = differenceProjectionAdjoint(scene, [0, 0, 0, 1, 0, 0.5]);
  const expected = [-1.03125, 0.5625, 1.5546875, 0, 1.5, 0.75, 0, -0.375, -0.1875];
  expected.forEach((value, index) => expect(derivative[index]).toBeCloseTo(value, 8));
  expect(derivative[12]).toBeCloseTo(expected[0], 8);
  expect(derivative[13]).toBeCloseTo(expected[1], 8);
  expect(derivative[14]).toBeCloseTo(expected[2], 8);
  expect(derivative[15]).toBeCloseTo(-1.03125 / 4, 8);
  expect(derivative[16]).toBeCloseTo(-1.03125 / 6, 8);
  expect(derivative[17]).toBe(0);
  expect(derivative[18]).toBe(0);
  const depthDerivative = differenceProjectionAdjoint(scene, [0, 0, 0, 0, 0, 1]);
  // Camera-space rotation changes z by ωx*y - ωy*x. Additive translation changes z only via tz.
  [-2, -1, 0, 0, 0, 1, 0, 0, 0, 0].forEach((value, index) =>
    expect(depthDerivative[9 + index]).toBeCloseTo(value, 8)
  );
  for (const depth of [0, scene.camera.near, scene.camera.far]) {
    expect(
      evaluateProjectionReference({...scene, positions: [1, -2, depth]}).every(Number.isNaN)
    ).toBe(true);
  }
});

it('refuses malformed ports, unsupported status, non-Cartesian context and aliases at construction', () => {
  const {device, graph, view, projection, adjoint} = makeDeclarationFixture();
  try {
    const forwardOutput = projection.output;
    const reverseOutput = adjoint.output;
    const unsupported = {coordinateSpace: 'longitude-latitude', metric: 'great-circle'} as const;
    const sharedWeightBuffer = graph.createDataView(projection.covariances.buffer, {
      format: 'float32',
      length: 2
    });
    const forwardRefusals: [Partial<GPUSplatTrainingProjectionProps>, RegExp][] = [
      [{positions: view('float32x3', 0)}, /positions\.length must be an integer in \[1, 256\]/],
      [{positions: view('float32x3', 257)}, /positions\.length must be an integer in \[1, 256\]/],
      [
        {positions: view('float32x4', 2) as never},
        /positions must be packed, uint32-aligned float32x3/
      ],
      [{covariances: view('float32', 11)}, /covariances must have 12 rows/],
      [{camera: view('float32', 23)}, /camera must have 24 rows/],
      [
        {appearance: view('float32x3', 2) as never},
        /appearance must be packed, uint32-aligned float32x4/
      ],
      [{appearance: view('float32x4', 1)}, /appearance must have 2 rows/],
      [{spatialContext: unsupported}, /does not support longitude-latitude coordinates/],
      [{output: undefined}, /output must be given/],
      [{output: {...forwardOutput, status: null as never}}, /output\.status must be an object/],
      [
        {output: {...forwardOutput, weights: view('float32', 17)}},
        /output\.weights must have 18 rows/
      ],
      [{output: {...forwardOutput, depths: view('float32', 3)}}, /output\.depths must have 2 rows/],
      [
        {output: {...forwardOutput, validity: view('float32', 2) as never}},
        /output\.validity must be packed, uint32-aligned uint32/
      ],
      [
        {output: {...forwardOutput, validity: view('uint32', 1)}},
        /output\.validity must have 2 rows/
      ],
      [
        {output: {...forwardOutput, depths: sharedWeightBuffer}},
        /output\.depths must not share a buffer with read-only covariances/
      ]
    ];
    const reverseRefusals: [Partial<GPUSplatTrainingProjectionAdjointProps>, RegExp][] = [
      [{projectionValidity: undefined}, /projectionValidity must be one packed view/],
      [{projectionValidity: view('uint32', 1)}, /projectionValidity must have 2 rows/],
      [
        {projectionValidity: view('float32', 2) as never},
        /projectionValidity must be packed, uint32-aligned uint32/
      ],
      [{projectedGradients: view('float32', 17)}, /projectedGradients must have 18 rows/],
      [{depthAdjoints: view('float32', 1)}, /depthAdjoints must have 2 rows/],
      [{output: undefined}, /output must be given/],
      [
        {output: {...reverseOutput, gradients: view('float32', 17)}},
        /output\.gradients must have 18 rows/
      ],
      [
        {output: {...reverseOutput, gradients: adjoint.projectedGradients}},
        /output\.gradients must not share a buffer with read-only projectedGradients/
      ],
      [
        {output: {...reverseOutput, cameraGradients: view('float32', 9)}},
        /output\.cameraGradients must have 10 rows/
      ]
    ];
    for (const [overrides, message] of forwardRefusals) {
      expect(() => new GPUSplatTrainingProjection({...projection, ...overrides})).toThrow(
        new RegExp(`^gpu-splat-training-projection ${message.source}`)
      );
    }
    for (const [overrides, message] of reverseRefusals) {
      expect(() => new GPUSplatTrainingProjectionAdjoint({...adjoint, ...overrides})).toThrow(
        new RegExp(`^gpu-splat-training-projection-adjoint ${message.source}`)
      );
    }
    const extraStatus = {...forwardOutput.status, overflow: view('uint32', 1)};
    expect(
      () =>
        new GPUSplatTrainingProjection({
          ...projection,
          output: {...forwardOutput, status: extraStatus}
        })
    ).toThrow(/^gpu-splat-training-projection output\.status\.overflow has no writer/);
    for (const field of ['complete', 'invalidCount', 'approximation'] as const) {
      const status = {...reverseOutput.status, [field]: view('uint32', 2)};
      expect(
        () =>
          new GPUSplatTrainingProjectionAdjoint({...adjoint, output: {...reverseOutput, status}})
      ).toThrow(
        new RegExp(
          `^gpu-splat-training-projection-adjoint output\\.status\\.${field} must have 1 rows`
        )
      );
    }
    const overlappingStatus = {
      ...reverseOutput.status,
      complete: reverseOutput.status.invalidCount
    };
    expect(
      () =>
        new GPUSplatTrainingProjectionAdjoint({
          ...adjoint,
          output: {...reverseOutput, status: overlappingStatus}
        })
    ).toThrow(/^gpu-splat-training-projection-adjoint .*logical byte ranges must not overlap/);
  } finally {
    device.destroy();
  }
});

it('captures view identities and lowers both projection routes within their declared node budgets', () => {
  const {device, graph, view, projection, adjoint} = makeDeclarationFixture(256);
  try {
    const forward = new GPUSplatTrainingProjection(projection);
    const reverse = new GPUSplatTrainingProjectionAdjoint(adjoint);
    const noDepth = new GPUSplatTrainingProjectionAdjoint({
      ...adjoint,
      id: 'no-depth',
      depthAdjoints: undefined
    });
    const originalWeights = projection.output.weights;
    const originalComplete = adjoint.output.status.complete;
    projection.output.weights = view('float32', 1);
    adjoint.output.status.complete = view('uint32', 3);
    adjoint.depthAdjoints = undefined;
    expect(forward.output.weights).toBe(originalWeights);
    expect(reverse.output.status.complete).toBe(originalComplete);
    const forwardNodes = forward.getCommandNodes(graph);
    const reverseNodes = reverse.getCommandNodes(graph);
    expect(forwardNodes.length).toBeLessThanOrEqual(forward.estimatedCommandNodeCount);
    expect(reverseNodes.length).toBeLessThanOrEqual(reverse.estimatedCommandNodeCount);
    const forwardSources = getParsedKernelSources(forwardNodes);
    const reverseSources = getParsedKernelSources(reverseNodes);
    expect(forwardSources.get('gpu-splat-training-projection-project')).toContain(
      'positionsOffset + rowIndex * 3u'
    );
    expect(forwardSources.get('gpu-splat-training-projection-project')).toContain(
      'isProjectionPositiveDefinite(first, remaining)'
    );
    expect(forwardSources.get('gpu-splat-training-projection-project')).toContain(
      'contractProjectionCovariance(residualAxis, covariance, residualAxis)'
    );
    expect(reverseSources.get('gpu-splat-training-projection-adjoint-differentiate')).toContain(
      'depthAdjoints[depthAdjointsOffset + index]'
    );
    expect(
      getParsedKernelSources(noDepth.getCommandNodes(graph)).get('no-depth-differentiate')
    ).toContain('let depthAdjoint = 0.0');
    expect(reverseSources.get('gpu-splat-training-projection-adjoint-publish')).toContain(
      'rejected == 0u'
    );
    expect(reverseSources.get('gpu-splat-training-projection-adjoint-publish')).toContain(
      'addTrainingCameraTerm(&sum'
    );
  } finally {
    device.destroy();
  }
});
