// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createFillNode} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUMeshHelmholtzHodge,
  MESH_HODGE_CODE,
  type GPUMeshHelmholtzHodgeOutput
} from '../../../../src/gpu-spatial-analysis/mesh-differential/helmholtz-hodge/index';
import {
  getGPUMeshDifferentialParameterValues,
  GPUMeshDifferentialOperators
} from '../../../../src/gpu-spatial-analysis/mesh-differential/index';
import {createOutputBuffer, submitGraph} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {createPaddedQueryFixture} from '../../linear-referencing/gpu-linear-referencing-chunks.test-utils';
import {createMeshOutputs} from '../mesh-differential-fixture';
import type {TriangleMesh} from '../mesh-differential-reference';
import {createHodgeOutput} from './mesh-helmholtz-hodge-fixture';
import {
  CIRCULATION_FIELD,
  CIRCULATION_MESH,
  computeMeshHodgeReference,
  DISCONNECTED_GRADIENT_FIELD,
  DISCONNECTED_GRADIENT_MESH,
  LIMITED_FIELD,
  LIMITED_MESH,
  measureMeshHodgeResidual,
  MIXED_FIELD
} from './mesh-helmholtz-hodge-reference';

type Fixture = ReturnType<typeof createPaddedQueryFixture>;

async function withFixture<Result>(run: (device: Device, fixture: Fixture) => Promise<Result>) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  try {
    return await run(device, fixture);
  } finally {
    fixture.destroy();
  }
}

function createMeshInputs(fixture: Fixture, mesh: TriangleMesh) {
  return {
    positions: fixture.input('positions', 'float32x3', new Float32Array(mesh.positions.flat())),
    triangles: fixture.input('triangles', 'uint32x3', new Uint32Array(mesh.triangles.flat()))
  };
}

async function readProjection(fixture: Fixture, output: GPUMeshHelmholtzHodgeOutput) {
  return {
    status: await fixture.readRows(Object.values(output.status)),
    potential: await fixture.read(output.potential),
    gradient: await fixture.read(output.gradient),
    residual: await fixture.read(output.residual),
    residualSquared: (await fixture.read(output.residualSquared))[0]
  };
}

function expectNear(actual: readonly number[], expected: readonly number[], tolerance: number) {
  expect(actual.length).toBe(expected.length);
  expected.forEach((value, index) => {
    expect(Number.isFinite(actual[index])).toBe(true);
    expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(tolerance);
  });
}

function expectUnavailable(result: Awaited<ReturnType<typeof readProjection>>) {
  const values = [
    ...result.potential,
    ...result.gradient,
    ...result.residual,
    result.residualSquared
  ];
  for (const value of values) {
    expect(value).toBeNaN();
  }
}

const comparisonCases = [
  {
    name: 'gradient on two components and an isolate',
    mesh: DISCONNECTED_GRADIENT_MESH,
    field: DISCONNECTED_GRADIENT_FIELD
  },
  {name: 'circulation on unequal-area faces', mesh: CIRCULATION_MESH, field: CIRCULATION_FIELD},
  {
    name: 'circulation with an added gradient and ambient normal flow',
    mesh: CIRCULATION_MESH,
    field: MIXED_FIELD
  }
];

it.each(comparisonCases)(
  'matches a dense constrained solve for $name',
  ({mesh, field}) =>
    withFixture(async (_device, fixture) => {
      const output = createHodgeOutput(
        fixture.output,
        mesh.positions.length,
        mesh.triangles.length
      );
      const toleranceSquared = 1e-10;
      fixture.graph.add(
        new GPUMeshHelmholtzHodge({
          ...createMeshInputs(fixture, mesh),
          faceVectors: fixture.input('face-vectors', 'float32x3', new Float32Array(field.flat())),
          output,
          maximumIterations: 16,
          toleranceSquared
        })
      );
      const compiled = fixture.graph.compile();
      try {
        const result = await fixture.submitTwice(compiled, () => readProjection(fixture, output));
        const reference = computeMeshHodgeReference(mesh, field);
        expect(result.status).toEqual([0, 1, 1, 0]);
        expectNear(result.potential, reference.potential, 2e-5);
        expectNear(result.gradient, reference.gradient.flat(), 2e-5);
        expectNear(result.residual, reference.residual.flat(), 2e-5);
        expectNear([result.residualSquared], [reference.residualSquared], toleranceSquared);
        expectNear(
          result.gradient.map((value, index) => value + result.residual[index]),
          field.flat(),
          2e-6
        );
      } finally {
        compiled.destroy();
      }
    }),
  60_000
);

it(
  'publishes the one-round iterate and measures weak residual at the pinned vertex too',
  () =>
    withFixture(async (_device, fixture) => {
      const mesh = LIMITED_MESH;
      const output = createHodgeOutput(
        fixture.output,
        mesh.positions.length,
        mesh.triangles.length
      );
      fixture.graph.add(
        new GPUMeshHelmholtzHodge({
          ...createMeshInputs(fixture, mesh),
          faceVectors: fixture.input(
            'face-vectors',
            'float32x3',
            new Float32Array(LIMITED_FIELD.flat())
          ),
          output,
          maximumIterations: 1
        })
      );
      const compiled = fixture.graph.compile();
      try {
        const result = await fixture.submitTwice(compiled, () => readProjection(fixture, output));
        // Free rows have A = [[1, -1/2], [-1/2, 1/2]], b = [1/2, -3/2].
        // Jacobi gives p = [1/2, -3] and alpha = (19/4)/(25/4).
        expect(result.status).toEqual([0, 0, 0, 1]);
        expectNear(result.potential, [0, 0.38, -2.28], 2e-6);
        expectNear(result.gradient, [-0.38, -2.66, 0], 2e-6);
        expectNear(result.residual, [2.38, -0.34, 0], 2e-6);
        const residual = measureMeshHodgeResidual(mesh, [[2.38, -0.34, 0]]);
        expectNear(residual.adjoint, [1.19, -1.02, -0.17], 1e-12);
        expectNear([result.residualSquared], [2.4854], 5e-6);
      } finally {
        compiled.destroy();
      }
    }),
  60_000
);

it(
  'refreshes gauges and status across topology changes, invalid mesh, invalid flow and oversized loads',
  () =>
    withFixture(async (device, fixture) => {
      const positions = fixture.input(
        'positions',
        'float32x3',
        new Float32Array([...LIMITED_MESH.positions.flat(), 4, 0, 0, 5, 0, 0, 4, 1, 0])
      );
      const output = createHodgeOutput(fixture.output, 6, 2);
      const faceBuffer = createOutputBuffer(device, 6);
      const triangleBuffer = createOutputBuffer(device, 6);
      try {
        const faceVectors = importGraphBuffer(
          fixture.graph,
          'mutable-face',
          faceBuffer,
          'float32x3',
          2
        );
        const triangles = importGraphBuffer(
          fixture.graph,
          'mutable-triangle',
          triangleBuffer,
          'uint32x3',
          2
        );
        fixture.graph.add(
          new GPUMeshHelmholtzHodge({
            positions,
            triangles,
            faceVectors,
            output,
            maximumIterations: 8,
            toleranceSquared: 1e-10
          })
        );
        const compiled = fixture.graph.compile();
        try {
          const originalTriangles = [0, 1, 2, 3, 4, 5];
          const originalField = [2, -3, 0, 0, 0, 0];
          const bridgedTriangles = [0, 1, 2, 2, 3, 5];
          const bridgedField = [1, 0, 0, 1, 0, 0];
          for (const [corners, vectors, code, potential] of [
            [originalTriangles, originalField, MESH_HODGE_CODE.SUCCESS, [0, -2, -5, 0, 0, 0]],
            [[0, 1, 8, 3, 4, 5], originalField, MESH_HODGE_CODE.INCOMPLETE_MESH, undefined],
            [
              originalTriangles,
              [2, -3, NaN, 0, 0, 0],
              MESH_HODGE_CODE.NONFINITE_RIGHT_HAND_SIDE,
              undefined
            ],
            [originalTriangles, [1e25, 0, 0, 0, 0, 0], MESH_HODGE_CODE.SOLVER_BREAKDOWN, undefined],
            // The second component's free-row load is 2^62. It exceeds the declared
            // 2^63/sqrt(6) bound, but would solve exactly in one PCG round without the guard.
            [
              originalTriangles,
              [0, 0, 0, 2 ** 63, 0, 0],
              MESH_HODGE_CODE.SOLVER_BREAKDOWN,
              undefined
            ],
            // Vertex 3 was a component root. It now lies at x=4 in the component rooted at
            // vertex 0, at x=1. Vertex 4 is isolated after the rewire and keeps zero potential.
            [bridgedTriangles, bridgedField, MESH_HODGE_CODE.SUCCESS, [0, -1, -1, 3, 0, 3]]
          ] as const) {
            triangleBuffer.write(new Uint32Array(corners));
            faceBuffer.write(new Float32Array(vectors));
            submitGraph(device, compiled);
            const result = await readProjection(fixture, output);
            if (potential) {
              expect(result.status).toEqual([0, 1, 1, 0]);
              expectNear(result.potential, potential, 2e-6);
              expectNear(result.gradient, vectors, 2e-6);
              expectNear(result.residual, [0, 0, 0, 0, 0, 0], 2e-6);
              expectNear([result.residualSquared], [0], 1e-10);
            } else {
              expect(result.status).toEqual([code, 0, 0, 0]);
              expectUnavailable(result);
            }
          }
        } finally {
          compiled.destroy();
        }
      } finally {
        triangleBuffer.destroy();
        faceBuffer.destroy();
      }
    }),
  60_000
);

it(
  'publishes the iteration-limit flag and NaNs when component labels are uncertified',
  () =>
    withFixture(async (_device, fixture) => {
      const {graph} = fixture;
      const output = createHodgeOutput(fixture.output, 3, 1);
      const contributor = new GPUMeshHelmholtzHodge({
        ...createMeshInputs(fixture, LIMITED_MESH),
        faceVectors: fixture.input(
          'face-vectors',
          'float32x3',
          new Float32Array(LIMITED_FIELD.flat())
        ),
        output,
        maximumIterations: 1
      });
      const nodes = contributor.getCommandNodes(graph);
      const inputClassification = nodes.find(node => node.id.endsWith('-input-code'));
      const fixedPoint = inputClassification?.resources
        ?.flatMap(resource =>
          'buffer' in resource && resource.buffer instanceof GraphDataView ? [resource.buffer] : []
        )
        .find(view => view.buffer.id.endsWith('-component-fixed-point'));
      if (!inputClassification || !fixedPoint) {
        throw new Error('Expected input classification to read the component fixed-point word');
      }
      for (const node of nodes) {
        if (node === inputClassification) {
          // Inject the solver's exhaustion word at the handoff to the production classifier.
          graph.add(
            createFillNode(graph, {
              id: 'simulate-exhausted-components',
              operation: 'test-component-limit',
              view: fixedPoint,
              type: 'u32',
              value: '0u'
            })
          );
        }
        graph.add(node);
      }
      const compiled = graph.compile();
      try {
        const result = await fixture.submitTwice(compiled, () => readProjection(fixture, output));
        expect(result.status).toEqual([MESH_HODGE_CODE.COMPONENT_LIMIT, 0, 0, 1]);
        expectUnavailable(result);
      } finally {
        compiled.destroy();
      }
    }),
  60_000
);

function getFiniteFloatWords(values: number[]) {
  expect(values.every(Number.isFinite)).toBe(true);
  return Array.from(new Uint32Array(Float32Array.from(values).buffer));
}

it(
  'keeps heat eligible and rejects Hodge when mesh assembly omits one face',
  () =>
    withFixture(async (_device, fixture) => {
      const mesh: TriangleMesh = {
        positions: LIMITED_MESH.positions,
        triangles: [...LIMITED_MESH.triangles, [0, 1, 8]]
      };
      const inputs = createMeshInputs(fixture, mesh);
      const projection = createHodgeOutput(fixture.output, 3, 2);
      fixture.graph.add(
        new GPUMeshHelmholtzHodge({
          ...inputs,
          faceVectors: fixture.input('face-vectors', 'float32x3', new Float32Array(6)),
          output: projection,
          maximumIterations: 1
        })
      );
      const meshOutput = createMeshOutputs(fixture.output, 3, 2, {heat: true});
      const heat = meshOutput.geodesic!;
      fixture.graph.add(
        new GPUMeshDifferentialOperators({
          ...inputs,
          geodesic: {
            parameters: fixture.input(
              'heat-parameters',
              'float32',
              getGPUMeshDifferentialParameterValues({sourceVertex: 1, timeStep: 1})
            ),
            maximumIterations: 8
          },
          output: meshOutput
        })
      );
      const compiled = fixture.graph.compile();
      try {
        const result = await fixture.submitTwice(compiled, async () => ({
          projection: await readProjection(fixture, projection),
          assemblyStatus: await fixture.readRows(Object.values(meshOutput.status)),
          heatStatus: await fixture.readRows(Object.values(heat.status)),
          heatDistance: await fixture.read(heat.distance),
          heatValidity: await fixture.read(heat.validity)
        }));
        expect(result.assemblyStatus).toEqual([0, 0, 1]);
        expect(result.projection.status).toEqual([MESH_HODGE_CODE.INCOMPLETE_MESH, 0, 0, 0]);
        expectUnavailable(result.projection);
        expect(result.heatValidity).toEqual([1, 1, 1]);
        expect(result.heatStatus).toEqual([0, 0, 1, 0, 1]);
        // At the right-angle source the heat direction has equal-magnitude x and y components.
        expectNear(result.heatDistance, [Math.SQRT1_2, 0, Math.SQRT1_2], 2e-6);
      } finally {
        compiled.destroy();
      }
    }),
  60_000
);

async function readLegacyMeshResults(withProjection: boolean) {
  return withFixture(async (_device, fixture) => {
    const mesh = CIRCULATION_MESH;
    const {positions, triangles} = createMeshInputs(fixture, mesh);
    if (withProjection) {
      fixture.graph.add(
        new GPUMeshHelmholtzHodge({
          positions,
          triangles,
          faceVectors: fixture.input(
            'face-vectors',
            'float32x3',
            new Float32Array(MIXED_FIELD.flat())
          ),
          output: createHodgeOutput(fixture.output, mesh.positions.length, mesh.triangles.length),
          maximumIterations: 8
        })
      );
    }
    const output = createMeshOutputs(fixture.output, mesh.positions.length, mesh.triangles.length, {
      heat: true
    });
    const heat = output.geodesic!;
    fixture.graph.add(
      new GPUMeshDifferentialOperators({
        positions,
        triangles,
        output,
        geodesic: {
          maximumIterations: 16,
          parameters: fixture.input(
            'heat-parameters',
            'float32',
            getGPUMeshDifferentialParameterValues({
              sourceVertex: 0,
              timeStep: 1
            })
          )
        }
      })
    );
    const compiled = fixture.graph.compile();
    try {
      return await fixture.submitTwice(compiled, async () => {
        const offsets = await fixture.read(output.laplacian.rowOffsets);
        const liveEntries = offsets[mesh.positions.length];
        return {
          offsets,
          columns: (await fixture.read(output.laplacian.columnIndices)).slice(0, liveEntries),
          stiffness: getFiniteFloatWords(
            (await fixture.read(output.laplacian.values)).slice(0, liveEntries)
          ),
          mass: getFiniteFloatWords(await fixture.read(output.mass)),
          distance: getFiniteFloatWords(await fixture.read(heat.distance)),
          validity: await fixture.read(heat.validity),
          status: await fixture.readRows([
            ...Object.values(output.status),
            ...Object.values(heat.status)
          ])
        };
      });
    } finally {
      compiled.destroy();
    }
  });
}

it('preserves live CSR words, mass and heat-distance words when the operators share a graph', async () => {
  const baseline = await readLegacyMeshResults(false);
  const composed = await readLegacyMeshResults(true);
  expect(baseline.validity).toEqual([1, 1, 1, 1, 1]);
  expect(composed).toEqual(baseline);
}, 60_000);
