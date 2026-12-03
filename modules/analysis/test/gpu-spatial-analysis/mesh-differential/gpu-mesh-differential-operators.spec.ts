// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUMeshDifferentialParameterValues,
  GPUMeshDifferentialOperators,
  MESH_DIFFERENTIAL_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/mesh-differential/index';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createPaddedQueryFixture} from '../linear-referencing/gpu-linear-referencing-chunks.test-utils';
import {createMeshOutputs} from './mesh-differential-fixture';
import {
  assembleMeshReference,
  computeHeatDistanceReference,
  computeMeshFieldReference,
  createPlanarGrid,
  createThinTriangle,
  createUnitSphereMesh,
  ASYMMETRIC_TRIANGLE,
  DISCONNECTED_PATCH,
  OBTUSE_PATCH,
  RIGHT_TRIANGLE,
  RIGHT_TRIANGLE_SQUARE,
  type TriangleMesh,
  type Triple
} from './mesh-differential-reference';

type MeshFixture = ReturnType<typeof createPaddedQueryFixture>;
type OwnResource = <Resource extends {destroy(): void}>(resource: Resource) => Resource;

async function withMeshFixture(run: (fixture: MeshFixture, own: OwnResource) => Promise<void>) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  let release = fixture.destroy;
  const own: OwnResource = resource => {
    const releaseEarlier = release;
    release = () => {
      try {
        resource.destroy();
      } finally {
        releaseEarlier();
      }
    };
    return resource;
  };
  try {
    await run(fixture, own);
  } finally {
    release();
  }
}

function inputMesh(fixture: MeshFixture, mesh: TriangleMesh) {
  return {
    positions: fixture.input('positions', 'float32x3', new Float32Array(mesh.positions.flat())),
    triangles: fixture.input('triangles', 'uint32x3', new Uint32Array(mesh.triangles.flat()))
  };
}

function expectFiniteWithin(actual: number, expected: number, tolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

it(
  'publishes canonical signed cotangents, mass and fields with invalid faces omitted',
  () =>
    withMeshFixture(async (fixture, own) => {
      const mesh: TriangleMesh = {
        positions: [...OBTUSE_PATCH.positions, [NaN, 3, 0], [1, 0, 0]],
        triangles: [...OBTUSE_PATCH.triangles, [0, 0, 2], [0, 10, 1], [0, 1, 4], [0, 1, 5]]
      };
      const values = mesh.positions.map(([first, second]) => 2 * first - 3 * second + 5);
      const vectors: Triple[] = [
        [1, 2, 7],
        [0, 0, 0],
        [8, 3, 0],
        [2, 5, 0],
        [0, 0, 0],
        [1, 2, 3]
      ];
      const output = createMeshOutputs(
        fixture.output,
        mesh.positions.length,
        mesh.triangles.length,
        {fields: true}
      );
      const {graph} = fixture;
      graph.add(
        new GPUMeshDifferentialOperators({
          ...inputMesh(fixture, mesh),
          vertexValues: fixture.input('vertex-values', 'float32', new Float32Array(values)),
          faceVectors: fixture.input('face-vectors', 'float32x3', new Float32Array(vectors.flat())),
          output
        })
      );
      const compiled = own(graph.compile());
      const result = await fixture.submitTwice(compiled, async () => ({
        offsets: await fixture.read(output.laplacian.rowOffsets),
        columns: await fixture.read(output.laplacian.columnIndices),
        stiffness: await fixture.read(output.laplacian.values),
        mass: await fixture.read(output.mass),
        gradient: await fixture.read(output.gradient!),
        divergence: await fixture.read(output.divergence!),
        status: await fixture.readRows(Object.values(output.status))
      }));
      expect(result.status).toEqual([0, 0, 4]);
      const reference = assembleMeshReference(mesh);
      const fields = computeMeshFieldReference(mesh, values, vectors);
      const expectedOffsets = [0];
      const expectedColumns: number[] = [];
      const expectedStiffness: number[] = [];
      for (const [vertex, columns] of reference.columns.entries()) {
        for (const column of [...columns].sort((first, second) => first - second)) {
          expectedColumns.push(column);
          expectedStiffness.push(reference.stiffness[vertex][column]);
        }
        expectedOffsets.push(expectedColumns.length);
      }
      expect(result.offsets).toEqual(expectedOffsets);
      expect(result.columns.slice(0, expectedColumns.length)).toEqual(expectedColumns);
      expectedStiffness.forEach((expected, slot) =>
        expectFiniteWithin(result.stiffness[slot], expected, 2e-6)
      );
      reference.mass.forEach((expected, vertex) =>
        expectFiniteWithin(result.mass[vertex], expected, 2e-6)
      );
      fields.gradients.flat().forEach((expected, word) => {
        if (Number.isNaN(expected)) expect(result.gradient[word]).toBeNaN();
        else expectFiniteWithin(result.gradient[word], expected, 2e-6);
      });
      fields.divergence.forEach((expected, vertex) => {
        if (Number.isNaN(expected)) expect(result.divergence[vertex]).toBeNaN();
        else expectFiniteWithin(result.divergence[vertex], expected, 3e-6);
      });
      expect(result.stiffness[1]).toBeGreaterThan(0); // The obtuse-angle contribution must retain its sign.
    }),
  60_000
);

const analyticCases = [
  {
    name: 'planar grid',
    createMesh: createPlanarGrid,
    source: 24,
    timeStep: 1.25,
    analytic: ([first, second]: Triple) => Math.hypot(first, second),
    meanTolerance: 0.3,
    maximumTolerance: 0.65
  },
  {
    name: 'unit sphere',
    createMesh: createUnitSphereMesh,
    source: 0,
    timeStep: 0.22,
    analytic: (position: Triple) => Math.acos(position[2]),
    meanTolerance: 0.16,
    maximumTolerance: 0.36
  }
];

it.each(analyticCases)(
  'matches dense heat solves and analytic distance on a $name',
  scene =>
    withMeshFixture(async (fixture, own) => {
      const mesh = scene.createMesh();
      const output = createMeshOutputs(
        fixture.output,
        mesh.positions.length,
        mesh.triangles.length,
        {heat: true}
      );
      const geodesic = output.geodesic!;
      const {graph} = fixture;
      graph.add(
        new GPUMeshDifferentialOperators({
          ...inputMesh(fixture, mesh),
          geodesic: {
            parameters: fixture.input(
              'parameters',
              'float32',
              getGPUMeshDifferentialParameterValues({
                sourceVertex: scene.source,
                timeStep: scene.timeStep
              })
            ),
            maximumIterations: 64,
            toleranceSquared: 1e-14
          },
          output
        })
      );
      const compiled = own(graph.compile());
      const result = await fixture.submitTwice(compiled, async () => ({
        distance: await fixture.read(geodesic.distance),
        validity: await fixture.read(geodesic.validity),
        status: await fixture.readRows(Object.values(geodesic.status)),
        meshStatus: await fixture.readRows(Object.values(output.status))
      }));
      expect(result.meshStatus).toEqual([0, 1, 0]);
      expect(result.status).toEqual([0, 1, 1, 0, 1]);
      expect(result.validity).toEqual(Array(mesh.positions.length).fill(1));
      expect(result.distance[scene.source]).toBe(0);
      const reference = computeHeatDistanceReference(mesh, scene.source, scene.timeStep);
      reference.forEach((expected, vertex) =>
        expectFiniteWithin(result.distance[vertex], expected, 0.006)
      );
      const errors = mesh.positions.map((position, vertex) =>
        Math.abs(result.distance[vertex] - scene.analytic(position))
      );
      expect(errors.reduce((sum, error) => sum + error, 0) / errors.length).toBeLessThan(
        scene.meanTolerance
      );
      expect(Math.max(...errors)).toBeLessThan(scene.maximumTolerance);
      if (scene.name === 'unit sphere') expect(result.distance[1]).toBeGreaterThan(2.75);
    }),
  90_000
);

it.each([1, 8])(
  'refreshes disconnected validity and solver status on replay with budget %i',
  maximumIterations =>
    withMeshFixture(async (fixture, own) => {
      const mesh = DISCONNECTED_PATCH;
      const {run} = prepareHeatFixture(fixture, own, mesh, maximumIterations);
      const limited = maximumIterations === 1;
      for (const [source, timeStep, expectedCode] of [
        [0, 1, 0],
        [3, 0.5, 0],
        [6, 1, 2],
        [0, 0, 1],
        [0, 1, 0]
      ]) {
        const {distance, validity, status} = await run(source, timeStep);
        expect(status).toEqual(
          expectedCode !== 0
            ? [expectedCode, 0, 0, 0, 0]
            : limited
              ? [0, 0, 0, 1, 1]
              : [0, 1, 1, 0, 1]
        );
        const reference =
          expectedCode === 0
            ? computeHeatDistanceReference(mesh, source, timeStep)
            : Array<number>(mesh.positions.length).fill(NaN);
        reference.forEach((expected, vertex) => {
          if (Number.isNaN(expected)) {
            expect(validity[vertex]).toBe(0);
            expect(distance[vertex]).toBeNaN();
          } else {
            expect(validity[vertex]).toBe(1);
            expectFiniteWithin(distance[vertex], expected, 2e-5);
          }
        });
      }
    }),
  60_000
);

it(
  'refuses a fan beyond the bounded incidence count without producing an invalid CSR offset',
  () =>
    withMeshFixture(async (fixture, own) => {
      const faceCount = 129;
      const mesh: TriangleMesh = {
        positions: [
          [0, 0, 0],
          ...Array.from({length: faceCount}, (_, corner): Triple => {
            const angle = (corner * 2 * Math.PI) / faceCount;
            return [Math.cos(angle), Math.sin(angle), 0];
          })
        ],
        triangles: Array.from(
          {length: faceCount},
          (_, corner): Triple => [0, 1 + corner, 1 + ((corner + 1) % faceCount)]
        )
      };
      const output = createMeshOutputs(
        fixture.output,
        mesh.positions.length,
        mesh.triangles.length
      );
      const {graph} = fixture;
      graph.add(new GPUMeshDifferentialOperators({...inputMesh(fixture, mesh), output}));
      const compiled = own(graph.compile());
      submitGraph(graph.device, compiled, undefined);
      expect(await fixture.readRows(Object.values(output.status))).toEqual([1, 0, 0]);
      const offsets = await fixture.read(output.laplacian.rowOffsets);
      expect(offsets[0]).toBe(0);
      expect(offsets[1]).toBe(130); // The center has one distinct slot per rim vertex plus its diagonal.
      expect(offsets[mesh.positions.length]).toBe(646); // 129 × 4 rim entries plus the center's 130.
    }),
  60_000
);

function prepareHeatFixture(
  fixture: MeshFixture,
  own: OwnResource,
  mesh: TriangleMesh,
  maximumIterations?: number,
  toleranceSquared?: number
) {
  const {graph} = fixture;
  const output = createMeshOutputs(fixture.output, mesh.positions.length, mesh.triangles.length, {
    heat: true
  });
  const geodesic = output.geodesic!;
  const parameters = own(
    new GPUParameterBuffer(graph.device, {
      id: 'mesh-parameters',
      format: 'float32',
      length: MESH_DIFFERENTIAL_PARAMETER_LENGTH,
      values: getGPUMeshDifferentialParameterValues({sourceVertex: 0, timeStep: 1})
    })
  );
  graph.add(
    new GPUMeshDifferentialOperators({
      ...inputMesh(fixture, mesh),
      geodesic: {parameters: parameters.importToGraph(graph), maximumIterations, toleranceSquared},
      output
    })
  );
  const compiled = own(graph.compile());
  return {
    output,
    async run(sourceVertex: number, timeStep: number) {
      parameters.write(new Float32Array([sourceVertex, timeStep]));
      submitGraph(graph.device, compiled, undefined);
      const [distance, validity, status] = await Promise.all([
        fixture.read(geodesic.distance),
        fixture.read(geodesic.validity),
        fixture.readRows(Object.values(geodesic.status))
      ]);
      return {distance, validity, status};
    }
  };
}

it(
  'clears completeness when a tiny heat step leaves a face without a direction',
  () =>
    withMeshFixture(async (fixture, own) => {
      const {run} = prepareHeatFixture(fixture, own, RIGHT_TRIANGLE_SQUARE);
      for (const timeStep of [1e-8, 1, 1e-8]) {
        const {distance, validity, status} = await run(0, timeStep);
        const reference = computeHeatDistanceReference(RIGHT_TRIANGLE_SQUARE, 0, timeStep);
        expectFiniteWithin(reference[3], Math.SQRT2, 1e-12);
        expect(validity).toEqual([1, 1, 1, 1]);
        if (timeStep < 1) {
          expect(status.slice(0, 3)).toEqual([8, 0, 0]);
          expect(status[4]).toBe(1);
          expectFiniteWithin(distance[3], Math.SQRT1_2, 1e-5);
        } else {
          expect(status).toEqual([0, 1, 1, 0, 1]);
          reference.forEach((value, vertex) => expectFiniteWithin(distance[vertex], value, 1e-5));
        }
      }
    }),
  60_000
);

it(
  'applies the compile-time PCG tolerance while still requiring heat directions',
  () =>
    withMeshFixture(async (fixture, own) => {
      const {run} = prepareHeatFixture(fixture, own, RIGHT_TRIANGLE, 8, 4);
      // The initial heat residual squared is one, so this construction threshold permits zero steps.
      const {distance, status} = await run(0, 1);
      expect(distance).toEqual([0, 0, 0]);
      expect(status).toEqual([8, 0, 0, 0, 1]);
    }),
  60_000
);

it(
  'shifts the whole Poisson field and responds to a changed time step with the source fixed',
  () =>
    withMeshFixture(async (fixture, own) => {
      const {run} = prepareHeatFixture(fixture, own, ASYMMETRIC_TRIANGLE, 8);
      for (const timeStep of [1 / 6, 1, 1 / 6]) {
        const {distance, validity, status} = await run(0, timeStep);
        const undershoot = timeStep === 1;
        expect(status).toEqual(undershoot ? [9, 0, 1, 0, 1] : [0, 1, 1, 0, 1]);
        expect(validity).toEqual([1, 1, 1]);
        const reference = computeHeatDistanceReference(ASYMMETRIC_TRIANGLE, 0, timeStep);
        reference.forEach((value, vertex) => expectFiniteWithin(distance[vertex], value, 2e-5));
        if (undershoot) {
          expect(distance[1]).toBe(0);
          // Recover the original source-grounded values from differences after the shift.
          expectFiniteWithin(distance[1] - distance[0], -1 / Math.sqrt(10), 2e-5);
          expectFiniteWithin(distance[2] - distance[0], 5 / Math.sqrt(10), 2e-5);
        } else {
          expect(distance[0]).toBe(0);
          expectFiniteWithin(distance[1], 1 / Math.sqrt(50), 2e-5);
          expectFiniteWithin(distance[2], 5 / Math.sqrt(50), 2e-5);
        }
      }
    }),
  60_000
);

it(
  'publishes a one-step iterate that differs from the converged off-center-source solution',
  () =>
    withMeshFixture(async (fixture, own) => {
      const {run} = prepareHeatFixture(fixture, own, RIGHT_TRIANGLE, 1);
      const {distance, status, validity} = await run(1, 1);
      expect(status).toEqual([0, 0, 0, 1, 1]);
      expect(validity).toEqual([1, 1, 1]);
      [0.5, 0, 0].forEach((value, vertex) => expectFiniteWithin(distance[vertex], value, 1e-6));
      const converged = computeHeatDistanceReference(RIGHT_TRIANGLE, 1, 1);
      expect(converged[2] - distance[2]).toBeGreaterThan(1);
    }),
  60_000
);

it(
  'rejects a stored float32 stiffness whose source-grounded block became singular',
  () =>
    withMeshFixture(async (fixture, own) => {
      const mesh = createThinTriangle(2 ** -13);
      const {run, output} = prepareHeatFixture(fixture, own, mesh, 2);
      const {distance, status, validity} = await run(1, 1);
      expect(await fixture.readRows(Object.values(output.status))).toEqual([2, 0, 0]);
      expect(await fixture.read(output.laplacian.rowOffsets)).toEqual([0, 3, 6, 9]);
      expect((await fixture.read(output.laplacian.columnIndices)).slice(0, 9)).toEqual([
        0, 1, 2, 0, 1, 2, 0, 1, 2
      ]);
      const [firstDiagonal, firstToGround, firstToLast, , , , lastToFirst, , lastDiagonal] =
        await fixture.read(output.laplacian.values);
      expect([firstDiagonal, firstToGround, firstToLast, lastToFirst, lastDiagonal]).toEqual([
        4096,
        -(2 ** -14),
        -4096,
        -4096,
        4096
      ]);
      expect(firstDiagonal * lastDiagonal - firstToLast * lastToFirst).toBe(0);
      expect(firstDiagonal + firstToGround + firstToLast).toBe(-(2 ** -14));
      expect(status).toEqual([3, 0, 0, 0, 0]);
      expect(validity).toEqual([0, 0, 0]);
      expect(distance.every(Number.isNaN)).toBe(true);
    }),
  60_000
);

it(
  'omits faces below the geometric cutoff and retains faces above it for geometry and mass',
  () =>
    withMeshFixture(async (fixture, own) => {
      const below = createThinTriangle(2 ** -21);
      const above = createThinTriangle(2 ** -19);
      const mesh: TriangleMesh = {
        positions: [...below.positions, ...above.positions],
        triangles: [
          [0, 1, 2],
          [3, 4, 5]
        ]
      };
      const output = createMeshOutputs(fixture.output, 6, 2);
      const {graph} = fixture;
      graph.add(new GPUMeshDifferentialOperators({...inputMesh(fixture, mesh), output}));
      submitGraph(graph.device, own(graph.compile()), undefined);
      expect(await fixture.readRows(Object.values(output.status))).toEqual([2, 0, 1]);
      expect(await fixture.read(output.laplacian.rowOffsets)).toEqual([0, 1, 2, 3, 6, 9, 12]);
      const mass = await fixture.read(output.mass);
      expect(mass.slice(0, 3)).toEqual([0, 0, 0]);
      mass.slice(3).forEach(value => expectFiniteWithin(value, 2 ** -20 / 3, 1e-12));
    }),
  60_000
);

it(
  'writes mass and CSR row offsets at disjoint offsets of the same caller buffer',
  () =>
    withMeshFixture(async (fixture, own) => {
      const {graph} = fixture;
      const output = createMeshOutputs(fixture.output, 3, 1);
      const shared = fixture.output('mass-and-offsets', 'uint32', 7);
      const mass = graph.createDataView(shared.buffer, {
        format: 'float32',
        length: 3,
        byteOffset: shared.byteOffset
      });
      const rowOffsets = graph.createDataView(shared.buffer, {
        format: 'uint32',
        length: 4,
        byteOffset: shared.byteOffset + 12
      });
      graph.add(
        new GPUMeshDifferentialOperators({
          ...inputMesh(fixture, RIGHT_TRIANGLE),
          output: {...output, mass, laplacian: {...output.laplacian, rowOffsets}}
        })
      );
      const compiled = own(graph.compile());
      const words = await fixture.submitTwice(compiled, () => fixture.read(shared));
      const masses = new Float32Array(Uint32Array.from(words.slice(0, 3)).buffer);
      masses.forEach(value => expectFiniteWithin(value, 1 / 6, 1e-7));
      expect(words.slice(3)).toEqual([0, 3, 6, 9]);
    }),
  60_000
);

it(
  'marks a gradient missing when its required float32 field difference overflows',
  () =>
    withMeshFixture(async (fixture, own) => {
      const mesh: TriangleMesh = {
        positions: [
          [0, 0, 0],
          [2, 0, 0],
          [0, 2, 0]
        ],
        triangles: RIGHT_TRIANGLE.triangles
      };
      const output = createMeshOutputs(fixture.output, 3, 1);
      const gradient = fixture.output('gradient', 'float32x3', 1);
      const {graph} = fixture;
      graph.add(
        new GPUMeshDifferentialOperators({
          ...inputMesh(fixture, mesh),
          vertexValues: fixture.input(
            'vertex-values',
            'float32',
            new Float32Array([-2e38, 2e38, -2e38])
          ),
          output: {...output, gradient}
        })
      );
      submitGraph(graph.device, own(graph.compile()), undefined);
      expect(await fixture.readRows(Object.values(output.status))).toEqual([0, 1, 0]);
      expect((await fixture.read(gradient)).every(Number.isNaN)).toBe(true);
    }),
  60_000
);

it('releases registered resources even when mesh setup throws', async () => {
  const released: string[] = [];
  await expect(
    withMeshFixture(async (fixture, own) => {
      fixture.output('setup-failure-output', 'uint32', 1);
      own({
        destroy: () => {
          released.push('parameter');
        }
      });
      own({
        destroy: () => {
          released.push('compiled-graph');
        }
      });
      throw new Error('mesh setup failed');
    })
  ).rejects.toThrow('mesh setup failed');
  expect(released).toEqual(['compiled-graph', 'parameter']);
});
