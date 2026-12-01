// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatToMesh,
  GPUSplatToVoxelGrid,
  GPUSplatTSDFFusion,
  getGPUSplatToMeshParameterValues,
  getGPUSplatToVoxelGridParameterValues,
  getGPUSplatTSDFFusionParameterValues,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  CLASSIC_MARCHING_CUBES_CASES,
  CLASSIC_MESH_SPHERE_TRIANGLE_COUNT
} from './fixtures/gpu-splat-to-mesh-classic-table';
import {makeMeshOutput} from './gpu-splat-to-mesh-fixture';

it.each([
  {position: [0.5, 1, 1], scale: 2, opacity: 1, certificateOnly: true},
  {position: [0.5, 0.5, 0.5], scale: 4, opacity: 0.9, certificateOnly: false}
])('separates voxel reach loss from triangle capacity for scale $scale', async ({
  position,
  scale,
  opacity,
  certificateOnly
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [3, 2, 2]} as const;
  for (const maximumReachCells of [1, 2]) {
    const fixture = makeSpatialFixture(device);
    try {
      const scales = fixture.view('float32x3', new Float32Array(3).fill(scale));
      const rotationWords = fixture.view('float32', new Float32Array([1, 0, 0, 0]));
      const density = fixture.view('float32', new Float32Array(12).fill(NaN));
      const statusWord = () => fixture.view('uint32', new Uint32Array([0xffffffff]));
      const voxelCandidateOverflow = statusWord();
      const complete = certificateOnly ? statusWord() : undefined;
      const voxelOutput = {
        density: density.view,
        status: {
          invalidCount: statusWord().view,
          candidateOverflow: voxelCandidateOverflow.view,
          approximation: statusWord().view,
          unresolvedCount: statusWord().view,
          complete: complete?.view
        }
      };
      fixture.graph.add(
        new GPUSplatToVoxelGrid({
          grid,
          scene: {
            positions: fixture.view('float32x3', Float32Array.from(position)).view,
            scales: scales.view,
            rotations: fixture.graph.createDataView(rotationWords.view.buffer, {
              format: 'float32x4',
              length: 1
            }),
            opacities: fixture.view('float32', new Float32Array([opacity])).view
          },
          maximumReachCells,
          supportSigma: 3,
          output: voxelOutput
        })
      );

      const mesh = makeMeshOutput(fixture, 2, false, true);
      const candidateOverflow = statusWord();
      const approximation = statusWord();
      const unresolvedCount = statusWord();
      const meshComplete = statusWord();
      fixture.graph.add(
        new GPUSplatToMesh({
          grid,
          field: voxelOutput.density,
          fieldStatus: complete ? {complete: complete.view} : voxelOutput.status,
          isovalue: 0.5,
          output: {
            ...mesh.output,
            status: {
              ...mesh.output.status,
              candidateOverflow: candidateOverflow.view,
              approximation: approximation.view,
              unresolvedCount: unresolvedCount.view,
              complete: meshComplete.view
            }
          }
        })
      );

      await fixture.run();
      const clipped = maximumReachCells === 1;
      const diagnostic = `scale ${scale}, reach ${maximumReachCells}`;
      const samples = await readFloats(density.buffer);
      // Complete analytic minima are exp(-4.5 / 8) and 0.9 * exp(-6 / 32), both above 0.5.
      for (const [index, sample] of samples.entries()) {
        if (clipped && index % 3 === 2) {
          expect(sample, `${diagnostic}, omitted sample ${index}`).toBe(0);
        } else {
          expect(sample, `${diagnostic}, retained sample ${index}`).toBeGreaterThan(0.5);
        }
      }
      expect(await readIntegers(voxelCandidateOverflow.buffer), diagnostic).toEqual([
        Number(clipped)
      ]);
      if (complete) {
        expect(await readIntegers(complete.buffer), diagnostic).toEqual([Number(!clipped)]);
      }
      expect(await mesh.readStatus(), diagnostic).toEqual({
        count: clipped ? 2 : 0,
        requiredCount: clipped ? 2 : 0,
        overflow: 0
      });
      expect(await readIntegers(candidateOverflow.buffer), diagnostic).toEqual([
        Number(clipped && !certificateOnly)
      ]);
      expect(await readIntegers(approximation.buffer), diagnostic).toEqual([
        Number(clipped && !certificateOnly)
      ]);
      expect(await readIntegers(unresolvedCount.buffer), diagnostic).toEqual([
        Number(clipped && !certificateOnly)
      ]);
      expect(await readIntegers(meshComplete.buffer), diagnostic).toEqual([Number(!clipped)]);
      if (clipped) {
        expect(await readIntegers(mesh.extractionCellIndices!.buffer)).toEqual([1, 1]);
        // At the smaller scale, three sigma fits inside reach one. Replay must clear both stages.
        scales.buffer.write(new Float32Array(3).fill(0.25));
        await fixture.run();
        expect(await readIntegers(voxelCandidateOverflow.buffer), 'replayed voxel loss').toEqual([
          0
        ]);
        expect(await readIntegers(candidateOverflow.buffer), 'replayed mesh loss').toEqual([0]);
        expect(await readIntegers(approximation.buffer), 'replayed approximation').toEqual([0]);
        expect(await readIntegers(unresolvedCount.buffer), 'replayed unresolved rows').toEqual([0]);
        expect(await readIntegers(meshComplete.buffer), 'replayed mesh certificate').toEqual([1]);
      }
    } finally {
      fixture.destroy();
    }
  }
});

it.each([
  'overflow',
  'candidateOverflow',
  'approximation',
  'unresolvedCount',
  'complete'
] as const)('rewrites field loss from %s for a grid with no extraction cells', async fieldStatusName => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 2, 2]} as const;
    const field = fixture.view('float32', new Float32Array([-1, 1, 1, 1]));
    const fieldStatus = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
    const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
    const approximation = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
    const unresolvedCount = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
    const complete = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
    const mesh = makeMeshOutput(fixture, 0);
    fixture.graph.add(
      new GPUSplatToMesh({
        grid,
        field: field.view,
        fieldStatus: {[fieldStatusName]: fieldStatus.view},
        output: {
          ...mesh.output,
          status: {
            ...mesh.output.status,
            candidateOverflow: candidateOverflow.view,
            approximation: approximation.view,
            unresolvedCount: unresolvedCount.view,
            complete: complete.view
          }
        }
      })
    );
    for (const loss of [1, 0, 1]) {
      fieldStatus.buffer.write(
        Uint32Array.of(fieldStatusName === 'complete' ? 1 - loss : loss * 7),
        4
      );
      await fixture.run();
      expect(await mesh.readStatus()).toEqual({count: 0, requiredCount: 0, overflow: 0});
      expect(await readIntegers(candidateOverflow.buffer, 4)).toEqual([
        fieldStatusName === 'overflow' || fieldStatusName === 'candidateOverflow' ? loss : 0
      ]);
      expect(await readIntegers(approximation.buffer, 4)).toEqual([
        fieldStatusName === 'approximation' ? loss : 0
      ]);
      expect(await readIntegers(unresolvedCount.buffer, 4)).toEqual([
        fieldStatusName === 'unresolvedCount' ? loss * 7 : 0
      ]);
      expect(await readIntegers(complete.buffer, 4)).toEqual([
        fieldStatusName === 'approximation' ? 1 : 1 - loss
      ]);
    }
  } finally {
    fixture.destroy();
  }
});

type Point = readonly [number, number, number];

const CUBE_CORNERS: readonly Point[] = [
  [0, 0, 0],
  [1, 0, 0],
  [1, 1, 0],
  [0, 1, 0],
  [0, 0, 1],
  [1, 0, 1],
  [1, 1, 1],
  [0, 1, 1]
];
const CUBE_EDGES = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 0],
  [4, 5],
  [5, 6],
  [6, 7],
  [7, 4],
  [0, 4],
  [1, 5],
  [2, 6],
  [3, 7]
] as const;

function sampleField(grid: GPUSplatVoxelGrid, evaluate: (point: Point) => number): Float32Array {
  const [columns, rows, layers] = grid.dimensions;
  return Float32Array.from({length: columns * rows * layers}, (_, index) => {
    const coordinate = [
      index % columns,
      Math.floor(index / columns) % rows,
      Math.floor(index / (columns * rows))
    ];
    return evaluate([
      grid.origin[0] + (coordinate[0] + 0.5) * grid.cellSize,
      grid.origin[1] + (coordinate[1] + 0.5) * grid.cellSize,
      grid.origin[2] + (coordinate[2] + 0.5) * grid.cellSize
    ]);
  });
}

function readPoint(values: readonly number[], word: number): Point {
  return [values[word], values[word + 1], values[word + 2]];
}

function subtract(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function cross(first: Point, second: Point): Point {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function expectNear(measured: number, expected: number, tolerance: number, label: string): void {
  const error = Math.abs(measured - expected);
  expect(
    Number.isFinite(measured) && error <= tolerance,
    `${label}: measured ${measured}, expected ${expected}, error ${error}, tolerance ${tolerance}`
  ).toBe(true);
}

it('meshes the real TSDF plane and drops it when reset replay leaves two corners unobserved', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
    const distances = fixture.view('float32', new Float32Array(8).fill(NaN));
    const weights = fixture.view('float32', new Float32Array(8).fill(NaN));
    const validity = fixture.view('uint32', new Uint32Array([1, 1, 1, 1]));
    const statusWord = () => fixture.view('uint32', new Uint32Array([0xffffffff]));
    const settings = {truncation: 1, maximumWeight: 4};
    const packedSettings = getGPUSplatTSDFFusionParameterValues(settings, grid);
    const parameters = fixture.view('float32', packedSettings);
    const volume = {
      distances: distances.view,
      weights: weights.view,
      status: {
        count: statusWord().view,
        nonfiniteDepthCount: statusWord().view,
        candidateOverflow: statusWord().view,
        invalidParameters: statusWord().view,
        complete: statusWord().view
      }
    };
    fixture.graph.add(
      new GPUSplatTSDFFusion({
        grid,
        width: 2,
        height: 2,
        depthKind: 'z',
        depth: fixture.view('float32', new Float32Array([1, 1, 1, 1])).view,
        validity: validity.view,
        camera: {
          kind: 'orthographic',
          viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          pixelSize: [1, 1],
          principalPoint: [0, 0],
          near: 0,
          far: 4
        },
        ...settings,
        parameters: parameters.view,
        reset: true,
        output: volume
      })
    );
    const mesh = makeMeshOutput(fixture, 2, true);
    const meshLoss = statusWord();
    const meshComplete = statusWord();
    fixture.graph.add(
      new GPUSplatToMesh({
        grid,
        field: volume.distances,
        weights: volume.weights,
        fieldStatus: {
          candidateOverflow: volume.status.candidateOverflow,
          complete: volume.status.complete
        },
        isovalue: 0,
        orientation: 'increasing',
        output: {
          ...mesh.output,
          status: {
            ...mesh.output.status,
            candidateOverflow: meshLoss.view,
            complete: meshComplete.view
          }
        }
      })
    );

    await fixture.run();
    // Unit voxels have z centres 0.5 and 1.5. Fusion stores depth minus centre z.
    expect(await readFloats(distances.buffer)).toEqual([
      0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5
    ]);
    expect(await readFloats(weights.buffer)).toEqual(Array(8).fill(1));
    expect(await mesh.readStatus()).toEqual({count: 2, requiredCount: 2, overflow: 0});
    expect(await readIntegers(meshLoss.buffer)).toEqual([0]);
    expect(await readIntegers(meshComplete.buffer)).toEqual([1]);
    const positions = await readFloats(mesh.positions.buffer);
    const normals = await readFloats(mesh.normalRows!.buffer);
    const corners = new Set<string>();
    for (let triangle = 0; triangle < 2; triangle++) {
      const firstWord = triangle * 9;
      const first = readPoint(positions, firstWord);
      const second = readPoint(positions, firstWord + 3);
      const third = readPoint(positions, firstWord + 6);
      expect(cross(subtract(second, first), subtract(third, first))[2]).toBe(-1);
      for (const [vertex, [x, y, z]] of [first, second, third].entries()) {
        expect(z).toBe(1);
        corners.add(`${x},${y}`);
        const [normalX, normalY, normalZ] = readPoint(normals, firstWord + vertex * 3);
        expect([Math.abs(normalX), Math.abs(normalY)]).toEqual([0, 0]);
        expectNear(
          normalZ,
          -1,
          1e-6,
          `fused plane triangle ${triangle}, vertex ${vertex} normal z`
        );
      }
    }
    expect(corners).toEqual(new Set(['0.5,0.5', '1.5,0.5', '0.5,1.5', '1.5,1.5']));

    parameters.buffer.write(Float32Array.of(0));
    await fixture.run();
    expect(await readFloats(mesh.positions.buffer)).toEqual(positions);
    expect(await mesh.readStatus()).toEqual({count: 2, requiredCount: 2, overflow: 0});
    expect(await readIntegers(meshLoss.buffer)).toEqual([0]);
    expect(await readIntegers(meshComplete.buffer)).toEqual([0]);

    parameters.buffer.write(packedSettings);
    validity.buffer.write(new Uint32Array([0, 1, 1, 1]));
    await fixture.run();
    expect(await readFloats(weights.buffer)).toEqual([0, 1, 1, 1, 0, 1, 1, 1]);
    expect(await mesh.readStatus()).toEqual({count: 0, requiredCount: 0, overflow: 0});
    expect(await readIntegers(meshLoss.buffer)).toEqual([0]);
    expect(await readIntegers(meshComplete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('forwards incomplete voxel settings through the mesh certificate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
    const packedSettings = getGPUSplatToVoxelGridParameterValues({}, grid);
    const parameters = fixture.view('float32', packedSettings);
    const density = fixture.view('float32', new Float32Array(8).fill(NaN));
    const rotationWords = fixture.view('float32', new Float32Array([1, 0, 0, 0]));
    const statusWord = () => fixture.view('uint32', new Uint32Array([0xffffffff]));
    const voxelLoss = statusWord();
    const approximation = statusWord();
    const unresolvedCount = statusWord();
    const voxelComplete = statusWord();
    const voxelOutput = {
      density: density.view,
      status: {
        invalidCount: statusWord().view,
        candidateOverflow: voxelLoss.view,
        approximation: approximation.view,
        unresolvedCount: unresolvedCount.view,
        complete: voxelComplete.view
      }
    };
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        grid,
        parameters: parameters.view,
        scene: {
          positions: fixture.view('float32x3', new Float32Array([0.5, 0.5, 0.5])).view,
          scales: fixture.view('float32x3', new Float32Array([0.25, 0.25, 0.25])).view,
          rotations: fixture.graph.createDataView(rotationWords.view.buffer, {
            format: 'float32x4',
            length: 1
          }),
          opacities: fixture.view('float32', new Float32Array([1])).view
        },
        output: voxelOutput
      })
    );
    const mesh = makeMeshOutput(fixture, 2);
    const meshLoss = statusWord();
    const meshComplete = statusWord();
    fixture.graph.add(
      new GPUSplatToMesh({
        grid,
        field: voxelOutput.density,
        fieldStatus: {complete: voxelComplete.view},
        isovalue: 0.5,
        output: {
          ...mesh.output,
          status: {
            ...mesh.output.status,
            candidateOverflow: meshLoss.view,
            complete: meshComplete.view
          }
        }
      })
    );
    for (const [cellSize, loss] of [
      [1, 0],
      [0, 1],
      [1, 0]
    ] as const) {
      parameters.buffer.write(new Float32Array([cellSize]), 3 * Float32Array.BYTES_PER_ELEMENT);
      await fixture.run();
      // The 0.75-unit support contains only the first centre. Cleared settings remove its term.
      expect(await readFloats(density.buffer)).toEqual([1 - loss, 0, 0, 0, 0, 0, 0, 0]);
      expect(await readIntegers(voxelLoss.buffer)).toEqual([loss]);
      expect(await readIntegers(approximation.buffer)).toEqual([0]);
      expect(await readIntegers(unresolvedCount.buffer)).toEqual([0]);
      expect(await readIntegers(voxelComplete.buffer)).toEqual([1 - loss]);
      expect(await mesh.readStatus()).toEqual({
        count: 1 - loss,
        requiredCount: 1 - loss,
        overflow: 0
      });
      expect(await readIntegers(meshLoss.buffer)).toEqual([0]);
      expect(await readIntegers(meshComplete.buffer)).toEqual([1 - loss]);
    }
  } finally {
    fixture.destroy();
  }
});

it('places a horizontal isosurface between voxel centres with the closed-form area and replays its isovalue', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [3, -2, -1], cellSize: 0.5, dimensions: [5, 4, 4]} as const;
    const height = 0.125;
    const values = sampleField(grid, point => point[2] - height);
    const field = fixture.view('float32', values);
    const parameters = fixture.view('float32', getGPUSplatToMeshParameterValues({}, grid), 4);
    const count = 2 * (grid.dimensions[0] - 1) * (grid.dimensions[1] - 1);
    const area = (grid.dimensions[0] - 1) * (grid.dimensions[1] - 1) * grid.cellSize ** 2;
    const mesh = makeMeshOutput(fixture, count, true, true);
    fixture.graph.add(
      new GPUSplatToMesh({
        grid,
        field: field.view,
        parameters: parameters.view,
        output: mesh.output
      })
    );

    // Replaying the same compiled graph changes which extraction layer owns the triangles.
    // Voxel-corner anchoring, midpoint-only interpolation and using the voxel-box extent all fail.
    for (const [isovalue, firstCell] of [
      [0, 12],
      [0.25, 24]
    ] as const) {
      parameters.buffer.write(getGPUSplatToMeshParameterValues({isovalue}, grid), 4);
      await fixture.run();
      expect(await mesh.readStatus(), `plane isovalue ${isovalue}`).toEqual({
        count,
        requiredCount: count,
        overflow: 0
      });
      const positions = await readFloats(mesh.positions.buffer);
      const normals = await readFloats(mesh.normalRows!.buffer);
      const extractionCellIndices = await readIntegers(mesh.extractionCellIndices!.buffer);
      let measuredArea = 0;
      for (let triangle = 0; triangle < count; triangle++) {
        expect(
          extractionCellIndices[triangle],
          `plane triangle ${triangle} extraction cell at isovalue ${isovalue}`
        ).toBe(firstCell + Math.floor(triangle / 2));
        const first = readPoint(positions, triangle * 9);
        const second = readPoint(positions, triangle * 9 + 3);
        const third = readPoint(positions, triangle * 9 + 6);
        const direction = cross(subtract(second, first), subtract(third, first));
        expect(
          direction[2],
          `plane triangle ${triangle} decreasing winding ${direction}`
        ).toBeLessThan(0);
        measuredArea += Math.hypot(...direction) / 2;
        for (let vertex = 0; vertex < 3; vertex++) {
          const offset = triangle * 9 + vertex * 3;
          const label = `plane triangle ${triangle} vertex ${vertex}, isovalue ${isovalue}`;
          expectNear(positions[offset + 2], height + isovalue, 1e-6, `${label} position z`);
          expectNear(normals[offset], 0, 1e-6, `${label} normal x`);
          expectNear(normals[offset + 1], 0, 1e-6, `${label} normal y`);
          expectNear(normals[offset + 2], -1, 1e-6, `${label} normal z`);
        }
      }
      expectNear(measuredArea, area, 1e-6, `plane area at ${height + isovalue}`);
    }

    parameters.buffer.write(getGPUSplatToMeshParameterValues({isovalue: 100}, grid), 4);
    await fixture.run();
    expect(await mesh.readStatus(), 'replay with no crossing').toEqual({
      count: 0,
      requiredCount: 0,
      overflow: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('writes exactly one whole triangle at capacity and clears overflow when a corner is masked', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
    const values = sampleField(grid, point => point[2] - 0.75);
    const field = fixture.view('float32', values);
    const weights = fixture.view('float32', new Float32Array([1, 1, 1, 1, 1, 1, 1, 0.25]));
    const parameters = fixture.view('float32', getGPUSplatToMeshParameterValues({}, grid));
    const mesh = makeMeshOutput(fixture, 1, true, true);
    const countOnly = makeMeshOutput(fixture, 0);
    const certificates = [mesh, countOnly].map(() =>
      fixture.view('uint32', Uint32Array.of(0xffffffff))
    );
    for (const [{output}, certificate] of [
      [mesh, certificates[0]],
      [countOnly, certificates[1]]
    ] as const) {
      fixture.graph.add(
        new GPUSplatToMesh({
          id: `weighted-mesh-${output.positions.length}`,
          grid,
          field: field.view,
          weights: weights.view,
          parameters: parameters.view,
          orientation: 'increasing',
          output: {...output, status: {...output.status, complete: certificate.view}}
        })
      );
    }
    await fixture.run();
    expect(await mesh.readStatus(), 'two triangles needed for one slot').toEqual({
      count: 1,
      requiredCount: 2,
      overflow: 1
    });
    expect(await countOnly.readStatus(), 'two triangles needed for zero slots').toEqual({
      count: 0,
      requiredCount: 2,
      overflow: 1
    });
    for (const certificate of certificates) {
      expect(await readIntegers(certificate.buffer)).toEqual([0]);
    }
    const positions = await readFloats(mesh.positions.buffer);
    const normals = await readFloats(mesh.normalRows!.buffer);
    const first = readPoint(positions, 0);
    const second = readPoint(positions, 3);
    const third = readPoint(positions, 6);
    expect(
      cross(subtract(second, first), subtract(third, first))[2],
      `increasing winding for positions ${positions}`
    ).toBeGreaterThan(0);
    for (let vertex = 0; vertex < 3; vertex++) {
      expectNear(positions[vertex * 3 + 2], 0.75, 1e-6, `overflow triangle vertex ${vertex} z`);
      expectNear(normals[vertex * 3], 0, 1e-6, `overflow triangle vertex ${vertex} normal x`);
      expectNear(normals[vertex * 3 + 1], 0, 1e-6, `overflow triangle vertex ${vertex} normal y`);
      expectNear(normals[vertex * 3 + 2], 1, 1e-6, `overflow triangle vertex ${vertex} normal z`);
    }
    expect(await readIntegers(mesh.extractionCellIndices!.buffer)).toEqual([0]);

    for (const minimumWeight of [0.25, 0.5]) {
      parameters.buffer.write(getGPUSplatToMeshParameterValues({minimumWeight}, grid));
      await fixture.run();
      expect(await mesh.readStatus(), `corner weight 0.25, minimum ${minimumWeight}`).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0
      });
      for (const certificate of certificates) {
        expect(await readIntegers(certificate.buffer)).toEqual([1]);
      }
    }

    parameters.buffer.write(getGPUSplatToMeshParameterValues({}, grid));
    values[7] = NaN;
    field.buffer.write(values);
    await fixture.run();
    expect(await mesh.readStatus(), 'cell with a nonfinite corner').toEqual({
      count: 0,
      requiredCount: 0,
      overflow: 0
    });
    parameters.buffer.write(Float32Array.of(NaN), 4 * Float32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    expect(await mesh.readStatus()).toEqual({count: 0, requiredCount: 0, overflow: 0});
    for (const certificate of certificates) {
      expect(await readIntegers(certificate.buffer)).toEqual([0]);
    }
    parameters.buffer.write(getGPUSplatToMeshParameterValues({}, grid));

    // Opposite float32 extremes can overflow the subtraction or leave a finite denominator
    // whose reciprocal is subnormal. Heights here follow analytically from edge fractions 1/2 and 1/4.
    const extreme = Math.fround(3.4028234663852886e38);
    for (const [lower, upper, height] of [
      [-extreme, extreme, 1],
      [-0.25 * extreme, 0.75 * extreme, 0.75]
    ]) {
      values.fill(lower, 0, 4);
      values.fill(upper, 4);
      field.buffer.write(values);
      await fixture.run();
      expect(await mesh.readStatus(), `status for extreme samples ${lower}, ${upper}`).toEqual({
        count: 1,
        requiredCount: 2,
        overflow: 1
      });
      const extremePositions = await readFloats(mesh.positions.buffer);
      const extremeNormals = await readFloats(mesh.normalRows!.buffer);
      for (let vertex = 0; vertex < 3; vertex++) {
        expectNear(
          extremePositions[vertex * 3 + 2],
          height,
          1e-6,
          `extreme-field vertex ${vertex} z`
        );
        expectNear(
          extremeNormals[vertex * 3 + 2],
          1,
          1e-6,
          `extreme-field vertex ${vertex} normal z`
        );
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the oriented face normal when wider differences point behind a thin surface', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 4]} as const;
    const field = fixture.view(
      'float32',
      new Float32Array([1, -0.25, 0.25, -1].flatMap(value => [value, value, value, value]))
    );
    const mesh = makeMeshOutput(fixture, 6, true, true);
    fixture.graph.add(
      new GPUSplatToMesh({grid, field: field.view, orientation: 'increasing', output: mesh.output})
    );
    await fixture.run();
    expect(await mesh.readStatus(), 'alternating-layer status').toEqual({
      count: 6,
      requiredCount: 6,
      overflow: 0
    });
    const extractionCellIndices = await readIntegers(mesh.extractionCellIndices!.buffer);
    expect(extractionCellIndices, 'two triangles from each successive z cell').toEqual([
      0, 0, 1, 1, 2, 2
    ]);
    const positions = await readFloats(mesh.positions.buffer);
    const normals = await readFloats(mesh.normalRows!.buffer);
    // Both central differences of the middle crossing are negative because their stencils
    // span other crossings. A normal based on the gradient alone points straight backward.
    for (const [triangle, source] of extractionCellIndices.entries()) {
      if (source !== 1) continue;
      const first = readPoint(positions, triangle * 9);
      const second = readPoint(positions, triangle * 9 + 3);
      const third = readPoint(positions, triangle * 9 + 6);
      expect(
        cross(subtract(second, first), subtract(third, first))[2],
        `middle triangle ${triangle} winding`
      ).toBeGreaterThan(0);
      for (let vertex = 0; vertex < 3; vertex++) {
        const word = triangle * 9 + vertex * 3;
        const label = `middle triangle ${triangle}, vertex ${vertex}`;
        expectNear(positions[word + 2], 2, 1e-6, `${label} height`);
        expectNear(normals[word], 0, 1e-6, `${label} normal x`);
        expectNear(normals[word + 1], 0, 1e-6, `${label} normal y`);
        expectNear(normals[word + 2], 1, 1e-6, `${label} normal z`);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('interpolates endpoint gradients before normalizing a vertex normal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
    const field = fixture.view(
      'float32',
      new Float32Array([-0.25, -0.25, -0.25, -0.25, 0.75, 1.75, 0.75, 1.75])
    );
    const mesh = makeMeshOutput(fixture, 2, true);
    fixture.graph.add(
      new GPUSplatToMesh({grid, field: field.view, orientation: 'increasing', output: mesh.output})
    );
    await fixture.run();
    const status = await mesh.readStatus();
    expect(status, 'analytic gradient cube status').toEqual({
      count: 2,
      requiredCount: 2,
      overflow: 0
    });
    const positions = await readFloats(mesh.positions.buffer);
    const normals = await readFloats(mesh.normalRows!.buffer);
    let matchingVertices = 0;
    for (let row = 0; row < status.count * 3; row++) {
      const word = row * 3;
      if (positions[word] !== 0.5 || positions[word + 1] !== 0.5) continue;
      matchingVertices++;
      // A quarter of the way from gradients (0,0,1) to (1,0,1),
      // the normalized blend is (1,0,4)/sqrt(17). The first endpoint alone gives x = 0.
      expectNear(positions[word + 2], 0.75, 1e-6, `analytic vertex ${row} height`);
      expectNear(normals[word], 1 / Math.sqrt(17), 1e-6, `analytic vertex ${row} normal x`);
      expectNear(normals[word + 1], 0, 1e-6, `analytic vertex ${row} normal y`);
      expectNear(normals[word + 2], 4 / Math.sqrt(17), 1e-6, `analytic vertex ${row} normal z`);
    }
    expect(matchingVertices, `missing interpolated edge in positions ${positions}`).toBeGreaterThan(
      0
    );
  } finally {
    fixture.destroy();
  }
});

it('extracts a closed sphere from a 24 cubed signed distance field', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const centre: Point = [0.013, -0.017, 0.023];
    const radius = 0.83;
    const grid = {origin: [-1.2, -1.2, -1.2], cellSize: 0.1, dimensions: [24, 24, 24]} as const;
    const field = fixture.view(
      'float32',
      sampleField(grid, point => Math.hypot(...subtract(point, centre)) - radius)
    );
    const mesh = makeMeshOutput(fixture, 4096, true);
    fixture.graph.add(
      new GPUSplatToMesh({
        grid,
        field: field.view,
        orientation: 'increasing',
        output: mesh.output
      })
    );
    await fixture.run();
    const status = await mesh.readStatus();
    expect(status, `sphere status ${JSON.stringify(status)}`).toEqual({
      count: CLASSIC_MESH_SPHERE_TRIANGLE_COUNT,
      requiredCount: CLASSIC_MESH_SPHERE_TRIANGLE_COUNT,
      overflow: 0
    });

    const positions = await readFloats(mesh.positions.buffer);
    const normals = await readFloats(mesh.normalRows!.buffer);
    const edgeCounts = new Map<string, number>();
    // Hash at 1e-6 scene-unit resolution to pair independently emitted copies of shared edges.
    const key = (point: Point) => point.map(value => Math.round(value * 1e6)).join(',');
    let volume = 0;
    for (let triangle = 0; triangle < status.count; triangle++) {
      const points = [
        readPoint(positions, triangle * 9),
        readPoint(positions, triangle * 9 + 3),
        readPoint(positions, triangle * 9 + 6)
      ] as const;
      const oriented = points.map(point => subtract(point, centre));
      volume += dot(oriented[0], cross(oriented[1], oriented[2])) / 6;
      for (let vertex = 0; vertex < 3; vertex++) {
        const point = points[vertex];
        const radial = oriented[vertex];
        const normal = readPoint(normals, triangle * 9 + vertex * 3);
        const label = `sphere triangle ${triangle}, vertex ${vertex}, position ${point}, normal ${normal}`;
        expectNear(Math.hypot(...radial), radius, (Math.sqrt(3) * grid.cellSize) / 2, label);
        expectNear(Math.hypot(...normal), 1, 1e-6, `${label} unit length`);
        expect(
          dot(normal, radial) / Math.hypot(...radial),
          `${label} radial agreement`
        ).toBeGreaterThan(0.99);
        const edge = [key(point), key(points[(vertex + 1) % 3])].sort().join('/');
        edgeCounts.set(edge, (edgeCounts.get(edge) ?? 0) + 1);
      }
    }
    const openEdges = [...edgeCounts].filter(([, count]) => count !== 2);
    expect(
      openEdges.length,
      `sphere non-manifold edges ${JSON.stringify(openEdges.slice(0, 10))}`
    ).toBe(0);
    const expectedVolume = (4 / 3) * Math.PI * radius ** 3;
    expectNear(volume, expectedVolume, 0.03 * expectedVolume, 'signed sphere volume');
  } finally {
    fixture.destroy();
  }
});

it('matches the independent classic triangle counts and ordered edges for all 256 cube cases', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const dimensions = [24, 24, 12] as const;
    const values = new Float32Array(dimensions[0] * dimensions[1] * dimensions[2]);
    const weights = new Float32Array(values.length);
    const capacity = CLASSIC_MARCHING_CUBES_CASES.reduce((sum, row) => sum + row.length / 3, 0);
    const expectedExtractionCellIndices: number[] = [];
    const expectedPositions: number[] = [];
    const expectedCases: number[] = [];
    // One voxel of masked padding separates every test cube from its neighbors.
    for (const [caseIndex, edges] of CLASSIC_MARCHING_CUBES_CASES.entries()) {
      const base: Point = [
        3 * (caseIndex % 8),
        3 * (Math.floor(caseIndex / 8) % 8),
        3 * Math.floor(caseIndex / 64)
      ];
      for (const [corner, offset] of CUBE_CORNERS.entries()) {
        const index =
          base[0] +
          offset[0] +
          dimensions[0] * (base[1] + offset[1] + dimensions[1] * (base[2] + offset[2]));
        values[index] = (caseIndex & (1 << corner)) !== 0 ? -1 : 1;
        weights[index] = 1;
      }
      for (const [index, edge] of edges.entries()) {
        const [first, second] = CUBE_EDGES[edge];
        if (index % 3 === 0) {
          expectedExtractionCellIndices.push(base[0] + 23 * (base[1] + 23 * base[2]));
          expectedCases.push(caseIndex);
        }
        for (const [axis, coordinate] of base.entries()) {
          expectedPositions.push(
            coordinate + 0.5 + 0.5 * (CUBE_CORNERS[first][axis] + CUBE_CORNERS[second][axis])
          );
        }
      }
    }
    const mesh = makeMeshOutput(fixture, capacity, false, true);
    fixture.graph.add(
      new GPUSplatToMesh({
        grid: {origin: [0, 0, 0], cellSize: 1, dimensions},
        field: fixture.view('float32', values).view,
        weights: fixture.view('float32', weights).view,
        output: mesh.output
      })
    );
    await fixture.run();
    const status = await mesh.readStatus();
    expect(status, `256 cases status ${JSON.stringify(status)}`).toEqual({
      count: capacity,
      requiredCount: capacity,
      overflow: 0
    });
    const positions = await readFloats(mesh.positions.buffer);
    const extractionCellIndices = await readIntegers(mesh.extractionCellIndices!.buffer);
    for (let triangle = 0; triangle < capacity; triangle++) {
      const label = `case ${expectedCases[triangle]}, emitted triangle ${triangle}`;
      expect(extractionCellIndices[triangle], `${label} extraction cell`).toBe(
        expectedExtractionCellIndices[triangle]
      );
      // All expected coordinates are exact in float32 for sign-only samples and this unit grid.
      expect(positions.slice(triangle * 9, triangle * 9 + 9), `${label} ordered edges`).toEqual(
        expectedPositions.slice(triangle * 9, triangle * 9 + 9)
      );
    }
  } finally {
    fixture.destroy();
  }
});
