// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatToMesh,
  getGPUSplatToMeshParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats} from '../spatial-test-utils';
import {makeMeshOutput} from './gpu-splat-to-mesh-fixture';

it('compiles the classic marching-cubes table and extracts cube case 1', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const field = fixture.view('float32', new Float32Array([-1, 1, 1, 1, 1, 1, 1, 1]));
    const mesh = makeMeshOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatToMesh({
        grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]},
        field: field.view,
        output: mesh.output
      })
    );
    await fixture.run();

    const status = await mesh.readStatus();
    expect(status, `cube case 1 status ${JSON.stringify(status)}`).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0
    });
    // The three crossed edges meet the negative corner. A corner-origin interpretation shifts
    // every coordinate by -0.5, and a reversed table produces the wrong order.
    const positions = await readFloats(mesh.positions.buffer);
    expect(positions, `cube case 1 positions ${positions}`).toEqual([
      1, 0.5, 0.5, 0.5, 0.5, 1, 0.5, 1, 0.5
    ]);
  } finally {
    fixture.destroy();
  }
});

it('replays the packed affine in xyz order and rejects subnormal raw cell sizes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
    const field = fixture.view('float32', new Float32Array([-1, 1, 1, 1, 1, 1, 1, 1]));
    const parameters = fixture.view('float32', getGPUSplatToMeshParameterValues({}, grid));
    const mesh = makeMeshOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatToMesh({
        grid,
        field: field.view,
        parameters: parameters.view,
        output: mesh.output
      })
    );
    await fixture.run();
    expect(await readFloats(mesh.positions.buffer), 'initial unit-cube positions').toEqual([
      1, 0.5, 0.5, 0.5, 0.5, 1, 0.5, 1, 0.5
    ]);

    const shiftedGrid = {...grid, origin: [10, 20, 30], cellSize: 2} as const;
    parameters.buffer.write(getGPUSplatToMeshParameterValues({}, shiftedGrid));
    await fixture.run();
    expect(await mesh.readStatus(), 'shifted and scaled cube status').toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0
    });
    // An x/y word swap preserves triangle area and height. Every coordinate here is exact.
    expect(await readFloats(mesh.positions.buffer), 'shifted and scaled cube positions').toEqual([
      12, 21, 31, 11, 21, 32, 11, 22, 31
    ]);

    for (const cellSize of [2 ** -149, 2 ** -127]) {
      expect(() => getGPUSplatToMeshParameterValues({}, {...grid, cellSize})).toThrow(
        /grid\.cellSize/
      );
      parameters.buffer.write(new Float32Array([0, 0, 0, cellSize, 0, 0]));
      await fixture.run();
      expect(await mesh.readStatus(), `raw cell size ${cellSize} must clear mesh status`).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0
      });
    }
    parameters.buffer.write(getGPUSplatToMeshParameterValues({}, {...grid, cellSize: 2 ** -126}));
    await fixture.run();
    expect(await mesh.readStatus(), 'smallest normal float32 cell size is accepted').toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('preserves the representable near-endpoint offsets of cube case 191', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const field = fixture.view('float32', new Float32Array([-1, -1, -1, -1, -1, -1, -1, 2 ** -24]));
    const mesh = makeMeshOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatToMesh({
        grid: {origin: [-96, -96, -96], cellSize: 64, dimensions: [2, 2, 2]},
        field: field.view,
        output: mesh.output
      })
    );
    await fixture.run();
    expect(await mesh.readStatus(), 'near-endpoint cube case 191 status').toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0
    });
    // Interpolating from the lower lattice index rounds the fraction to 1, collapsing this
    // triangle at the positive corner. The distances below are in scene coordinates.
    const displacement = (64 * 2 ** -24) / (1 + 2 ** -24);
    const expected = [0, 0, -displacement, 0, -displacement, 0, -displacement, 0, 0];
    const positions = await readFloats(mesh.positions.buffer);
    for (const [index, coordinate] of expected.entries()) {
      const actual = positions[index];
      expect(
        Number.isFinite(actual) && Math.abs(actual - coordinate) <= 1e-11,
        `case 191 position word ${index}: got ${actual}, expected ${coordinate} (1e-11 absolute)`
      ).toBe(true);
    }
  } finally {
    fixture.destroy();
  }
});
