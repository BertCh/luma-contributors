// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUSplatRayGridParameterValues,
  GPUSplatRayGrid
} from '@luma-contributors/analysis/splat-analysis';
import {
  getSplatDirectionTransmittanceNodes,
  packSplatDirectionTransmittanceSettings,
  prepareSplatDirectionTransmittance
} from '../../src/splat-analysis/operations/splat-direction-transmittance-nodes';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  expectRaycastNumber,
  uploadRaycastGrid,
  uploadRaycastScene
} from './gpu-splat-raycast-test-utils';
import {castSplatRayOnCPU} from './reference/splat-ray-reference';
import {packSplatTestScene} from './reference/splat-test-scenes';

it('matches individual offset-ray transmissions and weighted incidence against brute force', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [0, 0, 2, 0.9, 0.15, 3, 0, 0, 1, 0, 0, 0.5],
      scales: [0.35, 0.5, 0.14, 0.25, 0.45, 0.5, 0, 1, 1, 0, 0.25, 0.25],
      rotations: [1, 0, 0, 0, 0.9, 0, 0.4, 0, 1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.45, 0.7, 1, 1],
      mask: [1, 1, 0, 1]
    });
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-5, -5, -1], cellSize: 1},
      [10, 10, 9]
    );
    const positions = [
      [0, 0, 0],
      [0.5, -0.35, 0.1]
    ] as const;
    const directions = [
      [0, 0, 1, 2],
      [0.2, 0, 1, 2.5],
      [0.35, 0.05, 1, 0.75],
      [0, 0.75, 1, 1.25],
      [-0.5, 0, 1, 0],
      [0, 0, -1, 100]
    ] as const;
    const packedDirections = fixture.view('float32', Float32Array.from(directions.flat()));
    const rayDirections = fixture.graph.createDataView(packedDirections.view.buffer, {
      format: 'float32x4',
      length: directions.length
    });
    const targets = fixture.view('float32x3', Float32Array.from(positions.flat()));
    const normals = fixture.view('float32x3', Float32Array.of(0, 0, 2, 0, 0, 4));
    const throughput = fixture.view(
      'float32',
      new Float32Array(positions.length * directions.length)
    );
    const exposure = fixture.view('float32', new Float32Array(positions.length));
    const validity = fixture.view('uint32', new Uint32Array(positions.length));
    const targetStatus = fixture.view('uint32', new Uint32Array(positions.length));
    const candidateOverflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const invalidCount = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const settings = {startOffset: 0.25, maximumDistance: 8};
    const parameterValues = packSplatDirectionTransmittanceSettings('pair-oracle', settings);
    const parameters = fixture.view('float32', parameterValues);
    const plan = prepareSplatDirectionTransmittance({
      id: 'pair-oracle',
      operation: 'PairOracle',
      scene: uploadRaycastScene(fixture, scene),
      rayGrid: {...grid.port, status: {...grid.port.status, invalidCount: undefined}},
      targets: targets.view,
      normals: normals.view,
      directionCount: directions.length,
      parameters: parameters.view,
      directionInputs: {rayDirections},
      generateDirection: /* wgsl */ `
let inputDirection = readRayDirections(directionIndex);
direction = inputDirection.xyz;
sampleWeight = select(0.0, inputDirection.w, inputDirection.z > 0.0);
`,
      initialize: 'var weightedTotal = 0.0;',
      accumulate: /* wgsl */ `
throughput[throughputOffset + index * ${directions.length}u + directionIndex] = transmission;
weightedTotal += sampleWeight * incidence * transmission;
`,
      finish:
        'exposure[exposureOffset + index] = select(missingValue, weightedTotal, targetValid);',
      outputs: {
        throughput: {view: throughput.view, stride: directions.length},
        exposure: {view: exposure.view}
      },
      validity: validity.view,
      targetStatus: targetStatus.view,
      candidateOverflow: candidateOverflow.view,
      invalidCount: invalidCount.view,
      countInvalidSceneRows: true
    });
    for (const node of getSplatDirectionTransmittanceNodes(fixture.graph, plan))
      fixture.graph.add(node);
    await fixture.run();
    expect(await readIntegers(validity.buffer)).toEqual([1, 1]);
    expect(await readIntegers(targetStatus.buffer)).toEqual([0, 0]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
    expect(await readIntegers(invalidCount.buffer)).toEqual([1]);
    const samples = await readFloats(throughput.buffer);
    const weighted = await readFloats(exposure.buffer);
    let attenuatedPairs = 0;
    for (const [targetIndex, position] of positions.entries()) {
      let expectedExposure = 0;
      for (const [directionIndex, row] of directions.entries()) {
        const [east, north, up, weight] = row.map(Math.fround);
        const length = Math.hypot(east, north, up);
        const direction: [number, number, number] = [east / length, north / length, up / length];
        const origin: [number, number, number] = [
          Math.fround(position[0]) + settings.startOffset * direction[0],
          Math.fround(position[1]) + settings.startOffset * direction[1],
          Math.fround(position[2]) + settings.startOffset * direction[2]
        ];
        const active = up > 0 && weight > 0;
        const expected = active
          ? castSplatRayOnCPU(scene, {origin, direction, tMax: settings.maximumDistance})
              .segmentTransmittance
          : 1;
        expectRaycastNumber(
          samples[targetIndex * directions.length + directionIndex],
          expected,
          3e-5,
          `target ${targetIndex}, direction ${directionIndex}, unit vector ${direction}`
        );
        if (expected < 0.9) attenuatedPairs++;
        if (active) expectedExposure += weight * direction[2] * expected;
      }
      expectRaycastNumber(
        weighted[targetIndex],
        expectedExposure,
        2e-4,
        `weighted target ${targetIndex}`
      );
    }
    expect(attenuatedPairs, `brute-force pair values: ${samples}`).toBeGreaterThan(1);
  } finally {
    fixture.destroy();
  }
});

it('uses the shared zero-diagonal rotations through the real grid and generated walk', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const thin = 2 ** -20;
    const reference = packSplatTestScene({
      positions: [thin, 0, 1, 9, 0, thin],
      scales: [1, 1, thin, thin, 1, 1],
      rotations: [1, 5, 5, 7, 1, 7, 5, 5],
      opacities: [0.75, 0.75]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const gridSettings = {origin: [-4, -4, -4] as const, cellSize: 16};
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff));
    const grid = new GPUSplatRayGrid({
      scene,
      dimensions: [1, 1, 1],
      parameters: fixture.view('float32', getGPUSplatRayGridParameterValues(gridSettings)).view,
      output: {
        cellOffsets: fixture.view('uint32', new Uint32Array(2)).view,
        sceneRows: fixture.view('uint32', new Uint32Array(2)).view,
        status: {
          count: scalar().view,
          requiredCount: scalar().view,
          overflow: scalar().view,
          candidateOverflow: scalar().view
        }
      }
    });
    fixture.graph.add(grid);
    const origins = [
      [0, 0, 0],
      [8, 0, 0]
    ] as const;
    const directions = [
      [0, 0, 1],
      [1, 0, 0]
    ] as const;
    const targets = fixture.view('float32x3', Float32Array.from(origins.flat()));
    const result = fixture.view('float32', Float32Array.of(-123, -123));
    const validity = fixture.view('uint32', new Uint32Array(2));
    const status = fixture.view('uint32', new Uint32Array(2).fill(0xffffffff));
    const loss = scalar();
    const plan = prepareSplatDirectionTransmittance({
      id: 'thin-axis-direction',
      operation: 'DirectionOracle',
      scene,
      rayGrid: grid.port,
      targets: targets.view,
      directionCount: 1,
      parameterValues: packSplatDirectionTransmittanceSettings('thin-axis-direction', {
        startOffset: 1,
        maximumDistance: 0.25
      }),
      generateDirection:
        'direction = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), index == 1u);',
      initialize: 'var total = 0.0;',
      accumulate: 'total += transmission;',
      finish: 'factor[factorOffset + index] = select(missingValue, total, targetValid);',
      outputs: {factor: {view: result.view}},
      validity: validity.view,
      targetStatus: status.view,
      candidateOverflow: loss.view,
      invalidCount: scalar().view
    });
    for (const node of getSplatDirectionTransmittanceNodes(fixture.graph, plan))
      fixture.graph.add(node);

    await fixture.run();
    expect(await readIntegers(validity.buffer)).toEqual([1, 1]);
    expect(await readIntegers(status.buffer)).toEqual([0, 0]);
    expect(await readIntegers(loss.buffer)).toEqual([0]);
    const transmission = await readFloats(result.buffer);
    for (const [index, origin] of origins.entries()) {
      const ray = {origin, direction: directions[index], tMin: 1, tMax: 1.25};
      const expected = castSplatRayOnCPU(reference, ray);
      expect(expected.responses.map(({row, t}) => [row, t])).toEqual([[index, 1]]);
      // One response in either case. Allow two float32 steps on exp and one on publication.
      expectRaycastNumber(
        transmission[index],
        expected.segmentTransmittance,
        3 * 2 ** -24,
        `thin-axis ray ${index}`
      );
    }
  } finally {
    fixture.destroy();
  }
});
