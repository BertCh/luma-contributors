// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatRayGridParameterValues,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatFrame,
  GPUSplatRaycast,
  GPUSplatRayGrid,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_RAYCAST_STATUS,
  type GPUSplatRayGridSettings
} from '@luma-contributors/analysis/splat-analysis';
import {
  getSplatRayWalkNodes,
  prepareSplatRayWalk
} from '../../src/splat-analysis/operations/splat-ray-walk-nodes';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  addRaycast,
  expectRaycastNumber,
  uploadRaycastGrid,
  uploadRaycastScene
} from './gpu-splat-raycast-test-utils';
import {castSplatRayOnCPU} from './reference/splat-ray-reference';
import {packSplatTestScene} from './reference/splat-test-scenes';

it('propagates each supplied grid loss word independently across view and generated ray replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = packSplatTestScene({
      positions: [1, 0, 0, 1, 0, 0],
      scales: [1, 1, 1, 0, 1, 1],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.5, 0.5]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const grid = uploadRaycastGrid(
      fixture,
      reference,
      {origin: [-4, -4, -4], cellSize: 8},
      [1, 1, 1]
    );
    const scalar = (value = 0) => fixture.view('uint32', Uint32Array.of(value));
    const unresolvedCount = scalar();
    const rayGrid = {
      ...grid.port,
      status: {
        ...grid.port.status,
        get unresolvedCount() {
          return unresolvedCount.view;
        }
      }
    };
    const castLoss = scalar(0xffffffff);
    const rayStatus = scalar(0xffffffff);
    const generatedLoss = scalar(0xffffffff);
    const generatedStatus = scalar(0xffffffff);
    const emptyLoss = scalar(0xffffffff);
    const transmission = () => fixture.view('float32', Float32Array.of(-1));
    const reported = transmission();
    const suppressed = transmission();
    const viewRays = {
      scene,
      rayGrid,
      origins: fixture.view('float32x3', Float32Array.of(0, 0, 0)).view,
      directions: fixture.view('float32x3', Float32Array.of(1, 0, 0)).view,
      tMax: 2
    };
    fixture.graph.add(
      new GPUSplatRaycast({
        ...viewRays,
        output: {
          transmittances: reported.view,
          rowStatus: rayStatus.view,
          status: {candidateOverflow: castLoss.view}
        }
      })
    );
    fixture.graph.add(
      new GPUSplatRaycast({
        ...viewRays,
        id: 'raycast-without-loss-output',
        output: {transmittances: suppressed.view}
      })
    );
    const generated = {
      scene,
      rayGrid,
      walk: 'unordered' as const,
      dispatch: {
        kind: 'generated' as const,
        rayCount: 1,
        generate: 'direction = vec3f(1.0, 0.0, 0.0); tMax = 2.0;'
      }
    };
    for (const node of getSplatRayWalkNodes(
      fixture.graph,
      prepareSplatRayWalk({
        ...generated,
        id: 'generated-ray-loss',
        outputs: {loss: generatedStatus.view},
        candidateOverflow: generatedLoss.view,
        finish: 'writeLoss(index, u32(truncated));'
      })
    )) {
      fixture.graph.add(node);
    }
    for (const node of getSplatRayWalkNodes(
      fixture.graph,
      prepareSplatRayWalk({
        ...generated,
        id: 'zero-generated-ray-loss',
        dispatch: {...generated.dispatch, rayCount: 0},
        candidateOverflow: emptyLoss.view,
        finish: ''
      })
    )) {
      fixture.graph.add(node);
    }

    const check = async (label: string, loss: number) => {
      await fixture.run();
      expect(await readIntegers(castLoss.buffer), `${label} public aggregate`).toEqual([loss]);
      expect(await readIntegers(rayStatus.buffer), `${label} public ray status`).toEqual([
        loss ? GPU_SPLAT_RAYCAST_STATUS.TRUNCATED : 0
      ]);
      expect(await readIntegers(generatedLoss.buffer), `${label} generated aggregate`).toEqual([
        loss
      ]);
      expect(await readIntegers(generatedStatus.buffer), `${label} generated ray status`).toEqual([
        loss
      ]);
      expect(await readIntegers(emptyLoss.buffer), `${label} empty generated aggregate`).toEqual([
        loss
      ]);
      expect(await readFloats(reported.buffer), `${label} transmission with status`).toEqual([0.5]);
      expect(await readFloats(suppressed.buffer), `${label} transmission without status`).toEqual([
        loss ? NaN : 0.5
      ]);
    };
    await check('invalidCount for the zero-scale row is diagnostic', 0);
    for (const [label, flag, setValue, clearValue] of [
      ['overflow', grid.overflow, 1, 0],
      ['candidateOverflow', grid.candidateOverflow, 1, 0],
      ['unresolvedCount', unresolvedCount, 2, 0],
      ['complete', grid.complete, 0, 1]
    ] as const) {
      flag.buffer.write(Uint32Array.of(setValue));
      await check(label, 1);
      flag.buffer.write(Uint32Array.of(clearValue));
      await check(`cleared ${label}`, 0);
    }
  } finally {
    fixture.destroy();
  }
});

it('consumes GPU-produced CSR and propagates per-row box loss and recovery on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      scales: [0.3, 0.3, 0.3, 0.1, 0, 0.1, 0.4, 0.4, 0.4],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.8, 1, 1],
      mask: [1, 1, 0]
    });
    const uploaded = uploadRaycastScene(fixture, scene);
    const dimensions = [8, 8, 8] as const;
    const origin = [-2, -2, -2] as const;
    const parameters = fixture.view(
      'float32',
      getGPUSplatRayGridParameterValues({origin, cellSize: 0.5})
    );
    const count = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const overflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const invalidCount = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const candidateOverflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const complete = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const grid = new GPUSplatRayGrid({
      scene: uploaded,
      dimensions,
      parameters: parameters.view,
      maximumRowCells: 1,
      output: {
        cellOffsets: fixture.view('uint32', new Uint32Array(513)).view,
        sceneRows: fixture.view('uint32', new Uint32Array(512)).view,
        status: {
          count: count.view,
          requiredCount: fixture.view('uint32', Uint32Array.of(0)).view,
          overflow: overflow.view,
          candidateOverflow: candidateOverflow.view,
          complete: complete.view,
          invalidCount: invalidCount.view
        }
      }
    });
    fixture.graph.add(grid);
    const rays = [{origin: [0, -1, 0], direction: [0, 1, 0], tMax: 4}] as const;
    const cast = addRaycast(fixture, uploaded, grid.port, rays);
    let certificateReads = 0;
    const {count: written, requiredCount, overflow: pairOverflow} = grid.port.status;
    const certificateOnly = Object.defineProperty(
      {count: written, requiredCount, overflow: pairOverflow},
      'complete',
      {get: () => (certificateReads++ === 0 ? complete.view : undefined)}
    );
    const castWithCertificate = addRaycast(
      fixture,
      uploaded,
      {...grid.port, status: certificateOnly},
      rays,
      {id: 'one-shot-grid-certificate'}
    );
    expect(certificateReads).toBe(1);
    await fixture.run();
    const omitted = await cast.read();
    // The valid row's support radius is 3.33 * 0.3 = 0.999. With a grid origin of -2
    // and a cell edge of 0.5, it spans cells 2 through 5 on each axis, or 64 cells.
    expect(
      await readIntegers(candidateOverflow.buffer),
      'ray grid must report the 64-cell row omitted by maximumRowCells=1'
    ).toEqual([1]);
    expect(await readIntegers(overflow.buffer), 'no pair-buffer capacity loss').toEqual([0]);
    expect(await readIntegers(complete.buffer), 'grid certificate for an omitted box').toEqual([0]);
    expect(await readIntegers(invalidCount.buffer), 'one unmasked row has zero scale').toEqual([1]);
    expect(await readIntegers(count.buffer), 'no rows produce pairs in the first frame').toEqual([
      0
    ]);
    expect(omitted.loss, 'raycast propagates the grid candidate loss').toEqual([1]);
    expect(omitted.codes, 'raycast has no hit and the grid is incomplete').toEqual([
      GPU_SPLAT_RAYCAST_STATUS.TRUNCATED | GPU_SPLAT_RAYCAST_STATUS.NO_HIT
    ]);
    const firstCertificate = await castWithCertificate.read();
    expect(firstCertificate.loss).toEqual([1]);
    expect(firstCertificate.codes).toEqual(omitted.codes);

    // The support box now fits in the first cell, [-2, 2] on all three axes.
    parameters.buffer.write(getGPUSplatRayGridParameterValues({origin, cellSize: 4}));
    await fixture.run();
    const recovered = await cast.read();
    expect(await readIntegers(candidateOverflow.buffer), 'grid clears box loss on replay').toEqual([
      0
    ]);
    expect(await readIntegers(overflow.buffer), 'one pair fits the buffer on replay').toEqual([0]);
    expect(await readIntegers(complete.buffer), 'grid certifies the replay').toEqual([1]);
    expect(await readIntegers(count.buffer), 'the recovered row produces one pair').toEqual([1]);
    expect(recovered.loss, 'raycast clears candidate loss on replay').toEqual([0]);
    expect(recovered.codes, 'raycast reports a complete hit on replay').toEqual([0]);
    expect(recovered.rows, 'raycast hits the recovered row').toEqual([0]);
    const recoveredCertificate = await castWithCertificate.read();
    expect(recoveredCertificate.loss).toEqual([0]);
    expect(recoveredCertificate.rows).toEqual([0]);
    expect(certificateReads).toBe(1);
    expectRaycastNumber(recovered.distances[0], 1, 1e-6, 'GPU CSR hit distance');
    expectRaycastNumber(recovered.transmission[0], 0.2, 1e-6, 'GPU CSR transmittance');
  } finally {
    fixture.destroy();
  }
});

it('uses the producing grid CSR to own density just below a large-coordinate cell boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [1000.75, 0.5, 0.5],
      scales: [0.24999, 0.24999, 0.24999],
      rotations: [1, 0, 0, 0],
      opacities: [0.8]
    });
    const uploaded = uploadRaycastScene(fixture, scene);
    const offsets = fixture.view('uint32', new Uint32Array(3));
    const complete = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff)).view;
    const grid = new GPUSplatRayGrid({
      scene: uploaded,
      dimensions: [2, 1, 1],
      parameters: fixture.view(
        'float32',
        getGPUSplatRayGridParameterValues({
          origin: [1000, 0, 0],
          cellSize: 1,
          supportSigma: 1
        })
      ).view,
      output: {
        cellOffsets: offsets.view,
        sceneRows: fixture.view('uint32', new Uint32Array(1)).view,
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          candidateOverflow: scalar(),
          complete: complete.view
        }
      }
    });
    fixture.graph.add(grid);
    const cast = addRaycast(fixture, uploaded, grid.port, [
      {origin: [1002, 0.5, 0.5], direction: [-1, 0, 0], tMin: 0, tMax: 2}
    ]);
    await fixture.run();
    expect(await readIntegers(offsets.buffer), 'relative upper bound is below cell 1').toEqual([
      0, 1, 1
    ]);
    expect(await readIntegers(complete.buffer), 'producer certifies the single listed row').toEqual(
      [1]
    );
    const result = await cast.read();
    expect(result.rows).toEqual([0]);
    expect(result.codes).toEqual([0]);
    expect(result.loss).toEqual([0]);
    expect(result.distances, 'centre is exactly 1.25 units from the origin').toEqual([1.25]);
    // For the encoded scale and opacity, integrate the centred one-dimensional Gaussian
    // from -1.25 to 0.75. The 5e-7 absolute bound covers the erfc fit and float32 rounding.
    expectRaycastNumber(result.density[0], 0.5006290235, 5e-7, 'CSR-owned centre-line density');
  } finally {
    fixture.destroy();
  }
});

it('keeps a parallel ray on the low side of a rounded grid-relative plane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [-0.125 - 2 ** -17, 1, 1],
      scales: [0.125, 0.125, 0.125],
      rotations: [1, 0, 0, 0],
      opacities: [0.8]
    });
    const uploaded = uploadRaycastScene(fixture, scene);
    const offsets = fixture.view('uint32', new Uint32Array(3));
    const complete = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff)).view;
    const grid = new GPUSplatRayGrid({
      scene: uploaded,
      dimensions: [2, 1, 1],
      parameters: fixture.view(
        'float32',
        getGPUSplatRayGridParameterValues({
          origin: [-1000, 0, 0],
          cellSize: 1000,
          supportSigma: 1
        })
      ).view,
      output: {
        cellOffsets: offsets.view,
        sceneRows: fixture.view('uint32', new Uint32Array(1)).view,
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          candidateOverflow: scalar(),
          complete: complete.view
        }
      }
    });
    fixture.graph.add(grid);
    const cast = addRaycast(fixture, uploaded, grid.port, [
      {origin: [-(2 ** -16), 0, 1], direction: [0, 1, 0], tMin: 0, tMax: 2}
    ]);
    await fixture.run();
    expect(await readIntegers(offsets.buffer), 'only the lower x cell lists the sphere').toEqual([
      0, 1, 1
    ]);
    expect(await readIntegers(complete.buffer), 'the producer certifies the grid').toEqual([1]);
    const result = await cast.read();
    expect(result.rows).toEqual([0]);
    expect(result.distances, 'the single weighted response peaks exactly one unit away').toEqual([
      1
    ]);
    expect(result.codes).toEqual([0]);
    expect(result.loss).toEqual([0]);
    // The perpendicular length is 0.125 - 2^-17. The integral is over ±8 sigma from
    // the maximum, so the omitted full-line tails are below 2e-15 relative here.
    const alpha = Math.fround(0.8) * Math.exp(-0.5 * (1 - 2 ** -14) ** 2);
    expectRaycastNumber(result.transmission[0], 1 - alpha, 4e-7, 'parallel ray transmission');
    expectRaycastNumber(
      result.density[0],
      alpha * 0.125 * Math.sqrt(2 * Math.PI),
      4e-7,
      'parallel ray density'
    );
  } finally {
    fixture.destroy();
  }
});

function addRealGrid(
  fixture: ReturnType<typeof makeSpatialFixture>,
  scene: ReturnType<typeof uploadRaycastScene>,
  settings: GPUSplatRayGridSettings,
  dimensions: readonly [number, number, number],
  id = 'test-ray-grid'
) {
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const offsets = fixture.view('uint32', new Uint32Array(cellCount + 1));
  const pairs = fixture.view('uint32', new Uint32Array(cellCount * scene.positions.length));
  const complete = fixture.view('uint32', Uint32Array.of(0xffffffff));
  const scalarView = () => fixture.view('uint32', Uint32Array.of(0xffffffff)).view;
  const grid = new GPUSplatRayGrid({
    id,
    scene,
    dimensions,
    parameters: fixture.view('float32', getGPUSplatRayGridParameterValues(settings)).view,
    output: {
      cellOffsets: offsets.view,
      sceneRows: pairs.view,
      status: {
        count: scalarView(),
        requiredCount: scalarView(),
        overflow: scalarView(),
        candidateOverflow: scalarView(),
        complete: complete.view
      }
    }
  });
  fixture.graph.add(grid);
  return {port: grid.port, offsets, complete};
}

it('keeps a peak below a rounded crossing in the producer cell that lists it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scale = 2 ** -12;
    const reference = packSplatTestScene({
      positions: [1 - 2 ** -10, 0.5, 0.5],
      scales: [scale, scale, scale],
      rotations: [1, 0, 0, 0],
      opacities: [0.5]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [0, 0, 0], cellSize: 1, supportSigma: 1},
      [2, 1, 1]
    );
    const cast = addRaycast(
      fixture,
      scene,
      grid.port,
      [
        {origin: [-32768, 0.5, 0.5], direction: [1, 0, 0], tMax: 32771},
        {origin: [0, 0.5, 0.5], direction: [1, 0, 0], tMax: 2}
      ],
      {hitMode: 'first-surface'}
    );
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 1, 1]);
    expect(await readIntegers(grid.complete.buffer)).toEqual([1]);
    const result = await cast.read();
    expect(result.rows).toEqual([0, 0]);
    expect(result.distances).toEqual([Math.fround(32768.9990234375), 1 - 2 ** -10]);
    const position = [1 - 2 ** -10, 0.5, 0.5];
    expect(result.positions).toEqual([...position, ...position]);
    expect(result.transmission).toEqual([0.5, 0.5]);
    expect(result.codes).toEqual([0, 0]);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('includes a sphere centred on the exact target and excludes a peak just past the target', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = packSplatTestScene({
      positions: [1, 0.5, 0.5],
      scales: [0.125, 0.125, 0.125],
      rotations: [1, 0, 0, 0],
      opacities: [0.75]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const grid = addRealGrid(fixture, scene, {origin: [0, 0, 0], cellSize: 2}, [1, 1, 1]);
    const origin = [-32768, 0.5, 0.5] as const;
    const parameters = {tMax: 32768.9990234375, direction: [1, 0, 0] as const, origin};
    const centredOrigin = Math.fround(0.1);
    const cast = addRaycast(
      fixture,
      scene,
      grid.port,
      [
        parameters,
        {origin: [centredOrigin, 0.5, 0.5], direction: [1, 0, 0], tMax: 1 - centredOrigin}
      ],
      {},
      {},
      true
    );
    await fixture.run();
    const result = await cast.read();
    expect(result.rows).toEqual([0xffffffff, 0]);
    expect(result.transmission).toEqual([1, 0.25]);
    expect(result.codes).toEqual([GPU_SPLAT_RAYCAST_STATUS.NO_HIT, 0]);
    expect(result.distances[1]).toBe(Math.fround(1 - centredOrigin));
    expect(result.loss).toEqual([0]);
    const expected = castSplatRayOnCPU(reference, parameters).densityIntegral;
    expect(expected).toBeGreaterThan(0);
    expectRaycastNumber(result.density[0], expected, 2e-7, 'density at the precise endpoint');
  } finally {
    fixture.destroy();
  }
});

it('excludes a ray parallel to the upper grid face but accepts an inward ray from it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = packSplatTestScene({
      positions: [0.5, 1.125, 0.5, 0.5, 0.5, 0.25],
      scales: [0.125, 0.125, 0.125, 0.125, 0.125, 0.125],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [1, 0.5]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [0, 0, 0], cellSize: 1, supportSigma: 1},
      [1, 1, 1]
    );
    const origin = [0.5, 1, 0.25] as const;
    const cast = addRaycast(fixture, scene, grid.port, [
      {origin, direction: [0, 0, 1], tMax: 1},
      {origin, direction: [0, -1, 0], tMax: 1}
    ]);
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 1]);
    expect(await readIntegers(grid.complete.buffer)).toEqual([1]);
    const result = await cast.read();
    expect(result.rows).toEqual([0xffffffff, 1]);
    expect(result.codes).toEqual([
      GPU_SPLAT_RAYCAST_STATUS.MISSED_GRID | GPU_SPLAT_RAYCAST_STATUS.NO_HIT,
      0
    ]);
    expect(result.transmission).toEqual([1, 0.5]);
    expect(result.density[0]).toBe(0);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('rejects the positive support residual of an almost tangent ray on the real grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = packSplatTestScene({
      positions: [0, 0, 1],
      scales: [1, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [-2, -2, -2], cellSize: 4, supportSigma: 1},
      [1, 1, 1]
    );
    const cast = addRaycast(fixture, scene, grid.port, [
      {origin: [1, 2 ** -22, 0], direction: [0, 0, 1], tMax: 2},
      {origin: [1, 0, 0], direction: [0, 0, 1], tMax: 2}
    ]);
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 1]);
    const result = await cast.read();
    // The two squared distances are exactly 1 + 2^-44 and 1.
    expect(result.rows).toEqual([0xffffffff, 0]);
    expect(result.density[0]).toBe(0);
    expect(result.transmission[0]).toBe(1);
    expectRaycastNumber(result.transmission[1], 1 - Math.exp(-0.5), 2e-7, 'tangent transmission');
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {scale: 2 ** -127, supportSigma: 4, cellSize: 1, expectedLoss: 1},
  {scale: 2 ** 126, supportSigma: 2 ** -125, cellSize: 1, expectedLoss: 0},
  {scale: 2 ** -127, supportSigma: 4, cellSize: 2 ** -127, expectedLoss: 1}
])('reports or resolves extreme grid geometry with cell size $cellSize and scale $scale', async ({
  scale,
  supportSigma,
  cellSize,
  expectedLoss
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const centre = cellSize === 1 ? 0.5 : 0;
    const reference = packSplatTestScene({
      positions: [centre, centre, centre],
      scales: [scale, scale, scale],
      rotations: [1, 0, 0, 0],
      opacities: [0.5]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [0, 0, 0], cellSize, supportSigma},
      [1, 1, 1]
    );
    const cast = addRaycast(fixture, scene, grid.port, [
      {origin: [0, centre, centre], direction: [1, 0, 0], tMax: 1}
    ]);
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer), 'producer retained the row').toEqual([0, 1]);
    expect(await readIntegers(grid.complete.buffer), 'producer certifies the grid').toEqual([1]);
    const result = await cast.read();
    expect(result.loss).toEqual([expectedLoss]);
    expect(result.codes).toEqual([
      expectedLoss ? GPU_SPLAT_RAYCAST_STATUS.TRUNCATED | GPU_SPLAT_RAYCAST_STATUS.NO_HIT : 0
    ]);
    if (!expectedLoss) {
      expect(result.transmission).toEqual([0.5]);
      // Variation over [0, 1] rounds away at this scale.
      expect(result.density).toEqual([0.5]);
    }
  } finally {
    fixture.destroy();
  }
});

it('matches the real grid and generated rays at the packed 0.7 plus 0.3 support face', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const reference = {
      positions: [0.7, 0.5, 0.5],
      scales: [0.3, 0.3, 0.3],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    };
    const settings = {origin: [0, 0, 0] as const, cellSize: 1, supportSigma: 1};
    const dimensions = [2, 1, 1] as const;
    const uploaded = uploadRaycastGrid(fixture, reference, settings, dimensions);
    const scene = uploadRaycastScene(fixture, uploaded.scene);
    const real = addRealGrid(fixture, scene, uploaded.settings, dimensions);
    const ray = {origin: [1, 0, 0.5], direction: [0, 1, 0], tMax: 1} as const;
    const declare = (id: string, rayGrid: typeof uploaded.port | typeof real.port) => {
      const transmission = fixture.view('float32', Float32Array.of(NaN));
      const loss = fixture.view('uint32', Uint32Array.of(0xffffffff));
      const plan = prepareSplatRayWalk({
        id,
        scene,
        rayGrid,
        walk: 'unordered',
        outputs: {transmission: transmission.view},
        dispatch: {
          kind: 'generated',
          rayCount: 1,
          generate: 'origin = vec3f(1.0, 0.0, 0.5); direction = vec3f(0.0, 1.0, 0.0); tMax = 1.0;'
        },
        candidateOverflow: loss.view,
        finish: 'writeTransmission(index, segmentTransmittance);'
      });
      for (const node of getSplatRayWalkNodes(fixture.graph, plan)) fixture.graph.add(node);
      return {transmission, loss};
    };
    const production = declare('real-grid-generated', real.port);
    const packedFixture = declare('cpu-grid-generated', uploaded.port);
    await fixture.run();
    expect(await readIntegers(real.offsets.buffer)).toEqual([0, 1, 2]);
    expect(Array.from(uploaded.lists.cellOffsets)).toEqual([0, 1, 2]);
    const expected = castSplatRayOnCPU(uploaded.scene, ray, uploaded.settings).segmentTransmittance;
    expectRaycastNumber(expected, 1 - Math.exp(-0.5), 1e-15, 'float64 tangent oracle');
    const [actual] = await readFloats(production.transmission.buffer);
    expectRaycastNumber(actual, expected, 2e-7, 'real-grid tangent transmission');
    expect(await readFloats(packedFixture.transmission.buffer)).toEqual([actual]);
    expect(await readIntegers(production.loss.buffer)).toEqual([0]);
    expect(await readIntegers(packedFixture.loss.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 5, 5, 7], thinAxis: 2, origin: [0, 0, 0], direction: [0, 0, 1]},
  {rotation: [1, 7, 5, 5], thinAxis: 0, origin: [0, 0, 0], direction: [1, 0, 0]}
] as const)('keeps a peak on the exact zero diagonal of $rotation', async ({
  rotation,
  thinAxis,
  origin,
  direction
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const thin = 2 ** -20;
    const reference = packSplatTestScene({
      positions: thinAxis === 2 ? [thin, 0, 1] : [1, 0, thin],
      scales: thinAxis === 2 ? [1, 1, thin] : [thin, 1, 1],
      rotations: rotation,
      opacities: [0.75]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const grid = addRealGrid(fixture, scene, {origin: [-4, -4, -4], cellSize: 8}, [1, 1, 1]);
    const ray = {origin, direction, tMin: 1, tMax: 1};
    const cast = addRaycast(fixture, scene, grid.port, [ray]);
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 1]);
    const result = await cast.read();
    const expected = castSplatRayOnCPU(reference, ray);
    expect(expected.responses[0]?.t).toBe(1);
    expect(result.rows).toEqual([0]);
    expect(result.distances).toEqual([1]);
    expectRaycastNumber(
      result.transmission[0],
      expected.segmentTransmittance,
      2e-7,
      'thin-axis transmission'
    );
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('distinguishes orthographic tile eligibility from ray support at the same pixel centre', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadRaycastScene(
      fixture,
      packSplatTestScene({
        positions: [0.5, 0.5, 1],
        scales: [1, 1, 1],
        rotations: [1, 0, 0, 0],
        opacities: [1]
      })
    );
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [0, 0, 0], cellSize: 4, supportSigma: 1},
      [1, 1, 1]
    );
    const cast = addRaycast(fixture, scene, grid.port, [
      {origin: [0.5, 0.5, 0], direction: [0, 0, 1], tMax: 4},
      {origin: [2.5, 0.5, 0], direction: [0, 0, 1], tMax: 4}
    ]);
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff)).view;
    const frame = new GPUSplatFrame({
      scene,
      width: 16,
      height: 16,
      tileSize: 16,
      cameraKind: 'orthographic',
      cameraParameters: fixture.view(
        'float32',
        getGPUSplatCameraParameterValues({
          kind: 'orthographic',
          viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          pixelSize: [1, 1],
          principalPoint: [0, 0],
          near: 0,
          far: 4
        })
      ).view,
      lowPassVariance: 0,
      supportSigma: 1,
      output: {
        records: fixture.view('float32', new Float32Array(GPU_SPLAT_FRAME_RECORD_STRIDE)).view,
        tileOffsets: fixture.view('uint32', new Uint32Array(2)).view,
        sceneRows: fixture.view('uint32', new Uint32Array(1)).view,
        status: {count: scalar(), requiredCount: scalar(), overflow: scalar()}
      }
    });
    fixture.graph.add(frame);
    const opacity = fixture.view('float32', new Float32Array(256));
    const validity = fixture.view('uint32', new Uint32Array(256));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: frame.port,
        output: {
          opacity: opacity.view,
          validity: validity.view,
          status: {candidateOverflow: scalar()}
        }
      })
    );
    await fixture.run();
    const frameOpacity = await readFloats(opacity.buffer);
    const frameValidity = await readIntegers(validity.buffer);
    const result = await cast.read();
    expectRaycastNumber(frameOpacity[0], result.opacity[0], 2e-7, 'shared centre response');
    expectRaycastNumber(frameOpacity[2], Math.exp(-2), 2e-7, 'frame tile response at x=2.5');
    expect(frameValidity[2]).toBe(1);
    expect(result.opacity[1]).toBe(0);
    expect(result.codes[1]).toBe(GPU_SPLAT_RAYCAST_STATUS.NO_HIT);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('seeds the first crossed cell from the unrounded distant entry time', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const cellSize = 2 ** -14;
    const middle = cellSize / 2;
    const scale = cellSize / 8;
    const reference = packSplatTestScene({
      positions: [7.5 * cellSize, middle, middle],
      scales: [scale, scale, scale],
      rotations: [1, 0, 0, 0],
      opacities: [0.5]
    });
    const scene = uploadRaycastScene(fixture, reference);
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [0, 0, 0], cellSize, supportSigma: 1},
      [8, 1, 1]
    );
    const cast = addRaycast(fixture, scene, grid.port, [
      {origin: [32768, middle, middle], direction: [-1, 0, 0], tMax: 32770}
    ]);
    await fixture.run();
    // The rounded entry distance is 32768 and would seed cell 0 instead of cell 7.
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 1]);
    const result = await cast.read();
    expect(result.rows).toEqual([0]);
    expect(result.transmission).toEqual([0.5]);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('excludes the nonparallel upper-face response of a row listed by the real grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadRaycastScene(
      fixture,
      packSplatTestScene({
        positions: [0.5, 0.5, 1],
        scales: [0.125, 0.125, 0.125],
        rotations: [1, 0, 0, 0],
        opacities: [0.5]
      })
    );
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [0, 0, 0], cellSize: 1, supportSigma: 1},
      [1, 1, 1]
    );
    const cast = addRaycast(fixture, scene, grid.port, [
      {origin: [0.5, 0.5, 0.25], direction: [0, 0, 1], tMax: 1},
      {origin: [0.5, 0.5, 1], direction: [0, 0, -1], tMax: 1},
      {origin: [0.5, 0.5, 1], direction: [0, 0, 1], tMax: 1}
    ]);
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 1]);
    expect(await readIntegers(grid.complete.buffer)).toEqual([1]);
    const result = await cast.read();
    const {NO_HIT, MISSED_GRID} = GPU_SPLAT_RAYCAST_STATUS;
    expect(result.transmission).toEqual([1, 1, 1]);
    expect(result.rows).toEqual([0xffffffff, 0xffffffff, 0xffffffff]);
    expect(result.codes).toEqual([NO_HIT, NO_HIT, MISSED_GRID | NO_HIT]);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {shift: 0, hit: false},
  {shift: 2 ** -24, hit: true}
])('classifies the collinear oblique peak with inside shift $shift', async ({shift, hit}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // Move the control centre inward along the same original direction.
    const scene = uploadRaycastScene(
      fixture,
      packSplatTestScene({
        positions: [1 - 9 * shift, 0.5, 0.75 - 40 * shift],
        scales: [0.125, 0.125, 0.125],
        rotations: [1, 0, 0, 0],
        opacities: [0.5]
      })
    );
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [0, 0, 0], cellSize: 1, supportSigma: 1},
      [1, 1, 1]
    );
    const cast = addRaycast(fixture, scene, grid.port, [
      {origin: [55 / 64, 0.5, 8 / 64], direction: [9, 0, 40], tMin: 0, tMax: 1}
    ]);
    await fixture.run();
    expect(await readIntegers(grid.offsets.buffer)).toEqual([0, 1]);
    expect(await readIntegers(grid.complete.buffer)).toEqual([1]);
    const result = await cast.read();
    expect(result.transmission).toEqual([hit ? 0.5 : 1]);
    expect(result.rows).toEqual([hit ? 0 : 0xffffffff]);
    expect(result.codes).toEqual([hit ? 0 : GPU_SPLAT_RAYCAST_STATUS.NO_HIT]);
    expect(result.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('resolves distinct axial sphere peaks at a user endpoint and in the ordered list', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const settings = {origin: [-2, -2, -2], cellSize: 4} as const;
    const scene = (positions: number[]) =>
      uploadRaycastScene(
        fixture,
        packSplatTestScene({
          positions,
          scales: Array.from({length: positions.length}, () => 1),
          rotations: positions.length === 3 ? [1, 0, 0, 0] : [1, 0, 0, 0, 1, 0, 0, 0],
          opacities: positions.length === 3 ? [0.75] : [0.75, 0.75]
        })
      );
    const justOutside = scene([2 ** -44, 0, 0]);
    const withEndpoint = scene([2 ** -44, 0, 0, 0, 0, 0]);
    const firstGrid = addRealGrid(
      fixture,
      justOutside,
      settings,
      [1, 1, 1],
      'endpoint-residual-grid'
    );
    const secondGrid = addRealGrid(fixture, withEndpoint, settings, [1, 1, 1], 'peak-order-grid');
    const ray = {origin: [-1, 0, 0], direction: [1, 0, 0], tMax: 1} as const;
    const clipped = addRaycast(fixture, justOutside, firstGrid.port, [ray], {
      id: 'exclude-later-peak'
    });
    const ordered = addRaycast(fixture, withEndpoint, secondGrid.port, [ray, {...ray, tMax: 2}], {
      id: 'compare-peak-residuals',
      hitMode: 'first-surface'
    });
    await fixture.run();
    const excluded = await clipped.read();
    const selected = await ordered.read();
    expect(excluded.transmission).toEqual([1]);
    expect(excluded.rows).toEqual([0xffffffff]);
    expect(excluded.codes).toEqual([GPU_SPLAT_RAYCAST_STATUS.NO_HIT]);
    expect(excluded.loss).toEqual([0]);
    expect(selected.rows).toEqual([1, 1]);
    expect(selected.distances).toEqual([1, 1]);
    expect(selected.transmission).toEqual([0.25, 0.0625]);
    expect(selected.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('rejects rounded alpha equality for an offset sphere and keeps the coincident control', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const offset = 2 ** -14;
    const scene = uploadRaycastScene(
      fixture,
      packSplatTestScene({
        positions: [offset, 0, 1],
        scales: [1, 1, 1],
        rotations: [1, 0, 0, 0],
        opacities: [0.5]
      })
    );
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [-2, -2, -2], cellSize: 4, supportSigma: 1},
      [1, 1, 1]
    );
    const cast = addRaycast(
      fixture,
      scene,
      grid.port,
      [
        {origin: [0, 0, 0], direction: [0, 0, 1], tMax: 2},
        {origin: [offset, 0, 0], direction: [0, 0, 1], tMax: 2}
      ],
      {},
      {minimumAlpha: 0.5}
    );
    // Pixel centres 0.5 and 1.5 map to the two axial rays at x=0 and x=offset.
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff)).view;
    const frame = new GPUSplatFrame({
      scene,
      width: 2,
      height: 1,
      tileSize: 2,
      cameraKind: 'orthographic',
      cameraParameters: fixture.view(
        'float32',
        getGPUSplatCameraParameterValues({
          kind: 'orthographic',
          viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          pixelSize: [offset, 1],
          principalPoint: [0.5, 0.5],
          near: 0,
          far: 2
        })
      ).view,
      lowPassVariance: 0,
      supportSigma: 1,
      output: {
        records: fixture.view('float32', new Float32Array(GPU_SPLAT_FRAME_RECORD_STRIDE)).view,
        tileOffsets: fixture.view('uint32', new Uint32Array(2)).view,
        sceneRows: fixture.view('uint32', new Uint32Array(1)).view,
        status: {count: scalar(), requiredCount: scalar(), overflow: scalar()}
      }
    });
    fixture.graph.add(frame);
    const imageOpacity = fixture.view('float32', new Float32Array(2).fill(NaN));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: frame.port,
        minimumAlpha: 0.5,
        output: {opacity: imageOpacity.view, status: {candidateOverflow: scalar()}}
      })
    );
    await fixture.run();
    const result = await cast.read();
    expect(result.transmission).toEqual([1, 0.5]);
    expect(result.rows).toEqual([0xffffffff, 0]);
    expect(result.codes).toEqual([GPU_SPLAT_RAYCAST_STATUS.NO_HIT, 0]);
    expect(result.loss).toEqual([0]);
    const frameOpacities = await readFloats(imageOpacity.buffer);
    expect(frameOpacities[1]).toBe(result.opacity[1]);
    // The image gate deliberately uses the rounded response for an exact float32 cutoff tie.
    expect([0, 0.5]).toContain(frameOpacities[0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {depths: [1], alpha: [1], threshold: 0.99, first: 1},
  {depths: [2, 5, 9], alpha: [0.4375, 0.2143658846616745, 1], threshold: 0.5, first: 5}
])('matches real Frame and RayGrid cap decisions at depths $depths', async ({
  depths,
  alpha,
  threshold,
  first
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadRaycastScene(
      fixture,
      packSplatTestScene({
        positions: depths.flatMap(depth => [0.5, 0.5, depth]),
        scales: depths.flatMap(() => [0.125, 0.125, 0.125]),
        rotations: depths.flatMap(() => [1, 0, 0, 0]),
        opacities: alpha
      })
    );
    const grid = addRealGrid(fixture, scene, {origin: [0, 0, 0], cellSize: 12}, [1, 1, 1]);
    const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff)).view;
    const frame = new GPUSplatFrame({
      scene,
      width: 1,
      height: 1,
      tileSize: 1,
      cameraKind: 'orthographic',
      cameraParameters: fixture.view(
        'float32',
        getGPUSplatCameraParameterValues({
          kind: 'orthographic',
          viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          pixelSize: [1, 1],
          principalPoint: [0, 0],
          near: 0,
          far: 12
        })
      ).view,
      lowPassVariance: 0,
      output: {
        records: fixture.view(
          'float32',
          new Float32Array(depths.length * GPU_SPLAT_FRAME_RECORD_STRIDE)
        ).view,
        tileOffsets: fixture.view('uint32', new Uint32Array(2)).view,
        sceneRows: fixture.view('uint32', new Uint32Array(depths.length)).view,
        status: {count: scalar(), requiredCount: scalar(), overflow: scalar()}
      }
    });
    fixture.graph.add(frame);
    const firstDepth = fixture.view('float32', Float32Array.of(NaN));
    const maxDepth = fixture.view('float32', Float32Array.of(NaN));
    fixture.graph.add(
      new GPUSplatDepth({
        frame: frame.port,
        firstSurfaceOpacity: threshold,
        output: {
          firstSurface: {depth: firstDepth.view, validity: scalar()},
          maximumWeight: {depth: maxDepth.view, validity: scalar()},
          status: {candidateOverflow: scalar()}
        }
      })
    );
    const rays = [{origin: [0.5, 0.5, 0], direction: [0, 0, 1], tMax: 12}] as const;
    const firstCast = addRaycast(
      fixture,
      scene,
      grid.port,
      rays,
      {id: 'decimal-first-surface', hitMode: 'first-surface'},
      {firstSurfaceOpacity: threshold}
    );
    const winnerCast = addRaycast(fixture, scene, grid.port, rays, {
      id: 'decimal-max-weight',
      hitMode: 'maximum-weight'
    });
    await fixture.run();
    const firstResult = await firstCast.read();
    const winner = await winnerCast.read();
    expect(firstResult.distances).toEqual([first]);
    expect(firstResult.distances).toEqual(await readFloats(firstDepth.buffer));
    expect(winner.distances).toEqual([depths[0]]);
    expect(winner.distances).toEqual(await readFloats(maxDepth.buffer));
    expect(winner.rows).toEqual([0]);
    expect(firstResult.codes).toEqual([0]);
    expect(winner.loss).toEqual([0]);
    if (depths.length === 1) {
      expect(firstResult.opacity).toEqual([Math.fround(0.99)]);
      expect(firstResult.transmission).toEqual([Math.fround(0.01)]);
    }
  } finally {
    fixture.destroy();
  }
});

it('reports no hit at threshold one even if the unordered transparency underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const depths = Array.from({length: 64}, (_, row) => row + 1);
    const scene = uploadRaycastScene(
      fixture,
      packSplatTestScene({
        positions: depths.flatMap(depth => [0.5, 0.5, depth]),
        scales: depths.flatMap(() => [0.125, 0.125, 0.125]),
        rotations: depths.flatMap(() => [1, 0, 0, 0]),
        opacities: depths.map(() => 1)
      })
    );
    const grid = addRealGrid(fixture, scene, {origin: [0, 0, 0], cellSize: 128}, [1, 1, 1]);
    const transmittances = fixture.view('float32', Float32Array.of(NaN));
    const rowStatus = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatRaycast({
        scene,
        rayGrid: grid.port,
        tMax: 65,
        minimumOpacity: 1,
        origins: fixture.view('float32x3', Float32Array.of(0.5, 0.5, 0)).view,
        directions: fixture.view('float32x3', Float32Array.of(0, 0, 1)).view,
        output: {transmittances: transmittances.view, rowStatus: rowStatus.view}
      })
    );
    await fixture.run();
    expect(await readFloats(transmittances.buffer)).toEqual([0]);
    expect(await readIntegers(rowStatus.buffer)).toEqual([GPU_SPLAT_RAYCAST_STATUS.NO_HIT]);
    expect(await readIntegers(grid.complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});
