// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUSplatSkyViewFactor} from '../../../src/splat-analysis/operations/gpu-splat-sky-view-factor';
import {GPUSplatSolarExposure} from '../../../src/splat-analysis/operations/gpu-splat-solar-exposure';
import {
  GPUSplatRelight,
  getGPUSplatRelightParameterValues,
  type GPUSplatRelightSettings
} from '../../../src/splat-analysis/relight/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {uploadRaycastGrid, uploadRaycastScene} from '../gpu-splat-raycast-test-utils';
import {castSplatRayOnCPU} from '../reference/splat-ray-reference';
import {packSplatTestScene} from '../reference/splat-test-scenes';
import {
  shadeMaterialReference,
  shadeRatioReference,
  type Color,
  type MaterialRow
} from './splat-relight-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const GUARD_WORD = 73;

function uploadColors(fixture: Fixture, data: Float32Array, rowCount: number, offset: number) {
  const {buffer, view} = fixture.view('float32', data, offset);
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {
      format: 'float32x4',
      length: rowCount,
      byteOffset: offset
    })
  };
}

function makeOutput(fixture: Fixture, rowCount: number) {
  const words = new Float32Array(Math.max(rowCount * 4 + 1, 4)).fill(GUARD_WORD);
  const colors = uploadColors(fixture, words, rowCount, 12);
  const validity = fixture.view('uint32', new Uint32Array(rowCount).fill(17), 4);
  // The reduction and loss publisher write adjacent words in different dispatches.
  const packedStatus = fixture.view('uint32', Uint32Array.of(17, 17));
  const invalidCount = fixture.graph.createDataView(packedStatus.view.buffer, {
    format: 'uint32',
    length: 1
  });
  const candidateOverflow = fixture.graph.createDataView(packedStatus.view.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const incomplete = fixture.view('uint32', Uint32Array.of(17), 8);
  const approximation = fixture.view('uint32', Uint32Array.of(17), 12);
  return {
    output: {
      colors: colors.view,
      validity: validity.view,
      status: {
        invalidCount,
        candidateOverflow,
        inputIncomplete: incomplete.view,
        approximation: approximation.view
      }
    },
    readColors: () => readFloats(colors.buffer, 12),
    readValidity: () => readIntegers(validity.buffer, 4),
    readInvalid: async () => (await readIntegers(packedStatus.buffer)).slice(0, 1),
    readCandidate: () => readIntegers(packedStatus.buffer, 4),
    readInputIncomplete: () => readIntegers(incomplete.buffer, 8),
    readApproximation: () => readIntegers(approximation.buffer, 12)
  };
}

function expectColors(
  words: number[],
  expected: readonly (Color | undefined)[],
  tolerance: number
) {
  expect(words).toHaveLength(expected.length * 4 + 1);
  expected.forEach((color, row) => {
    const offset = row * 4;
    if (color === undefined) {
      for (let channel = 0; channel < 3; channel++) {
        expect(Number.isNaN(words[offset + channel]), `row ${row}, channel ${channel}`).toBe(true);
      }
      expect(words[offset + 3]).toBe(0);
    } else {
      color.forEach((value, channel) => {
        const actual = words[offset + channel];
        const label = `row ${row}, channel ${channel}: ${actual} vs ${value}`;
        expect(Number.isFinite(actual), label).toBe(true);
        if (channel === 3) {
          expect(actual, label).toBe(Math.fround(value));
        } else {
          expect(Math.abs(actual - value), label).toBeLessThanOrEqual(
            tolerance + 2e-6 * Math.abs(value)
          );
        }
      });
    }
  });
  expect(words[expected.length * 4]).toBe(GUARD_WORD);
}

it('matches a perspective material oracle with both visibility inputs and refreshes outputs on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const base: MaterialRow = {
      color: [0.6, 0.4, 0.2, 0.75],
      normal: [0, 0, 2],
      position: [0, 0, 0],
      roughness: 1,
      metallic: 0,
      skyFactor: 1,
      solarTransmittance: 1
    };
    const rows: MaterialRow[] = [
      base,
      {...base, position: [0, 0, 1], metallic: 1, roughness: 0.5},
      {
        ...base,
        position: [0.4, -0.3, 0.7],
        normal: [0.2, 0.6, 1],
        color: [0.7, 0.25, 0.1, 0.5],
        roughness: 0.45,
        metallic: 0.4,
        solarTransmittance: 0.35,
        skyFactor: 0.5
      },
      {...base, normal: [1, 0, 1], solarTransmittance: 0, skyFactor: 0.4},
      {...base, normal: [0, 0, -1]},
      {...base, normal: [0, 0, 0]},
      {...base, normal: [NaN, 0, 0], kept: false},
      {...base, skyValid: false},
      {...base, position: [0, 0, 3]},
      {...base, roughness: NaN},
      {...base, color: [0.5, 0.5, 0.5, -1]},
      {...base, metallic: 1, roughness: 0}
    ];
    const firstSettings: GPUSplatRelightSettings = {
      sunDirection: [0, 0, 1],
      sunIrradiance: Math.PI,
      skyRadiance: 0.25,
      cameraPosition: [0, 0, 3]
    };
    const parameters = fixture.view(
      'float32',
      getGPUSplatRelightParameterValues(firstSettings),
      16
    );
    const skyValidity = fixture.view(
      'uint32',
      Uint32Array.from(rows, row => Number(row.skyValid !== false)),
      12
    );
    const solarLoss = fixture.view('uint32', Uint32Array.of(0), 8);
    const skyComplete = fixture.view('uint32', Uint32Array.of(1), 4);
    const result = makeOutput(fixture, rows.length);
    fixture.graph.add(
      new GPUSplatRelight({
        positions: fixture.view(
          'float32x3',
          Float32Array.from(rows.flatMap(row => row.position)),
          20
        ).view,
        normals: fixture.view('float32x3', Float32Array.from(rows.flatMap(row => row.normal)), 8)
          .view,
        albedo: uploadColors(
          fixture,
          Float32Array.from(rows.flatMap(row => row.color)),
          rows.length,
          16
        ).view,
        roughness: fixture.view(
          'float32',
          Float32Array.from(rows, row => row.roughness ?? 0.5),
          4
        ).view,
        metallic: fixture.view(
          'float32',
          Float32Array.from(rows, row => row.metallic ?? 0),
          8
        ).view,
        mask: fixture.view(
          'uint32',
          Uint32Array.from(rows, row => (row.kept === false ? 0 : 7)),
          4
        ).view,
        parameters: parameters.view,
        solarExposure: {
          exposures: fixture.view(
            'float32',
            Float32Array.from(rows, row => row.solarTransmittance ?? 1),
            4
          ).view,
          validity: fixture.view('uint32', new Uint32Array(rows.length).fill(1), 4).view,
          status: {candidateOverflow: solarLoss.view}
        },
        skyView: {
          skyViewFactors: fixture.view(
            'float32',
            Float32Array.from(rows, row => row.skyFactor ?? 1),
            8
          ).view,
          validity: skyValidity.view,
          status: {
            candidateOverflow: fixture.view('uint32', Uint32Array.of(0)).view,
            complete: skyComplete.view
          }
        },
        output: result.output
      })
    );
    await fixture.run();
    // Absolute tolerance accounts for float32 light packing and oblique GGX projections.
    expectColors(
      await result.readColors(),
      rows.map(row => shadeMaterialReference(row, firstSettings)),
      8e-5
    );
    expect(await result.readValidity()).toEqual([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1]);
    expect(await result.readInvalid()).toEqual([5]);
    expect(await result.readCandidate()).toEqual([0]);
    expect(await result.readInputIncomplete()).toEqual([0]);
    expect(await result.readApproximation()).toEqual([1]);

    const secondSettings: GPUSplatRelightSettings = {
      ...firstSettings,
      sunDirection: [1, 0, -1],
      cameraPosition: [0, 0, 5]
    };
    parameters.buffer.write(getGPUSplatRelightParameterValues(secondSettings), 16);
    skyValidity.buffer.write(new Uint32Array(rows.length).fill(1), 12);
    skyComplete.buffer.write(Uint32Array.of(0), 4);
    await fixture.run();
    expectColors(
      await result.readColors(),
      rows.map(row => shadeMaterialReference({...row, skyValid: true}, secondSettings)),
      8e-5
    );
    expect(await result.readValidity()).toEqual([1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1]);
    expect(await result.readInvalid()).toEqual([3]);
    expect(await result.readCandidate()).toEqual([0]);
    expect(await result.readInputIncomplete()).toEqual([1]);
    expect(await result.readApproximation()).toEqual([1]);

    solarLoss.buffer.write(Uint32Array.of(1), 8);
    skyComplete.buffer.write(Uint32Array.of(1), 4);
    await fixture.run();
    expect(await result.readCandidate()).toEqual([1]);
    expect(await result.readInputIncomplete()).toEqual([0]);
    solarLoss.buffer.write(Uint32Array.of(0), 8);
    await fixture.run();
    expect(await result.readCandidate()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('relights captured color using the distinct solar and cosine-sky outputs of actual ray queries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const occluders = packSplatTestScene({
      positions: [0, 0, 2, Math.sqrt(3), 0, 1],
      scales: [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.5, 0.25]
    });
    const scene = uploadRaycastScene(fixture, occluders);
    const grid = uploadRaycastGrid(
      fixture,
      occluders,
      {origin: [-4, -4, -4], cellSize: 8},
      [1, 1, 1]
    );
    const targetPositions = [
      [0, 0, 0],
      [0, 2, 0]
    ] as const;
    const targets = fixture.view('float32x3', Float32Array.from(targetPositions.flat())).view;
    const normals = fixture.view('float32x3', Float32Array.of(0, 0, 1, 0, 0, 1)).view;
    const floats = () => fixture.view('float32', new Float32Array(2));
    const words = (count: number) => fixture.view('uint32', new Uint32Array(count).fill(17));
    const sunSchedule = uploadColors(fixture, Float32Array.of(0, 0, 1, 1), 1, 0).view;
    const exposures = floats();
    const solarExposure = {
      exposures: exposures.view,
      validity: words(2).view,
      targetStatus: words(2).view,
      status: {candidateOverflow: words(1).view, invalidCount: words(1).view}
    };
    const skyViewFactors = floats();
    const skyView = {
      skyViewFactors: skyViewFactors.view,
      validity: words(2).view,
      targetStatus: words(2).view,
      status: {
        candidateOverflow: words(1).view,
        invalidCount: words(1).view,
        approximation: words(1).view
      }
    };
    fixture.graph.add(
      new GPUSplatSolarExposure({
        scene,
        rayGrid: grid.port,
        targets,
        sunDirections: sunSchedule,
        directionCount: 1,
        incidence: 'none',
        maximumDistance: 3,
        output: solarExposure
      })
    );
    fixture.graph.add(
      new GPUSplatSkyViewFactor({
        scene,
        rayGrid: grid.port,
        targets,
        normals,
        directionCount: 1,
        weighting: 'cosine',
        maximumDistance: 3,
        output: skyView
      })
    );
    const settings: GPUSplatRelightSettings = {
      sunIrradiance: 2 * Math.PI,
      skyRadiance: 1,
      originalLighting: {sunIrradiance: Math.PI, skyRadiance: 0}
    };
    const color: Color = [1.2, 0.4, 0.2, 0.625];
    const result = makeOutput(fixture, 2);
    fixture.graph.add(
      new GPUSplatRelight({
        colors: uploadColors(fixture, Float32Array.from([...color, ...color]), 2, 0).view,
        normals,
        solarExposure,
        skyView,
        parameters: fixture.view('float32', getGPUSplatRelightParameterValues(settings)).view,
        output: result.output
      })
    );

    await fixture.run();
    // Trace the two incident paths in float64 without a grid. For +z normals, a one-sample
    // cosine-sky estimate equals that ray's transmittance. Each ray crosses a different centre.
    const transport = targetPositions.map(origin => ({
      solarTransmittance: castSplatRayOnCPU(occluders, {origin, direction: [0, 0, 1], tMax: 3})
        .segmentTransmittance,
      skyFactor: castSplatRayOnCPU(occluders, {
        origin,
        direction: [Math.sqrt(3) / 2, 0, 0.5],
        tMax: 3
      }).segmentTransmittance
    }));
    const [actualSun, actualSky] = await Promise.all([
      readFloats(exposures.buffer),
      readFloats(skyViewFactors.buffer)
    ]);
    for (const [index, [expectedSun, expectedSky]] of [
      [0.5, 0.75],
      [1, 1]
    ].entries()) {
      expect(transport[index].solarTransmittance).toBeCloseTo(expectedSun, 6);
      expect(transport[index].skyFactor).toBeCloseTo(expectedSky, 6);
      expect(actualSun[index]).toBeCloseTo(expectedSun, 5);
      expect(actualSky[index]).toBeCloseTo(expectedSky, 5);
    }
    const expectedColors = transport.map(visibility =>
      shadeRatioReference({normal: [0, 0, 1], color, ...visibility}, settings)
    );
    // Unequal strengths make swapped visibility columns give 2.0 instead of 1.75.
    expect(expectedColors[0]?.[0]).toBeCloseTo(1.75 * color[0], 6);
    expectColors(await result.readColors(), expectedColors, 5e-5);
    expect(await result.readValidity()).toEqual([1, 1]);
    expect(await result.readInvalid()).toEqual([0]);
    expect(await result.readCandidate()).toEqual([0]);
    expect(await result.readApproximation()).toEqual([1]);

    grid.complete.buffer.write(Uint32Array.of(0));
    await fixture.run();
    expectColors(await result.readColors(), [undefined, undefined], 0);
    expect(await result.readValidity()).toEqual([0, 0]);
    expect(await result.readInvalid()).toEqual([2]);
    expect(await result.readCandidate()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('measures clear sky on a tilted normal and rewrites status for zero-length end slices', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const color: Color = [0.8, 0.4, 0.2, 0];
    const tiltedNormal = [Math.sqrt(3), 0, 1] as const;
    const parameters = fixture.view(
      'float32',
      getGPUSplatRelightParameterValues({
        sunDirection: [1, 0, -1],
        sunIrradiance: 400,
        skyRadiance: 1,
        originalLighting: {sunDirection: tiltedNormal, sunIrradiance: Math.PI, skyRadiance: 0}
      })
    );
    const result = makeOutput(fixture, 3);
    fixture.graph.add(
      new GPUSplatRelight({
        id: 'relight-clear-sky',
        colors: uploadColors(fixture, Float32Array.from([...color, ...color, ...color]), 3, 0).view,
        normals: fixture.view('float32x3', Float32Array.of(...tiltedNormal, 0, 0, 1, 0, 0, -1))
          .view,
        parameters: parameters.view,
        output: result.output
      })
    );
    const empty = makeOutput(fixture, 0);
    const complete = fixture.view('uint32', Uint32Array.of(0), 8);
    const fullNormal = fixture.view('float32x3', Float32Array.of(0, 0, 1)).view;
    const emptyNormal = fixture.graph.createDataView(fullNormal.buffer, {
      format: 'float32x3',
      length: 0,
      byteOffset: 12
    });
    fixture.graph.add(
      new GPUSplatRelight({
        id: 'relight-empty',
        albedo: uploadColors(fixture, new Float32Array(4), 0, 0).view,
        positions: fixture.view('float32x3', new Float32Array(0)).view,
        normals: emptyNormal,
        parameters: parameters.view,
        solarExposure: {
          exposures: fixture.view('float32', new Float32Array(0)).view,
          validity: fixture.view('uint32', new Uint32Array(0)).view,
          status: {
            candidateOverflow: fixture.view('uint32', Uint32Array.of(0)).view,
            complete: complete.view
          }
        },
        output: empty.output
      })
    );
    await fixture.run();
    // The original direct factor is one for the tilted row, so its color measures sky aperture
    // (1 + 0.5) / 2 directly. The +z row has original direct factor 0.5 and full new sky.
    expectColors(
      await result.readColors(),
      [[0.6, 0.3, 0.15, 0], [1.6, 0.8, 0.4, 0], undefined],
      2e-6
    );
    expect(await result.readValidity()).toEqual([1, 1, 0]);
    expect(await result.readInvalid()).toEqual([1]);
    expect(await empty.readColors()).toEqual(new Array(4).fill(GUARD_WORD));
    expect(await empty.readInvalid()).toEqual([0]);
    expect(await empty.readCandidate()).toEqual([0]);
    expect(await empty.readInputIncomplete()).toEqual([1]);
    expect(await empty.readApproximation()).toEqual([0]);

    complete.buffer.write(Uint32Array.of(1), 8);
    // Bypass the host packer to verify that a live malformed light invalidates every kept row.
    parameters.buffer.write(Float32Array.of(NaN), 3 * Float32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    expectColors(await result.readColors(), [undefined, undefined, undefined], 0);
    expect(await result.readValidity()).toEqual([0, 0, 0]);
    expect(await result.readInvalid()).toEqual([3]);
    expect(await empty.readCandidate()).toEqual([0]);
    expect(await empty.readInputIncomplete()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('follows the Lambert cosine law on a splat sphere and propagates live normal loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // The positions on this unit sphere are also the outward surface normals.
    const sphere = [
      [0, 0, 1],
      [0.6, 0, 0.8],
      [0, 0.8, 0.6],
      [1, 0, 0],
      [0, 0.8, -0.6]
    ] as const;
    const albedo: Color = [0.5, 0.25, 0.125, 0.75];
    const captured = sphere.flatMap(([, , up]) => {
      const originalAperture = (1 + up) / 2;
      return [
        albedo[0] * originalAperture,
        albedo[1] * originalAperture,
        albedo[2] * originalAperture,
        albedo[3]
      ];
    });
    const expected = sphere.map(([, , up]): Color => {
      const cosine = Math.max(0, up);
      return [albedo[0] * cosine, albedo[1] * cosine, albedo[2] * cosine, albedo[3]];
    });
    const normalLoss = fixture.view('uint32', Uint32Array.of(0), 4);
    const result = makeOutput(fixture, sphere.length);
    fixture.graph.add(
      new GPUSplatRelight({
        normals: fixture.view('float32x3', Float32Array.from(sphere.flat())).view,
        normalStatus: {candidateOverflow: normalLoss.view},
        mask: fixture.view('uint32', new Uint32Array(sphere.length).fill(1)).view,
        colors: uploadColors(fixture, Float32Array.from(captured), sphere.length, 0).view,
        parameters: fixture.view(
          'float32',
          getGPUSplatRelightParameterValues({
            sunIrradiance: Math.PI,
            skyRadiance: 0,
            originalLighting: {sunIrradiance: 0, skyRadiance: 1}
          })
        ).view,
        output: result.output
      })
    );
    for (const loss of [0, 1, 0]) {
      normalLoss.buffer.write(Uint32Array.of(loss), 4);
      await fixture.run();
      expectColors(await result.readColors(), expected, 2e-6);
      expect(await result.readValidity()).toEqual([1, 1, 1, 1, 1]);
      expect(await result.readInvalid()).toEqual([0]);
      expect(await result.readCandidate()).toEqual([loss]);
      expect(await result.readInputIncomplete()).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('evaluates Schlick Fresnel for opposite sun and eye azimuths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const row: MaterialRow = {
      normal: [0, 0, 1],
      position: [0, 0, 0],
      color: [0, 0, 0, 0.75],
      roughness: 1
    };
    const settings: GPUSplatRelightSettings = {
      sunDirection: [Math.sqrt(3), 0, 1],
      cameraPosition: [-Math.sqrt(3), 0, 1],
      sunIrradiance: Math.PI,
      skyRadiance: 0
    };
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatRelight({
        normals: fixture.view('float32x3', Float32Array.from(row.normal)).view,
        positions: fixture.view('float32x3', Float32Array.from(row.position)).view,
        albedo: uploadColors(fixture, Float32Array.from(row.color), 1, 0).view,
        roughness: fixture.view('float32', Float32Array.of(1)).view,
        parameters: fixture.view('float32', getGPUSplatRelightParameterValues(settings)).view,
        output: result.output
      })
    );
    await fixture.run();
    // H = N, V·H = 1/2, and roughness 1 gives D = 1/pi and projected visibility 1/4.
    // A black dielectric gives Fresnel 0.07 and outgoing radiance 0.0175 in every channel.
    expect(shadeMaterialReference(row, settings)?.[0]).toBeCloseTo(0.0175, 12);
    expectColors(await result.readColors(), [[0.0175, 0.0175, 0.0175, 0.75]], 2e-6);
    expect(await result.readValidity()).toEqual([1]);
    expect(await result.readApproximation()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves daylight for a positive subnormal uploaded sun elevation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const color: Color = [0.75, 0.5, 0.25, 1];
    const parameters = fixture.view(
      'float32',
      getGPUSplatRelightParameterValues({
        sunIrradiance: Math.PI,
        skyRadiance: 0,
        originalLighting: {
          sunDirection: [1, 0, 1],
          sunIrradiance: Math.PI * Math.SQRT2,
          skyRadiance: 0
        }
      }),
      4
    );
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatRelight({
        normals: fixture.view('float32x3', Float32Array.of(1, 0, 0)).view,
        colors: uploadColors(fixture, Float32Array.from(color), 1, 0).view,
        parameters: parameters.view,
        output: result.output
      })
    );
    const subnormalElevation = 2 ** -127;
    for (const [elevation, expected] of [
      [subnormalElevation, color],
      [0, [0, 0, 0, 1]],
      [-0, [0, 0, 0, 1]],
      [-subnormalElevation, [0, 0, 0, 1]]
    ] as const) {
      parameters.buffer.write(Float32Array.of(1, 0, elevation), 4);
      await fixture.run();
      expectColors(await result.readColors(), [expected], 2e-6);
      expect(await result.readValidity()).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});
