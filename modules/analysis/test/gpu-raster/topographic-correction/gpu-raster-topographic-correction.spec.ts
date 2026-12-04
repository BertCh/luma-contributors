// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPURasterTopographicCorrection,
  GPURasterTopographicCorrectionOperation,
  getGPURasterTopographicCorrectionParameterValues
} from '../../../src/raster-analysis/topographic-correction/index';
import {
  GPUTerrainDerivatives,
  getGPUTerrainDerivativesParameterValues
} from '../../../src/gpu-terrain/terrain-analysis/gpu-terrain-derivatives';
import {
  GPUSolarPosition,
  getGPUSolarPositionParameterValues
} from '../../../src/gpu-terrain/terrain-illumination/gpu-solar-position';
import {GPURasterSAVI} from '../../../src/raster-analysis/spectral-indices/index';
import {RecipeTestFixture} from '../../gpu-spatial-analysis/recipes/recipe-harness';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {CLOSED_FORM_COSINE_CASE, correctTopographicPixel} from './topographic-correction-oracle';

function makeGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'};
}

function expectNumeric(actual: number, expected: number, tolerance: number) {
  if (Number.isNaN(expected)) {
    expect(actual).toBeNaN();
  } else {
    expect(Number.isFinite(actual)).toBe(true);
    expect(Math.abs(actual - expected)).toBeLessThanOrEqual(
      tolerance * Math.max(1, Math.abs(expected))
    );
  }
}

function makeTargets(fixture: RecipeTestFixture, prefix: string, count: number) {
  const incidenceCosine = fixture.output(`${prefix}-incidence`, 'float32', count);
  const values = fixture.output(`${prefix}-values`, 'float32', count);
  const validity = fixture.output(`${prefix}-validity`, 'uint32', count);
  const status = fixture.output(`${prefix}-status`, 'uint32', count);
  return {
    incidenceCosine,
    values,
    validity,
    status,
    output: {
      incidenceCosine: incidenceCosine.view,
      values: values.view,
      validity: validity.view,
      status: status.view
    }
  };
}

it('matches closed forms and binary64 incidence, then replays C and invalid parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'topographic-cosine');
  try {
    const frozen = CLOSED_FORM_COSINE_CASE;
    const grid = makeGrid(4, 3);
    const count = 12;
    const slopes = Float32Array.of(...frozen.slope, 60, 30, 60, 0, 30, 0, 10, 25);
    const aspects = Float32Array.of(...frozen.aspect, 180, 270, 90, -1, 270, -1, 360, 270);
    const azimuths = new Float32Array(count).fill(frozen.azimuth);
    azimuths[4] = 0;
    const altitudes = new Float32Array(count).fill(frozen.altitude);
    altitudes[5] = 30.005;
    altitudes[6] = -15;
    altitudes[7] = -15;
    altitudes[8] = 29.995;
    const raw = Float32Array.of(
      ...frozen.reflectance.map(value => 2 * value),
      0.5,
      0.5,
      0.5,
      0.5,
      0.5,
      99,
      0.5,
      2e38
    );
    const terrainMask = Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 9);
    const bandMask = Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1);
    const targets = makeTargets(fixture, 'corrected', count);
    const parameters = fixture.parameterBuffer('settings', 'float32', 2);
    fixture.graph.add(
      new GPURasterTopographicCorrection({
        grid,
        input: {
          id: 'raw',
          format: 'float32',
          storage: {kind: 'buffer', values: fixture.input('raw', raw, 'float32', count)},
          validity: fixture.input('band-mask', bandMask, 'uint32', count),
          scale: 0.5,
          noDataValue: 99
        },
        terrain: {
          slope: fixture.input('slope', slopes, 'float32', count),
          aspect: fixture.input('aspect', aspects, 'float32', count),
          validity: fixture.input('terrain-mask', terrainMask, 'uint32', count)
        },
        sun: {
          azimuth: fixture.input('azimuth', azimuths, 'float32', count),
          altitude: fixture.input('altitude', altitudes, 'float32', count)
        },
        parameters: parameters.importToGraph(fixture.graph),
        output: targets.output
      })
    );

    const run = async (settings: Float32Array) => {
      parameters.write(settings);
      fixture.run();
      const [incidence, values, validity, status] = await Promise.all([
        fixture.readFloat32(targets.incidenceCosine, count),
        fixture.readFloat32(targets.values, count),
        fixture.readUint32(targets.validity, count),
        fixture.readUint32(targets.status, count)
      ]);
      const reference = Array.from(raw, (value, pixel) =>
        correctTopographicPixel(
          {
            slope: slopes[pixel],
            aspect: aspects[pixel],
            azimuth: azimuths[pixel],
            altitude: altitudes[pixel],
            reflectance: value / 2,
            terrainValid: terrainMask[pixel] !== 0,
            reflectanceValid: bandMask[pixel] !== 0 && value !== 99
          },
          settings[0],
          settings[1]
        )
      );
      expect(status).toEqual(reference.map(pixel => pixel.status));
      expect(validity).toEqual(reference.map(pixel => pixel.validity));
      for (const [pixel, expected] of reference.entries()) {
        expectNumeric(incidence[pixel], expected.incidenceCosine, 1e-6);
        // With C = -0.25, pixel 2's shifted denominator is about 0.0088.
        const tolerance = settings[0] === -0.25 && pixel === 2 ? 2e-4 : 2e-5;
        expectNumeric(values[pixel], expected.value, tolerance);
      }
      return {incidence, values, status};
    };

    const cosine = await run(getGPURasterTopographicCorrectionParameterValues());
    expect(cosine.status).toEqual([0, 0, 0, 0, 2, 4, 2, 3, 20, 16, 17, 32]);
    for (const [pixel, expected] of frozen.corrected.entries()) {
      expectNumeric(cosine.values[pixel], expected, 2e-6);
      expectNumeric(cosine.incidence[pixel], frozen.incidenceCosine[pixel], 1e-6);
    }
    expect(cosine.incidence[6]).toBeGreaterThan(0.7); // Below the solar horizon but facing the sun.
    expect(cosine.incidence[7]).toBeNaN(); // Night is known even with a missing derivative.
    expect(cosine.values[7]).toBeNaN();
    const cCorrection = await run(
      getGPURasterTopographicCorrectionParameterValues({
        cCoefficient: 0.25,
        minimumCosine: 1e-5
      })
    );
    expect(cCorrection.status[5]).toBe(0);
    expect(cosine.values[11]).toBeNaN();
    expect(cCorrection.status[11]).toBe(0);
    expect(cCorrection.values[11]).toBeGreaterThan(1e38);
    const signedC = await run(
      getGPURasterTopographicCorrectionParameterValues({cCoefficient: -0.25})
    );
    expect(signedC.status[11]).toBe(0);
    expect(signedC.values[11]).toBeLessThan(0); // The shifted numerator and denominator differ in sign.
    expect(signedC.status[2]).toBe(0); // A small but usable positive shifted denominator.
    const singularC = await run(
      getGPURasterTopographicCorrectionParameterValues({cCoefficient: -0.5})
    );
    expect(singularC.status[0]).toBe(32);
    expect(singularC.values[0]).toBeNaN();
    const invalidSettings = await run(Float32Array.of(Infinity, 0.001));
    expect(invalidSettings.status[0]).toBe(8);
    expect(invalidSettings.status[8]).toBe(28);
    expect(invalidSettings.values.every(Number.isNaN)).toBe(true);
    await run(getGPURasterTopographicCorrectionParameterValues());
  } finally {
    fixture.destroy();
  }
});

it('agrees across north and resolves both sides of the minimum supported grazing cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'topographic-angle-precision');
  try {
    const count = 6;
    const slopes = new Float32Array(count).fill(30);
    const aspects = Float32Array.of(1, 91, 359, 180, 180, 180);
    const azimuths = Float32Array.of(359, 89, 1, 0, 0, 0);
    const altitudes = Float32Array.of(30, 30, 30, 30.000002, 30.00012, 29.99988);
    const targets = makeTargets(fixture, 'corrected', count);
    fixture.graph.add(
      new GPURasterTopographicCorrection({
        grid: makeGrid(3, 2),
        input: {
          id: 'raw',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: fixture.input('raw', new Float32Array(count).fill(0.25), 'float32', count)
          }
        },
        terrain: {
          slope: fixture.input('slope', slopes, 'float32', count),
          aspect: fixture.input('aspect', aspects, 'float32', count)
        },
        sun: {
          azimuth: fixture.input('azimuth', azimuths, 'float32', count),
          altitude: fixture.input('altitude', altitudes, 'float32', count)
        },
        parameters: fixture.parameters(
          'settings',
          'float32',
          getGPURasterTopographicCorrectionParameterValues({
            cCoefficient: 0.25,
            minimumCosine: 1e-6
          })
        ),
        output: targets.output
      })
    );
    fixture.run();
    const incidence = await fixture.readFloat32(targets.incidenceCosine, count);
    const corrected = await fixture.readFloat32(targets.values, count);
    expect(await fixture.readUint32(targets.validity, count)).toEqual([1, 1, 1, 0, 1, 0]);
    expect(await fixture.readUint32(targets.status, count)).toEqual([0, 0, 0, 4, 0, 2]);
    expect(incidence[0]).toBe(incidence[1]);
    expect(incidence[0]).toBe(incidence[2]);
    for (let pixel = 0; pixel < count; pixel++) {
      const reference = correctTopographicPixel(
        {
          slope: slopes[pixel],
          aspect: aspects[pixel],
          azimuth: azimuths[pixel],
          altitude: altitudes[pixel],
          reflectance: 0.25
        },
        0.25,
        Math.fround(1e-6)
      );
      expectNumeric(incidence[pixel], reference.incidenceCosine, 9e-7);
      expectNumeric(corrected[pixel], reference.value, 5e-6);
    }
  } finally {
    fixture.destroy();
  }
});

it('composes terrain and solar producers with corrected bands consumed by SAVI', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'topographic-savi');
  try {
    const count = 9;
    const grid = makeGrid(3, 3);
    const slope = fixture.output('slope', 'float32', count);
    const aspect = fixture.output('aspect', 'float32', count);
    const terrainValidity = fixture.output('terrain-validity', 'uint32', count);
    const azimuth = fixture.output('azimuth', 'float32', 1);
    const altitude = fixture.output('altitude', 'float32', 1);
    fixture.graph.add(
      new GPUTerrainDerivatives({
        grid,
        elevation: {
          id: 'elevation',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: fixture.input(
              'elevation',
              Float32Array.of(0, 0, 0, -0.5, -0.5, -0.5, -1, -1, -1),
              'float32',
              count
            )
          }
        },
        parameters: fixture.parameters(
          'terrain-settings',
          'float32',
          getGPUTerrainDerivativesParameterValues({}, grid)
        ),
        output: {slope: slope.view, aspect: aspect.view, validity: terrainValidity.view},
        borderMode: 'clamp'
      })
    );
    fixture.graph.add(
      new GPUSolarPosition({
        positions: fixture.input('sun-position', Float32Array.of(0, 30), 'float32x2', 1),
        parameters: fixture.parameters(
          'sun-settings',
          'float32',
          getGPUSolarPositionParameterValues({
            timestamp: new Date('2024-03-20T12:00:00Z')
          })
        ),
        refraction: false,
        output: {azimuth: azimuth.view, altitude: altitude.view}
      })
    );
    const settings = fixture.parameters(
      'reflectance-settings',
      'float32',
      getGPURasterTopographicCorrectionParameterValues()
    );
    const redMask = fixture.input(
      'red-mask',
      Uint32Array.of(0, 1, 1, 1, 1, 1, 1, 1, 1),
      'uint32',
      count
    );
    const correctBand = (id: string, value: number, useMask: boolean) => {
      const targets = makeTargets(fixture, id, count);
      const contributor = new GPURasterTopographicCorrection({
        id,
        grid,
        input: {
          id,
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: fixture.input(
              `${id}-raw`,
              new Float32Array(count).fill(value),
              'float32',
              count
            )
          },
          validity: useMask ? redMask : undefined
        },
        terrain: {slope: slope.view, aspect: aspect.view, validity: terrainValidity.view},
        sun: {azimuth: azimuth.view, altitude: altitude.view},
        parameters: settings,
        output: targets.output
      });
      fixture.graph.add(contributor);
      return {contributor, targets};
    };
    const red = correctBand('red', 0.25, true);
    const nearInfrared = correctBand('nir', 0.625, false);
    const savi = fixture.output('savi', 'float32', count);
    const saviValidity = fixture.output('savi-mask', 'uint32', count);
    fixture.graph.add(
      new GPURasterSAVI({
        width: grid.width,
        height: grid.height,
        red: red.contributor.correctedBand,
        nearInfrared: nearInfrared.contributor.correctedBand,
        output: savi.view,
        outputValidity: saviValidity.view
      })
    );
    fixture.run();
    const [solarAzimuth] = await fixture.readFloat32(azimuth, 1);
    const [solarAltitude] = await fixture.readFloat32(altitude, 1);
    expect(solarAzimuth).toBeGreaterThan(170);
    expect(solarAzimuth).toBeLessThan(190);
    expect(solarAltitude).toBeGreaterThan(58);
    expect(solarAltitude).toBeLessThan(62);
    const expected = (reflectance: number) =>
      correctTopographicPixel({
        slope: (Math.atan(0.5) * 180) / Math.PI,
        aspect: 180,
        azimuth: solarAzimuth,
        altitude: solarAltitude,
        reflectance
      });
    const center = 4;
    const redOracle = expected(0.25);
    const infraredOracle = expected(0.625);
    expectNumeric(
      (await fixture.readFloat32(red.targets.incidenceCosine, count))[center],
      redOracle.incidenceCosine,
      2e-6
    );
    expectNumeric(
      (await fixture.readFloat32(red.targets.values, count))[center],
      redOracle.value,
      2e-6
    );
    expectNumeric(
      (await fixture.readFloat32(nearInfrared.targets.values, count))[center],
      infraredOracle.value,
      2e-6
    );
    const index = await fixture.readFloat32(savi, count);
    expectNumeric(
      index[center],
      (1.5 * (infraredOracle.value - redOracle.value)) /
        (infraredOracle.value + redOracle.value + 0.5),
      2e-6
    );
    expect(index[0]).toBeNaN();
    expect(await fixture.readUint32(saviValidity, count)).toEqual([0, 1, 1, 1, 1, 1, 1, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('lowers the named operation with native integer nodata and a negative C coefficient', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const operation = new GPURasterTopographicCorrectionOperation({
    grid: makeGrid(2, 1),
    input: {
      id: 'raw',
      format: 'uint32',
      storage: {kind: 'buffer', values: 'raw'},
      scale: 2 ** -26,
      noDataValue: 16777217
    },
    terrain: {slope: 'slope', aspect: 'aspect'},
    sun: {azimuth: 'azimuth', altitude: 'altitude'},
    parameters: 'settings',
    output: {
      incidenceCosine: 'incidence',
      values: 'corrected',
      validity: 'validity',
      status: 'status'
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      raw: {format: 'uint32', values: Uint32Array.of(16777216, 16777217)},
      slope: {format: 'float32', values: Float32Array.of(0, 0)},
      aspect: {format: 'float32', values: Float32Array.of(-1, -1)},
      azimuth: {format: 'float32', values: Float32Array.of(90)},
      altitude: {format: 'float32', values: Float32Array.of(30)},
      settings: {
        format: 'float32',
        values: getGPURasterTopographicCorrectionParameterValues({cCoefficient: -0.75})
      }
    },
    operations: [operation],
    outputs: ['incidence', 'corrected', 'validity', 'status']
  });
  expect(Array.from(result['validity'])).toEqual([1, 0]);
  expect(Array.from(result['status'])).toEqual([0, 16]);
  expect(result['corrected'][0]).toBe(0.25);
  expect(result['corrected'][1]).toBeNaN();
  expectNumeric(result['incidence'][0], 0.5, 1e-6);
  expectNumeric(result['incidence'][1], 0.5, 1e-6);
});

it('gathers a native texture band and preserves raw nodata beside valid calibrated reflectance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'topographic-texture');
  const usage = Texture.SAMPLE | Texture.COPY_DST;
  const texture = device.createTexture({format: 'r32uint', width: 2, height: 1, usage});
  try {
    texture.writeData(Uint32Array.of(16777216, 16777217));
    const view = fixture.graph.createTextureView(
      fixture.graph.importTexture(
        {id: 'raw-texture', format: 'r32uint', width: 2, height: 1, usage},
        texture
      )
    );
    const targets = makeTargets(fixture, 'corrected', 2);
    const contributor = new GPURasterTopographicCorrection({
      grid: makeGrid(2, 1),
      input: {
        id: 'raw',
        format: 'uint32',
        storage: {kind: 'texture', view},
        scale: 2 ** -25,
        offset: -0.125,
        noDataValue: 16777217
      },
      terrain: {
        slope: fixture.input('slope', Float32Array.of(30, 30), 'float32', 2),
        aspect: fixture.input('aspect', Float32Array.of(90, 90), 'float32', 2)
      },
      sun: {
        azimuth: fixture.input('azimuth', Float32Array.of(90), 'float32', 1),
        altitude: fixture.input('altitude', Float32Array.of(30), 'float32', 1)
      },
      parameters: fixture.parameters(
        'settings',
        'float32',
        getGPURasterTopographicCorrectionParameterValues()
      ),
      output: targets.output
    });
    fixture.graph.add(contributor);
    fixture.run();
    const reference = correctTopographicPixel({
      slope: 30,
      aspect: 90,
      azimuth: 90,
      altitude: 30,
      reflectance: 0.375
    });
    const values = await fixture.readFloat32(targets.values, 2);
    expectNumeric(values[0], reference.value, 2e-6);
    expect(values[1]).toBeNaN();
    expect(await fixture.readUint32(targets.validity, 2)).toEqual([1, 0]);
    expect(await fixture.readUint32(targets.status, 2)).toEqual([0, 16]);
    for (const incidence of await fixture.readFloat32(targets.incidenceCosine, 2)) {
      expectNumeric(incidence, reference.incidenceCosine, 1e-6);
    }
  } finally {
    fixture.destroy();
    texture.destroy();
  }
});
