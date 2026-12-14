// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, createTransientView, type GPUGraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterDailyExtraterrestrialRadiation,
  GPURasterDailyNetRadiation,
  GPURasterDailySolarRadiation,
  GPURasterDailyVaporPressure,
  GPURasterPenmanMonteith,
  GPURasterCropWaterStress,
  GPURasterRootZoneCapacity,
  GPURasterRootZoneBalance,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

// FAO-56 Example 18 (Uccle) with full precision between stages. Follow the weather
// calculation with a hypothetical drying tomato crop (Example 37 soil parameters).
it('propagates calibrated observations, masks and new daily demand through a resident water budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const grid = makeGPURasterMetadata({width: 4, height: 2});
  const length = grid.width * grid.height;
  const resources: Buffer[] = [];
  let sequence = 0;
  const bind = <Format extends 'float32' | 'uint32'>(buffer: Buffer, format: Format) => {
    resources.push(buffer);
    const handle = graph.importBuffer(
      {id: `field-${sequence++}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length});
  };
  const values = () => createTransientView(graph, `value-${sequence++}`, 'float32', length);
  const flags = () => createTransientView(graph, `flag-${sequence++}`, 'uint32', length);
  const field = (value: number) =>
    makeGPURasterBand(
      bind(createInputBuffer(device, new Float32Array(length).fill(value)), 'float32'),
      grid
    );
  const derived = (view: GPUGraphDataView<'float32'>, validity: GPUGraphDataView<'uint32'>) =>
    makeGPURasterBand(view, grid, {validity});
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const observations = createInputBuffer(
      device,
      Float32Array.of(223, 223, 223, 200, NaN, Infinity, 500, 223)
    );
    const observationMask = createInputBuffer(device, Uint32Array.of(9, 0, 1, 1, 1, 1, 1, 1));
    const minimumTemperature = makeGPURasterBand(bind(observations, 'float32'), grid, {
      scale: 0.1,
      offset: -10,
      noDataValue: 200,
      validity: bind(observationMask, 'uint32')
    });
    const maximumTemperature = field(21.5);
    const elevation = field(100);
    const humidity = {
      actualVaporPressure: values(),
      vaporPressureDeficit: values(),
      validity: flags()
    };
    graph.add(
      new GPURasterDailyVaporPressure({
        grid,
        input: {
          minimumTemperature,
          maximumTemperature,
          minimumRelativeHumidity: field(63),
          maximumRelativeHumidity: field(84)
        },
        output: humidity
      })
    );
    const orbit = {extraterrestrialRadiation: values(), daylightHours: values(), validity: flags()};
    graph.add(
      new GPURasterDailyExtraterrestrialRadiation({
        grid,
        input: {latitudeDegrees: field(50.8), dayOfYear: field(187)},
        output: orbit
      })
    );
    const shortwave = {solarRadiation: values(), clearSkyRadiation: values(), validity: flags()};
    const sunshine = field(9.25);
    sunshine.validity = bind(
      createInputBuffer(device, Uint32Array.of(1, 1, 0, 1, 1, 1, 1, 1)),
      'uint32'
    );
    graph.add(
      new GPURasterDailySolarRadiation({
        grid,
        input: {
          extraterrestrialRadiation: derived(orbit.extraterrestrialRadiation, orbit.validity),
          daylightHours: derived(orbit.daylightHours, orbit.validity),
          sunshineHours: sunshine,
          elevation
        },
        output: shortwave
      })
    );
    const radiation = {netRadiation: values(), netLongwaveRadiation: values(), validity: flags()};
    graph.add(
      new GPURasterDailyNetRadiation({
        grid,
        input: {
          minimumTemperature,
          maximumTemperature,
          actualVaporPressure: derived(humidity.actualVaporPressure, humidity.validity),
          solarRadiation: derived(shortwave.solarRadiation, shortwave.validity),
          clearSkyRadiation: derived(shortwave.clearSkyRadiation, shortwave.validity)
        },
        output: radiation
      })
    );
    const reference = createOutputBuffer(device, length);
    const demand = {referenceEvapotranspiration: bind(reference, 'float32'), validity: flags()};
    graph.add(
      new GPURasterPenmanMonteith({
        grid,
        input: {
          minimumTemperature,
          maximumTemperature,
          vaporPressureDeficit: derived(humidity.vaporPressureDeficit, humidity.validity),
          netRadiation: derived(radiation.netRadiation, radiation.validity),
          windSpeedAtTwoMeters: field(2.078),
          elevation
        },
        output: demand
      })
    );
    const capacity = {
      totalAvailableWater: values(),
      readilyAvailableWater: values(),
      validity: flags()
    };
    graph.add(
      new GPURasterRootZoneCapacity({
        grid,
        input: {
          fieldCapacity: field(0.32),
          wiltingPoint: field(0.12),
          rootDepth: field(0.8),
          depletionFraction: field(0.4)
        },
        output: capacity
      })
    );
    const totalAvailableWater = derived(capacity.totalAvailableWater, capacity.validity);
    const depletion = field(67);
    const crop = {stressCoefficient: values(), cropEvapotranspiration: values(), validity: flags()};
    graph.add(
      new GPURasterCropWaterStress({
        grid,
        input: {
          totalAvailableWater,
          readilyAvailableWater: derived(capacity.readilyAvailableWater, capacity.validity),
          depletion,
          cropCoefficient: field(1.2),
          referenceEvapotranspiration: derived(demand.referenceEvapotranspiration, demand.validity)
        },
        output: crop
      })
    );
    const remaining = createOutputBuffer(device, length);
    const validity = createOutputBuffer(device, length);
    const rainfall = createInputBuffer(device, new Float32Array(length));
    const wetting = makeGPURasterBand(bind(rainfall, 'float32'), grid);
    graph.add(
      new GPURasterRootZoneBalance({
        grid,
        input: {
          totalAvailableWater,
          previousDepletion: depletion,
          wetting,
          evapotranspirationDemand: derived(crop.cropEvapotranspiration, crop.validity)
        },
        output: {
          depletion: bind(remaining, 'float32'),
          deepPercolation: values(),
          actualEvapotranspiration: values(),
          validity: bind(validity, 'uint32')
        }
      })
    );
    compiled = graph.compile();
    for (const replay of [false, true]) {
      if (replay) {
        observations.write(new Float32Array(length).fill(223));
        observationMask.write(Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 0));
        rainfall.write(new Float32Array(length).fill(3));
      }
      submitGraph(device, compiled, undefined);
      const expectedFlags = replay ? [1, 1, 0, 1, 1, 1, 1, 0] : [1, 0, 0, 0, 0, 0, 0, 1];
      expect(await readUint32(validity)).toEqual(expectedFlags);
      const evaporation = await readFloat32(reference);
      const nextDepletion = await readFloat32(remaining);
      for (const [cell, valid] of expectedFlags.entries()) {
        if (valid) {
          expect(evaporation[cell]).toBeCloseTo(3.88031, 3);
          expect(nextDepletion[cell]).toBeCloseTo(
            67 + (3.88031 * 1.2 * 93) / 96 - (replay ? 3 : 0),
            3
          );
        } else {
          expect(evaporation[cell]).toBeNaN();
          expect(nextDepletion[cell]).toBeNaN();
        }
      }
    }
  } finally {
    compiled?.destroy();
    for (const buffer of resources) buffer.destroy();
  }
});
