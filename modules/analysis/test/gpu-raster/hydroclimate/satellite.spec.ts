// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {it} from 'vitest';
import {
  GPURasterBrightnessTemperature,
  GPURasterSurfaceBlackbodyRadiance,
  GPURasterTemperatureCondition,
  GPURasterThermalEvapotranspiration,
  GPURasterVegetationCondition,
  GPURasterVegetationHealth
} from '../../../src/raster-analysis/hydroclimate/index';
import {checkRasterCell} from '../raster-cell-test-utils';

it('GPURasterSurfaceBlackbodyRadiance removes path radiance and reflected sky before correcting emissivity', async () => {
  // Forward model for B=10 gives L=1+0.8*(0.9*10+0.1*2)=8.36. A blackbody reflects no sky.
  await checkRasterCell(
    GPURasterSurfaceBlackbodyRadiance,
    {
      topOfAtmosphereRadiance: [8.36, 9, 2, 1, 1, 1, 1, 1, 1, 1],
      upwellingRadiance: [1, 0, 2, 0, 0, 0, 0, 0, -1, 0],
      downwellingRadiance: [2, 100, 0, 3, 0, 0, 0, 0, 0, -1],
      transmittance: [0.8, 1, 1, 1, 0, 1.1, 1, 1, 1, 1],
      emissivity: [0.9, 1, 1, 0.5, 1, 1, 0, 1.1, 1, 1]
    },
    {blackbodyRadiance: [10, 9, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN]}
  );
});

it('GPURasterBrightnessTemperature inverts the thermal calibration in kelvin', async () => {
  // Landsat 8 band 10 and a synthetic case where log(1 + K1/L) equals one.
  await checkRasterCell(
    GPURasterBrightnessTemperature,
    {
      radiance: [10, 8.36, 1, 0, -1, 1, 1],
      thermalConstant1: [774.8853, 774.8853, Math.E - 1, 1, 1, 0, 1],
      thermalConstant2: [1321.0789, 1321.0789, 280, 1, 1, 1, 0]
    },
    {temperatureKelvin: [302.794702, 290.987343, 280, NaN, NaN, NaN, NaN]},
    0.001
  );
});

it('GPURasterVegetationCondition saturates new records but rejects impossible NDVI and degenerate ranges', async () => {
  await checkRasterCell(
    GPURasterVegetationCondition,
    {
      ndvi: [0.25, -0.25, -1, 1, 0, 0, 1.1, 0, 0],
      minimumNdvi: [0, -0.5, -0.5, 0, 0, 1, 0, -2, 0],
      maximumNdvi: [1, 0, 0, 0.9, 0, 0, 1, 1, 2]
    },
    {vegetationCondition: [25, 50, 0, 100, NaN, NaN, NaN, NaN, NaN]}
  );
});

it('GPURasterTemperatureCondition gives the highest score to the coolest observations', async () => {
  await checkRasterCell(
    GPURasterTemperatureCondition,
    {
      brightnessTemperatureKelvin: [310, 290, 280, 330, 300, 290, 0, 1],
      minimumTemperatureKelvin: [280, 280, 285, 300, 300, 300, 280, 0],
      maximumTemperatureKelvin: [320, 320, 315, 320, 300, 290, 320, 300]
    },
    {temperatureCondition: [25, 75, 100, 0, NaN, NaN, NaN, NaN]}
  );
});

it('GPURasterVegetationHealth weights vegetation, checks both components and rejects bad weights', async () => {
  await checkRasterCell(
    GPURasterVegetationHealth,
    {
      vegetationCondition: [100],
      temperatureCondition: [100],
      vegetationWeight: [0.295]
    },
    {vegetationHealth: [100]},
    0
  );
  await checkRasterCell(
    GPURasterVegetationHealth,
    {
      vegetationCondition: [20, 20, 20, 20, -1, 20, 20, 20, NaN],
      temperatureCondition: [80, 80, 80, 80, 80, 101, 80, 80, 80],
      vegetationWeight: [0.5, 0.75, 0, 1, 0, 1, 1.01, -0.01, 0]
    },
    {vegetationHealth: [50, 35, 80, 20, NaN, NaN, NaN, NaN, NaN]}
  );
});

it('GPURasterThermalEvapotranspiration applies the dry floor and wet cap before scaling reference ET', async () => {
  await checkRasterCell(
    GPURasterThermalEvapotranspiration,
    {
      surfaceTemperatureKelvin: [305, 330, 298, 300, 315, 300, 300, 300, 300, 0],
      hotTemperatureKelvin: [320, 320, 320, 320, 320, 300, 299, 320, 320, 320],
      coldTemperatureKelvin: [300, 300, 300, 300, 300, 300, 300, 300, 300, 300],
      referenceEvapotranspiration: [4, 4, 4, 4, 0, 4, 4, -1, 4, 4],
      referenceCoefficient: [1.2, 1, 1, 1, 1, 1, 1, 1, 0, 1]
    },
    {
      fraction: [0.75, 0, 1.05, 1, 0.25, NaN, NaN, NaN, NaN, NaN],
      actualEvapotranspiration: [3.6, 0, 4.2, 4, 0, NaN, NaN, NaN, NaN, NaN]
    }
  );
});
