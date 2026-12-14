// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {it} from 'vitest';
import {
  GPURasterCropWaterStress,
  GPURasterIrrigationDemand,
  GPURasterPrecipitationPhase,
  GPURasterRootZoneBalance,
  GPURasterRootZoneCapacity,
  GPURasterSnowBalance
} from '../../../src/raster-analysis/hydroclimate/index';
import {checkRasterCell} from '../raster-cell-test-utils';

it('partitions water at both thresholds and an asymmetric point within the transition', async () => {
  await checkRasterCell(
    GPURasterPrecipitationPhase,
    {
      precipitation: [20, 20, 20, 20, 20, 0, 20, 20, -1],
      temperature: [-8, -1, 0, 3, 9, 2, 1, 1, 1],
      snowThreshold: [-1, -1, -1, -1, -1, 0, 1, 2, -1],
      rainThreshold: [3, 3, 3, 3, 3, 4, 1, 1, 3]
    },
    {
      snowfall: [20, 20, 15, 0, 0, 0, NaN, NaN, NaN],
      rainfall: [0, 0, 5, 20, 20, 0, NaN, NaN, NaN]
    }
  );
});

it('adds fresh snowfall before melting and caps melt at the available snow', async () => {
  await checkRasterCell(
    GPURasterSnowBalance,
    {
      previousSnow: [3, 3, 3, 3, 0, 1, -1, 1, 1],
      snowfall: [2, 2, 2, 2, 0, 1, 1, -1, 1],
      temperature: [-2, 1, 3, 4, 9, 4, 1, 1, 1],
      meltThreshold: [1, 1, 1, 1, 1, 0, 0, 0, 0],
      meltFactor: [2, 2, 2, 2, 2, 0, 1, 1, -1]
    },
    {
      snowWaterEquivalent: [5, 5, 1, 0, 0, 2, NaN, NaN, NaN],
      melt: [0, 0, 4, 5, 0, 0, NaN, NaN, NaN]
    }
  );
});

it('converts volumetric fractions and metres to mm for FAO-56 example 37', async () => {
  await checkRasterCell(
    GPURasterRootZoneCapacity,
    {
      fieldCapacity: [0.32, 1, 0.2, 0.1, 1.1, 0.3, 0.3, 0.3, 0.3],
      wiltingPoint: [0.12, 0, 0.2, 0.2, 0, -0.1, 0, 0, 0],
      rootDepth: [0.8, 0.5, 1, 1, 1, 1, 0, 1, 1],
      depletionFraction: [0.4, 0, 0.5, 0.5, 0.5, 0.5, 0.5, -0.1, 1]
    },
    {
      totalAvailableWater: [160, 500, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
      readilyAvailableWater: [64, 0, NaN, NaN, NaN, NaN, NaN, NaN, NaN]
    }
  );
});

it('reproduces FAO-56 example 37 days 1–3 and both endpoints of the stress range', async () => {
  await checkRasterCell(
    GPURasterCropWaterStress,
    {
      totalAvailableWater: [160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160],
      readilyAvailableWater: [64, 64, 64, 64, 64, 160, -1, 64, 64, 64, 64],
      depletion: [55, 61, 67, 64, 160, 55, 55, -1, 161, 55, 55],
      cropCoefficient: [1.2, 1.2, 1.2, 1, 1, 1, 1, 1, 1, -1, 1],
      referenceEvapotranspiration: [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, -1]
    },
    {
      stressCoefficient: [1, 1, 93 / 96, 1, 0, NaN, NaN, NaN, NaN, NaN, NaN],
      cropEvapotranspiration: [6, 6, 5.8125, 5, 0, NaN, NaN, NaN, NaN, NaN, NaN]
    }
  );
});

it('drains after demand, limits extraction and preserves small deficits in deep storage', async () => {
  await checkRasterCell(
    GPURasterRootZoneBalance,
    {
      totalAvailableWater: [100, 100, 100, 100, 160, 1e8, 0, 10, 10, 10, 10],
      previousDepletion: [8, 99, 100, 10, 67, 1, 0, -1, 11, 1, 1],
      wetting: [20, 0, 2, 12, 0, 0, 0, 0, 0, -1, 0],
      evapotranspirationDemand: [3, 3, 3, 2, 5.8125, 0.5, 0, 0, 0, 0, -1]
    },
    {
      depletion: [0, 100, 100, 0, 72.8125, 1.5, NaN, NaN, NaN, NaN, NaN],
      deepPercolation: [9, 0, 0, 0, 0, 0, NaN, NaN, NaN, NaN, NaN],
      actualEvapotranspiration: [3, 1, 2, 2, 5.8125, 0.5, NaN, NaN, NaN, NaN, NaN]
    }
  );
});

it('triggers a full refill at equality and accounts for efficiency only in gross depth', async () => {
  await checkRasterCell(
    GPURasterIrrigationDemand,
    {
      depletion: [26, 27, 35, 0, 27, 27, -1, 1, 1],
      readilyAvailableWater: [27, 27, 27, 0, 27, 27, 0, -1, 1],
      efficiency: [0.75, 0.75, 1, 1, 0, 1.01, 1, 1, NaN]
    },
    {
      netIrrigation: [0, 27, 35, 0, NaN, NaN, NaN, NaN, NaN],
      grossIrrigation: [0, 36, 35, 0, NaN, NaN, NaN, NaN, NaN]
    }
  );
});

it('rejects both outputs when only gross irrigation overflows float32', async () => {
  await checkRasterCell(
    GPURasterIrrigationDemand,
    {depletion: [3e38], readilyAvailableWater: [1], efficiency: [0.5]},
    {netIrrigation: [NaN], grossIrrigation: [NaN]}
  );
});
