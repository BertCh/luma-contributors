// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {it} from 'vitest';
import {
  GPURasterDailyExtraterrestrialRadiation,
  GPURasterDailyNetRadiation,
  GPURasterDailySolarRadiation,
  GPURasterDailyVaporPressure,
  GPURasterHargreaves,
  GPURasterPenmanMonteith
} from '../../../src/raster-analysis/hydroclimate/index';
import {checkRasterCell} from '../raster-cell-test-utils';

// Worked cases from https://www.fao.org/4/X0490E/x0490e07.htm and x0490e08.htm.
// Constants below evaluate the FAO-56 equations at full precision instead of
// rounding intermediate terms as the printed examples do.
it('GPURasterDailyVaporPressure pairs opposite extrema in FAO-56 examples 5 and 18', async () => {
  await checkRasterCell(
    GPURasterDailyVaporPressure,
    {
      minimumTemperature: [18, 12.3, 0, 0, 11, 0, 0, 0, -101],
      maximumTemperature: [25, 21.5, 0, 0, 10, 5, 5, 5, 0],
      minimumRelativeHumidity: [54, 63, 100, 0, 50, -1, 0, 60, 50],
      maximumRelativeHumidity: [82, 84, 100, 0, 50, 90, 101, 50, 50]
    },
    {
      actualVaporPressure: [1.701536, 1.408624, 0.6108, 0, NaN, NaN, NaN, NaN, NaN],
      vaporPressureDeficit: [0.914348, 0.588862, 0, 0.6108, NaN, NaN, NaN, NaN, NaN]
    }
  );
});

it('GPURasterDailyExtraterrestrialRadiation handles FAO-56 examples 8 and 18, solstices and day 366', async () => {
  await checkRasterCell(
    GPURasterDailyExtraterrestrialRadiation,
    {
      latitudeDegrees: [-20, 50.8, 90, -90, 90, -90, 0, 91, 45, 45, 45],
      dayOfYear: [246, 187, 172, 172, 355, 355, 366, 10, 0, 367, 4.5]
    },
    {
      extraterrestrialRadiation: [
        32.193996,
        41.088376,
        45.435055,
        0,
        0,
        48.484518,
        35.746026,
        NaN,
        NaN,
        NaN,
        NaN
      ],
      daylightHours: [11.665592, 16.104612, 24, 0, 0, 24, 12, NaN, NaN, NaN, NaN]
    },
    0.002
  );
});

it('GPURasterDailySolarRadiation separates sunshine from elevation and handles polar night', async () => {
  await checkRasterCell(
    GPURasterDailySolarRadiation,
    {
      extraterrestrialRadiation: [40, 40, 40, 0, 1, 30, 30, 30, -1, 30],
      daylightHours: [12, 12, 12, 0, 0, 12, 12, 25, 12, 12],
      sunshineHours: [0, 6, 12, 0, 0, -1, 13, 15, 6, 6],
      elevation: [0, 1000, -500, 0, 0, 0, 0, 0, 0, 9001]
    },
    {
      solarRadiation: [10, 20, 30, 0, NaN, NaN, NaN, NaN, NaN, NaN],
      clearSkyRadiation: [30, 30.8, 29.6, 0, NaN, NaN, NaN, NaN, NaN, NaN]
    }
  );
});

it('GPURasterDailyNetRadiation matches Rio in FAO-56 examples 11–12 and caps the cloud ratio only', async () => {
  await checkRasterCell(
    GPURasterDailyNetRadiation,
    {
      minimumTemperature: [19.1, 0, 0, 0, 0, 0, 10],
      maximumTemperature: [25.1, 0, 0, 0, 0, 0, 9],
      actualVaporPressure: [2.1, 0, 0, -1, 0, 0, 1],
      solarRadiation: [14.5, 16, 0, 1, -1, 0, 1],
      clearSkyRadiation: [18.8, 12, 12, 12, 12, 0, 12]
    },
    {
      netRadiation: [7.630965, 3.038691, 3.248458, NaN, NaN, NaN, NaN],
      netLongwaveRadiation: [3.534035, 9.281309, -3.248458, NaN, NaN, NaN, NaN]
    }
  );
});

it('GPURasterPenmanMonteith matches Uccle in FAO-56 example 18, floors calm winds and retains signed ET', async () => {
  await checkRasterCell(
    GPURasterPenmanMonteith,
    {
      minimumTemperature: [12.3, 10, 10, 10, 10, 10, 10, 10],
      maximumTemperature: [21.5, 20, 20, 20, 20, 20, 20, 101],
      vaporPressureDeficit: [0.589, 1, 1, 0, -1, 1, 1, 1],
      netRadiation: [13.28, 10, 10, -5, 10, 10, 10, 10],
      windSpeedAtTwoMeters: [2.078, 0, 0.5, 0.5, 1, -1, 1, 1],
      elevation: [100, 1500, 1500, 1500, 0, 0, -501, 0]
    },
    {
      referenceEvapotranspiration: [3.87989, 3.049904, 3.049904, -1.274333, NaN, NaN, NaN, NaN]
    }
  );
});

it('GPURasterHargreaves uses equivalent evaporation and preserves zero daily range', async () => {
  await checkRasterCell(
    GPURasterHargreaves,
    {
      minimumTemperature: [12.3, 10, -25, 15, 10, 10, 20],
      maximumTemperature: [21.5, 26, -21, 15, 26, 26, 10],
      extraterrestrialRadiation: [41.09, 30, 5, 30, 0, -1, 30]
    },
    {
      referenceEvapotranspiration: [4.058332, 4.031366, -0.048797, 0, 0, NaN, NaN]
    }
  );
});
