// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {it} from 'vitest';
import {
  GPURasterDepthInvariantIndex,
  GPURasterDiffuseAttenuation,
  GPURasterOceanChlorophyll,
  GPURasterOpticalBathymetry,
  GPURasterSunGlintCorrection,
  GPURasterWaterTurbidity
} from '../../../src/raster-analysis/water-optics/index';
import {checkRasterCell} from '../raster-cell-test-utils';

it('removes the fitted glint contribution and preserves signed extrapolation residuals', async () => {
  await checkRasterCell(
    GPURasterSunGlintCorrection,
    {
      visible: [0.06, 0.04, 0.01, 0.04, 0.04, 0.04, -1, 0.04],
      nearInfrared: [0.05, 0.01, 0.05, 0, -1, 0.05, 0.05, 0.05],
      minimumNearInfrared: [0.01, 0.01, 0.01, 0.01, 0.01, -1, 0.01, 0.01],
      regressionSlope: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -1]
    },
    {correctedReflectance: [0.04, 0.04, -0.01, 0.045, NaN, NaN, NaN, NaN]},
    1e-6
  );
});

it('takes the ratio of scaled logs before fitting depth and rejects nonpositive logarithms', async () => {
  // With n = 1000 the first blue signal is the square of the green, then vice versa.
  await checkRasterCell(
    GPURasterOpticalBathymetry,
    {
      blue: [0.016, 0.004, 0.016, 0.001, 0.004, 0.004, 0.004, 0.004],
      green: [0.004, 0.016, 0.016, 0.004, 0.001, 0, 0.004, 0.004],
      logScale: [1000, 1000, 1000, 1000, 1000, 1000, 0, 1000],
      depthScale: [10, 10, 10, 10, 10, 10, 10, 0],
      zeroDepthOffset: [7, 7, 7, 7, 7, 7, 7, 7]
    },
    {
      logRatio: [2, 0.5, 1, NaN, NaN, NaN, NaN, NaN],
      depth: [13, -2, 3, NaN, NaN, NaN, NaN, NaN]
    }
  );
});

it('eliminates differential attenuation over the same substrate and separates a darker one', async () => {
  // Removing the unequal deep baselines gives (0.08,0.20), (0.02,0.10) and (0.01,0.10).
  // The first signal attenuates fourfold where the second halves. A darker bed halves it again.
  await checkRasterCell(
    GPURasterDepthInvariantIndex,
    {
      firstReflectance: [0.09, 0.03, 0.02, 0.01, 0.03, 0.03, 0.03],
      secondReflectance: [0.22, 0.12, 0.12, 0.12, 0.01, 0.12, 0.12],
      firstDeepWater: [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, -1],
      secondDeepWater: [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
      attenuationRatio: [2, 2, 2, 2, 2, 0, 2]
    },
    {depthInvariantIndex: [Math.LN2, Math.LN2, 0, NaN, NaN, NaN, NaN]}
  );
});

it('blends turbidity at the midpoint and avoids the unused red pole in the infrared regime', async () => {
  const saturation = Math.fround(0.2112);
  const below = saturation - 2 ** -26;
  const expected = (3078.9 * below) / (1 - below / saturation);
  await checkRasterCell(
    GPURasterWaterTurbidity,
    {
      redReflectance: [0.08],
      nearInfraredReflectance: [below]
    },
    {turbidity: [expected]},
    expected * 1e-6
  );
  // Direct double-precision evaluation of the Dogliotti two-band switch at each breakpoint.
  await checkRasterCell(
    GPURasterWaterTurbidity,
    {
      redReflectance: [0, 0.05, 0.06, 0.07, 0.1641, 0.07, 0.06, -1, 0.05],
      nearInfraredReflectance: [0, 0.01, 0.01, 0.01, 0.01, 0.2112, 0.22, 0, -1]
    },
    {turbidity: [0, 16.402809, 26.946726, 32.319268, 32.319268, NaN, NaN, NaN, NaN]}
  );
});

it('selects the larger blue reflectance for OC3M and preserves the ratio under scaling', async () => {
  // Brewin et al. MODIS-Aqua polynomial in double precision for ratios 1, 2, 2, 0.5.
  await checkRasterCell(
    GPURasterOceanChlorophyll,
    {
      reflectance443: [0.004, 0.01, 0.008, 0.002, 0, 0.01, 0.01],
      reflectance488: [0.005, 0.004, 0.02, 0.0025, 0.02, -0.01, 0.02],
      reflectance547: [0.005, 0.005, 0.01, 0.005, 0.005, 0.01, 0]
    },
    {chlorophyll: [1.747430855, 0.371629868, 0.371629868, 16.636343871, NaN, NaN, NaN]}
  );
});

it('recovers SeaWiFS attenuation and 1% penetration depths on both sides of unity', async () => {
  // NASA Appendix B, ratios 0.5, 1 and 2. At unity all but the intercept and water term vanish.
  await checkRasterCell(
    GPURasterDiffuseAttenuation,
    {
      reflectance490: [0.0025, 0.005, 0.01, 0, 0.01, NaN],
      reflectance555: [0.005, 0.005, 0.005, 0.005, -1, 0.01]
    },
    {
      attenuation490: [0.859306303, 0.157366723, 0.065910103, NaN, NaN, NaN],
      onePercentDepth: [5.35917189, 29.2639391, 69.8704745, NaN, NaN, NaN]
    }
  );
});
