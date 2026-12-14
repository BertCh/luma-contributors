// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {it} from 'vitest';
import {
  GPURasterOpenChannelFlow,
  GPURasterManningBedShear,
  GPURasterGrainSettling,
  GPURasterGrainMobility,
  GPURasterPlaneBedLoad,
  GPURasterRouseProfile
} from '../../../src/raster-analysis/river-hydraulics/index';
import {checkRasterCell} from '../raster-cell-test-utils';

it('distinguishes critical rectangular flow, still water and a dry bed', async () => {
  // At critical flow, specific energy = 3 depth / 2 irrespective of discharge.
  await checkRasterCell(
    GPURasterOpenChannelFlow,
    {
      depth: [1, 4, 2, 0, -1, 1],
      speed: [1, Math.sqrt(4 * 9.81), 0, 0, 1, -1]
    },
    {
      unitDischarge: [1, 8 * Math.sqrt(9.81), 0, NaN, NaN, NaN],
      froudeNumber: [0.319275428, 1, 0, NaN, NaN, NaN],
      specificEnergy: [1.0509684, 6, 2, NaN, NaN, NaN]
    }
  );
});

it('uses depth to the four-thirds power for Manning slope and a first power for the stress conversion', async () => {
  // Eight times the depth and twice the speed mean a quarter of the slope and twice the stress.
  await checkRasterCell(
    GPURasterManningBedShear,
    {
      depth: [1, 8, 1, 1, 0, 1, 1, 1],
      speed: [1, 2, 0, 2, 1, -1, 1, 1],
      roughness: [0.03, 0.03, 0.03, 0, 0.03, 0.03, -0.03, 0.03],
      waterDensity: [1000, 1000, 1000, 1000, 1000, 1000, 1000, 0]
    },
    {
      frictionSlope: [0.0009, 0.000225, 0, 0, NaN, NaN, NaN, NaN],
      shearVelocity: [0.093962759, 0.132883408, 0, 0, NaN, NaN, NaN, NaN],
      bedShearStress: [8.829, 17.658, 0, 0, NaN, NaN, NaN, NaN]
    },
    1e-5
  );
});

it('matches the direct double-precision Soulsby formula and rejects buoyant particles', async () => {
  // Constants from D* = d cbrt(Rg/ν²), ws = (ν/d)(sqrt(10.36² + 1.049 D*³) - 10.36).
  await checkRasterCell(
    GPURasterGrainSettling,
    {
      grainDiameter: [0.0001, 0.0005, 0.005, 0, 0.005, 0.005, 0.005, 0.005],
      sedimentDensity: [2650, 2650, 2650, 2650, 1000, 900, 2650, 2650],
      waterDensity: [1000, 1000, 1000, 1000, 1000, 1000, 0, 1000],
      kinematicViscosity: [1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 0]
    },
    {
      dimensionlessDiameter: [2.52959494, 12.6479747, 126.479747, NaN, NaN, NaN, NaN, NaN],
      settlingVelocity: [0.007894053, 0.073721186, 0.289308311, NaN, NaN, NaN, NaN, NaN]
    }
  );
  // Numerical stress case only. A direct float32 square-root difference loses precision here.
  await checkRasterCell(
    GPURasterGrainSettling,
    {
      grainDiameter: [1e-6],
      sedimentDensity: [2650],
      waterDensity: [1000],
      kinematicViscosity: [1e-6]
    },
    {dimensionlessDiameter: [0.0252959494], settlingVelocity: [8.1948059e-7]},
    3e-8
  );
});

it('separates imposed grain shear from the nonmonotone Soulsby–Whitehouse threshold', async () => {
  await checkRasterCell(
    GPURasterGrainMobility,
    {
      dimensionlessDiameter: [1, 10, 100, 126.479747, 0, 10, 10, 10, 10],
      grainDiameter: [0.005, 0.005, 0.005, 0.005, 0.005, 0, 0.005, 0.005, 0.005],
      sedimentDensity: [2650, 2650, 2650, 2650, 2650, 2650, 1000, 2650, 2650],
      waterDensity: [1000, 1000, 1000, 1000, 1000, 1000, 1000, 0, 1000],
      bedShearStress: [0, 80.9325, 8.09325, 8.829, 1, 1, 1, 1, -1]
    },
    {
      shieldsParameter: [0, 1, 0.1, 0.109090909, NaN, NaN, NaN, NaN, NaN],
      criticalShieldsParameter: [
        0.13745271,
        0.033046732,
        0.050035898,
        0.052580642,
        NaN,
        NaN,
        NaN,
        NaN,
        NaN
      ]
    },
    1e-6
  );
});

it('uses the Wong–Parker plane-bed fit and converts Einstein number to solids volume per width', async () => {
  // Excess Shields stress 0.25 gives 3.97 / 8. The next cell uses the same bed and
  // the 8.829 Pa stress from the Manning case. The bed-load fit has its own cutoff.
  await checkRasterCell(
    GPURasterPlaneBedLoad,
    {
      shieldsParameter: [0.2995, 0.109090909, 0.0495, 0.048, -1, 1, 1, 1],
      grainDiameter: [0.005, 0.005, 0.005, 0.005, 0.005, 0, 0.005, 0.005],
      sedimentDensity: [2650, 2650, 2650, 2650, 2650, 2650, 1000, 2650],
      waterDensity: [1000, 1000, 1000, 1000, 1000, 1000, 1000, 0]
    },
    {
      dimensionlessBedLoad: [0.49625, 0.057751135, 0, 0, NaN, NaN, NaN, NaN],
      unitBedLoad: [0.000705882, 0.000082147056, 0, 0, NaN, NaN, NaN, NaN]
    },
    2e-7
  );
});

it('recovers analytic Rouse profiles at the reference level and halfway up the water column', async () => {
  // Reference height h/4 gives the base 1/3 at mid-depth. Doubling the fall speed squares it.
  await checkRasterCell(
    GPURasterRouseProfile,
    {
      depth: [4, 4, 4, 4, 4, 4, 4, 4, 4],
      shearVelocity: [0.1, 0.1, 0.1, 0, 0.1, 0.1, 0.1, 0.1, 0.1],
      settlingVelocity: [0.04, 0.04, 0.08, 0.04, 0, 0.04, 0.04, 0.04, 0.04],
      referenceHeight: [1, 1, 1, 1, 1, 0, 2, 1, 1],
      sampleHeight: [1, 2, 2, 2, 2, 2, 1, 4, 5]
    },
    {
      rouseNumber: [1, 1, 2, NaN, NaN, NaN, NaN, NaN, NaN],
      concentrationRatio: [1, 1 / 3, 1 / 9, NaN, NaN, NaN, NaN, NaN, NaN]
    },
    1e-6
  );
});
