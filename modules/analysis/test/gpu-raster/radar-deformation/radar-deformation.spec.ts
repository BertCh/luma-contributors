// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {it} from 'vitest';
import {
  GPURasterEastUpDecomposition,
  GPURasterEastUpObservation,
  GPURasterInterferometricPrecision,
  GPURasterLineOfSightProjection,
  GPURasterPhaseClosure,
  GPURasterPhaseDisplacement
} from '../../../src/raster-analysis/radar-deformation';
import {checkRasterCell} from '../raster-cell-test-utils';

it('GPURasterPhaseClosure separates signed integer cycles from the principal residual', async () => {
  // Yunjun et al. (2019) equations 8–9, with the branch cut at positive pi.
  const period = 2 * Math.PI;
  await checkRasterCell(
    GPURasterPhaseClosure,
    {
      firstToSecondPhase: [1, 3, period + 1, 1, Math.PI, -Math.PI, 65537, 0, 0],
      secondToThirdPhase: [2, 3, 2, 2, 0, 0, 0, -65537, 0],
      firstToThirdPhase: [3, -0.5, 2.75, 2 * period + 3.5, 0, 0, 0, 0, 65537]
    },
    {
      wrappedClosure: [0, 6.5 - period, 0.25, -0.5, -Math.PI, -Math.PI, NaN, NaN, NaN],
      closureCycles: [0, 1, 1, -2, 1, 0, NaN, NaN, NaN]
    }
  );
});

it('GPURasterPhaseClosure preserves small residuals across cancelling large edge phases', async () => {
  // Straight float32 accumulation loses the first value and crosses
  // the branch cut in the second case. Test both edge orders.
  const aboveCut = Math.PI + 0.001;
  await checkRasterCell(
    GPURasterPhaseClosure,
    {
      firstToSecondPhase: [65536, 65536, 0.003, aboveCut],
      secondToThirdPhase: [0.003, aboveCut, 65536, 65536],
      firstToThirdPhase: [65536, 65536, 65536, 65536]
    },
    {
      wrappedClosure: [0.003, -Math.PI + 0.001, 0.003, -Math.PI + 0.001],
      closureCycles: [0, 1, 0, 1]
    },
    1e-6
  );
});

it('GPURasterInterferometricPrecision uses independent looks and the half-wavelength fringe scale', async () => {
  // ESA TM-19 part C eq. 1.18: magnitude 4/5 leaves a 3/5 numerator.
  // Eight independent looks yield 3/16 radian, 32 looks halve that value.
  await checkRasterCell(
    GPURasterInterferometricPrecision,
    {
      magnitude: [0.8, 0.8, 0.5, 1, 0, -0.1, 1.1, 1, 0.8],
      independentLooks: [8, 32, 12.5, 8, 8, 8, 8, 4, 8],
      wavelength: [0.056, 0.056, 0.24, 0.056, 0.056, 0.056, 0.056, 0.056, 0]
    },
    {
      phaseStandardDeviation: [3 / 16, 3 / 32, Math.sqrt(3) / 5, 0, NaN, NaN, NaN, NaN, NaN],
      displacementStandardDeviation: [
        0.00083556345,
        0.00041778173,
        0.00661594675,
        0,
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

it('GPURasterPhaseDisplacement applies the phase reference, modeled difference and toward-sensor sign', async () => {
  // A residual +2π is one fringe away from the sensor. The third
  // case isolates the subtraction order with nonzero reference and model.
  await checkRasterCell(
    GPURasterPhaseDisplacement,
    {
      unwrappedPhase: [2 * Math.PI, -Math.PI, Math.PI + 3, 9, 0, 0],
      referencePhase: [0, 0, 5, 12, 0, 0],
      modeledPhase: [0, 0, -2, -3, 0, 0],
      wavelength: [0.056, 0.056, 0.24, 0.24, 0, -1]
    },
    {
      lineOfSightDisplacement: [-0.028, 0.014, -0.06, 0, NaN, NaN]
    },
    1e-6
  );
});

// For east=2, north=3, up=4 and a 45° incidence, the bearings 45°
// and 315° have unit vectors (±1/2, 1/2, 1/√2). These known vectors
// give independent inputs for all three geometry stages below.
const FIRST_OBSERVATION = 2.5 + 2 * Math.SQRT2;
const SECOND_OBSERVATION = 0.5 + 2 * Math.SQRT2;

it('GPURasterLineOfSightProjection resolves cardinal and oblique directions from ground toward sensor', async () => {
  await checkRasterCell(
    GPURasterLineOfSightProjection,
    {
      eastDisplacement: [2, 2, 2, 2, 2, 2, 2, 2, 2],
      northDisplacement: [3, 3, 3, 3, 3, 3, 3, 3, 3],
      upDisplacement: [4, 4, 4, 4, 4, 4, 4, 4, 4],
      incidenceDegrees: [45, 45, 0, 90, 90, 90, 90, -1, 30],
      sensorAzimuthDegrees: [45, 315, 42, 90, 180, 270, 360, 0, 361]
    },
    {
      lineOfSightDisplacement: [FIRST_OBSERVATION, SECOND_OBSERVATION, 4, 2, -3, -2, 3, NaN, NaN]
    }
  );
});

it('GPURasterEastUpObservation removes known north motion before normalization and rejects grazing views', async () => {
  await checkRasterCell(
    GPURasterEastUpObservation,
    {
      lineOfSightDisplacement: [FIRST_OBSERVATION, SECOND_OBSERVATION, 7, 1, 1, 1, 1],
      northDisplacement: [3, 3, 10, 0, 0, 0, 0],
      incidenceDegrees: [45, 45, 0, 89.9, 90, 91, 0],
      sensorAzimuthDegrees: [45, 315, 0, 90, 90, 90, -1]
    },
    {
      eastCoefficient: [Math.SQRT1_2, -Math.SQRT1_2, 0, NaN, NaN, NaN, NaN],
      adjustedDisplacement: [4 + Math.SQRT2, 4 - Math.SQRT2, 7, NaN, NaN, NaN, NaN]
    }
  );
});

it('GPURasterEastUpDecomposition recovers a known vector and rejects poorly separated rows by angle', async () => {
  // The last pair 99 and 100 differs by one, but the row directions
  // are nearly parallel. An absolute determinant threshold would accept it.
  await checkRasterCell(
    GPURasterEastUpDecomposition,
    {
      firstEastCoefficient: [Math.SQRT1_2, -1, 2, 0, 0, 101, 99],
      firstAdjustedDisplacement: [4 + Math.SQRT2, 2, 8, 0, 0, 1, 1],
      secondEastCoefficient: [-Math.SQRT1_2, 1, 0, 0, 0.005, 0, 100],
      secondAdjustedDisplacement: [4 - Math.SQRT2, 6, 4, 1, 1, 1, 1]
    },
    {
      eastDisplacement: [2, 2, 2, NaN, NaN, NaN, NaN],
      upDisplacement: [4, 4, 4, NaN, NaN, NaN, NaN],
      geometrySeparation: [(2 * Math.SQRT2) / 3, 1, 2 / Math.sqrt(5), NaN, NaN, NaN, NaN]
    }
  );
});
