// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeBesselJ,
  computeBesselJDerivative,
  computeBesselJZeros,
  computeModifiedBesselI,
  computeModifiedBesselIDerivative,
  findRootsByScanning
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';
import {computeBesselY} from '../../src/modal-analysis/special-functions';
import {expectRelative} from './modal-test-helpers';

describe('Bessel functions', () => {
  test('matches the low-order values and the origin derivatives', () => {
    expect(Math.abs(computeBesselJ(0, 2.404825557695773))).toBeLessThan(1e-12);
    expectRelative(computeBesselJ(1, 1), 0.44005058574493355, 1e-12);
    expectRelative(computeModifiedBesselI(0, 1), 1.2660658777520082, 1e-12);
    expect(computeBesselJDerivative(0, 0)).toBeCloseTo(0, 15);
    expect(computeBesselJDerivative(1, 0)).toBe(0.5);
    expect(computeModifiedBesselIDerivative(1, 0)).toBe(0.5);
  });

  test.each([
    // Abramowitz & Stegun, table 9.1.
    [0.1, -1.5342386514, -6.4589510947],
    [1, 0.0882569642, -0.7812128213],
    [5, -0.3085176252, 0.1478631434],
    [10, 0.0556711673, 0.2490154242],
    // Independent libm values on either side of the asymptotic switch and at large x.
    [11.999, -0.22529430160059624, -0.056878701713684074],
    [12, -0.22523731263436145, -0.05709921826089653],
    [100, -0.07724431336508317, -0.020372312002759792]
  ])('matches second-kind Bessel references at x = %d', (argument, orderZero, orderOne) => {
    expectRelative(computeBesselY(0, argument), orderZero, 1e-7);
    expectRelative(computeBesselY(1, argument), orderOne, 1e-7);
  });

  test.each([
    [
      12, 0.125, 7.414685682839851e-24, 7.419142962949105e-24, 7.117741772601739e-22,
      7.122733926341377e-22
    ],
    [12, 60, -0.07781225695244517, 1.764592277709259e24, 0.0683757778694688, 1.7853515341329268e24],
    [4, 37.5, 0.09340280779702638, 1017602069089646.1, 0.08959656095204246, 1009873278148934.6],
    [0, 60, -0.09147180408906187, 5.894077055609801e24, -0.046598383758166315, 5.844751588390468e24]
  ])('matches high-precision series references for order %i at x = %d', (order, argument, ordinary, modified, ordinaryDerivative, modifiedDerivative) => {
    expectRelative(computeBesselJ(order, argument), ordinary, 1e-12);
    expectRelative(computeModifiedBesselI(order, argument), modified, 1e-12);
    expectRelative(computeBesselJDerivative(order, argument), ordinaryDerivative, 1e-12);
    expectRelative(computeModifiedBesselIDerivative(order, argument), modifiedDerivative, 1e-12);
  });

  test('locates the first positive roots in order', () => {
    const roots = computeBesselJZeros(0, 2);
    expect(Math.abs(roots[0] - 2.404825557695773)).toBeLessThan(1e-12);
    expect(Math.abs(roots[1] - 5.520078110286311)).toBeLessThan(1e-12);
    expect(Math.abs(computeBesselJZeros(1, 1)[0] - 3.8317059702075125)).toBeLessThan(1e-12);
    expect(Math.abs(computeBesselJZeros(2, 1)[0] - 5.135622301840683)).toBeLessThan(1e-12);
    expect(computeBesselJZeros(0, 0)).toHaveLength(0);
  });

  test('scans endpoint zeros and an interior sign change without duplicates', () => {
    const roots = findRootsByScanning(x => x * (x - Math.SQRT2) * (x - 3), 0, 3, 0.25, 6);
    expect(roots).toHaveLength(3);
    expect(roots[0]).toBe(0);
    expect(Math.abs(roots[1] - Math.SQRT2)).toBeLessThan(1e-12);
    expect(roots[2]).toBe(3);
  });
});
