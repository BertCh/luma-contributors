// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeBarFrequencies,
  createBarModalModel,
  MATERIALS,
  solveBarLengthForFrequency,
  solveBarUndercutDepthForFrequency,
  solveBarUndercutForPartialRatio,
  solveBarUndercutForPartialRatios
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';
import {expectRelative} from './modal-test-helpers';

const BAR = {
  length: 0.4,
  width: 0.06,
  thickness: 0.02,
  material: MATERIALS['wood-rosewood'],
  modeCount: 3
};
const CUT = {length: 0.6 * BAR.length, depth: 0.008};

describe('marimba undercut tuning', () => {
  test('lowers the fundamental as depth increases and supports a circular arc', () => {
    const uniform = computeBarFrequencies(BAR);
    const shallow = computeBarFrequencies({...BAR, undercut: CUT});
    const deep = computeBarFrequencies({...BAR, undercut: {...CUT, depth: 0.012}});
    const circular = computeBarFrequencies({...BAR, undercut: {...CUT, profile: 'circular'}});
    expect(deep[0]).toBeLessThan(shallow[0]);
    expect(shallow[0]).toBeLessThan(uniform[0]);
    expect(circular[0]).toBeLessThan(uniform[0]);
    expect(Math.abs(deep[1] / deep[0] - shallow[1] / shallow[0])).toBeGreaterThan(0.05);
    expect(createBarModalModel({...BAR, undercut: CUT}).frequencies).toEqual(shallow);
    expect(() => computeBarFrequencies({...BAR, undercut: {...CUT, depth: BAR.thickness}})).toThrow(
      /depth/
    );
    expect(() =>
      computeBarFrequencies({...BAR, undercut: {...CUT, length: 2 * BAR.length}})
    ).toThrow(/length/);
  });

  test('round-trips depth and length against frequencies from assembled beam modes', () => {
    const [frequency] = computeBarFrequencies({...BAR, undercut: CUT});
    expectRelative(
      solveBarUndercutDepthForFrequency({...BAR, undercut: CUT, frequency}),
      CUT.depth,
      1e-6
    );
    const referenceLength = 0.35;
    expectRelative(
      solveBarLengthForFrequency({
        ...BAR,
        length: referenceLength,
        undercut: {...CUT, length: referenceLength * 0.6},
        frequency
      }),
      BAR.length,
      1e-6
    );
  });

  test('tunes a 60% undercut to 1:4 while holding the cut length fixed', () => {
    const {depth, undercutLength} = solveBarUndercutForPartialRatio({
      ...BAR,
      undercut: CUT,
      targetRatio: 4
    });
    expect(undercutLength).toBe(CUT.length);
    expect(depth).toBeLessThan(BAR.thickness * 0.9);
    const [first, second] = computeBarFrequencies({
      ...BAR,
      undercut: {length: undercutLength, depth}
    });
    console.log(
      `Rosewood 60% cut: depth ${(depth * 1000).toFixed(3)} mm, f₂/f₁ ${(second / first).toFixed(6)}`
    );
    expectRelative(second / first, 4, 0.005);
  });

  test.each([
    'parabolic',
    'polynomial'
  ] as const)('fits the first three rosewood partials with a %s undercut', profile => {
    const {depth, undercutLength, achievedRatios} = solveBarUndercutForPartialRatios({
      ...BAR,
      undercut: {...CUT, profile},
      targetRatios: [4, 10]
    });
    const [first, second, third] = computeBarFrequencies({
      ...BAR,
      undercut: {length: undercutLength, depth, profile}
    });
    console.log(
      `${profile} rosewood cut: length ${(undercutLength * 1000).toFixed(3)} mm, depth ${(depth * 1000).toFixed(3)} mm, ratios 1:${(second / first).toFixed(6)}:${(third / first).toFixed(6)}`
    );
    expectRelative(achievedRatios[0], second / first, 1e-6);
    expectRelative(achievedRatios[1], third / first, 1e-6);
    expectRelative(second / first, 4, 0.005);
    if (profile === 'polynomial') {
      expectRelative(third / first, 10, 0.01);
    } else {
      // The parabolic f₂/f₁ = 4 contour peaks at roughly 9.396; quartic relief can reach 10.
      expect(third / first).toBeGreaterThan(9.38);
      expect(third / first).toBeLessThan(9.42);
    }
  }, 30_000);
});
