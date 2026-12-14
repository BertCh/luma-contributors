// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {test} from 'vitest';
import {computeAxisymmetricRadiation} from '../../src/modal-analysis/finite-element/axisymmetric-surface';
import {expectRelative} from './modal-test-helpers';

test.each([
  [2, 0.2],
  [2, 2],
  [3, 2]
])('order %i at ka=%s matches direct cylindrical-surface radiation', (order, sizeParameter) => {
  const radius = 0.24;
  const height = 0.2;
  const density = 1.204;
  const speed = 343;
  const waveNumber = sizeParameter / radius;
  const angularFrequency = waveNumber * speed;
  const frequencies = Float64Array.of(angularFrequency / (2 * Math.PI));
  // Unit radial meridian shape on a single quadratic cylindrical side, oriented outward.
  const section = {
    nodePositions: Float64Array.of(radius, 0, radius, height / 2, radius, height),
    boundaryEdges: Uint32Array.of(0, 1, 2),
    elements: new Uint32Array(0),
    meridianSamples: new Float64Array(0)
  };
  const mode = {
    frequency: frequencies[0],
    circumferentialOrder: order,
    orientation: 'cosine' as const,
    displacements: Float64Array.of(1, 0, 0, 1, 0, 0, 1, 0, 0)
  };
  const {radiationWeights, radiationDamping} = computeAxisymmetricRadiation(
    section,
    [mode],
    frequencies
  );
  // Midpoint quadrature of ∫uₙ exp(−ik n·x) dS, with the uniform axial
  // integral done analytically on this straight side. The squared azimuthal
  // pattern averages to 1/2 for either orientation.
  const directionCount = 512;
  const angleCount = 192;
  let meanSquare = 0;
  for (let directionIndex = 0; directionIndex < directionCount; directionIndex++) {
    const cosine = (directionIndex + 0.5) / directionCount;
    const projectedPhase = sizeParameter * Math.sqrt(1 - cosine ** 2);
    const axialPhase = (waveNumber * cosine * height) / 2;
    let real = 0;
    let imaginary = 0;
    for (let angleIndex = 0; angleIndex < angleCount; angleIndex++) {
      const angle = (2 * Math.PI * (angleIndex + 0.5)) / angleCount;
      const shape = Math.cos(order * angle);
      const phase = projectedPhase * Math.cos(angle);
      real += shape * Math.cos(phase);
      imaginary += shape * Math.sin(phase);
    }
    const axialIntegral = (height * Math.sin(axialPhase)) / axialPhase;
    const surfaceScale = (2 * Math.PI * radius * axialIntegral) / angleCount;
    meanSquare += ((real ** 2 + imaginary ** 2) * surfaceScale ** 2) / (2 * directionCount);
  }
  const pressurePerVelocity =
    ((density * angularFrequency) / (4 * Math.PI)) * Math.sqrt(meanSquare);
  const radiatedPower =
    (4 * Math.PI * (angularFrequency * pressurePerVelocity) ** 2) / (2 * density * speed);
  const energy = angularFrequency ** 2 / 2;
  const damping = radiatedPower / (2 * energy * angularFrequency);
  console.log(
    'axisymmetric gain and damping',
    radiationWeights[0],
    pressurePerVelocity,
    radiationDamping[0],
    damping
  );
  // About 20x the worst quadrature error. This excludes the clipped
  // ka power law, omitted multipole prefactors, and zero radiation loss.
  expectRelative(radiationWeights[0], pressurePerVelocity, 2e-8);
  expectRelative(radiationDamping[0], damping, 2e-8);
});
