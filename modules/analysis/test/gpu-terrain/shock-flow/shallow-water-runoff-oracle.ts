// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const GRAVITY = 9.81;

export function getStillWaterDepth(
  elevation: readonly number[],
  level: number,
  validity?: readonly number[]
): number[] {
  return elevation.map((bed, index) =>
    Number.isFinite(bed) && (validity === undefined || validity[index] !== 0)
      ? Math.max(0, level - bed)
      : 0
  );
}

/**
 * The first-order first update for two equal cells, closed walls, one wet and one exactly dry.
 * At the internal wet/dry interface the Riemann bounds are -c and 2c. Substitution in the
 * HLL normal flux gives mass 2ch/3 and pressure 2p/3. Each wall contributes its own pressure.
 */
export function getClosedDryFrontStep(reservoirDepth: number, spacing: number, timeStep: number) {
  const celerity = Math.sqrt(GRAVITY * reservoirDepth);
  const pressure = (GRAVITY * reservoirDepth ** 2) / 2;
  const unitDischarge = (2 * celerity * reservoirDepth) / 3;
  const movedDepth = (timeStep / spacing) * unitDischarge;
  return {
    depth: [reservoirDepth - movedDepth, movedDepth],
    normalMomentum: [
      (timeStep * pressure) / (3 * spacing),
      (2 * timeStep * pressure) / (3 * spacing)
    ],
    unitDischarge
  };
}

/**
 * First trial at a selected column face of a flat lake with constant depth and linearly
 * increasing column velocity. Both exact linear edge reconstructions have the same depth
 * and normal velocity at t=0. A half-step gives a common depth but two distinct momenta.
 */
export function getLinearVelocityFaceDischarge(timeStep: number): number {
  // h=2, dx=1, column velocity increment 1/4. Selected cells have velocities 1/4 and 1/2.
  const depth = 2 * (1 - timeStep / 8);
  const initialEdgeMomentum = 3 / 4;
  const firstMomentum = initialEdgeMomentum - timeStep / 8;
  const secondMomentum = initialEdgeMomentum - timeStep / 4;
  const normalFirst = firstMomentum / depth;
  const normalSecond = secondMomentum / depth;
  const celerity = Math.sqrt(GRAVITY * depth);
  const leftSignal = normalSecond - celerity;
  const rightSignal = normalFirst + celerity;
  // The jump in depth is zero, so the mass term is just this weighted mean of momenta.
  return (rightSignal * firstMomentum - leftSignal * secondMomentum) / (rightSignal - leftSignal);
}

/** Integral averages over a cell of the inviscid Ritter solution (SWASHES, §4.1.2). */
export function getRitterCellAverage(
  west: number,
  east: number,
  time: number,
  reservoirDepth: number
): {depth: number; momentum: number} {
  const celerity = Math.sqrt(GRAVITY * reservoirDepth);
  const waveLength = celerity * time;
  const upstreamLength = Math.max(0, Math.min(-waveLength, east) - west);
  const fanStart = Math.max(west, -waveLength);
  const fanEnd = Math.min(east, 2 * waveLength);
  let depthIntegral = upstreamLength * reservoirDepth;
  let momentumIntegral = 0;
  if (fanStart < fanEnd) {
    const first = 2 - fanStart / waveLength;
    const second = 2 - fanEnd / waveLength;
    depthIntegral += (waveLength * reservoirDepth * (first ** 3 - second ** 3)) / 27;
    const primitive = (value: number) => value ** 3 - value ** 4 / 4;
    momentumIntegral =
      (2 * waveLength * reservoirDepth * celerity * (primitive(first) - primitive(second))) / 27;
  }
  const width = east - west;
  return {depth: depthIntegral / width, momentum: momentumIntegral / width};
}

/** Wet-bed dam break, with the star state from a left rarefaction and right shock. */
export function getStokerWave(reservoirDepth: number, downstreamDepth: number) {
  const reservoirCelerity = Math.sqrt(GRAVITY * reservoirDepth);
  let low = downstreamDepth;
  let high = reservoirDepth;
  for (let iteration = 0; iteration < 56; iteration++) {
    const candidate = (low + high) / 2;
    const rarefactionVelocity = 2 * (reservoirCelerity - Math.sqrt(GRAVITY * candidate));
    const shockVelocity =
      (candidate - downstreamDepth) *
      Math.sqrt((GRAVITY / 2) * (1 / candidate + 1 / downstreamDepth));
    if (rarefactionVelocity > shockVelocity) low = candidate;
    else high = candidate;
  }
  const depth = (low + high) / 2;
  const velocity = 2 * (reservoirCelerity - Math.sqrt(GRAVITY * depth));
  return {depth, velocity, shockSpeed: (depth * velocity) / (depth - downstreamDepth)};
}
