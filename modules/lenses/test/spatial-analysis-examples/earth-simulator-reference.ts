// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {EarthSimulatorInputs} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator-inputs';

/** Four unit-area wet cells on a plane, with unequal slopes and both axes carrying flow. */
export function makeEarthSimulatorReferenceInput(): EarthSimulatorInputs {
  return {
    width: 2,
    height: 2,
    timeStep: 0.5,
    elevation: Float32Array.of(3 / 8, 1 / 4, 1 / 8, 0),
    depth: Float32Array.of(0.5, 0.5, 0.5, 0.5),
    sediment: Float32Array.of(0, 1 / 32, 0, 0),
    mass: Float32Array.of(0.5, 0, 0, 0)
  };
}

/** Closed-form one-step oracle for the fixture. Arithmetic here is float64 except stored bed. */
export function computeEarthSimulatorReference() {
  // CFL = 0.5 / sqrt(g * h * (1 + 1)) with h = 0.5 m and one-meter spacing.
  const timeStep = 0.5 / Math.sqrt(9.81);
  // With zero initial discharge and equal initial depths, each internal face transfers
  // g * dt² * h * downhill bed fall. The result is 1/64 m³ east and 1/32 m³ south.
  const columnWater = 1 / 64;
  const rowWater = 1 / 32;
  const depth = [29 / 64, 31 / 64, 33 / 64, 35 / 64];
  // Only the upper-left donor has tracer. Its mass per unit water volume starts at 1.
  const tracerMass = [29 / 64, columnWater, rowWater, 0];
  const concentration = tracerMass.map((mass, index) => mass / depth[index]);
  // Only the upper-right donor holds suspended material. Its south-going water carries
  // 1/16 of that donor's water, and thus 1/512 m³ of the suspended material.
  const advected = [0, 15 / 512, 0, 1 / 512];
  const slope = Math.hypot(1 / 8, 1 / 4);
  // Each column and row pair has one interior face and one wall, so halve the face fluxes.
  const unitDischarge = Math.hypot(columnWater, rowWater) / (2 * timeStep);
  const capacity = (0.5 * unitDischarge * slope) / Math.hypot(1, slope);
  const initialElevation = [3 / 8, 1 / 4, 1 / 8, 0];
  // Both relaxation rates are 1/s. None of these four exchanges hits the 0.01 m cap.
  const elevation = initialElevation.map((bed, index) =>
    Math.fround(bed + (advected[index] - capacity) * timeStep)
  );
  const bedChange = elevation.map((bed, index) => bed - initialElevation[index]);
  const sediment = advected.map((thickness, index) => thickness - bedChange[index]);

  return {
    timeStep,
    depth,
    tracerMass,
    concentration,
    elevation,
    bedChange,
    sediment,
    initialWater: 2,
    storedWater: 2,
    initialSuspension: 1 / 32,
    storedSuspension: sediment.reduce((sum, thickness) => sum + thickness, 0),
    initialMaterial: 25 / 32,
    storedMaterial: 25 / 32,
    initialTracer: 0.5,
    storedTracer: 0.5
  };
}
