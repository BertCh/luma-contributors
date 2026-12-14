// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeCircularPlateFrequencies,
  createCircularPlateModalModel,
  MATERIALS
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';
import {
  type AxisymmetricModalModel,
  createAxisymmetricModalModel,
  createAxisymmetricRectangleSectionMesh,
  createAxisymmetricSectionMesh,
  createChurchBellProfile,
  solveBellScaleForFrequency
} from '@luma-contributors/acoustics/modal-analysis';

const RADIUS = 0.25;
const THICKNESS = 0.02 * RADIUS;
const PLATE_MATERIAL = MATERIALS.aluminium;

function requireMode(model: AxisymmetricModalModel, order: number, circles: number): number {
  const index = model.modes.findIndex(
    mode => mode.circumferentialOrder === order && mode.nodalCircleCount === circles
  );
  expect(index, `mode (${order}, ${circles})`).toBeGreaterThanOrEqual(0);
  return index;
}

function expectRelative(actual: number, expected: number, tolerance: number): void {
  expect(Math.abs(actual / expected - 1), `${actual} compared to ${expected}`).toBeLessThan(
    tolerance
  );
}

function expectModel(model: AxisymmetricModalModel): void {
  const {modeCount, vertexCount} = model;
  expect(model.modes).toHaveLength(modeCount);
  expect(model.frequencies).toHaveLength(modeCount);
  expect(model.dampingRatios).toHaveLength(modeCount);
  expect(model.radiationWeights).toHaveLength(modeCount);
  expect(model.vertexPositions).toHaveLength(vertexCount * 3);
  expect(model.displacementDirections).toHaveLength(vertexCount * 3);
  expect(model.modeShapes).toHaveLength(vertexCount * modeCount);
  expect(model.modeShapeVectors).toHaveLength(vertexCount * modeCount * 3);
  for (let index = 0; index < modeCount; index++) {
    expect(model.modes[index].frequency).toBe(model.frequencies[index]);
    expect(model.frequencies[index]).toBeGreaterThan(0);
    expect(model.frequencies[index]).toBeGreaterThanOrEqual(model.frequencies[index - 1] ?? 0);
    expect(model.dampingRatios[index]).toBeGreaterThan(0);
    expect(model.dampingRatios[index]).toBeLessThan(1);
    expect(Number.isFinite(model.radiationWeights[index])).toBe(true);
    expect(model.radiationWeights[index]).toBeGreaterThanOrEqual(0);
  }
  expect(model.modeShapes.every(Number.isFinite)).toBe(true);
  expect(model.modeShapeVectors.every(Number.isFinite)).toBe(true);
  for (const statistics of model.statistics.orderStatistics) {
    expect(statistics.maximumResidualNorm).toBeLessThan(1e-6);
    expect(statistics.maximumMassOrthonormalityError).toBeLessThan(1e-8);
  }
}

describe('axisymmetric elasticity', () => {
  test('matches elastic free circular plate modes after removing all six rigid motions', () => {
    const section = createAxisymmetricRectangleSectionMesh({
      innerRadius: 0,
      outerRadius: RADIUS,
      thickness: THICKNESS,
      radialDivisions: 32
    });
    const model = createAxisymmetricModalModel({
      section,
      material: PLATE_MATERIAL,
      maximumCircumferentialOrder: 4,
      modeCount: 12
    });
    const plateOptions = {
      radius: RADIUS,
      thickness: THICKNESS,
      material: PLATE_MATERIAL,
      boundary: 'free',
      includeDegenerateModes: false,
      modeCount: 12
    } as const;
    const analytical = createCircularPlateModalModel(plateOptions);
    const {circularOrders, radialOrders} = computeCircularPlateFrequencies(plateOptions);
    for (const [order, circles] of [
      [2, 0],
      [0, 1],
      [3, 0],
      [1, 1]
    ]) {
      const referenceIndex = circularOrders.findIndex(
        (referenceOrder, index) => referenceOrder === order && radialOrders[index] === circles
      );
      expect(referenceIndex).toBeGreaterThanOrEqual(0);
      expectRelative(
        model.frequencies[requireMode(model, order, circles)],
        analytical.frequencies[referenceIndex],
        0.02
      );
    }
    expect(model.modes[0]).toMatchObject({circumferentialOrder: 2, nodalCircleCount: 0});
    expect(model.statistics.orderStatistics.map(order => order.rigidModeCount)).toEqual([
      2, 2, 0, 0, 0
    ]);
    expectModel(model);
  });

  test('matches the Leissa clamped-rim plate eigenvalues and fixes all three displacements', () => {
    const material = {...PLATE_MATERIAL, poissonRatio: 0.3};
    const section = createAxisymmetricRectangleSectionMesh({
      innerRadius: 0,
      outerRadius: RADIUS,
      thickness: THICKNESS,
      radialDivisions: 32
    });
    const fixedNodes = Uint32Array.from(
      Array.from({length: section.nodePositions.length / 2}, (_, index) => index).filter(
        index => section.nodePositions[2 * index] === RADIUS
      )
    );
    expect(fixedNodes).toHaveLength(5);
    const model = createAxisymmetricModalModel({
      section,
      material,
      fixedNodes,
      maximumCircumferentialOrder: 1,
      modeCount: 3,
      vertexPositions: Float32Array.of(RADIUS, 0, 0)
    });
    const flexuralScale =
      (THICKNESS *
        Math.sqrt(
          material.youngsModulus / (12 * material.density * (1 - material.poissonRatio ** 2))
        )) /
      (2 * Math.PI * RADIUS ** 2);
    // Leissa, Vibration of Plates, NASA SP-160, table 2.1.
    expectRelative(model.frequencies[requireMode(model, 0, 0)], 10.2158 * flexuralScale, 0.02);
    expectRelative(model.frequencies[requireMode(model, 1, 0)], 21.26 * flexuralScale, 0.02);
    expect(model.modeShapeVectors.every(value => Math.abs(value) < 1e-10)).toBe(true);
    expect(model.statistics.orderStatistics.map(order => order.rigidModeCount)).toEqual([0, 0]);
    expectModel(model);
  });

  test('interpolates custom vertices and rotates the harmonic displacement through both orientations', () => {
    const outerRadius = 0.4;
    const section = createAxisymmetricRectangleSectionMesh({
      innerRadius: 0.1,
      outerRadius,
      thickness: 0.04,
      radialDivisions: 6
    });
    const sampleRadius = 0.317;
    const angle = Math.PI / 4;
    const x = sampleRadius * Math.cos(angle);
    const y = sampleRadius * Math.sin(angle);
    const model = createAxisymmetricModalModel({
      section,
      material: PLATE_MATERIAL,
      maximumCircumferentialOrder: 2,
      modeCount: 2,
      vertexPositions: Float32Array.of(sampleRadius, 0, 0.02, x, y, 0.02),
      degenerateSplitHertz: 2.5
    });
    expect(model.modes.map(mode => mode.orientation)).toEqual(['cosine', 'sine']);
    expect(model.frequencies[1] - model.frequencies[0]).toBeCloseTo(2.5, 10);
    expect(model.modes.every(mode => mode.circumferentialOrder === 2)).toBe(true);
    expect(Math.abs(model.modeShapes[0])).toBeGreaterThan(0.01);
    expectRelative(model.modeShapes[3], model.modeShapes[0], 1e-6);
    expect(Math.abs(model.modeShapes[1])).toBeLessThan(1e-8);
    expect(Math.abs(model.modeShapes[2])).toBeLessThan(1e-8);
    expectRelative(model.modeShapeVectors[11], model.modeShapes[3], 1e-6);
    expect(model.displacementDirections[2]).toBeCloseTo(1, 8);
    expect(model.radiationWeights[0]).toBeGreaterThan(0);
    expectModel(model);
  });

  test('normalizes the sampled Cartesian pair against an independent 3D volume integral', () => {
    const innerRadius = 0.1;
    const outerRadius = 0.4;
    const thickness = 0.04;
    const radialDivisions = 4;
    const thicknessDivisions = 2;
    const angularDivisions = 12;
    const section = createAxisymmetricRectangleSectionMesh({
      innerRadius,
      outerRadius,
      thickness,
      radialDivisions,
      thicknessDivisions
    });
    const positions: number[] = [];
    const volumes: number[] = [];
    const halfOffset = Math.sqrt(3 / 5) / 2;
    const nodes = [0.5 - halfOffset, 0.5, 0.5 + halfOffset];
    const weights = [5 / 18, 4 / 9, 5 / 18];
    const radialStep = (outerRadius - innerRadius) / radialDivisions;
    const axialStep = thickness / thicknessDivisions;
    const angularStep = (2 * Math.PI) / angularDivisions;
    for (let radialIndex = 0; radialIndex < radialDivisions; radialIndex++) {
      for (let axialIndex = 0; axialIndex < thicknessDivisions; axialIndex++) {
        for (let radialSample = 0; radialSample < nodes.length; radialSample++) {
          const radius = innerRadius + (radialIndex + nodes[radialSample]) * radialStep;
          for (let axialSample = 0; axialSample < nodes.length; axialSample++) {
            const height = (axialIndex + nodes[axialSample]) * axialStep - thickness / 2;
            const volume =
              radius *
              radialStep *
              axialStep *
              angularStep *
              weights[radialSample] *
              weights[axialSample];
            for (let angleIndex = 0; angleIndex < angularDivisions; angleIndex++) {
              const angle = angularStep * angleIndex;
              positions.push(radius * Math.cos(angle), radius * Math.sin(angle), height);
              volumes.push(volume);
            }
          }
        }
      }
    }
    const model = createAxisymmetricModalModel({
      section,
      material: PLATE_MATERIAL,
      maximumCircumferentialOrder: 2,
      modeCount: 2,
      vertexPositions: Float32Array.from(positions)
    });
    expect(model.modes.map(mode => mode.circumferentialOrder)).toEqual([2, 2]);
    const products = [0, 0, 0];
    for (let sampleIndex = 0; sampleIndex < volumes.length; sampleIndex++) {
      const offset = 6 * sampleIndex;
      const weight = PLATE_MATERIAL.density * volumes[sampleIndex];
      for (let component = 0; component < 3; component++) {
        const first = model.modeShapeVectors[offset + component];
        const second = model.modeShapeVectors[offset + 3 + component];
        products[0] += weight * first ** 2;
        products[1] += weight * second ** 2;
        products[2] += weight * first * second;
      }
    }
    expectRelative(products[0], 1, 2e-7);
    expectRelative(products[1], 1, 2e-7);
    expect(Math.abs(products[2])).toBeLessThan(2e-7);
  });

  test('preserves rotation and tilt about a single fixed point on the axis', () => {
    const section = createAxisymmetricRectangleSectionMesh({
      innerRadius: 0,
      outerRadius: 0.3,
      thickness: 0.1,
      radialDivisions: 2
    });
    const model = createAxisymmetricModalModel({
      section,
      material: PLATE_MATERIAL,
      modeCount: 3,
      maximumCircumferentialOrder: 1,
      fixedNodes: Uint32Array.of(0)
    });
    expect(model.statistics.orderStatistics.map(order => order.rigidModeCount)).toEqual([1, 1]);
    expectModel(model);
  });

  test('preserves the tune-to-target church bell ratios under mesh refinement', () => {
    const profile = createChurchBellProfile({lipDiameter: 0.5});
    function computePartials(profileDivisions: number, thicknessDivisions: number): number[] {
      const model = createAxisymmetricModalModel({
        section: createAxisymmetricSectionMesh({...profile, profileDivisions, thicknessDivisions}),
        material: MATERIALS['bronze-bell'],
        modeCount: 24,
        maximumCircumferentialOrder: 4,
        includeDegenerateModes: false
      });
      // Rossing, Acoustics of Eastern and Western Bells (1989), figure 4:
      // the two (3, 1) modes have different circle locations. The higher one is the quint.
      const tierceIndex = requireMode(model, 3, 1);
      const quint = model.modes
        .slice(tierceIndex + 1)
        .find(mode => mode.circumferentialOrder === 3 && mode.nodalCircleCount === 1);
      expect(quint).toBeDefined();
      return [
        model.frequencies[requireMode(model, 2, 0)],
        model.frequencies[requireMode(model, 2, 1)],
        model.frequencies[tierceIndex],
        quint!.frequency,
        model.frequencies[requireMode(model, 4, 1)]
      ];
    }
    const coarseFrequencies = computePartials(40, 2);
    const fineFrequencies = computePartials(80, 3);
    const partials = ['hum', 'prime', 'tierce', 'quint', 'nominal'];
    const targets = [0.5, 1, 1.2, 1.5, 2];
    const baselineRatios = [0.4953, 1, 1.1829, 1.4984, 2.0134];
    const comparisons = partials.map((partial, index) => {
      const ratio = fineFrequencies[index] / fineFrequencies[1];
      return {
        partial,
        frequency: fineFrequencies[index],
        ratio,
        target: targets[index],
        targetDeviationPercent: 100 * (ratio / targets[index] - 1),
        meshChangePercent: 100 * (coarseFrequencies[index] / fineFrequencies[index] - 1)
      };
    });
    console.table(comparisons);
    for (const [index, {ratio, meshChangePercent}] of comparisons.entries()) {
      // Regression against the rounded 160 × 4 review solve of this inverse-designed profile.
      // The 0.5% band detects snapping the hum, tierce or nominal to the tuning targets.
      expectRelative(ratio, baselineRatios[index], 0.005);
      // Compare absolute frequencies so a shared shift, including a shifted prime, cannot cancel.
      // The 0.1% bound rejects the still under-resolved 24 × 2 mesh (up to 0.139%).
      expect(Math.abs(meshChangePercent), partials[index]).toBeLessThan(0.1);
    }
  });

  test('preserves the church bell doublets and applies uniform pitch scaling', () => {
    const lipDiameter = 0.5;
    const material = MATERIALS['bronze-bell'];
    const meshOptions = {profileDivisions: 40, thicknessDivisions: 2};
    const section = createAxisymmetricSectionMesh({
      ...createChurchBellProfile({lipDiameter}),
      ...meshOptions
    });
    const model = createAxisymmetricModalModel({section, material, modeCount: 24});
    console.log(
      `Axisymmetric church bell solve and sampling: ${model.statistics.totalMilliseconds} ms`
    );
    expect(model.statistics.totalMilliseconds).toBeLessThan(5000);
    expect(model.modes[0]).toMatchObject({
      circumferentialOrder: 2,
      nodalCircleCount: 0,
      orientation: 'cosine'
    });
    expect(model.modes[1]).toMatchObject({
      circumferentialOrder: 2,
      nodalCircleCount: 0,
      orientation: 'sine'
    });
    expect(model.frequencies[0]).toBe(model.frequencies[1]);
    expect(model.radiationWeights[0]).toBeGreaterThan(0);
    expectRelative(model.radiationWeights[1], model.radiationWeights[0], 1e-12);
    const lowestThirdOrder = model.modes.find(mode => mode.circumferentialOrder === 3);
    expect(lowestThirdOrder?.frequency ?? 0).toBeGreaterThan(model.frequencies[0]);
    for (const mode of model.modes) {
      if (mode.circumferentialOrder > 0 && mode.orientation === 'sine') {
        expect(
          model.modes.some(
            partner =>
              partner.orientation === 'cosine' &&
              partner.circumferentialOrder === mode.circumferentialOrder &&
              partner.frequency === mode.frequency
          )
        ).toBe(true);
      }
    }

    const nominal = model.modes[requireMode(model, 4, 1)];

    // Plumbing check: the pitch-scaling helper agrees with rebuilding at the scaled diameter.
    const targetFrequency = 600;
    const scale = solveBellScaleForFrequency({section, material, frequency: targetFrequency});
    const targetNominal = nominal.frequency / scale;
    expectRelative(
      solveBellScaleForFrequency({section, material, frequency: targetNominal, partial: 'nominal'}),
      scale,
      1e-8
    );
    const scaled = createAxisymmetricModalModel({
      section: createAxisymmetricSectionMesh({
        ...createChurchBellProfile({lipDiameter: lipDiameter * scale}),
        ...meshOptions
      }),
      material,
      modeCount: 12,
      maximumCircumferentialOrder: 4,
      includeDegenerateModes: false
    });
    expectRelative(scaled.modes[requireMode(scaled, 2, 1)].frequency, targetFrequency, 1e-6);
    expectRelative(scaled.modes[requireMode(scaled, 4, 1)].frequency, targetNominal, 1e-6);
    expectModel(model);
  });
});
