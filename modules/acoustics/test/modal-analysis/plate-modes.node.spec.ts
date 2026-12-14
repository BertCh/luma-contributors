// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeCircularPlateFrequencies,
  computeRectangularPlateFrequencies,
  createCircularPlateModalModel,
  createRectangularPlateModalModel,
  MATERIALS
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';
import {
  createDiskSamples,
  expectModalModel,
  expectRelative,
  integrateSurfaceModeProduct
} from './modal-test-helpers';

const PLATE = {radius: 0.25, thickness: 0.003, material: MATERIALS.aluminium};

describe('Kirchhoff plates', () => {
  test('matches the simply supported rectangle formula and sine displacement', () => {
    const lengthX = 0.5;
    const lengthY = 0.25;
    const {thickness, material} = PLATE;
    const options = {lengthX, lengthY, thickness, material};
    const rigidity =
      (material.youngsModulus * thickness ** 3) / (12 * (1 - material.poissonRatio ** 2));
    const frequencyScale =
      (Math.PI ** 2 * Math.sqrt(rigidity / (material.density * thickness))) / (2 * Math.PI);
    const expected = [
      [1, 1],
      [2, 1],
      [3, 1],
      [1, 2]
    ].map(
      ([orderX, orderY]) => frequencyScale * ((orderX / lengthX) ** 2 + (orderY / lengthY) ** 2)
    );
    const actual = computeRectangularPlateFrequencies({...options, modeCount: 4});
    for (let modeIndex = 0; modeIndex < expected.length; modeIndex++) {
      expectRelative(actual[modeIndex], expected[modeIndex], 1e-12);
    }

    const maximumFrequency = actual[1];
    const vertexPositions = Float32Array.of(0, lengthY / 2, 0, lengthX / 2, lengthY / 2, 0);
    const model = createRectangularPlateModalModel({...options, maximumFrequency, vertexPositions});
    expectModalModel(model, maximumFrequency);
    expect(model.modeCount).toBe(2);
    expect(model.modeShapes[0]).toBe(0);
    expectRelative(
      model.modeShapes[2],
      2 / Math.sqrt(material.density * thickness * lengthX * lengthY),
      1e-6
    );
    expect(Math.abs(model.modeShapes[3])).toBeLessThan(1e-8);
  });

  test('finds modes along the long side of an elongated rectangle', () => {
    const lengthX = 0.01;
    const lengthY = 1;
    const {thickness, material} = PLATE;
    const frequencies = computeRectangularPlateFrequencies({
      lengthX,
      lengthY,
      thickness,
      material,
      modeCount: 5
    });
    const rigidity =
      (material.youngsModulus * thickness ** 3) / (12 * (1 - material.poissonRatio ** 2));
    const scale = (Math.PI / 2) * Math.sqrt(rigidity / (material.density * thickness));
    expect(frequencies).toHaveLength(5);
    for (let modeIndex = 0; modeIndex < frequencies.length; modeIndex++) {
      const expected = scale * (1 / lengthX ** 2 + ((modeIndex + 1) / lengthY) ** 2);
      expectRelative(frequencies[modeIndex], expected, 1e-12);
    }
  });

  // Leissa, Vibration of Plates, NASA SP-160, tables 2.1, 2.3, and 2.5.
  test.each([
    {
      boundary: 'clamped',
      poissonRatio: 0.3,
      references: [
        [0, 0, 10.2158],
        [1, 0, 21.26],
        [2, 0, 34.877],
        [0, 1, 39.771]
      ]
    },
    {
      boundary: 'simply-supported',
      poissonRatio: 0.3,
      references: [
        [0, 0, 4.935],
        [1, 0, 13.898],
        [0, 1, 29.72]
      ]
    },
    {
      boundary: 'free',
      poissonRatio: 0.33,
      references: [
        [2, 0, 5.253],
        [0, 1, 9.084],
        [3, 0, 12.23],
        [1, 1, 20.52]
      ]
    }
  ] as const)('matches Leissa eigenvalues for a $boundary circular plate', ({
    boundary,
    poissonRatio,
    references
  }) => {
    const material = {...PLATE.material, poissonRatio};
    const {frequencies, eigenvalues, circularOrders, radialOrders} =
      computeCircularPlateFrequencies({
        ...PLATE,
        material,
        boundary,
        includeDegenerateModes: false,
        modeCount: 12
      });
    const rigidity =
      (material.youngsModulus * PLATE.thickness ** 3) / (12 * (1 - poissonRatio ** 2));
    const frequencyScale =
      Math.sqrt(rigidity / (material.density * PLATE.thickness)) /
      (2 * Math.PI * PLATE.radius ** 2);
    for (const [circularOrder, radialOrder, reference] of references) {
      const modeIndex = circularOrders.findIndex(
        (order, index) => order === circularOrder && radialOrders[index] === radialOrder
      );
      expect(modeIndex).toBeGreaterThanOrEqual(0);
      expectRelative(eigenvalues[modeIndex], reference, 0.005);
      expectRelative(frequencies[modeIndex], frequencyScale * reference, 0.005);
    }
    if (boundary === 'free') {
      expectRelative(eigenvalues[0], 5.253, 0.005);
      expect(eigenvalues.every(eigenvalue => eigenvalue > 5)).toBe(true);
      expect(circularOrders.some((order, index) => order <= 1 && radialOrders[index] === 0)).toBe(
        false
      );
    }
  });

  test('normalizes free circular plate modes and preserves the first angular pair', () => {
    const {positions, areas} = createDiskSamples(PLATE.radius);
    const {frequencies} = computeCircularPlateFrequencies({...PLATE, modeCount: 4});
    const maximumFrequency = frequencies[2];
    const model = createCircularPlateModalModel({
      ...PLATE,
      maximumFrequency,
      vertexPositions: positions
    });
    expectModalModel(model, maximumFrequency);
    expect(model.modeCount).toBe(3);
    expect(model.frequencies[0]).toBe(model.frequencies[1]);
    const surfaceDensity = PLATE.material.density * PLATE.thickness;
    for (let modeIndex = 0; modeIndex < model.modeCount; modeIndex++) {
      const norm = integrateSurfaceModeProduct(model, areas, modeIndex, modeIndex, surfaceDensity);
      expect(Math.abs(norm - 1)).toBeLessThan(1e-3);
    }
    expect(Math.abs(integrateSurfaceModeProduct(model, areas, 0, 1, surfaceDensity))).toBeLessThan(
      1e-3
    );
    expect(Math.abs(integrateSurfaceModeProduct(model, areas, 0, 2, surfaceDensity))).toBeLessThan(
      1e-3
    );
  });

  test('puts zero displacement on a supported or clamped circular rim', () => {
    for (const boundary of ['simply-supported', 'clamped'] as const) {
      const model = createCircularPlateModalModel({
        ...PLATE,
        boundary,
        modeCount: 4,
        vertexPositions: Float32Array.of(0, 0, 0, PLATE.radius, 0, 0)
      });
      expect(Math.abs(model.modeShapes[0])).toBeGreaterThan(0.1);
      for (let modeIndex = 0; modeIndex < model.modeCount; modeIndex++) {
        expect(Math.abs(model.modeShapes[model.modeCount + modeIndex])).toBeLessThan(1e-10);
      }
    }
  });
});
