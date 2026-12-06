// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  pixelCentreToEdge,
  pixelEdgeToCentre
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  referenceCrossViewPoint,
  REFERENCE_STATUS,
  type CrossViewFixture
} from './cross-view-point-query-reference';

type Pixel = readonly [number, number];
type Homogeneous = readonly [number, number, number];
type Matrix = readonly [Homogeneous, Homogeneous, Homogeneous];

function dot(left: Homogeneous, right: Homogeneous): number {
  return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
}

function transpose([first, second, third]: Matrix): Matrix {
  return [
    [first[0], second[0], third[0]],
    [first[1], second[1], third[1]],
    [first[2], second[2], third[2]]
  ];
}

function apply([first, second, third]: Matrix, value: Homogeneous): Homogeneous {
  return [dot(first, value), dot(second, value), dot(third, value)];
}

function multiply(left: Matrix, right: Matrix): Matrix {
  const [first, second, third] = transpose(right);
  return transpose([apply(left, first), apply(left, second), apply(left, third)]);
}

function centreResize(
  originalWidth: number,
  originalHeight: number,
  width: number,
  height: number
) {
  const scaleX = width / originalWidth;
  const scaleY = height / originalHeight;
  const shiftX = pixelEdgeToCentre(scaleX * pixelCentreToEdge(0));
  const shiftY = pixelEdgeToCentre(scaleY * pixelCentreToEdge(0));
  const originalToFeature: Matrix = [
    [scaleX, 0, shiftX],
    [0, scaleY, shiftY],
    [0, 0, 1]
  ];
  const featureToOriginal: Matrix = [
    [1 / scaleX, 0, -shiftX / scaleX],
    [0, 1 / scaleY, -shiftY / scaleY],
    [0, 0, 1]
  ];
  return {originalToFeature, featureToOriginal};
}

function featurePixel(transform: Matrix, pixel: Pixel): Homogeneous {
  return apply(transform, [pixel[0], pixel[1], 1]);
}

it('derives the line and round trip through unequal feature resizes', () => {
  const firstGrid = {width: 640, height: 480};
  const secondGrid = {width: 800, height: 600};
  const originalA: Pixel = [400, 120];
  const firstDepth = new Float32Array(firstGrid.width * firstGrid.height);
  firstDepth[originalA[1] * firstGrid.width + originalA[0]] = 4;
  const fixture: CrossViewFixture = {
    first: {
      grid: firstGrid,
      intrinsics: {fx: 4, fy: 4, cx: 320, cy: 240},
      depth: firstDepth
    },
    second: {
      grid: secondGrid,
      intrinsics: {fx: 4, fy: 4, cx: 400, cy: 300},
      depth: new Float32Array(secondGrid.width * secondGrid.height)
    },
    queryPixels: Float32Array.from(originalA),
    viewAToViewB: Float32Array.of(1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0),
    relativeDepthTolerance: 0,
    useSecondDepth: false
  };
  const geometry = referenceCrossViewPoint(fixture, [...originalA]);
  expect(geometry.status).toBe(REFERENCE_STATUS.predicted);
  expect(geometry.pixel).toEqual([481, 181]);

  const resizeA = centreResize(firstGrid.width, firstGrid.height, 320, 240);
  const resizeB = centreResize(secondGrid.width, secondGrid.height, 200, 450);
  const queryA = featurePixel(resizeA.originalToFeature, originalA);
  expect(originalA[0]).toBeGreaterThan(319);
  expect(queryA).toEqual([199.75, 59.75, 1]);

  const originalIntrinsicsA: Matrix = [
    [4, 0, 320],
    [0, 4, 240],
    [0, 0, 1]
  ];
  const originalIntrinsicsB: Matrix = [
    [4, 0, 400],
    [0, 4, 300],
    [0, 0, 1]
  ];
  const featureIntrinsicsA = multiply(resizeA.originalToFeature, originalIntrinsicsA);
  const featureIntrinsicsB = multiply(resizeB.originalToFeature, originalIntrinsicsB);
  expect(featureIntrinsicsA).toEqual([
    [2, 0, 159.75],
    [0, 2, 119.75],
    [0, 0, 1]
  ]);
  expect(featureIntrinsicsB).toEqual([
    [1, 0, 99.625],
    [0, 3, 224.875],
    [0, 0, 1]
  ]);

  // In original B coordinates the displacement has equal horizontal and vertical components
  // after accounting for the principal point offset (80, 60).
  const originalFundamental: Matrix = [
    [0, 0, -1],
    [0, 0, 1],
    [1, -1, 20]
  ];
  const inverseTransposeB = transpose(resizeB.featureToOriginal);
  const featureFundamental = multiply(
    multiply(inverseTransposeB, originalFundamental),
    resizeA.featureToOriginal
  );
  const featureLine = apply(featureFundamental, queryA);
  const featureLineFromGeometry = apply(inverseTransposeB, geometry.line);
  // The two lines are homogeneous and may have different signs and scales.
  for (const [index, coefficient] of featureLine.entries()) {
    expect(featureLineFromGeometry[index] / featureLineFromGeometry[0]).toBeCloseTo(
      coefficient / featureLine[0],
      10
    );
  }

  // Analytic projected position in the feature search's coordinates. The
  // cross-view epipolar composition spec separately executes the actual handoff.
  const winner: Homogeneous = [119.875, 135.625, 1];
  expect(featurePixel(resizeB.originalToFeature, geometry.pixel)).toEqual(winner);
  const axialDepth = 4;
  const pointInB: Homogeneous = [
    (axialDepth * (queryA[0] - featureIntrinsicsA[0][2])) / featureIntrinsicsA[0][0] + 1,
    (axialDepth * (queryA[1] - featureIntrinsicsA[1][2])) / featureIntrinsicsA[1][1] + 1,
    axialDepth
  ];
  const projectedB = apply(featureIntrinsicsB, pointInB);
  expect(projectedB.map(value => value / projectedB[2])).toEqual(winner);
  expect(dot(featureLine, winner)).toBeCloseTo(0, 10);
  const originalWinner = apply(resizeB.featureToOriginal, winner);
  const originalRows = Uint32Array.of(7);
  const scattered: (Homogeneous | undefined)[] = new Array(8);
  scattered[originalRows[0]] = originalWinner;
  expect(scattered[7]?.[0]).toBeCloseTo(481, 10);
  expect(scattered[7]?.[1]).toBeCloseTo(181, 10);
  expect(scattered[0]).toBeUndefined();
});
