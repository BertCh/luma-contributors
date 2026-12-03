// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const DISPLACEMENT_TEST_AFFINE = [2, 0.75, 1e8, -0.4, -3, -2e8] as const;

type CoordinateMap = (row: number, column: number) => [number, number];

function makeScene(
  width: number,
  height: number,
  texture: (row: number, column: number) => number,
  inverse: CoordinateMap
) {
  const reference = Float32Array.from({length: width * height}, (_, index) =>
    texture(Math.floor(index / width), index % width)
  );
  const moving = Float32Array.from({length: width * height}, (_, index) =>
    texture(...inverse(Math.floor(index / width), index % width))
  );
  return {width, height, reference, moving, affine: DISPLACEMENT_TEST_AFFINE};
}

function texture(row: number, column: number): number {
  return (
    0.5 +
    0.14 * Math.sin(0.24 * column + 0.14 * row) +
    0.11 * Math.cos(0.31 * row - 0.19 * column) +
    0.1 * Math.sin(0.33 * column + 0.08 * row + 0.35) +
    0.08 * Math.cos(0.36 * row + 0.28 * column - 0.6)
  );
}

export function makeSubpixelScene() {
  const rowShift = -0.55;
  const columnShift = 0.8;
  return {
    ...makeScene(31, 29, texture, (row, column) => [row - rowShift, column - columnShift]),
    rowShift,
    columnShift,
    radius: 3,
    gaussian: true,
    prefilter: true,
    maximumIterations: 6
  };
}

export function makeTranslationScene() {
  const rowShift = 4.25;
  const columnShift = -6.5;
  return {
    ...makeScene(79, 67, texture, (row, column) => [row - rowShift, column - columnShift]),
    rowShift,
    columnShift,
    radius: 5,
    maximumIterations: 7
  };
}

export function makeRotationScene() {
  const centerRow = 24;
  const centerColumn = 26;
  const radians = 0.055;
  const cosine = Math.cos(radians);
  const sine = Math.sin(radians);
  function displacement(row: number, column: number): [number, number] {
    const relativeRow = row - centerRow;
    const relativeColumn = column - centerColumn;
    return [
      (cosine - 1) * relativeRow + sine * relativeColumn,
      (cosine - 1) * relativeColumn - sine * relativeRow
    ];
  }
  return {
    ...makeScene(53, 49, texture, (row, column) => [
      centerRow + cosine * (row - centerRow) - sine * (column - centerColumn),
      centerColumn + cosine * (column - centerColumn) + sine * (row - centerRow)
    ]),
    displacement,
    radius: 4,
    maximumIterations: 8
  };
}

export function makeFlatRegionScene() {
  return {
    ...makeScene(
      31,
      23,
      (row, column) => (column < 14 ? 0.5 : texture(row, column)),
      (row, column) => [row + 0.5, column - 0.75]
    ),
    radius: 3,
    maximumIterations: 5,
    flatIndex: 11 * 31 + 5,
    texturedIndex: 11 * 31 + 23
  };
}

export function makeReplayScene() {
  const width = 9;
  const height = 7;
  const reference = Float32Array.from(
    {length: width * height},
    (_, index) => 0.02 * ((Math.floor(index / width) - 3) ** 2 + 2 * ((index % width) - 4) ** 2)
  );
  // A constant intensity bias introduces a nonzero update in an asymmetric off-center window.
  const moving = reference.map(value => value + 0.01);
  return {
    width,
    height,
    reference,
    moving,
    affine: DISPLACEMENT_TEST_AFFINE,
    radius: 2,
    maximumIterations: 3,
    tolerance: 1,
    offCenterCell: 3 * width + 2
  };
}

export function makeQuadraticScene(scale = 1) {
  const values = Float32Array.from({length: 25}, (_, index) => {
    const row = Math.floor(index / 5) - 2;
    const column = (index % 5) - 2;
    return scale * (0.5 * row ** 2 + column ** 2);
  });
  return {width: 5, height: 5, reference: values, moving: values, radius: 1, maximumIterations: 0};
}

export function makeAnisotropicScene() {
  const rowScale = 1 / 2048;
  return {
    ...makeScene(
      5,
      5,
      (row, column) => ((column - 1) ** 2 + rowScale * (row - 2) ** 2) / 2,
      (row, column) => [row, column - 1]
    ),
    radius: 1,
    maximumIterations: 1
  };
}

export function makeNearParallelScene() {
  const moving = Float32Array.from({length: 25}, (_, index) => {
    const row = Math.floor(index / 5);
    return row + (index % 5) + (row - 2) ** 2 / 2048;
  });
  return {
    width: 5,
    height: 5,
    reference: moving.map(value => value + 1),
    moving,
    radius: 1,
    maximumIterations: 1
  };
}

export function makeEncodedQuadraticScene() {
  const scene = makeQuadraticScene(2);
  const origin = 0x80000000;
  const encoded = Uint32Array.from(scene.reference, value => origin + value);
  return {scene, encoded, offset: -origin};
}

export function makeFractionalNoDataScene() {
  const subpixel = makeSubpixelScene();
  const hole = 14 * subpixel.width + 17;
  const neighbor = hole - 1;
  const movingValidity = new Uint32Array(subpixel.moving.length).fill(1);
  movingValidity[hole] = 0;
  const oracleMoving = subpixel.moving.slice();
  oracleMoving[hole] = NaN;
  return {
    scene: {...subpixel, maximumIterations: 1, movingValidity},
    oracleMoving,
    hole,
    neighbor
  };
}
