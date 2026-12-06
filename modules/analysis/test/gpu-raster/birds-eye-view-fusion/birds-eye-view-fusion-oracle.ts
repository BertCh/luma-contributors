// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUBirdsEyeViewFusionCalibration,
  GPUBirdsEyeViewFusionGrid,
  GPUBirdsEyeViewFusionSettings
} from '../../../src/raster-analysis/birds-eye-view-fusion/index';

type Position = readonly [number, number, number];

export type BirdsEyeViewOracleCamera = {
  imageGrid: GPUBirdsEyeViewFusionGrid;
  calibration: GPUBirdsEyeViewFusionCalibration;
  depth: readonly number[];
  validity?: readonly number[];
  classProbabilities?: readonly number[];
  availability?: number;
  inputComplete?: number;
};

export type BirdsEyeViewOracleFrame = {
  settings: GPUBirdsEyeViewFusionSettings & {frameIndex: number};
  rigPose: readonly number[];
  cameras: readonly BirdsEyeViewOracleCamera[];
  classCount: number;
};

const UNSEEN = 0xffffffff;
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0] as const;

/**
 * Independent float64 oracle for small fixtures. Test every cell prism against each camera
 * segment with the slab intersection formula. Projection uses a pre-composed matrix.
 */
export function computeBirdsEyeViewOnCPU(
  frame: BirdsEyeViewOracleFrame,
  previous?: readonly number[]
) {
  const {settings, rigPose, cameras, classCount} = frame;
  const {grid, minimumHeight, maximumHeight, reset, frameIndex} = settings;
  const {width, height} = grid;
  const [cellSize, , originX, , , originY] = grid.affine;
  const cellCount = width * height;
  const freeCounts = new Array<number>(cellCount).fill(0);
  const hitCounts = new Array<number>(cellCount).fill(0);
  const maximumHeightPerCell = new Array<number>(cellCount).fill(NaN);
  const coverageMask = new Array<number>(cellCount).fill(0);
  const coverageCount = new Array<number>(cellCount).fill(0);
  const masses = new Array<number>(cellCount * classCount).fill(0);
  let invalidCount = 0;
  let invalidParameters = 0;
  let inputIncomplete = 0;
  let approximation = 0;

  for (const [cameraIndex, camera] of cameras.entries()) {
    if (camera.availability !== undefined && camera.availability !== 1) continue;
    if (camera.inputComplete !== undefined && camera.inputComplete !== 1) {
      inputIncomplete = 1;
      continue;
    }
    const {focalLengthX, focalLengthY, principalPointX, principalPointY, cameraToRig} =
      camera.calibration;
    if (!(focalLengthX > 0 && focalLengthY > 0)) {
      invalidParameters = 1;
      continue;
    }
    const transform = compose(rigPose, cameraToRig);
    const start: Position = [transform[3], transform[7], transform[11]];
    const cameraBit = 2 ** cameraIndex;
    const covered = new Set<number>();
    for (const [pixel, depth] of camera.depth.entries()) {
      if (camera.validity?.[pixel] === 0) continue;
      if (!Number.isFinite(depth) || depth <= 0) {
        invalidCount++;
        continue;
      }
      const column = pixel % camera.imageGrid.width;
      const row = Math.floor(pixel / camera.imageGrid.width);
      const direction = [
        (column - principalPointX) / focalLengthX,
        (row - principalPointY) / focalLengthY,
        1
      ];
      const project = (axis: number) =>
        start[axis] +
        depth *
          direction.reduce(
            (sum, component, index) => sum + component * transform[axis * 4 + index],
            0
          );
      const endpoint: Position = [project(0), project(1), project(2)];
      const hitColumn = Math.floor((endpoint[0] - originX) / cellSize);
      const hitRow = Math.floor((endpoint[1] - originY) / cellSize);
      const hitsGrid = hitColumn >= 0 && hitColumn < width && hitRow >= 0 && hitRow < height;
      const hitCell = hitRow * width + hitColumn;
      const hitsObstacle = hitsGrid && minimumHeight <= endpoint[2] && endpoint[2] <= maximumHeight;
      if (hitsGrid) {
        covered.add(hitCell);
        maximumHeightPerCell[hitCell] = Math.max(
          Number.isNaN(maximumHeightPerCell[hitCell]) ? -Infinity : maximumHeightPerCell[hitCell],
          endpoint[2]
        );
        if (hitsObstacle) hitCounts[hitCell]++;
        if (camera.classProbabilities) {
          const probabilities = camera.classProbabilities
            .slice(pixel * classCount, (pixel + 1) * classCount)
            .map(Math.fround);
          const sum = probabilities.reduce((total, value) => total + value, 0);
          if (
            probabilities.some(value => !Number.isFinite(value) || value < 0 || value > 1) ||
            sum < 0.99 ||
            sum > 1.01
          ) {
            invalidCount++;
          } else {
            if (sum !== 1 || probabilities.some(value => !Number.isInteger(value * 1024))) {
              approximation = 1;
            }
            probabilities.forEach((value, component) => {
              masses[hitCell * classCount + component] += Math.round(value * 1024);
            });
          }
        }
      }
      for (let cell = 0; cell < cellCount; cell++) {
        if (hitsObstacle && cell === hitCell) continue;
        const lowerX = originX + (cell % width) * cellSize;
        const lowerY = originY + Math.floor(cell / width) * cellSize;
        if (
          intersectsPrism(
            start,
            endpoint,
            [lowerX, lowerY, minimumHeight],
            [lowerX + cellSize, lowerY + cellSize, maximumHeight]
          )
        ) {
          freeCounts[cell]++;
          covered.add(cell);
        }
      }
    }
    for (const cell of covered) {
      coverageMask[cell] += cameraBit;
      coverageCount[cell]++;
    }
  }
  const complete = Number((invalidCount | invalidParameters | inputIncomplete) === 0);
  return {
    logOdds: freeCounts.map((freeCount, cell) =>
      Math.max(-4096, Math.min(4096, 1024 * hitCounts[cell] - 512 * freeCount))
    ),
    validity: freeCounts.map((freeCount, cell) => Number(freeCount + hitCounts[cell] > 0)),
    maximumHeight: maximumHeightPerCell,
    coverageMask,
    coverageCount,
    lastSeenFrame: coverageMask.map((mask, cell) => {
      const prior = reset ? UNSEEN : (previous?.[cell] ?? UNSEEN);
      return mask === 0 ? prior : prior === UNSEEN ? frameIndex : Math.max(prior, frameIndex);
    }),
    classProbabilities: masses.map((value, index) => {
      const start = Math.floor(index / classCount) * classCount;
      return (
        value / masses.slice(start, start + classCount).reduce((total, mass) => total + mass, 0)
      );
    }),
    friction: freeCounts.map((freeCount, cell) =>
      complete && freeCount > 0 && hitCounts[cell] === 0 ? 1 : NaN
    ),
    status: {invalidCount, invalidParameters, inputIncomplete, approximation, complete}
  };
}

function compose(left: readonly number[], right: readonly number[]): number[] {
  return Array.from({length: 12}, (_, component) => {
    const row = Math.floor(component / 4);
    const column = component % 4;
    let value = column === 3 ? left[component] : 0;
    for (let inner = 0; inner < 3; inner++)
      value += left[4 * row + inner] * right[4 * inner + column];
    return value;
  });
}

function intersectsPrism(
  start: Position,
  end: Position,
  lower: Position,
  upper: Position
): boolean {
  let entry = 0;
  let exit = 1;
  for (let axis = 0; axis < 3; axis++) {
    const difference = end[axis] - start[axis];
    if (difference === 0) {
      if (
        start[axis] < lower[axis] ||
        start[axis] > upper[axis] ||
        (axis < 2 && start[axis] === upper[axis])
      )
        return false;
    } else {
      const first = (lower[axis] - start[axis]) / difference;
      const second = (upper[axis] - start[axis]) / difference;
      entry = Math.max(entry, Math.min(first, second));
      exit = Math.min(exit, Math.max(first, second));
    }
  }
  return entry < exit;
}

export function createFloorPlan(): BirdsEyeViewOracleFrame {
  return {
    settings: {
      grid: {width: 5, height: 4, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
      minimumHeight: 0.25,
      maximumHeight: 1.5,
      frameIndex: 17,
      reset: true
    },
    // A translated quarter-turn of the rig. The camera extrinsics are in this rotated frame.
    rigPose: [0, -1, 0, 4.5, 1, 0, 0, 0.5, 0, 0, 1, 0.75],
    classCount: 2,
    cameras: [
      {
        imageGrid: {width: 2, height: 2},
        calibration: {
          focalLengthX: 8,
          focalLengthY: 2,
          principalPointX: 0,
          principalPointY: 0,
          cameraToRig: [-1, 0, 0, 1, 0, 0, -1, 5, 0, -1, 0, 0]
        },
        depth: [3.75, 3.75, 3, NaN],
        validity: [1, 5, 1, 0],
        classProbabilities: [0.75, 0.25, 0.25, 0.75, 0, 1, NaN, NaN]
      },
      {
        imageGrid: {width: 1, height: 1},
        calibration: {
          focalLengthX: 2,
          focalLengthY: 2,
          principalPointX: 0,
          principalPointY: 0,
          cameraToRig: [1, 0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0.5]
        },
        depth: [1],
        inputComplete: 1
      }
    ]
  };
}

export function createCornerRay(): BirdsEyeViewOracleFrame {
  return {
    settings: {
      grid: {width: 4, height: 4, affine: [0.5, 0, -2, 0, 0.5, 3], pixelInterpretation: 'area'},
      minimumHeight: 0.5,
      maximumHeight: 2,
      frameIndex: 0,
      reset: true
    },
    rigPose: IDENTITY,
    classCount: 0,
    cameras: [
      {
        imageGrid: {width: 1, height: 1},
        calibration: {
          focalLengthX: 2,
          focalLengthY: 2,
          principalPointX: -1,
          principalPointY: -1,
          cameraToRig: [1, 0, 0, -2.25, 0, 1, 0, 2.75, 0, 0, 1, -0.5]
        },
        depth: [4]
      }
    ]
  };
}

export function createGridFaceRay(): BirdsEyeViewOracleFrame {
  return {
    settings: {
      grid: {width: 3, height: 2, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
      minimumHeight: 0.25,
      maximumHeight: 1,
      frameIndex: 1,
      reset: true
    },
    rigPose: IDENTITY,
    classCount: 0,
    cameras: [
      {
        imageGrid: {width: 1, height: 1},
        calibration: {
          focalLengthX: 1,
          focalLengthY: 1,
          principalPointX: 0,
          principalPointY: 0,
          cameraToRig: [0, 0, -1, 3.5, 1, 0, 0, 1, 0, -1, 0, 0.25]
        },
        depth: [3.5]
      }
    ]
  };
}

export function createRigOriginBoundaryRay(): BirdsEyeViewOracleFrame {
  return {
    settings: {
      grid: {width: 2, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
      minimumHeight: 0.5,
      maximumHeight: 1.5,
      frameIndex: 1,
      reset: true
    },
    rigPose: IDENTITY,
    classCount: 0,
    cameras: [
      {
        imageGrid: {width: 1, height: 1},
        calibration: {
          focalLengthX: 1,
          focalLengthY: 1,
          principalPointX: -(1 - 2 ** -24),
          principalPointY: 0,
          cameraToRig: IDENTITY
        },
        depth: [1]
      }
    ]
  };
}

export function createGramBoundaryPose(offDiagonal: number): number[] {
  return [1, offDiagonal, 0, 0, -offDiagonal, 1, 0, 0, 0, 0, 1, 0];
}

/**
 * One axis-aligned ray at a time. Row, sampled column, exact endpoint height,
 * saturation at the far image border, and dropped frames vary independently.
 */
export function createSeededGroundRays() {
  let seed = 0x6e4ca37b;
  const sample = (length: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 16) % length;
  };
  return Array.from({length: 24}, (_, frameIndex) => {
    const row = sample(3);
    const pixel = sample(2);
    const depth = (2 * sample(20) + 3) / 8;
    const probability = sample(17) / 16;
    const availability = frameIndex % 6 === 0 ? 7 : frameIndex % 6 === 1 ? 0 : 1;
    const validPixel = frameIndex % 6 !== 2;
    const decodedDepth =
      frameIndex % 6 === 3 ? [NaN, Infinity, -1, 0][Math.floor(frameIndex / 6)] : depth;
    const width = 4;
    const height = 3;
    const frame: BirdsEyeViewOracleFrame = {
      settings: {
        grid: {
          width,
          height,
          affine: [1, 0, 0, 0, 1, 0],
          pixelInterpretation: 'area'
        },
        minimumHeight: 0,
        maximumHeight: 5,
        frameIndex: 2 * frameIndex,
        reset: true
      },
      rigPose: IDENTITY,
      classCount: 2,
      cameras: [
        {
          imageGrid: {width: 2, height: 1},
          calibration: {
            focalLengthX: 2,
            focalLengthY: 5,
            principalPointX: 0,
            principalPointY: 0,
            cameraToRig: [0, 0, 1, -0.25, 0, 1, 0, row + 0.25, -1, 0, 0, 4]
          },
          depth: pixel === 0 ? [decodedDepth, Infinity] : [Infinity, decodedDepth],
          validity: [Number(validPixel && pixel === 0), Number(validPixel && pixel === 1)],
          classProbabilities:
            pixel === 0
              ? [probability, 1 - probability, 0, 0]
              : [0, 0, probability, 1 - probability],
          availability
        }
      ]
    };
    const usable =
      availability === 1 && validPixel && Number.isFinite(decodedDepth) && decodedDepth > 0;
    const invalidCount = Number(availability === 1 && validPixel && !usable);
    const hitColumn = Math.floor(depth - 0.25);
    // The ray starts one quarter cell west of the grid. It remains in one row, so it
    // frees every column strictly before its return and hits the return column if in bounds.
    const cellFlags = Array.from({length: width * height}, (_, cell) => {
      const column = cell % width;
      const inRayRow = usable && Math.floor(cell / width) === row;
      return {
        free: inRayRow && column < hitColumn,
        hit: inRayRow && column === hitColumn
      };
    });
    const coverage = cellFlags.map(({free, hit}) => Number(free || hit));
    const expected = {
      logOdds: cellFlags.map(({free, hit}) => (hit ? 1024 : free ? -512 : 0)),
      validity: coverage,
      coverageMask: coverage,
      coverageCount: coverage,
      maximumHeight: cellFlags.map(({hit}) => (hit ? 4 - (pixel * depth) / 2 : NaN)),
      lastSeenFrame: coverage.map(covered => (covered ? frame.settings.frameIndex : 0xffffffff)),
      classProbabilities: cellFlags.flatMap(({hit}) =>
        hit ? [probability, 1 - probability] : [NaN, NaN]
      ),
      friction: cellFlags.map(({free}) => (free ? 1 : NaN)),
      status: {
        invalidCount,
        invalidParameters: 0,
        inputIncomplete: 0,
        approximation: 0,
        complete: Number(invalidCount === 0)
      }
    };
    return {frame, expected};
  });
}
