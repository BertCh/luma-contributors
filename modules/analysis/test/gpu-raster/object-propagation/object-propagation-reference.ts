// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createSeededRandom} from '../../utils/wgsl-module-harness';

import {GPU_BACKGROUND_LABEL as MISSING} from '../../../src/analysis-core/contracts/camera-geometry';

export type ObjectPropagationFrame = {
  grid: {width: number; height: number};
  objectIds: Uint32Array;
  boxes: Float32Array;
  age: Uint32Array;
  labels: Uint32Array;
  sourceValidity: Uint32Array;
  horizontal: Float32Array;
  vertical: Float32Array;
  flowValidity: Uint32Array;
  visibility: Uint32Array;
  inputComplete: number;
  flowComplete: number;
  frameGap?: number;
  driftThreshold: number;
};

export function propagateObjectsReference(frame: ObjectPropagationFrame) {
  const {width, height} = frame.grid;
  const pixelCount = width * height;
  const labels = new Array<number>(pixelCount).fill(MISSING);
  const maskValidity = new Array<number>(pixelCount).fill(0);
  const coverage = new Array<number>(pixelCount).fill(0);
  const destinations = new Map<number, number[]>();
  const frameGap = frame.frameGap ?? 1;

  // This direct gather uses double-precision coordinates. Fixtures use exactly representable
  // offsets, with half-up nearest ties, and keep extreme/invalid values out of index arithmetic.
  for (let destination = 0; destination < pixelCount; destination++) {
    if (!frame.visibility[destination]) {
      coverage[destination] = 2;
      continue;
    }
    const horizontal = frame.horizontal[destination];
    const vertical = frame.vertical[destination];
    if (
      frameGap === 0 ||
      frame.inputComplete !== 1 ||
      frame.flowComplete !== 1 ||
      !frame.flowValidity[destination] ||
      !Number.isFinite(horizontal) ||
      !Number.isFinite(vertical)
    )
      continue;
    const column = Math.floor((destination % width) + horizontal + 0.5);
    const row = Math.floor(Math.floor(destination / width) + vertical + 0.5);
    if (column < 0 || column >= width || row < 0 || row >= height) continue;
    const source = row * width + column;
    if (!frame.sourceValidity[source] || frame.labels[source] === MISSING) continue;
    labels[destination] = frame.labels[source];
    coverage[destination] = 1;
    maskValidity[destination] = 1;
    const previous = destinations.get(source) ?? [];
    previous.push(destination);
    destinations.set(source, previous);
  }

  const objectIds = Array.from(frame.objectIds);
  const dictionaryValid = objectIds.every(
    (id, row) => id === MISSING || row === 0 || objectIds[row - 1] < id
  );
  const threshold = Math.fround(frame.driftThreshold);
  const thresholdValid = Number.isFinite(threshold) && threshold >= 0 && threshold <= 2 ** 22;
  const boxes = new Array<number>(frame.boxes.length).fill(0);
  const age = objectIds.map((id, row) =>
    id === MISSING ? 0 : Math.min(0xffffffff, frame.age[row] + frameGap)
  );
  const validity = objectIds.map(() => 0);
  const drift = objectIds.map(() => 0);
  const propagatedFraction = objectIds.map(() => 0);
  for (const [row, id] of objectIds.entries()) {
    if (id === MISSING) continue;
    const boxStart = row * 4;
    const [left, top, right, bottom] = frame.boxes.subarray(boxStart, boxStart + 4);
    if (
      !(
        -0.5 <= left &&
        left < right &&
        right <= width - 0.5 &&
        -0.5 <= top &&
        top < bottom &&
        bottom <= height - 0.5
      )
    ) {
      continue;
    }
    boxes.splice(boxStart, 4, left, top, right, bottom);
    if (!dictionaryValid) continue;

    let support = 0;
    let recovered = 0;
    const horizontal: number[] = [];
    const vertical: number[] = [];
    for (let source = 0; source < pixelCount; source++) {
      const columnCenter = source % width;
      const rowCenter = Math.floor(source / width);
      if (
        !frame.sourceValidity[source] ||
        frame.labels[source] !== id ||
        columnCenter < left ||
        columnCenter >= right ||
        rowCenter < top ||
        rowCenter >= bottom
      )
        continue;
      support++;
      const observingPixels = destinations.get(source);
      if (!observingPixels?.length) continue;
      recovered++;
      for (const destination of observingPixels) {
        horizontal.push(-frame.horizontal[destination]);
        vertical.push(-frame.vertical[destination]);
      }
    }

    propagatedFraction[row] = support ? Math.fround(recovered / support) : 0;
    if (!horizontal.length || !thresholdValid) continue;
    horizontal.sort((first, second) => first - second);
    vertical.sort((first, second) => first - second);
    const last = horizontal.length - 1;
    const getMedian = (component: number[]) =>
      (component[Math.floor(last / 2)] + component[Math.ceil(last / 2)]) / 2;
    const spread = Math.max(
      Math.fround(horizontal[last] - horizontal[0]),
      Math.fround(vertical[last] - vertical[0])
    );
    drift[row] = Number(spread > threshold);
    const displacementX = getMedian(horizontal);
    const displacementY = getMedian(vertical);
    const clip = (value: number, size: number) =>
      Math.fround(Math.max(-0.5, Math.min(value, size - 0.5)));
    const moved = [
      clip(left + displacementX, width),
      clip(top + displacementY, height),
      clip(right + displacementX, width),
      clip(bottom + displacementY, height)
    ];
    if (moved[0] >= moved[2] || moved[1] >= moved[3]) continue;
    boxes.splice(boxStart, 4, ...moved);
    validity[row] = 1;
  }

  const liveRows = objectIds.map((id, row) => ({id, row})).filter(({id}) => id !== MISSING);
  const unresolvedCount = liveRows.filter(({row}) => !validity[row]).length;
  const complete = Number(
    frameGap > 0 &&
      thresholdValid &&
      frame.inputComplete === 1 &&
      frame.flowComplete === 1 &&
      liveRows.every(
        ({row}) => validity[row] === 1 && drift[row] === 0 && propagatedFraction[row] === 1
      )
  );
  return {
    boxes,
    objectIds,
    age,
    propagatedFraction,
    validity,
    drift,
    labels,
    maskValidity,
    coverage,
    complete,
    unresolvedCount
  };
}

function makeFrame(
  width: number,
  height: number,
  objectIds: number[],
  boxes: number[]
): ObjectPropagationFrame {
  const pixelCount = width * height;
  return {
    grid: {width, height},
    objectIds: Uint32Array.from(objectIds),
    boxes: Float32Array.from(boxes),
    age: new Uint32Array(objectIds.length),
    labels: new Uint32Array(pixelCount).fill(MISSING),
    sourceValidity: new Uint32Array(pixelCount).fill(1),
    horizontal: new Float32Array(pixelCount),
    vertical: new Float32Array(pixelCount),
    flowValidity: new Uint32Array(pixelCount).fill(1),
    visibility: new Uint32Array(pixelCount).fill(1),
    inputComplete: 1,
    flowComplete: 1,
    driftThreshold: 2
  };
}

export function translatedObjectsFrame(): ObjectPropagationFrame {
  const largeId = 0xfffffffe;
  const frame = makeFrame(
    7,
    5,
    [7, largeId, MISSING],
    [0.5, -0.5, 2.5, 1.5, 4.5, 1.5, 6.5, 3.5, 5.5, 3.5, 6.5, 4.5]
  );
  for (const index of [1, 2, 3, 8]) frame.labels[index] = 7;
  for (const index of [19, 20, 26, 27]) frame.labels[index] = largeId;
  // A valid label outside the table survives the warp without contributing to a box.
  for (const index of [0, 15, 17]) frame.labels[index] = 42;
  frame.age.set([7, MISSING, 42]);
  frame.horizontal.fill(-1);
  frame.vertical.fill(-1);
  frame.visibility[29] = 0;
  frame.flowValidity[23] = 0;
  frame.sourceValidity[17] = 0;
  return frame;
}

export function repeatedMatchesFrame(): ObjectPropagationFrame {
  const frame = makeFrame(12, 1, [7], [1.5, -0.5, 6.5, 0.5]);
  for (const index of [2, 3, 4, 5, 6, 8]) frame.labels[index] = 7;
  frame.visibility.fill(0);
  for (const [destination, source] of [
    [0, 2],
    [1, 2],
    [2, 2],
    [4, 3],
    [6, 4],
    [9, 5],
    [11, 8]
  ]) {
    frame.visibility[destination] = 1;
    frame.horizontal[destination] = source - destination;
  }
  // A visible destination with nonfinite flow is uncovered, not explicitly occluded.
  frame.visibility[7] = 1;
  frame.horizontal[7] = NaN;
  frame.driftThreshold = 6;
  return frame;
}

export function independentlyOrderedAxesFrame(): ObjectPropagationFrame {
  const width = 17;
  const secondId = 0xfffffffe;
  const frame = makeFrame(width, 17, [7, secondId], [0.5, 13.5, 4.5, 16.5, 9.5, 1.5, 11.5, 2.5]);
  frame.visibility.fill(0);
  for (const [sourceX, sourceY, destinationX, destinationY] of [
    [1, 14, 7, 16],
    [2, 15, 5, 7],
    [3, 15, 5, 11],
    [4, 16, 3, 16]
  ]) {
    frame.labels[sourceY * width + sourceX] = 7;
    const destination = destinationY * width + destinationX;
    frame.visibility[destination] = 1;
    frame.horizontal[destination] = sourceX - destinationX;
    frame.vertical[destination] = sourceY - destinationY;
  }
  for (const sourceX of [10, 11]) {
    frame.labels[2 * width + sourceX] = secondId;
    const destination = 3 * width + sourceX - 1;
    frame.visibility[destination] = 1;
    frame.horizontal[destination] = 1;
    frame.vertical[destination] = -1;
  }
  frame.driftThreshold = 8;
  return frame;
}

export function halfPixelOriginFrame(): ObjectPropagationFrame {
  const frame = makeFrame(1, 1, [37], [-0.5, -0.5, 0.5, 0.5]);
  frame.labels[0] = 37;
  frame.horizontal[0] = -0.5;
  return frame;
}

export function competingDisplacementsFrame(): ObjectPropagationFrame {
  const frame = makeFrame(3, 1, [7], [-0.5, -0.5, 2.5, 0.5]);
  frame.labels[1] = 7;
  frame.horizontal.set([1, 0, -1]);
  frame.driftThreshold = 1;
  return frame;
}

export function float32DriftBoundaryFrame(): ObjectPropagationFrame {
  const frame = makeFrame(4, 1, [7], [-0.5, -0.5, 1.5, 0.5]);
  frame.labels.set([7, 7]);
  frame.visibility[1] = 0;
  frame.horizontal.set([0.2, 0, -0.8, 0]);
  frame.driftThreshold = 1;
  return frame;
}

export function zeroBasedObjectsFrame(): ObjectPropagationFrame {
  const frame = makeFrame(
    4,
    1,
    [0, 1, MISSING],
    [-0.5, -0.5, 0.5, 0.5, 0.5, -0.5, 1.5, 0.5, 1.5, -0.5, 3.5, 0.5]
  );
  frame.labels.set([0, 1]);
  frame.age.set([7, MISSING - 2, 42]);
  frame.frameGap = 4;
  return frame;
}

export function quarterPixelFrame(): ObjectPropagationFrame {
  const frame = makeFrame(6, 1, [7], [1.5, -0.5, 2.5, 0.5]);
  frame.labels[2] = 7;
  frame.horizontal.fill(-0.25);
  frame.age[0] = 7;
  return frame;
}

export function manyToOneFrame(): ObjectPropagationFrame {
  const width = 512;
  const frame = makeFrame(width, 512, [7], [-0.5, -0.5, 511.5, 511.5]);
  frame.labels[0] = 7;
  for (let index = 0; index < frame.labels.length; index++) {
    frame.horizontal[index] = -(index % width);
    frame.vertical[index] = -Math.floor(index / width);
  }
  return frame;
}

export function integerCentreMembershipFrame(): ObjectPropagationFrame {
  const frame = makeFrame(3, 1, [0], [0.5, -0.5, 1.5, 0.5]);
  frame.labels.set([0, 0]);
  frame.horizontal.set([-0.25, 0.25]);
  return frame;
}

export type FlowHistory = {horizontal: Float32Array; vertical: Float32Array};

/** Float64 bilinear transport using tensor-product weights at the target's previous position. */
export function composeObjectFlowReference(
  frame: ObjectPropagationFrame,
  history: FlowHistory
): FlowHistory {
  const {width, height} = frame.grid;
  const horizontal = new Float32Array(width * height).fill(NaN);
  const vertical = horizontal.slice();
  const inside = (column: number, row: number) =>
    column >= -0.5 && column < width - 0.5 && row >= -0.5 && row < height - 0.5;
  for (let pixel = 0; pixel < horizontal.length; pixel++) {
    if (
      !frame.visibility[pixel] ||
      !frame.flowValidity[pixel] ||
      frame.frameGap === 0 ||
      frame.inputComplete !== 1 ||
      frame.flowComplete !== 1
    )
      continue;
    const column = pixel % width;
    const row = Math.floor(pixel / width);
    const previousColumn = column + frame.horizontal[pixel];
    const previousRow = row + frame.vertical[pixel];
    if (!inside(previousColumn, previousRow)) continue;
    const clamp = (value: number, count: number) => Math.max(0, Math.min(value, count - 1));
    const firstColumn = Math.floor(previousColumn);
    const firstRow = Math.floor(previousRow);
    let referenceColumn = previousColumn;
    let referenceRow = previousRow;
    for (const y of [firstRow, firstRow + 1]) {
      for (const x of [firstColumn, firstColumn + 1]) {
        const weight = (1 - Math.abs(previousColumn - x)) * (1 - Math.abs(previousRow - y));
        if (weight === 0) continue;
        const tap = clamp(y, height) * width + clamp(x, width);
        referenceColumn += weight * history.horizontal[tap];
        referenceRow += weight * history.vertical[tap];
      }
    }
    if (inside(referenceColumn, referenceRow)) {
      horizontal[pixel] = referenceColumn - column;
      vertical[pixel] = referenceRow - row;
    }
  }
  return {horizontal, vertical};
}

export function fullFrameObject(width: number, height: number): ObjectPropagationFrame {
  const frame = makeFrame(width, height, [0], [-0.5, -0.5, width - 0.5, height - 0.5]);
  frame.labels.fill(0);
  frame.age[0] = 7;
  return frame;
}

export function fourTapObjectFlow(): {
  frame: ObjectPropagationFrame;
  history: FlowHistory;
} {
  const frame = fullFrameObject(2, 2);
  frame.horizontal[0] = 0.25;
  frame.vertical[0] = 0.75;
  return {
    frame,
    history: {
      horizontal: Float32Array.of(0, -1, 0.25, -0.5),
      vertical: Float32Array.of(0, 0.5, 0, -1)
    }
  };
}

export function seededObjectFrames() {
  const random = createSeededRandom(0x57c41115);
  const integer = (limit: number) => Math.floor(random() * limit);
  return Array.from({length: 24}, (_, index) => {
    const width = 4;
    const height = 3;
    const frame = fullFrameObject(width, height);
    const horizontal = (integer(3) - 1) / 4;
    const vertical = (integer(3) - 1) / 8;
    frame.frameGap = (index + 1) % 7;
    frame.horizontal.fill(horizontal);
    frame.vertical.fill(vertical);
    frame.age[0] = integer(24);
    for (let pixel = 0; pixel < frame.labels.length; pixel++) {
      if (integer(7) === 0) frame.labels[pixel] = MISSING;
      if (integer(7) === 0) frame.sourceValidity[pixel] = 0;
      if (integer(9) === 0) frame.horizontal[pixel] = NaN;
      if (integer(9) === 0) frame.vertical[pixel] = Infinity;
      if (integer(8) === 0) frame.flowValidity[pixel] = 0;
      if (integer(8) === 0) frame.visibility[pixel] = 0;
    }
    const source = Array.from(frame.labels, (label, pixel) =>
      Number(label === 0 && frame.sourceValidity[pixel] !== 0)
    );
    // A finite displacement smaller than half a pixel always selects the same cell.
    const maskValidity = source.map((usable, pixel) =>
      Number(
        usable &&
          frame.frameGap &&
          frame.visibility[pixel] &&
          frame.flowValidity[pixel] &&
          Number.isFinite(frame.horizontal[pixel]) &&
          Number.isFinite(frame.vertical[pixel])
      )
    );
    const recovered = maskValidity.reduce((sum, valid) => sum + valid, 0);
    const support = source.reduce((sum, valid) => sum + valid, 0);
    const valid = Number(recovered > 0);
    const expected = {
      boxes: valid
        ? [
            -0.5 - Math.min(horizontal, 0),
            -0.5 - Math.min(vertical, 0),
            width - 0.5 - Math.max(horizontal, 0),
            height - 0.5 - Math.max(vertical, 0)
          ]
        : Array.from(frame.boxes),
      objectIds: [0],
      age: [frame.age[0] + frame.frameGap],
      propagatedFraction: [Math.fround(support ? recovered / support : 0)],
      validity: [valid],
      drift: [0],
      labels: maskValidity.map(usable => (usable ? 0 : MISSING)),
      maskValidity,
      coverage: maskValidity.map((usable, pixel) => (frame.visibility[pixel] ? usable : 2)),
      complete: Number(valid && recovered === support),
      unresolvedCount: 1 - valid
    };
    return {frame, expected};
  });
}
