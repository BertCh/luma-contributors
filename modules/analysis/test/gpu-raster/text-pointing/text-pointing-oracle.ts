// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUTextPointingParameters,
  GPUTextPointingPatchMapping
} from '../../../src/raster-analysis/text-pointing/index';

type Box = readonly [number, number, number, number];
type Point = readonly [number, number];

type OracleQuery =
  | {
      kind: 'tinyclip';
      embedding: readonly number[];
      imageEmbeddings: readonly (readonly number[])[];
      imageComplete: readonly number[];
      complete: boolean;
    }
  | {
      kind: 'dinov2';
      exemplar: readonly number[];
      patches: readonly (readonly number[])[];
      patchValidity: readonly number[];
      columns: number;
      rows: number;
      complete: boolean;
      featureComplete?: boolean;
      mapping?: GPUTextPointingPatchMapping;
    }
  | {
      kind: 'phrase-selected';
      sourceRows: readonly number[];
      confidence: readonly number[];
    };

export type PointingScene = {
  width: number;
  height: number;
  boxes: readonly Box[];
  liveCount: number;
  detectorComplete?: boolean;
  capacity: number;
  masks?: readonly ({values: Float32Array | Uint32Array; complete: boolean} | undefined)[];
  parameters: GPUTextPointingParameters;
  query: OracleQuery;
};

function maskInterior(
  width: number,
  height: number,
  values: Float32Array | Uint32Array
): Point | undefined {
  if (values.some(value => !Number.isFinite(value))) return undefined;
  const background: Point[] = [];
  for (let y = -1; y <= height; y++) {
    for (let x = -1; x <= width; x++) {
      if (x < 0 || x >= width || y < 0 || y >= height || values[y * width + x] <= 0) {
        background.push([x, y]);
      }
    }
  }
  let bestPoint: Point | undefined;
  let bestClearance = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (values[y * width + x] <= 0) continue;
      const nearest = Math.min(
        ...background.map(([column, row]) => (x - column) ** 2 + (y - row) ** 2)
      );
      if (nearest > bestClearance) {
        bestClearance = nearest;
        bestPoint = [x, y];
      }
    }
  }
  return bestPoint;
}

function rectangleOverlap(left: Box, right: Box): number {
  const area = ([x, y, rightEdge, bottom]: Box) => (rightEdge - x) * (bottom - y);
  const intersection =
    Math.max(0, Math.min(left[2], right[2]) - Math.max(left[0], right[0])) *
    Math.max(0, Math.min(left[3], right[3]) - Math.max(left[1], right[1]));
  return intersection / (area(left) + area(right) - intersection);
}

function dot(left: readonly number[], right: readonly number[]): number {
  return left.reduce((total, value, index) => total + value * right[index], 0);
}

function midpoint(lower: number, upper: number, imageSize: number): number {
  const native = Math.max(0, Math.min(imageSize - 1, (lower + upper - 1) / 2));
  const rounded = Float32Array.of(native);
  const containingPixel = (centre: number) => Math.floor(centre + 0.5);
  if (containingPixel(rounded[0]) > containingPixel(native)) {
    // Move one float32 toward the exact midpoint when round-to-even crossed its pixel edge.
    new Uint32Array(rounded.buffer)[0]--;
  }
  return rounded[0];
}

function scoreBox(scene: PointingScene, box: Box, sourceRow: number): number {
  const {query, width, height} = scene;
  if (query.kind === 'tinyclip') {
    return query.imageComplete[sourceRow] === 1
      ? dot(query.embedding, query.imageEmbeddings[sourceRow])
      : NaN;
  }
  if (query.kind === 'phrase-selected') {
    if (query.sourceRows[sourceRow] === 0xffffffff) return NaN;
    const confidence = query.confidence[sourceRow];
    if (Number.isNaN(confidence)) return -1;
    return confidence >= 0 && confidence <= 1 ? confidence : NaN;
  }
  return Math.max(
    ...query.patches.flatMap((vector, patchIndex) => {
      if (!query.patchValidity[patchIndex]) return [];
      const [tensorWidth, tensorHeight] = query.mapping?.tensorSize ?? [width, height];
      const xNumerator = (2 * (patchIndex % query.columns) + 1) * tensorWidth;
      const yNumerator = (2 * Math.floor(patchIndex / query.columns) + 1) * tensorHeight;
      // A float32 edge times twice the patch count is exact in float64 at these sizes.
      if (query.mapping) {
        const tensorX = xNumerator / (2 * query.columns);
        const tensorY = yNumerator / (2 * query.rows);
        const {left, top, width: contentWidth, height: contentHeight} = query.mapping.tensorContent;
        if (
          tensorX < left ||
          tensorX >= left + contentWidth ||
          tensorY < top ||
          tensorY >= top + contentHeight
        )
          return [];
        const [scaleX, scaleY, offsetX, offsetY] = query.mapping.tensorToSource.map(Math.fround);
        const sourceX = tensorX * scaleX + offsetX;
        const sourceY = tensorY * scaleY + offsetY;
        if (sourceX < box[0] || sourceX >= box[2] || sourceY < box[1] || sourceY >= box[3])
          return [];
      } else if (
        xNumerator < box[0] * 2 * query.columns ||
        xNumerator >= box[2] * 2 * query.columns ||
        yNumerator < box[1] * 2 * query.rows ||
        yNumerator >= box[3] * 2 * query.rows
      ) {
        return [];
      }
      const norm = Math.hypot(...vector);
      const similarity = dot(query.exemplar, vector) / (Math.hypot(...query.exemplar) * norm);
      return Number.isFinite(similarity) ? [similarity] : [];
    })
  );
}

/** Direct float64 cosine, exhaustive background distance and sorted-list greedy box NMS. */
export function computePointingOnCPU(scene: PointingScene) {
  const {width, height, query, parameters} = scene;
  const limit = Math.min(scene.liveCount, scene.boxes.length);
  const queryValid =
    query.kind === 'phrase-selected' ||
    (query.complete &&
      (query.kind === 'tinyclip' ||
        (query.exemplar.every(Number.isFinite) && Math.hypot(...query.exemplar) > 0)));
  const parametersValid =
    (query.kind === 'phrase-selected' ||
      (Math.abs(parameters.minimumSimilarity) <= 1 &&
        Math.abs(parameters.confidenceMidpoint) <= 1 &&
        parameters.confidenceScale >= Math.fround(0.001) &&
        parameters.confidenceScale <= 64)) &&
    parameters.intersectionOverUnionThreshold >= 0 &&
    parameters.intersectionOverUnionThreshold <= 1;
  const candidates: {box: Box; point: Point; score: number; instance: number}[] = [];
  let invalidCount = 0;
  if (queryValid && parametersValid) {
    for (const [instance, values] of scene.boxes.slice(0, limit).entries()) {
      const clip = (value: number, upper: number) => Math.max(0, Math.min(value, upper));
      const box: Box = [
        clip(values[0], width),
        clip(values[1], height),
        clip(values[2], width),
        clip(values[3], height)
      ];
      const horizontal = Math.fround(box[2] - box[0]);
      const vertical = Math.fround(box[3] - box[1]);
      const minimumNormal = 2 ** -126;
      const rawScore = scoreBox(scene, box, instance);
      if (
        values.some(value => !Number.isFinite(value)) ||
        box.some(value => value > 0 && value < minimumNormal) ||
        horizontal < minimumNormal ||
        vertical < minimumNormal ||
        Math.fround(horizontal * vertical) < minimumNormal ||
        !Number.isFinite(rawScore)
      ) {
        invalidCount++;
        continue;
      }
      const score = Math.max(-1, Math.min(1, rawScore));
      if (query.kind !== 'phrase-selected' && score < parameters.minimumSimilarity) continue;
      const mask = scene.masks?.[instance];
      const point: Point | undefined = mask
        ? mask.complete
          ? maskInterior(width, height, mask.values)
          : undefined
        : [midpoint(box[0], box[2], width), midpoint(box[1], box[3], height)];
      if (point) {
        candidates.push({box, point, score, instance});
      } else {
        invalidCount++;
      }
    }
  }
  const originalRow = (slot: number) =>
    query.kind === 'phrase-selected' ? query.sourceRows[slot] : slot;
  const packedThreshold = Math.fround(parameters.intersectionOverUnionThreshold);
  const survivors: typeof candidates = [];
  for (const candidate of candidates.sort(
    (left, right) =>
      right.score - left.score || originalRow(left.instance) - originalRow(right.instance)
  )) {
    // Evaluate endpoint geometry in float64, then round the quotient once for the strict cutoff.
    if (
      survivors.every(
        keep => Math.fround(rectangleOverlap(candidate.box, keep.box)) <= packedThreshold
      )
    ) {
      survivors.push(candidate);
    }
  }
  const points = survivors.slice(0, scene.capacity).map(({point: [x, y], score, instance}) => ({
    point: [x, y, (x + 0.5) / width, (y + 0.5) / height],
    confidence:
      query.kind === 'phrase-selected'
        ? query.confidence[instance]
        : 1 / (1 + Math.exp(-parameters.confidenceScale * (score - parameters.confidenceMidpoint))),
    instance: query.kind === 'phrase-selected' ? query.sourceRows[instance] : instance
  }));
  const overflow = Number(survivors.length > scene.capacity);
  return {
    points,
    status: {
      count: points.length,
      requiredCount: survivors.length,
      overflow,
      invalidCount,
      complete: Number(
        queryValid &&
          parametersValid &&
          scene.detectorComplete === true &&
          limit === scene.liveCount &&
          (query.kind !== 'dinov2' || query.featureComplete === true) &&
          invalidCount === 0 &&
          overflow === 0
      )
    }
  };
}

export function createTinyCLIPPointingScene(): PointingScene {
  const width = 12;
  const height = 7;
  const offsetIsland = new Float32Array(width * height).fill(-1);
  for (let row = 0; row < 3; row++) {
    for (let column = 4; column <= 6; column++) offsetIsland[row * width + column] = 1;
  }
  offsetIsland[2] = offsetIsland[3] = 1;
  return {
    width,
    height,
    boxes: [
      [0, 0, 7, 7],
      [7, 2, 12, 7],
      [8, 3, 13, 7],
      [0, 0, 7, 7],
      [0, 4, 2, 7],
      [8, 0, 12, 2]
    ],
    liveCount: 5,
    detectorComplete: true,
    capacity: 3,
    masks: [
      {values: offsetIsland, complete: true},
      {values: new Uint32Array(width * height), complete: true}
    ],
    parameters: {
      minimumSimilarity: Math.fround(0.6),
      intersectionOverUnionThreshold: 0.5,
      confidenceMidpoint: Math.fround(0.6),
      confidenceScale: 2
    },
    query: {
      kind: 'tinyclip',
      embedding: [1, 0],
      imageEmbeddings: [
        [1, 0],
        [1, 0],
        [Math.fround(0.6), Math.fround(0.8)],
        [1, 0],
        [0, 1],
        [1, 0]
      ],
      imageComplete: [1, 1, 1, 1, 1, 1],
      complete: true
    }
  };
}

/** A 5x5 foreground square with a zero-logit hole just above its center. */
export function fillPointingMaskWithHole(scene: PointingScene): void {
  const values = scene.masks![0]!.values;
  values.fill(0);
  for (let y = 1; y <= 5; y++) {
    for (let x = 1; x <= 5; x++) values[y * scene.width + x] = 1;
  }
  values[2 * scene.width + 3] = 0;
}

export function createDINOv2PointingScene(): PointingScene {
  return {
    width: 12,
    height: 6,
    boxes: [
      [4, 0, 8, 3],
      [0, 3, 12, 6],
      [8, 0, 12, 3],
      [8, 0, 9, 2]
    ],
    liveCount: 4,
    detectorComplete: true,
    capacity: 1,
    parameters: {
      minimumSimilarity: 0.5,
      intersectionOverUnionThreshold: 0.5,
      confidenceMidpoint: 0.5,
      confidenceScale: 4
    },
    query: {
      kind: 'dinov2',
      exemplar: [Math.fround(1e20), 0],
      columns: 3,
      rows: 2,
      patches: [
        [2, 0],
        [3, 4],
        [-2, 0],
        [4, 0],
        [Math.fround(3e20), Math.fround(3e20)],
        [Math.fround(4e20), Math.fround(3e20)]
      ],
      patchValidity: [1, 1, 1, 0, 1, 1],
      complete: true,
      featureComplete: true
    }
  };
}

export function createPatchEdgeScene(): PointingScene {
  const aboveFirstCenter = Math.fround(4 / 3);
  return {
    width: 8,
    height: 1,
    boxes: [
      [0, 0, aboveFirstCenter, 1],
      [aboveFirstCenter, 0, 3, 1],
      [3, 0, 4, 1],
      [4, 0, 5, 1],
      [6, 0, 8, 1]
    ],
    liveCount: 5,
    detectorComplete: true,
    capacity: 5,
    parameters: {...createDINOv2PointingScene().parameters, minimumSimilarity: 0},
    query: {
      kind: 'dinov2',
      exemplar: [1, 0],
      columns: 3,
      rows: 1,
      patches: [
        [1, 0],
        [1, 0],
        [0, 0]
      ],
      patchValidity: [1, 1, 1],
      complete: true,
      featureComplete: true
    }
  };
}

export function createNarrowBoxScene(): PointingScene {
  return {
    width: 1,
    height: 1,
    boxes: [
      [1 - 2 ** -24, 0, 1, 1],
      [0, 0, 2 ** -70, 2 ** -70]
    ],
    liveCount: 2,
    detectorComplete: true,
    capacity: 2,
    parameters: createTinyCLIPPointingScene().parameters,
    query: {
      kind: 'tinyclip',
      embedding: [1, 0],
      imageEmbeddings: [
        [1, 0],
        [1, 0]
      ],
      imageComplete: [1, 1],
      complete: true
    }
  };
}

export function createPixelCentreScene(size: 1 | 2): PointingScene {
  const mask = new Uint32Array(size * size);
  mask[0] = 1;
  return {
    width: size,
    height: size,
    boxes: [[0, 0, 1, 1]],
    liveCount: 1,
    detectorComplete: true,
    capacity: 2,
    masks: [{values: mask, complete: true}],
    parameters: createTinyCLIPPointingScene().parameters,
    query: {
      kind: 'tinyclip',
      embedding: [1, 0],
      imageEmbeddings: [[1, 0]],
      imageComplete: [1],
      complete: true
    }
  };
}

export function createCroppedPatchScene(): PointingScene {
  const patchValidity = Array.from({length: 256}, (_, row) => Number(row < 2));
  return {
    width: 448,
    height: 224,
    boxes: [
      [118, 6, 120, 8],
      [13, 6, 15, 8],
      [104, 6, 106, 8]
    ],
    liveCount: 3,
    detectorComplete: true,
    capacity: 3,
    parameters: createDINOv2PointingScene().parameters,
    query: {
      kind: 'dinov2',
      exemplar: [1, 0],
      columns: 16,
      rows: 16,
      patches: [
        [1, 0],
        [Math.fround(0.6), Math.fround(0.8)],
        ...Array.from({length: 254}, () => [0, 0])
      ],
      patchValidity,
      complete: true,
      featureComplete: true,
      mapping: {
        tensorSize: [224, 224],
        tensorContent: {left: 0, top: 0, width: 224, height: 224},
        tensorToSource: [1, 1, 112, 0]
      }
    }
  };
}

export function createPhrasePointingScene() {
  const result = {
    boxes: [
      {phrase: 'table', box: [0, 0, 2, 2] as const},
      {phrase: 'chair', box: [0, 0, 3, 3] as const},
      {phrase: 'chair', box: [15, 20, 30, 40] as const, confidence: 0.25}
    ],
    status: {complete: 1 as const, invalidCount: 0}
  };
  const foreground = new Uint32Array(40 * 40);
  foreground[0] = 1;
  const scene: PointingScene = {
    width: 40,
    height: 40,
    boxes: [result.boxes[1].box, result.boxes[2].box],
    liveCount: 2,
    detectorComplete: true,
    capacity: 2,
    masks: [{values: foreground, complete: true}],
    parameters: {...createTinyCLIPPointingScene().parameters, minimumSimilarity: 1},
    query: {kind: 'phrase-selected', sourceRows: [1, 2], confidence: [NaN, 0.25]}
  };
  return {result, scene};
}

export function createMidpointBoundaryScene(): PointingScene {
  return {
    ...createPixelCentreScene(2),
    height: 1,
    capacity: 1,
    masks: undefined,
    boxes: [[0.75 - 2 ** -24, 0, 1.25, 1]]
  };
}

export function createSourceOrderScene(sourceRows: readonly number[]): PointingScene {
  return {
    width: 1,
    height: 2,
    boxes: [
      [0, 0, 1, 1],
      [0, 0, 1, 1]
    ],
    liveCount: 2,
    detectorComplete: true,
    capacity: 2,
    parameters: {
      ...createTinyCLIPPointingScene().parameters,
      intersectionOverUnionThreshold: 0.5
    },
    query: {kind: 'phrase-selected', sourceRows, confidence: [NaN, NaN]}
  };
}

export function createCancellingCosineScene(): PointingScene {
  return {
    ...createPixelCentreScene(1),
    capacity: 1,
    masks: undefined,
    parameters: {
      ...createTinyCLIPPointingScene().parameters,
      minimumSimilarity: 0
    },
    query: {
      kind: 'dinov2',
      exemplar: [1, 2 ** -13, 1],
      patches: [[1, -(2 ** -13), -1]],
      patchValidity: [1],
      columns: 1,
      rows: 1,
      complete: true,
      featureComplete: true
    }
  };
}

// Four disjoint boxes each contain exactly one of the equally spaced patch centres.
// This lets a closed-form ranking independently check the exhaustive oracle.
export function createSeededPointingCases(kind: OracleQuery['kind']) {
  let state = 0xa20f38b5;
  function sample(limit: number) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state >>> 8) % limit;
  }
  return Array.from({length: 24}, (_, caseIndex) => {
    const width = 13;
    const height = 7;
    const boxes: Box[] = Array.from({length: 4}, (_, row) => [
      (13 * row + sample(4)) / 4,
      sample(7) / 4,
      (13 * (row + 1) - sample(4)) / 4,
      4 + sample(13) / 4
    ]);
    const rankingValues = [0.875, 0.5, 0.25, -0.75];
    for (let row = 3; row > 0; row--) {
      const other = sample(row + 1);
      [rankingValues[other], rankingValues[row]] = [rankingValues[row], rankingValues[other]];
    }
    const liveCount = [4, 3, 1, 0, 4, 4][caseIndex % 6];
    const invalidRows = new Set<number>();
    const availability = [1, 1, 1, 1];
    const sourceRows = [17, 3, 42, 1];
    const confidences = rankingValues.map(value => (value < 0 ? NaN : value));
    if (caseIndex % 6 === 4) {
      boxes[0] = [NaN, 0, 3, 7];
      boxes[1] = [3, 0, Infinity, 7];
      availability[2] = kind === 'tinyclip' ? 2 : 0;
      sourceRows[2] = 0xffffffff;
      invalidRows.add(0).add(1).add(2);
    }
    const complete = caseIndex % 6 !== 5;
    if (!complete && kind === 'phrase-selected') {
      confidences[1] = Infinity;
      invalidRows.add(1);
    }
    const sideComponent = (2 + sample(4)) / 8;
    const vectors = rankingValues.map(value => [value, sideComponent]);
    const query: OracleQuery =
      kind === 'phrase-selected'
        ? {kind, sourceRows, confidence: confidences}
        : kind === 'tinyclip'
          ? {
              kind,
              embedding: [1, 0],
              imageEmbeddings: vectors,
              imageComplete: availability,
              complete
            }
          : {
              kind,
              exemplar: [1, 0],
              patches: vectors,
              patchValidity: availability,
              columns: 4,
              rows: 1,
              complete,
              featureComplete: true
            };
    const scene: PointingScene = {
      width,
      height,
      boxes,
      liveCount,
      capacity: 3,
      detectorComplete: true,
      query,
      parameters: {
        minimumSimilarity: -1,
        intersectionOverUnionThreshold: 0.5,
        confidenceMidpoint: -0.125,
        confidenceScale: 1.5
      }
    };
    const expectedRows =
      !complete && kind !== 'phrase-selected'
        ? []
        : Array.from({length: liveCount}, (_, row) => row)
            .filter(row => !invalidRows.has(row))
            .sort((left, right) => rankingValues[right] - rankingValues[left]);
    const overflow = Number(expectedRows.length > scene.capacity);
    const expected = {
      points: expectedRows.slice(0, scene.capacity).map(row => {
        const [left, top, right, bottom] = boxes[row];
        const point = [(left + right - 1) / 2, (top + bottom - 1) / 2];
        const signal = rankingValues[row];
        const cosine =
          kind === 'dinov2' ? signal / Math.sqrt(signal ** 2 + sideComponent ** 2) : signal;
        return {
          point: [...point, (point[0] + 0.5) / 13, (point[1] + 0.5) / 7],
          instance: kind === 'phrase-selected' ? sourceRows[row] : row,
          confidence:
            kind === 'phrase-selected'
              ? confidences[row]
              : 1 / (1 + Math.exp(-1.5 * (cosine + 0.125)))
        };
      }),
      status: {
        count: Math.min(scene.capacity, expectedRows.length),
        requiredCount: expectedRows.length,
        overflow,
        invalidCount: invalidRows.size,
        complete: Number(
          (complete || kind === 'phrase-selected') && invalidRows.size === 0 && !overflow
        )
      }
    };
    return {scene, expected};
  });
}
