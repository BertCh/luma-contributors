// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number];
type Part = {kind: 'point' | 'line' | 'shell' | 'hole'; vertices: readonly Point[]};
type Feature = readonly Part[];

/** Fixtures distinguish payload signs, widths, word alignment and multipart accounting. */
export const CODEC_FEATURES: readonly Feature[] = [
  [
    {
      kind: 'line',
      vertices: [
        [0, 0],
        [100, 10],
        [200, 0],
        [255, 0]
      ]
    }
  ],
  [{kind: 'point', vertices: [[120, 120]]}],
  [
    {
      kind: 'shell',
      vertices: [
        [0, 0],
        [0, 170],
        [170, 170],
        [170, 0],
        [0, 0]
      ]
    },
    {
      kind: 'hole',
      vertices: [
        [40, 40],
        [40, 90],
        [90, 90],
        [90, 40],
        [40, 40]
      ]
    }
  ],
  [{kind: 'point', vertices: [[255, 255]]}]
];

export const REVERSE_DISTANCE_FEATURES: readonly Feature[] = [
  [
    {
      kind: 'line',
      vertices: [
        [10, -8],
        [12.5, -8]
      ]
    },
    {kind: 'point', vertices: [[15, -8]]}
  ]
];

export const REVERSE_DISTANCE_EXTENT = [10, -8, 15, 2] as const;
export const CODEC_EXTENT: readonly [number, number, number, number] = [0, 0, 255, 255];

export function flattenFeatures(features: readonly Feature[]) {
  const positions: number[] = [];
  const featureOffsets = [0];
  const partOffsets = [0];
  const partKinds: number[] = [];
  for (const feature of features) {
    for (const part of feature) {
      partKinds.push(['point', 'line', 'shell', 'hole'].indexOf(part.kind));
      for (const point of part.vertices) positions.push(...point);
      partOffsets.push(positions.length / 2);
    }
    featureOffsets.push(partKinds.length);
  }
  return {
    positions: Float32Array.from(positions),
    featureOffsets: Uint32Array.from(featureOffsets),
    partOffsets: Uint32Array.from(partOffsets),
    partKinds: Uint32Array.from(partKinds)
  };
}

function pointSegmentDistance(point: Point, start: Point, end: Point): number {
  const directionX = end[0] - start[0];
  const directionY = end[1] - start[1];
  const squaredLength = directionX ** 2 + directionY ** 2;
  const along =
    squaredLength === 0
      ? 0
      : Math.max(
          0,
          Math.min(
            1,
            ((point[0] - start[0]) * directionX + (point[1] - start[1]) * directionY) /
              squaredLength
          )
        );
  return Math.hypot(
    point[0] - (start[0] + along * directionX),
    point[1] - (start[1] + along * directionY)
  );
}

function simplify(vertices: readonly Point[], tolerance: number): readonly Point[] {
  if (vertices.length < 3 || tolerance === 0) return vertices;
  const start = vertices[0];
  const end = vertices[vertices.length - 1];
  let splitRow = -1;
  let maximum = tolerance;
  for (let row = 1; row + 1 < vertices.length; row++) {
    const distance = pointSegmentDistance(vertices[row], start, end);
    if (distance > maximum) {
      splitRow = row;
      maximum = distance;
    }
  }
  if (splitRow === -1) return [start, end];
  return [
    ...simplify(vertices.slice(0, splitRow + 1), tolerance).slice(0, -1),
    ...simplify(vertices.slice(splitRow), tolerance)
  ];
}

function getRingAnchors(vertices: readonly Point[]): readonly number[] {
  const priorities = Array<number>(vertices.length).fill(0);
  function split(first: number, last: number, parent: number) {
    let farthest = first;
    let maximum = 0;
    for (let index = first + 1; index < last; index++) {
      const distance = pointSegmentDistance(vertices[index], vertices[first], vertices[last]);
      if (distance > maximum) {
        maximum = distance;
        farthest = index;
      }
    }
    if (farthest === first) return;
    const importance = Math.min(parent, maximum);
    priorities[farthest] = importance;
    split(first, farthest, importance);
    split(farthest, last, importance);
  }
  split(0, vertices.length - 1, Infinity);
  return vertices
    .slice(1, -1)
    .map((_, index) => index + 1)
    .sort((first, second) => priorities[second] - priorities[first] || first - second)
    .slice(0, 2);
}

function segments(feature: Feature): (readonly [Point, Point])[] {
  return feature.flatMap(({vertices}) =>
    vertices.length === 1
      ? [[vertices[0], vertices[0]] as const]
      : vertices.slice(1).map((point, index) => [vertices[index], point] as const)
  );
}

type Interval = [number, number];

function slab(origin: number, slope: number, lower: number, upper: number): Interval | undefined {
  if (slope === 0) return origin >= lower && origin <= upper ? [0, 1] : undefined;
  const first = (lower - origin) / slope;
  const second = (upper - origin) / slope;
  return [Math.min(first, second), Math.max(first, second)];
}

function addInterval(intervals: Interval[], lower: number, upper: number): void {
  const start = Math.max(0, lower);
  const end = Math.min(1, upper);
  if (start <= end) intervals.push([start, end]);
}

// Independent free-space decision. The r-neighborhood of a segment is the union of two
// disks and a rectangle. Intersect their union with the source segment's parameter domain.
function edgeIsCovered(
  edge: readonly [Point, Point],
  boundary: ReturnType<typeof segments>,
  radius: number
): boolean {
  const [start, end] = edge;
  const dx = end[0] - start[0];
  const dy = end[1] - start[1];
  const sourceLength = Math.hypot(dx, dy);
  const covered: Interval[] = [];
  for (const [first, second] of boundary) {
    for (const center of [first, second]) {
      const cx = center[0] - start[0];
      const cy = center[1] - start[1];
      const normalDistance = Math.abs(cx * dy - cy * dx) / sourceLength;
      if (normalDistance <= radius) {
        const middle = (cx * dx + cy * dy) / sourceLength ** 2;
        const halfWidth =
          Math.sqrt((radius - normalDistance) * (radius + normalDistance)) / sourceLength;
        addInterval(covered, middle - halfWidth, middle + halfWidth);
      }
    }
    const tx = second[0] - first[0];
    const ty = second[1] - first[1];
    const length = Math.hypot(tx, ty);
    if (length === 0) continue;
    const sx = start[0] - first[0];
    const sy = start[1] - first[1];
    const along = slab((sx * tx + sy * ty) / length, (dx * tx + dy * ty) / length, 0, length);
    const across = slab(
      (sx * ty - sy * tx) / length,
      (dx * ty - dy * tx) / length,
      -radius,
      radius
    );
    if (along && across)
      addInterval(covered, Math.max(along[0], across[0]), Math.min(along[1], across[1]));
  }
  covered.sort(([first], [second]) => first - second);
  let limit = 0;
  for (const [lower, upper] of covered) {
    if (lower > limit) return false;
    limit = Math.max(limit, upper);
    if (limit >= 1) return true;
  }
  return false;
}

function directedDistance(from: Feature, to: Feature): number {
  const boundary = segments(to);
  let maximum = 0;
  for (const edge of segments(from)) {
    const [start, end] = edge;
    if (start[0] === end[0] && start[1] === end[1]) {
      maximum = Math.max(
        maximum,
        Math.min(...boundary.map(([first, second]) => pointSegmentDistance(start, first, second)))
      );
      continue;
    }
    const point = boundary[0][0];
    let lower = 0;
    let upper = Math.max(
      pointSegmentDistance(start, point, point),
      pointSegmentDistance(end, point, point)
    );
    for (let iteration = 0; iteration < 64; iteration++) {
      const radius = (lower + upper) / 2;
      if (edgeIsCovered(edge, boundary, radius)) upper = radius;
      else lower = radius;
    }
    maximum = Math.max(maximum, upper);
  }
  return maximum;
}

function gridCell(
  coordinate: number,
  minimum: number,
  maximum: number,
  gridMaximum: number
): number {
  const buffer = new DataView(new ArrayBuffer(4));
  const integer = (value: number) => {
    buffer.setFloat32(0, value);
    const bits = buffer.getUint32(0);
    const exponent = (bits >>> 23) & 255;
    const significand = (bits & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
    const magnitude = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
    return bits >>> 31 === 0 ? magnitude : -magnitude;
  };
  const origin = integer(minimum);
  const span = integer(maximum) - origin;
  return Number((2n * BigInt(gridMaximum) * (integer(coordinate) - origin) + span) / (2n * span));
}

function area(feature: Feature): number {
  return feature.reduce((total, {kind, vertices}) => {
    if (kind !== 'shell' && kind !== 'hole') return total;
    const signedDoubleArea = vertices
      .slice(1)
      .reduce((cross, [x, y], index) => cross + vertices[index][0] * y - vertices[index][1] * x, 0);
    return total + ((kind === 'hole' ? -1 : 1) * Math.abs(signedDoubleArea)) / 2;
  }, 0);
}

function segmentLengths(feature: Feature): number[] {
  return segments(feature).map(([start, end]) => Math.hypot(end[0] - start[0], end[1] - start[1]));
}

function writeUnsignedVarint(bytes: number[], value: number): void {
  while (value > 127) {
    bytes.push((value % 128) + 128);
    value = Math.floor(value / 128);
  }
  bytes.push(value);
}

export function computeGeometryQuantizationOracle(
  features: readonly Feature[],
  extent: readonly [number, number, number, number],
  bits: number,
  tolerance: number,
  isValid: (row: number) => boolean = () => true
) {
  const words: number[] = [];
  const byteCounts: number[] = [];
  const wordOffsets = [0];
  const partOffsets = [0];
  const positions: number[] = [];
  const errors: number[] = [];
  const gridMaximum = 2 ** bits - 1;

  for (const [featureRow, feature] of features.entries()) {
    if (!isValid(featureRow)) {
      for (const _part of feature) partOffsets.push(positions.length / 2);
      byteCounts.push(0);
      wordOffsets.push(words.length);
      errors.push(NaN, NaN, NaN, NaN);
      continue;
    }
    const bytes: number[] = [];
    const previous = [0, 0];
    const decoded = feature.map(({kind, vertices}) => {
      const reduced = simplify(vertices, tolerance);
      const anchors = kind === 'shell' || kind === 'hole' ? getRingAnchors(vertices) : [];
      const kept = vertices.filter(
        (point, index) => reduced.includes(point) || anchors.includes(index)
      );
      const decodedVertices = kept.map((point): Point => {
        const components = point.map((coordinate, axis) => {
          const minimum = extent[axis];
          const maximum = extent[axis + 2];
          const lattice = gridCell(coordinate, minimum, maximum, gridMaximum);
          const delta = lattice - previous[axis];
          writeUnsignedVarint(bytes, delta >= 0 ? 2 * delta : -2 * delta - 1);
          previous[axis] = lattice;
          return minimum + ((maximum - minimum) * lattice) / gridMaximum;
        });
        return [components[0], components[1]];
      });
      for (const point of decodedVertices) positions.push(...point);
      partOffsets.push(positions.length / 2);
      return {kind, vertices: decodedVertices};
    });
    const packed = new DataView(new ArrayBuffer(Math.ceil(bytes.length / 4) * 4));
    bytes.forEach((byte, index) => packed.setUint8(index, byte));
    for (let byte = 0; byte < packed.byteLength; byte += 4)
      words.push(packed.getUint32(byte, true));
    byteCounts.push(bytes.length);
    wordOffsets.push(words.length);
    const beforeLengths = segmentLengths(feature);
    const afterLengths = segmentLengths(decoded);
    errors.push(
      Math.max(directedDistance(feature, decoded), directedDistance(decoded, feature)),
      0,
      area(decoded) - area(feature),
      afterLengths.reduce((sum, value) => sum + value, 0) -
        beforeLengths.reduce((sum, value) => sum + value, 0)
    );
  }

  return {words, byteCounts, wordOffsets, partOffsets, positions, errors};
}

/** Decodes a single feature independently of planned retained coordinates and part offsets. */
export function readCodecGridPositions(words: readonly number[], byteCount: number): Point[] {
  const packed = new DataView(new ArrayBuffer(words.length * 4));
  words.forEach((word, index) => packed.setUint32(index * 4, word, true));
  let cursor = 0;
  const readDelta = () => {
    let value = 0;
    let multiplier = 1;
    for (;;) {
      if (cursor >= byteCount) throw new Error('Incomplete varint');
      const byte = packed.getUint8(cursor++);
      value += (byte % 128) * multiplier;
      if (byte < 128) break;
      multiplier *= 128;
    }
    return value % 2 === 0 ? value / 2 : -(value + 1) / 2;
  };
  const points: Point[] = [];
  let x = 0;
  let y = 0;
  while (cursor < byteCount) {
    x += readDelta();
    y += readDelta();
    points.push([x, y]);
  }
  return points;
}

export const UNSAMPLED_GAPS_FEATURES = [
  [
    {
      kind: 'line',
      vertices: [
        [0, 0],
        [5, 0]
      ]
    },
    {kind: 'point', vertices: [[6, 0]]},
    {kind: 'point', vertices: [[7, 0]]},
    {kind: 'point', vertices: [[8, 0]]}
  ]
] as const;

export const NOTCHED_SHELL_FEATURES = [
  [
    {
      kind: 'shell',
      vertices: [
        [0, 0],
        [4095, 0],
        [4095, 4095],
        [0, 4095],
        [0, 1],
        [0.25, 0.25],
        [0, 0]
      ]
    }
  ]
] as const;

export const SHORT_EDGE_FEATURES = [
  [
    {
      kind: 'line',
      vertices: [
        [0, 0],
        [65535, 0],
        [65535, 2 ** -10]
      ]
    }
  ]
] as const;

export const MIDPOINT_FEATURES = [1 - 2 ** -24, 1, 1 + 2 ** -23].map(
  x => [{kind: 'point', vertices: [[x, 0]]}] as const
);

export const NESTED_RING_FEATURES = [
  [
    {
      kind: 'shell',
      vertices: [
        [0, 0],
        [1, 0],
        [2, 0],
        [2, 2],
        [0, 2],
        [0, 0]
      ]
    }
  ]
] as const;
