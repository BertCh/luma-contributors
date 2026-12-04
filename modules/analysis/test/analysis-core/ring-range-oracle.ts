// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type RingPoint = readonly [number, number];
export type RingSegment = readonly [number, number, number, number];
type IntegerPoint = readonly [bigint, bigint];

/** Decode binary32 as integer steps of the smallest subnormal, 2^-149. */
function getIntegerCoordinate(value: number): bigint {
  const bytes = new DataView(new ArrayBuffer(4));
  bytes.setFloat32(0, value);
  const bits = bytes.getUint32(0);
  const exponent = (bits >>> 23) & 255;
  const fraction = bits & 0x7fffff;
  const units =
    exponent === 0 ? BigInt(fraction) : BigInt(2 ** 23 + fraction) * 2n ** BigInt(exponent - 1);
  return bits >>> 31 ? -units : units;
}

function getIntegerPoint([horizontal, vertical]: RingPoint): IntegerPoint {
  return [getIntegerCoordinate(horizontal), getIntegerCoordinate(vertical)];
}

function subtractPoint(first: IntegerPoint, second: IntegerPoint): IntegerPoint {
  return [first[0] - second[0], first[1] - second[1]];
}

function determinant(first: IntegerPoint, second: IntegerPoint): bigint {
  return first[0] * second[1] - first[1] * second[0];
}

function magnitude(value: bigint): bigint {
  return value < 0n ? -value : value;
}

/** Fan triangulation in integer coordinate units. The resulting area is the integer times 2^-299. */
export function getTwiceRingArea(ring: readonly RingPoint[]): bigint {
  const points = ring.map(getIntegerPoint);
  let total = 0n;
  for (let index = 1; index + 1 < points.length; index++) {
    total += determinant(
      subtractPoint(points[index], points[0]),
      subtractPoint(points[index + 1], points[0])
    );
  }
  return total;
}

export function getExpectedRingArea(twiceArea: bigint): {area: number; overflow: boolean} {
  const absoluteArea = magnitude(twiceArea);
  const sign = twiceArea < 0n ? -1 : 1;
  const largestArea = (2n ** 24n - 1n) * 2n ** 403n;
  if (absoluteArea > largestArea) {
    return {area: sign * (2 ** 24 - 1) * 2 ** 104, overflow: true};
  }
  if (absoluteArea === 0n) return {area: 0, overflow: false};
  if (absoluteArea < 2n ** 173n) return {area: sign * 2 ** -126, overflow: false};
  const shift = absoluteArea.toString(2).length - 24;
  const divisor = 2n ** BigInt(shift);
  const quotient = absoluteArea / divisor;
  const remainder = absoluteArea % divisor;
  const roundUp = 2n * remainder > divisor || (2n * remainder === divisor && quotient % 2n === 1n);
  return {
    area: sign * Number(quotient + (roundUp ? 1n : 0n)) * 2 ** (shift - 299),
    overflow: false
  };
}

/** Exact point-in-polygon for fixtures whose hole-edge midpoint lies strictly off shell edges. */
function containsEdgeMidpoint(shell: readonly RingPoint[], hole: readonly RingPoint[]): boolean {
  const [start, end] = hole.map(getIntegerPoint);
  const midpointDoubled: IntegerPoint = [start[0] + end[0], start[1] + end[1]];
  const doubled = shell
    .map(getIntegerPoint)
    .map(([horizontal, vertical]): IntegerPoint => [2n * horizontal, 2n * vertical]);
  let inside = false;
  for (let index = 0; index < doubled.length; index++) {
    const first = doubled[index];
    const second = doubled[(index + 1) % doubled.length];
    if (first[1] > midpointDoubled[1] === second[1] > midpointDoubled[1]) continue;
    const edge = subtractPoint(second, first);
    const offset = subtractPoint(midpointDoubled, first);
    if (determinant(edge, offset) > 0n === edge[1] > 0n) inside = !inside;
  }
  return inside;
}

/** Expected ring classification and shell index for disjoint or nested fixture boundaries. */
export function getRingTopology(rings: readonly (readonly RingPoint[])[], shellSign = 1) {
  const twiceAreas = rings.map(getTwiceRingArea);
  const holes = twiceAreas.map(area => Number(area * BigInt(shellSign) < 0n));
  const shells = rings.map((ring, index) => {
    if (!holes[index]) return index;
    let smallest = 0xffffffff;
    for (let shell = 0; shell < rings.length; shell++) {
      if (holes[shell] || !containsEdgeMidpoint(rings[shell], ring)) continue;
      if (
        smallest === 0xffffffff ||
        magnitude(twiceAreas[shell]) < magnitude(twiceAreas[smallest])
      ) {
        smallest = shell;
      }
    }
    return smallest;
  });
  return {holes, shells, areas: twiceAreas.map(getExpectedRingArea)};
}

/** Compare the angle of two outgoing edges relative to an incoming edge at the common meeting. */
export function compareRingTurns(
  previous: RingPoint,
  shared: RingPoint,
  firstEnd: RingPoint,
  secondEnd: RingPoint,
  side: 1 | -1
): number {
  const meeting = getIntegerPoint(shared);
  const incoming = subtractPoint(meeting, getIntegerPoint(previous));
  const first = subtractPoint(getIntegerPoint(firstEnd), meeting);
  const second = subtractPoint(getIntegerPoint(secondEnd), meeting);
  // (dot, cross) are coordinates in a basis aligned to the incoming segment. Their exact polar
  // angle orders the choices. A negative horizontal axis is the +pi endpoint of the angle range.
  const turnVector = (outgoing: IntegerPoint): IntegerPoint => [
    incoming[0] * outgoing[0] + incoming[1] * outgoing[1],
    BigInt(side) * determinant(incoming, outgoing)
  ];
  const firstTurn = turnVector(first);
  const secondTurn = turnVector(second);
  const angleClass = ([horizontal, vertical]: IntegerPoint) =>
    vertical < 0n ? 0 : vertical === 0n && horizontal >= 0n ? 1 : 2;
  const order = Math.sign(angleClass(firstTurn) - angleClass(secondTurn));
  if (order) return order;
  const cross = determinant(secondTurn, firstTurn);
  return cross > 0n ? 1 : cross < 0n ? -1 : 0;
}
