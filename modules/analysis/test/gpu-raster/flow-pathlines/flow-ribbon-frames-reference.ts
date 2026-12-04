// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type RibbonPoint = readonly [number, number, number];

export type RibbonTrajectory = {
  positions: readonly RibbonPoint[];
  mask?: readonly number[];
};

export type RibbonReference = {
  frames: Float32Array;
  ribbonEdges: Float32Array;
  validity: Uint32Array;
  uncertainCount: number;
  unresolvedCount: number;
  approximation: number;
};

const REVERSAL_TOLERANCE = 1 / 1048576;
const MINIMUM_NORMAL = 2 ** -126;
const AXES: readonly RibbonPoint[] = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1]
];

function subtract(first: RibbonPoint, second: RibbonPoint): RibbonPoint {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function scale(vector: RibbonPoint, factor: number): RibbonPoint {
  return [vector[0] * factor, vector[1] * factor, vector[2] * factor];
}

function dot(first: RibbonPoint, second: RibbonPoint): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function cross(first: RibbonPoint, second: RibbonPoint): RibbonPoint {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function unit(vector: RibbonPoint): RibbonPoint {
  return scale(vector, 1 / Math.hypot(...vector));
}

function projectNormal(direction: RibbonPoint, tangent: RibbonPoint): RibbonPoint {
  return subtract(direction, scale(tangent, dot(direction, tangent)));
}

function getChordAxis(first: RibbonPoint, second: RibbonPoint): RibbonPoint {
  const halfMaximum = Math.fround(3.4028234663852886e38 / 2);
  const halve = first.some(
    (component, axis) =>
      component < 0 !== second[axis] < 0 &&
      Math.fround(Math.abs(component) * 0.5 + Math.abs(second[axis]) * 0.5) >= halfMaximum
  );
  const magnitudeOrder = first.map((component, axis) => {
    const start = halve ? Math.fround(component * 0.5) : component;
    const end = halve ? Math.fround(second[axis] * 0.5) : second[axis];
    const rounded = Math.fround(end - start);
    const [larger, smaller] = Math.abs(start) > Math.abs(end) ? [-start, end] : [end, -start];
    let residual = 0;
    if (smaller !== 0) {
      const largerExponent = Math.max(-126, Math.floor(Math.log2(Math.abs(larger))));
      const smallerExponent = Math.max(-126, Math.floor(Math.log2(Math.abs(smaller))));
      if (largerExponent - smallerExponent > 25) {
        if (rounded === larger && Math.abs(smaller) >= MINIMUM_NORMAL) residual = smaller;
      } else if (Math.abs(smaller) >= 2 ** -103) {
        // Within 25 exponents, float64 holds the two float32 significands and their sum exactly.
        residual = end - start - rounded;
      }
    }
    return {magnitude: Math.abs(rounded), residual: rounded < 0 ? -residual : residual};
  });
  const axis = magnitudeOrder.reduce((least, next, index) => {
    const current = magnitudeOrder[least];
    return next.magnitude < current.magnitude ||
      (next.magnitude === current.magnitude && next.residual < current.residual)
      ? index
      : least;
  }, 0);
  return AXES[axis];
}

function getInitialNormal(tangent: RibbonPoint, axis: RibbonPoint, hint: RibbonPoint): RibbonPoint {
  if (Math.max(...hint.map(Math.abs)) >= MINIMUM_NORMAL) {
    const projected = projectNormal(unit(hint), tangent);
    if (Math.hypot(...projected) > REVERSAL_TOLERANCE) return unit(projected);
  }
  return unit(projectNormal(axis, tangent));
}

function rotateNormal(
  normal: RibbonPoint,
  crossProduct: RibbonPoint,
  sine: number,
  cosine: number
): RibbonPoint {
  if (sine === 0) return normal;
  // Apply the axis-angle matrix directly, independently of the GPU quaternion prefix.
  const angle = Math.atan2(sine, cosine);
  const axis = scale(crossProduct, 1 / sine);
  const perpendicular = cross(axis, normal);
  const alongAxis = dot(axis, normal) * (1 - Math.cos(angle));
  const [normalX, normalY, normalZ] = scale(normal, Math.cos(angle));
  const [turnX, turnY, turnZ] = scale(perpendicular, Math.sin(angle));
  return [
    normalX + turnX + axis[0] * alongAxis,
    normalY + turnY + axis[1] * alongAxis,
    normalZ + turnZ + axis[2] * alongAxis
  ];
}

function roundPoint(point: RibbonPoint): RibbonPoint {
  return [Math.fround(point[0]), Math.fround(point[1]), Math.fround(point[2])];
}

function getChord(first: RibbonPoint, second: RibbonPoint): RibbonPoint | undefined {
  const difference = subtract(second, first);
  return Math.max(...difference.map(Math.abs)) >= MINIMUM_NORMAL ? difference : undefined;
}

/** Float64 serial parallel transport over collapsed runs, using Rodrigues rotations. */
export function computeRibbonFramesReference(
  trajectories: readonly RibbonTrajectory[],
  widthInput: number,
  initialNormal: RibbonPoint = [0, 0, 0]
): RibbonReference {
  const vertexCount = trajectories.reduce(
    (sum, trajectory) => sum + trajectory.positions.length,
    0
  );
  const frames = new Float32Array(9 * vertexCount).fill(NaN);
  const ribbonEdges = new Float32Array(6 * vertexCount).fill(NaN);
  const validity = new Uint32Array(vertexCount);
  const width = Math.fround(widthInput);
  const hint = roundPoint(initialNormal);
  const validParameters =
    Number.isFinite(width) &&
    width >= 2 * MINIMUM_NORMAL &&
    hint.every(Number.isFinite) &&
    (hint.every(component => component === 0) || Math.max(...hint.map(Math.abs)) >= MINIMUM_NORMAL);
  let uncertainCount = 0;
  let unresolvedCount = 0;
  let base = 0;
  for (const trajectory of trajectories) {
    const positions = trajectory.positions.map(roundPoint);
    let current = 0;
    while (current < positions.length) {
      if (trajectory.mask?.[current] === 0) {
        current++;
        continue;
      }
      if (!validParameters || !positions[current].every(Number.isFinite)) {
        unresolvedCount++;
        current++;
        continue;
      }
      const groups: {position: RibbonPoint; rows: number[]}[] = [];
      while (
        current < positions.length &&
        trajectory.mask?.[current] !== 0 &&
        positions[current].every(Number.isFinite)
      ) {
        const position = positions[current];
        const previous = groups.at(-1);
        if (previous?.position.every((component, axis) => component === position[axis])) {
          previous.rows.push(base + current);
        } else {
          groups.push({position, rows: [base + current]});
        }
        current++;
      }

      let previousTangent: RibbonPoint | undefined;
      let normal: RibbonPoint = [0, 0, 0];
      for (const [groupIndex, {position, rows}] of groups.entries()) {
        const following = groups[groupIndex + 1]?.position;
        const previous = groups[groupIndex - 1]?.position;
        const outgoing = following && getChord(position, following);
        const chord = outgoing ?? (previous && getChord(previous, position));
        if (!chord) {
          unresolvedCount += rows.length;
          previousTangent = undefined;
          continue;
        }
        const tangent = unit(chord);
        if (!previousTangent) {
          // A directionless group can restart a run, so select the actual chord's endpoints.
          const axis =
            outgoing && following
              ? getChordAxis(position, following)
              : getChordAxis(previous ?? position, position);
          normal = getInitialNormal(tangent, axis, hint);
        } else {
          const axisSine = cross(previousTangent, tangent);
          const sine = Math.hypot(...axisSine);
          const cosine = dot(previousTangent, tangent);
          if (cosine < 0 && sine <= REVERSAL_TOLERANCE) {
            uncertainCount++;
            // Keep the side through the exact reversal, then rotate from -previous to tangent.
            normal = rotateNormal(normal, scale(axisSine, -1), sine, -cosine);
          } else {
            normal = rotateNormal(normal, axisSine, sine, cosine);
          }
        }
        normal = unit(projectNormal(normal, tangent));
        const binormal = unit(cross(tangent, normal));
        previousTangent = tangent;
        const offset = scale(normal, width / 2);
        if (offset.some(component => component !== 0 && Math.abs(component) < MINIMUM_NORMAL)) {
          unresolvedCount += rows.length;
          continue;
        }
        const minusEdge = roundPoint(subtract(position, offset));
        const plusEdge = roundPoint(subtract(position, scale(offset, -1)));
        if (
          !minusEdge.every(Number.isFinite) ||
          !plusEdge.every(Number.isFinite) ||
          minusEdge.every((component, axis) => component === plusEdge[axis])
        ) {
          unresolvedCount += rows.length;
          continue;
        }
        for (const row of rows) {
          validity[row] = 1;
          frames.set([...tangent, ...normal, ...binormal], 9 * row);
          ribbonEdges.set([...minusEdge, ...plusEdge], 6 * row);
        }
      }
    }
    base += positions.length;
  }
  return {
    frames,
    ribbonEdges,
    validity,
    uncertainCount,
    unresolvedCount,
    approximation: Number(uncertainCount > 0)
  };
}

/** Integer-axis quarter turns avoid trig residuals changing a least-aligned axis tie. */
export function makeQuarterTurnTrajectory(sampleCount: number, rise: number): RibbonTrajectory {
  const quarterCircle = [
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1]
  ] as const;
  return {
    positions: Array.from({length: sampleCount}, (_, row): RibbonPoint => {
      const [positionX, positionY] = quarterCircle[row % quarterCircle.length];
      return [positionX, positionY, rise * row];
    })
  };
}
