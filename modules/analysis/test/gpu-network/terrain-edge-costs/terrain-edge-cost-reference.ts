// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TerrainPoint} from './terrain-edge-cost-fixtures';

type ProfileVertex = {point: TerrainPoint; sourceEdgeRow: number; elevation: number};
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;

/** Binary64 computations, rounding output XY once before independent fixture sampling. */
export function getTerrainEdgeCostsReference(
  parts: readonly (readonly TerrainPoint[])[],
  maximumSegmentLength: number,
  elevationAt: (point: TerrainPoint) => number,
  options: {
    closedLines?: boolean;
    capacity?: number;
    maximumPieceCount?: number;
    sourceFeatureRows?: readonly number[];
  } = {}
) {
  let sourcePartStart = 0;
  let approximation = 0;
  const capacity = options.capacity ?? Infinity;
  const maximumPieceCount = options.maximumPieceCount ?? Infinity;
  const allProfiles = parts.map(part => {
    const base = sourcePartStart;
    sourcePartStart += part.length;
    const first = part[0];
    const last = part.at(-1);
    const hasExplicitClosure =
      options.closedLines &&
      part.length > 1 &&
      first &&
      last &&
      Object.is(first[0], last[0]) &&
      Object.is(first[1], last[1]);
    const vertices = hasExplicitClosure ? part.slice(0, -1) : part;
    const profile: ProfileVertex[] = [];
    for (const [row, start] of vertices.entries()) {
      const end =
        row + 1 < vertices.length
          ? vertices[row + 1]
          : options.closedLines && vertices.length > 1
            ? vertices[0]
            : undefined;
      const east = end ? end[0] - start[0] : 0;
      const north = end ? end[1] - start[1] : 0;
      const distance = Math.hypot(east, north);
      const requested =
        maximumSegmentLength > 0 ? Math.max(1, Math.ceil(distance / maximumSegmentLength)) : 1;
      if (requested > maximumPieceCount) approximation = 1;
      const pieces = Math.min(requested, maximumPieceCount);
      for (let piece = 0; piece < pieces; piece++) {
        const fraction = piece / pieces;
        const point: TerrainPoint = [
          Math.fround(start[0] + east * fraction),
          Math.fround(start[1] + north * fraction)
        ];
        profile.push({point, sourceEdgeRow: base + row, elevation: elevationAt(point)});
      }
    }
    return profile;
  });
  const requiredVertexCount = allProfiles.reduce((count, profile) => count + profile.length, 0);
  const overflow = Number(requiredVertexCount > capacity);
  const offsets = [0];
  const summaries = allProfiles.map(profile => {
    const remaining = capacity - offsets[offsets.length - 1];
    const emitted = profile.slice(0, remaining);
    const end = offsets[offsets.length - 1] + emitted.length;
    offsets.push(end);
    const hasWholePart = !overflow || end < capacity;
    const legs = emitted.map((current, index) => {
      const next =
        emitted[index + 1] ??
        (hasWholePart && options.closedLines && emitted.length > 1 ? emitted[0] : undefined);
      if (!next) return undefined;
      const east = next.point[0] - current.point[0];
      const north = next.point[1] - current.point[1];
      const run = Math.hypot(east, north);
      if (
        maximumSegmentLength > 0 &&
        run - maximumSegmentLength > maximumSegmentLength * 2 ** -20
      ) {
        approximation = 1;
      }
      if (!Number.isFinite(current.elevation) || !Number.isFinite(next.elevation)) return undefined;
      const rise = next.elevation - current.elevation;
      const grade = run > 0 ? rise / run : 0;
      return {run, rise, grade, length: Math.hypot(east, north, rise)};
    });
    const segmentGrades = legs.map(leg => leg?.grade ?? NaN);
    if (
      !hasWholePart ||
      !emitted.length ||
      emitted.some(vertex => !Number.isFinite(vertex.elevation))
    ) {
      return {
        emitted,
        segmentGrades,
        horizontalLength: NaN,
        length3D: NaN,
        ascent: NaN,
        descent: NaN,
        grade: NaN,
        forwardCosts: Infinity,
        reverseCosts: Infinity,
        lineValidity: 0
      };
    }
    const measured = legs.filter(leg => leg !== undefined);
    const sum = (valueFor: (leg: NonNullable<(typeof legs)[number]>) => number) =>
      measured.reduce((total, leg) => total + valueFor(leg), 0);
    const horizontalLength = sum(leg => leg.run);
    // Evaluate travel time via the speed in kilometres/hour, independently of the shader.
    const seconds = (run: number, grade: number) =>
      (run / 1000 / (6 * Math.exp(-3.5 * Math.abs(grade + 0.05)))) * 3600;
    const legLimit =
      measured.length <= 1 ? MAXIMUM_FLOAT32 : 2 ** (127 - Math.ceil(Math.log2(measured.length)));
    const directionalCost = (direction: number) => {
      const times = measured.map(leg => seconds(leg.run, direction * leg.grade));
      const total = times.reduce((sumSeconds, time) => sumSeconds + time, 0);
      const safeTermCeiling = Math.min(legLimit, Math.exp(88.7227));
      return total <= MAXIMUM_FLOAT32 && times.every(time => time <= safeTermCeiling)
        ? total
        : Infinity;
    };
    return {
      emitted,
      segmentGrades,
      horizontalLength,
      length3D: sum(leg => leg.length),
      ascent: sum(leg => (leg.rise > 0 ? leg.rise : 0)),
      descent: sum(leg => (leg.rise < 0 ? -leg.rise : 0)),
      grade:
        options.closedLines || horizontalLength === 0
          ? 0
          : (emitted[emitted.length - 1].elevation - emitted[0].elevation) / horizontalLength,
      forwardCosts: directionalCost(1),
      reverseCosts: directionalCost(-1),
      lineValidity: 1
    };
  });

  const profile = summaries.flatMap(part => part.emitted);
  const unresolvedCount = summaries.filter(
    part => !Number.isFinite(part.forwardCosts) || !Number.isFinite(part.reverseCosts)
  ).length;
  return {
    positions: profile.flatMap(vertex => [...vertex.point]),
    elevations: profile.map(vertex => vertex.elevation),
    validity: profile.map(vertex => Number(Number.isFinite(vertex.elevation))),
    sourceEdgeRows: profile.map(vertex => vertex.sourceEdgeRow),
    lineOffsets: offsets,
    segmentGrades: summaries.flatMap(part => part.segmentGrades),
    sourcePartRows: parts.map((_, index) => index),
    sourceFeatureRows: parts.map((_, index) => options.sourceFeatureRows?.[index] ?? index),
    horizontalLength: summaries.map(part => part.horizontalLength),
    length3D: summaries.map(part => part.length3D),
    ascent: summaries.map(part => part.ascent),
    descent: summaries.map(part => part.descent),
    grade: summaries.map(part => part.grade),
    forwardCosts: summaries.map(part => part.forwardCosts),
    reverseCosts: summaries.map(part => part.reverseCosts),
    lineValidity: summaries.map(part => part.lineValidity),
    status: {
      count: parts.length,
      requiredCount: parts.length,
      vertexCount: profile.length,
      requiredVertexCount,
      overflow,
      approximation,
      unresolvedCount,
      complete: Number(!overflow && !approximation && !unresolvedCount)
    }
  };
}
