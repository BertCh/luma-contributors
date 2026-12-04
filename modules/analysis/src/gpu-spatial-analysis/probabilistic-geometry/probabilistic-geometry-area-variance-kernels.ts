// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {AREA_SIGNED_SUM_WGSL} from './probabilistic-geometry-area-projection-wgsl';
import {PROBABILISTIC_GEOMETRY_ROW_WGSL} from './probabilistic-geometry-kernels';
import {
  MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR,
  MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR,
  MAXIMUM_PROBABILISTIC_GEOMETRY_VERTICES_PER_PAIR
} from './probabilistic-geometry-parameters';

export const AREA_VARIANCE_WORKGROUP_SIZE = 32;

/** One workgroup per pair, with lanes striding the vertices of each ring. */
export function getPolygonAreaVarianceKernel(factorCount: number): {
  declarations: string;
  body: string;
} {
  const lanes = AREA_VARIANCE_WORKGROUP_SIZE;
  const columnCount = Math.max(1, factorCount);
  const independentDeclarations = `var<workgroup> variancePartials: array<f32, ${lanes}>;`;
  const factorDeclarations = /* wgsl */ `
var<workgroup> projectionPartials: array<AreaSignedSum, ${lanes}>;
var<workgroup> projectionVaries: array<u32, ${lanes}>;
var<workgroup> factorVariances: array<f32, ${columnCount}>;

fn collectAreaProjection(
  sum: ptr<function, AreaSignedSum>,
  ringStart: u32,
  ringEnd: u32,
  firstVertex: u32,
  lane: u32
) -> vec2u {
  let factorIndex = lane % ${columnCount}u;
  let factorLane = lane / ${columnCount}u;
  let factorLaneCount = 1u + (${lanes - 1}u - factorIndex) / ${columnCount}u;
  let firstLoading = getAreaUncertainty(firstVertex, factorIndex);
  var varies = 0u;
  var valid = validAreaUncertainty(firstLoading);
  for (var ringRow = ringStart; ringRow < ringEnd; ringRow++) {
    let vertexStart = ringOffsets[ringOffsetsOffset + ringRow];
    let vertexEnd = ringOffsets[ringOffsetsOffset + ringRow + 1u];
    if (vertexEnd - vertexStart < 3u) { valid = false; continue; }
    for (var vertexRow = vertexStart + factorLane; vertexRow < vertexEnd; vertexRow += factorLaneCount) {
      let previousRow = select(vertexRow - 1u, vertexEnd - 1u, vertexRow == vertexStart);
      let nextRow = select(vertexRow + 1u, vertexStart, vertexRow + 1u == vertexEnd);
      let previous = getAreaPosition(previousRow);
      let following = getAreaPosition(nextRow);
      let loading = getAreaUncertainty(vertexRow, factorIndex);
      if (!validAreaUncertainty(loading) || !validProbabilityPoint(previous) ||
          !validProbabilityPoint(following)) { valid = false; continue; }
      varies |= u32(!probabilityPointsCoincide(loading, firstLoading));
      addAreaProjectionVertex(sum, previous, following, loading);
    }
  }
  return vec2u(varies, u32(valid));
}`;
  const declarations = /* wgsl */ `
${PROBABILISTIC_GEOMETRY_ROW_WGSL}
${AREA_SIGNED_SUM_WGSL}
${factorCount ? factorDeclarations : independentDeclarations}

const MAXIMUM_FLOAT: f32 = bitcast<f32>(0x7f7fffffu);
const SQUARE_MAGNITUDE_LIMIT: f32 = 18446744073709551616.0; // 2^64, exclusive
var<workgroup> areaPartials: array<AreaSignedSum, ${lanes}>;
var<workgroup> validPartials: array<u32, ${lanes}>;

fn getAreaPosition(vertexRow: u32) -> vec2f {
  let word = positionsOffset + 2u * vertexRow;
  return vec2f(positions[word], positions[word + 1u]);
}

fn getAreaUncertainty(vertexRow: u32, factorIndex: u32) -> vec2f {
  let word = uncertaintyValuesOffset + 2u * (vertexRow * ${columnCount}u + factorIndex);
  return vec2f(uncertaintyValues[word], uncertaintyValues[word + 1u]);
}

fn validAreaUncertainty(value: vec2f) -> bool {
  let scale = ${factorCount ? 'abs(value)' : 'value'};
  return validProbabilityScale(scale.x) && validProbabilityScale(scale.y);
}

fn addAreaVariance(first: f32, second: f32) -> f32 {
  if (!isFiniteBits(first) || !isFiniteBits(second) || first > MAXIMUM_FLOAT - second) {
    return getNaN();
  }
  return first + second;
}

fn squareAreaProjection(value: f32) -> f32 {
  if (!isFiniteBits(value) || abs(value) >= SQUARE_MAGNITUDE_LIMIT) { return getNaN(); }
  return value * value;
}

`;
  const independentContribution = /* wgsl */ `let previousRow = select(vertexRow - 1u, vertexEnd - 1u, vertexRow == vertexStart);
        let previous = getAreaPosition(previousRow);
        if (!validProbabilityPoint(previous)) { valid = false; continue; }
        let chord = following - previous;
        let gradient = 0.5 * vec2f(chord.y, -chord.x);
        let deviation = getAreaUncertainty(vertexRow, 0u);
        if (!validAreaUncertainty(deviation)) {
          valid = false;
        } else {
          let projection = gradient * deviation;
          independentVariance = addAreaVariance(independentVariance, squareAreaProjection(projection.x));
          independentVariance = addAreaVariance(independentVariance, squareAreaProjection(projection.y));
        }`;

  const publishFactorVariances = /* wgsl */ `if (lane < ${columnCount}u) {
    var factorVariance = 0.0;
    if (validPartials[0] != 0u) {
      var varies = 0u;
      for (var peer = lane; peer < ${lanes}u; peer += ${columnCount}u) {
        varies |= projectionVaries[peer];
      }
      // A column that never differs from its first loading is a rigid translation.
      if (varies != 0u) {
        var sum: AreaSignedSum;
        for (var peer = lane; peer < ${lanes}u; peer += ${columnCount}u) {
          mergeAreaSignedSum(&sum, projectionPartials[peer]);
        }
        factorVariance = squareAreaProjection(roundAreaSignedSum(&sum, true));
      }
    }
    factorVariances[lane] = factorVariance;
  }
  workgroupBarrier();`;

  const body = /* wgsl */ `let pair = workgroupIndex;
  if (pair >= INVOCATION_COUNT / ${lanes}u) { return; }
  let lane = localInvocationIndex;
  var valid = hierarchyValid[hierarchyValidOffset] != 0u;
  var area: AreaSignedSum;
  ${factorCount ? 'var factorPartial: AreaSignedSum;\n  var factorVaries = 0u;' : 'var independentVariance = 0.0;'}

  if (valid) {
    let polygonStart = geometryOffsets[geometryOffsetsOffset + pair];
    let polygonEnd = geometryOffsets[geometryOffsetsOffset + pair + 1u];
    let ringStart = polygonOffsets[polygonOffsetsOffset + polygonStart];
    let ringEnd = polygonOffsets[polygonOffsetsOffset + polygonEnd];
    let firstVertex = ringOffsets[ringOffsetsOffset + ringStart];
    let lastVertex = ringOffsets[ringOffsetsOffset + ringEnd];
    valid = polygonEnd - polygonStart <= ${MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR}u &&
      ringEnd - ringStart <= ${MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR}u &&
      lastVertex - firstVertex <= ${MAXIMUM_PROBABILISTIC_GEOMETRY_VERTICES_PER_PAIR}u;

    if (valid) {
      ${
        factorCount
          ? /* wgsl */ `if (firstVertex < lastVertex) {
        let diagnostics = collectAreaProjection(&factorPartial, ringStart, ringEnd, firstVertex, lane);
        factorVaries = diagnostics.x;
        valid = diagnostics.y != 0u;
      }`
          : ''
      }
      for (var polygonRow = polygonStart; polygonRow < polygonEnd; polygonRow++) {
        if (polygonOffsets[polygonOffsetsOffset + polygonRow] ==
            polygonOffsets[polygonOffsetsOffset + polygonRow + 1u]) { valid = false; }
      }

      for (var ringRow = ringStart; ringRow < ringEnd; ringRow++) {
        let vertexStart = ringOffsets[ringOffsetsOffset + ringRow];
        let vertexEnd = ringOffsets[ringOffsetsOffset + ringRow + 1u];
        if (vertexEnd - vertexStart < 3u) { valid = false; continue; }
        for (var vertexRow = vertexStart + lane; vertexRow < vertexEnd; vertexRow += ${lanes}u) {
          let nextRow = select(vertexRow + 1u, vertexStart, vertexRow + 1u == vertexEnd);
          let current = getAreaPosition(vertexRow);
          let following = getAreaPosition(nextRow);
          if (!validProbabilityPoint(current) || !validProbabilityPoint(following)) {
            valid = false;
            continue;
          }
          addAreaEdge(&area, current, following);
          ${factorCount ? '' : independentContribution}
        }
      }
    }
  }

  areaPartials[lane] = area;
  validPartials[lane] = select(0u, 1u, valid);
  ${factorCount ? 'projectionPartials[lane] = factorPartial;\n  projectionVaries[lane] = factorVaries;' : 'variancePartials[lane] = independentVariance;'}
  workgroupBarrier();
  for (var stride = ${lanes / 2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      mergeAreaSignedSum(&area, areaPartials[lane + stride]);
      areaPartials[lane] = area;
      validPartials[lane] &= validPartials[lane + stride];
      ${
        factorCount
          ? ''
          : `variancePartials[lane] = addAreaVariance(
        variancePartials[lane], variancePartials[lane + stride]);`
      }
    }
    workgroupBarrier();
  }
  ${factorCount ? publishFactorVariances : ''}

  if (lane == 0u) {
    var signedArea = getNaN();
    var variance = getNaN();
    if (validPartials[0] != 0u) {
      signedArea = roundAreaSignedSum(&area, false);
      ${
        factorCount
          ? /* wgsl */ `variance = 0.0;
      for (var factorIndex = 0u; factorIndex < ${factorCount}u; factorIndex++) {
        variance = addAreaVariance(variance, factorVariances[factorIndex]);
      }`
          : 'variance = variancePartials[0];'
      }
    }
    areaResults[areaResultsOffset + 2u * pair] = signedArea;
    areaResults[areaResultsOffset + 2u * pair + 1u] = variance;
  }`;

  return {declarations, body};
}
