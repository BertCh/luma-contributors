// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GUARDED_ATAN2_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {CARTOGRAM_MOMENT_WORDS, CARTOGRAM_QUALITY_NUMERICS_WGSL} from './cartogram-quality-kernels';
import {
  addCartogramGeometryMoments,
  addCartogramShapeSamples,
  type CartogramRegionDiagnostics
} from './cartogram-quality-metric-nodes';
import {MINIMUM_CARTOGRAM_QUALITY_AREA} from './cartogram-quality-parameters';
import type {
  GPUCartogramQualityPaperOutput,
  GPUCartogramQualityReportProps
} from './gpu-cartogram-quality-report';

export function createCartogramQualityPaperNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  geometry: Pick<GPUCartogramQualityReportProps, 'before' | 'after'>,
  beforeDiagnostics: CartogramRegionDiagnostics,
  afterDiagnostics: CartogramRegionDiagnostics,
  polygonCount: number,
  side: number,
  maximumShift: number,
  output: GPUCartogramQualityPaperOutput
): GPUCommandNode<Parameters>[] {
  if (polygonCount === 0) {
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-paper-unavailable`,
        operation: id,
        bindings: [
          getWGSLKernelBinding('shape', output.totalShapeError, 'read_write'),
          getWGSLKernelBinding('position', output.relativePositionError, 'read_write'),
          getWGSLKernelBinding('shapeCount', output.shapeValidCount, 'read_write'),
          getWGSLKernelBinding('pairCount', output.positionPairCount, 'read_write')
        ],
        invocationCount: 1,
        declarations: CARTOGRAM_QUALITY_NUMERICS_WGSL,
        body: /* wgsl */ `
shape[shapeOffset] = getNaN();
position[positionOffset] = getNaN();
shapeCount[shapeCountOffset] = 0u;
pairCount[pairCountOffset] = 0u;
`
      })
    ];
  }
  const nodes: GPUCommandNode<Parameters>[] = [];
  const before = addCartogramGeometryMoments(
    graph,
    nodes,
    id,
    'before',
    geometry.before,
    beforeDiagnostics,
    'polygon'
  );
  const after = addCartogramGeometryMoments(
    graph,
    nodes,
    id,
    'after',
    geometry.after,
    afterDiagnostics,
    'polygon'
  );
  // Matching terminal counts still permit a feature to lose or gain a polygon.
  const offsetCount = geometry.before.featureOffsets.length;
  const offsetMismatches = createTransientView(
    graph,
    `${id}-paper-offset-mismatches`,
    'uint32',
    offsetCount
  );
  const correspondenceMismatch = createTransientView(
    graph,
    `${id}-paper-correspondence-mismatch`,
    'uint32',
    1
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-paper-compare-feature-offsets`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('beforeFeatures', geometry.before.featureOffsets),
        getWGSLKernelBinding('afterFeatures', geometry.after.featureOffsets),
        getWGSLKernelBinding('mismatches', offsetMismatches, 'read_write')
      ],
      invocationCount: offsetCount,
      body: /* wgsl */ `
mismatches[mismatchesOffset + index] = u32(
  beforeFeatures[beforeFeaturesOffset + index] != afterFeatures[afterFeaturesOffset + index]
);
`
    }),
    ...new GPUReduction({
      id: `${id}-paper-reduce-feature-offset-mismatches`,
      input: offsetMismatches,
      output: correspondenceMismatch,
      operation: 'max'
    }).getCommandNodes(graph)
  );
  const {shapeCounts, samples} = addCartogramShapeSamples(
    graph,
    nodes,
    id,
    geometry,
    before,
    after,
    side,
    'polygon'
  );
  const shiftSide = 2 * maximumShift + 1;
  const shiftCount = shiftSide ** 2;
  const shiftedPolygons = polygonCount * shiftCount;
  const partialOverlap = createTransientView(
    graph,
    `${id}-paper-overlap-rows`,
    'uint32',
    shiftedPolygons * side
  );
  const shiftOffsets = createTransientView(
    graph,
    `${id}-paper-shift-offsets`,
    'uint32',
    shiftedPolygons + 1
  );
  const polygonOffsets = createTransientView(
    graph,
    `${id}-paper-polygon-offsets`,
    'uint32',
    polygonCount + 1
  );
  const shiftOverlap = createTransientView(
    graph,
    `${id}-paper-shift-overlap`,
    'uint32',
    shiftedPolygons
  );
  const bestOverlap = createTransientView(
    graph,
    `${id}-paper-best-overlap`,
    'uint32',
    polygonCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-paper-shifted-overlap`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('samples', samples),
        getWGSLKernelBinding('partials', partialOverlap, 'read_write')
      ],
      invocationCount: shiftedPolygons * side,
      body: /* wgsl */ `
let polygon = index / ${shiftCount * side}u;
let shift = (index / ${side}u) % ${shiftCount}u;
let row = i32(index % ${side}u);
let shiftX = i32(shift % ${shiftSide}u) - ${maximumShift};
let shiftY = i32(shift / ${shiftSide}u) - ${maximumShift};
let otherRow = row - shiftY;
let base = samplesOffset + polygon * ${side ** 2}u;
var overlap = 0u;
if (otherRow >= 0 && otherRow < ${side}) {
  let begin = max(0, shiftX);
  let end = min(${side}, ${side} + shiftX);
  for (var column = begin; column < end; column++) {
    let source = samples[base + u32(row * ${side} + column)] & 1u;
    let moved = (samples[base + u32(otherRow * ${side} + column - shiftX)] >> 1u) & 1u;
    overlap += source & moved;
  }
}
partials[partialsOffset + index] = overlap;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-paper-overlap-offsets`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('shiftOffsets', shiftOffsets, 'read_write'),
        getWGSLKernelBinding('polygonOffsets', polygonOffsets, 'read_write')
      ],
      invocationCount: shiftedPolygons + 1,
      body: /* wgsl */ `
shiftOffsets[shiftOffsetsOffset + index] = index * ${side}u;
if (index <= ${polygonCount}u) { polygonOffsets[polygonOffsetsOffset + index] = index * ${shiftCount}u; }
`
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-paper-sum-overlap`,
      input: partialOverlap,
      segmentOffsets: shiftOffsets,
      output: shiftOverlap,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUSegmentedReduction({
      id: `${id}-paper-max-overlap`,
      input: shiftOverlap,
      segmentOffsets: polygonOffsets,
      output: bestOverlap,
      operation: 'max'
    }).getCommandNodes(graph)
  );
  const shapeScores = createTransientView(
    graph,
    `${id}-paper-shape-scores`,
    'float32',
    polygonCount
  );
  const shapeValidity = createTransientView(
    graph,
    `${id}-paper-shape-validity`,
    'uint32',
    polygonCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-paper-shape-scores`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('counts', shapeCounts),
        getWGSLKernelBinding('bestOverlap', bestOverlap),
        getWGSLKernelBinding('scores', shapeScores, 'read_write'),
        getWGSLKernelBinding('validity', shapeValidity, 'read_write')
      ],
      invocationCount: polygonCount,
      body: /* wgsl */ `
let denominator = counts[countsOffset + index] >> 16u;
var score = 0.0;
if (denominator != 0u) {
  score = f32(denominator - 2u * bestOverlap[bestOverlapOffset + index]) / f32(denominator);
}
scores[scoresOffset + index] = score;
validity[validityOffset + index] = u32(denominator != 0u);
`
    })
  );
  const positionScores = createTransientView(
    graph,
    `${id}-paper-position-scores`,
    'float32',
    polygonCount
  );
  const positionCounts = createTransientView(
    graph,
    `${id}-paper-position-counts`,
    'uint32',
    polygonCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-paper-position-pairs`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('beforeMoments', before),
        getWGSLKernelBinding('afterMoments', after),
        getWGSLKernelBinding('scores', positionScores, 'read_write'),
        getWGSLKernelBinding('counts', positionCounts, 'read_write')
      ],
      invocationCount: polygonCount,
      declarations: `${CARTOGRAM_QUALITY_NUMERICS_WGSL}
${GUARDED_ATAN2_WGSL}
fn validArea(area: f32) -> bool {
  return isFiniteValue(area) && area >= ${getWGSLFloatLiteral(MINIMUM_CARTOGRAM_QUALITY_AREA)};
}
fn storedOffset(words: vec4f, other: vec4f) -> vec2f {
  return (words.xy - other.xy) + (words.zw - other.zw);
}
fn beforeCenter(base: u32) -> vec4f {
  return vec4f(beforeMoments[base + 1u], beforeMoments[base + 2u], beforeMoments[base + 3u], beforeMoments[base + 4u]);
}
fn afterCenter(base: u32) -> vec4f {
  return vec4f(afterMoments[base + 1u], afterMoments[base + 2u], afterMoments[base + 3u], afterMoments[base + 4u]);
}`,
      body: /* wgsl */ `
let beforeLeft = beforeMomentsOffset + index * ${CARTOGRAM_MOMENT_WORDS}u;
let afterLeft = afterMomentsOffset + index * ${CARTOGRAM_MOMENT_WORDS}u;
var sum = 0.0;
var count = 0u;
if (validArea(beforeMoments[beforeLeft]) && validArea(afterMoments[afterLeft]) &&
    isFiniteValue(beforeMoments[beforeLeft + 3u]) && isFiniteValue(afterMoments[afterLeft + 3u])) {
  for (var right = index + 1u; right < ${polygonCount}u; right++) {
    let beforeRight = beforeMomentsOffset + right * ${CARTOGRAM_MOMENT_WORDS}u;
    let afterRight = afterMomentsOffset + right * ${CARTOGRAM_MOMENT_WORDS}u;
    if (!validArea(beforeMoments[beforeRight]) || !validArea(afterMoments[afterRight]) ||
        !isFiniteValue(beforeMoments[beforeRight + 3u]) || !isFiniteValue(afterMoments[afterRight + 3u])) { continue; }
    let source = storedOffset(beforeCenter(beforeLeft), beforeCenter(beforeRight));
    let moved = storedOffset(afterCenter(afterLeft), afterCenter(afterRight));
    let sourceScale = max(abs(source.x), abs(source.y));
    let movedScale = max(abs(moved.x), abs(moved.y));
    if (sourceScale > 0.0 && movedScale > 0.0) {
      let first = source / sourceScale;
      let second = moved / movedScale;
      sum += guardedAtan2(abs(cross2(first, second)), dot(first, second)) / 3.141592653589793;
      count++;
    }
  }
}
scores[scoresOffset + index] = sum;
counts[countsOffset + index] = count;
`
    })
  );
  for (const [name, scores, validity, destination, count] of [
    ['shape', shapeScores, shapeValidity, output.totalShapeError, output.shapeValidCount],
    [
      'position',
      positionScores,
      positionCounts,
      output.relativePositionError,
      output.positionPairCount
    ]
  ] as const) {
    const sum = createTransientView(graph, `${id}-paper-${name}-sum`, 'float32', 1);
    const used = createTransientView(graph, `${id}-paper-${name}-count`, 'uint32', 1);
    nodes.push(
      ...new GPUReduction({
        id: `${id}-paper-sum-${name}`,
        input: scores,
        output: sum,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-paper-count-${name}`,
        input: validity,
        output: used,
        operation: 'sum'
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-paper-publish-${name}`,
        operation: id,
        bindings: [
          getWGSLKernelBinding('sum', sum),
          getWGSLKernelBinding('used', used),
          getWGSLKernelBinding('mismatch', correspondenceMismatch),
          getWGSLKernelBinding('destination', destination, 'read_write'),
          getWGSLKernelBinding('count', count, 'read_write')
        ],
        invocationCount: 1,
        declarations: CARTOGRAM_QUALITY_NUMERICS_WGSL,
        body: /* wgsl */ `
let entries = select(0u, used[usedOffset], mismatch[mismatchOffset] == 0u);
var score = getNaN();
if (entries != 0u) { score = sum[sumOffset]${name === 'position' ? ' / f32(entries)' : ''}; }
destination[destinationOffset] = score;
count[countOffset] = entries;
`
      })
    );
  }
  return nodes;
}
