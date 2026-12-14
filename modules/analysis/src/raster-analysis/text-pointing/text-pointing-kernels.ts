// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUMatVec, GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_GEOMETRY_WGSL
} from '../../analysis-core/contracts/camera-geometry';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {TextPointingPlan} from './gpu-text-pointing';
import {createTextPointingExemplarNodes} from './text-pointing-exemplar';
import {createTextPointingMaskNodes} from './text-pointing-mask';
import {createTextPointingSuppressionNodes} from './text-pointing-suppression';
import {TEXT_POINTING_ID, TEXT_POINTING_SCORE_PARAMETERS_WGSL} from './text-pointing-parameters';

const POINT_NORMALIZATION_WGSL = /* wgsl */ `
${UINT64_WGSL}

fn normalizedBelowPixelEdge(normalized: f32, size: u32, edge: u32) -> bool {
  // Normalized coordinates are at least 0.5 / 16384, so both scaled operands fit 64 bits.
  let bits = bitcast<u32>(normalized);
  let significand = (bits & 0x7fffffu) | 0x800000u;
  let shift = 150u - (bits >> 23u);
  let reconstructed = multiplyUint32Wide(significand, size);
  return isLessUint64(reconstructed, shiftLeftUint64(vec2u(0u, edge), shift));
}

fn keepNormalizedPointInPixel(coordinate: f32, size: f32, normalized: f32) -> f32 {
  let base = floor(coordinate);
  let pixel = u32(base) + u32(coordinate >= pixelCentreToEdge(base));
  let reconstructed = normalized * size;
  if (reconstructed > f32(pixel) && reconstructed < f32(pixel + 1u)) { return normalized; }
  // Use the exact product at a boundary: rounding it to f32 could hide which side it is on.
  // The edge addition costs at most one quotient ULP, and division at most 2.5. Four
  // adjacent steps suffice; at the largest size the pixel interval spans over 500 ULPs.
  var word = bitcast<u32>(normalized);
  for (var step = 0u; step < 4u; step++) {
    let candidate = bitcast<f32>(word);
    if (normalizedBelowPixelEdge(candidate, u32(size), pixel)) {
      word += 1u;
    } else if (!normalizedBelowPixelEdge(candidate, u32(size), pixel + 1u)) {
      word -= 1u;
    } else {
      break;
    }
  }
  return bitcast<f32>(word);
}
`;

export function createTextPointingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: TextPointingPlan
) {
  const {
    id,
    width,
    height,
    capacity,
    outputCapacity,
    pixelBoxes,
    detectorStatus,
    parameters,
    output,
    query
  } = plan;
  const scratchId = `${id}-internal`;
  const phraseSelected = query.kind === 'phrase-selected';
  const parametersValid = phraseSelected ? 'suppressionThresholdValid()' : 'pointParametersValid()';
  const inputState = createContributorTransientView(graph, `${scratchId}-input-state`, 'uint32', 2);
  // Keep values read by later dispatches separate from the caller's writable status bindings.
  const retainedCount = createContributorTransientView(
    graph,
    `${scratchId}-retained-count`,
    'uint32',
    1
  );
  const resultOverflow = createContributorTransientView(
    graph,
    `${scratchId}-overflow`,
    'uint32',
    1
  );
  const localInvalidCount = createContributorTransientView(
    graph,
    `${scratchId}-invalid-count`,
    'uint32',
    1
  );
  const count = detectorStatus?.count;
  const requiredCount = detectorStatus?.requiredCount;
  const overflow = detectorStatus?.overflow;
  const candidateOverflow = detectorStatus?.candidateOverflow;
  const complete = detectorStatus?.complete;
  const invalidCount = detectorStatus?.invalidCount;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-detector-state`,
      operation: TEXT_POINTING_ID,
      invocationCount: 1,
      bindings: [
        ...(count ? [binding('detectorCount', count)] : []),
        ...(requiredCount ? [binding('detectorRequiredCount', requiredCount)] : []),
        ...(overflow ? [binding('detectorOverflow', overflow)] : []),
        ...(candidateOverflow ? [binding('detectorCandidateOverflow', candidateOverflow)] : []),
        ...(complete ? [binding('detectorComplete', complete)] : []),
        ...(invalidCount ? [binding('detectorInvalidCount', invalidCount)] : []),
        binding('inputState', inputState, 'read_write')
      ],
      body: /* wgsl */ `
let live = ${count ? 'detectorCount[detectorCountOffset]' : `${capacity}u`};
inputState[inputStateOffset] = min(live, ${capacity}u);
inputState[inputStateOffset + 1u] = u32(live <= ${capacity}u
  ${requiredCount ? '&& detectorRequiredCount[detectorRequiredCountOffset] == live' : ''}
  ${overflow ? '&& detectorOverflow[detectorOverflowOffset] == 0u' : ''}
  ${candidateOverflow ? '&& detectorCandidateOverflow[detectorCandidateOverflowOffset] == 0u' : ''}
  ${complete ? '&& detectorComplete[detectorCompleteOffset] == 1u' : '&& false'}
  ${invalidCount ? '&& detectorInvalidCount[detectorInvalidCountOffset] == 0u' : ''});
`
    })
  ];

  const boxes = createContributorTransientView(graph, `${scratchId}-boxes`, 'float32x4', capacity);
  const centers = createContributorTransientView(
    graph,
    `${scratchId}-centers`,
    'float32x2',
    capacity
  );
  if (capacity > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-clip-boxes`,
        operation: TEXT_POINTING_ID,
        invocationCount: capacity,
        bindings: [
          binding('inputState', inputState),
          binding('pixelBoxes', pixelBoxes),
          binding('boxes', boxes, 'read_write'),
          binding('centers', centers, 'read_write')
        ],
        declarations:
          IS_FINITE_VALUE_WGSL +
          GPU_CAMERA_GEOMETRY_WGSL +
          /* wgsl */ `
fn getNativeMidpoint(lower: f32, upper: f32) -> f32 {
  let middle = lower + (upper - lower) * 0.5;
  // At an integer edge, compare the lower endpoint with its reflection across that edge.
  // 2*middle - upper is exact by Sterbenz for the endpoint range reaching the boundary.
  // Preserve the previous result when rounding the edge did not change pixel ownership.
  if (middle >= 1.0 && middle == floor(middle) && upper <= 2.0 * middle) {
    let reflected = 2.0 * middle - upper;
    if (lower < reflected) {
      let boundary = middle - 0.5;
      let native = fma(0.5, lower - reflected, boundary);
      return min(native, bitcast<f32>(bitcast<u32>(boundary) - 1u));
    }
  }
  // A valid upper edge is positive. Its predecessor is at least the representable lower edge.
  if (upper > 0.0 && middle >= upper) {
    return pixelEdgeToCentre(bitcast<f32>(bitcast<u32>(upper) - 1u));
  }
  return pixelEdgeToCentre(middle);
}
`,
        body: /* wgsl */ `
let word = pixelBoxesOffset + 4u * index;
var clipped = vec4<f32>(0.0);
if (index < inputState[inputStateOffset]) {
  let bounds = vec4<f32>(pixelBoxes[word], pixelBoxes[word + 1u], pixelBoxes[word + 2u], pixelBoxes[word + 3u]);
  if (isFiniteValue(bounds.x) && isFiniteValue(bounds.y) && isFiniteValue(bounds.z) && isFiniteValue(bounds.w)) {
    clipped = clamp(bounds, vec4<f32>(0.0), vec4<f32>(${width}.0, ${height}.0, ${width}.0, ${height}.0));
    // Match the reusable NMS contract: zero or normal coordinates and a normal rectangle area.
    let coordinateWords = bitcast<vec4<u32>>(clipped) & vec4<u32>(0x7fffffffu);
    let subnormal = (coordinateWords - vec4<u32>(1u)) < vec4<u32>(0x007fffffu);
    let span = clipped.zw - clipped.xy;
    let area = span.x * span.y;
    if (any(subnormal) || any(span < vec2<f32>(0x1p-126)) || area < 0x1p-126) {
      clipped = vec4<f32>(0.0);
    }
  }
}
let first = boxesOffset + 4u * index;
boxes[first] = clipped.x;
boxes[first + 1u] = clipped.y;
boxes[first + 2u] = clipped.z;
boxes[first + 3u] = clipped.w;
centers[centersOffset + 2u * index] = clamp(
  getNativeMidpoint(clipped.x, clipped.z), 0.0, ${width - 1}.0
);
centers[centersOffset + 2u * index + 1u] = clamp(
  getNativeMidpoint(clipped.y, clipped.w), 0.0, ${height - 1}.0
);
`
      })
    );
  }

  let rawScores: GraphDataView<'float32'> | GraphDataView<'uint32'> | undefined;
  let queryComplete: GraphDataView<'uint32'> | undefined;
  if (query.kind === 'tinyclip') {
    rawScores = createContributorTransientView(
      graph,
      `${scratchId}-tinyclip-box-scores`,
      'float32',
      capacity
    );
    queryComplete = query.complete;
    if (capacity > 0) {
      // Same packed dot product as the TinyCLIP detector selector, with the larger detector
      // capacity and deferred suppression needed for pointing.
      nodes.push(
        ...new GPUMatVec({
          id: `${scratchId}-tinyclip-cosine`,
          matrix: query.imageEmbeddings,
          vector: query.embedding,
          output: rawScores,
          rows: capacity,
          columns: query.embeddingWidth
        }).getCommandNodes(graph)
      );
    }
  } else if (query.kind === 'dinov2') {
    const exemplar = createTextPointingExemplarNodes(graph, plan, query, boxes);
    nodes.push(...exemplar.nodes);
    rawScores = exemplar.scores;
    queryComplete = exemplar.queryComplete;
  }
  const queryUsable = queryComplete ? 'queryComplete[queryCompleteOffset] == 1u' : 'true';

  if (capacity > 0) {
    const candidateScores = createContributorTransientView(
      graph,
      `${scratchId}-candidate-scores`,
      'float32',
      capacity
    );
    const invalidRows = createContributorTransientView(
      graph,
      `${scratchId}-invalid-rows`,
      'uint32',
      capacity
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-score-candidates`,
        operation: TEXT_POINTING_ID,
        invocationCount: capacity,
        bindings: [
          binding('inputState', inputState),
          binding('boxes', boxes),
          ...(rawScores ? [binding('rawScores', rawScores)] : []),
          ...(queryComplete ? [binding('queryComplete', queryComplete)] : []),
          ...(query.kind === 'tinyclip' ? [binding('imageComplete', query.imageComplete)] : []),
          ...(query.kind === 'phrase-selected'
            ? [
                binding('sourceRows', query.sourceRows),
                ...(query.confidence ? [binding('suppliedConfidence', query.confidence)] : [])
              ]
            : []),
          binding('parameters', parameters),
          binding('candidateScores', candidateScores, 'read_write'),
          binding('invalidRows', invalidRows, 'read_write')
        ],
        declarations:
          GET_NAN_WGSL +
          IS_FINITE_VALUE_WGSL +
          DECODE_ORDERED_KEY_WGSL +
          TEXT_POINTING_SCORE_PARAMETERS_WGSL,
        body: /* wgsl */ `
var score = getNaN();
var invalid = 0u;
if (index < inputState[inputStateOffset] && ${queryUsable} && ${parametersValid}) {
  let word = boxesOffset + 4u * index;
  let usableBox = boxes[word + 2u] > boxes[word] && boxes[word + 3u] > boxes[word + 1u];
  ${
    query.kind === 'phrase-selected'
      ? /* wgsl */ `
  if (usableBox && sourceRows[sourceRowsOffset + index] != ${GPU_BACKGROUND_LABEL}u) {
    ${
      query.confidence
        ? /* wgsl */ `
    let confidence = suppliedConfidence[suppliedConfidenceOffset + index];
    if (isFiniteValue(confidence) && confidence >= 0.0 && confidence <= 1.0) { score = confidence; }
    else if ((bitcast<u32>(confidence) & 0x7fffffffu) > 0x7f800000u) { score = -1.0; }
    else { invalid = 1u; }
    `
        : 'score = -1.0;'
    }
  } else {
    invalid = 1u;
  }
  `
      : /* wgsl */ `
  let rawScore = rawScores[rawScoresOffset + index];
  ${
    query.kind === 'tinyclip'
      ? 'let usableScore = imageComplete[imageCompleteOffset + index] == 1u && isFiniteValue(rawScore);'
      : 'let usableScore = rawScore != 0u;'
  }
  if (usableBox && usableScore) {
    let cosine = clamp(${query.kind === 'tinyclip' ? 'rawScore' : 'decodeOrderedKey(rawScore)'}, -1.0, 1.0);
    if (cosine >= parameters[parametersOffset]) { score = cosine; }
  } else {
    invalid = 1u;
  }
  `
  }
}
candidateScores[candidateScoresOffset + index] = score;
invalidRows[invalidRowsOffset + index] = invalid;
`
      })
    );
    nodes.push(...createTextPointingMaskNodes(graph, plan, candidateScores, centers, invalidRows));

    // Hard NMS ranks equal scores by input position. For the phrase route, give it input
    // positions in original source-row order, then map selected positions back to packed slots.
    let nmsBoxes = boxes;
    let nmsScores = candidateScores;
    let packedRows: GraphDataView<'uint32'> | undefined;
    if (query.kind === 'phrase-selected') {
      const slots = createContributorTransientView(
        graph,
        `${scratchId}-packed-slots`,
        'uint32',
        capacity
      );
      const sortedSourceRows = createContributorTransientView(
        graph,
        `${scratchId}-sorted-source-rows`,
        'uint32',
        capacity
      );
      packedRows = createContributorTransientView(
        graph,
        `${scratchId}-sorted-packed-slots`,
        'uint32',
        capacity
      );
      nmsBoxes = createContributorTransientView(
        graph,
        `${scratchId}-sorted-boxes`,
        'float32x4',
        capacity
      );
      nmsScores = createContributorTransientView(
        graph,
        `${scratchId}-sorted-scores`,
        'float32',
        capacity
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-packed-slots`,
          operation: TEXT_POINTING_ID,
          invocationCount: capacity,
          bindings: [binding('slots', slots, 'read_write')],
          body: 'slots[slotsOffset + index] = index;'
        }),
        ...new GPUSort({
          id: `${scratchId}-source-row-sort`,
          keys: query.sourceRows,
          values: slots,
          outputKeys: sortedSourceRows,
          outputValues: packedRows,
          algorithm: 'bitonic'
        }).getCommandNodes(graph),
        createWGSLKernelNode(graph, {
          id: `${id}-gather-phrase-candidates`,
          operation: TEXT_POINTING_ID,
          invocationCount: capacity,
          bindings: [
            binding('packedRows', packedRows),
            binding('boxes', boxes),
            binding('scores', candidateScores),
            binding('orderedBoxes', nmsBoxes, 'read_write'),
            binding('orderedScores', nmsScores, 'read_write')
          ],
          body: /* wgsl */ `
let slot = packedRows[packedRowsOffset + index];
for (var word = 0u; word < 4u; word++) {
  orderedBoxes[orderedBoxesOffset + 4u * index + word] = boxes[boxesOffset + 4u * slot + word];
}
orderedScores[orderedScoresOffset + index] = scores[scoresOffset + slot];
`
        })
      );
    }
    const selectedSlot = packedRows
      ? 'packedRows[packedRowsOffset + selectedRows[selectedRowsOffset + index]]'
      : 'selectedRows[selectedRowsOffset + index]';

    const selectedRows = createContributorTransientView(
      graph,
      `${scratchId}-selected-rows`,
      'uint32',
      outputCapacity
    );
    nodes.push(
      ...createTextPointingSuppressionNodes(graph, `${scratchId}-nms`, {
        boxes: nmsBoxes,
        scores: nmsScores,
        parameters,
        selectedRows,
        count: retainedCount,
        requiredCount: output.status.requiredCount,
        overflow: resultOverflow
      }),
      ...new GPUReduction({
        id: `${scratchId}-count-invalid`,
        input: invalidRows,
        output: localInvalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    );

    if (outputCapacity > 0) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-points`,
          operation: TEXT_POINTING_ID,
          invocationCount: outputCapacity,
          bindings: [
            binding('count', retainedCount),
            binding('selectedRows', selectedRows),
            ...(packedRows ? [binding('packedRows', packedRows)] : []),
            binding('centers', centers),
            binding('points', output.points, 'read_write'),
            ...(output.pixelPoints
              ? [binding('pixelPoints', output.pixelPoints, 'read_write')]
              : [])
          ],
          declarations: GPU_CAMERA_GEOMETRY_WGSL + GET_NAN_WGSL + POINT_NORMALIZATION_WGSL,
          body: /* wgsl */ `
if (index >= count[countOffset]) {
  ${
    output.pixelPoints
      ? `
  pixelPoints[pixelPointsOffset + 2u * index] = getNaN();
  pixelPoints[pixelPointsOffset + 2u * index + 1u] = getNaN();
  `
      : ''
  }
  return;
}
let sourceRow = ${selectedSlot};
let centerWord = centersOffset + 2u * sourceRow;
let x = centers[centerWord];
let y = centers[centerWord + 1u];
let destination = pointsOffset + 4u * index;
points[destination] = x;
points[destination + 1u] = y;
points[destination + 2u] = keepNormalizedPointInPixel(x, ${width}.0, pixelCentreToEdge(x) / ${width}.0);
points[destination + 3u] = keepNormalizedPointInPixel(y, ${height}.0, pixelCentreToEdge(y) / ${height}.0);
${
  output.pixelPoints
    ? `
pixelPoints[pixelPointsOffset + 2u * index] = x;
pixelPoints[pixelPointsOffset + 2u * index + 1u] = y;
`
    : ''
}
`
        }),
        createWGSLKernelNode(graph, {
          id: `${id}-publish-point-identities`,
          operation: TEXT_POINTING_ID,
          invocationCount: outputCapacity,
          bindings: [
            binding('count', retainedCount),
            binding('selectedRows', selectedRows),
            ...(packedRows ? [binding('packedRows', packedRows)] : []),
            binding('candidateScores', candidateScores),
            ...(query.kind === 'phrase-selected'
              ? [binding('sourceRows', query.sourceRows)]
              : [binding('parameters', parameters)]),
            binding('confidence', output.confidence, 'read_write'),
            binding('instance', output.instance, 'read_write')
          ],
          declarations: GET_NAN_WGSL,
          body: /* wgsl */ `
if (index >= count[countOffset]) { return; }
let sourceRow = ${selectedSlot};
${
  phraseSelected
    ? /* wgsl */ `
let score = candidateScores[candidateScoresOffset + sourceRow];
confidence[confidenceOffset + index] = select(getNaN(), score, score >= 0.0);
instance[instanceOffset + index] = sourceRows[sourceRowsOffset + sourceRow];
`
    : /* wgsl */ `
let logit = parameters[parametersOffset + 2u] *
  (candidateScores[candidateScoresOffset + sourceRow] - parameters[parametersOffset + 1u]);
let exponential = exp(-abs(logit));
confidence[confidenceOffset + index] = select(exponential, 1.0, logit >= 0.0) / (1.0 + exponential);
instance[instanceOffset + index] = sourceRow;
`
}
`
        })
      );
    }
  } else {
    if (outputCapacity > 0 && output.pixelPoints) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-empty-point-projection`,
          operation: TEXT_POINTING_ID,
          invocationCount: outputCapacity,
          bindings: [binding('pixelPoints', output.pixelPoints, 'read_write')],
          declarations: GET_NAN_WGSL,
          body: /* wgsl */ `
let destination = pixelPointsOffset + 2u * index;
let missing = getNaN();
pixelPoints[destination] = missing;
pixelPoints[destination + 1u] = missing;
`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-empty-counts`,
        operation: TEXT_POINTING_ID,
        invocationCount: 1,
        bindings: [
          binding('count', retainedCount, 'read_write'),
          binding('requiredCount', output.status.requiredCount, 'read_write'),
          binding('overflow', resultOverflow, 'read_write'),
          binding('invalidCount', localInvalidCount, 'read_write')
        ],
        body: /* wgsl */ `
count[countOffset] = 0u;
requiredCount[requiredCountOffset] = 0u;
overflow[overflowOffset] = 0u;
invalidCount[invalidCountOffset] = 0u;
`
      })
    );
  }
  const featureComplete = query.kind === 'dinov2' ? query.featureComplete : undefined;
  const featureCertified = featureComplete
    ? 'featureComplete[featureCompleteOffset] == 1u'
    : String(query.kind !== 'dinov2');
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-count-and-overflow`,
      operation: TEXT_POINTING_ID,
      invocationCount: 1,
      bindings: [
        binding('retainedCount', retainedCount),
        binding('resultOverflow', resultOverflow),
        binding('count', output.status.count, 'read_write'),
        binding('overflow', output.status.overflow, 'read_write')
      ],
      body: /* wgsl */ `
count[countOffset] = retainedCount[retainedCountOffset];
overflow[overflowOffset] = resultOverflow[resultOverflowOffset];
`
    })
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-complete`,
      operation: TEXT_POINTING_ID,
      invocationCount: 1,
      bindings: [
        binding('inputState', inputState),
        binding('parameters', parameters),
        ...(queryComplete ? [binding('queryComplete', queryComplete)] : []),
        ...(featureComplete ? [binding('featureComplete', featureComplete)] : []),
        binding('localInvalidCount', localInvalidCount),
        binding('resultOverflow', resultOverflow),
        binding('invalidCount', output.status.invalidCount, 'read_write'),
        binding('complete', output.status.complete, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL + TEXT_POINTING_SCORE_PARAMETERS_WGSL,
      body: /* wgsl */ `
let invalid = localInvalidCount[localInvalidCountOffset];
invalidCount[invalidCountOffset] = invalid;
complete[completeOffset] = u32(inputState[inputStateOffset + 1u] == 1u && ${parametersValid} &&
  ${queryUsable} && invalid == 0u &&
  resultOverflow[resultOverflowOffset] == 0u && ${featureCertified});
`
    })
  );
  return nodes;
}
