// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUMatVec,
  GPUReduction,
  type GPUCommandGraph,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_GEOMETRY_WGSL
} from '../../analysis-core/contracts/camera-geometry';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUInstanceDeduplication} from '../instance-deduplication/index';
import type {TextPointingPlan} from './gpu-text-pointing';
import {createTextPointingExemplarNodes} from './text-pointing-exemplar';
import {createTextPointingMaskNodes} from './text-pointing-mask';
import {TEXT_POINTING_ID, TEXT_POINTING_SCORE_PARAMETERS_WGSL} from './text-pointing-parameters';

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
fn getInteriorMidpoint(lower: f32, upper: f32) -> f32 {
  let middle = lower + (upper - lower) * 0.5;
  // A valid upper edge is positive. Its predecessor is at least the representable lower edge.
  if (upper > 0.0 && middle >= upper) { return bitcast<f32>(bitcast<u32>(upper) - 1u); }
  return middle;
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
  pixelEdgeToCentre(getInteriorMidpoint(clipped.x, clipped.z)), 0.0, ${width - 1}.0
);
centers[centersOffset + 2u * index + 1u] = clamp(
  pixelEdgeToCentre(getInteriorMidpoint(clipped.y, clipped.w)), 0.0, ${height - 1}.0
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

    const selectedRows = createContributorTransientView(
      graph,
      `${scratchId}-selected-rows`,
      'uint32',
      outputCapacity
    );
    const selectedScores = createContributorTransientView(
      graph,
      `${scratchId}-selected-scores`,
      'float32',
      outputCapacity
    );
    const nmsParameters = graph.createDataView(parameters.buffer, {
      format: 'float32',
      length: 3,
      byteOffset: parameters.byteOffset + 3 * Float32Array.BYTES_PER_ELEMENT
    });
    nodes.push(
      ...new GPUInstanceDeduplication({
        id: `${scratchId}-nms`,
        mode: 'boxes',
        classAgnostic: true,
        boxes,
        scores: candidateScores,
        classIds: invalidRows,
        parameters: nmsParameters,
        output: {
          ids: selectedRows,
          scores: selectedScores,
          status: {
            count: retainedCount,
            requiredCount: output.status.requiredCount,
            overflow: resultOverflow,
            // The delegate calls every intentionally filtered NaN invalid. The contributor
            // publishes its own diagnostic and completeness over live, relevant input rows.
            invalidCount: createContributorTransientView(
              graph,
              `${scratchId}-nms-invalid`,
              'uint32',
              1
            ),
            complete: createContributorTransientView(
              graph,
              `${scratchId}-nms-complete`,
              'uint32',
              1
            )
          }
        }
      }).getCommandNodes(graph),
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
            binding('centers', centers),
            binding('points', output.points, 'read_write'),
            ...(output.pixelPoints
              ? [binding('pixelPoints', output.pixelPoints, 'read_write')]
              : [])
          ],
          declarations: GPU_CAMERA_GEOMETRY_WGSL + GET_NAN_WGSL,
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
let sourceRow = selectedRows[selectedRowsOffset + index];
let centerWord = centersOffset + 2u * sourceRow;
let x = centers[centerWord];
let y = centers[centerWord + 1u];
let destination = pointsOffset + 4u * index;
points[destination] = x;
points[destination + 1u] = y;
points[destination + 2u] = pixelCentreToEdge(x) / ${width}.0;
points[destination + 3u] = pixelCentreToEdge(y) / ${height}.0;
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
            binding('selectedScores', selectedScores),
            ...(query.kind === 'phrase-selected'
              ? [binding('sourceRows', query.sourceRows)]
              : [binding('parameters', parameters)]),
            binding('confidence', output.confidence, 'read_write'),
            binding('instance', output.instance, 'read_write')
          ],
          declarations: GET_NAN_WGSL,
          body: /* wgsl */ `
if (index >= count[countOffset]) { return; }
let sourceRow = selectedRows[selectedRowsOffset + index];
${
  phraseSelected
    ? /* wgsl */ `
let score = selectedScores[selectedScoresOffset + index];
confidence[confidenceOffset + index] = select(getNaN(), score, score >= 0.0);
instance[instanceOffset + index] = sourceRows[sourceRowsOffset + sourceRow];
`
    : /* wgsl */ `
let logit = parameters[parametersOffset + 2u] *
  (selectedScores[selectedScoresOffset + index] - parameters[parametersOffset + 1u]);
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
