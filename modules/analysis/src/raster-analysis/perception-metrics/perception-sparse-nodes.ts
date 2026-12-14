// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_GEOMETRY_WGSL
} from '../../analysis-core/contracts/camera-geometry';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  GET_NAN_WGSL,
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {BOX_INTERSECTION_WGSL, BOX_VALIDITY_WGSL} from './perception-box-kernels';
import {
  MAXIMUM_PERCEPTION_METRIC_INSTANCES,
  MAXIMUM_PERCEPTION_POINT_PREDICTIONS
} from './perception-metrics-parameters';
import type {PerceptionMetricProps} from './perception-metrics-types';

const OPERATION = 'GPUPerceptionMetrics';
const binding = getWGSLKernelBinding;
const CLAIM_WORD_COUNT = Math.ceil(MAXIMUM_PERCEPTION_METRIC_INSTANCES / 32);

function createScoreOrder<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodes: GPUCommandNode<Parameters>[],
  rows: GraphDataView<'float32' | 'float32x3'>,
  options: {sceneIds?: GraphDataView<'uint32'>; liveCount?: GraphDataView<'uint32'>} = {}
) {
  const {sceneIds, liveCount} = options;
  const scratch = (name: string) =>
    createContributorTransientView(graph, `${id}-internal-${name}`, 'uint32', rows.length);
  const keys = scratch('score-keys');
  const indices = scratch('score-indices');
  const sortedKeys = scratch('sorted-score-keys');
  const sortedIndices = scratch('sorted-score-indices');
  // Float order is preserved, with equal scores (including signed zero) retaining input order.
  // Zero sorts after every live entry. A compact live point without finite confidence
  // uses key one, so its producer's count remains authoritative and the point sorts last.
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-score-keys`,
      operation: OPERATION,
      variant: 'score-keys',
      invocationCount: rows.length,
      bindings: [
        binding('scores', rows),
        binding('scoreKeys', keys, 'read_write'),
        binding('scoreIndices', indices, 'read_write'),
        ...(sceneIds ? [binding('sceneIds', sceneIds)] : []),
        ...(liveCount ? [binding('liveCount', liveCount)] : [])
      ],
      declarations:
        IS_FINITE_VALUE_WGSL +
        GET_ORDERED_KEY_FROM_BITS_WGSL +
        GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
      body: /* wgsl */ `
      var key = 0u;
      if (${liveCount ? 'index < liveCount[liveCountOffset]' : 'true'}) {
        let score = scores[scoresOffset + ${rows.format === 'float32x3' ? 'index * 3u + 2u' : 'index'}];
        if (isFiniteValue(score)${sceneIds ? ` && sceneIds[sceneIdsOffset + index] != ${GPU_BACKGROUND_LABEL}u` : ''}) {
          key = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(score));
        }${liveCount ? ' else { key = 1u; }' : ''}
      }
      scoreKeys[scoreKeysOffset + index] = key;
      scoreIndices[scoreIndicesOffset + index] = index;`
    })
  );
  nodes.push(
    ...new GPUSort({
      id: `${id}-internal-score-sort`,
      keys,
      values: indices,
      outputKeys: sortedKeys,
      outputValues: sortedIndices,
      algorithm: 'bitonic',
      direction: 'descending'
    }).getCommandNodes(graph)
  );
  return {sortedKeys, sortedIndices};
}

export function createPointMetricNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: PerceptionMetricProps<'points'>
): readonly GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const compactPrediction = props.compactPrediction;
  const points =
    props.compactPrediction !== undefined ? props.compactPrediction.points : props.prediction;
  const confidence =
    props.compactPrediction !== undefined ? props.compactPrediction.confidence : props.prediction;
  const liveCount = compactPrediction?.status.count;
  const centreCoordinates =
    (compactPrediction?.coordinateConvention ?? props.coordinateConvention) !== 'pixel-edge';
  const predictionCount = points.length;
  const cellCount = props.width * props.height;
  const referenceCount = props.reference.length / cellCount;
  const pairCount = predictionCount * referenceCount;
  const membership = pairCount
    ? createContributorTransientView(graph, `${id}-internal-membership`, 'uint32', pairCount)
    : undefined;
  if (membership) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-point-membership`,
        operation: OPERATION,
        variant: 'point-membership',
        invocationCount: pairCount,
        bindings: [
          binding('points', points),
          binding('reference', props.reference),
          binding('membership', membership, 'read_write'),
          ...(liveCount ? [binding('liveCount', liveCount)] : [])
        ],
        declarations:
          IS_FINITE_VALUE_WGSL +
          /* wgsl */ `
        override REFERENCE_COUNT: u32;
        override WIDTH: u32;
        override HEIGHT: u32;` +
          GPU_CAMERA_GEOMETRY_WGSL +
          /* wgsl */ `
        fn containingPixelCentre(coordinate: f32) -> u32 {
          let base = floor(coordinate);
          // Compare with the exact half-integer rather than adding 0.5 to a point
          // that may be one float32 step below the boundary.
          return u32(base + f32(u32(coordinate >= pixelCentreToEdge(base))));
        }`,
        constants: {REFERENCE_COUNT: referenceCount, WIDTH: props.width, HEIGHT: props.height},
        body: /* wgsl */ `
        let predictionRow = index / REFERENCE_COUNT;
        ${
          liveCount
            ? `
        if (predictionRow >= liveCount[liveCountOffset]) {
          membership[membershipOffset + index] = 0u;
          return;
        }`
            : ''
        }
        let pointBase = pointsOffset + predictionRow * ${compactPrediction ? '4u' : '3u'};
        let column = points[pointBase];
        let row = points[pointBase + 1u];
        var inside = false;
        if (isFiniteValue(column) && isFiniteValue(row) &&
            ${
              centreCoordinates
                ? 'column >= -0.5 && row >= -0.5 && column < f32(WIDTH) - 0.5 && row < f32(HEIGHT) - 0.5'
                : 'column >= 0.0 && row >= 0.0 && column < f32(WIDTH) && row < f32(HEIGHT)'
            }) {
          let instance = index % REFERENCE_COUNT;
          let pixelColumn = containingPixelCentre(${centreCoordinates ? 'column' : 'pixelEdgeToCentre(column)'});
          let pixelRow = containingPixelCentre(${centreCoordinates ? 'row' : 'pixelEdgeToCentre(row)'});
          let cell = pixelRow * WIDTH + pixelColumn;
          inside = reference[referenceOffset + instance * WIDTH * HEIGHT + cell] != 0u;
        }
        membership[membershipOffset + index] = u32(inside);`
      })
    );
  }
  const order = predictionCount
    ? createScoreOrder(graph, id, nodes, confidence, {liveCount})
    : undefined;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-point-summary`,
      operation: OPERATION,
      variant: 'point-summary',
      invocationCount: MAXIMUM_PERCEPTION_METRIC_INSTANCES,
      workgroupSize: MAXIMUM_PERCEPTION_METRIC_INSTANCES,
      guardIndex: false,
      bindings: [
        ...(order ? [binding('sortedKeys', order.sortedKeys)] : []),
        ...(order && membership
          ? [binding('sortedIndices', order.sortedIndices), binding('membership', membership)]
          : []),
        binding('metrics', props.output.metrics, 'read_write'),
        binding('pairCounts', props.output.pairCounts, 'read_write')
      ],
      declarations: /* wgsl */ `
      override REFERENCE_COUNT: u32;
      ${order ? 'override PREDICTION_COUNT: u32; var<workgroup> livePrediction: u32;' : ''}
      ${membership ? 'var<workgroup> firstMatch: atomic<u32>;' : ''}`,
      constants: {
        REFERENCE_COUNT: referenceCount,
        ...(order ? {PREDICTION_COUNT: predictionCount} : {})
      },
      body: /* wgsl */ `
      var predictedCount = 0u;
      var matchedCount = 0u;
      ${membership ? 'var claimed = false;' : ''}
      ${
        order
          ? `
      // Predictions claim masks in score order (at most ${MAXIMUM_PERCEPTION_POINT_PREDICTIONS} ranks).
      // Each lane owns one mask and the lowest eligible row wins.
      for (var rank = 0u; rank < PREDICTION_COUNT; rank++) {
        if (localInvocationIndex == 0u) {
          livePrediction = sortedKeys[sortedKeysOffset + rank];
          ${membership ? 'atomicStore(&firstMatch, REFERENCE_COUNT);' : ''}
        }
        if (workgroupUniformLoad(&livePrediction) == 0u) { break; }
        predictedCount++;
        ${
          membership
            ? `
        let predictedRow = sortedIndices[sortedIndicesOffset + rank];
        let referenceRow = localInvocationIndex;
        if (referenceRow < REFERENCE_COUNT && !claimed &&
            membership[membershipOffset + predictedRow * REFERENCE_COUNT + referenceRow] != 0u) {
          atomicMin(&firstMatch, referenceRow);
        }
        workgroupBarrier();
        let winner = atomicLoad(&firstMatch);
        claimed = claimed || (referenceRow == winner && winner < REFERENCE_COUNT);
        matchedCount += u32(winner < REFERENCE_COUNT);`
            : ''
        }
        workgroupBarrier();
      }`
          : ''
      }
      if (localInvocationIndex != 0u) { return; }
      let bothEmpty = predictedCount == 0u && REFERENCE_COUNT == 0u;
      metrics[metricsOffset] = select(f32(matchedCount) / f32(max(1u, predictedCount)), 1.0, bothEmpty);
      metrics[metricsOffset + 1u] = select(f32(matchedCount) / f32(max(1u, REFERENCE_COUNT)), 1.0, bothEmpty);
      metrics[metricsOffset + 2u] = select(
        f32(2u * matchedCount) / f32(max(1u, predictedCount + REFERENCE_COUNT)), 1.0, bothEmpty);
      pairCounts[pairCountsOffset] = matchedCount;
      pairCounts[pairCountsOffset + 1u] = predictedCount - matchedCount;
      pairCounts[pairCountsOffset + 2u] = REFERENCE_COUNT - matchedCount;`
    })
  );
  if (props.compactPrediction !== undefined) {
    const input = props.compactPrediction.status;
    const evidence = [
      ['inputComplete', input.complete, '== 1u'],
      ['requiredCount', input.requiredCount, '== liveRows'],
      ['inputOverflow', input.overflow, '== 0u'],
      ['candidateOverflow', input.candidateOverflow, '== 0u'],
      ['invalidCount', input.invalidCount, '== 0u']
    ] as const;
    const conditions = evidence.flatMap(([name, view, comparison]) =>
      view ? [`${name}[${name}Offset] ${comparison}`] : []
    );
    if (!input.complete) conditions.push('false');
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-point-complete`,
        operation: OPERATION,
        variant: 'point-complete',
        invocationCount: 1,
        bindings: [
          binding('liveCount', input.count),
          ...evidence.flatMap(([name, view]) => (view ? [binding(name, view)] : [])),
          binding('complete', props.output.status.complete, 'read_write')
        ],
        declarations: 'override PREDICTION_CAPACITY: u32;',
        constants: {PREDICTION_CAPACITY: predictionCount},
        body: /* wgsl */ `
        let liveRows = liveCount[liveCountOffset];
        complete[completeOffset] = u32(liveRows <= PREDICTION_CAPACITY && ${conditions.join(' && ')});`
      })
    );
  }
  return nodes;
}

export function createBoxMetricNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: PerceptionMetricProps<'boxes'>
): readonly GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const predictionCount = props.prediction.centerYaw.length;
  const referenceCount = props.reference.centerYaw.length;
  const predictionSceneIds = props.prediction.sceneIds;
  const referenceSceneIds = props.reference.sceneIds;
  if (predictionCount && referenceCount) {
    const hasScenes = predictionSceneIds && referenceSceneIds;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-box-pair-iou`,
        operation: OPERATION,
        variant: 'box-pair-iou',
        invocationCount: predictionCount * referenceCount,
        bindings: [
          binding('predictionCenterYaw', props.prediction.centerYaw),
          binding('predictionSize', props.prediction.size),
          binding('referenceCenterYaw', props.reference.centerYaw),
          binding('referenceSize', props.reference.size),
          ...(predictionSceneIds && referenceSceneIds
            ? [
                binding('predictionSceneIds', predictionSceneIds),
                binding('referenceSceneIds', referenceSceneIds)
              ]
            : []),
          binding('iou', props.output.iou, 'read_write')
        ],
        declarations: BOX_INTERSECTION_WGSL + 'override REFERENCE_COUNT: u32;',
        constants: {REFERENCE_COUNT: referenceCount},
        body: /* wgsl */ `
        let predictionRow = index / REFERENCE_COUNT;
        let referenceRow = index % REFERENCE_COUNT;
        let predictionCenterBase = predictionCenterYawOffset + 4u * predictionRow;
        let referenceCenterBase = referenceCenterYawOffset + 4u * referenceRow;
        let predictionSizeBase = predictionSizeOffset + 3u * predictionRow;
        let referenceSizeBase = referenceSizeOffset + 3u * referenceRow;
        let predictedCenter = vec4f(predictionCenterYaw[predictionCenterBase],
          predictionCenterYaw[predictionCenterBase + 1u], predictionCenterYaw[predictionCenterBase + 2u],
          predictionCenterYaw[predictionCenterBase + 3u]);
        let expectedCenter = vec4f(referenceCenterYaw[referenceCenterBase],
          referenceCenterYaw[referenceCenterBase + 1u], referenceCenterYaw[referenceCenterBase + 2u],
          referenceCenterYaw[referenceCenterBase + 3u]);
        let predictedSize = vec3f(predictionSize[predictionSizeBase],
          predictionSize[predictionSizeBase + 1u], predictionSize[predictionSizeBase + 2u]);
        let expectedSize = vec3f(referenceSize[referenceSizeBase],
          referenceSize[referenceSizeBase + 1u], referenceSize[referenceSizeBase + 2u]);
        iou[iouOffset + index] = getNaN();
        if (!validMetricBox(predictedCenter, predictedSize) || !validMetricBox(expectedCenter, expectedSize)) {
          return;
        }
        ${
          hasScenes
            ? `
        let predictionScene = predictionSceneIds[predictionSceneIdsOffset + predictionRow];
        let referenceScene = referenceSceneIds[referenceSceneIdsOffset + referenceRow];
        if (predictionScene == ${GPU_BACKGROUND_LABEL}u || referenceScene == ${GPU_BACKGROUND_LABEL}u) { return; }
        if (predictionScene != referenceScene) {
          iou[iouOffset + index] = 0.0;
          return;
        }`
            : ''
        }
        iou[iouOffset + index] = metricBoxIoU(predictedCenter, predictedSize, expectedCenter, expectedSize);`
      })
    );
  }

  const averagePrecision = props.averagePrecision;
  const output = props.output.averagePrecision;
  if (!averagePrecision || !output) return nodes;
  if (!referenceCount) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-box-empty-ap`,
        operation: OPERATION,
        variant: 'box-empty-ap',
        invocationCount: output.length,
        bindings: [binding('averagePrecision', output, 'read_write')],
        declarations: GET_NAN_WGSL,
        body: 'averagePrecision[averagePrecisionOffset + index] = getNaN();'
      })
    );
    return nodes;
  }

  const referenceRows = createContributorTransientView(
    graph,
    `${id}-internal-box-reference-rows`,
    'uint32',
    referenceCount
  );
  const referenceTotal = createContributorTransientView(
    graph,
    `${id}-internal-box-reference-total`,
    'uint32',
    1
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-box-reference-validity`,
      operation: OPERATION,
      variant: 'box-reference-validity',
      invocationCount: referenceCount,
      bindings: [
        binding('referenceCenterYaw', props.reference.centerYaw),
        binding('referenceSize', props.reference.size),
        binding('referenceRows', referenceRows, 'read_write'),
        ...(referenceSceneIds ? [binding('referenceSceneIds', referenceSceneIds)] : [])
      ],
      declarations: BOX_VALIDITY_WGSL,
      body: /* wgsl */ `
      let centerBase = referenceCenterYawOffset + 4u * index;
      let sizeBase = referenceSizeOffset + 3u * index;
      let centerYaw = vec4f(referenceCenterYaw[centerBase], referenceCenterYaw[centerBase + 1u],
        referenceCenterYaw[centerBase + 2u], referenceCenterYaw[centerBase + 3u]);
      let size = vec3f(referenceSize[sizeBase], referenceSize[sizeBase + 1u], referenceSize[sizeBase + 2u]);
      referenceRows[referenceRowsOffset + index] = u32(validMetricBox(centerYaw, size)
        ${referenceSceneIds ? `&& referenceSceneIds[referenceSceneIdsOffset + index] != ${GPU_BACKGROUND_LABEL}u` : ''});`
    })
  );
  nodes.push(
    ...new GPUReduction({
      id: `${id}-internal-box-reference-reduce`,
      operation: 'sum',
      input: referenceRows,
      output: referenceTotal
    }).getCommandNodes(graph)
  );
  const order = predictionCount
    ? createScoreOrder(graph, id, nodes, averagePrecision.scores, {sceneIds: predictionSceneIds})
    : undefined;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-box-ap`,
      operation: OPERATION,
      variant: 'box-ap',
      // contract-allow: single-invocation — one reference-tier greedy assignment per threshold;
      // both box axes and the precision-envelope walk respect MAXIMUM_PERCEPTION_METRIC_INSTANCES = 256.
      invocationCount: output.length,
      // Each active lane runs the greedy walk for its own threshold.
      workgroupSize: 2,
      bindings: [
        binding('thresholds', averagePrecision.thresholds),
        binding('referenceTotal', referenceTotal),
        ...(order
          ? [
              binding('sortedKeys', order.sortedKeys),
              binding('sortedIndices', order.sortedIndices),
              binding('iou', props.output.iou)
            ]
          : []),
        binding('averagePrecision', output, 'read_write')
      ],
      declarations:
        GET_NAN_WGSL +
        IS_FINITE_VALUE_WGSL +
        (order ? 'override PREDICTION_COUNT: u32; override REFERENCE_COUNT: u32;' : ''),
      constants: order
        ? {PREDICTION_COUNT: predictionCount, REFERENCE_COUNT: referenceCount}
        : undefined,
      body: /* wgsl */ `
      let threshold = thresholds[thresholdsOffset + index];
      let population = referenceTotal[referenceTotalOffset];
      averagePrecision[averagePrecisionOffset + index] = getNaN();
      if (population == 0u || !isFiniteValue(threshold) || threshold < 1.1754943508222875e-38 ||
          threshold > 1.0) { return; }
      ${
        order
          ? `
      var claimed: array<u32, ${CLAIM_WORD_COUNT}>;
      var precisionAfterMatch: array<f32, ${MAXIMUM_PERCEPTION_METRIC_INSTANCES + 1}>;
      var matchedCount = 0u;
      // Bounded reference tier: exact score-ordered greedy assignment at this threshold.
      for (var rank = 0u; rank < PREDICTION_COUNT; rank++) {
        if (sortedKeys[sortedKeysOffset + rank] == 0u) { break; }
        let predictionRow = sortedIndices[sortedIndicesOffset + rank];
        var bestReference = REFERENCE_COUNT;
        var bestIoU = -1.0;
        // Omni3D replaces the current match on equal IoU, favoring the last eligible row.
        for (var referenceRow = 0u; referenceRow < REFERENCE_COUNT; referenceRow++) {
          let bit = 1u << (referenceRow % 32u);
          let overlap = iou[iouOffset + predictionRow * REFERENCE_COUNT + referenceRow];
          if ((claimed[referenceRow / 32u] & bit) == 0u && isFiniteValue(overlap) &&
              overlap >= threshold && overlap >= bestIoU) {
            bestReference = referenceRow;
            bestIoU = overlap;
          }
        }
        if (bestReference < REFERENCE_COUNT) {
          claimed[bestReference / 32u] |= 1u << (bestReference % 32u);
          matchedCount++;
          precisionAfterMatch[matchedCount] = f32(matchedCount) / f32(rank + 1u);
        }
      }
      // False positives cannot improve precision at fixed recall. Walk only TP steps and
      // count the 101 COCO recall samples by integer arithmetic, including recall zero.
      var precisionSum = 0.0;
      var envelope = 0.0;
      for (var matched = matchedCount; matched > 0u; matched--) {
        envelope = max(envelope, precisionAfterMatch[matched]);
        let lastSample = (100u * matched) / population;
        let previousSample = (100u * (matched - 1u)) / population;
        precisionSum += f32(lastSample - previousSample) * envelope;
      }
      averagePrecision[averagePrecisionOffset + index] = (precisionSum + envelope) / 101.0;
      `
          : 'averagePrecision[averagePrecisionOffset + index] = 0.0;'
      }`
    })
  );
  return nodes;
}
