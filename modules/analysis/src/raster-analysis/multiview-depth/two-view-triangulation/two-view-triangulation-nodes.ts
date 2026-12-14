// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {TwoViewTriangulationPlan} from './gpu-two-view-triangulation';
import {NORMALIZED_DLT_WGSL} from './two-view-triangulation-dlt-wgsl';
import {
  EVALUATE_REPROJECTION_BODY,
  EVALUATE_REPROJECTION_WGSL,
  PAIR_STATE_WGSL,
  PREPARE_TRIANGULATION_BODY,
  PREPARE_TRIANGULATION_WGSL,
  TRIANGULATE_BODY,
  TRIANGULATE_DLT_BODY,
  TRIANGULATE_DLT_WGSL,
  TRIANGULATE_WGSL
} from './two-view-triangulation-kernels';
import {
  DIAGNOSTIC_WORDS,
  EXTRINSIC_WORDS,
  PAIR_STATE_WORDS
} from './two-view-triangulation-parameters';

export function createTwoViewTriangulationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: TwoViewTriangulationPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    cameraCount,
    pairCount,
    matchCount,
    capacity,
    method,
    maximumIterations,
    inputPorts,
    outputPorts
  } = plan;
  const useDlt = method === 'dlt';
  const {intrinsics, extrinsics, pairs, mask, observations, featureIds, parameters} = inputPorts;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const kernel = (name: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...props,
        id: `${id}-${name}`,
        operation: 'GPUTwoViewTriangulation'
      })
    );
  };
  const binding = getWGSLKernelBinding;
  const readWords = (name: string, view: GraphDataView): WGSLKernelBinding => ({
    ...binding(name, view),
    type: 'u32'
  });
  const writeWords = (name: string, view: GraphDataView): WGSLKernelBinding => ({
    ...binding(name, view, 'read_write'),
    type: 'u32'
  });

  const candidateCount = Math.max(1, pairCount);
  const candidates = createTransientView(graph, `${id}-candidates`, 'uint32', candidateCount);
  const winner = createTransientView(graph, `${id}-winner`, 'uint32', 1);
  kernel('mark-accepted-pairs', {
    invocationCount: candidateCount,
    bindings: [binding('pairMask', mask), binding('candidates', candidates, 'read_write')],
    declarations: 'override PAIR_COUNT: u32;',
    constants: {PAIR_COUNT: pairCount},
    body: /* wgsl */ `
var candidate = 0xffffffffu;
if (index < PAIR_COUNT && pairMask[pairMaskOffset + index] != 0u) {
  candidate = index;
}
candidates[candidatesOffset + index] = candidate;`
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-first-accepted-pair`,
      input: candidates,
      output: winner,
      operation: 'min'
    }).getCommandNodes(graph)
  );

  const pairState = createTransientView(graph, `${id}-pair-state`, 'uint32', PAIR_STATE_WORDS);
  kernel('prepare-pair', {
    invocationCount: 1,
    bindings: [
      binding('winner', winner),
      binding('pairs', pairs),
      binding('intrinsics', intrinsics),
      binding('extrinsics', extrinsics),
      binding('parameters', parameters),
      binding('pairState', pairState, 'read_write'),
      binding('pairRow', outputPorts['output.cameraPair.pairRow'], 'read_write'),
      binding('cameraRows', outputPorts['output.cameraPair.cameraRows'], 'read_write')
    ],
    declarations: PREPARE_TRIANGULATION_WGSL,
    constants: {CAMERA_COUNT: cameraCount, MATCH_COUNT: matchCount, USE_DLT: Number(useDlt)},
    body: PREPARE_TRIANGULATION_BODY
  });
  kernel('publish-camera-words', {
    invocationCount: 2 * EXTRINSIC_WORDS,
    bindings: [
      binding('pairState', pairState),
      readWords('sourceIntrinsics', intrinsics),
      readWords('sourceExtrinsics', extrinsics),
      writeWords('destinationIntrinsics', outputPorts['output.cameraPair.intrinsics']),
      writeWords('destinationExtrinsics', outputPorts['output.cameraPair.extrinsics'])
    ],
    declarations: PAIR_STATE_WGSL,
    body: /* wgsl */ `
let cameraSide = index / EXTRINSIC_WORDS;
let word = index % EXTRINSIC_WORDS;
let cameraRow = pairState[pairStateOffset + cameraSide];
var extrinsicWord = MISSING_FLOAT_WORD;
if (cameraRow != MISSING_ROW) {
  extrinsicWord = sourceExtrinsics[sourceExtrinsicsOffset + cameraRow * EXTRINSIC_WORDS + word];
}
destinationExtrinsics[destinationExtrinsicsOffset + index] = extrinsicWord;
if (word < INTRINSIC_WORDS) {
  var intrinsicWord = MISSING_FLOAT_WORD;
  if (cameraRow != MISSING_ROW) {
    intrinsicWord = sourceIntrinsics[sourceIntrinsicsOffset + cameraRow * INTRINSIC_WORDS + word];
  }
  destinationIntrinsics[destinationIntrinsicsOffset + cameraSide * INTRINSIC_WORDS + word] =
    intrinsicWord;
}`
  });

  const validity = outputPorts['output.validity'];
  const offsets =
    matchCount > 0
      ? createTransientView(graph, `${id}-seed-offsets`, 'uint32', matchCount)
      : undefined;
  const iterationLimit =
    useDlt && offsets
      ? createTransientView(graph, `${id}-internal-iteration-limit`, 'uint32', 1)
      : undefined;
  const iterationLimitValue = iterationLimit ? 'iterationLimit[iterationLimitOffset]' : '0u';
  if (iterationLimit) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-iteration-limit`,
        operation: 'GPUTwoViewTriangulation',
        view: iterationLimit,
        type: 'u32',
        value: '0u'
      })
    );
  }
  if (offsets) {
    const diagnostics = createTransientView(
      graph,
      `${id}-diagnostics`,
      'float32',
      matchCount * DIAGNOSTIC_WORDS
    );
    kernel('triangulate', {
      invocationCount: matchCount,
      bindings: [
        binding('pairState', pairState),
        binding('intrinsics', intrinsics),
        binding('extrinsics', extrinsics),
        binding('observations', observations),
        binding('diagnostics', diagnostics, 'read_write'),
        ...(iterationLimit ? [binding('iterationLimit', iterationLimit, 'atomic')] : [])
      ],
      declarations: useDlt ? TRIANGULATE_DLT_WGSL + NORMALIZED_DLT_WGSL : TRIANGULATE_WGSL,
      constants: useDlt ? {MAXIMUM_ITERATIONS: maximumIterations} : undefined,
      body: useDlt ? TRIANGULATE_DLT_BODY : TRIANGULATE_BODY
    });
    kernel('evaluate-reprojection', {
      invocationCount: matchCount,
      bindings: [
        binding('pairState', pairState),
        binding('intrinsics', intrinsics),
        binding('extrinsics', extrinsics),
        binding('observations', observations),
        binding('featureIds', featureIds),
        binding('parameters', parameters),
        binding('diagnostics', diagnostics, 'read_write'),
        binding('validity', validity, 'read_write')
      ],
      declarations: EVALUATE_REPROJECTION_WGSL,
      body: EVALUATE_REPROJECTION_BODY
    });
    kernel('publish-diagnostics', {
      invocationCount: matchCount,
      bindings: [
        binding('diagnostics', diagnostics),
        binding('points', outputPorts['output.points'], 'read_write'),
        binding('depths', outputPorts['output.depths'], 'read_write'),
        binding('parallax', outputPorts['output.parallax'], 'read_write'),
        binding('reprojectionResiduals', outputPorts['output.reprojectionResiduals'], 'read_write')
      ],
      body: /* wgsl */ `
let source = diagnosticsOffset + index * ${DIAGNOSTIC_WORDS}u;
let point = pointsOffset + index * 4u;
points[point] = diagnostics[source];
points[point + 1u] = diagnostics[source + 1u];
points[point + 2u] = diagnostics[source + 2u];
points[point + 3u] = 0.0;
let depth = depthsOffset + index * 2u;
depths[depth] = diagnostics[source + 4u];
depths[depth + 1u] = diagnostics[source + 5u];
parallax[parallaxOffset + index] = diagnostics[source + 6u];
let residual = reprojectionResidualsOffset + index * 2u;
reprojectionResiduals[residual] = diagnostics[source + 7u];
reprojectionResiduals[residual + 1u] = diagnostics[source + 8u];`
    });
    nodes.push(
      ...new GPUScan({
        id: `${id}-scan-seeds`,
        input: validity,
        output: offsets,
        mode: 'exclusive'
      }).getCommandNodes(graph)
    );
    if (capacity > 0) {
      kernel('scatter-seeds', {
        invocationCount: matchCount,
        bindings: [
          binding('validity', validity),
          binding('offsets', offsets),
          binding('points', outputPorts['output.points']),
          binding('featureIds', featureIds),
          binding('ids', outputPorts['output.seed.ids'], 'read_write'),
          binding('seedPoints', outputPorts['output.seed.points'], 'read_write'),
          binding('sourceFeatureIds', outputPorts['output.seed.sourceFeatureIds'], 'read_write')
        ],
        declarations: 'override CAPACITY: u32;',
        constants: {CAPACITY: capacity},
        body: /* wgsl */ `
if (validity[validityOffset + index] == 0u) { return; }
let slot = offsets[offsetsOffset + index];
if (slot >= CAPACITY) { return; }
ids[idsOffset + slot] = index;
let point = pointsOffset + index * 4u;
let seedPoint = seedPointsOffset + slot * 4u;
seedPoints[seedPoint] = points[point];
seedPoints[seedPoint + 1u] = points[point + 1u];
seedPoints[seedPoint + 2u] = points[point + 2u];
seedPoints[seedPoint + 3u] = points[point + 3u];
let source = featureIdsOffset + index * 2u;
let destination = sourceFeatureIdsOffset + slot * 2u;
sourceFeatureIds[destination] = featureIds[source];
sourceFeatureIds[destination + 1u] = featureIds[source + 1u];`
      });
    }
  }
  kernel('publish-seed-status', {
    invocationCount: 1,
    bindings: [
      binding('pairState', pairState),
      ...(offsets ? [binding('offsets', offsets), binding('validity', validity)] : []),
      ...(iterationLimit ? [binding('iterationLimit', iterationLimit)] : []),
      binding('count', outputPorts['output.seed.status.count'], 'read_write'),
      binding('requiredCount', outputPorts['output.seed.status.requiredCount'], 'read_write'),
      binding('overflow', outputPorts['output.seed.status.overflow'], 'read_write'),
      binding('complete', outputPorts['output.seed.status.complete'], 'read_write')
    ],
    declarations: `${PAIR_STATE_WGSL}
override CAPACITY: u32;${offsets ? '\noverride LAST_MATCH: u32;' : ''}`,
    constants: offsets ? {LAST_MATCH: matchCount - 1, CAPACITY: capacity} : {CAPACITY: capacity},
    body: /* wgsl */ `
let required = ${
      offsets ? 'offsets[offsetsOffset + LAST_MATCH] + validity[validityOffset + LAST_MATCH]' : '0u'
    };
let limitReached = ${iterationLimitValue};
count[countOffset] = min(required, CAPACITY);
requiredCount[requiredCountOffset] = required;
overflow[overflowOffset] = select(0u, 1u, required > CAPACITY);
complete[completeOffset] = select(
  0u, 1u, pairState[pairStateOffset + PAIR_READY] != 0u && required <= CAPACITY && limitReached == 0u
);`
  });

  const iterationStatus = outputPorts['output.seed.status.iterationLimitReached'];
  const convergenceStatus = outputPorts['output.seed.status.converged'];
  if (iterationStatus || convergenceStatus) {
    const checkConvergence = useDlt && Boolean(convergenceStatus);
    const convergenceValue = checkConvergence
      ? 'select(0u, 1u, pairState[pairStateOffset + PAIR_READY] != 0u && limitReached == 0u)'
      : '0u';
    kernel('publish-iteration-status', {
      invocationCount: 1,
      bindings: [
        ...(iterationLimit ? [binding('iterationLimit', iterationLimit)] : []),
        ...(checkConvergence ? [binding('pairState', pairState)] : []),
        ...(iterationStatus
          ? [binding('iterationLimitReached', iterationStatus, 'read_write')]
          : []),
        ...(convergenceStatus ? [binding('converged', convergenceStatus, 'read_write')] : [])
      ],
      declarations: checkConvergence ? PAIR_STATE_WGSL : undefined,
      body: /* wgsl */ `
let limitReached = ${iterationLimitValue};
${iterationStatus ? 'iterationLimitReached[iterationLimitReachedOffset] = limitReached;' : ''}
${convergenceStatus ? `converged[convergedOffset] = ${convergenceValue};` : ''}`
    });
  }
  return nodes;
}
