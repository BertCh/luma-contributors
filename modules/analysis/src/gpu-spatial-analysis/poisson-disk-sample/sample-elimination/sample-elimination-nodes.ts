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
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPoissonDiskSampleEliminationOutput} from './gpu-poisson-disk-sample-elimination';
import {
  ELIGIBILITY_BODY,
  ELIGIBILITY_DECLARATIONS,
  ELIMINATION_CARDINALITY_BODY,
  ELIMINATION_PROGRESS_BODY,
  ELIMINATION_ROUND_BODY,
  ELIMINATION_ROUND_DECLARATIONS,
  ELIMINATION_SCATTER_BODY,
  ELIMINATION_STATE_DECLARATIONS,
  getSampleEliminationOpenKernel,
  PAIR_WEIGHT_BODY,
  PAIR_WEIGHT_DECLARATIONS,
  SAMPLE_ELIMINATION_SCORE_WORD_COUNT,
  SAMPLE_ELIMINATION_STATE_LENGTH,
  SAMPLE_ELIMINATION_WORKGROUP_SIZE,
  SCORE_INITIALIZATION_BODY,
  SCORE_INITIALIZATION_DECLARATIONS
} from './sample-elimination-kernels';
import {MAXIMUM_DOMAIN_AREA, MINIMUM_DOMAIN_AREA} from './sample-elimination-parameters';

const OPERATION = 'GPUPoissonDiskSampleElimination';

function storage(
  name: string,
  view: GraphDataView,
  access: WGSLKernelBinding['access']
): WGSLKernelBinding {
  return {name, view, access, type: 'u32'};
}

export function getSampleEliminationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    candidatePositions: GraphDataView<'float32x2'>;
    parameters?: GraphDataView<'uint32'>;
    output: GPUPoissonDiskSampleEliminationOutput;
    domainArea: number;
    sampleCount: number;
    roundCount: number;
    seed: number;
  }
): GPUCommandNode<Parameters>[] {
  const {id, candidatePositions, parameters, output, sampleCount, roundCount} = props;
  const candidateCount = candidatePositions.length;
  // Use a single inactive scratch row for empty input, so no command binds an empty view.
  const scratchRows = Math.max(candidateCount, 1);
  const liveRows = createTransientView(graph, `${id}-live-rows`, 'uint32', scratchRows);
  const eligibleCount = createTransientView(graph, `${id}-eligible-count`, 'uint32', 1);
  const state = createTransientView(
    graph,
    `${id}-state`,
    'uint32',
    SAMPLE_ELIMINATION_STATE_LENGTH
  );
  const nodes: GPUCommandNode<Parameters>[] = [];
  const append = (
    suffix: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {id: `${id}-${suffix}`, operation: OPERATION, ...kernel})
    );
  };

  const classifyRows = candidateCount > 0 && sampleCount > 0;
  append('classify', {
    variant: 'candidate-eligibility',
    invocationCount: scratchRows,
    bindings: [
      storage('liveRows', liveRows, 'read_write'),
      ...(classifyRows ? [storage('candidatePositions', candidatePositions, 'read')] : [])
    ],
    declarations: classifyRows ? ELIGIBILITY_DECLARATIONS : undefined,
    body: classifyRows ? ELIGIBILITY_BODY : 'liveRows[liveRowsOffset + index] = 0u;'
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-count-eligible`,
      operation: 'sum',
      input: liveRows,
      output: eligibleCount
    }).getCommandNodes(graph)
  );

  const weightSlot = 0;
  const scoreSlot = 1;
  const eliminationSlot = 2;
  const dispatch =
    roundCount > 0
      ? createWGSLDispatchGate(graph, {
          id: `${id}-dispatch`,
          operation: OPERATION,
          shapes: [
            [candidateCount ** 2],
            [candidateCount],
            [SAMPLE_ELIMINATION_WORKGROUP_SIZE, SAMPLE_ELIMINATION_WORKGROUP_SIZE]
          ]
        })
      : undefined;

  append('open', {
    variant: 'initialize-elimination-state',
    invocationCount: 1,
    bindings: [
      storage('eligibleCount', eligibleCount, 'read'),
      storage('state', state, 'read_write'),
      ...(parameters ? [storage('parameters', parameters, 'read')] : []),
      ...(dispatch ? [dispatch.binding] : [])
    ],
    constants: {
      SAMPLE_COUNT: sampleCount,
      MINIMUM_AREA: MINIMUM_DOMAIN_AREA,
      MAXIMUM_AREA: MAXIMUM_DOMAIN_AREA,
      ...(parameters ? {} : {DOMAIN_AREA: props.domainArea, SEED: props.seed})
    },
    ...getSampleEliminationOpenKernel(Boolean(parameters), dispatch)
  });

  if (dispatch) {
    const candidateConstants = {CANDIDATE_COUNT: candidateCount};
    const pairWeights = createTransientView(graph, `${id}-weights`, 'uint32', candidateCount ** 2);
    const scores = createTransientView(
      graph,
      `${id}-scores`,
      'uint32',
      candidateCount * SAMPLE_ELIMINATION_SCORE_WORD_COUNT
    );
    const priorities = createTransientView(graph, `${id}-priorities`, 'uint32', candidateCount);
    append('pair-weights', {
      variant: 'symmetric-pair-weights',
      invocationCount: candidateCount ** 2,
      constants: candidateConstants,
      bindings: [
        storage('liveRows', liveRows, 'read'),
        storage('candidatePositions', candidatePositions, 'read'),
        storage('state', state, 'read'),
        storage('pairWeights', pairWeights, 'read_write')
      ],
      declarations: PAIR_WEIGHT_DECLARATIONS,
      body: PAIR_WEIGHT_BODY,
      ...dispatch.getGate(weightSlot)
    });
    append('scores', {
      variant: 'initialize-elimination-scores',
      invocationCount: candidateCount,
      constants: candidateConstants,
      bindings: [
        storage('pairWeights', pairWeights, 'read'),
        storage('state', state, 'read'),
        storage('scores', scores, 'read_write'),
        storage('priorities', priorities, 'read_write')
      ],
      declarations: SCORE_INITIALIZATION_DECLARATIONS,
      body: SCORE_INITIALIZATION_BODY,
      ...dispatch.getGate(scoreSlot)
    });

    for (let round = 0; round < roundCount; round++) {
      append(`round-${round}`, {
        variant: 'eliminate-crowded-candidate',
        invocationCount: SAMPLE_ELIMINATION_WORKGROUP_SIZE,
        workgroupSize: SAMPLE_ELIMINATION_WORKGROUP_SIZE,
        // All 128 lanes participate in the tree, including those beyond candidateCount.
        guardIndex: false,
        constants: candidateConstants,
        bindings: [
          storage('pairWeights', pairWeights, 'read'),
          storage('priorities', priorities, 'read'),
          storage('liveRows', liveRows, 'read_write'),
          storage('scores', scores, 'read_write'),
          storage('state', state, 'read_write')
        ],
        declarations: ELIMINATION_ROUND_DECLARATIONS,
        body: ELIMINATION_ROUND_BODY,
        ...dispatch.getGate(eliminationSlot)
      });
      // This writer must be direct, because WebGPU forbids indirect and storage-write use
      // of the same buffer in one dispatch. Later elimination rounds launch zero workgroups.
      if (round + 1 < roundCount) {
        append(`round-${round}-close`, {
          variant: 'close-elimination-round',
          invocationCount: 1,
          constants: {SAMPLE_COUNT: sampleCount},
          bindings: [storage('state', state, 'read'), dispatch.binding],
          declarations: ELIMINATION_STATE_DECLARATIONS + 'override SAMPLE_COUNT: u32;',
          body: `
  if (state[stateOffset + RETAINED_COUNT_WORD] <= SAMPLE_COUNT) {
    ${dispatch.disarmWGSL}
  }`
        });
      }
    }
  }

  const capacity = output.ids.length;
  if (classifyRows && capacity > 0) {
    const prefix = createTransientView(graph, `${id}-prefix`, 'uint32', candidateCount);
    nodes.push(
      ...new GPUScan({
        id: `${id}-scan-survivors`,
        input: liveRows,
        output: prefix,
        mode: 'inclusive'
      }).getCommandNodes(graph)
    );
    append('scatter', {
      variant: 'scatter-survivors',
      invocationCount: candidateCount,
      bindings: [
        storage('candidatePositions', candidatePositions, 'read'),
        storage('liveRows', liveRows, 'read'),
        storage('prefix', prefix, 'read'),
        storage('state', state, 'read'),
        storage('ids', output.ids, 'read_write'),
        storage('positions', output.positions, 'read_write')
      ],
      declarations: ELIMINATION_STATE_DECLARATIONS + 'override CAPACITY: u32;',
      constants: {CAPACITY: capacity},
      body: ELIMINATION_SCATTER_BODY
    });
  }

  const {status} = output;
  append('publish-cardinality', {
    variant: 'publish-cardinality',
    invocationCount: 1,
    bindings: [
      storage('state', state, 'read'),
      storage('count', status.count, 'read_write'),
      storage('requiredCount', status.requiredCount, 'read_write'),
      storage('overflow', status.overflow, 'read_write'),
      storage('complete', status.complete, 'read_write')
    ],
    declarations:
      ELIMINATION_STATE_DECLARATIONS + 'override SAMPLE_COUNT: u32; override CAPACITY: u32;',
    constants: {SAMPLE_COUNT: sampleCount, CAPACITY: capacity},
    body: ELIMINATION_CARDINALITY_BODY
  });
  append('publish-progress', {
    variant: 'publish-progress',
    invocationCount: 1,
    bindings: [
      storage('state', state, 'read'),
      storage('unresolvedCount', status.unresolvedCount, 'read_write'),
      storage('iterationCount', status.iterationCount, 'read_write'),
      storage('converged', status.converged, 'read_write'),
      storage('iterationLimitReached', status.iterationLimitReached, 'read_write'),
      storage('approximation', status.approximation, 'read_write')
    ],
    declarations: ELIMINATION_STATE_DECLARATIONS + 'override SAMPLE_COUNT: u32;',
    constants: {SAMPLE_COUNT: sampleCount},
    body: ELIMINATION_PROGRESS_BODY
  });
  return nodes;
}
