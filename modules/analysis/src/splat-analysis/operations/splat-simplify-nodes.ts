// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUSplatSimplifyGroupStatus,
  GPUSplatSimplifyKey,
  GPUSplatSimplifyOutput
} from './gpu-splat-simplify';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import type {GPUSplatScene} from './splat-scene';
import {getSplatSimplifyFitNodes, SPLAT_SIMPLIFY_LAYOUT_WGSL} from './splat-simplify-fit';
import {
  getSplatSimplifyKeyNodes,
  SPLAT_SIMPLIFY_OPERATION,
  SPLAT_SIMPLIFY_PARAMETERS_WGSL
} from './splat-simplify-keys';
import {getSplatSimplifyPublishNodes} from './splat-simplify-publish';

type SimplifyNodeProps = {
  id: string;
  scene: GPUSplatScene;
  key: GPUSplatSimplifyKey;
  groupIds?: GraphDataView<'uint32'>;
  groupStatus?: GPUSplatSimplifyGroupStatus;
  voxelBits: number;
  output: GPUSplatSimplifyOutput;
  parameters?: GraphDataView<'float32'>;
  initialValues: Float32Array;
  maximumOutputRows: number;
  maximumRowsPerGroup: number;
};

/** Declares stable grouping and compact publication for a fixed input shape. @internal */
export function getSplatSimplifyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SimplifyNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, scene, output, initialValues, maximumOutputRows, groupStatus} = props;
  const rowCount = scene.positions.length;
  const {parameters, nodes: parameterNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-frame-parameters`,
    props.parameters ?? initialValues
  );
  const diagnostics = createTransientView(graph, `${id}-diagnostics`, 'uint32', 2);
  const nodes: GPUCommandNode<Parameters>[] = [
    ...parameterNodes,
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics, 'read_write'),
        ...(groupStatus
          ? [
              getWGSLKernelBinding('groupCandidateOverflow', groupStatus.candidateOverflow),
              getWGSLKernelBinding('groupConverged', groupStatus.converged),
              getWGSLKernelBinding('groupIterationLimitReached', groupStatus.iterationLimitReached),
              ...(groupStatus.complete
                ? [getWGSLKernelBinding('groupComplete', groupStatus.complete)]
                : [])
            ]
          : [])
      ],
      invocationCount: 1,
      body: /* wgsl */ `
        diagnostics[diagnosticsOffset] = ${
          groupStatus
            ? `u32(groupCandidateOverflow[groupCandidateOverflowOffset] != 0u ||
              groupConverged[groupConvergedOffset] != 1u ||
              groupIterationLimitReached[groupIterationLimitReachedOffset] != 0u
              ${groupStatus.complete ? '|| groupComplete[groupCompleteOffset] == 0u' : ''})`
            : '0u'
        };
        diagnostics[diagnosticsOffset + 1u] = 0u;`
    })
  ];
  if (rowCount === 0) {
    nodes.push(
      ...getStatusNodes(graph, {id, output, parameters, diagnostics, maximumOutputRows, rowCount})
    );
    return nodes;
  }

  const keys = getSplatSimplifyKeyNodes(graph, {...props, parameters, diagnostics});
  const {highKeys, lowKeys, sortedHighKeys, sortedRows, passKey, maskedKey, invalidKey} = keys;
  const heads = createTransientView(graph, `${id}-heads`, 'uint32', rowCount);
  const ranks = createTransientView(graph, `${id}-ranks`, 'uint32', rowCount);
  // One count, two words per possible group (start and high key), and one terminal start.
  const starts = createTransientView(graph, `${id}-segment-starts`, 'uint32', 2 * rowCount + 2);
  nodes.push(
    ...keys.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-mark-runs`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('sortedHighKeys', sortedHighKeys),
        getWGSLKernelBinding('sortedRows', sortedRows),
        getWGSLKernelBinding('lowKeys', lowKeys),
        getWGSLKernelBinding('heads', heads, 'read_write')
      ],
      invocationCount: rowCount,
      body: /* wgsl */ `
        var head = true;
        if (index > 0u) {
          let high = sortedHighKeys[sortedHighKeysOffset + index];
          let previousHigh = sortedHighKeys[sortedHighKeysOffset + index - 1u];
          let row = sortedRows[sortedRowsOffset + index];
          let previousRow = sortedRows[sortedRowsOffset + index - 1u];
          head = high != previousHigh || lowKeys[lowKeysOffset + row] != lowKeys[lowKeysOffset + previousRow];
        }
        heads[headsOffset + index] = u32(head);`
    }),
    ...new GPUScan({
      id: `${id}-run-ranks`,
      input: heads,
      output: ranks,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-segment-starts`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('sortedHighKeys', sortedHighKeys),
        getWGSLKernelBinding('heads', heads),
        getWGSLKernelBinding('ranks', ranks),
        getWGSLKernelBinding('starts', starts, 'read_write')
      ],
      invocationCount: rowCount,
      constants: {ROW_COUNT: rowCount},
      declarations: 'override ROW_COUNT: u32;',
      body: /* wgsl */ `
        let rank = ranks[ranksOffset + index];
        if (heads[headsOffset + index] != 0u) {
          let offset = startsOffset + 1u + 2u * (rank - 1u);
          starts[offset] = index;
          starts[offset + 1u] = sortedHighKeys[sortedHighKeysOffset + index];
        }
        if (index == ROW_COUNT - 1u) {
          starts[startsOffset] = rank;
          starts[startsOffset + 1u + 2u * rank] = ROW_COUNT;
        }`
    })
  );

  const fits = getSplatSimplifyFitNodes(graph, {
    ...props,
    starts,
    sortedRows,
    highKeys,
    passKey,
    parameters
  });
  const {fit} = fits;
  const emission = createTransientView(graph, `${id}-emission`, 'uint32', rowCount);
  const offsets = createTransientView(graph, `${id}-output-offsets`, 'uint32', rowCount);
  nodes.push(
    ...fits.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-mark-emission`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('sortedHighKeys', sortedHighKeys),
        getWGSLKernelBinding('heads', heads),
        getWGSLKernelBinding('ranks', ranks),
        getWGSLKernelBinding('fit', fit),
        getWGSLKernelBinding('emission', emission, 'read_write'),
        getWGSLKernelBinding('diagnostics', diagnostics, 'atomic')
      ],
      invocationCount: rowCount,
      constants: {MASKED_KEY: maskedKey},
      declarations: 'override MASKED_KEY: u32;' + SPLAT_SIMPLIFY_LAYOUT_WGSL,
      body: /* wgsl */ `
        let highKey = sortedHighKeys[sortedHighKeysOffset + index];
        let group = ranks[ranksOffset + index] - 1u;
        let offset = fitOffset + group * FIT_WORDS;
        let fitDecision = fit[offset + FIT_DECISION];
        let head = heads[headsOffset + index] != 0u;
        emission[emissionOffset + index] = u32(highKey < MASKED_KEY && (fitDecision != ACCEPT_MERGE || head));
        if (head) {
          if (fitDecision == GROUP_TOO_LARGE) { atomicOr(&diagnostics[diagnosticsOffset], 1u); }
          if (fit[offset + FIT_FLAGS] != 0u) { atomicOr(&diagnostics[diagnosticsOffset + 1u], 1u); }
        }`
    }),
    ...new GPUScan({id: `${id}-scan-emission`, input: emission, output: offsets}).getCommandNodes(
      graph
    ),
    ...getStatusNodes(graph, {
      id,
      parameters,
      diagnostics,
      output,
      maximumOutputRows,
      rowCount,
      frame: {emission, offsets, sortedHighKeys, maskedKey, invalidKey}
    }),
    ...getSplatSimplifyPublishNodes(graph, {
      id,
      scene,
      output,
      maximumOutputRows,
      sortedRows,
      starts,
      ranks,
      fit,
      offsets,
      sortedHighKeys,
      maskedKey
    })
  );
  return nodes;
}

function getStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    output: GPUSplatSimplifyOutput;
    rowCount: number;
    maximumOutputRows: number;
    parameters: GraphDataView<'float32'>;
    diagnostics: GraphDataView<'uint32'>;
    frame?: {
      emission: GraphDataView<'uint32'>;
      offsets: GraphDataView<'uint32'>;
      sortedHighKeys: GraphDataView<'uint32'>;
      maskedKey: number;
      invalidKey: number;
    };
  }
): GPUCommandNode<Parameters>[] {
  const {id, output, rowCount, frame, diagnostics, parameters, maximumOutputRows} = props;
  const {
    count,
    requiredCount,
    overflow,
    invalidCount,
    candidateOverflow,
    approximation,
    complete,
    maskedCount
  } = output.status;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-publish-cardinality`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('count', count, 'read_write'),
        getWGSLKernelBinding('requiredCount', requiredCount, 'read_write'),
        getWGSLKernelBinding('overflow', overflow, 'read_write'),
        getWGSLKernelBinding('invalidCount', invalidCount, 'read_write'),
        ...(maskedCount ? [getWGSLKernelBinding('maskedCount', maskedCount, 'read_write')] : []),
        ...(frame
          ? [
              getWGSLKernelBinding('emission', frame.emission),
              getWGSLKernelBinding('offsets', frame.offsets),
              getWGSLKernelBinding('sortedHighKeys', frame.sortedHighKeys)
            ]
          : [])
      ],
      // contract-allow: single-invocation binary-search sorted key boundaries with at most
      // 21 steps per search, bounded by GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS = 1048576.
      invocationCount: 1,
      constants: {
        OUTPUT_CAPACITY: maximumOutputRows,
        ...(frame ? {ROW_COUNT: rowCount, INVALID_KEY: frame.invalidKey} : {})
      },
      declarations: /* wgsl */ `
        override OUTPUT_CAPACITY: u32;
        ${
          frame
            ? `override ROW_COUNT: u32;
          override INVALID_KEY: u32;
          ${getBinarySearchWGSL('sortedHighKeys')}`
            : ''
        }`,
      body: /* wgsl */ `
        ${
          frame
            ? `
          let last = ROW_COUNT - 1u;
          let required = offsets[offsetsOffset + last] + emission[emissionOffset + last];
          let firstInvalid = lowerBoundSortedHighKeys(0u, ROW_COUNT, INVALID_KEY);
          invalidCount[invalidCountOffset] = ROW_COUNT - firstInvalid;
          ${
            maskedCount
              ? `maskedCount[maskedCountOffset] = firstInvalid - lowerBoundSortedHighKeys(0u, firstInvalid, ${frame.maskedKey}u);`
              : ''
          }`
            : `let required = 0u;
             invalidCount[invalidCountOffset] = 0u;
             ${maskedCount ? 'maskedCount[maskedCountOffset] = 0u;' : ''}`
        }
        count[countOffset] = min(required, OUTPUT_CAPACITY);
        requiredCount[requiredCountOffset] = required;
        overflow[overflowOffset] = u32(required > OUTPUT_CAPACITY);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-completeness`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('candidateOverflow', candidateOverflow, 'read_write'),
        getWGSLKernelBinding('approximation', approximation, 'read_write'),
        ...(complete
          ? [
              getWGSLKernelBinding('overflow', overflow),
              getWGSLKernelBinding('complete', complete, 'read_write')
            ]
          : [])
      ],
      invocationCount: 1,
      declarations: SPLAT_COVARIANCE_WGSL + SPLAT_SIMPLIFY_PARAMETERS_WGSL,
      body: /* wgsl */ `
        let candidateLoss = diagnostics[diagnosticsOffset];
        let approximate = candidateLoss != 0u || diagnostics[diagnosticsOffset + 1u] != 0u ||
          !areSimplifyParametersValid();
        candidateOverflow[candidateOverflowOffset] = candidateLoss;
        approximation[approximationOffset] = u32(approximate);
        ${complete ? 'complete[completeOffset] = u32(!approximate && overflow[overflowOffset] == 0u);' : ''}`
    }),
    ...(output.mask.length > 0
      ? [
          createWGSLKernelNode(graph, {
            id: `${id}-publish-mask`,
            operation: SPLAT_SIMPLIFY_OPERATION,
            bindings: [
              getWGSLKernelBinding('count', count),
              getWGSLKernelBinding('mask', output.mask, 'read_write'),
              getWGSLKernelBinding('positions', output.positions, 'read_write')
            ],
            invocationCount: output.mask.length,
            declarations: GET_NAN_WGSL,
            body: /* wgsl */ `
              let live = index < count[countOffset];
              mask[maskOffset + index] = u32(live);
              if (!live) {
                let offset = positionsOffset + 3u * index;
                let missing = getNaN();
                positions[offset] = missing;
                positions[offset + 1u] = missing;
                positions[offset + 2u] = missing;
              }`
          })
        ]
      : [])
  ];
}
