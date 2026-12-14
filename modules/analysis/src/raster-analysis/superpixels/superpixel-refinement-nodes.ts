// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPURasterSuperpixelRefinement,
  GPURasterSuperpixelRefinementOutput
} from './gpu-raster-superpixels';
import {
  COMMIT_REFINEMENT_BODY,
  GATHER_REFINEMENT_INPUTS_BODY,
  getRefinementShapeWGSL,
  INITIALIZE_REFINEMENT_SCORES_BODY,
  PROPAGATE_REFINEMENT_BODY,
  PROPAGATE_REFINEMENT_WGSL,
  PUBLISH_REFINEMENT_RASTER_BODY,
  REFINEMENT_FACES_WGSL,
  REFINEMENT_STATE_WGSL,
  RESOLVE_REFINEMENT_REGIONS_BODY
} from './superpixel-refinement-kernels';
import {
  SUPERPIXEL_REFINEMENT_INVALID_ROWS_WORD,
  SUPERPIXEL_REFINEMENT_REGION_WORDS,
  SUPERPIXEL_REFINEMENT_STATE_WORDS,
  SUPERPIXEL_REFINEMENT_UNRESOLVED_REGIONS_WORD
} from './superpixel-refinement-parameters';
import {COMPONENT_STATE_WGSL} from './superpixels-connectivity';
import {STATE_WGSL} from './superpixels-kernels';
import {SUPERPIXEL_WORKGROUP_SIZE} from './superpixels-parameters';

export function getSuperpixelRefinementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  props: {
    width: number;
    refinement: Required<GPURasterSuperpixelRefinement>;
    output: GPURasterSuperpixelRefinementOutput;
    regions: GraphDataView<'uint32'>;
    clusteringState: GraphDataView<'uint32'>;
    componentState: GraphDataView<'uint32'>;
  }
) {
  const {width, refinement, output, regions, clusteringState, componentState} = props;
  const {seeds, weights, classCount, maximumIterations} = refinement;
  const {status} = output;
  const cellCount = regions.length;
  const scoreCount = cellCount * classCount;
  const regionWordCount = cellCount * SUPERPIXEL_REFINEMENT_REGION_WORDS;
  const workgroupSize = SUPERPIXEL_WORKGROUP_SIZE;
  const scratch = (suffix: string, length: number) =>
    createContributorTransientView(graph, `${id}-internal-refinement-${suffix}`, 'uint32', length);
  const regionSeeds = scratch('seeds', regionWordCount);
  const scores = scratch('scores', scoreCount);
  const proposals = scratch('proposals', scoreCount);
  const regionResults = scratch('results', regionWordCount);
  const control = scratch('control', SUPERPIXEL_REFINEMENT_STATE_WORDS);
  const rowFlags = scratch('row-flags', cellCount);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-internal-refinement-gate`,
    operation,
    shapes: [
      [cellCount, workgroupSize],
      [scoreCount, workgroupSize]
    ]
  });
  const faceDispatch = gate.getGate(0);
  const scoreDispatch = gate.getGate(1);

  const kernel = (
    suffix: string,
    settings: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'workgroupSize' | 'variant'>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-refinement-${suffix}`,
      operation,
      workgroupSize,
      variant: `superpixel-refinement-${suffix.replace(/-\d+$/, '')}`,
      ...settings
    });
  const binding = getWGSLKernelBinding;
  const shapeWGSL = getRefinementShapeWGSL(width, classCount);
  const readRegions = binding('regions', regions);
  // A raw u32 binding compares positive float32 encodings exactly, including subnormal values.
  const readWeights: WGSLKernelBinding = {
    name: 'weights',
    view: weights,
    type: 'u32',
    access: 'read'
  };
  const readSeeds = binding('regionSeeds', regionSeeds);
  const readScores = binding('scores', scores);
  const writeControl = binding('control', control, 'read_write');
  const atomicControl = binding('control', control, 'atomic');
  const writeRowFlags = binding('rowFlags', rowFlags, 'read_write');
  const sumRowFlags = (suffix: string, controlWord: number) =>
    new GPUReduction({
      id: `${id}-internal-refinement-${suffix}`,
      input: rowFlags,
      output: graph.createDataView(control.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: control.byteOffset + controlWord * 4
      }),
      operation: 'sum'
    }).getCommandNodes(graph);
  const nodes = [
    kernel('start', {
      invocationCount: 1,
      bindings: [
        binding('clusteringState', clusteringState),
        binding('componentState', componentState),
        writeControl,
        gate.binding
      ],
      declarations: STATE_WGSL + COMPONENT_STATE_WGSL + REFINEMENT_STATE_WGSL,
      body: `let usable = clusteringState[clusteringStateOffset + PARAMETERS_VALID] != 0u;
  let stable = clusteringState[clusteringStateOffset + CONVERGED] != 0u &&
    componentState[componentStateOffset + COMPONENT_CONVERGED] != 0u;
  control[controlOffset + SOURCE_USABLE] = u32(usable);
  control[controlOffset + SOURCE_COMPLETE] = u32(usable && stable);
  control[controlOffset + PROPAGATION_ROUNDS] = 0u;
  control[controlOffset + PROPAGATION_CONVERGED] = 0u;
  control[controlOffset + PROPAGATION_CHANGED] = 0u;
  ${gate.armWGSL}
  if (!usable) { ${gate.disarmWGSL} }`
    }),
    kernel('clear-seeds', {
      invocationCount: cellCount,
      bindings: [binding('regionSeeds', regionSeeds, 'read_write')],
      declarations: shapeWGSL,
      body: `regionSeeds[regionSeedsOffset + 2u * index] = NO_REGION;
  regionSeeds[regionSeedsOffset + 2u * index + 1u] = 0u;`
    }),
    kernel('gather-inputs', {
      invocationCount: cellCount,
      bindings: [
        readRegions,
        binding('seeds', seeds),
        readWeights,
        binding('regionSeeds', regionSeeds, 'atomic'),
        writeRowFlags
      ],
      declarations: shapeWGSL + REFINEMENT_FACES_WGSL,
      body: GATHER_REFINEMENT_INPUTS_BODY
    }),
    ...sumRowFlags('count-invalid-rows', SUPERPIXEL_REFINEMENT_INVALID_ROWS_WORD),
    kernel('initialize-scores', {
      invocationCount: scoreCount,
      bindings: [
        readSeeds,
        binding('scores', scores, 'read_write'),
        binding('proposals', proposals, 'read_write')
      ],
      declarations: shapeWGSL,
      body: INITIALIZE_REFINEMENT_SCORES_BODY
    })
  ];
  for (let round = 0; round < maximumIterations; round++) {
    // Proposals retain the previous maxima. Every offer reads only the last committed snapshot.
    nodes.push(
      kernel(`offer-${round}`, {
        ...faceDispatch,
        invocationCount: cellCount,
        bindings: [
          readRegions,
          readWeights,
          readSeeds,
          readScores,
          binding('proposals', proposals, 'atomic')
        ],
        declarations: shapeWGSL + REFINEMENT_FACES_WGSL + PROPAGATE_REFINEMENT_WGSL,
        body: PROPAGATE_REFINEMENT_BODY
      }),
      kernel(`commit-${round}`, {
        ...scoreDispatch,
        invocationCount: scoreCount,
        bindings: [
          binding('proposals', proposals),
          binding('scores', scores, 'read_write'),
          atomicControl
        ],
        declarations: REFINEMENT_STATE_WGSL,
        body: COMMIT_REFINEMENT_BODY
      }),
      kernel(`advance-${round}`, {
        invocationCount: 1,
        bindings: [writeControl, gate.binding],
        declarations: REFINEMENT_STATE_WGSL,
        body: `if (dispatch[dispatchOffset] != 0u) {
    control[controlOffset + PROPAGATION_ROUNDS] += 1u;
    if (control[controlOffset + PROPAGATION_CHANGED] == 0u) {
      control[controlOffset + PROPAGATION_CONVERGED] = 1u;
      ${gate.disarmWGSL}
    }
    control[controlOffset + PROPAGATION_CHANGED] = 0u;
  }`
      })
    );
  }
  nodes.push(
    kernel('resolve-regions', {
      invocationCount: cellCount,
      bindings: [
        readRegions,
        readSeeds,
        readScores,
        binding('regionResults', regionResults, 'read_write'),
        writeRowFlags
      ],
      declarations: shapeWGSL,
      body: RESOLVE_REFINEMENT_REGIONS_BODY
    }),
    ...sumRowFlags('count-unresolved-regions', SUPERPIXEL_REFINEMENT_UNRESOLVED_REGIONS_WORD),
    kernel('publish-raster', {
      invocationCount: cellCount,
      bindings: [
        readRegions,
        binding('regionResults', regionResults),
        binding('classLabels', output.classLabels, 'read_write'),
        binding('classValidity', output.validity, 'read_write'),
        binding('classDiagnostics', output.diagnostics, 'read_write')
      ],
      declarations: shapeWGSL,
      body: PUBLISH_REFINEMENT_RASTER_BODY
    }),
    kernel('publish-status', {
      invocationCount: 1,
      bindings: [
        binding('control', control),
        binding('iterationCount', status.iterationCount, 'read_write'),
        binding('converged', status.converged, 'read_write'),
        binding('iterationLimitReached', status.iterationLimitReached, 'read_write'),
        binding('complete', status.complete, 'read_write'),
        binding('unresolvedCount', status.unresolvedCount, 'read_write'),
        binding('invalidCount', status.invalidCount, 'read_write')
      ],
      declarations: REFINEMENT_STATE_WGSL,
      body: `let usable = control[controlOffset + SOURCE_USABLE] != 0u;
  let stable = control[controlOffset + PROPAGATION_CONVERGED] != 0u;
  let unresolved = control[controlOffset + UNRESOLVED_REGIONS];
  let invalid = control[controlOffset + INVALID_ROWS];
  iterationCount[iterationCountOffset] = control[controlOffset + PROPAGATION_ROUNDS];
  converged[convergedOffset] = u32(usable && stable);
  iterationLimitReached[iterationLimitReachedOffset] = u32(usable && !stable);
  complete[completeOffset] = u32(
    control[controlOffset + SOURCE_COMPLETE] != 0u && stable && unresolved == 0u && invalid == 0u
  );
  unresolvedCount[unresolvedCountOffset] = unresolved;
  invalidCount[invalidCountOffset] = invalid;`
    })
  );
  return nodes;
}
