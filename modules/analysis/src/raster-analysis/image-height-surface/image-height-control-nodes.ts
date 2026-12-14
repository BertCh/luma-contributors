// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getHeightControlHypothesisWGSL,
  getHeightControlHypothesisCount,
  getHeightControlSeedWGSL,
  HEIGHT_CONTROL_HYPOTHESIS_BODY,
  HEIGHT_CONTROL_REFINE_BODY,
  HEIGHT_CONTROL_REFINE_WGSL,
  HEIGHT_CONTROL_SEED_BODY
} from './image-height-control-fit-wgsl';
import {
  HEIGHT_CONTROL_PARAMETER_CHECK_WGSL,
  HEIGHT_CONTROL_CANDIDATES_PER_TILE,
  HEIGHT_CONTROL_PIXEL_WORD_COUNT,
  HEIGHT_CONTROL_TILE_WORD_COUNT,
  type GPUImageHeightSurfaceGroundControlProps
} from './image-height-control-parameters';
import {
  getHeightControlSelectBody,
  getHeightControlTileWGSL,
  getHeightControlTraversalWGSL,
  HEIGHT_CONTROL_BACKUP_SCORE_BODY,
  HEIGHT_CONTROL_ELIGIBILITY_BODY,
  HEIGHT_CONTROL_ELIGIBILITY_WGSL,
  HEIGHT_CONTROL_GATHER_BODY,
  HEIGHT_CONTROL_TILE_LAYOUT_WGSL,
  HEIGHT_CONTROL_TRAVERSAL_BODY
} from './image-height-control-visibility-wgsl';
import {
  getHeightSurfacePreparationBody,
  HEIGHT_SURFACE_CALIBRATION_WORD_COUNT
} from './image-height-surface-kernels';

const OPERATION = 'GPUImageHeightSurface';
// Published GPUReduction uses 256 threads per workgroup.
const REDUCTION_WORKGROUP_SIZE = 256;

type GroundControlPlan = Required<GPUImageHeightSurfaceGroundControlProps>;

export function estimateHeightControlNodeCount(
  controls: GroundControlPlan,
  pixelCount: number
): number {
  const tileCount = controls.tileColumns * controls.tileRows;
  // Published packed GPUReduction uses one node per level and one final output copy.
  const reductionNodes = (length: number): number => {
    let levels = 0;
    do {
      length = Math.ceil(length / REDUCTION_WORKGROUP_SIZE);
      levels++;
    } while (length > 1);
    return levels + 1;
  };
  // Includes preparation, both selection ranks, scoring, seed fit and refit.
  const discoveryNodes = 11;
  return (
    discoveryNodes +
    reductionNodes(pixelCount) +
    reductionNodes(getHeightControlHypothesisCount(tileCount))
  );
}

export function preflightHeightControlScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  controls: GroundControlPlan,
  pixelCount: number
): Record<string, number> {
  const {limits} = graph.device;
  validateRequirement(
    id,
    limits.maxComputeInvocationsPerWorkgroup >= REDUCTION_WORKGROUP_SIZE &&
      limits.maxComputeWorkgroupSizeX >= REDUCTION_WORKGROUP_SIZE,
    'groundControls reductions require support for a 256-thread workgroup'
  );
  const tileCount = controls.tileColumns * controls.tileRows;
  const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
  return {
    'ground control pixel records': pixelCount * HEIGHT_CONTROL_PIXEL_WORD_COUNT * wordBytes,
    'ground control unresolved rays': pixelCount * wordBytes,
    'ground control tile selection': tileCount * HEIGHT_CONTROL_CANDIDATES_PER_TILE * 2 * wordBytes,
    'ground control tile records':
      tileCount * HEIGHT_CONTROL_CANDIDATES_PER_TILE * HEIGHT_CONTROL_TILE_WORD_COUNT * wordBytes,
    'ground control hypotheses': getHeightControlHypothesisCount(tileCount) * wordBytes,
    'ground control seed fit': HEIGHT_SURFACE_CALIBRATION_WORD_COUNT * wordBytes
  };
}

/** Builds discovery against the same calibrated plane views consumed by the height scatter. */
export function createHeightControlNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    controls,
    width,
    height,
    pixelCount,
    projection,
    parameters,
    inputComplete,
    state,
    depth,
    depthValidity,
    terrain,
    terrainValidity
  }: {
    id: string;
    controls: GroundControlPlan;
    width: number;
    height: number;
    pixelCount: number;
    projection: string;
    parameters: GraphDataView<'float32'>;
    inputComplete?: GraphDataView<'uint32'>;
    state: GraphDataView<'float32'>;
    depth: GraphDataView<'float32'>;
    depthValidity: GraphDataView<'uint32'>;
    terrain: GraphDataView<'float32'>;
    terrainValidity: GraphDataView<'uint32'>;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {tileColumns, tileRows, maximumSteps, output} = controls;
  const tileCount = tileColumns * tileRows;
  const candidateCount = tileCount * HEIGHT_CONTROL_CANDIDATES_PER_TILE;
  const hypothesisCount = getHeightControlHypothesisCount(tileCount);
  const pixelControls = createTransientView(graph, `${id}-pixel-records`, 'uint32x3', pixelCount);
  const unresolvedRays = createTransientView(graph, `${id}-unresolved-rays`, 'uint32', pixelCount);
  const tileSelection = createTransientView(
    graph,
    `${id}-tile-selection`,
    'uint32',
    candidateCount * 2
  );
  const tileControls = createTransientView(graph, `${id}-tile-records`, 'uint32x4', candidateCount);
  const seedFit = createTransientView(
    graph,
    `${id}-seed-fit`,
    'float32',
    HEIGHT_SURFACE_CALIBRATION_WORD_COUNT
  );
  const winningKeys = createTransientView(
    graph,
    `${id}-hypothesis-keys`,
    'uint32',
    hypothesisCount
  );
  const bestHypothesis = createTransientView(graph, `${id}-best-hypothesis`, 'uint32', 1);
  const tileWGSL = getHeightControlTileWGSL(width, height, tileColumns, tileRows);
  const hypothesisWGSL = getHeightControlHypothesisWGSL(tileCount);
  const controlParameterBinding = getWGSLKernelBinding('controlParameters', controls.parameters);
  const parameterBinding = getWGSLKernelBinding('parameters', parameters);
  const depthBinding = getWGSLKernelBinding('depth', depth);
  const pixelControlsRead = getWGSLKernelBinding('pixelControls', pixelControls);
  const pixelControlsWrite = getWGSLKernelBinding('pixelControls', pixelControls, 'read_write');
  const tileSelectionAtomic = getWGSLKernelBinding('tileSelection', tileSelection, 'atomic');
  const tileControlsRead = getWGSLKernelBinding('tileControls', tileControls);
  const stateWrite = getWGSLKernelBinding('state', state, 'read_write');
  const seedFitRead = getWGSLKernelBinding('seedFit', seedFit);

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      // contract-allow: single-invocation GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH = 16.
      invocationCount: 1,
      bindings: [
        parameterBinding,
        stateWrite,
        controlParameterBinding,
        ...(inputComplete ? [getWGSLKernelBinding('inputComplete', inputComplete)] : [])
      ],
      declarations: projection,
      body:
        getHeightSurfacePreparationBody(inputComplete !== undefined) +
        HEIGHT_CONTROL_PARAMETER_CHECK_WGSL +
        'state[stateOffset] = 1.0;'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-eligibility`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('state', state),
        controlParameterBinding,
        depthBinding,
        getWGSLKernelBinding('depthValidity', depthValidity),
        getWGSLKernelBinding('mask', controls.mask),
        getWGSLKernelBinding('confidence', controls.confidence),
        pixelControlsWrite
      ],
      declarations: HEIGHT_CONTROL_ELIGIBILITY_WGSL,
      body: HEIGHT_CONTROL_ELIGIBILITY_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-clear-tiles`,
      operation: OPERATION,
      invocationCount: tileCount,
      bindings: [getWGSLKernelBinding('tileSelection', tileSelection, 'read_write')],
      declarations: tileWGSL,
      body: /* wgsl */ `
for (var candidateRank = 0u; candidateRank < CANDIDATES_PER_TILE; candidateRank++) {
  let rankBase = 2u * TILE_COUNT * candidateRank;
  tileSelection[tileSelectionOffset + rankBase + index] = 0u;
  tileSelection[tileSelectionOffset + rankBase + TILE_COUNT + index] = MISSING_CONTROL_INDEX;
}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-trace`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        parameterBinding,
        getWGSLKernelBinding('terrain', terrain),
        getWGSLKernelBinding('terrainValidity', terrainValidity),
        pixelControlsWrite,
        tileSelectionAtomic,
        getWGSLKernelBinding('unresolvedRays', unresolvedRays, 'read_write')
      ],
      declarations: projection + tileWGSL + getHeightControlTraversalWGSL(maximumSteps),
      body: HEIGHT_CONTROL_TRAVERSAL_BODY
    }),
    ...new GPUReduction({
      id: `${id}-sum-unresolved`,
      input: unresolvedRays,
      output: output.status.unresolvedCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-select`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [pixelControlsRead, tileSelectionAtomic],
      declarations: tileWGSL,
      body: getHeightControlSelectBody(0)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-backup-score`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [pixelControlsRead, tileSelectionAtomic],
      declarations: tileWGSL,
      body: HEIGHT_CONTROL_BACKUP_SCORE_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-backup-select`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [pixelControlsRead, tileSelectionAtomic],
      declarations: tileWGSL,
      body: getHeightControlSelectBody(1)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-gather`,
      operation: OPERATION,
      invocationCount: candidateCount,
      bindings: [
        getWGSLKernelBinding('tileSelection', tileSelection),
        pixelControlsRead,
        depthBinding,
        getWGSLKernelBinding('tileControls', tileControls, 'read_write')
      ],
      declarations: tileWGSL + HEIGHT_CONTROL_TILE_LAYOUT_WGSL,
      body: HEIGHT_CONTROL_GATHER_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-fit-primary`,
      operation: OPERATION,
      // contract-allow: single-invocation fit over at most 32 terrain tiles.
      invocationCount: 1,
      bindings: [tileControlsRead, getWGSLKernelBinding('state', seedFit, 'read_write')],
      declarations: getHeightControlSeedWGSL(tileCount),
      body: HEIGHT_CONTROL_SEED_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-score`,
      operation: OPERATION,
      invocationCount: hypothesisCount,
      bindings: [
        tileControlsRead,
        seedFitRead,
        controlParameterBinding,
        getWGSLKernelBinding('winningKeys', winningKeys, 'read_write')
      ],
      declarations: hypothesisWGSL,
      body: HEIGHT_CONTROL_HYPOTHESIS_BODY
    }),
    ...new GPUReduction({
      id: `${id}-max-hypothesis`,
      input: winningKeys,
      output: bestHypothesis,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-refit`,
      operation: OPERATION,
      // contract-allow: single-invocation robust refits over at most 32 terrain tiles.
      invocationCount: 1,
      bindings: [
        tileControlsRead,
        seedFitRead,
        controlParameterBinding,
        stateWrite,
        getWGSLKernelBinding('bestHypothesis', bestHypothesis),
        getWGSLKernelBinding('anchors', output.anchors, 'read_write')
      ],
      declarations: hypothesisWGSL + HEIGHT_CONTROL_REFINE_WGSL,
      body: HEIGHT_CONTROL_REFINE_BODY
    })
  ];
}
