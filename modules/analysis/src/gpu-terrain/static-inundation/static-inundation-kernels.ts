// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURasterConnectedComponents} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_QUIET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {StaticInundationElevation} from './static-inundation-elevation';
import type {GPUTerrainStaticInundationProps} from './static-inundation-ports';

const OPERATION = 'GPUTerrainStaticInundation';
export const STATIC_INUNDATION_CLASSIFICATION_WORDS = 2;

type ConnectedStage = Extract<GPUTerrainStaticInundationProps, {mode: 'connected-stage'}> & {
  id: string;
  maximumIterations: number;
};
type HANDStage = Extract<GPUTerrainStaticInundationProps, {mode: 'hand'}> & {id: string};

function getStageDeclarations(mode: GPUTerrainStaticInundationProps['mode']): string {
  return /* wgsl */ `
${GET_QUIET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
fn isUsableStage(stage: f32) -> bool {
  return isFiniteValue(stage)${mode === 'hand' ? ' && stage >= 0.0' : ''};
}

${CLASSIFICATION_WGSL}`;
}

const CLASSIFICATION_FLAGS_WGSL = /* wgsl */ `
const CLASSIFICATION_WORDS = ${STATIC_INUNDATION_CLASSIFICATION_WORDS}u;
const KNOWN = 1u;
const BELOW_STAGE = 2u;
const DEPTH_OVERFLOW = 4u;`;

const CLASSIFICATION_WGSL = /* wgsl */ `
${CLASSIFICATION_FLAGS_WGSL}
const MAXIMUM_DEPTH: f32 = 3.402823466e38;
struct StageCell {
  depth: f32,
  flags: u32,
}

fn classifyStageCell(stage: f32, referenceHeight: f32, observed: bool, blocked: bool) -> StageCell {
  if (!isUsableStage(stage) || !observed || !isFiniteValue(referenceHeight)) {
    return StageCell(0.0, 0u);
  }
  if (blocked || referenceHeight >= stage) { return StageCell(0.0, KNOWN); }

  // A positive difference can exceed MAXIMUM_DEPTH only across zero. If the larger
  // magnitude exceeds half the limit, MAXIMUM_DEPTH - larger is exact (Sterbenz).
  if (stage > 0.0 && referenceHeight < 0.0) {
    let larger = max(stage, -referenceHeight);
    let smaller = min(stage, -referenceHeight);
    if (larger > MAXIMUM_DEPTH * 0.5) {
      let remaining = bitcast<u32>(MAXIMUM_DEPTH - larger) & 0x7fffffffu;
      if (bitcast<u32>(smaller) > remaining) {
        return StageCell(0.0, KNOWN | BELOW_STAGE | DEPTH_OVERFLOW);
      }
    }
  }
  return StageCell(stage - referenceHeight, KNOWN | BELOW_STAGE);
}`;

function createStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, mode, parameters, output}: ConnectedStage | HANDStage,
  elevationComplete: GraphDataView<'uint32'> | undefined
) {
  const {converged, complete, iterationLimitReached} = output.status;
  const connected = mode === 'connected-stage';
  return createWGSLKernelNode(graph, {
    id: `${id}-status`,
    operation: OPERATION,
    variant: `${mode}-status`,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('stageParameters', parameters),
      getWGSLKernelBinding('converged', converged),
      getWGSLKernelBinding('complete', complete, 'read_write'),
      ...(elevationComplete ? [getWGSLKernelBinding('elevationComplete', elevationComplete)] : []),
      ...(connected
        ? [getWGSLKernelBinding('iterationLimitReached', iterationLimitReached, 'read_write')]
        : [])
    ],
    declarations: getStageDeclarations(mode),
    body: /* wgsl */ `
  let finished = converged[convergedOffset] != 0u;
  let elevationUsable = ${elevationComplete ? 'elevationComplete[elevationCompleteOffset] != 0u' : 'true'};
  complete[completeOffset] = select(0u, 1u,
    finished && elevationUsable && isUsableStage(stageParameters[stageParametersOffset]));
  ${connected ? 'iterationLimitReached[iterationLimitReachedOffset] = select(1u, 0u, finished);' : ''}`
  });
}

function getPublicationBindings({output}: ConnectedStage | HANDStage) {
  return [
    getWGSLKernelBinding('wetExtent', output.wetExtent, 'read_write'),
    getWGSLKernelBinding('inundationDepth', output.depth, 'read_write'),
    getWGSLKernelBinding('cellValidity', output.validity, 'read_write'),
    getWGSLKernelBinding('complete', output.status.complete, 'atomic')
  ];
}

// Only wet cells need representable depth. Classification evidence survives depth overflow.
const PUBLISH_INUNDATION_WGSL = /* wgsl */ `
  let depthOverflow = wet && (flags & DEPTH_OVERFLOW) != 0u;
  let usable = known && !depthOverflow;
  if (depthOverflow) { atomicStore(&complete[completeOffset], 0u); }
  wetExtent[wetExtentOffset + index] = select(0u, 1u, wet);
  inundationDepth[inundationDepthOffset + index] = select(
    getQuietNaN(), select(0.0, potentialDepth, wet), usable
  );
  cellValidity[cellValidityOffset + index] = select(0u, 1u, usable);`;

/** Thresholds, labels, marks seeded roots and publishes in distinct dispatches. @internal */
export function getConnectedStageNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ConnectedStage,
  elevation: StaticInundationElevation
) {
  const {id, grid, barrierMask, sourceMask, parameters, output} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const scratch = `${id}-internal`;
  const classification = createTransientView(
    graph,
    `${scratch}-classification`,
    'uint32',
    STATIC_INUNDATION_CLASSIFICATION_WORDS * cellCount
  );
  const foreground = createTransientView(graph, `${scratch}-foreground`, 'uint32', cellCount);
  const labels = createTransientView(graph, `${scratch}-labels`, 'uint32', cellCount);
  const labelValidity = createTransientView(
    graph,
    `${scratch}-label-validity`,
    'uint32',
    cellCount
  );
  const sourceRoots = createTransientView(graph, `${scratch}-source-roots`, 'uint32', cellCount);
  const threshold = createWGSLKernelNode(graph, {
    id: `${id}-threshold`,
    operation: OPERATION,
    variant: 'connected-stage-threshold',
    invocationCount: cellCount,
    bindings: [
      getWGSLKernelBinding('stageParameters', parameters),
      getWGSLKernelBinding('elevation', elevation.band.storage.values),
      getWGSLKernelBinding('elevationValidity', elevation.band.validity),
      ...(barrierMask ? [getWGSLKernelBinding('barrierMask', barrierMask)] : []),
      getWGSLKernelBinding('classification', classification, 'read_write'),
      getWGSLKernelBinding('foreground', foreground, 'read_write')
    ],
    declarations: getStageDeclarations(props.mode),
    body: /* wgsl */ `
  let cell = classifyStageCell(stageParameters[stageParametersOffset],
    elevation[elevationOffset + index], elevationValidity[elevationValidityOffset + index] != 0u,
    ${barrierMask ? 'barrierMask[barrierMaskOffset + index] != 0u' : 'false'});
  let base = classificationOffset + CLASSIFICATION_WORDS * index;
  classification[base] = bitcast<u32>(cell.depth);
  classification[base + 1u] = cell.flags;
  foreground[foregroundOffset + index] = select(0u, 1u, (cell.flags & BELOW_STAGE) != 0u);`
  });
  const componentLabeler = new GPURasterConnectedComponents({
    id: `${scratch}-components`,
    width,
    height,
    input: {id: 'foreground', format: 'uint32', storage: {kind: 'buffer', values: foreground}},
    output: labels,
    outputValidity: labelValidity,
    converged: output.status.converged,
    iterationCount: output.status.iterationCount,
    connectivity: props.connectivity,
    maximumIterations: props.maximumIterations
  });
  const components = captureGraphCommandNodes(graph, () => componentLabeler.addToGraph(graph));
  const clearRoots = createFillNode(graph, {
    id: `${id}-clear-source-roots`,
    operation: OPERATION,
    view: sourceRoots,
    type: 'u32',
    value: '0u'
  });
  const markRoots = createWGSLKernelNode(graph, {
    id: `${id}-mark-source-roots`,
    operation: OPERATION,
    variant: 'mark-source-roots',
    invocationCount: cellCount,
    bindings: [
      getWGSLKernelBinding('sourceMask', sourceMask),
      getWGSLKernelBinding('labels', labels),
      getWGSLKernelBinding('sourceRoots', sourceRoots, 'atomic')
    ],
    // A cleared label records only that cell's seed. A live root always sits on a foreground row.
    body: /* wgsl */ `
  if (sourceMask[sourceMaskOffset + index] == 0u) { return; }
  let label = labels[labelsOffset + index];
  let root = select(index, max(label, 1u) - 1u, label != 0u);
  atomicStore(&sourceRoots[sourceRootsOffset + root], 1u);`
  });
  const publish = createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation: OPERATION,
    variant: 'connected-stage-publish',
    invocationCount: cellCount,
    bindings: [
      getWGSLKernelBinding('classification', classification),
      getWGSLKernelBinding('labels', labels),
      getWGSLKernelBinding('sourceRoots', sourceRoots),
      getWGSLKernelBinding('converged', output.status.converged),
      ...getPublicationBindings(props)
    ],
    declarations: `${GET_QUIET_NAN_WGSL}\n${CLASSIFICATION_FLAGS_WGSL}`,
    body: /* wgsl */ `
  let base = classificationOffset + CLASSIFICATION_WORDS * index;
  let potentialDepth = bitcast<f32>(classification[base]);
  let flags = classification[base + 1u];
  let label = labels[labelsOffset + index];
  let finished = converged[convergedOffset] != 0u;
  let root = select(index, max(label, 1u) - 1u, finished && label != 0u);
  let eligible = (flags & BELOW_STAGE) != 0u;
  let wet = eligible && sourceRoots[sourceRootsOffset + root] != 0u && (!finished || label != 0u);
  let known = (flags & KNOWN) != 0u && (!eligible || finished || wet);
  ${PUBLISH_INUNDATION_WGSL}`
  });
  return [
    threshold,
    ...components,
    clearRoots,
    markRoots,
    createStatusNode(graph, props, elevation.complete),
    publish
  ];
}

/** Classifies the published HAND field directly, preserving missing and unresolved cells. @internal */
export function getHANDStageNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: HANDStage,
  heightAboveDrainage: GraphDataView<'float32'>,
  elevationComplete: GraphDataView<'uint32'> | undefined
) {
  const {id, grid, parameters, barrierMask} = props;
  return [
    createStatusNode(graph, props, elevationComplete),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      variant: 'hand-publish',
      invocationCount: grid.width * grid.height,
      bindings: [
        getWGSLKernelBinding('stageParameters', parameters),
        getWGSLKernelBinding('heightAboveDrainage', heightAboveDrainage),
        ...(barrierMask ? [getWGSLKernelBinding('barrierMask', barrierMask)] : []),
        ...getPublicationBindings(props)
      ],
      declarations: getStageDeclarations(props.mode),
      body: /* wgsl */ `
  let cell = classifyStageCell(stageParameters[stageParametersOffset],
    heightAboveDrainage[heightAboveDrainageOffset + index], true,
    ${barrierMask ? 'barrierMask[barrierMaskOffset + index] != 0u' : 'false'});
  let potentialDepth = cell.depth;
  let flags = cell.flags;
  let known = (flags & KNOWN) != 0u;
  let wet = (flags & BELOW_STAGE) != 0u;
  ${PUBLISH_INUNDATION_WGSL}`
    })
  ];
}
