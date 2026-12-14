// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {ROUNDED_DIFFERENCE_WGSL} from '../kernels/rounded-difference-wgsl';
import {validateGPUStorageBindingByteLength} from '../kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../kernels/wgsl-kernel-nodes';
import {
  ENSEMBLE_KALMAN_DIAGNOSTIC_WORD_COUNT,
  getEnsembleBackgroundWGSL,
  getEnsembleKalmanDeclarations,
  getEnsembleOutputWGSL,
  getEnsembleProjectionBody,
  INFLATE_ENSEMBLE_BACKGROUND_WGSL,
  PUBLISH_ENSEMBLE_STATUS_WGSL
} from './ensemble-kalman-kernels';
import {getLocalEnsembleTransformWGSL} from './ensemble-kalman-local-wgsl';
import {
  ENSEMBLE_KALMAN_STATUS_FIELDS,
  ENSEMBLE_KALMAN_TILE_CELL_COUNT
} from './ensemble-kalman-parameters';
import {
  APPLY_STOCHASTIC_ENSEMBLE_WGSL,
  getStochasticWeightsWGSL
} from './ensemble-kalman-stochastic-wgsl';
import type {GPUEnsembleKalmanFilter} from './gpu-ensemble-kalman-filter';

const DENSE_WORKGROUP_SIZE = 2;

/** @internal Declare projection, assimilation and publication without a host readback. */
export function getEnsembleKalmanNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUEnsembleKalmanFilter
): GPUCommandNode<Parameters>[] {
  const {props, id, cellCount, maximumIterations} = contributor;
  const {memberCount, observations, output, perturbations} = props;
  const observationCount = observations.cellRows.length;
  const isLocal = props.method === 'letkf';
  const projectedLength = observationCount * (memberCount + 1);
  const memberSquare = memberCount ** 2;
  const weightsLength = memberSquare + 1;
  const workspaceLength = isLocal
    ? Math.min(cellCount, ENSEMBLE_KALMAN_TILE_CELL_COUNT) * (memberSquare + projectedLength)
    : 2 * memberSquare;
  const operation = 'GPUEnsembleKalmanFilter';
  const validateScratch = (name: string, words: number) =>
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      words * Float32Array.BYTES_PER_ELEMENT,
      'reduce memberCount or observations.cellRows.length'
    );
  validateScratch('diagnostic state', ENSEMBLE_KALMAN_DIAGNOSTIC_WORD_COUNT);
  if (observationCount > 0) {
    validateScratch('observation projection', projectedLength);
    validateScratch('ensemble solve workspace', workspaceLength);
    if (!isLocal) validateScratch('ensemble weights', weightsLength);
  }

  const createNode = (
    suffix: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => createWGSLKernelNode(graph, {id: `${id}-${suffix}`, operation, variant: suffix, ...options});
  const diagnostics = createTransientView(
    graph,
    `${id}-diagnostics`,
    'uint32',
    ENSEMBLE_KALMAN_DIAGNOSTIC_WORD_COUNT
  );
  const diagnosticBinding = getWGSLKernelBinding('diagnostics', diagnostics, 'atomic');
  const backgroundBinding = getWGSLKernelBinding('background', props.background);
  const parameterBinding = getWGSLKernelBinding('parameters', props.parameters);
  const constants = getEnsembleKalmanDeclarations(memberCount, cellCount, observationCount);
  const background = constants + getEnsembleBackgroundWGSL(memberCount, isLocal);
  const outputBindings = [
    backgroundBinding,
    parameterBinding,
    getWGSLKernelBinding('analysisValues', output.values, 'read_write'),
    getWGSLKernelBinding('validity', output.validity, 'read_write'),
    diagnosticBinding
  ];
  const outputDeclarations = background + getEnsembleOutputWGSL(memberCount);
  const nodes = [
    createFillNode(graph, {
      id: `${id}-reset`,
      operation,
      view: diagnostics,
      type: 'u32',
      value: '0u'
    })
  ];

  if (observationCount === 0) {
    nodes.push(
      createNode('inflate-background', {
        bindings: outputBindings,
        invocationCount: cellCount,
        declarations: outputDeclarations,
        body: INFLATE_ENSEMBLE_BACKGROUND_WGSL
      })
    );
  } else {
    const projection = createTransientView(graph, `${id}-projection`, 'float32', projectedLength);
    const cellBinding = getWGSLKernelBinding('observationCells', observations.cellRows);
    const projectionInput = getWGSLKernelBinding('projection', projection);
    const perturbationBindings = isLocal
      ? []
      : [getWGSLKernelBinding('perturbations', perturbations!)];
    const workspace = createTransientView(graph, `${id}-workspace`, 'float32', workspaceLength);
    const workspaceBinding = getWGSLKernelBinding('workspace', workspace, 'read_write');
    nodes.push(
      createNode('project-observations', {
        bindings: [
          backgroundBinding,
          parameterBinding,
          cellBinding,
          getWGSLKernelBinding('observationValues', observations.values),
          ...(observations.mask
            ? [getWGSLKernelBinding('observationMask', observations.mask)]
            : []),
          ...perturbationBindings,
          getWGSLKernelBinding('projection', projection, 'read_write'),
          diagnosticBinding
        ],
        invocationCount: observationCount,
        declarations: background + ROUNDED_DIFFERENCE_WGSL,
        body: getEnsembleProjectionBody(Boolean(observations.mask), !isLocal)
      })
    );

    if (isLocal) {
      const local = getLocalEnsembleTransformWGSL(props.width, maximumIterations);
      const bindings = [...outputBindings, cellBinding, projectionInput, workspaceBinding];
      // Hazards on the single workspace binding order tile reuse. Each invocation writes only
      // its own local lane in the workspace and a disjoint cell in the final result.
      for (let firstCell = 0; firstCell < cellCount; firstCell += ENSEMBLE_KALMAN_TILE_CELL_COUNT) {
        nodes.push(
          createNode(`local-transform-${firstCell}`, {
            bindings,
            invocationCount: Math.min(ENSEMBLE_KALMAN_TILE_CELL_COUNT, cellCount - firstCell),
            workgroupSize: DENSE_WORKGROUP_SIZE,
            declarations: outputDeclarations + local.declarations,
            constants: {FIRST_CELL: firstCell},
            body: local.body
          })
        );
      }
    } else {
      const weights = createTransientView(graph, `${id}-weights`, 'float32', weightsLength);
      const stochastic = getStochasticWeightsWGSL(memberCount);
      nodes.push(
        createNode('stochastic-weights', {
          bindings: [
            projectionInput,
            ...perturbationBindings,
            getWGSLKernelBinding('weights', weights, 'read_write'),
            workspaceBinding
          ],
          invocationCount: 1,
          workgroupSize: DENSE_WORKGROUP_SIZE,
          declarations: constants + stochastic.declarations,
          body: stochastic.body
        })
      );
      nodes.push(
        createNode('apply-stochastic-weights', {
          bindings: [...outputBindings, getWGSLKernelBinding('weights', weights)],
          invocationCount: cellCount,
          declarations: outputDeclarations,
          body: APPLY_STOCHASTIC_ENSEMBLE_WGSL
        })
      );
    }
  }

  nodes.push(
    createNode('publish-status', {
      bindings: [
        diagnosticBinding,
        ...ENSEMBLE_KALMAN_STATUS_FIELDS.map(field =>
          getWGSLKernelBinding(field, output.status[field], 'read_write')
        )
      ],
      invocationCount: 1,
      declarations: constants,
      body: PUBLISH_ENSEMBLE_STATUS_WGSL
    })
  );
  return nodes;
}
