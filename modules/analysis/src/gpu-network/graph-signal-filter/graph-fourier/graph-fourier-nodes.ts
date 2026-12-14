// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUMatVec, GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import type {GPUGraphFourierProps} from './gpu-graph-fourier';
import {
  getGraphFourierPublishBodies,
  GRAPH_FOURIER_OFFSETS_BODY,
  GRAPH_FOURIER_PUBLISH_WGSL,
  GRAPH_FOURIER_SQUARES_BODY,
  GRAPH_FOURIER_VALIDATE_SIGNAL_BODY,
  GRAPH_FOURIER_VALIDATE_SIGNAL_WGSL,
  GRAPH_FOURIER_VERTEX_COUNT_WGSL
} from './graph-fourier-kernels';

const OPERATION = 'GPUGraphFourier';

export function getGraphFourierNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {signal, basis, output}: Readonly<Omit<GPUGraphFourierProps, 'id'>>,
  vertexCount: number,
  modeCount: number
): GPUCommandNode<Parameters>[] {
  const {coefficients, basisNormSquared, validity, status} = output;
  const certificate = basis.status?.complete;
  const certificateBinding = certificate
    ? [getWGSLKernelBinding('basisComplete', certificate)]
    : [];
  const publish = getGraphFourierPublishBodies(Boolean(certificate));
  const elementCount = basis.vectors.length;
  const modeOffsets = createTransientView(graph, `${id}-mode-offsets`, 'uint32', modeCount + 1);
  const invalidVertices = createTransientView(
    graph,
    `${id}-invalid-vertices`,
    'uint32',
    vertexCount
  );
  const squares = createTransientView(graph, `${id}-squares`, 'float32', elementCount);
  const rawCoefficients = createTransientView(
    graph,
    `${id}-raw-coefficients`,
    'float32',
    modeCount
  );
  const squareSums = createTransientView(graph, `${id}-square-sums`, 'float32', modeCount);
  // Keep the scalars transient until status publication. Caller status and validity may share
  // a physical buffer at distinct aligned offsets.
  const invalidVertexCount = createTransientView(graph, `${id}-invalid-vertex-count`, 'uint32', 1);
  const allModesValid = createTransientView(graph, `${id}-all-modes-valid`, 'uint32', 1);
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-write-mode-offsets`,
      operation: OPERATION,
      invocationCount: modeCount + 1,
      bindings: [getWGSLKernelBinding('modeOffsets', modeOffsets, 'read_write')],
      declarations: GRAPH_FOURIER_VERTEX_COUNT_WGSL,
      constants: {VERTEX_COUNT: vertexCount},
      body: GRAPH_FOURIER_OFFSETS_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-validate-signal`,
      operation: OPERATION,
      invocationCount: vertexCount,
      bindings: [
        getWGSLKernelBinding('signal', signal),
        getWGSLKernelBinding('invalidVertices', invalidVertices, 'read_write')
      ],
      declarations: GRAPH_FOURIER_VALIDATE_SIGNAL_WGSL,
      body: GRAPH_FOURIER_VALIDATE_SIGNAL_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-write-squares`,
      operation: OPERATION,
      invocationCount: elementCount,
      bindings: [
        getWGSLKernelBinding('basisVectors', basis.vectors),
        getWGSLKernelBinding('squares', squares, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: GRAPH_FOURIER_SQUARES_BODY
    }),
    ...new GPUMatVec({
      id: `${id}-project`,
      matrix: basis.vectors,
      vector: signal,
      output: rawCoefficients,
      rows: modeCount,
      columns: vertexCount
    }).getCommandNodes(graph),
    ...new GPUSegmentedReduction({
      id: `${id}-reduce-squares`,
      operation: 'sum',
      input: squares,
      segmentOffsets: modeOffsets,
      output: squareSums
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-count-invalid-vertices`,
      operation: 'sum',
      input: invalidVertices,
      output: invalidVertexCount
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-modes`,
      operation: OPERATION,
      invocationCount: modeCount,
      bindings: [
        getWGSLKernelBinding('rawCoefficients', rawCoefficients),
        getWGSLKernelBinding('squareSums', squareSums),
        getWGSLKernelBinding('invalidVertexCount', invalidVertexCount),
        ...certificateBinding,
        getWGSLKernelBinding('coefficients', coefficients, 'read_write'),
        getWGSLKernelBinding('basisNormSquared', basisNormSquared, 'read_write'),
        getWGSLKernelBinding('validity', validity, 'read_write')
      ],
      declarations: GRAPH_FOURIER_PUBLISH_WGSL,
      body: publish.modes
    }),
    ...new GPUReduction({
      id: `${id}-certify-modes`,
      operation: 'min',
      input: validity,
      output: allModesValid
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('allModesValid', allModesValid),
        getWGSLKernelBinding('invalidVertexCount', invalidVertexCount),
        ...certificateBinding,
        getWGSLKernelBinding('completeStatus', status.complete, 'read_write'),
        getWGSLKernelBinding('incompleteStatus', status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write')
      ],
      body: publish.status
    })
  ];
}
