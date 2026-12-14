// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {addGPUGraphAlgorithmsConnectedComponents} from '@luma.gl/graph/gpu-graph-algorithms';
import {
  captureGraphCommandNodes,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUMeshDifferentialOperatorsOutput} from './gpu-mesh-differential-operators';

const COMPONENT_PASSES = ['reset', 'hook', 'jump'] as const;
const COMPONENT_WORKGROUP_SIZE = 256;
/** Fixed budget for weak topology labeling. The last round supplies a fixed-point check. */
const MESH_COMPONENT_MAXIMUM_ITERATIONS = 32;

type MeshComponentLabelingProps = {
  id: string;
  operation: string;
  laplacian: Pick<GPUMeshDifferentialOperatorsOutput['laplacian'], 'rowOffsets' | 'columnIndices'>;
  fixedPoint: {resourceSuffix: string; bindingName: string};
  eligibility: {
    binding: WGSLKernelBinding;
    declarations?: string;
    disableWhen: string;
  };
  accountWorkload?: boolean;
};

/** Label the structural mesh CSR, including edges whose cotangent coefficient is zero. @internal */
export function addMeshComponentLabeling<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  props: MeshComponentLabelingProps
) {
  const {id, operation, laplacian, fixedPoint: convergence, eligibility, accountWorkload} = props;
  const vertexCount = laplacian.rowOffsets.length - 1;
  const labels = createTransientView(graph, `${id}-labels`, 'uint32', vertexCount);
  const fixedPoint = createTransientView(graph, `${id}-${convergence.resourceSuffix}`, 'uint32', 1);
  const fixedPointBinding = getWGSLKernelBinding(convergence.bindingName, fixedPoint);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-component-dispatch`,
    operation,
    shapes: [
      [1, COMPONENT_WORKGROUP_SIZE],
      [vertexCount, COMPONENT_WORKGROUP_SIZE]
    ]
  });
  const componentId = `${id}-components`;
  const [initialize, ...rounds] = captureGraphCommandNodes(graph, () =>
    addGPUGraphAlgorithmsConnectedComponents(graph, {
      id: componentId,
      offsets: laplacian.rowOffsets,
      neighbors: laplacian.columnIndices,
      output: labels,
      converged: fixedPoint,
      iterations: MESH_COMPONENT_MAXIMUM_ITERATIONS
    })
  );
  // The published graph-view primitive declares a reset, hook and pointer jump per round.
  // Check that integration shape before attaching our indirect dispatches.
  validateRequirement(
    id,
    initialize?.type === 'compute' &&
      initialize.id === `${componentId}-initialize` &&
      !initialize.condition &&
      rounds.length === MESH_COMPONENT_MAXIMUM_ITERATIONS * COMPONENT_PASSES.length,
    'component labeling must supply one initializer and three passes per round'
  );
  // Match the armed dispatch geometry, including padding on a bounded multidimensional launch.
  const layout = accountWorkload
    ? preflightWGSLKernelNode(graph, {
        id: componentId,
        operation,
        bindings: [],
        invocationCount: vertexCount,
        workgroupSize: COMPONENT_WORKGROUP_SIZE
      }).layout
    : undefined;
  const vertexWorkgroupCount = layout ? layout.x * layout.y * layout.z : 0;
  const vertexWorkload = {
    operation,
    commandCount: 1,
    maximumWorkgroupCount: vertexWorkgroupCount,
    maximumInvocationCount: vertexWorkgroupCount * COMPONENT_WORKGROUP_SIZE
  };
  const resetWorkload = {
    ...vertexWorkload,
    maximumWorkgroupCount: 1,
    maximumInvocationCount: COMPONENT_WORKGROUP_SIZE
  };
  nodes.push(
    accountWorkload
      ? {...initialize, workload: {...vertexWorkload, variant: 'weak-components-initialize'}}
      : initialize,
    createWGSLKernelNode(graph, {
      id: `${id}-arm-components`,
      operation,
      invocationCount: 1,
      bindings: [eligibility.binding, gate.binding],
      declarations: eligibility.declarations,
      body: `
  ${gate.armWGSL}
  if (${eligibility.disableWhen}) { ${gate.disarmWGSL} }`
    })
  );
  for (let iteration = 0; iteration < MESH_COMPONENT_MAXIMUM_ITERATIONS; iteration++) {
    for (const [passIndex, passName] of COMPONENT_PASSES.entries()) {
      const node = rounds[iteration * COMPONENT_PASSES.length + passIndex];
      validateRequirement(
        id,
        node?.type === 'compute' &&
          !node.condition &&
          node.id === `${componentId}-iteration-${iteration}-${passName}`,
        `component labeling must supply the ${passName} pass in iteration ${iteration}`
      );
      const {condition, extraResources} = gate.getGate(passIndex === 0 ? 0 : 1);
      nodes.push({
        ...node,
        condition,
        resources: [...(node.resources ?? []), ...extraResources],
        ...(accountWorkload && {
          workload: {
            ...(passIndex === 0 ? resetWorkload : vertexWorkload),
            variant: `weak-components-${passName}`
          }
        })
      });
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-stop-components-${iteration}`,
        operation,
        invocationCount: 1,
        bindings: [fixedPointBinding, gate.binding],
        body: `if (${convergence.bindingName}[${convergence.bindingName}Offset] != 0u) { ${gate.disarmWGSL} }`
      })
    );
  }
  return {labels, fixedPoint};
}
