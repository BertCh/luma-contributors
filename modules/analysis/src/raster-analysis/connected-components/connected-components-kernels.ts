// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURasterDenseComponents} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getComponentForestNodes} from '../../analysis-core/kernels/raster-component-forest';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  COMPONENT_DENSE_WORKGROUP_DIMENSION,
  GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE,
  GPU_RASTER_COMPONENT_NO_LABEL
} from './connected-components-parameters';
import type {GPURasterConnectedComponentsProps} from './gpu-raster-connected-components';
import {getComponentMeasurementNodes} from './connected-components-measurements';

const NO_LABEL = `${GPU_RASTER_COMPONENT_NO_LABEL}u`;

export function getRasterConnectedComponentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  props: GPURasterConnectedComponentsProps,
  cellCount: number,
  capacity: number,
  solverWorkgroupCount: number
): GPUCommandNode<Parameters>[] {
  const {grid, input, output} = props;
  const {status} = output.components;
  const vertexMask = createTransientView(graph, `${id}-vertex-mask`, 'uint32', cellCount);
  const parents = createTransientView(graph, `${id}-parents`, 'uint32', cellCount);
  // The dense primitive uses 1-based labels and requires a readiness certificate. The forest
  // is ready after the normalization passes even if it still represents a partial partition.
  const forestReady = createTransientView(graph, `${id}-forest-ready`, 'uint32', 1);
  const sparseLabels = createTransientView(graph, `${id}-sparse-labels`, 'uint32', cellCount);
  const patchLabels = createTransientView(graph, `${id}-patch-labels`, 'uint32', cellCount);
  const denseOverflow = createTransientView(graph, `${id}-dense-overflow`, 'uint32', 1);
  const denseId = `${id}-dense`;
  const denseWorkgroupCount =
    Math.ceil(grid.width / COMPONENT_DENSE_WORKGROUP_DIMENSION) *
    Math.ceil(grid.height / COMPONENT_DENSE_WORKGROUP_DIMENSION);

  return [
    ...getComponentForestNodes(
      graph,
      id,
      operation,
      props,
      status,
      vertexMask,
      parents,
      forestReady,
      solverWorkgroupCount
    ),
    createWGSLKernelNode(graph, {
      id: `${id}-sparse-labels`,
      operation,
      variant: 'sparse-label-adapter',
      bindings: [readWords('parents', parents), writeWords('sparseLabels', sparseLabels)],
      invocationCount: cellCount,
      body: `let parent = parents[parentsOffset + index];
  sparseLabels[sparseLabelsOffset + index] = select(parent + 1u, 0u, parent == ${NO_LABEL});`
    }),
    ...captureGraphCommandNodes(graph, () =>
      new GPURasterDenseComponents({
        id: denseId,
        width: grid.width,
        height: grid.height,
        input: sparseLabels,
        inputValidity: vertexMask,
        converged: forestReady,
        output: patchLabels,
        outputValidity: output.validity,
        componentCount: status.requiredCount,
        overflow: denseOverflow
      }).addToGraph(graph)
    ).map(node => {
      const variant = node.id.slice(denseId.length + 1);
      if (variant !== 'mark-roots' && variant !== 'scatter' && variant !== 'publish') {
        return node; // The borrowed scan already declares its workloads.
      }
      const publishesCount = variant === 'publish';
      return {
        ...node,
        workload: {
          operation,
          variant: `dense-${variant}`,
          commandCount: 1,
          maximumWorkgroupCount: publishesCount ? 1 : denseWorkgroupCount,
          maximumInvocationCount: publishesCount
            ? 1
            : denseWorkgroupCount * COMPONENT_DENSE_WORKGROUP_DIMENSION ** 2
        }
      };
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-labels`,
      operation,
      variant: props.labelMode === 'dense' ? 'dense-labels' : 'minimum-cell-labels',
      bindings: [
        props.labelMode === 'dense'
          ? readWords('patchLabels', patchLabels)
          : readWords('parents', parents),
        writeWords('labels', output.labels)
      ],
      invocationCount: cellCount,
      body:
        props.labelMode === 'dense'
          ? `let label = patchLabels[patchLabelsOffset + index];
  labels[labelsOffset + index] = select(label - 1u, ${NO_LABEL}, label == 0u);`
          : 'labels[labelsOffset + index] = parents[parentsOffset + index];'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation,
      variant: 'component-status',
      bindings: [
        readWords('requiredCount', status.requiredCount),
        readWords('converged', status.converged),
        writeWords('count', status.count),
        writeWords('componentCount', status.componentCount),
        writeWords('overflow', status.overflow),
        writeWords('complete', status.complete),
        writeWords('iterationLimitReached', status.iterationLimitReached)
      ],
      invocationCount: 1,
      body: `let population = requiredCount[requiredCountOffset];
  let finished = converged[convergedOffset] != 0u;
  let truncated = population > ${capacity}u;
  count[countOffset] = min(population, ${capacity}u);
  componentCount[componentCountOffset] = select(${GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE}u, population, finished);
  overflow[overflowOffset] = u32(truncated);
  complete[completeOffset] = u32(finished && !truncated);
  iterationLimitReached[iterationLimitReachedOffset] = u32(!finished);`
    }),
    ...(capacity > 0
      ? getComponentMeasurementNodes(
          graph,
          id,
          operation,
          grid,
          input.storage.values,
          props.valueBand,
          output.components,
          parents,
          patchLabels,
          props.parameters
        )
      : [])
  ];
}

function readWords(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read'};
}

function writeWords(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read_write'};
}
