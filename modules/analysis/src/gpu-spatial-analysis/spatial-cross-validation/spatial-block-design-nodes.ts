// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSpatialValidationBalancedBlocksDesign} from './spatial-block-design-parameters';
import {
  getBalancedBlockDesignWGSL,
  getHierarchicalBlockDesignWGSL
} from './spatial-block-design-wgsl';

export function createBalancedBlockDesignNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: {
    positions: GraphDataView<'float32x2'>;
    blocks: GraphDataView<'uint32'>;
    mask?: GraphDataView<'uint32'>;
    foldCount: number;
    seed?: number;
  },
  design: GPUSpatialValidationBalancedBlocksDesign,
  folds: GraphDataView<'uint32'>,
  state: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-balanced-blocks`,
    operation: 'GPUSpatialCrossValidation',
    variant: 'balanced-blocks',
    // contract-allow: single-invocation -- the reference design bounds the census to 256 rows and histograms to 16 folds by 16 strata.
    invocationCount: 1,
    workgroupSize: 2,
    bindings: [
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      {name: 'blocks', view: props.blocks, type: 'u32', access: 'read'},
      {
        name: 'response',
        view: design.response,
        type: design.responseKind === 'classes' ? 'u32' : 'f32',
        access: 'read'
      },
      ...(props.mask
        ? [{name: 'mask', view: props.mask, type: 'u32' as const, access: 'read' as const}]
        : []),
      {name: 'folds', view: folds, type: 'u32', access: 'read_write'},
      {name: 'state', view: state, type: 'f32', access: 'read_write'}
    ],
    ...getBalancedBlockDesignWGSL(
      props.positions.length,
      props.foldCount,
      design.responseKind === 'quantiles' ? design.quantileCount : design.classCount,
      props.seed ?? 0,
      design.responseKind === 'quantiles',
      Boolean(props.mask)
    )
  });
}

export function createHierarchicalBlockDesignNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x2'>,
  candidates: GraphDataView<'uint32'>,
  foldCount: number,
  cutSizes: readonly number[]
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-hierarchical-blocks`,
    operation: 'GPUSpatialCrossValidation',
    variant: 'hierarchical-blocks',
    // contract-allow: single-invocation -- the reference design caps Ward agglomeration at 64 rows and emits each cut from the same tree.
    invocationCount: 1,
    workgroupSize: 2,
    bindings: [
      {name: 'positions', view: positions, type: 'f32', access: 'read'},
      {name: 'candidates', view: candidates, type: 'u32', access: 'read_write'}
    ],
    ...getHierarchicalBlockDesignWGSL(positions.length, foldCount, cutSizes)
  });
}
