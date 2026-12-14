// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateAdaptiveS2PredicateOptions,
  type AdaptiveS2PredicateKind
} from './s2-predicate-parameters';
import {getS2PredicateBandBody, S2_PREDICATE_BAND_WGSL} from './s2-predicate-wgsl';

const OPERATION = 'GPUAdaptiveS2PredicateFilter';

export type GPUAdaptiveS2PredicateFilterProps = {
  id?: string;
  predicate: AdaptiveS2PredicateKind;
  spatialContext?: GPUSpatialContext;
  /** Each row is a nonzero, finite xyz direction with components in [-1, 1]. */
  first: GraphDataView<'float32x3'>;
  second: GraphDataView<'float32x3'>;
  third: GraphDataView<'float32x3'>;
  fourth?: GraphDataView<'float32x3'>;
  /** Caller-owned band codes, one per input row. */
  output: GraphDataView<'sint32'>;
};

/**
 * Parallel float32 filter for geometric orientation and proper minor-arc crossing on the sphere.
 * Each band code is a certified relation (-1 or 1 for orientation, 0 or 1 for
 * crossing), 2 for an uncertain row, or 3 for an invalid direction.
 *
 * Compile-time: predicate, spherical spatial context and packed view layouts.
 * Per-frame: all direction rows. The filter emits one independent invocation per row.
 */
export class GPUAdaptiveS2PredicateFilter implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = 1;
  private readonly props: Readonly<Omit<GPUAdaptiveS2PredicateFilterProps, 'spatialContext'>>;

  constructor(inputProps: GPUAdaptiveS2PredicateFilterProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'predicate',
      'spatialContext',
      'first',
      'second',
      'third',
      'fourth',
      'output'
    ]);
    const {
      id = 'adaptive-s2-predicate-filter',
      predicate,
      spatialContext,
      output,
      ...directions
    } = captured;
    this.id = id;
    const identity = {id, contributor: OPERATION};
    validateSinglePackedView(directions.first, ['float32x3'], identity, 'first');
    validateAdaptiveS2PredicateOptions(
      id,
      directions.first.length,
      predicate,
      directions.fourth !== undefined,
      spatialContext
    );
    const validateDirection = (name: string, view: GraphDataView<'float32x3'> | undefined) => {
      validateSinglePackedView(view!, ['float32x3'], identity, name);
      validateViewLength(id, name, view!, directions.first.length);
    };
    validateDirection('second', directions.second);
    validateDirection('third', directions.third);
    if (predicate === 'crossing') validateDirection('fourth', directions.fourth);
    validateSinglePackedView(output, ['sint32'], identity, 'output');
    validateViewLength(id, 'output', output, directions.first.length);
    validateGraphOutputsDisjointFromInputs(id, {output}, directions);
    this.props = Object.freeze({id, predicate, ...directions, output});
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {predicate, first, second, third, fourth, output} = this.props;
    validateGraphChunkBindingRanges(graph, this.id, {first, second, third, fourth, output});
    // Bind float32 storage through its uint32 words to preserve nonfinite and subnormal encodings.
    return [
      createWGSLKernelNode(graph, {
        id: this.id,
        operation: OPERATION,
        variant: predicate,
        invocationCount: first.length,
        bindings: [
          {name: 'first', view: first, type: 'u32', access: 'read'},
          {name: 'second', view: second, type: 'u32', access: 'read'},
          {name: 'third', view: third, type: 'u32', access: 'read'},
          ...(fourth ? [{name: 'fourth', view: fourth, type: 'u32', access: 'read'} as const] : []),
          {name: 'band', view: output, type: 'i32', access: 'read_write'}
        ],
        declarations: S2_PREDICATE_BAND_WGSL,
        body: getS2PredicateBandBody(predicate)
      })
    ];
  }
}
