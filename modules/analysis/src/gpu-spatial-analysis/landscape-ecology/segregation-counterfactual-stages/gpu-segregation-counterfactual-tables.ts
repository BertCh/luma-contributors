// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateLandscapeViews} from '../landscape-validation';
import {getSegregationCounterfactualNodes} from './segregation-counterfactual-kernels';
import {
  SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT,
  validateSegregationCounterfactualMethod,
  validateSegregationCounterfactualScratch,
  type SegregationCounterfactualMethod
} from './segregation-counterfactual-parameters';

export type GPUSegregationCounterfactualTablesOutput = {
  /** Final composition on baseline unit ranks and sizes. */
  compositionOnly: GraphDataView<'float32x2'>;
  /** Baseline composition on final unit ranks and sizes. */
  spatialOnly: GraphDataView<'float32x2'>;
  /** Two flags in output table order. One means every generated count is finite and nonnegative. */
  validity?: GraphDataView<'uint32'>;
};

export type GPUSegregationCounterfactualTablesProps = {
  id?: string;
  /** Aligned focal/complement counts in baseline support order. */
  baseline: GraphDataView<'float32x2'>;
  /** Aligned focal/complement counts in the same support order as baseline. */
  final: GraphDataView<'float32x2'>;
  method: SegregationCounterfactualMethod;
  output: GPUSegregationCounterfactualTablesOutput;
};

/**
 * Reference-tier two-group counterfactual construction used by the direct recipe. Two serial
 * dispatches map average percentile ranks to linear quantiles for up to 2,048 units.
 * A missing or unusable input row invalidates both tables. Zero-size units enter the empirical
 * distributions with zero composition. Per-frame inputs are population contents. The method,
 * row count and all bindings are fixed at construction. Both output tables are caller-owned.
 * Share mode writes NaN for a group if all its mapped shares are zero. Composition complements
 * can round to zero when their original unit total and mapped focal count round to the same value.
 */
export class GPUSegregationCounterfactualTables implements GPUCommandNodeProducer {
  readonly id: string;
  readonly unitCount: number;
  private readonly props: GPUSegregationCounterfactualTablesProps;

  constructor(inputProps: GPUSegregationCounterfactualTablesProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'baseline',
      'final',
      'method',
      'output'
    ]);
    const {baseline, final, method} = fields;
    const id = fields.id ?? 'segregation-counterfactual';
    validateRequirement(id, fields.output != null, 'output must contain both population views');
    const output = captureConstructionFields(fields.output, [
      'compositionOnly',
      'spatialOnly',
      'validity'
    ]);
    validateSegregationCounterfactualMethod(id, method);
    validateSinglePackedView(baseline, ['float32x2'], `${id} baseline`);
    validateSinglePackedView(final, ['float32x2'], `${id} final`);
    const unitCount = baseline.length;
    validateCapacity(
      id,
      'baseline rows',
      unitCount,
      1,
      SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT
    );
    validateViewLength(id, 'final', final, unitCount);
    for (const name of ['compositionOnly', 'spatialOnly'] as const) {
      validateSinglePackedView(output[name], ['float32x2'], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, output[name], unitCount);
    }
    if (output.validity !== undefined) {
      validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
      validateViewLength(id, 'output.validity', output.validity, 2);
    }
    const inputs = {baseline, final};
    validateLandscapeViews(id, inputs, output, [
      {reads: inputs, writes: {compositionOnly: output.compositionOnly, validity: output.validity}},
      {reads: inputs, writes: {spatialOnly: output.spatialOnly, validity: output.validity}}
    ]);
    validateGraphOutputsDisjointFromInputs(id, output, inputs);
    validateWritableImportHandles(id, output, inputs);
    this.id = id;
    this.unitCount = unitCount;
    this.props = {...fields, output};
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {baseline, final, output} = this.props;
    validateGraphChunkBindingRanges(graph, this.id, {
      baseline,
      final,
      'output.compositionOnly': output.compositionOnly,
      'output.spatialOnly': output.spatialOnly,
      'output.validity': output.validity
    });
    validateSegregationCounterfactualScratch(graph.device, this.id, this.unitCount);
    return getSegregationCounterfactualNodes(graph, this.id, this.props);
  }
}
