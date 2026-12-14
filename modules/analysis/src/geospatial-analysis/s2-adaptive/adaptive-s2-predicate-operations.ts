// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {
  GPUContributorOperation,
  validateOperationGraphNames
} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUAdaptiveS2PredicateFilter} from './gpu-adaptive-s2-predicate-filter';
import {
  getAdaptiveS2PredicateCPUOperationProps,
  prepareAdaptiveS2PredicateOperation,
  type CPUAdaptiveS2PredicateOperationProps
} from './cpu-adaptive-s2-predicate-operation';

export type AdaptiveS2PredicateOperationProps = CPUAdaptiveS2PredicateOperationProps & {
  /** Unused caller-chosen graph value name for the intermediate signed band codes. */
  band: string;
};

/**
 * Builds the GPU filter and exact CPU resolver, in graph insertion order. The CPU stage borrows
 * the original direction arrays and rechecks just the rows marked uncertain. The mixed executor
 * materializes the whole band vector and any GPU-resident direction vectors needed by the CPU.
 */
export function createAdaptiveS2PredicateOperations(
  props: AdaptiveS2PredicateOperationProps
): readonly [GPUContributorOperation, CPUAnalysisOperation] {
  const band = props.band;
  const prepared = prepareAdaptiveS2PredicateOperation(props);
  const {id, predicate, spatialContext, rowCount, inputs, names} = prepared;
  validateOperationGraphNames(id, inputs, {band, ...names});
  const filter = new GPUContributorOperation({
    id: `${id}-filter`,
    inputs,
    outputs: {band: {value: band, format: 'sint32', length: rowCount}},
    createContributor: getView =>
      new GPUAdaptiveS2PredicateFilter({
        id: `${id}-filter`,
        predicate,
        spatialContext,
        first: getView('first', 'float32x3'),
        second: getView('second', 'float32x3'),
        third: getView('third', 'float32x3'),
        fourth: inputs.fourth === undefined ? undefined : getView('fourth', 'float32x3'),
        output: getView<'sint32'>('band')
      })
  });
  return [
    filter,
    new CPUAnalysisOperation(getAdaptiveS2PredicateCPUOperationProps(prepared, band))
  ];
}
