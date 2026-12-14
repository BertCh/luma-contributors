// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationInt32Rows,
  type CPUOperationInputs
} from '../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {classifyAdaptiveS2PredicateRows} from './cpu-s2-predicate';
import {
  validateAdaptiveS2PredicateOptions,
  validateAdaptiveS2SignConvention,
  type AdaptiveS2PredicateKind,
  type AdaptiveS2SignConvention
} from './s2-predicate-parameters';

export type CPUAdaptiveS2PredicateOperationProps = {
  id?: string;
  predicate: AdaptiveS2PredicateKind;
  /** Defaults to geometric. Use 's2-symbolic' to resolve exact degeneracies as S2 does. */
  signConvention?: AdaptiveS2SignConvention;
  spatialContext?: GPUSpatialContext;
  rowCount: number;
  /** Names of the packed float32x3 input vectors. */
  first: string;
  second: string;
  third: string;
  fourth?: string;
  output: {
    relation: string;
    validity: string;
    status: {uncertainCount: string; invalidCount: string};
  };
};

export function prepareAdaptiveS2PredicateOperation(
  inputProps: CPUAdaptiveS2PredicateOperationProps
) {
  const captured = captureConstructionFields(inputProps, [
    'id',
    'predicate',
    'signConvention',
    'spatialContext',
    'rowCount',
    'first',
    'second',
    'third',
    'fourth',
    'output'
  ]);
  const {id = 'adaptive-s2-predicate', rowCount, predicate, fourth} = captured;
  const signConvention = validateAdaptiveS2SignConvention(id, captured.signConvention);
  const spatialContext = validateAdaptiveS2PredicateOptions(
    id,
    rowCount,
    predicate,
    fourth !== undefined,
    captured.spatialContext
  );
  validateRequirement(
    id,
    captured.output != null,
    'output must name relation, validity and status'
  );
  const output = captureConstructionFields(captured.output, ['relation', 'validity', 'status']);
  validateRequirement(
    id,
    output.status != null,
    'output.status must name uncertainCount and invalidCount'
  );
  const status = captureWritableStatusFields(
    id,
    output.status,
    ['uncertainCount', 'invalidCount'],
    'output.status',
    'resource-names'
  );
  const inputs = {
    first: captured.first,
    second: captured.second,
    third: captured.third,
    ...(fourth === undefined ? {} : {fourth})
  };
  const names = {
    relation: output.relation,
    validity: output.validity,
    uncertainCount: status.uncertainCount,
    invalidCount: status.invalidCount
  };
  validateOperationGraphNames(id, inputs, names);
  return {id, predicate, signConvention, spatialContext, rowCount, inputs, names};
}

export function getAdaptiveS2PredicateCPUOperationProps(
  prepared: ReturnType<typeof prepareAdaptiveS2PredicateOperation>,
  band?: string
) {
  const {id, rowCount, inputs, names, signConvention} = prepared;
  return {
    id: band === undefined ? id : `${id}-resolve`,
    inputs: {...inputs, ...(band === undefined ? {} : {band})},
    outputs: {
      [names.relation]: {type: 'vector', format: 'sint32', length: rowCount},
      [names.validity]: {type: 'vector', format: 'uint32', length: rowCount},
      [names.uncertainCount]: {type: 'vector', format: 'uint32', length: 1},
      [names.invalidCount]: {type: 'vector', format: 'uint32', length: 1}
    } as const,
    execute({inputs: values}: {inputs: CPUOperationInputs}) {
      const result = classifyAdaptiveS2PredicateRows(
        id,
        rowCount,
        {
          first: getCPUOperationFloat32Rows(id, values, 'first', 'float32x3'),
          second: getCPUOperationFloat32Rows(id, values, 'second', 'float32x3'),
          third: getCPUOperationFloat32Rows(id, values, 'third', 'float32x3'),
          fourth:
            inputs.fourth === undefined
              ? undefined
              : getCPUOperationFloat32Rows(id, values, 'fourth', 'float32x3')
        },
        band === undefined ? undefined : getCPUOperationInt32Rows(id, values, 'band'),
        signConvention
      );
      return {
        [names.relation]: result.relation,
        [names.validity]: result.validity,
        [names.uncertainCount]: result.status.uncertainCount,
        [names.invalidCount]: result.status.invalidCount
      };
    }
  };
}

/** CPU-only twin for inputs that are already on the CPU. */
export class CPUAdaptiveS2PredicateOperation extends CPUAnalysisOperation {
  constructor(props: CPUAdaptiveS2PredicateOperationProps) {
    super(getAdaptiveS2PredicateCPUOperationProps(prepareAdaptiveS2PredicateOperation(props)));
  }
}
