// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import type {RequiredTerminalOutput} from '../column-classification/required-terminal-output';
import {GPUInequality, type GPUInequalityOutput} from './gpu-inequality';
import {
  getInequalityOperationPorts,
  validateInequalityOperationCapacity
} from './inequality-operation-ports';

/** Packed graph values shared by both inequality operations; no oversized output tails. */
export type InequalityOperationProps = {
  id?: string;
  mode?: 'parallel' | 'reference';
  values: string;
  zoneIds: string;
  zoneCount: number;
  weights?: string;
  mask?: string;
  /** Layout written by getGPUInequalityParameterValues. */
  parameters: string;
  lorenzKnotCount?: number;
  output: RequiredTerminalOutput<Partial<Record<keyof GPUInequalityOutput, string>>>;
};

/** Operation form. Input and parameter contents are per-frame; other props are compile-time. */
export class GPUInequalityOperation extends GPUContributorOperation {
  constructor(inputProps: InequalityOperationProps) {
    const {props, inputs, outputs} = getInequalityOperationPorts(inputProps);
    const id = props.id ?? 'inequality';
    validateInequalityOperationCapacity(id, props);
    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUInequality({
          id,
          mode: props.mode,
          values: getView('values', 'float32'),
          zoneIds: getView('zoneIds', 'uint32'),
          parameters: getView('parameters', 'float32'),
          weights: props.weights !== undefined ? getView('weights', 'float32') : undefined,
          mask: props.mask !== undefined ? getView('mask', 'uint32') : undefined,
          zoneCount: props.zoneCount,
          lorenzKnotCount: props.lorenzKnotCount,
          output: Object.fromEntries(
            Object.keys(outputs).map(name => [name, getView(name)])
          ) as GPUInequalityOutput
        })
    });
  }
}
