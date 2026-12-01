// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUTerrainFlowDistance,
  type GPUTerrainFlowDistanceProps
} from './gpu-terrain-flow-distance';

import {getTerrainFlowDistanceOperationPorts} from './terrain-flow-distance-operation-ports';

/** Graph-value props shared by the distance operation and its CPU twin. */
export type TerrainFlowDistanceOperationProps = Omit<
  GPUTerrainFlowDistanceProps,
  'flowDirections' | 'streams' | 'transitionCosts' | 'output'
> & {
  flowDirections: string;
  streams?: string;
  transitionCosts?: string;
  output: {distance: string; validity: string; terminalCells: string};
};

/** Vector operation form. Input contents are per-frame; grid and other props are compile-time. */
export class GPUTerrainFlowDistanceOperation extends GPUContributorOperation {
  constructor(inputProps: TerrainFlowDistanceOperationProps) {
    const {props, inputs, outputs} = getTerrainFlowDistanceOperationPorts(inputProps);
    const id = props.id ?? 'terrain-flow-distance';
    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUTerrainFlowDistance({
          ...props,
          id,
          flowDirections: getView('flowDirections', 'uint32'),
          streams: props.streams !== undefined ? getView('streams', 'uint32') : undefined,
          transitionCosts:
            props.transitionCosts !== undefined ? getView('transitionCosts', 'float32') : undefined,
          output: {
            distance: getView('distance', 'float32'),
            validity: getView('validity', 'uint32'),
            terminalCells: getView('terminalCells', 'uint32')
          }
        })
    });
  }
}
