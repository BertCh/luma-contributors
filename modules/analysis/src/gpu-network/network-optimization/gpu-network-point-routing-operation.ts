// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUNetworkPointRouting,
  type GPUNetworkPointRoutingProps
} from './gpu-network-point-routing';

/** Graph values with explicit edge and query counts for the predecessor matrix. */
export type NetworkPointRoutingOperationProps = {
  id?: string;
  edgeCount: number;
  queryCount: number;
  turns: string;
  turnPenalties?: string;
  costs: string;
  queries: string;
  fractions: string;
  /** Scalable CSR by default; reference preserves turn-order ties and the original budgets. */
  mode?: GPUNetworkPointRoutingProps['mode'];
  maximumRelaxations?: number;
  output: {costs: string; status: string; predecessorEdges: string};
};
/** Vector operation form. */
export class GPUNetworkPointRoutingOperation extends GPUContributorOperation {
  constructor(props: NetworkPointRoutingOperationProps) {
    super({
      id: props.id ?? 'network-point-routing',
      inputs: {
        turns: props.turns,
        ...(props.turnPenalties === undefined ? {} : {turnPenalties: props.turnPenalties}),
        edgeCosts: props.costs,
        queries: props.queries,
        fractions: props.fractions
      },
      outputs: {
        costs: {value: props.output.costs, format: 'float32', length: props.queryCount},
        status: {value: props.output.status, format: 'uint32', length: props.queryCount},
        predecessorEdges: {
          value: props.output.predecessorEdges,
          format: 'uint32',
          length: props.queryCount * props.edgeCount
        }
      },
      createContributor: getView =>
        new GPUNetworkPointRouting({
          id: props.id,
          turns: getView('turns', 'uint32x2'),
          turnPenalties:
            props.turnPenalties === undefined ? undefined : getView('turnPenalties', 'float32'),
          costs: getView('edgeCosts', 'float32'),
          queries: getView('queries', 'uint32x2'),
          fractions: getView('fractions', 'float32x2'),
          mode: props.mode,
          maximumRelaxations: props.maximumRelaxations,
          output: {
            costs: getView<'float32'>('costs'),
            status: getView<'uint32'>('status'),
            predecessorEdges: getView<'uint32'>('predecessorEdges')
          }
        })
    });
  }
}
