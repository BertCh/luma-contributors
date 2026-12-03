// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SpatialOperatorEntry} from '../../../../gpu-spatial-analysis/computation-pack/types';

/** Pack entry for the row-local subgraph lens. */
export const CHUNKED_SPATIAL_WEIGHTS_ALGEBRA_OPERATOR = {
  family: 'weights',
  descriptor: {scope: 'focal', reduction: 'select'},
  variables: {
    mask: 'category',
    chunk0Weights: 'measure',
    chunk1Weights: 'measure',
    wholeWeights: 'measure'
  },
  stages: ['neighbourhood', 'operator'],
  datumKinds: [{kind: 'row', label: 'Global matrix row', indexSpace: '1d'}],
  guards: [],
  choices: [{name: 'operation', stage: 'neighbourhood', sweepable: false}],
  formula: {
    id: 'chunked-spatial-weights-algebra-subgraph',
    derivation: 'curated',
    tex: String.raw`\term{output}{w'_{ij}}=\begin{cases}\term{input}{w_{ij}}&\term{mask}{m_i}\ne 0,\ m_j\ne 0\ \text{and }(i,j)\text{ is stored}\\\text{no slot}&\text{otherwise}\end{cases}`,
    ascii:
      'Keep a stored weight w_ij unchanged when both global mask entries m_i and m_j are nonzero. Otherwise omit the slot. Each chunk publishes offsets starting at zero for its original row range, including empty rows. Neighbor IDs stay global.',
    symbols: [
      // Only the weight emitters read sourceWeights. This lets a row pin keep the edge weight
      // symbolic while the chip opens the writer. outValues is also used by the neighbor emitters.
      {id: 'output', label: 'Retained weight', role: 'output', binding: 'wgsl:sourceWeights'},
      {id: 'input', role: 'input', binding: 'wgsl:sourceWeights'},
      {id: 'mask', label: 'Source row mask', role: 'input', binding: 'resource:mask'}
    ]
  }
} as const satisfies SpatialOperatorEntry;
