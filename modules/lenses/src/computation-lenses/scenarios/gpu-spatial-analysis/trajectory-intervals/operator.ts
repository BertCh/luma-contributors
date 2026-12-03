// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SpatialOperatorEntry} from '../../../../gpu-spatial-analysis/computation-pack/types';

export const TRAJECTORY_RECURSIONS_OPERATOR = {
  family: 'lines',
  descriptor: {scope: 'focal', reduction: 'sum'},
  variables: {
    radius: 'measure',
    revisits: 'count',
    residenceTimes: 'measure',
    firstPassageTimes: 'measure',
    firstPassageCensored: 'category',
    candidateOverflow: 'category'
  },
  stages: ['neighbourhood', 'operator'],
  datumKinds: [{kind: 'fix', label: 'Focal trajectory fix', indexSpace: '1d'}],
  guards: ['coordinate-model'],
  choices: [
    {stage: 'neighbourhood', name: 'radius', unit: 'position units', sweepable: true},
    {stage: 'operator', name: 'maximumTrackSegments', sweepable: true}
  ],
  metadata: {planarOnly: true, timeModel: 'continuous piecewise linear motion'},
  formula: {
    id: 's3.trajectory-recursions',
    derivation: 'curated',
    tex: String.raw`\term{inside}{I_i}=\{t\in W_i:\lVert\term{position}{p(t)}-p(t_i)\rVert\le\term{radius}{r}\}=\bigcup_{j=1}^{J_i}[a_j,b_j],\quad \term{residence}{R_i}=\sum_j(b_j-a_j),\quad \term{revisits}{N_i}=J_i-1,\quad \term{passage}{P_i}=b_{j:\,t_i\in[a_j,b_j]}-t_i`,
    ascii:
      'For a valid fix i and positive radius r, intersect its track window W_i with the closed disc around p(t_i). The connected intervals, including tangent contacts, are visits. Sum their lengths for residence and subtract the visit containing the fix from the visit count. Forward first passage is the time from the fix to the end of that visit. If no exit is observed by the end of the window, mark the passage as censored.',
    symbols: [
      {id: 'inside', role: 'intermediate', binding: 'wgsl:interval'},
      {id: 'position', role: 'input', binding: 'wgsl:positions'},
      {id: 'radius', role: 'input', binding: 'wgsl:radii'},
      {id: 'residence', role: 'output', binding: 'capture:residenceTimes'},
      {id: 'revisits', role: 'output', binding: 'capture:revisits'},
      {id: 'passage', role: 'output', binding: 'capture:firstPassageTimes'}
    ]
  }
} as const satisfies SpatialOperatorEntry;
