// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DataFrameOperatorEntry} from '../../../../gpu-dataframe/computation-pack/types';

export const CUBE_LAYOUT_TRANSPOSE_OPERATOR = {
  family: 'temporal',
  descriptor: {scope: 'local', reduction: 'select'},
  stages: ['order'],
  datumKinds: [
    {kind: 'input-slot', label: 'Packed input slot', indexSpace: '1d'},
    {kind: 'output-slot', label: 'Packed output slot', indexSpace: '1d'}
  ],
  guards: [],
  choices: ['from', 'cellCount', 'periodCount'],
  variables: {
    cellMajorValues: {level: 'ratio', extent: 'extensive'},
    periodMajorValues: {level: 'ratio', extent: 'extensive'},
    sourceIds: {level: 'nominal'},
    sourceRows: {level: 'nominal'}
  },
  formula: {
    id: 'gpu-dataframe:GPUCubeLayoutTranspose',
    derivation: 'curated',
    tex: String.raw`\term{output}{Y}[d]=\term{input}{X}[s],\quad (s,d)=\begin{cases}(cP+p,\ pC+c)&\text{from cell-major}\\(pC+c,\ cP+p)&\text{from period-major}\end{cases}`,
    ascii:
      'For zero-based cell c and period p, with C cells and P periods, copy one unchanged 32-bit word. From cell-major, Y[p * C + c] = X[c * P + p]. From period-major, Y[c * P + p] = X[p * C + c].',
    symbols: [
      {id: 'input', role: 'input', binding: 'wgsl:cube'},
      {id: 'output', role: 'output', binding: 'wgsl:transposed'}
    ]
  },
  sourceFiles: ['modules/analysis/src/dataframe-analysis/cube-layout/gpu-cube-layout-transpose.ts']
} as const satisfies DataFrameOperatorEntry;
