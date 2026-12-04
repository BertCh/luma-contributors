// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUComputationFormulaRef} from '@luma-contributors/analysis/computation-record';
import type {ViewPackRegistration} from '../../../computation-views/registry/view-registration';

export const GEOSPATIAL_COMPUTATION_PACK_ID = 'geospatial-analysis';
export const DATUM_GRID_TRANSFORM_SCENARIO_ID = 'geospatial-analysis.datum-grid-transform';
export const DATUM_GRID_TRANSFORM_ELEMENT = 'GPUDatumGridTransform';

export const DATUM_GRID_DATASET = {
  id: 'synthetic-constant-datum-grid',
  licence: 'MIT',
  source:
    'Repository-authored four-sample correction grid and four synthetic longitude, latitude and height rows.'
};

export const DATUM_GRID_TRANSFORM_FORMULA: GPUComputationFormulaRef = {
  id: `${DATUM_GRID_TRANSFORM_SCENARIO_ID}.constant-shift`,
  tex: String.raw`\term{transformed}{\lambda'}=\term{source}{\lambda}+\frac18,\qquad \phi'=\phi-\frac14,\qquad h'=h+6`,
  ascii:
    'The four corners carry the same shift, so bilinear interpolation returns that shift everywhere on the grid. The forward combined operation adds longitude and latitude offsets in degrees and the vertical offset in metres. Uncovered rows publish missing coordinates and a nonzero status.',
  derivation: 'curated',
  symbols: [
    {
      id: 'transformed',
      label: 'Transformed longitude',
      role: 'output',
      binding: 'capture:transformedPositions'
    },
    {id: 'source', label: 'Source longitude', role: 'input', binding: 'resource:positions'}
  ]
};

const SAMPLED_DATUM_FORMULA: GPUComputationFormulaRef = {
  id: 'geospatial-analysis.sampled-datum-transform',
  tex: String.raw`\boldsymbol{\delta}(\lambda,\phi)=\sum_{j=1}^{4}w_j\boldsymbol{\delta}_j,\quad F(\boldsymbol p)=\boldsymbol p+\left(\chi_H\delta_\lambda,\chi_H\delta_\phi,\chi_V\delta_h/u_h\right),\quad \boldsymbol p'=\begin{cases}F(\boldsymbol p)&\text{forward}\\F^{-1}(\boldsymbol p)&\text{inverse}\end{cases}`,
  ascii:
    'Bilinear weights sample the first covering grid, including any supplied epoch correction. The operation enables horizontal components with chi_H and the vertical component with chi_V. The height unit u_h is metres per coordinate height unit. Inverse mode finds the source horizontal position before subtracting the enabled corrections. Failed rows publish nonzero status.',
  derivation: 'curated',
  symbols: []
};

/** The datum transformation computation views for a caller-owned registry. */
export function getGeospatialViewPack(): ViewPackRegistration {
  return {
    id: GEOSPATIAL_COMPUTATION_PACK_ID,
    operators: {
      [DATUM_GRID_TRANSFORM_ELEMENT]: {
        scope: 'focal',
        reduction: 'weighted-mean',
        variableKinds: {status: {level: 'nominal'}}
      }
    },
    formulas: {[DATUM_GRID_TRANSFORM_ELEMENT]: SAMPLED_DATUM_FORMULA},
    analysisStages: ['support', 'operator']
  };
}
