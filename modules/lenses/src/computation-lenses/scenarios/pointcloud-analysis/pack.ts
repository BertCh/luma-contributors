// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUComputationFormulaRef} from '@luma-contributors/analysis/computation-record';
import type {ViewPackRegistration} from '../../../computation-views/registry/view-registration';

export const POINT_CLOUD_COMPUTATION_PACK_ID = 'pointcloud-analysis';
export const POINT_CLOUD_SURFACES_SCENARIO_ID =
  'pointcloud-analysis.point-cloud-surfaces-operation';
export const POINT_CLOUD_SURFACES_ELEMENT = 'GPUPointCloudSurfacesOperation';

export const POINT_CLOUD_SURFACES_DATASET = {
  id: 'synthetic-classified-surface-grid',
  licence: 'MIT',
  source: 'Repository-authored local-metre point cloud with ground, canopy and empty cells.'
};

export const POINT_CLOUD_SURFACES_FORMULA: GPUComputationFormulaRef = {
  id: `${POINT_CLOUD_SURFACES_SCENARIO_ID}.canopy`,
  tex: String.raw`\term{canopy}{H(c)}=\term{surface}{\max_{i\in c} z_i}-\term{terrain}{\min_{i\in c,\,k_i=2} z_i}`,
  ascii:
    'Surface is the maximum finite elevation in the cell. Terrain is the minimum elevation of its class-2 ground points. Canopy height is defined where both exist and the difference fits float32. The validity columns distinguish missing values from valid zeros.',
  derivation: 'curated',
  symbols: [
    {id: 'canopy', label: 'Canopy height', role: 'output', binding: 'capture:canopy'},
    {id: 'surface', label: 'Surface elevation', role: 'output', binding: 'capture:surface'},
    {id: 'terrain', label: 'Terrain elevation', role: 'output', binding: 'capture:terrain'}
  ]
};

const CLASSIFIED_SURFACES_FORMULA: GPUComputationFormulaRef = {
  ...POINT_CLOUD_SURFACES_FORMULA,
  id: 'pointcloud-analysis.classified-surfaces.canopy',
  tex: String.raw`\term{canopy}{H(c)}=\term{surface}{\max_{i\in c} z_i}-\term{terrain}{\min_{i\in c,\,k_i=g} z_i}`,
  ascii:
    'Surface is the maximum finite elevation in the cell. Terrain is the minimum elevation among points whose classification matches the configured ground class g, which can be supplied at runtime. Canopy height requires both bands and a difference representable in float32.'
};

/** The classified-surface computation views for a caller-owned registry. */
export function getPointCloudViewPack(): ViewPackRegistration {
  return {
    id: POINT_CLOUD_COMPUTATION_PACK_ID,
    operators: {
      [POINT_CLOUD_SURFACES_ELEMENT]: {
        scope: 'zonal',
        reduction: 'select',
        variableKinds: {
          terrain: {level: 'interval', extent: 'intensive'},
          surface: {level: 'interval', extent: 'intensive'},
          canopy: {level: 'ratio', extent: 'intensive'},
          coverage: {level: 'nominal'},
          terrainValidity: {level: 'nominal'},
          surfaceValidity: {level: 'nominal'},
          canopyValidity: {level: 'nominal'}
        }
      }
    },
    formulas: {[POINT_CLOUD_SURFACES_ELEMENT]: CLASSIFIED_SURFACES_FORMULA},
    analysisStages: ['support', 'operator']
  };
}
