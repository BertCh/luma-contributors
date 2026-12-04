// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUComputationFormulaRef} from '@luma-contributors/analysis/computation-record';
import type {ViewPackRegistration} from '../../../computation-views/registry/view-registration';
import type {OperatorDescriptor} from '../../../computation-views/types';

export const SPLAT_COMPUTATION_PACK_ID = 'splat-analysis';

const SPLAT_OPERATORS = {
  GPUSplatRelight: {
    scope: 'local',
    reduction: 'none',
    variableKinds: {
      relitColors: {level: 'ratio', extent: 'intensive'},
      validity: {level: 'nominal'}
    }
  },
  GPUSplatWalkableSurface: {
    scope: 'focal',
    scopeSecondary: 'frontier',
    reduction: 'select',
    variableKinds: {
      occupancy: {level: 'nominal'},
      elevation: {level: 'interval', extent: 'intensive'},
      slowness: {level: 'ratio', extent: 'intensive'},
      regionLabels: {level: 'nominal'},
      validity: {level: 'nominal'}
    }
  },
  GPUSplatTrainingStep: {
    scope: 'solver',
    scopeSecondary: 'block',
    reduction: 'solve',
    variableKinds: {loss: {level: 'ratio', extent: 'intensive'}}
  },
  GPUSplatCollisionQuery: {
    scope: 'pairwise',
    reduction: 'argmin',
    variableKinds: {
      nearestMargin: {level: 'interval', extent: 'intensive'},
      collisionCount: {level: 'ratio', extent: 'extensive'},
      collides: {level: 'nominal'},
      validity: {level: 'nominal'}
    }
  }
} satisfies Record<string, OperatorDescriptor>;

export type SplatLensOperator = keyof typeof SPLAT_OPERATORS;

const SPLAT_FORMULAS: Record<SplatLensOperator, GPUComputationFormulaRef> = {
  GPUSplatRelight: {
    id: 'splat-analysis.splat-relight.material',
    // Fixture specialization of the material shader, with N = L = V = +Z, roughness 1 and metal 0.
    tex: String.raw`\term{relit}{C'_{R}} = E_{\mathrm{sky}}\term{base}{C_{R}} + E_{\mathrm{sun}}\term{visibility}{T}\left(\frac{0.96\,\term{base}{C_R}}{\pi}+\frac{0.04}{4\pi}\right)`,
    ascii:
      'The worked example shows the red channel. All RGB channels use the same head-on equation with their respective albedo. Alpha is copied. Unusable visibility writes missing RGB and alpha zero.',
    derivation: 'curated',
    symbols: [
      {id: 'relit', label: 'Relit red', role: 'output', binding: 'capture:relitColors'},
      {id: 'base', label: 'Red albedo', role: 'input', binding: 'resource:albedo'},
      {
        id: 'visibility',
        label: 'Sun transmittance',
        role: 'input',
        binding: 'resource:solarExposure'
      }
    ]
  },
  GPUSplatWalkableSurface: {
    id: 'splat-analysis.splat-walkable-surface.slowness',
    tex: String.raw`\term{slowness}{s}(c) = \frac{s_{\mathrm{flat}}}{\hat n_z(c)}`,
    ascii:
      'For a walkable column, slowness = flat slowness / quantized upward normal cosine of its selected floor. Selection uses headroom and slope, then adjacent step-height checks. A barrier has missing slowness.',
    derivation: 'curated',
    symbols: [{id: 'slowness', role: 'output', binding: 'capture:slowness'}]
  },
  GPUSplatTrainingStep: {
    id: 'splat-analysis.splat-training-step.loss',
    tex: String.raw`\begin{gathered}\term{loss}{\mathcal L} = \frac{1}{3P}\sum_{p,k}\left|C_{pk}-Y_{pk}\right|,\qquad C_p=\sum_i \alpha_{pi}c_i \prod_{j<i}(1-\alpha_{pj}) \\ \text{Selected pixel, red (rendered, target): }\bigl(\term{renderedRed}{C_{p,R}},\;\term{targetRed}{Y_{p,R}}\bigr)\end{gathered}`,
    ascii:
      'RGB is composited front to back over black in depth order. Loss averages absolute differences over all pixels and channels. The red values below the equation show the selected pixel. A tile overflow withholds loss and gradients and prevents the Adam update.',
    derivation: 'curated',
    symbols: [
      {id: 'loss', role: 'output', binding: 'capture:loss'},
      {
        id: 'renderedRed',
        label: 'Rendered red',
        role: 'intermediate',
        binding: 'resource:renderedColors'
      },
      {id: 'targetRed', label: 'Target red', role: 'input', binding: 'resource:targetColors'}
    ]
  },
  GPUSplatCollisionQuery: {
    id: 'splat-analysis.splat-collision-query.margin',
    tex: String.raw`\term{margin}{m}(q) = \min_i\Bigl(\max_{0\le t\le1}t(1-t)d_i^\mathsf{T}\bigl[(1-t)A_i+tB_q\bigr]^{-1}d_i-1\Bigr)`,
    ascii:
      'Nearest margin is the minimum pair margin over eligible scene splats. A and B are the sigma-level scene and pose shape matrices. For spheres the pair margin is squared centre distance divided by squared sum of radii, minus one. Zero is geometric tangency. Certified margins up to 1e-4 count as contact.',
    derivation: 'curated',
    symbols: [{id: 'margin', role: 'output', binding: 'capture:nearestMargin'}]
  }
};

/** Creates the splat pack for a caller-owned view registry. The scenario barrel registers it by default. */
export function getSplatViewPack(): ViewPackRegistration {
  return {
    id: SPLAT_COMPUTATION_PACK_ID,
    operators: SPLAT_OPERATORS,
    formulas: SPLAT_FORMULAS,
    analysisStages: ['support', 'operator', 'iteration']
  };
}

/** The curated formula recorded with this operator's own graph. */
export function getSplatLensFormula(operator: SplatLensOperator): GPUComputationFormulaRef {
  return SPLAT_FORMULAS[operator];
}
