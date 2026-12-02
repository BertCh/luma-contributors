// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUComputationFormulaRef} from '@luma-contributors/analysis/computation-record';

/** Curated cell reductions and measure components, bound to the contributing WGSL identifiers. */
export const CELLS_FORMULAS = {
  aggregation: {
    id: 's3.cell-aggregation',
    derivation: 'curated',
    tex: String.raw`\begin{aligned}\term{rowCount}{n_c}&=|\term{members}{I_c}|,\quad \term{fixedPointSum}{S_c}=\operatorname{sat}_{64}\sum_{\term{row}{i}\in\term{members}{I_c}}\operatorname{clamp}(\operatorname{roundEven}(\operatorname{f32}(\term{values}{x_i}\term{scale}{s})),-\term{limit}{M},\term{limit}{M})\\\term{sum}{V_c}&=\operatorname{f32}(\term{fixedPointSum}{S_c})/\term{scale}{s}\end{aligned}`,
    ascii:
      'For each retained cell c, I[c] contains its accepted input rows: rowCount[c] = |I[c]|; fixedPointSum[c] = sum(i in I[c]) clamp(roundHalfEven(f32(values[i] * s)), -M, M), with signed 64-bit saturation; sum[c] = f32(signed fixedPointSum[c]) / s. M is the largest f32 below 2^62. status.sumOverflow reports per-row clamping or signed sum saturation; certified sums require it to be zero as well as overflow and candidateOverflow. Masked, invalid-key and non-finite-value rows are excluded; only NaN coordinates are excluded by the Quadbin aggregation keyer (infinite coordinates are clipped). Capacity retains the smallest keys. Optional minimum/maximum select the original accepted values, not quantized sums.',
    symbols: [
      {id: 'rowCount', role: 'output', binding: 'wgsl:countsOut'},
      {
        id: 'members',
        role: 'intermediate',
        label: 'Accepted rows assigned to retained cell c',
        binding: 'wgsl:rowCells'
      },
      {
        id: 'fixedPointSum',
        role: 'output',
        label: 'Signed 64-bit fixed-point sum',
        binding: 'wgsl:sums'
      },
      {id: 'values', role: 'input', binding: 'wgsl:values'},
      {id: 'scale', role: 'parameter', label: 'sumScale', binding: 'wgsl:SUM_SCALE'},
      {id: 'limit', role: 'constant', binding: 'wgsl:MAXIMUM_SCALED_VALUE'},
      {id: 'sum', role: 'output', binding: 'wgsl:sumValuesOut'},
      {id: 'row', role: 'index'}
    ]
  },
  rollup: {
    id: 's3.cell-rollup',
    derivation: 'curated',
    tex: String.raw`\term{rowCount}{n_p}=\sum_{\term{child}{c}\in\term{members}{C_p}}\term{childCounts}{n_c}\pmod{2^{32}},\qquad \term{fixedPointSum}{S_p}=\operatorname{sat}_{64}\sum_{\term{child}{c}\in\term{members}{C_p}}\term{childSums}{S_c}`,
    ascii:
      'For each retained parent p, C[p] is the source table rows assigned to p by truncated keys: rowCount[p] = sum(c in C[p]) childCounts[c] modulo 2^32; fixedPointSum[p] = sum(c in C[p]) childSums[c] with signed 64-bit saturation. The representable signed interval is [-2^63, 2^63-1], including exact -2^63 with a clear flag; positive overflow is replaced by 2^63-1 and negative overflow by -(2^63-1); status.sumOverflow propagates source sum loss and local saturation independently of count completeness. No re-quantization occurs; sum decodes the signed sum with the existing sumScale. Minimum and maximum reduce the matching source extremes. Source rows must be at sourceResolution. Final overflow reports only destination capacity drops; source overflow and candidateOverflow propagate as candidateOverflow, making requiredCount a lower bound on the full parent requirement.',
    symbols: [
      {id: 'rowCount', role: 'output', binding: 'wgsl:countsOut'},
      {id: 'fixedPointSum', role: 'output', binding: 'wgsl:sums'},
      {id: 'childCounts', role: 'input', binding: 'wgsl:childCounts'},
      {id: 'childSums', role: 'input', binding: 'wgsl:childSums'},
      {
        id: 'members',
        role: 'intermediate',
        label: 'Source rows mapped to parent p',
        binding: 'wgsl:rowCells'
      },
      {id: 'child', role: 'index'}
    ]
  },
  pyramid: {
    id: 's3.cell-pyramid',
    derivation: 'curated',
    tex: String.raw`\term{rowCount}{n_{\ell,p}}=\sum_{\term{child}{c}\in\term{members}{C_{\ell,p}}}\term{childCounts}{n_{\ell-1,c}}\pmod{2^{32}},\qquad \term{fixedPointSum}{S_{\ell,p}}=\operatorname{sat}_{64}\sum_{\term{child}{c}\in\term{members}{C_{\ell,p}}}\term{childSums}{S_{\ell-1,c}}`,
    ascii:
      'Coarser levels ell >= 1: rowCount[ell,p] = sum(c in C[ell,p]) rowCount[ell-1,c] modulo 2^32; fixedPointSum[ell,p] = sum(c in C[ell,p]) fixedPointSum[ell-1,c] with signed 64-bit saturation. C[ell,p] groups finer rows by the parent key at resolutions[ell]. Level 0 uses GPUCellAggregation: count accepted rows and sum saturated roundHalfEven(f32(value * sumScale)). Intermediate sums/extremes are retained when coarser levels need them. Each level propagates status.sumOverflow and reports local signed saturation; sums are certified only with zero sumOverflow, overflow and candidateOverflow. Conservation compares individual level totals, with no filtering or capacity losses between them; levelCounts counts occupied cells, not input events.',
    symbols: [
      {id: 'rowCount', role: 'output', binding: 'wgsl:countsOut'},
      {id: 'fixedPointSum', role: 'output', binding: 'wgsl:sums'},
      {id: 'childCounts', role: 'input', binding: 'wgsl:childCounts'},
      {id: 'childSums', role: 'input', binding: 'wgsl:childSums'},
      {
        id: 'members',
        role: 'intermediate',
        label: 'Finer rows assigned to this parent and level',
        binding: 'wgsl:rowCells'
      },
      {id: 'child', role: 'index'}
    ]
  },
  selection: {
    id: 's3.cell-level-selection',
    derivation: 'curated',
    tex: String.raw`\term{level}{\ell}=\min(\term{active}{a},|\term{counts}{N}|-1),\qquad \term{count}{n}=\term{counts}{N}[\term{level}{\ell}],\quad \term{first}{f}=\term{firstRows}{F}[\term{level}{\ell}]`,
    ascii:
      'ell = min(activeLevel[0], levelCounts.length - 1); status.count = levelCounts[ell]; firstRow = levelFirstRows[ell] (zero offsets by default). Optional drawArguments[1] = status.count and drawArguments[3] = firstRow; the other draw words are untouched.',
    symbols: [
      {id: 'level', role: 'intermediate', binding: 'wgsl:level'},
      {id: 'active', role: 'input', binding: 'wgsl:activeLevel'},
      {id: 'counts', role: 'input', binding: 'wgsl:levelCounts'},
      {id: 'count', role: 'output', binding: 'wgsl:countOut'},
      {id: 'first', role: 'output', binding: 'wgsl:firstRowOut'},
      {
        id: 'firstRows',
        role: 'parameter',
        label: 'levelFirstRows',
        binding: 'wgsl:firstRows'
      }
    ]
  },
  gridPath: {
    id: 's3.cell-grid-path',
    derivation: 'curated',
    tex: String.raw`\term{difference}{\Delta}=\term{originLocal}{u}-\term{destinationLocal}{v},\qquad \term{distance}{d}=\max(\term{difference}{\Delta_x},\term{difference}{\Delta_y},\term{difference}{\Delta_z})-\min(\term{difference}{\Delta_x},\term{difference}{\Delta_y},\term{difference}{\Delta_z})`,
    ascii:
      'Distance component for valid origin-anchored local IJK coordinates u and v: Delta = u - v; d = max(Delta.x, Delta.y, Delta.z) - min(Delta.x, Delta.y, Delta.z). This is the maximum component after IJK normalization. Invalid/masked local conversions write 0xffffffff. Optional paths use sequential integer cube rounding and unique-neighbor lookup, not this closed-form distance alone; failed path lookup writes counts=0 while retaining distance. Successful stored prefixes report distance+1 even when capacity truncates them.',
    symbols: [
      {
        id: 'difference',
        role: 'intermediate',
        label: 'IJK difference before normalization',
        binding: 'wgsl:difference'
      },
      {
        id: 'originLocal',
        role: 'intermediate',
        label: 'Origin local IJK',
        binding: 'wgsl:originLocal'
      },
      {
        id: 'destinationLocal',
        role: 'intermediate',
        label: 'Destination local IJK',
        binding: 'wgsl:destinationLocal'
      },
      {id: 'distance', role: 'output', binding: 'wgsl:outDistances'}
    ]
  },
  measures: {
    id: 's3.cell-measures',
    derivation: 'curated',
    tex: String.raw`\begin{aligned}\term{edgeLength}{L_e}&=\term{radius}{R}\operatorname{atan2}(\lVert\term{first}{a_e}\times\term{second}{b_e}\rVert,\term{first}{a_e}\cdot\term{second}{b_e}),\quad \term{perimeter}{P}=\sum_{\term{edge}{e}}\term{edgeLength}{L_e}\\\term{area}{A}&=2\term{radius}{R}^{2}\sum_{\term{edge}{e}}\left|\operatorname{atan2}\left(\term{center}{c}\cdot(\term{first}{a_e}\times\term{second}{b_e}),1+\term{first}{a_e}\cdot\term{second}{b_e}+\term{second}{b_e}\cdot\term{center}{c}+\term{center}{c}\cdot\term{first}{a_e}\right)\right|\end{aligned}`,
    ascii:
      'For valid H3 cells, c is the center unit vector and a[e], b[e] are consecutive boundary unit vectors. L[e] = R * atan2(length(cross(a[e], b[e])), dot(a[e], b[e])); P = sum(e) L[e]; A = 2*R^2 * sum(e) abs(atan2(dot(c,cross(a[e],b[e])), 1+dot(a[e],b[e])+dot(b[e],c)+dot(c,a[e]))). R is the WGS84 authalic radius in the selected meters/kilometers unit. Single-face hexagons evaluate equivalent gnomonic expressions using integer lattice offsets to avoid cancellation; pentagons and face-crossing cells use f32 unit vectors directly. Totals use all boundary edges even if edgeLengths storage is truncated. Invalid cells give zero.',
    symbols: [
      {id: 'edgeLength', role: 'output', binding: 'wgsl:edgeLengthsOut'},
      {id: 'perimeter', role: 'output', binding: 'wgsl:perimetersOut'},
      {id: 'area', role: 'output', binding: 'wgsl:areasOut'},
      {
        id: 'radius',
        role: 'parameter',
        label: 'Authalic radius in selected units',
        binding: 'wgsl:EARTH_RADIUS'
      },
      {
        id: 'first',
        role: 'intermediate',
        label: 'First decoded boundary unit vector',
        binding: 'wgsl:a'
      },
      {
        id: 'second',
        role: 'intermediate',
        label: 'Next decoded boundary unit vector',
        binding: 'wgsl:b'
      },
      {id: 'center', role: 'intermediate', binding: 'wgsl:center'},
      {id: 'edge', role: 'index'}
    ]
  },
  compare: {
    id: 's3.cell-table-compare',
    derivation: 'curated',
    tex: String.raw`\begin{aligned}\term{delta}{\delta}&=\term{decode}{D}(\term{afterInteger}{A}-\term{beforeInteger}{B})/\term{scale}{s},\quad \term{ratio}{r}=\term{after}{a}/\term{before}{b},\quad \term{percent}{p}=100\term{delta}{\delta}/\term{before}{b}\\\term{score}{z}&=\begin{cases}\term{delta}{\delta}/\sqrt{\term{before}{b}+\term{after}{a}}&\text{Poisson}\\(\term{normalizedDelta}{d}-\term{mean}{\mu})/\term{deviation}{\sigma}&\text{standardized}\end{cases},\quad \term{normalizedDelta}{d}=\term{delta}{\delta}2^{-\term{normalizationExponent}{e}}\end{aligned}`,
    ascii:
      'On retained union rows, A/B are after/before signed integer measures (zero when absent), D rounds the full integer magnitude once to nearest f32 with ties to even and applies its sign, and s is sumScale for sums or 1 for counts. a=D(A)/s, b=D(B)/s; delta=D(A-B)/s, with exact integer subtraction even outside the signed 64-bit range; ratio=a/b and percentChange=100*delta/b (both NaN for b=0). Poisson z=delta/sqrt(b+a), zero when both measures are zero and NaN for other nonpositive denominators. Standardized z=(d-mu)/sigma, zero for sigma=0; d=delta*2^-e uses one common exponent from the maximum absolute retained finite delta. The normalized mean mu and population sigma are reduced in fixed order over retained rows, not dropped rows, avoiding overflow of squared deltas. Empty tail derived values are NaN. Final overflow reports only union capacity drops; input overflow and candidateOverflow propagate as candidateOverflow, making requiredCount a lower bound on the full union.',
    symbols: [
      {id: 'delta', role: 'output', binding: 'wgsl:deltaOut'},
      {id: 'decode', role: 'intermediate', binding: 'wgsl:difference'},
      {id: 'afterInteger', role: 'input', binding: 'wgsl:afterMeasure'},
      {id: 'beforeInteger', role: 'input', binding: 'wgsl:beforeMeasure'},
      {
        id: 'scale',
        role: 'parameter',
        label: 'sumScale for sums, 1 for counts',
        binding: 'wgsl:SUM_SCALE'
      },
      {id: 'ratio', role: 'output', binding: 'wgsl:ratioOut'},
      {id: 'percent', role: 'output', binding: 'wgsl:percentOut'},
      {id: 'after', role: 'intermediate', binding: 'wgsl:afterValues'},
      {id: 'before', role: 'intermediate', binding: 'wgsl:beforeValues'},
      {id: 'score', role: 'output', binding: 'wgsl:zScoreOut'},
      {id: 'normalizedDelta', role: 'intermediate', binding: 'wgsl:normalizedDelta'},
      {id: 'normalizationExponent', role: 'intermediate', binding: 'wgsl:normalizationExponent'},
      {id: 'mean', role: 'intermediate', binding: 'wgsl:mean'},
      {id: 'deviation', role: 'intermediate', binding: 'wgsl:deviation'}
    ]
  }
} as const satisfies Readonly<Record<string, GPUComputationFormulaRef>>;
