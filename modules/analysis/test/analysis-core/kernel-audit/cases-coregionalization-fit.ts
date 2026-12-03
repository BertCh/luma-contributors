// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCoregionalizationFit,
  type GPUCoregionalizationFitProps
} from '../../../src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

/** Maximum reference-tier shape; all named status ports wired. */
export function createCoregionalizationAuditProps(
  {view}: KernelAuditContext,
  layout?: GPUCoregionalizationFitProps['layout']
): GPUCoregionalizationFitProps {
  const variableCount = layout === 'extended' ? 8 : 4;
  const structureCount = layout === 'extended' ? 8 : 4;
  const binCount = 256;
  const triangleLength = (variableCount * (variableCount + 1)) / 2;
  const matrixLength = structureCount * variableCount ** 2;
  return {
    layout,
    variableCount,
    structureCount,
    maximumIterations: 1024,
    distances: view('float32', binCount),
    semivariances: view('float32', binCount * triangleLength),
    pairCounts: view('uint32', binCount),
    parameters: view('float32', 1 + 4 * structureCount),
    output: {
      matrices: view('float32', matrixLength),
      loadings: view('float32', matrixLength),
      diagnostics: view('float32x4', 1),
      status: {
        validity: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  };
}
export const COREGIONALIZATION_FIT_AUDIT_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUCoregionalizationFit',
    name: 'four variables, four structures, 256 bins and 1024 sweeps',
    build(context) {
      context.graph.add(
        context.construct(GPUCoregionalizationFit, createCoregionalizationAuditProps(context))
      );
    }
  },
  {
    exportName: 'GPUCoregionalizationFit',
    name: 'extended layout with eight variables, eight structures, 256 bins and 1024 sweeps',
    build(context) {
      context.graph.add(
        context.construct(
          GPUCoregionalizationFit,
          createCoregionalizationAuditProps(context, 'extended')
        )
      );
    }
  }
];

// Above-limit companions are rejected before any kernel is declared.
for (const [property, maximum] of [
  ['variableCount', 4],
  ['structureCount', 4],
  ['maximumIterations', 1024],
  ['distances.length', 256]
] as const) {
  COREGIONALIZATION_FIT_AUDIT_CASES.push({
    exportName: 'GPUCoregionalizationFit',
    name: `${property}-above-maximum`,
    build(context) {
      const props = createCoregionalizationAuditProps(context);
      context.graph.add(
        context.construct(GPUCoregionalizationFit, {
          ...props,
          ...(property === 'distances.length'
            ? {distances: context.view('float32', maximum + 1)}
            : {[property]: maximum + 1})
        })
      );
    }
  });
}

for (const property of ['variableCount', 'structureCount'] as const) {
  COREGIONALIZATION_FIT_AUDIT_CASES.push({
    exportName: 'GPUCoregionalizationFit',
    name: `extended-${property}-above-maximum`,
    build(context) {
      context.graph.add(
        context.construct(GPUCoregionalizationFit, {
          ...createCoregionalizationAuditProps(context, 'extended'),
          [property]: 9
        })
      );
    }
  });
}
