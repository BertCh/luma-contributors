// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  getGPUAnalysisOperator,
  getGPUAnalysisOperatorForms,
  queryGPUAnalysisOperators
} from '../../../src/gpu-spatial-analysis/ontology/all-entry-points/analysis-operator-catalog';
import {
  getGPUSpatialAnalysisOperator,
  queryGPUSpatialAnalysisOperators
} from '../../../src/gpu-spatial-analysis/ontology/spatial-analysis-operators';

const SPATIAL = '@luma-contributors/analysis/gpu-spatial-analysis' as const;

it('discovers the interpolation diagnostics recipe by the statuses its stages expose', () => {
  const spatial = getGPUSpatialAnalysisOperator('addInterpolationDiagnosticsRecipe');
  const all = getGPUAnalysisOperator('addInterpolationDiagnosticsRecipe');
  expect(spatial?.status).toEqual(['invalidCount', 'unresolvedCount']);
  for (const status of ['invalidCount', 'unresolvedCount'] as const) {
    expect(queryGPUSpatialAnalysisOperators({status})).toContain(spatial);
    expect(queryGPUAnalysisOperators({status})).toContain(all);
  }
  expect(queryGPUSpatialAnalysisOperators({status: 'overflow'})).not.toContain(spatial);
  expect(queryGPUAnalysisOperators({status: 'overflow'})).not.toContain(all);
});

it('publishes the concrete recipe result types in the recipe signatures', () => {
  const interpolation = getGPUAnalysisOperatorForms({
    package: SPATIAL,
    exportName: 'addInterpolationDiagnosticsRecipe'
  })?.contractNotes?.join(' ');
  expect(interpolation).toContain('GPUInterpolationDiagnosticsRecipeIntermediates');
  expect(interpolation).toContain("stage: 'kriging'");
  expect(interpolation).toContain("stage: 'validation-summary'");
  expect(interpolation).toContain('ReturnType<typeof addInterpolationDiagnosticsRecipe>');
  expect(interpolation).not.toContain('GPURecipeResult<GPUInterpolationDiagnosticsOutput>');
  const surface = getGPUAnalysisOperatorForms({
    package: SPATIAL,
    exportName: 'addSurfacePreparationRecipe'
  })?.contractNotes?.join(' ');
  expect(surface).toContain(
    'GPURecipeResult<GPUSurfacePreparationOutput, GPUSurfacePreparationRecipeIntermediates>'
  );
  expect(surface).toContain("band: GPURasterBufferBand<'float32'>");
});

it('states that the isolines grid affine places every vertex', () => {
  const contract = getGPUAnalysisOperatorForms({
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPUIsolines'
  })?.contract;
  const text = JSON.stringify(contract);
  expect(text).not.toContain('not used for placement');
  expect(text).toContain('per-frame grid affine');
  expect(text).toContain('area pixels add one half to each index');
  expect(text).toContain('Do not apply the grid transform again');
});

function getFormText(exportName: string): string {
  return JSON.stringify(getGPUAnalysisOperatorForms({package: SPATIAL, exportName}));
}

it('describes the lag ML stationarity rejection as D3 publishes it', () => {
  const text = getFormText('GPUSpatialLagMaximumLikelihood');
  expect(text).not.toContain('A finite rejected iterate is published');
  expect(text).toContain('A rejected stationarity candidate returns status 3 and converged 0');
  expect(text).toContain('residuals and trace diagnostics survive');
});

it('describes the CPU constrained Delaunay flip budget as honoured', () => {
  const text = getFormText('GPUConstrainedDelaunayTriangulation');
  expect(text).not.toContain('maximumFlips is ignored');
  expect(text).toContain('When maximumFlips is supplied');
  const cpu = JSON.stringify(
    getGPUAnalysisOperatorForms({
      package: SPATIAL,
      exportName: 'computeConstrainedDelaunayTriangulationOnCPU'
    })
  );
  expect(cpu).not.toContain('maximumFlips is ignored');
});

it('states that a failed NNDM design publishes zero radii on both paths', () => {
  const text = getFormText('GPUSpatialCrossValidation');
  expect(text).toContain('A failed NNDM design publishes zero radii on both the CPU and GPU paths');
  expect(text).not.toContain('retain radii from an earlier successful run');
});

it('describes the segregation decomposition randomization routes', () => {
  const summary = getGPUAnalysisOperator('addSegregationDecompositionRecipe')?.summary;
  expect(summary).not.toContain('without randomization inference');
  const notes = getFormText('addSegregationDecompositionRecipe');
  for (const text of [summary, notes]) {
    expect(text).toContain('{replicates, seed}');
    expect(text).toContain('{replicates, swaps}');
    expect(text).toContain('provenance.randomization.source');
  }
});
