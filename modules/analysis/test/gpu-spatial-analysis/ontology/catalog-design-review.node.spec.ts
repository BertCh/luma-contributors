// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {expect, it} from 'vitest';
import {entries as splatEntries} from '../../../../../website/src/catalog/entries/splat-analysis';
import {entries as regressionEntries} from '../../../../../website/src/catalog/entries/regression-weights';
import {entries as terrainEntries} from '../../../../../website/src/catalog/entries/terrain-hydrology-flow';
import {entries as dataframeEntries} from '../../../../../website/src/catalog/entries/dataframe-pointcloud-records';
import {entries as rasterEmbeddingEntries} from '../../../../../website/src/catalog/entries/raster-embeddings-flow';
import {
  GPU_SPATIAL_ANALYSIS_OPERATORS,
  getGPUAnalysisCapabilityCatalog,
  getGPUAnalysisOperator,
  getGPUAnalysisOperatorCatalog,
  getGPUAnalysisOperatorForms,
  queryGPUAnalysisOperators,
  type GPUSpatialAnalysisStatusKind
} from '../../../src/gpu-spatial-analysis/ontology/index';

it('records the scene input exactly for ray-maximum splat depth variance', () => {
  const operator = getGPUAnalysisOperator('GPUSplatDepthVariance')!;
  expect(operator.inputs).toEqual(['splat-frame', 'splat-scene', 'parameters']);
  expect(operator.summary).toContain('scene is required exactly in ray-maximum mode');
});

it('lists class-count-bounded breaks while retaining source-sized classification as a family bound', () => {
  const operator = getGPUAnalysisOperator('GPUClassBreaks')!;
  expect(operator.cardinality).toBe('capacity-bounded');
  expect(
    getGPUAnalysisCapabilityCatalog().find(family => family.id === operator.primaryCapability)
      ?.outputBound
  ).toBe('source-sized');
});

it('lists the fitting helpers as attribute producers', () => {
  for (const exportName of [
    'GPUFittingGradientSums',
    'GPUAdamStep',
    'GPUFittingMinibatchOrder',
    'GPUFittingCoordinateEncoder'
  ]) {
    expect(getGPUAnalysisOperator(exportName)?.outputs, exportName).toEqual(['attributes']);
  }
  expect(
    getGPUAnalysisCapabilityCatalog().find(family => family.id === 'model-fitting-kernels')?.outputs
  ).toEqual(['attributes']);
});

it('documents the optional dense network backward outputs', () => {
  const entry = regressionEntries.find(({id}) => id === 'dense-network');
  expect(entry?.outputs).toEqual(
    expect.arrayContaining([
      expect.objectContaining({
        name: 'backward.parameterGradients',
        description: 'Packed model gradients in either backward mode.'
      }),
      expect.objectContaining({
        name: 'backward.inputGradients',
        description: 'Packed input gradients in either backward mode.'
      }),
      expect.objectContaining({
        name: 'backward.meanLoss',
        description: 'Scalar mean loss in supervised backward mode only.'
      })
    ])
  );
});

it('records the training color space and point queries for splat view color', () => {
  const operator = getGPUAnalysisOperator('GPUSplatViewColor');
  expect(operator?.summary).toContain('training color space');
  expect(operator?.inputs).toEqual(['points', 'attributes', 'parameters']);
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'splat-view-color')?.inputs
  ).toEqual(['points', 'attributes', 'parameters']);
  expect(queryGPUAnalysisOperators({input: 'points', output: 'attributes'})).toContain(operator);
  const entry = splatEntries.find(({id}) => id === 'splat-view-color');
  expect(entry?.summary).toContain('training color space');
  expect(entry?.outputs.find(({name}) => name === 'colors')?.description).toContain(
    'training color space'
  );
  const section = readFileSync(
    new URL('../../../../../docs/api/splat-analysis.md', import.meta.url),
    'utf8'
  )
    .split(/^#{2,3} .*GPUSplatViewColor.*$/m)[1]
    ?.split(/^#{2,3} /m)[0];
  expect(section).toContain('training color space');
  expect(section).toContain('((c + 0.055) / 1.055)^2.4');
});

it('registers dense evaluation as a core fitting helper with audited completion', () => {
  const identity = {
    exportName: 'GPUDenseNetwork',
    package: '@luma-contributors/analysis/analysis-core'
  } as const;
  expect(getGPUAnalysisOperator(identity)).toMatchObject({
    primaryCapability: 'model-fitting-kernels',
    role: 'helper',
    tier: 'scale',
    coordinateModels: ['none'],
    inputs: ['attributes', 'parameters'],
    status: ['complete'],
    readback: 'none'
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(family => family.id === 'model-fitting-kernels')
      ?.operators
  ).toContain(identity.exportName);
});

it('registers all nine neural helper kernels and binds one website entry to the facade', () => {
  const capability = getGPUAnalysisCapabilityCatalog().find(
    ({id}) => id === 'neural-compute-kernels'
  );
  expect(capability).toMatchObject({stage: 'infer', outputBound: 'fixed-sized'});
  expect(capability?.operators).toHaveLength(9);

  const packageName = '@luma-contributors/analysis/analysis-core';
  for (const exportName of capability!.operators) {
    expect(getGPUAnalysisOperator({package: packageName, exportName})).toMatchObject({
      primaryCapability: 'neural-compute-kernels',
      role: 'helper',
      tier: 'scale',
      coordinateModels: ['none'],
      cardinality: 'fixed-sized',
      status: ['complete'],
      readback: 'none'
    });
  }

  const entries = regressionEntries.filter(({symbol}) => capability?.operators.includes(symbol));
  expect(entries).toHaveLength(1);
  expect(entries[0]).toMatchObject({
    id: 'neural-kernel-set',
    symbol: 'GPUNeuralKernelSet',
    importPath: packageName
  });
});

it('documents Galileo checkpoint inputs, patch embeddings and the pooling limit', () => {
  const entry = rasterEmbeddingEntries.find(({id}) => id === 'raster-galileo-encoder');
  expect(entry).toMatchObject({
    symbol: 'GPURasterGalileoEncoder',
    importPath: '@luma-contributors/analysis/raster-analysis',
    reference: 'api/gpu-raster/raster-embeddings'
  });
  expect(entry?.params.map(({name}) => name)).toEqual(
    expect.arrayContaining(['model', 'patchSize', 'timeCount', 'weights'])
  );
  expect(entry?.outputs.map(({name}) => name)).toEqual(['patches', 'pixels', 'status']);
  expect(entry?.preview.caption).toContain('illustrative weights');
  expect(entry?.interpretation?.cautions).toContainEqual({
    text: 'A patch is invalid if a float32 channel sum overflows before averaging.'
  });
});
it('binds global sensitivity to the dataframe entry and documents precision limits', () => {
  const identity = {
    exportName: 'GPUSensitivityIndices',
    package: '@luma-contributors/analysis/dataframe-analysis'
  } as const;
  expect(getGPUAnalysisOperator(identity)).toMatchObject({
    primaryCapability: 'dataframe-sensitivity-indices',
    tier: 'scale',
    limitation: expect.stringContaining('Extreme response magnitudes'),
    evidence: {documentation: 'docs/api/gpu-dataframe-analysis.md'}
  });
  expect(dataframeEntries.filter(({symbol}) => symbol === identity.exportName)).toEqual([
    expect.objectContaining({
      id: 'sensitivity-indices',
      importPath: identity.package,
      reference: 'api/gpu-dataframe-analysis'
    })
  ]);
});

it('links ring assembly evidence to polygon shell group provenance', () => {
  const {evidence, limitation} = getGPUAnalysisOperator('GPUSegmentRingAssembly')!;
  expect(evidence.contract).toBe('GPUSegmentRingAssemblyOutput');
  expect(limitation).toContain(
    "Optional polygons.shellGroups holds each polygon's shell input group."
  );
  expect(evidence.status).toBe('proven');
  expect(evidence.tests).toBe(
    'modules/analysis/test/gpu-spatial-analysis/ring-assembly/ring-output-oracles.spec.ts'
  );
  expect(evidence.documentation).toBe('docs/api/gpu-spatial-analysis/operators-cells.md');
});

it('publishes the separate fusion and mesh status fields', () => {
  const fusion = getGPUAnalysisOperator('GPUSplatTSDFFusion')!;
  expect(fusion.status).toEqual([
    'candidateOverflow',
    'complete',
    'count',
    'invalidParameters',
    'nonfiniteDepthCount',
    'precisionCullCount'
  ]);
  expect(fusion.limitation).toContain(
    'Invalid live fusion settings set invalidParameters and preserve the voxel fields.'
  );
  expect(fusion.limitation).toContain('certifies only the current integration submission');

  const mesh = getGPUAnalysisOperator('GPUSplatToMesh')!;
  expect(mesh.status).toEqual([
    'approximation',
    'candidateOverflow',
    'complete',
    'count',
    'overflow',
    'precisionCullCount',
    'requiredCount',
    'unresolvedCount'
  ]);
  expect(mesh.summary).toContain(
    'Reports field capacity loss, projection precision culls, approximation, unresolved work, and extraction completeness separately.'
  );
});

it('finds all six splat producers by their projection precision status', () => {
  const packageName = '@luma-contributors/analysis/splat-analysis';
  const matches = queryGPUAnalysisOperators({package: packageName, status: 'precisionCullCount'});
  expect(matches.map(({exportName}) => exportName).sort()).toEqual([
    'GPUSplatCoverage',
    'GPUSplatDepth',
    'GPUSplatFeatureLifting',
    'GPUSplatFrame',
    'GPUSplatTSDFFusion',
    'GPUSplatToMesh'
  ]);
});

it('links the integer64 aggregate to the GPU oracle', () => {
  expect(getGPUAnalysisOperator('aggregateInteger64OnGpu')?.evidence.tests).toBe(
    'modules/analysis/test/dataframe-analysis/column-profile/wide-numeric-contract.spec.ts'
  );
});

it('describes the bounded heap and links the alternative routes contract', () => {
  const operator = getGPUAnalysisOperator('GPUAlternativeRoutes')!;
  const nodeBound = operator.limits?.find(limit => limit.name === 'nodeCount');
  expect(nodeBound?.reason).toContain('storage-buffer min heap');
  expect(nodeBound?.reason).toContain('stops after routeCount destinations');
  expect(operator.limits?.find(limit => limit.name === 'routeCount')?.reason).toBe(
    'Bounds the retained routes written per query.'
  );
  expect(operator.evidence.documentation).toBe('docs/api/gpu-network/alternative-routes.md');
});

it('describes height interpolation and all three ICP metrics in the catalog and class comment', () => {
  const height = getGPUAnalysisOperator('GPUPointCloudHeight')!.summary;
  expect(height).toContain('bilinear sampling or inverse-distance weighting');
  expect(height).toContain('preserving negative heights');
  const icp = getGPUAnalysisOperator('GPUPointCloudICP')!.summary;
  expect(icp).toContain('point-to-point, point-to-plane and covariance-weighted generalized');
  expect(icp).toContain('Euclidean distance rejection');
  const source = readFileSync(
    'modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-icp.ts',
    'utf8'
  );
  const classComment = source.slice(0, source.indexOf('export class GPUPointCloudICP'));
  const openingSentence = classComment
    .slice(classComment.lastIndexOf('/**') + 3)
    .replace(/^\s*\* ?/gm, '')
    .replace(/\s+/g, ' ')
    .trim()
    .match(/^[^.]+\./)?.[0];
  expect(openingSentence).toBe(icp);
});

it('points directly to the track-similarity and chunked-weights contracts', () => {
  expect(getGPUAnalysisOperator('GPUTrackSimilaritySearch')?.evidence.documentation).toBe(
    'docs/api/gpu-spatial-analysis/track-similarity-measures.md'
  );
  for (const exportName of [
    'GPUChunkedSpatialWeightsAlgebra',
    'GPUChunkedSpatialWeightsTransform',
    'GPUChunkedSpatialWeightsTranspose',
    'GPUChunkedSpatialWeightsValidation'
  ]) {
    expect(getGPUAnalysisOperator(exportName)?.evidence.documentation, exportName).toBe(
      'docs/api/gpu-spatial-analysis/operators-weights.md'
    );
  }
});

it('discovers permutation status at the scopes that publish each field', () => {
  const packageName = '@luma-contributors/analysis/gpu-spatial-analysis';
  const localOperators = [
    'GPULocalPermutationTest',
    'GPULOSHResidualPermutationTest',
    'GPUQuantileLISA',
    'GPUSpaceTimeLocalMoran'
  ];
  const directOperators = ['GPUGlobalPermutationTest', ...localOperators];
  const hotSpotRecipe = 'addHotSpotAnalysisRecipe';
  const allOperators = [...directOperators, hotSpotRecipe, 'addRateClusterMapRecipe'];
  const cases = [
    ['overflow', allOperators],
    ['candidateOverflow', allOperators],
    ['complete', allOperators],
    ['invalidCount', [...directOperators, hotSpotRecipe]],
    ['weightsOverflow', allOperators],
    ['invalidInput', allOperators],
    ['neighborOverflow', localOperators],
    ['ineligibleCount', [...localOperators, hotSpotRecipe, 'addRateClusterMapRecipe']]
  ] as const satisfies readonly (readonly [GPUSpatialAnalysisStatusKind, readonly string[]])[];

  for (const [status, expected] of cases) {
    const matches = queryGPUAnalysisOperators({package: packageName, status})
      .map(record => record.exportName)
      .filter(exportName => allOperators.includes(exportName));
    expect(matches.sort(), status).toEqual([...expected].sort());
  }
});

it('counts tier evidence across the two registration paths and keeps audited tiers', () => {
  expect(
    GPU_SPATIAL_ANALYSIS_OPERATORS.filter(operator => operator.tier === 'unknown')
  ).toHaveLength(244);
  // Spatial perception adds 33 scale and seven reference entries, including the query helper.
  // Phase-resolving nearshore waves add one scale entry.
  // Hydroclimate, river hydraulics, water optics, local landscape windows and InSAR.
  expect(queryGPUAnalysisOperators({tier: 'scale', includeHelpers: true})).toHaveLength(
    408 + 18 + 6 + 6 + 4 + 6
  );
  expect(queryGPUAnalysisOperators({tier: 'reference', includeHelpers: true})).toHaveLength(114);
  expect(queryGPUAnalysisOperators({tier: 'unknown', includeHelpers: true})).toHaveLength(514);
  expect(getGPUAnalysisOperator('GPUTrajectoryHampel')?.tier).toBe('unknown');
  expect(getGPUAnalysisOperator('GPUHDBSCAN')?.tier).toBe('scale');
  expect(getGPUAnalysisOperator('GPUPredictionReconciliation')?.tier).toBe('scale');
  expect(getGPUAnalysisOperator('GPUPolygonOverlayWithMembership')?.tier).toBe('scale');
  expect(getGPUAnalysisOperator('GPUAntimeridianLineCut')?.tier).toBe('scale');
});

it('publishes unspecified per-operator size without changing published coordinate models', () => {
  const operators = getGPUAnalysisOperatorCatalog();
  expect(operators.filter(operator => operator.cardinality === 'unspecified')).toHaveLength(459);
  expect(getGPUAnalysisOperator('GPUForestInference')).toMatchObject({
    cardinality: 'unspecified',
    coordinateModels: ['none', 'grid']
  });
  expect(getGPUAnalysisOperator('GPUTrackSimilaritySearch')?.coordinateModels).toEqual(['planar']);
  expect(
    operators.filter(operator => operator.coordinateModels.includes('unspecified'))
  ).toHaveLength(148);
  expect(
    getGPUAnalysisCapabilityCatalog().find(
      family => family.id === 'trajectory-estimation-and-search'
    )?.coordinateModels
  ).toEqual(['planar']);
});

it('walks from the primary raster region graph to the tiled builder and its stages', () => {
  const identity = {
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPURasterRegionGraph'
  } as const;
  const forms = getGPUAnalysisOperatorForms(identity);
  expect(forms).toBe(getGPUAnalysisOperator(identity)?.forms);
  const builder = forms?.variants?.find(form => form.relationship === 'tiled-builder');
  expect(builder?.exportName).toBe('addRasterRegionGraphTiles');
  expect(builder).toBeDefined();
  const builderForms = getGPUAnalysisOperatorForms(builder!);
  expect(builderForms?.contract).toBe(builder?.contract);
  expect(builderForms?.recipeStages).toEqual([{...identity, appliesWhen: 'always'}]);
  expect(builderForms?.contractNotes?.join('\n')).toContain('assembly');
  expect(Object.isFrozen(builderForms?.recipeStages)).toBe(true);
  expect(
    getGPUAnalysisOperatorForms({
      package: '@luma-contributors/analysis/gpu-spatial-analysis',
      exportName: builder!.exportName
    })
  ).toBeUndefined();
});

it('looks up CPU, GPU, array and prepared forms by qualified identity', () => {
  const spatial = '@luma-contributors/analysis/gpu-spatial-analysis';
  const forms = getGPUAnalysisOperatorForms({package: spatial, exportName: 'GPUMaxPRegions'})!;
  const array = forms.arrays?.find(form => form.exportName === 'computeMaxPRegionsOnCPU');
  expect(array?.signature).toContain('CPUMaxPRegionsResult & {evidence: Uint32Array}');
  expect(array?.contract?.signature).toBe(`export ${array?.signature}`);
  for (const form of [forms.cpu, forms.gpu, array]) {
    expect(form).toBeDefined();
    const details = getGPUAnalysisOperatorForms(form!);
    expect(details?.contract?.signature).toBe(form?.contract?.signature);
    expect(details?.contract?.signature).toBeTruthy();
  }
  const prepared = getGPUAnalysisOperatorForms({
    package: spatial,
    exportName: 'GPUSpatialJoinPrepared'
  });
  expect(prepared?.contract?.signature).toContain('GPUSpatialJoinPrepared');
});

it('describes format binding, captured options and status validation on qualified forms', () => {
  const spatial = '@luma-contributors/analysis/gpu-spatial-analysis';
  const terrain = '@luma-contributors/analysis/gpu-terrain';
  const network = '@luma-contributors/analysis/gpu-network';
  for (const backend of ['CPU', 'GPU']) {
    const neighborhood = getGPUAnalysisOperatorForms({
      package: spatial,
      exportName: `${backend}NeighborhoodSummaryOperation`
    })?.contract;
    expect(neighborhood?.optionHandling).toContain(
      'Omitted valuesFormat uses the bound float32 or uint32 vector format. An explicit valuesFormat must match the bound vector.'
    );

    const projection = getGPUAnalysisOperatorForms({
      package: spatial,
      exportName: `${backend}LocalFrameProjectionOperation`
    })?.contract;
    expect(projection?.defaults).toContain('positionsFormat defaults to float32x2.');
    expect(JSON.stringify(projection?.optionHandling)).toContain(
      'captures its frame reference, bounds, row count, tolerance and graph value names'
    );

    const streamOrder = getGPUAnalysisOperatorForms({
      package: terrain,
      exportName: `${backend}TerrainStreamOrderOperation`
    })?.contract;
    expect(streamOrder?.optionHandling).toContain(
      'output accepts streamOrder and status. output.status accepts converged, iterationLimitReached and iterationCount. Both maps reject unknown enumerable keys at construction.'
    );
    expect(
      JSON.stringify(backend === 'CPU' ? streamOrder?.limits : streamOrder?.defaults)
    ).toContain(backend === 'CPU' ? 'captured.maximumIterations' : 'captured.output.status');

    const louvain = getGPUAnalysisOperatorForms({
      package: network,
      exportName: `${backend}NetworkLouvainOperation`
    })?.contract;
    expect(louvain?.defaults).toContain(
      'maximumLevels defaults to 8 and maximumIterations defaults to 16.'
    );
    expect(JSON.stringify(louvain?.optionHandling)).toContain('determine the trace length');
  }
  expect(
    JSON.stringify(
      getGPUAnalysisOperatorForms({package: spatial, exportName: 'GPUNeighborhoodSummaryOperation'})
        ?.contract?.limits
    )
  ).toContain('VALUES_FORMATS.includes(props.valuesFormat)');
  expect(
    JSON.stringify(
      getGPUAnalysisOperatorForms({
        package: spatial,
        exportName: 'GPULocalFrameProjectionOperation'
      })?.contract?.limits
    )
  ).toContain('positionsFormat must be float32x2 or uint32x4');
  const alignment = getGPUAnalysisOperatorForms({
    package: spatial,
    exportName: 'CPUPopulationSupportAlignmentOperation'
  })?.contract;
  expect(alignment?.defaults).toContain("captured.id ?? 'population-support-alignment'");
  expect(JSON.stringify(alignment?.limits)).toContain('targetIds.length === targetCount');
  expect(
    getGPUAnalysisOperatorForms({package: network, exportName: 'computeNetworkLouvainOnCPU'})
      ?.contract?.limits
  ).toContain('Supply exactly one of weights or topology.');
});

it('binds the vegetation model to one terrain page and documents its closed boundaries', () => {
  const exportName = 'GPUVegetationStandModel';
  const packageName = '@luma-contributors/analysis/gpu-terrain';
  expect(getGPUAnalysisOperator({exportName, package: packageName})).toMatchObject({
    primaryCapability: 'vegetation-stand-model',
    limitation: expect.stringContaining('closed tile boundaries'),
    evidence: {documentation: 'docs/api/gpu-terrain/terrain-processing.md'}
  });
  expect(terrainEntries.filter(({symbol}) => symbol === exportName)).toEqual([
    expect.objectContaining({
      id: 'vegetation-stand-model',
      importPath: packageName,
      reference: 'api/gpu-terrain/terrain-processing',
      explanation: expect.stringContaining('closed tile boundaries')
    })
  ]);
});
