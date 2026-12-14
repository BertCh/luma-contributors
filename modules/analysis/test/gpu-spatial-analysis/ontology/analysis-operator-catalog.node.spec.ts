// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {
  createTransientView,
  GPUCommandGraph,
  gpuCommandGraphContribution
} from '@luma.gl/graph/api';
import {CPUAnalysisOperation} from '@luma-contributors/analysis/analysis-core';
import typescript from 'typescript';
import {expect, it} from 'vitest';
import {getRepositoryCompilerOptions} from '../../analysis-core/doc-program';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import * as analysis from '../../../src/index';
import * as analysisCore from '../../../src/analysis-core/index';
import * as computationRecord from '../../../src/computation-record/index';
import * as dataframeAnalysis from '../../../src/dataframe-analysis/index';
import * as geospatialAnalysis from '../../../src/geospatial-analysis/index';
import * as gpuNetwork from '../../../src/gpu-network/index';
import * as gpuSpatialAnalysis from '../../../src/gpu-spatial-analysis/index';
import * as ontology from '../../../src/gpu-spatial-analysis/ontology/index';
import * as gpuTerrain from '../../../src/gpu-terrain/index';
import * as pointcloudAnalysis from '../../../src/pointcloud-analysis/index';
import * as splatAnalysis from '../../../src/splat-analysis/index';
import {PROJECTION_MAXIMUM_CAMERA_GRADIENT_MAGNITUDE} from '../../../src/splat-analysis/training/projection/splat-training-projection-parameters';
import * as rasterAnalysis from '../../../src/raster-analysis/index';
import * as inverseProblemTesting from '../../../src/testing/inverse-problem/index';
import {
  REUSED_ANALYSIS_OPERATORS,
  GPU_SPATIAL_ANALYSIS_AUDIT,
  GPU_SPATIAL_ANALYSIS_CAPABILITIES,
  GPU_SPATIAL_ANALYSIS_OPERATORS,
  getGPUAnalysisCapabilityCatalog,
  getGPUAnalysisOperator,
  getGPUAnalysisOperatorCatalog,
  getGPUAnalysisOperatorForms,
  queryGPUAnalysisOperators,
  queryGPUSpatialAnalysisOperators
} from '../../../src/gpu-spatial-analysis/ontology/index';
import type {GPUAnalysisPackage} from '../../../src/gpu-spatial-analysis/ontology/index';
import {FITTING_KERNEL_OPERATORS} from '../../../src/gpu-spatial-analysis/ontology/fitting-kernel-catalog';
import {SPATIOTEMPORAL_REVIEW_OPERATORS} from '../../../src/gpu-spatial-analysis/ontology/spatiotemporal-review-catalog';
import {describeOutputs, searchGPUAnalysisTasks} from '@luma-contributors/analysis/catalog';

it.each([
  ['planar', {coordinateSpace: 'planar', metric: 'native'}, true],
  ['spherical', {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}, true],
  ['ellipsoidal', {coordinateSpace: 'longitude-latitude', metric: 'ellipsoidal'}, false]
] as const)('matches GPUPointBuffer constructor admission for %s coordinates', (model, spatialContext, accepted) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      points: createTransientView(graph, 'points', 'float32x2', 1),
      offsets: createTransientView(graph, 'offsets', 'float32x2', 3),
      parameters: createTransientView(graph, 'parameters', 'float32', 2),
      verticesPerRing: 3,
      spatialContext
    };
    if (accepted) {
      expect(() => new geospatialAnalysis.GPUPointBuffer(props)).not.toThrow();
    } else {
      expect(() => new geospatialAnalysis.GPUPointBuffer(props)).toThrow(/great-circle metric/);
    }
    const matches = queryGPUAnalysisOperators({
      primaryCapability: 'geospatial-transformation',
      coordinateModel: model
    });
    expect(matches.some(operator => operator.exportName === 'GPUPointBuffer')).toBe(accepted);
  } finally {
    device.destroy();
  }
});

it('registers certified decisions with GPU deferral and caller-owned rechecking', () => {
  const identity = {
    package: '@luma-contributors/analysis/analysis-core',
    exportName: 'GPUCertifiedDecision'
  } as const;
  expect(getGPUAnalysisOperator(identity)).toMatchObject({
    primaryCapability: 'certified-decision',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'robust-exact',
    deterministic: 'unspecified',
    status: ['count', 'requiredCount', 'overflow', 'unresolvedCount', 'complete'],
    readback: 'none',
    tier: 'scale'
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'certified-decision')
  ).toMatchObject({
    outputBound: 'mixed',
    operators: ['GPUCertifiedDecision']
  });
});
it('browses all geospatial transformation models without widening the datum transform record', () => {
  expect(
    getGPUAnalysisCapabilityCatalog().find(
      capability => capability.id === 'geospatial-transformation'
    )?.coordinateModels
  ).toEqual(['ellipsoidal', 'planar', 'spherical']);
  expect(
    getGPUAnalysisOperator({
      package: '@luma-contributors/analysis/geospatial-analysis',
      exportName: 'GPUDatumGridTransform'
    })?.coordinateModels
  ).toEqual(['ellipsoidal', 'planar']);
});

it('registers GeoParquet row-group decoding as a geospatial preparation operator', () => {
  const identity = {
    package: '@luma-contributors/analysis/geospatial-analysis',
    exportName: 'GPUGeoParquetTable'
  } as const;
  expect(getGPUAnalysisOperator(identity)).toMatchObject({
    primaryCapability: 'geoparquet-ingestion',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    tier: 'scale',
    readback: 'none'
  });
});

it('links the advanced spatial models opportunity to shipped SUR and probit operators', () => {
  const opportunity = getGPUAnalysisCapabilityCatalog().find(
    capability => capability.id === 'advanced-spatial-models'
  );
  const shipped = ['GPUSeeminglyUnrelatedRegression', 'GPUProbitRegression'];
  for (const exportName of shipped) {
    expect(getGPUAnalysisOperator(exportName)?.primaryCapability).toBe(
      'spatial-inference-and-validation'
    );
  }
  expect(opportunity?.relatedCapabilities).toContain('spatial-inference-and-validation');
  expect(opportunity?.operators).toEqual([]);
  expect(opportunity?.summary).toContain('small-sample SUR inference');
  expect(opportunity?.summary).toContain('constrained spatial maximum-likelihood probit');
});

it('registers GPU terrain tracer transport with a surface and a domain summary', () => {
  const exportName = 'GPURasterTracerTransport';
  const outputs = ['surface', 'summary'];
  expect(getGPUAnalysisOperator(exportName)).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    inputs: ['surface', 'parameters'],
    outputs,
    cardinality: 'source-sized',
    readback: 'none',
    tier: 'scale'
  });
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'summary'})).toEqual(
    expect.arrayContaining([expect.objectContaining({exportName})])
  );
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-tracer-transport')
  ).toMatchObject({outputs, outputBound: 'source-sized'});
});

it('registers stream-power erosion with a revised surface and solver diagnostics', () => {
  const exportName = 'GPUTerrainStreamPowerErosion';
  const inputs = ['surface', 'parameters'];
  const outputs = ['surface', 'summary'];
  expect(getGPUAnalysisOperator(exportName)).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    primaryCapability: 'terrain-stream-power-erosion',
    inputs,
    outputs,
    cardinality: 'source-sized',
    status: ['iterationCount', 'converged', 'iterationLimitReached', 'validity', 'massResidual'],
    readback: 'none',
    tier: 'scale'
  });
  expect(
    queryGPUAnalysisOperators({input: 'surface', output: 'summary', status: 'massResidual'})
  ).toEqual(expect.arrayContaining([expect.objectContaining({exportName})]));
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'terrain-stream-power-erosion')
  ).toMatchObject({inputs, outputs, outputBound: 'source-sized', operators: [exportName]});
});

it('registers vegetation succession as a source-sized simulation on the input grid', () => {
  const exportName = 'GPUVegetationStandModel';
  const inputs = ['surface', 'parameters'];
  const outputs = ['surface'];
  expect(getGPUAnalysisOperator(exportName)).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    primaryCapability: 'vegetation-stand-model',
    coordinateModels: ['grid'],
    inputs,
    outputs,
    cardinality: 'source-sized',
    deterministic: true,
    status: ['iterationCount', 'converged', 'iterationLimitReached', 'validity'],
    readback: 'none',
    tier: 'scale'
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'vegetation-stand-model')
  ).toMatchObject({inputs, outputs, outputBound: 'source-sized', operators: [exportName]});
});

it('registers both raster codec modes and keeps packed blocks distinct from a surface', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const inputs = ['surface', 'compressed-raster', 'parameters'];
  const outputs = ['compressed-raster', 'surface', 'attributes'];
  expect(
    getGPUAnalysisOperator({
      package: packageName,
      exportName: 'GPURasterBlockCodec'
    })
  ).toMatchObject({
    inputs,
    outputs,
    cardinality: 'fixed-sized',
    status: ['approximation'],
    forms: {gpu: {package: packageName, exportName: 'GPURasterBlockCodecOperation'}}
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-block-codec')
  ).toMatchObject({inputs, outputs, outputBound: 'fixed-sized'});
});
it('registers downstream codec evaluation as a raster-to-table operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const exportName = 'GPUAnalysisAwareCodecSelection';
  const primaryCapability = 'raster-analysis-aware-codec';
  const inputs = ['surface', 'parameters'];
  const outputs = ['attributes', 'summary'];
  expect(getGPUAnalysisOperator({package: packageName, exportName})).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    cardinality: 'fixed-sized',
    status: ['complete', 'validity', 'approximation'],
    readback: 'none',
    tier: 'scale'
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'fixed-sized',
    operators: [exportName]
  });
});

it('registers compressed raster statistics and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const exportName = 'GPURasterBlockCompressedStatistics';
  const primaryCapability = 'raster-block-compressed-statistics';
  const inputs = ['compressed-raster', 'attributes', 'points', 'parameters'];
  const outputs = ['surface', 'attributes', 'summary'];
  expect(getGPUAnalysisOperator({package: packageName, exportName})).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid', 'planar'],
    cardinality: 'fixed-sized',
    status: ['approximation'],
    forms: {gpu: {package: packageName, exportName: 'GPURasterBlockCompressedStatisticsOperation'}}
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'fixed-sized',
    operators: [exportName]
  });
});

it('registers RAFT Small optical flow and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'raster-optical-flow';
  const inputs = ['surface', 'parameters'];
  const outputs = ['surface', 'summary'];
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPURasterOpticalFlow'})
  ).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached'],
    forms: {gpu: {package: packageName, exportName: 'GPURasterOpticalFlowOperation'}}
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'fixed-sized'
  });
});

it('registers BootsTAPIR video point tracking and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'video-point-tracking';
  const inputs = ['surface', 'time-series', 'points', 'parameters'];
  const outputs = ['trajectories', 'attributes', 'summary'];
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPUVideoPointTracking'})
  ).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    status: ['complete', 'iterationCount', 'iterationLimitReached'],
    forms: {gpu: {package: packageName, exportName: 'GPUVideoPointTrackingOperation'}}
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'fixed-sized'
  });
});

it('registers monocular depth and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'raster-monocular-depth';
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPURasterMonocularDepth'})
  ).toMatchObject({
    primaryCapability,
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    status: ['complete'],
    forms: {gpu: {package: packageName, exportName: 'GPURasterMonocularDepthOperation'}}
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    outputs: ['surface', 'summary'],
    outputBound: 'fixed-sized'
  });
});

it('registers multiview depth and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'image-multiview-depth';
  const coordinateModels = ['grid', 'local-cartesian'];
  const outputs = ['surface', 'attributes', 'summary'];
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPUImageMultiviewDepth'})
  ).toMatchObject({
    primaryCapability,
    coordinateModels,
    cardinality: 'fixed-sized',
    status: ['complete'],
    forms: {gpu: {package: packageName, exportName: 'GPUImageMultiviewDepthOperation'}}
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    stage: 'infer',
    coordinateModels,
    outputs,
    outputBound: 'fixed-sized'
  });
});

it('registers calibrated plane-sweep depth and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'image-plane-sweep-depth';
  const inputs = ['surface', 'attributes', 'parameters'];
  const outputs = ['surface', 'points', 'attributes', 'summary'];
  const coordinateModels = ['grid', 'local-cartesian'];
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPUImagePlaneSweepDepth'})
  ).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels,
    cardinality: 'fixed-sized',
    status: ['complete', 'approximation'],
    forms: {gpu: {package: packageName, exportName: 'GPUImagePlaneSweepDepthOperation'}}
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    stage: 'analyze',
    inputs,
    outputs,
    coordinateModels,
    outputBound: 'fixed-sized'
  });
});

it('registers MobileSAM segmentation and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'image-segment-anything';
  const inputs = ['surface', 'points', 'parameters'];
  const outputs = ['surface', 'attributes', 'summary'];
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPUImageSegmentAnything'})
  ).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    status: ['complete'],
    forms: {gpu: {package: packageName, exportName: 'GPUImageSegmentAnythingOperation'}}
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'fixed-sized'
  });
});

it('registers SAM 2.1 segmentation and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'image-segment-anything-2';
  const inputs = ['surface', 'points', 'parameters'];
  const outputs = ['surface', 'attributes', 'summary'];
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPUImageSegmentAnything2'
  });
  expect(operator).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    status: ['complete'],
    forms: {gpu: {package: packageName, exportName: 'GPUImageSegmentAnything2Operation'}}
  });
  expect(operator?.limits?.map(({maximum}) => maximum)).toEqual([4096, 64, 1e18]);
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'fixed-sized'
  });
});
it('registers the prompt extraction image cache and world-prompt decoder', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'prompt-extraction';
  const encode = 'addPromptExtractionImageRecipe';
  const decode = 'addPromptExtractionRecipe';
  const recipeStages = [
    {package: packageName, exportName: 'GPUImageSegmentAnything', appliesWhen: 'always'}
  ];
  expect(getGPUAnalysisOperator({package: packageName, exportName: encode})).toMatchObject({
    primaryCapability,
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary'],
    cardinality: 'fixed-sized',
    status: ['complete'],
    forms: {recipeStages}
  });
  expect(getGPUAnalysisOperator({package: packageName, exportName: decode})).toMatchObject({
    primaryCapability,
    inputs: ['attributes', 'points', 'parameters'],
    outputs: ['surface', 'polygons', 'summary'],
    cardinality: 'capacity-bounded',
    status: expect.arrayContaining(['approximation', 'complete', 'requiredCount', 'overflow']),
    forms: {
      recipeStages: [
        ...recipeStages,
        {package: packageName, exportName: 'GPURasterMaskPolygons', appliesWhen: 'always'}
      ]
    }
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    operators: [encode, decode],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded'
  });
});

it('registers the tiled instance segmentation recipe and its contributor stages', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'raster-instance-segmentation';
  const inputs = ['surface', 'points', 'regions', 'parameters'];
  const outputs = ['surface', 'polygons', 'attributes', 'summary'];
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'addInstanceSegmentationRecipe'})
  ).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid', 'planar'],
    cardinality: 'capacity-bounded',
    tier: 'reference',
    forms: {
      recipeStages: [
        'GPUImageSegmentAnything',
        'GPUInstanceDeduplication',
        'GPURasterMaskPolygons'
      ].map(exportName => ({package: packageName, exportName, appliesWhen: 'always'}))
    }
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'capacity-bounded'
  });
});
it('registers XFeat matching and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'image-feature-match';
  const inputs = ['surface', 'parameters'];
  const outputs = ['points', 'attributes', 'summary'];
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPUImageFeatureMatch'
  });
  expect(operator).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid'],
    cardinality: 'capacity-bounded',
    status: expect.arrayContaining(['requiredCount', 'iterationCount', 'complete']),
    forms: {gpu: {package: packageName, exportName: 'GPUImageFeatureMatchOperation'}}
  });
  expect(operator?.limits?.map(({maximum}) => maximum)).toEqual([512, 4096, 256]);
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'capacity-bounded'
  });
});

it('registers LightGlue match pairs, iteration status and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const exportName = 'GPUImageFeatureMatchLightGlue';
  const primaryCapability = 'image-feature-match-lightglue';
  const inputs = ['surface', 'parameters'];
  const outputs = ['points', 'attributes', 'pairs', 'summary'];
  expect(getGPUAnalysisOperator({package: packageName, exportName})).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid'],
    tier: 'scale',
    cardinality: 'capacity-bounded',
    status: expect.arrayContaining(['complete', 'iterationCount', 'iterationLimitReached']),
    forms: {gpu: {package: packageName, exportName: 'GPUImageFeatureMatchLightGlueOperation'}}
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'capacity-bounded',
    operators: [exportName]
  });
});

it('registers MoGe image geometry and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'image-geometry-estimate';
  const inputs = ['surface', 'parameters'];
  const outputs = ['surface', 'points', 'attributes', 'summary'];
  const coordinateModels = ['grid', 'local-cartesian'];
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPUImageGeometryEstimate'
  });
  expect(operator).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels,
    cardinality: 'fixed-sized',
    status: ['complete', 'approximation', 'converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none',
    forms: {gpu: {package: packageName, exportName: 'GPUImageGeometryEstimateOperation'}}
  });
  expect(operator?.limits?.map(({maximum}) => maximum)).toEqual([1024, 3600, 64]);
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    coordinateModels,
    outputBound: 'fixed-sized'
  });
});

it('registers dense image features and their named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'image-dense-features';
  const inputs = ['surface', 'parameters'];
  const outputs = ['surface', 'attributes', 'summary'];
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPUImageDenseFeatures'
  });
  expect(operator).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    status: ['complete'],
    readback: 'none',
    forms: {gpu: {package: packageName, exportName: 'GPUImageDenseFeaturesOperation'}}
  });
  expect(operator?.limits?.map(({maximum}) => maximum)).toEqual([512, 32 * 1024 * 1024]);
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'fixed-sized'
  });
});

it('registers RF-DETR object detection and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'image-object-detection';
  const inputs = ['surface', 'parameters'];
  const outputs = ['regions', 'attributes', 'summary'];
  const coordinateModels = ['grid', 'planar'];
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPUImageObjectDetection'
  });
  expect(operator).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels,
    cardinality: 'capacity-bounded',
    status: ['complete', 'count', 'invalidCount', 'overflow', 'requiredCount'],
    readback: 'none',
    forms: {gpu: {package: packageName, exportName: 'GPUImageObjectDetectionOperation'}}
  });
  expect(operator?.limits?.map(({maximum}) => maximum)).toEqual([512, 256, 300]);
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    coordinateModels,
    outputBound: 'capacity-bounded'
  });
});

it('registers D-FINE head detection and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'dfine-object-detection-head';
  const inputs = ['attributes', 'parameters'];
  const outputs = ['regions', 'attributes', 'summary'];
  const coordinateModels = ['grid', 'planar'];
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPUDFineObjectDetectionHead'})
  ).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels,
    cardinality: 'capacity-bounded',
    status: ['complete', 'count', 'invalidCount', 'overflow', 'requiredCount'],
    readback: 'none',
    forms: {gpu: {package: packageName, exportName: 'GPUDFineObjectDetectionHeadOperation'}}
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    coordinateModels,
    outputBound: 'capacity-bounded'
  });
});

it('registers Tessera inference and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPUTesseraNanoEncoder'
  });
  expect(operator).toMatchObject({
    primaryCapability: 'raster-tessera-encoder',
    dimensionality: '2d+time',
    coordinateModels: ['none'],
    inputs: ['time-series', 'parameters'],
    outputs: ['surface', 'summary'],
    cardinality: 'source-sized',
    status: ['invalidCount'],
    readback: 'none',
    forms: {
      gpu: {
        package: packageName,
        exportName: 'GPUTesseraNanoEncoderOperation',
        contract: {
          signature: 'new GPUTesseraNanoEncoderOperation(props: TesseraNanoEncoderOperationProps)'
        }
      }
    }
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === operator?.primaryCapability)
  ).toMatchObject({outputs: ['surface', 'summary'], outputBound: 'source-sized'});
});

it('registers Galileo inference and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'raster-galileo-encoder';
  const inputs = ['surface', 'time-series', 'parameters'];
  const outputs = ['surface', 'summary'];
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPURasterGalileoEncoder'
  });
  expect(operator).toMatchObject({
    primaryCapability,
    dimensionality: '2d+time',
    coordinateModels: ['grid'],
    inputs,
    outputs,
    cardinality: 'fixed-sized',
    status: ['complete'],
    readback: 'none',
    forms: {
      gpu: {
        package: packageName,
        exportName: 'GPURasterGalileoEncoderOperation',
        contract: {
          signature:
            'new GPURasterGalileoEncoderOperation(props: GPURasterGalileoEncoderOperationProps)'
        }
      }
    }
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'fixed-sized'
  });
});

it('registers Prithvi inference and its named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'raster-prithvi-encoder';
  const inputs = ['surface', 'time-series', 'parameters'];
  const outputs = ['surface', 'summary'];
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPURasterPrithviEncoder'
  });
  expect(operator).toMatchObject({
    primaryCapability,
    inputs,
    outputs,
    coordinateModels: ['grid'],
    dimensionality: '2d+time',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none',
    forms: {
      gpu: {
        package: packageName,
        exportName: 'GPURasterPrithviEncoderOperation',
        contract: {
          signature:
            'new GPURasterPrithviEncoderOperation(props: RasterPrithviEncoderOperationProps)'
        }
      }
    }
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    inputs,
    outputs,
    outputBound: 'fixed-sized'
  });
});

it('registers raster reconstruction diagnostics and their named graph operation', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const primaryCapability = 'raster-representation-error';
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPURepresentationErrorReport'
  });
  expect(operator).toMatchObject({
    primaryCapability,
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary'],
    cardinality: 'fixed-sized',
    status: ['validity', 'complete', 'invalidCount'],
    forms: {gpu: {package: packageName, exportName: 'GPURepresentationErrorReportOperation'}}
  });
  expect(queryGPUAnalysisOperators({primaryCapability, output: 'summary'})).toContain(operator);
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === primaryCapability)).toMatchObject({
    outputs: ['attributes', 'summary'],
    outputBound: 'fixed-sized'
  });
});

it('DST-11 ranks task aliases and keeps upstream tasks outside the analysis census', () => {
  const initial = searchGPUAnalysisTasks('change point');
  expect(Object.isFrozen(initial[0].identity)).toBe(true);
  expect(searchGPUAnalysisTasks('change point', {question: 'prepare-data'})).toEqual(
    initial.filter(result => result.questions.includes('prepare-data'))
  );
  expect(searchGPUAnalysisTasks('ChangePoint')).toEqual(initial);
  expect(searchGPUAnalysisTasks('find similar pixels')[0]?.identity.exportName).toBe(
    'GPURasterEmbeddingNearestPixels'
  );
  expect(
    searchGPUAnalysisTasks('change point')
      .slice(0, 2)
      .map(result => result.identity.exportName)
      .sort()
  ).toEqual(['GPULocationChangePoints', 'GPUPettittTest']);
  expect(searchGPUAnalysisTasks('NDVI')[0]).toMatchObject({
    owner: 'upstream',
    identity: {package: '@luma.gl/graph/gpu-raster', exportName: 'GPURasterNDVI'}
  });
  expect(getGPUAnalysisOperator('GPURasterNDVI')).toBeUndefined();
  expect(
    searchGPUAnalysisTasks('Pettitt', {question: 'what-changed'})[0]?.identity.exportName
  ).toBe('GPUPettittTest');
  for (const search of ['Pettitt', 'similar pixels']) {
    expect(queryGPUAnalysisOperators({search}).length).toBeGreaterThan(0);
  }
});

it('UCO-17 describes reserved and readable output lengths explicitly', () => {
  const packageName = '@luma-contributors/analysis/gpu-spatial-analysis' as const;
  const ols = describeOutputs(
    {package: packageName, exportName: 'GPUOrdinaryLeastSquares'},
    'default',
    {predictorCount: 2, rowCount: 10}
  );
  expect(ols.declaration).toBe('declared');
  expect(ols.outputs.find(output => output.path === 'output.coefficients')).toMatchObject({
    format: 'float32',
    capacity: 16,
    activeLength: 3,
    minimumCapacity: 3
  });
  const line = describeOutputs({package: packageName, exportName: 'GPULineChunk'}, 'chunk', {
    lineCapacity: 5,
    vertexCapacity: 20
  });
  expect(line.outputs.find(output => output.path === 'output.lineOffsets')).toMatchObject({
    capacity: 6,
    activeLengthRule: 'output.status.count + 1',
    status: ['output.status.count', 'output.status.overflow']
  });
  expect(
    describeOutputs({package: packageName, exportName: 'GPUHotSpot'}, 'default', {}).declaration
  ).toBe('absent');
  expect(() =>
    describeOutputs({package: packageName, exportName: 'GPULineChunk'}, 'typo', {})
  ).toThrow(/chunk.*substring/);
});

it('finds hydroclimate indices by acronym among local estimates', () => {
  const options = {question: 'what-is-at-each-place'} as const;
  expect(searchGPUAnalysisTasks('ET0', options).map(result => result.identity.exportName)).toEqual([
    'GPURasterHargreaves',
    'GPURasterPenmanMonteith'
  ]);
  expect(searchGPUAnalysisTasks('VHI', options)[0]?.identity.exportName).toBe(
    'GPURasterVegetationHealth'
  );
  expect(searchGPUAnalysisTasks('snowmelt', options)[0]?.identity.exportName).toBe(
    'GPURasterSnowBalance'
  );
});

it('finds sediment transport, water quality and landscape measures by task', () => {
  expect(
    searchGPUAnalysisTasks('bedload', {question: 'how-it-moves'})[0]?.identity.exportName
  ).toBe('GPURasterPlaneBedLoad');
  const options = {question: 'what-is-at-each-place'} as const;
  expect(searchGPUAnalysisTasks('Kd490', options)[0]?.identity.exportName).toBe(
    'GPURasterDiffuseAttenuation'
  );
  expect(searchGPUAnalysisTasks('quantity disagreement', options)[0]?.identity.exportName).toBe(
    'GPURasterMapDisagreement'
  );
});

it('finds InSAR decomposition by the change it measures', () => {
  const [match] = searchGPUAnalysisTasks('vertical ground motion', {question: 'what-changed'});
  expect(match.identity.exportName).toBe('GPURasterEastUpDecomposition');
  const plan = describeOutputs(
    {
      package: '@luma-contributors/analysis/raster-analysis',
      exportName: 'GPURasterEastUpDecomposition'
    },
    'default',
    {cellCount: 4}
  );
  expect(plan.outputs.map(({path}) => path)).toEqual([
    'output.eastDisplacement',
    'output.upDisplacement',
    'output.geometrySeparation',
    'output.validity'
  ]);
});

it.each([
  ['raster-hydroclimate', 18],
  ['raster-river-hydraulics', 6],
  ['raster-water-optics', 6],
  ['raster-landscape-windows', 4],
  ['raster-radar-deformation', 6]
] as const)('plans %s bands with one shared validity mask per grid', (primaryCapability, count) => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const operators = queryGPUAnalysisOperators({
    package: packageName,
    primaryCapability,
    input: 'surface',
    output: 'surface',
    tier: 'scale'
  });
  expect(operators).toHaveLength(count);
  for (const operator of operators) {
    expect(operator.status).toEqual([]);
    expect(operator.evidence.contract).toBe(`${operator.exportName}Props`);
    const plan = describeOutputs(operator, 'default', {cellCount: 35});
    expect(plan.declaration).toBe('declared');
    const values = plan.outputs.slice(0, -1);
    if (primaryCapability === 'raster-landscape-windows') {
      expect(operator.limits).toContainEqual(
        expect.objectContaining({name: 'MAXIMUM_LANDSCAPE_WINDOW_RADIUS', maximum: 8})
      );
      expect(values.pop()).toMatchObject({
        format: 'uint32',
        activeLength: 35,
        status: ['output.validity']
      });
      expect(values).toHaveLength(2);
    }
    expect(values.length).toBeGreaterThan(0);
    for (const value of values) {
      expect(value).toMatchObject({
        format: 'float32',
        capacity: 35,
        activeLength: 35,
        status: ['output.validity'],
        optional: false
      });
    }
    expect(plan.outputs.at(-1)).toMatchObject({
      path: 'output.validity',
      format: 'uint32',
      capacity: 35,
      activeLength: 35,
      optional: false
    });
  }
});

it('exposes water balance fields and rejects empty raster plans', () => {
  const identity = {
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPURasterRootZoneBalance'
  } as const;
  expect(
    describeOutputs(identity, 'default', {cellCount: 1}).outputs.map(({path}) => path)
  ).toEqual([
    'output.depletion',
    'output.deepPercolation',
    'output.actualEvapotranspiration',
    'output.validity'
  ]);
  expect(() => describeOutputs(identity, 'default', {cellCount: 0})).toThrow(/cellCount/);
});

it('describes tiled raster prediction windows and optional labels', () => {
  const identity = {
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPUTiledInference'
  } as const;
  const description = describeOutputs(identity, 'default', {
    cellCount: 10,
    predictionChannelCount: 3
  });
  expect(description.declaration).toBe('declared');
  expect(description.outputs.find(output => output.path === 'output.values')).toMatchObject({
    capacity: 30,
    activeLength: 30,
    status: ['output.status.complete']
  });
  expect(description.outputs.find(output => output.path === 'output.labels')).toMatchObject({
    optional: true,
    activeLength: 10
  });
  expect(() =>
    describeOutputs(identity, 'default', {cellCount: 0xffffffff, predictionChannelCount: 2})
  ).toThrow(/cellCount \* predictionChannelCount/);
});
it('FRM-13 links graph forms and array references to public qualified exports', () => {
  const cpuForms = new Set<string>();
  const arrays = new Set<string>();
  for (const operator of getGPUAnalysisOperatorCatalog()) {
    const cpu = operator.forms?.cpu;
    if (cpu) cpuForms.add(`${cpu.package}:${cpu.exportName}`);
    for (const graphForm of [operator.forms?.cpu, operator.forms?.gpu]) {
      if (graphForm)
        expect(
          ENTRY_POINTS[graphForm.package]?.[graphForm.exportName],
          graphForm.exportName
        ).toBeTypeOf('function');
    }
    for (const form of operator.forms?.arrays ?? []) {
      arrays.add(`${form.package}:${form.exportName}`);
      expect(ENTRY_POINTS[form.package]?.[form.exportName], form.exportName).toBeTypeOf('function');
    }
  }
  const expectedCpuForms = Object.entries(ENTRY_POINTS).flatMap(([packageName, entry]) =>
    Object.keys(entry)
      // The shared callback base is infrastructure, like GPUContributorOperation.
      .filter(name => entry[name] !== CPUAnalysisOperation)
      .filter(
        name =>
          /^CPU\w+Operation$/.test(name) || name === 'createCPUPointsInPolygonsChoroplethOperation'
      )
      .map(name => `${packageName}:${name}`)
  );
  const expectedArrays = Object.entries(ENTRY_POINTS).flatMap(([packageName, entry]) =>
    Object.keys(entry)
      .filter(name => /^compute\w+OnCPU$/.test(name))
      .map(name => `${packageName}:${name}`)
  );
  expect([...cpuForms].sort()).toEqual(expectedCpuForms.sort());
  expect([...arrays].sort()).toEqual(expectedArrays.sort());
});

it('publishes resolvable CPU twins and covers every public CPU operation class', () => {
  const publicEntries: Record<string, Record<string, unknown>> = {
    ...ENTRY_POINTS,
    '@luma-contributors/analysis': analysis,
    '@luma-contributors/analysis/catalog': ontology
  };
  const operations = new Set<unknown>();
  for (const operator of getGPUAnalysisOperatorCatalog()) {
    const twin = operator.cpuTwin;
    if (twin === 'none') {
      expect(operator.forms?.cpu, operator.exportName).toBeUndefined();
      continue;
    }
    expect(twin, operator.exportName).toBeDefined();
    const operation = publicEntries[twin.operation.package]?.[twin.operation.exportName];
    expect(operation, twin.operation.exportName).toBeTypeOf('function');
    expect(publicEntries[twin.compute.package]?.[twin.compute.exportName]).toBeTypeOf('function');
    expect(twin.operation).toMatchObject({
      package: operator.forms?.cpu?.package,
      exportName: operator.forms?.cpu?.exportName
    });
    expect(operator.forms?.arrays).toEqual(
      expect.arrayContaining([expect.objectContaining(twin.compute)])
    );
    expect(Object.isFrozen(twin.compute)).toBe(true);
    if (operator.exportName === 'addPointsInPolygonsChoroplethRecipe') {
      expect(operation).toBe(gpuSpatialAnalysis.createCPUPointsInPolygonsChoroplethOperation);
    } else {
      expect(
        typeof operation === 'function' && operation.prototype instanceof CPUAnalysisOperation
      ).toBe(true);
      operations.add(operation);
    }
  }
  const exportedOperations = new Set(
    Object.values(publicEntries)
      .flatMap(entry => Object.values(entry))
      .filter(
        value => typeof value === 'function' && value.prototype instanceof CPUAnalysisOperation
      )
  );
  expect(exportedOperations.size).toBeGreaterThan(0);
  expect(operations).toEqual(exportedOperations);
  expect(getGPUAnalysisOperator('GPUContiguityWeights')?.cpuTwin).toMatchObject({
    compute: {exportName: 'computeContiguityWeightsOnCPU'}
  });
  expect(getGPUAnalysisOperator('GPUNearestFeatureJoin')?.cpuTwin).toBe('none');
});

it('SCL-16 distinguishes crossover, allocation and enforced route bounds', () => {
  for (const exportName of [
    'GPUSpatialJoinPrepared',
    'GPUIslandAttachment',
    'GPUSpatialWeightsTraces',
    'GPURankMarkov',
    'GPUSpatialInteraction',
    'GPUGeographicDistribution',
    'GPUSpatialPredicateJoin',
    'GPUNeighborSearch',
    'GPUCellPyramid',
    'GPUPointDensity',
    'GPUKernelDensity',
    'GPUClassBreaks',
    'GPUExpectationBasedSpaceTimeScan'
  ]) {
    const routes = getGPUAnalysisOperator(exportName)?.routes;
    expect(routes?.length, exportName).toBeGreaterThan(0);
    for (const route of routes ?? []) {
      expect(existsSync(route.source), route.source).toBe(true);
      expect(route.appliesWhen).toBeTruthy();
      expect(route.accuracyImplications).toBeTruthy();
      expect(
        route.maximum !== undefined ||
          route.minimum !== undefined ||
          route.conditionExpression !== undefined ||
          route.byteExpression !== undefined
      ).toBe(true);
      if (route.planner) {
        const planner: unknown = ENTRY_POINTS[route.planner.package]?.[route.planner.exportName];
        expect(
          (planner as {getExecutionPlan?: unknown})?.getExecutionPlan,
          `${route.planner.package}:${route.planner.exportName}`
        ).toBeTypeOf('function');
      }
    }
  }
  expect(getGPUAnalysisOperator('GPUGeographicDistribution')?.routes?.[0]).toMatchObject({
    kind: 'auto-crossover',
    maximum: 64
  });
  expect(getGPUAnalysisOperator('GPUPointDensity')?.routes?.[0]).toMatchObject({
    kind: 'allocation',
    scope: 'binding'
  });
});

it('FRM-13 qualifies prepared/chunked forms and conditional recipe stages', () => {
  for (const operator of getGPUAnalysisOperatorCatalog()) {
    for (const form of [
      ...(operator.forms?.variants ?? []),
      ...(operator.forms?.recipeStages ?? [])
    ]) {
      expect(ENTRY_POINTS[form.package]?.[form.exportName], form.exportName).toBeTypeOf('function');
    }
  }
  expect(
    getGPUAnalysisOperator('GPUSpatialWeightsValidation')?.forms?.variants?.[0]?.exportName
  ).toBe('GPUChunkedSpatialWeightsValidation');
  expect(
    getGPUAnalysisOperator('GPUContiguityWeights')?.forms?.arrays?.map(form => form.exportName)
  ).toContain('computePolygonContiguityOnCPU');
});

it('UCO-17 rejects missing or invalid sizes and freezes declarations', () => {
  const identity = {
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    exportName: 'GPUOrdinaryLeastSquares'
  } as const;
  for (const predictorCount of [0, 16, Number.NaN, 1.5]) {
    expect(() => describeOutputs(identity, 'default', {predictorCount, rowCount: 10})).toThrow(
      /predictorCount/
    );
  }
  expect(() => describeOutputs(identity, 'default', {predictorCount: 2})).toThrow(/rowCount/);
  const description = describeOutputs(identity, 'default', {predictorCount: 15, rowCount: 10});
  expect(description.outputs[0]?.activeLength).toBe(16);
  expect(Object.isFrozen(description.outputs[0])).toBe(true);
});

const ENTRY_POINTS: Record<string, Record<string, unknown>> = {
  '@luma-contributors/analysis/analysis-core': analysisCore,
  '@luma-contributors/analysis/testing/inverse-problem': inverseProblemTesting,
  '@luma-contributors/analysis/computation-record': computationRecord,
  '@luma-contributors/analysis/gpu-spatial-analysis': gpuSpatialAnalysis,
  '@luma-contributors/analysis/gpu-network': gpuNetwork,
  '@luma-contributors/analysis/gpu-terrain': gpuTerrain,
  '@luma-contributors/analysis/raster-analysis': rasterAnalysis,
  '@luma-contributors/analysis/dataframe-analysis': dataframeAnalysis,
  '@luma-contributors/analysis/pointcloud-analysis': pointcloudAnalysis,
  '@luma-contributors/analysis/splat-analysis': splatAnalysis,
  '@luma-contributors/analysis/geospatial-analysis': geospatialAnalysis
};

it('exposes command definitions alongside graph builders without duplicating catalog entries', () => {
  for (const [packageName, entry] of Object.entries(ENTRY_POINTS)) {
    for (const name of Object.keys(entry)) {
      if (!/^add[A-Z]/.test(name) || name === 'addWords') continue;
      const commandName = name.replace(/^add(GPU)?/, 'gpu');
      const definition = entry[commandName] as Record<symbol, unknown>;
      expect(definition?.[gpuCommandGraphContribution], `${packageName}:${commandName}`).toBeTypeOf(
        'function'
      );
      const identity = {package: packageName as GPUAnalysisPackage, exportName: name};
      const command = {...identity, exportName: commandName};
      expect(getGPUAnalysisOperator(command)).toBe(getGPUAnalysisOperator(identity));
      expect(getGPUAnalysisOperatorForms(command)).toBe(getGPUAnalysisOperatorForms(identity));
    }
  }
  expect(() => getGPUAnalysisOperator('gpuVisibilityGraphRecipe')).toThrow(/ambiguous/);
  expect(queryGPUAnalysisOperators({search: 'gpuHotSpotAnalysisRecipe'})).toEqual([
    getGPUAnalysisOperator('addHotSpotAnalysisRecipe')
  ]);
  expect(searchGPUAnalysisTasks('gpuHotSpotAnalysisRecipe')[0]?.identity.exportName).toBe(
    'addHotSpotAnalysisRecipe'
  );
});

/** Classes that declare getCommandNodes, and add*Recipe functions, exported by an entry point. */
function listExportedContributors(entry: Record<string, unknown>): string[] {
  return Object.entries(entry)
    .filter(([name, value]) => {
      if (typeof value !== 'function') return false;
      if (/^add\w+Recipe$/.test(name)) return true;
      const prototype = (value as {prototype?: Record<string, unknown>}).prototype;
      return typeof prototype?.['getCommandNodes'] === 'function';
    })
    .map(([name]) => name)
    .sort();
}

it('has a catalog entry for every exported contributor and recipe of every entry point', () => {
  const missing: Record<string, string[]> = {};
  for (const [packageName, entry] of Object.entries(ENTRY_POINTS)) {
    const names = listExportedContributors(entry).filter(
      exportName =>
        !getGPUAnalysisOperator({package: packageName as GPUAnalysisPackage, exportName})
    );
    if (names.length > 0) missing[packageName] = names;
  }
  // A new contributor or add*Recipe export needs an entry in the operator catalog.
  expect(missing).toEqual({});
});

it('resolves every catalog operator from the entry point it declares', () => {
  const operators = getGPUAnalysisOperatorCatalog();
  for (const operator of operators) {
    expect(
      ENTRY_POINTS[operator.package]?.[operator.exportName],
      `${operator.package}: ${operator.exportName}`
    ).toBeTypeOf('function');
  }
  expect(
    new Set(operators.map(({package: packageName, exportName}) => `${packageName}:${exportName}`))
      .size
  ).toBe(operators.length);
});

it('registers host-paged depression filling as a terrain preparation operator', () => {
  const packageName = '@luma-contributors/analysis/gpu-terrain';
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'TerrainPagedDepressionFill'
  });
  expect(operator).toMatchObject({
    primaryCapability: 'terrain-paged-depression-fill',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    tier: 'unknown',
    readback: 'explicit-adapter',
    status: ['complete', 'invalidCount']
  });
  expect(
    queryGPUAnalysisOperators({package: packageName, input: 'surface', output: 'summary'})
  ).toContain(operator);
});

it('finds raster diffusion by its summary output', () => {
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'summary'})).toContainEqual(
    expect.objectContaining({exportName: 'GPURasterDiffusion'})
  );
  expect(
    getGPUAnalysisCapabilityCatalog().filter(({outputs}) => outputs.includes('summary'))
  ).toContainEqual(expect.objectContaining({id: 'raster-diffusion'}));
});

it('finds acoustic wave propagation by receiver history and stopping status', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const operator = getGPUAnalysisOperator('GPUAcousticWaveField');
  expect(operator).toMatchObject({
    package: packageName,
    primaryCapability: 'raster-acoustic-wave-field',
    dimensionality: 'mixed',
    cardinality: 'mixed',
    summary: expect.stringContaining('stepCount × receiverCount rows'),
    readback: 'none',
    status: [
      'approximation',
      'complete',
      'cursorLimitReached',
      'invalidCount',
      'numericalFailure',
      'propagationLimitReached',
      'stepCount'
    ]
  });
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'time-series'})).toContain(operator);
  expect(queryGPUAnalysisOperators({input: 'voxel-grid', output: 'voxel-grid'})).toContain(
    operator
  );
  expect(queryGPUAnalysisOperators({package: packageName, status: 'numericalFailure'})).toContain(
    operator
  );
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-acoustic-wave-field')
  ).toMatchObject({
    operators: ['GPUAcousticWaveField'],
    outputBound: 'mixed',
    summary: expect.stringContaining('stepCount × receiverCount rows'),
    outputs: ['surface', 'voxel-grid', 'time-series', 'summary']
  });
});

it('publishes the planar grid coordinate models for residence time', () => {
  expect(getGPUAnalysisOperator('GPUResidenceTime')?.coordinateModels).toEqual(['grid', 'planar']);
});

it('connects sampled raster view factors to the radiosity solve', () => {
  const hits = getGPUAnalysisOperator('GPUViewFactorHits');
  const solve = getGPUAnalysisOperator('GPURadiositySolve');
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'spatial-weights'})).toContain(hits);
  expect(
    queryGPUAnalysisOperators({input: 'spatial-weights', status: 'inputIncomplete'})
  ).toContain(solve);
  expect(hits).toMatchObject({cardinality: 'capacity-bounded', readback: 'none'});
  expect(solve).toMatchObject({cardinality: 'source-sized', readback: 'none'});
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-view-factor-radiosity')
  ).toMatchObject({
    operators: ['GPUViewFactorHits', 'GPURadiositySolve'],
    outputBound: 'capacity-bounded'
  });
});

it('finds raster wildfire spread by its summary output', () => {
  const operator = expect.objectContaining({exportName: 'GPURasterFireSpread'});
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'summary'})).toContainEqual(operator);
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'attributes'})).not.toContainEqual(
    operator
  );
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-fire-spread')?.outputs
  ).toEqual(['surface', 'summary']);
});

it('finds reaction–diffusion by its summary output', () => {
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'summary'})).toContainEqual(
    expect.objectContaining({exportName: 'GPUReactionDiffusion'})
  );
  expect(
    getGPUAnalysisCapabilityCatalog().filter(({outputs}) => outputs.includes('summary'))
  ).toContainEqual(expect.objectContaining({id: 'raster-reaction-diffusion'}));
});

it('publishes ensemble Kalman data assimilation as a fixed-sized reference operator', () => {
  expect(getGPUAnalysisOperator('GPUEnsembleKalmanFilter')).toMatchObject({
    package: '@luma-contributors/analysis/analysis-core',
    primaryCapability: 'ensemble-kalman-filter',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    tier: 'reference',
    status: [
      'approximation',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount'
    ],
    readback: 'none'
  });
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'summary'})).toContainEqual(
    expect.objectContaining({exportName: 'GPUEnsembleKalmanFilter'})
  );
});

it.each([
  [
    'GPUTerrainNoisePropagation',
    'terrain-noise-propagation',
    ['surface', 'points', 'attributes', 'parameters'],
    ['approximation', 'complete', 'unresolvedCount']
  ],
  [
    'GPUTerrainRadioCoverage',
    'terrain-radio-coverage',
    ['surface', 'points', 'parameters'],
    ['approximation', 'complete']
  ]
] as const)('publishes %s as a grid-sized receiver surface with model status', (exportName, capability, inputs, status) => {
  expect(getGPUAnalysisOperator(exportName)).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    primaryCapability: capability,
    cardinality: 'fixed-sized',
    inputs,
    outputs: ['surface'],
    status,
    readback: 'none'
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === capability)).toMatchObject({
    inputs,
    operators: [exportName],
    outputBound: 'fixed-sized'
  });
});

it('publishes GNSS sky visibility as a fixed grid with approximation status', () => {
  const exportName = 'GPUSkyVisibilityDilution';
  const capability = 'terrain-sky-visibility-dilution';
  const operator = getGPUAnalysisOperator(exportName);
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    primaryCapability: capability,
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface'],
    cardinality: 'fixed-sized',
    coordinateModels: ['grid', 'local-cartesian'],
    status: ['approximation'],
    readback: 'none'
  });
  expect(queryGPUAnalysisOperators({input: 'attributes', output: 'surface'})).toContain(operator);
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === capability)).toMatchObject({
    operators: [exportName],
    outputBound: 'fixed-sized'
  });
});

it('finds hydraulic erosion by validity and mass balance status', () => {
  for (const status of ['validity', 'massBalanceExceeded'] as const) {
    expect(
      queryGPUAnalysisOperators({status, package: '@luma-contributors/analysis/gpu-terrain'}).map(
        ({exportName}) => exportName
      )
    ).toContain('GPUTerrainHydraulicErosion');
  }
});

it('finds sediment transport by accepted physical steps and Courant status', () => {
  expect(getGPUAnalysisOperator('GPUTerrainSedimentTransport')).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    primaryCapability: 'terrain-sediment-transport',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    cardinality: 'source-sized',
    readback: 'none'
  });
  for (const status of ['stepCount', 'cflExceeded', 'massBalanceExceeded'] as const) {
    expect(
      queryGPUAnalysisOperators({status, package: '@luma-contributors/analysis/gpu-terrain'}).map(
        ({exportName}) => exportName
      )
    ).toContain('GPUTerrainSedimentTransport');
  }
});

it('publishes raster vortex diagnostics and their optional compact centre status', () => {
  expect(getGPUAnalysisOperator('GPULagrangianVortexBoundaries')).toMatchObject({
    primaryCapability: 'raster-flow-visualization',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid', 'planar'],
    dimensionality: '2d+time',
    cardinality: 'capacity-bounded',
    status: [
      'approximation',
      'converged',
      'count',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  });
});
it('publishes variational hyperbolic lines and their bounded trace status', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const exportName = 'GPUVariationalHyperbolicLCS';
  expect(getGPUAnalysisOperator(exportName)).toMatchObject({
    package: packageName,
    primaryCapability: 'raster-flow-visualization',
    tier: 'scale',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'lines', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    cardinality: 'capacity-bounded',
    status: expect.arrayContaining([
      'complete',
      'iterationLimitReached',
      'unresolvedCount',
      'validity'
    ]),
    readback: 'none',
    forms: {gpu: {package: packageName, exportName: 'GPUVariationalHyperbolicLCSOperation'}}
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-flow-visualization')?.operators
  ).toContain(exportName);
});

it('publishes fixed raster residence diagnostics and scalar approximation status', () => {
  expect(getGPUAnalysisOperator('GPUResidenceTime')).toMatchObject({
    primaryCapability: 'raster-flow-visualization',
    tier: 'scale',
    dimensionality: '2d+time',
    cardinality: 'fixed-sized',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    status: ['approximation'],
    readback: 'none'
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-flow-visualization')?.operators
  ).toContain('GPUResidenceTime');
});

it('publishes fixed raster flow histories with per-trace diagnostics', () => {
  const exportName = 'GPUFlowPathlines';
  const capability = 'raster-flow-pathlines';
  expect(getGPUAnalysisOperator(exportName)).toMatchObject({
    primaryCapability: capability,
    tier: 'scale',
    dimensionality: '2d+time',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'fixed-sized',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['trajectories', 'lines', 'attributes'],
    status: ['approximation'],
    readback: 'none'
  });
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === capability)).toMatchObject({
    operators: [exportName, 'GPUFlowRibbonFrames'],
    outputBound: 'fixed-sized'
  });
});

it('publishes fixed raster footprints, per-release sensitivity and escape counts', () => {
  const operator = getGPUAnalysisOperator('GPUParticleFootprint');
  expect(operator).toMatchObject({
    primaryCapability: 'raster-flow-visualization',
    tier: 'scale',
    dimensionality: '2d+time',
    cardinality: 'fixed-sized',
    coordinateModels: ['grid', 'planar'],
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'points', 'attributes', 'summary'],
    status: [
      'approximation',
      'complete',
      'escapedCount',
      'invalidCount',
      'particleCount',
      'stepCount',
      'uncertainCount',
      'unresolvedCount'
    ],
    readback: 'none'
  });
  expect(
    queryGPUAnalysisOperators({input: 'surface', output: 'summary', status: 'escapedCount'})
  ).toContain(operator);
});

it('publishes source-sized finite-size separation rates and per-seed status codes', () => {
  expect(getGPUAnalysisOperator('GPUFiniteSizeLyapunovExponent')).toMatchObject({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'finite-size-lyapunov-exponent',
    tier: 'reference',
    dimensionality: '2d+time',
    cardinality: 'source-sized',
    coordinateModels: ['planar'],
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['attributes'],
    status: [],
    readback: 'none'
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'finite-size-lyapunov-exponent')
  ).toMatchObject({
    outputBound: 'source-sized',
    operators: ['GPUFiniteSizeLyapunovExponent']
  });
});

it('publishes vector field diagnostics and compact critical points under raster flow', () => {
  expect(getGPUAnalysisOperator('GPUVectorFieldTopology')).toMatchObject({
    primaryCapability: 'raster-flow-visualization',
    tier: 'scale',
    cardinality: 'capacity-bounded',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'points', 'attributes', 'summary'],
    status: ['complete', 'count', 'overflow', 'requiredCount', 'unresolvedCount']
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-flow-visualization')
  ).toMatchObject({
    operators: expect.arrayContaining(['GPUVectorFieldTopology']),
    outputs: expect.arrayContaining(['surface', 'points', 'attributes', 'summary'])
  });
});

it('publishes fixed grid-sized signed distance and validity surfaces', () => {
  expect(getGPUAnalysisOperator('GPUSignedDistanceField')).toMatchObject({
    cardinality: 'fixed-sized',
    summary: expect.stringContaining('grid.width * grid.height')
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-signed-distance-field')
  ).toMatchObject({
    outputBound: 'fixed-sized',
    summary: expect.stringContaining('grid.width * grid.height')
  });
});

it('discovers mesh signed distances as a fixed-size voxel field with a logical graph form', () => {
  const packageName = '@luma-contributors/analysis/gpu-spatial-analysis' as const;
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPUMeshSignedDistanceField'
  });
  expect(operator).toMatchObject({
    primaryCapability: 'raster-mesh-signed-distance-field',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    tier: 'reference',
    inputs: ['triangle-mesh', 'parameters'],
    outputs: ['voxel-grid', 'summary'],
    readback: 'none',
    forms: {gpu: {package: packageName, exportName: 'GPUMeshSignedDistanceFieldOperation'}}
  });
  expect(queryGPUAnalysisOperators({input: 'triangle-mesh', output: 'voxel-grid'})).toContain(
    operator
  );
});

it('publishes tensor eigendecomposition and its qualified packed-tensor graph form', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis' as const;
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPUTensorFieldEigen'
  });
  expect(operator).toMatchObject({
    inputs: ['attributes', 'surface', 'parameters'],
    outputs: ['attributes'],
    cardinality: 'source-sized',
    readback: 'none',
    forms: {gpu: {package: packageName, exportName: 'GPUTensorFieldEigenOperation'}}
  });
  expect(
    getGPUAnalysisOperatorForms({package: packageName, exportName: 'GPUTensorFieldEigenOperation'})
  ).toMatchObject({
    contract: {
      signature: 'new GPUTensorFieldEigenOperation(props: GPUTensorFieldEigenOperationProps)'
    }
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-tensor-field-eigen')
  ).toMatchObject({operators: ['GPUTensorFieldEigen'], outputBound: 'source-sized'});
});

it('publishes the cartogram density-route defaults and proper crossing status', () => {
  const packageName = '@luma-contributors/analysis/gpu-spatial-analysis' as const;
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPUFlowCartogram'})
  ).toMatchObject({
    status: expect.arrayContaining(['crossingDetected'])
  });
  expect(
    getGPUAnalysisOperatorForms({package: packageName, exportName: 'GPUFlowCartogramOperation'})
  ).toMatchObject({
    contract: {
      defaults: expect.arrayContaining([
        expect.stringContaining(
          'maximumCorrections defaults to 5 for polygon-derived density and 0 when densityRaster is supplied.'
        ),
        expect.stringContaining('edgeSubdivisionCount defaults to 4')
      ])
    }
  });
});

it('publishes source-sized label placements and diagnostics for planar point inputs', () => {
  expect(getGPUAnalysisOperator('GPUPointLabelPlacement')).toMatchObject({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'point-label-placement',
    coordinateModels: ['planar'],
    cardinality: 'source-sized',
    status: expect.arrayContaining(['complete', 'unplacedCount', 'validity']),
    readback: 'none'
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'point-label-placement')
  ).toMatchObject({
    operators: ['GPUPointLabelPlacement'],
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    outputBound: 'source-sized'
  });
});

it('publishes capped planar feature displacement and its unresolved-pair diagnostic', () => {
  expect(getGPUAnalysisOperator('GPUFeatureDisplacement')).toMatchObject({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'feature-displacement',
    tier: 'scale',
    coordinateModels: ['planar'],
    cardinality: 'source-sized',
    status: expect.arrayContaining(['candidateOverflow', 'unresolvedCount']),
    readback: 'none'
  });
  const query = {
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    search: 'GPUFeatureDisplacement'
  } as const;
  expect(
    queryGPUAnalysisOperators({...query, status: 'validity'}).map(operator => operator.exportName)
  ).not.toContain('GPUFeatureDisplacement');
  expect(
    queryGPUAnalysisOperators({...query, status: 'unresolvedCount'}).map(
      operator => operator.exportName
    )
  ).toContain('GPUFeatureDisplacement');
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'feature-displacement')
  ).toMatchObject({
    operators: ['GPUFeatureDisplacement'],
    inputs: ['points', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    outputBound: 'source-sized'
  });
});

it('publishes bounded planar map generalization and its mixed geometry kinds', () => {
  expect(getGPUAnalysisOperator('GPUMapGeneralization')).toMatchObject({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'map-generalization',
    tier: 'reference',
    coordinateModels: ['planar'],
    inputs: ['polygons', 'parameters'],
    outputs: ['points', 'lines', 'polygons'],
    cardinality: 'capacity-bounded',
    status: expect.arrayContaining(['complete', 'count', 'unresolvedCount']),
    readback: 'none'
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'map-generalization')
  ).toMatchObject({
    operators: ['GPUMapGeneralization'],
    stage: 'transform',
    outputBound: 'capacity-bounded'
  });
});

it('registers bounded geometry preparation and source row outputs', () => {
  for (const [exportName, capabilityId, inputs, outputs] of [
    [
      'GPUPolygonOverlayWithMembership',
      'polygon-overlay-with-membership',
      ['polygons'],
      ['polygons', 'pairs']
    ],
    ['GPUAntimeridianLineCut', 'antimeridian-line-cut', ['lines'], ['lines', 'attributes']]
  ] as const) {
    expect(getGPUAnalysisOperator(exportName)).toMatchObject({
      package: '@luma-contributors/analysis/gpu-spatial-analysis',
      primaryCapability: capabilityId,
      tier: 'scale',
      inputs,
      outputs,
      coordinateModels: ['planar'],
      cardinality: 'capacity-bounded',
      status: expect.arrayContaining(['complete', 'count', 'overflow', 'requiredCount']),
      readback: 'none'
    });
    expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === capabilityId)).toMatchObject({
      operators: [exportName],
      stage: 'transform',
      outputBound: 'capacity-bounded'
    });
  }
});

it('registers prediction reconciliation with per-feature and mixed-size summaries', () => {
  expect(getGPUAnalysisOperator('GPUPredictionReconciliation')).toMatchObject({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'prediction-reconciliation',
    tier: 'scale',
    coordinateModels: ['planar'],
    cardinality: 'mixed',
    status: expect.arrayContaining([
      'candidateOverflow',
      'complete',
      'inputIncomplete',
      'validity'
    ]),
    readback: 'none'
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'prediction-reconciliation')
  ).toMatchObject({
    operators: ['GPUPredictionReconciliation', 'addGPUPredictionReconciliationPolygonInput'],
    inputs: ['polygons', 'surface', 'parameters'],
    outputs: ['attributes', 'summary', 'polygons'],
    outputBound: 'mixed'
  });
});

it('registers capacity-constrained allocation with source-sized results and stopping diagnostics', () => {
  const operator = getGPUAnalysisOperator('GPUCapacityConstrainedAllocation');
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'capacity-constrained-allocation',
    tier: 'scale',
    semantics: 'approximate',
    coordinateModels: ['planar'],
    cardinality: 'source-sized',
    status: ['approximation', 'converged', 'iterationCount', 'iterationLimitReached', 'validity'],
    readback: 'none',
    evidence: {contract: 'GPUCapacityConstrainedAllocationProps'}
  });
  expect(operator?.limits?.map(({maximum}) => maximum)).toEqual([262144, 64, 128]);
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'capacity-constrained-allocation')
  ).toMatchObject({
    domain: 'regional-analysis',
    stage: 'analyze',
    operators: ['GPUCapacityConstrainedAllocation'],
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    outputBound: 'source-sized'
  });
});

it('discovers reference winding for planar rings and local Cartesian meshes', () => {
  const operator = getGPUAnalysisOperator('GPUWindingNumber');
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'winding-number',
    tier: 'reference',
    dimensionality: 'mixed',
    coordinateModels: ['planar', 'local-cartesian'],
    inputs: ['points', 'polygons', 'triangle-mesh', 'parameters'],
    outputs: ['attributes', 'summary'],
    cardinality: 'source-sized',
    topology: 'dynamic-parameters',
    deterministic: true,
    status: expect.arrayContaining(['iterationCount', 'converged', 'iterationLimitReached']),
    readback: 'none'
  });
  expect(queryGPUAnalysisOperators({input: 'triangle-mesh', output: 'attributes'})).toContain(
    operator
  );
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'winding-number')).toMatchObject({
    operators: ['GPUWindingNumber'],
    outputBound: 'source-sized'
  });
});

it('discovers aligned planar predicate probabilities and their validity status', () => {
  const operator = getGPUAnalysisOperator('GPUProbabilisticGeometry');
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'probabilistic-geometry',
    tier: 'scale',
    dimensionality: '2d',
    coordinateModels: ['planar'],
    inputs: ['points', 'lines', 'polygons', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    cardinality: 'source-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'unresolvedCount'],
    readback: 'none',
    evidence: {contract: 'GPUProbabilisticGeometryProps'}
  });
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'probabilistic-geometry')
  ).toMatchObject({operators: ['GPUProbabilisticGeometry'], outputBound: 'source-sized'});
});
it('discovers shared label interfaces as a capacity-bounded categorical volume mesh', () => {
  const operator = getGPUAnalysisOperator('GPULabelSurfaceNets');
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/raster-analysis',
    primaryCapability: 'raster-label-surface-nets',
    dimensionality: '3d',
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['triangle-mesh', 'attributes'],
    cardinality: 'capacity-bounded',
    readback: 'none',
    status: expect.arrayContaining([
      'count',
      'requiredCount',
      'vertexCount',
      'requiredVertexCount',
      'complete',
      'overflow',
      'iterationCount',
      'converged',
      'iterationLimitReached'
    ])
  });
  expect(queryGPUAnalysisOperators({input: 'voxel-grid', output: 'triangle-mesh'})).toContain(
    operator
  );
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-label-surface-nets')
  ).toMatchObject({
    operators: ['GPULabelSurfaceNets'],
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['triangle-mesh', 'attributes'],
    outputBound: 'capacity-bounded'
  });
});
it('discovers dense volume voxelization by its geometry and voxel-grid kinds', () => {
  const packageName = '@luma-contributors/analysis/raster-analysis';
  const operator = getGPUAnalysisOperator({
    package: packageName,
    exportName: 'GPUVolumeVoxelization'
  });
  expect(operator).toMatchObject({
    package: packageName,
    primaryCapability: 'raster-volume-voxelization',
    dimensionality: '3d',
    inputs: ['polygons', 'triangle-mesh', 'points', 'parameters'],
    outputs: ['voxel-grid'],
    cardinality: 'fixed-sized',
    readback: 'none',
    status: ['candidateOverflow', 'complete', 'invalidCount']
  });
  for (const input of ['polygons', 'triangle-mesh', 'points'] as const) {
    expect(queryGPUAnalysisOperators({input, output: 'voxel-grid'})).toContain(operator);
  }
});

it('discovers adaptive DEM meshes with capacity and validity diagnostics', () => {
  const operator = getGPUAnalysisOperator('GPUTerrainAdaptiveMesh');
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    primaryCapability: 'terrain-adaptive-mesh',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    readback: 'none',
    status: expect.arrayContaining(['count', 'requiredVertexCount', 'validity', 'iterationCount'])
  });
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'triangle-mesh'})).toContain(
    operator
  );
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'terrain-adaptive-mesh')
  ).toMatchObject({
    operators: ['GPUTerrainAdaptiveMesh'],
    outputBound: 'capacity-bounded'
  });
});
it('discovers tensor-field street tracing as a bounded planar network construction', () => {
  const operator = getGPUAnalysisOperator({
    package: '@luma-contributors/analysis/gpu-network',
    exportName: 'GPUTensorFieldStreetTracing'
  });
  expect(operator).toMatchObject({
    primaryCapability: 'raster-tensor-street-tracing',
    inputs: ['surface', 'parameters'],
    outputs: ['lines', 'network', 'surface'],
    coordinateModels: ['grid', 'planar'],
    cardinality: 'capacity-bounded',
    tier: 'scale',
    readback: 'none',
    status: expect.arrayContaining(['complete', 'validity', 'candidateOverflow', 'uncertainCount'])
  });
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'network'})).toContain(operator);
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'raster-tensor-street-tracing')
  ).toMatchObject({
    operators: [
      'GPUTensorFieldStreetTracing',
      'GPUStreetParcelExtraction',
      'GPUStreetParcelSubdivision'
    ],
    outputBound: 'capacity-bounded'
  });
});

it('discovers bounded planar street parcels and their source diagnostics', () => {
  const operator = getGPUAnalysisOperator({
    package: '@luma-contributors/analysis/gpu-network',
    exportName: 'GPUStreetParcelExtraction'
  });
  expect(operator).toMatchObject({
    primaryCapability: 'raster-tensor-street-tracing',
    inputs: ['network'],
    outputs: ['polygons', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    deterministic: true,
    tier: 'reference',
    readback: 'none',
    status: expect.arrayContaining([
      'complete',
      'inputIncomplete',
      'invalidCount',
      'unresolvedCount'
    ])
  });
  expect(queryGPUAnalysisOperators({input: 'network', output: 'polygons'})).toContain(operator);
});

it('discovers fixed-size camera range images with traversal status', () => {
  const operator = getGPUAnalysisOperator('GPUTerrainCameraRangeImage');
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    primaryCapability: 'terrain-camera-range-image',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    readback: 'none',
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached', 'unresolvedCount']
  });
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'summary'})).toContain(operator);
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'terrain-camera-range-image')
  ).toMatchObject({
    operators: ['GPUTerrainCameraRangeImage'],
    outputs: ['surface', 'summary'],
    outputBound: 'fixed-sized'
  });
});

it('discovers photo terrain draping with grid and per-photo outputs', () => {
  const operator = getGPUAnalysisOperator('GPUPhotoTerrainDrape');
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    primaryCapability: 'photo-terrain-drape',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    readback: 'none',
    status: ['complete', 'approximation']
  });
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'summary'})).toContain(operator);
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'photo-terrain-drape')
  ).toMatchObject({
    operators: ['GPUPhotoTerrainDrape'],
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    outputBound: 'fixed-sized'
  });
});

it('discovers skyline camera pose searches with mixed output sizes and compact status', () => {
  const operator = getGPUAnalysisOperator('GPUSkylineCameraPose');
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/gpu-terrain',
    primaryCapability: 'skyline-camera-pose',
    dimensionality: '3d',
    cardinality: 'mixed',
    tier: 'scale',
    readback: 'none',
    status: ['count', 'requiredCount', 'overflow']
  });
  expect(queryGPUAnalysisOperators({input: 'attributes', output: 'summary'})).toContain(operator);
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'skyline-camera-pose')
  ).toMatchObject({
    operators: ['GPUSkylineCameraPose'],
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    outputBound: 'mixed'
  });
});

it('discovers bounded absolute pose consensus for paired points', () => {
  const operator = getGPUAnalysisOperator('GPUAbsolutePoseConsensus');
  expect(operator).toMatchObject({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'absolute-pose-consensus',
    dimensionality: '3d',
    cardinality: 'mixed',
    tier: 'scale',
    readback: 'none',
    status: ['converged', 'iterationCount', 'iterationLimitReached', 'validity']
  });
  expect(queryGPUAnalysisOperators({input: 'points', output: 'summary'})).toContain(operator);
  expect(
    getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'absolute-pose-consensus')
  ).toMatchObject({
    operators: ['GPUAbsolutePoseConsensus'],
    inputs: ['points', 'parameters'],
    outputs: ['attributes', 'summary'],
    outputBound: 'mixed'
  });
});

it('keeps the original exports unchanged and adds the other entry points beside them', () => {
  // Consumers (the website inventory generator, the catalog) enumerate these.
  expect(GPU_SPATIAL_ANALYSIS_OPERATORS).toHaveLength(265);
  expect(GPU_SPATIAL_ANALYSIS_CAPABILITIES).toHaveLength(49);
  expect(GPU_SPATIAL_ANALYSIS_AUDIT.operatorCount).toBe(265);
  const packages = new Set(GPU_SPATIAL_ANALYSIS_OPERATORS.map(({package: name}) => name));
  // GPUParameterBuffer is catalogued here but exported only from analysis-core (STD-09).
  expect([...packages].sort()).toEqual([
    '@luma-contributors/analysis/analysis-core',
    '@luma-contributors/analysis/gpu-spatial-analysis',
    '@luma-contributors/analysis/gpu-terrain'
  ]);

  const all = getGPUAnalysisOperatorCatalog();
  // Count the historical inventory, the named catalogs and each additive registration.
  expect(all.length).toBe(
    265 +
      1 + // Network traversal adapter.
      1 + // Directed river reaches to CSR.
      1 + // Batched delta-stepping routing.
      1 + // Explicit graph Fourier coefficients.
      1 + // Graph neural operator.
      2 + // Raster model tensor preparation and restoration.
      1 + // Georeferenced model mask decoding.
      1 + // Decoded raster window ingestion.
      3 + // Inverse-problem testing helpers.
      3 + // Raster spectral factorization.
      457 +
      1 + // Bounded progressive density.
      2 + // Differentiable flow-field sampling and scalar lag fitting.
      1 + // Street parcel extraction.
      1 + // Synthetic road scene.
      1 + // Terrain profiles and directional edge costs.
      1 + // Street parcel subdivision.
      1 + // Paged branching terrain transport.
      1 + // Segregation counterfactual tables.
      1 + // Sparse Rank Markov transition counts.
      SPATIOTEMPORAL_REVIEW_OPERATORS.length +
      FITTING_KERNEL_OPERATORS.length +
      REUSED_ANALYSIS_OPERATORS.length +
      2 + // Named reference and local tessellation routes added after the historical catalog.
      1 + // Qualified network addVisibilityGraphRecipe, appended separately.
      2 + // GAP-03 nearest POIs and street statistics.
      2 + // GAP-03 street simplification and turn angles.
      1 + // Point-cloud coverage validity, registered alongside ground/surface operations.
      1 + // Bounded cloth ground filtering.
      1 + // Capacitated p-median.
      1 + // Kriging mutual information.
      1 + // Dynamic first-difference spatial panel regression.
      2 + // Viewshed coverage placement and mask preparation.
      1 + // Splat clearance corridor.
      1 + // Depth-assisted frame odometry.
      1 + // Incremental terrain cast shadow.
      1 + // Weighted planar sample elimination.
      2 + // Runoff rainfall calibration and multilevel Monte Carlo.
      1 + // Native runoff scenario ensemble.
      1 + // D-FINE object detection head.
      1 + // Host-paged D8 accumulation.
      1 + // Extent-based local frame recipe.
      1 + // Step-indexed simulation forcing.
      1 + // Minimum-count aggregate suppression.
      1 + // Exact-time interval overlap join.
      1 + // Fixed-hyperparameter BYM2 conditional mode.
      1 + // Diagonal embedding mixture.
      1 + // Static connected-stage and HAND inundation recipe.
      2 + // Panoptic and binary extent agreement.
      1 + // Local interferometric coherence.
      4 + // Radar backscatter and Sentinel-1 encoder preparation.
      4 + // Wave refraction, breaking, kinematic bathymetry and surf-zone metrics.
      1 + // Phase-resolving nearshore waves.
      1 + // Raster object classification recipe.
      1 + // Tiled raster export and GPU overviews.
      1 + // Raster band calibration.
      1 + // Band-kind-aware raster stack alignment recipe.
      1 + // Spatial Durbin impacts.
      1 + // Watershed seam evidence.
      2 + // Road tile preparation and prepared road extraction.
      2 + // Raster window execution and reduction.
      1 + // RPC00B forward projection.
      1 + // Raster orthorectification.
      1 + // Image height surface control parameter packer.
      3 + // RPC point transform and CPU graph operations.
      1 + // Raster ground control point warp.
      1 + // Raster dark object correction.
      1 + // Host LAS point-cloud ingestion.
      2 + // Host COPC paging and per-page GPU octree indexing.
      1 + // Partitioned Parquet table ingestion.
      1 + // Buffered tile feature merge.
      2 + // Splat triangle-soup welding and indexed expansion.
      2 + // Host Mesh Arrow ingress and indexed OBJ export.
      4 + // Hosted GeoArrow geometry port preparation, upload and materialization.
      1 + // Indexed mesh measures.
      1 + // Indexed mesh surface sampling.
      1 + // Quadric mesh simplification.
      1 + // Packed point-cloud coordinate views.
      1 + // Point-cloud plane segmentation.
      1 + // Point-cloud plot metrics.
      1 + // Classified point cloud to individual tree crowns.
      1 + // Capacity-bounded point-cloud sections.
      2 + // Point-cloud rule classification and agreement recipe.
      1 + // Weighted classification agreement.
      1 + // Stratified area-adjusted accuracy.
      1 + // Bounded histogram forest training.
      1 + // Global Poisson regression.
      2 + // Column correlation and principal components.
      3 + // Station stack recipe, lag difference and row projection.
      1 + // Raster spectral classification.
      1 + // Polygon attribute raster burn.
      1 + // Raster to points.
      2 + // Raster and H3 value exchange.
      1 + // Terrain DEM difference.
      1 + // Urban surface recipe.
      1 + // Urban sun journey recipe.
      1 + // Contour boxplot vector recipe.
      1 + // Infinite-slope stability screening.
      1 + // TIN to grid interpolation.
      1 + // Terrain wind projection.
      2 + // GPUNetworkStopTour, addNetworkStopTourLegPathRecipe.
      1 + // GPUVehicleRelocation.
      1 + // GPUTrafficAssignment.
      1 + // GPUFootprintRegularization.
      2 + // GPURasterGaussianExceedance, GPURasterChangeSignificance.
      1 + // GPURasterTopographicCorrection.
      2 + // GPURasterTrainingSamples, GPURasterTrainingFold.
      1 + // addRoofStatisticsRecipe.
      1 + // addShorelineChangeRecipe.
      1 + // addRegressionKrigingRecipe.
      1 + // GPUIndicatorKriging.
      1 + // GPUPartitionWindows.
      1 + // GPUTrajectoryConvoys.
      1 + // GPUCellWeights.
      1 + // GPUNetworkAudit.
      1 + // GPULinkClosureCriticality.
      54 + // Other splat analysis.
      40 + // Spatial perception registrations.
      18 + // Hydroclimate rasters.
      6 + // River hydraulics.
      6 + // Water optics.
      4 + // Landscape windows.
      6 // Radar interferometry.
  );
  expect(
    all
      .slice(0, 265)
      .map(
        ({
          cpuTwin: _cpuTwin,
          forms: _forms,
          outputDeclarations: _outputs,
          routes: _routes,
          ...operator
        }) => ({
          ...operator,
          status: operator.status === 'unknown' ? [] : operator.status
        })
      )
  ).toEqual(GPU_SPATIAL_ANALYSIS_OPERATORS);
  const capabilities = getGPUAnalysisCapabilityCatalog();
  // One more for phase-resolving nearshore waves.
  expect(capabilities).toHaveLength(380 + 1 + 29 + 1 + 5); // Includes five environmental raster families.
  expect(capabilities.slice(0, 49).map(({id}) => id)).toEqual(
    GPU_SPATIAL_ANALYSIS_CAPABILITIES.map(({id}) => id)
  );
  expect(new Set(capabilities.map(({id}) => id)).size).toBe(capabilities.length);
  for (const operator of all) {
    expect(capabilities.some(({id}) => id === operator.primaryCapability)).toBe(true);
  }
});

it('names the new capability families for what they do, never for a development wave', () => {
  const original = new Set(GPU_SPATIAL_ANALYSIS_CAPABILITIES.map(({id}) => id));
  for (const capability of getGPUAnalysisCapabilityCatalog()) {
    if (original.has(capability.id)) continue;
    expect(capability.id).toMatch(/^[a-z0-9]+(-[a-z0-9]+)*$/);
    if (capability.id === 'wave-refraction') {
      // "Wave" is the physical phenomenon in this family.
      expect(capability.operators).toEqual(
        expect.arrayContaining(['GPUWaveRefraction', 'GPUWaveBreaking'])
      );
    } else {
      expect(capability.id).not.toMatch(/^(expansion|coverage|wave|tranche|platform)-/);
    }
    expect(capability.operators.length).toBeGreaterThan(0);
  }
});

it('records a tier for every operator and the limits of every reference operator', () => {
  for (const operator of getGPUAnalysisOperatorCatalog()) {
    expect(['scale', 'reference', 'unknown'], operator.exportName).toContain(operator.tier);
    if (operator.tier === 'reference') {
      expect(
        (operator.limits?.length ?? 0) > 0 || Boolean(operator.limitation),
        `${operator.exportName} is a reference operator and must record its limits`
      ).toBe(true);
    }
    for (const limit of operator.limits ?? []) {
      expect(limit.maximum, `${operator.exportName} ${limit.name}`).toBeGreaterThan(0);
      expect(limit.reason, `${operator.exportName} ${limit.name}`).toBeTruthy();
      if (limit.source) {
        expect(existsSync(resolve(limit.source)), `${operator.exportName}: ${limit.source}`).toBe(
          true
        );
      }
    }
  }
  const reference = queryGPUAnalysisOperators({tier: 'reference'}).map(
    ({exportName}) => exportName
  );
  expect(reference).toContain('GPUNetworkFacilityOptimization');
  expect(reference).toContain('GPUCapacitatedPMedian');
  expect(reference).not.toContain('GPUNetworkFlow');
  expect(reference).not.toContain('GPUNetworkReachability');
});

it('discovers the fixed-margin segregation null by route tier', () => {
  const packageName = '@luma-contributors/analysis/gpu-spatial-analysis';
  const exportName = 'GPUSegregationChange';
  const reference = queryGPUAnalysisOperators({package: packageName, tier: 'reference'}).find(
    operator => operator.exportName === exportName
  );
  expect(reference).toMatchObject({
    tier: 'scale',
    routes: [
      {
        name: 'person-allocation',
        tier: 'reference',
        kind: 'hard-limit',
        scope: 'domain',
        unit: 'rows',
        maximum: 1024,
        appliesWhen: "randomization.model === 'person-allocation'"
      },
      {
        name: 'person-allocation-population',
        tier: 'reference',
        kind: 'hard-limit',
        scope: 'domain',
        unit: 'elements',
        maximum: 1024,
        appliesWhen: "randomization.model === 'person-allocation'"
      }
    ]
  });
  expect(queryGPUAnalysisOperators({package: packageName, tier: 'scale'})).toContain(reference);
});

it('discovers projected splat training as a planar reference operator', () => {
  const packageName = '@luma-contributors/analysis/splat-analysis';
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPUSplatTrainingStep'})
  ).toMatchObject({
    tier: 'reference',
    coordinateModels: ['grid', 'planar'],
    dimensionality: '2d',
    cardinality: 'mixed',
    status: ['approximation', 'candidateOverflow', 'complete', 'invalidCount'],
    readback: 'none'
  });
});
it('discovers splat contributors as local Cartesian operators with named limits', () => {
  const packageName = '@luma-contributors/analysis/splat-analysis';
  const operators = queryGPUAnalysisOperators({
    package: packageName,
    coordinateModel: 'local-cartesian'
  });
  const meshOperators = ['GPUMeshExpansion', 'GPUMeshWeld'];
  expect(operators.map(({exportName}) => exportName).sort()).toEqual(
    listExportedContributors(splatAnalysis).filter(
      exportName => exportName !== 'GPUSplatTrainingStep' && !meshOperators.includes(exportName)
    )
  );
  for (const exportName of meshOperators) {
    const operator = getGPUAnalysisOperator({package: packageName, exportName});
    expect(operator).toMatchObject({coordinateModels: ['mixed'], tier: 'scale'});
    expect(operator?.limits?.length ?? 0, exportName).toBeGreaterThan(0);
  }
  for (const operator of operators) {
    if (
      operator.exportName === 'GPUVolumeSplatFit' ||
      operator.exportName === 'GPUVolumeSplatFitSequence'
    ) {
      expect(operator.tier, operator.exportName).toBe('reference');
      expect(operator.limits?.length ?? 0, operator.exportName).toBeGreaterThan(0);
      continue;
    }
    expect(operator.tier, operator.exportName).toBe('scale');
    expect(operator.limits?.length ?? 0, operator.exportName).toBeGreaterThan(0);
  }
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPUSplatFrame'})?.limits
  ).toContainEqual(
    expect.objectContaining({name: 'GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT', maximum: 33554432})
  );
});

it('matches every splat operator status and named limit to its source declaration', () => {
  const entryFile = resolve('modules/analysis/src/splat-analysis/index.ts');
  const program = typescript.createProgram([entryFile], getRepositoryCompilerOptions());
  const checker = program.getTypeChecker();
  const entry = program.getSourceFile(entryFile)!;
  const symbols = new Map(
    checker
      .getExportsOfModule(checker.getSymbolAtLocation(entry)!)
      .map(symbol => [symbol.name, symbol])
  );
  const branches = (type: typescript.Type) => (type.isUnion() ? type.types : [type]);
  const memberTypes = (type: typescript.Type, name: string) =>
    branches(type).flatMap(branch => {
      const member = branch.getProperty(name);
      return member ? branches(checker.getTypeOfSymbolAtLocation(member, entry)) : [];
    });
  const operators = queryGPUAnalysisOperators({
    package: '@luma-contributors/analysis/splat-analysis'
  });
  for (const operator of operators) {
    const constructorType = checker.getTypeOfSymbolAtLocation(
      symbols.get(operator.exportName)!,
      entry
    );
    const props = constructorType.getConstructSignatures()[0].getParameters()[0];
    const propsType = checker.getTypeOfSymbolAtLocation(props, entry);
    const frameTypes = memberTypes(propsType, 'frames').flatMap(frames => {
      const frameType = checker.getIndexTypeOfType(frames, typescript.IndexKind.Number);
      return frameType ? branches(frameType) : [];
    });
    const outputs = [propsType, ...frameTypes].flatMap(owner => memberTypes(owner, 'output'));
    const statusNames = new Set(
      outputs.flatMap(output =>
        memberTypes(output, 'status').flatMap(status =>
          status.getProperties().map(field => field.name)
        )
      )
    );
    if (operator.exportName === 'GPUSplatBlockedTransportMorph') {
      expect(statusNames.size, operator.exportName).toBe(0);
      const diagnosticNames = new Set(
        outputs.flatMap(output =>
          memberTypes(output, 'blockDiagnostics').flatMap(diagnostics =>
            diagnostics.getProperties().map(field => field.name)
          )
        )
      );
      expect([...diagnosticNames].sort(), operator.exportName).toEqual([
        'approximation',
        'complete',
        'converged',
        'destinationMass',
        'destinationUnmatchedMass',
        'invalidCount',
        'iterationCount',
        'iterationLimitReached',
        'matchedMass',
        'maximumMarginalError',
        'sourceMass',
        'sourceUnmatchedMass',
        'unresolvedCount'
      ]);
    } else {
      expect(statusNames.size, operator.exportName).toBeGreaterThan(0);
    }
    expect(operator.status, operator.exportName).toEqual([...statusNames].sort());
    for (const limit of operator.limits ?? []) {
      const source = limit.source && program.getSourceFile(resolve(limit.source));
      const declaration =
        source &&
        source.statements
          .flatMap(statement =>
            typescript.isVariableStatement(statement)
              ? [...statement.declarationList.declarations]
              : []
          )
          .find(candidate => candidate.name.getText(source) === limit.name);
      const sourceModule = source && checker.getSymbolAtLocation(source);
      const exportedLimit = sourceModule
        ? checker.getExportsOfModule(sourceModule).find(symbol => symbol.name === limit.name)
        : undefined;
      const aliasedDeclaration =
        exportedLimit && exportedLimit.flags & typescript.SymbolFlags.Alias
          ? checker.getAliasedSymbol(exportedLimit).valueDeclaration
          : undefined;
      const variable = declaration ?? aliasedDeclaration;
      const type =
        variable && typescript.isVariableDeclaration(variable)
          ? checker.getTypeAtLocation(variable.name)
          : undefined;
      const label = `${operator.exportName}: ${limit.name}`;
      if (variable && limit.name === 'PROJECTION_MAXIMUM_CAMERA_GRADIENT_MAGNITUDE') {
        // The source derives this bound as a power of two, so its declaration type is number.
        expect(PROJECTION_MAXIMUM_CAMERA_GRADIENT_MAGNITUDE, label).toBe(limit.maximum);
        continue;
      }
      if (
        variable &&
        (limit.name === 'GPU_VOLUME_SPLAT_FIT_MAXIMUM_VOXELS' ||
          limit.name === 'GPU_SPLAT_TRIPLET_MAXIMUM_ROWS' ||
          limit.name === 'GPU_VOLUME_SPLAT_FIT_MAXIMUM_DENSITY' ||
          limit.name === 'GPU_MESH_CONVERSION_MAXIMUM_VERTICES')
      ) {
        // These constants are computed at module load and their declaration types are number.
        expect(splatAnalysis[limit.name], label).toBe(limit.maximum);
        continue;
      }
      expect(type && type.isNumberLiteral() && type.value, label).toBe(limit.maximum);
    }
  }
});

it('records the facility search limit as candidates, not demand rows', () => {
  const facility = getGPUAnalysisOperator('GPUNetworkFacilityOptimization');
  expect(facility?.limits?.find(({name}) => name === 'candidateCount')?.maximum).toBe(2 ** 20);
});

it('describes added operators with a summary, existing documentation and a spec', () => {
  const added = getGPUAnalysisOperatorCatalog().slice(265);
  for (const operator of added) {
    expect(operator.summary, operator.exportName).toBeTruthy();
    expect(existsSync(resolve(operator.evidence.tests)), operator.evidence.tests).toBe(true);
    expect(
      existsSync(resolve(operator.evidence.documentation)),
      operator.evidence.documentation
    ).toBe(true);
  }
});

it('marks temporal operators as 2d+time', () => {
  const temporal = queryGPUAnalysisOperators({dimensionality: '2d+time'}).map(
    ({exportName}) => exportName
  );
  for (const name of [
    'GPUNetworkTimeRouting',
    'GPUMapMatching',
    'GPUCalendarBuckets',
    'GPUTemporalReduction',
    'GPUTimeWindowFilter',
    'GPUStreamingWindowAggregation',
    'GPUSpaceTimeVariogram',
    'GPUChangeDetection',
    'GPURasterTemporal',
    'GPURasterSeasonalBreak',
    'GPUSolarIrradiance',
    // TC-08: operators of gpu-spatial-analysis that read times or tracks.
    'GPUObjectLineage',
    'GPUKnoxTest',
    'GPUMantelTest',
    'GPUEmergingHotSpots',
    'GPUSpatialMarkov',
    'GPUSpatialPanelRegression',
    'GPUTrajectoryMetrics',
    'GPUTrackSimilarity',
    'addSpaceTimeHotSpotsRecipe',
    'addPeriodComparisonRecipe',
    'addShorelineChangeRecipe',
    ...SPATIOTEMPORAL_REVIEW_OPERATORS.filter(
      ({dimensionality}) => dimensionality === '2d+time'
    ).map(({exportName}) => exportName)
  ]) {
    expect(temporal, name).toContain(name);
  }
  // Every trajectory contributor is time-aware.
  const untagged = getGPUAnalysisOperatorCatalog()
    .filter(({exportName}) => /^GPUTraj|^GPUTrack|^GPUMobility|^GPUModalSplit/.test(exportName))
    .filter(({dimensionality}) => dimensionality !== '2d+time')
    .map(({exportName}) => exportName);
  expect(untagged).toEqual([]);
});

it('finds time-series consumers of the dataframe and raster entry points by data kind', () => {
  const consumers = queryGPUAnalysisOperators({input: 'time-series'}).map(
    ({exportName}) => exportName
  );
  for (const name of [
    'GPUCalendarBuckets',
    'GPUCubeLayoutTranspose',
    'GPUPeriodIndex',
    'GPUTimeWordsRelative',
    'GPUStreamingWindowAggregation',
    'GPUValueCube',
    'GPUCellPeriodKeys',
    'GPURasterTemporal',
    'GPUChangeDetection',
    'GPUSpaceTimeCrossCorrelation',
    'GPUSpaceTimeKriging'
  ]) {
    expect(consumers, name).toContain(name);
  }
});

it('lists the parameter buffer as a helper and leaves it out of operator queries', () => {
  expect(getGPUAnalysisOperator('GPUParameterBuffer')?.role).toBe('helper');
  expect(queryGPUAnalysisOperators().map(({exportName}) => exportName)).not.toContain(
    'GPUParameterBuffer'
  );
  expect(
    queryGPUAnalysisOperators({includeHelpers: true}).map(({exportName}) => exportName)
  ).toContain('GPUParameterBuffer');
  // Counts of the original exports are unchanged: the helper is still listed.
  expect(GPU_SPATIAL_ANALYSIS_AUDIT.helperOperatorCount).toBe(1);
});

it('queries operators by package, tier and capability', () => {
  const network = queryGPUAnalysisOperators({
    package: '@luma-contributors/analysis/gpu-network'
  });
  expect(network.length).toBeGreaterThanOrEqual(37);
  expect(network.map(({exportName}) => exportName)).toContain('GPUNetworkReachability');
  expect(
    network.find(({exportName}) => exportName === 'GPUNetworkDeltaSteppingRouting')
  ).toMatchObject({
    primaryCapability: 'network-routing',
    coordinateModels: ['topological'],
    cardinality: 'capacity-bounded',
    inputs: ['network', 'attributes'],
    outputs: ['attributes'],
    tier: 'scale'
  });
  expect(network.find(({exportName}) => exportName === 'GPUGraphCoarsening')).toMatchObject({
    primaryCapability: 'network-construction',
    coordinateModels: ['topological'],
    cardinality: 'capacity-bounded',
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['network', 'attributes', 'summary']
  });
  expect(
    queryGPUAnalysisOperators({primaryCapability: 'pointcloud-ground'}).map(
      ({exportName}) => exportName
    )
  ).toEqual([
    'GPUPointCloudGround',
    'GPUPointCloudSMRF',
    'GPUPointCloudSurfaces',
    'GPUPointCloudCoverageValidity',
    'GPUPointCloudHeight'
  ]);
});

it('queries signed height over scattered ground by its transform capability', () => {
  const operators = queryGPUAnalysisOperators({primaryCapability: 'pointcloud-ground-height'});
  expect(operators.map(({exportName}) => exportName)).toEqual(['GPUPointCloudGroundHeight']);
  expect(operators[0]).toMatchObject({
    package: '@luma-contributors/analysis/pointcloud-analysis',
    tier: 'scale',
    inputs: ['points', 'attributes', 'surface', 'parameters'],
    outputs: ['attributes'],
    cardinality: 'source-sized',
    readback: 'none'
  });
});

it('queries cloth ground filtering by capability and sweep budget status', () => {
  const operators = queryGPUAnalysisOperators({
    package: '@luma-contributors/analysis/pointcloud-analysis',
    primaryCapability: 'pointcloud-cloth-ground',
    status: 'iterationLimitReached'
  });
  expect(operators.map(({exportName}) => exportName)).toEqual(['GPUPointCloudClothGround']);
  expect(operators[0]).toMatchObject({
    tier: 'scale',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['planar'],
    cardinality: 'mixed',
    semantics: 'approximate',
    readback: 'none',
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached', 'approximation']
  });
});
it('finds point-cloud rule labels and their agreement pipeline by capability', () => {
  const packageName = '@luma-contributors/analysis/pointcloud-analysis';
  const classification = queryGPUAnalysisOperators({
    package: packageName,
    primaryCapability: 'pointcloud-rule-classification',
    status: 'inputIncomplete'
  });
  expect(classification.map(({exportName}) => exportName)).toEqual([
    'GPUPointCloudRuleClassification'
  ]);
  expect(classification[0]).toMatchObject({
    tier: 'scale',
    cardinality: 'source-sized',
    coordinateModels: ['none'],
    status: ['complete', 'invalidCount', 'inputIncomplete'],
    readback: 'none'
  });
  const agreement = queryGPUAnalysisOperators({
    package: packageName,
    primaryCapability: 'pointcloud-rule-classification-agreement'
  });
  expect(agreement.map(({exportName}) => exportName)).toEqual([
    'addPointCloudRuleClassificationRecipe'
  ]);
  expect(agreement[0].forms?.recipeStages).toEqual([
    {package: packageName, exportName: 'GPUPointCloudRuleClassification', appliesWhen: 'always'},
    {
      package: '@luma-contributors/analysis/dataframe-analysis',
      exportName: 'GPUClassificationAgreement',
      appliesWhen: 'always'
    }
  ]);
});

it('queries the point-cloud rasterizer by its aggregation capability', () => {
  const packageName = '@luma-contributors/analysis/pointcloud-analysis';
  const operators = queryGPUAnalysisOperators({
    package: packageName,
    primaryCapability: 'pointcloud-rasterize'
  });
  expect(operators.map(({exportName}) => exportName)).toEqual(['GPUPointCloudRasterize']);
  expect(operators[0]).toMatchObject({
    tier: 'scale',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface'],
    cardinality: 'fixed-sized',
    status: ['complete']
  });
});

it('queries the point-cloud section by capability and candidate overflow', () => {
  const operators = queryGPUAnalysisOperators({
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    primaryCapability: 'pointcloud-section',
    status: 'candidateOverflow'
  });
  expect(operators.map(({exportName}) => exportName)).toEqual(['GPUPointCloudSection']);
  expect(operators[0]).toMatchObject({
    tier: 'scale',
    inputs: ['points', 'lines', 'attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['planar'],
    cardinality: 'capacity-bounded',
    readback: 'none',
    status: ['count', 'requiredCount', 'overflow', 'candidateOverflow', 'complete', 'validity']
  });
});

it('registers COPC paging separately from per-page GPU indexing', () => {
  const packageName = '@luma-contributors/analysis/pointcloud-analysis';
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'COPCPointCloudPages'})
  ).toMatchObject({
    primaryCapability: 'copc-point-cloud-pages',
    cardinality: 'capacity-bounded',
    tier: 'reference'
  });
  expect(
    getGPUAnalysisOperator({package: packageName, exportName: 'GPUCOPCPageOctree'})
  ).toMatchObject({
    primaryCapability: 'copc-page-octree',
    cardinality: 'capacity-bounded',
    tier: 'scale',
    status: ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete', 'approximation'],
    readback: 'none'
  });
});

it('queries the point-cloud voxel centroids by their aggregation capability', () => {
  const operators = queryGPUAnalysisOperators({
    package: '@luma-contributors/analysis/pointcloud-analysis',
    primaryCapability: 'pointcloud-voxel-centroids'
  });
  expect(operators.map(({exportName}) => exportName)).toEqual(['GPUPointCloudVoxelCentroids']);
  expect(operators[0]).toMatchObject({
    tier: 'scale',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'voxel-grid'],
    cardinality: 'fixed-sized',
    status: ['complete']
  });
});

it('queries point-cloud normal orientation by capability and convergence status', () => {
  const operators = queryGPUAnalysisOperators({
    package: '@luma-contributors/analysis/pointcloud-analysis',
    primaryCapability: 'pointcloud-normal-orientation',
    status: 'iterationLimitReached'
  });
  expect(operators.map(({exportName}) => exportName)).toEqual(['GPUPointCloudNormalOrientation']);
  expect(operators[0]).toMatchObject({
    tier: 'scale',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar', 'local-cartesian'],
    cardinality: 'source-sized',
    readback: 'none',
    status: [
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'candidateOverflow',
      'inputIncomplete'
    ]
  });
});

it('queries bounded point-cloud plane segmentation and its named graph form', () => {
  const packageName = '@luma-contributors/analysis/pointcloud-analysis';
  const operators = queryGPUAnalysisOperators({
    package: packageName,
    primaryCapability: 'pointcloud-plane-segmentation',
    status: 'overflow'
  });
  expect(operators.map(({exportName}) => exportName)).toEqual(['GPUPointCloudPlaneSegmentation']);
  expect(operators[0]).toMatchObject({
    tier: 'scale',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    cardinality: 'mixed',
    semantics: 'approximate',
    readback: 'none',
    forms: {gpu: {package: packageName, exportName: 'GPUPointCloudPlaneSegmentationOperation'}}
  });
});

it('classifies extracted preparation and exact summaries as operations, and their arithmetic/upload building blocks as helpers', () => {
  for (const operator of REUSED_ANALYSIS_OPERATORS) {
    expect(getGPUAnalysisOperator(operator.exportName)).toBe(operator);
    expect(operator.evidence.contract).not.toBe('unaudited');
  }
  for (const helper of [
    'makeDecimal128WordVectors',
    'makeDecimal128SelectionExpression',
    'makeInteger64RangeSelectionExpression',
    'mergeNumericNarrowingReports',
    'runWideNumericKernel',
    'splitBigIntToWords'
  ] as const) {
    expect(dataframeAnalysis[helper]).toBeTypeOf('function');
    expect(getGPUAnalysisOperator(helper)).toBeUndefined();
  }
});

it('RCP-107 discovers both named tessellation routes in the qualified urban family', () => {
  const packageName = '@luma-contributors/analysis/gpu-spatial-analysis' as const;
  const cases = [
    [
      'addBuildingTessellationReferenceRecipe',
      ['lines', 'polygons', 'attributes'],
      [
        'count',
        'requiredCount',
        'overflow',
        'candidateOverflow',
        'requiredRingCount',
        'ringCount',
        'uncertainCount',
        'nodedSegmentRequiredCount'
      ],
      'dissolved polygon rings',
      'result.outputs[i].status',
      64
    ],
    [
      'addLocalBuildingTessellationRecipe',
      ['lines', 'polygons', 'attributes', 'parameters'],
      ['count', 'requiredCount', 'overflow', 'candidateOverflow', 'invalidCount'],
      'convex polygon pieces',
      'result.status',
      1000000
    ]
  ] as const;
  const family = getGPUAnalysisCapabilityCatalog().find(
    record => record.id === 'building-and-street-analysis'
  );
  for (const [exportName, inputs, status, representation, statusPath, maximum] of cases) {
    const operator = getGPUAnalysisOperator({package: packageName, exportName});
    expect(operator, exportName).toBeDefined();
    expect(operator?.primaryCapability).toBe('building-and-street-analysis');
    expect(operator?.inputs).toEqual(inputs);
    expect(operator?.outputs).toEqual(['polygons', 'attributes', 'summary']);
    expect(operator?.status).toEqual(status);
    expect(operator?.summary).toContain(representation);
    expect(operator?.limitation).toContain(statusPath);
    expect(
      operator?.limits?.find(limit => limit.name === 'buildingCount (per call)')?.maximum
    ).toBe(maximum);
    expect(family?.operators).toContain(exportName);
    expect(family?.operatorIdentities).toContainEqual({package: packageName, exportName});
  }
});

it('GEO-129 records package-qualified CPU and GPU operation forms without extra contributors', () => {
  const packageName = '@luma-contributors/analysis/gpu-spatial-analysis' as const;
  for (const [exportName, cpu, gpu] of [
    [
      'GPUConstrainedDelaunayTriangulation',
      'CPUConstrainedDelaunayTriangulationOperation',
      'GPUConstrainedDelaunayTriangulationOperation'
    ],
    [
      'GPUDelaunayTessellation',
      'CPUDelaunayTessellationOperation',
      'GPUDelaunayTessellationOperation'
    ],
    ['GPUMinimumBounds', 'CPUMinimumBoundsOperation', 'GPUMinimumBoundsOperation'],
    [
      'GPUPolygonTriangulation',
      'CPUPolygonTriangulationOperation',
      'GPUPolygonTriangulationOperation'
    ]
  ]) {
    const operator = getGPUAnalysisOperator({package: packageName, exportName});
    expect(operator?.forms, exportName).toMatchObject({
      cpu: {package: packageName, exportName: cpu},
      gpu: {package: packageName, exportName: gpu}
    });
    for (const form of [operator?.forms?.cpu, operator?.forms?.gpu]) {
      expect(form).toBeDefined();
      if (!form) throw new Error('Missing graph form');
      expect(ENTRY_POINTS[form.package]?.[form.exportName], form.exportName).toBeTypeOf('function');
      expect(getGPUAnalysisOperator(form)).toBeUndefined();
    }
  }
  expect(GPU_SPATIAL_ANALYSIS_OPERATORS).toHaveLength(265);
});

it('review B4 queries the dispatcher by its route kinds without a network result', () => {
  const names = [
    'addBuildingTessellationRecipe',
    'addBuildingTessellationReferenceRecipe',
    'addLocalBuildingTessellationRecipe'
  ];
  // Both routes accept building attributes. Only local props accept a parameter view.
  for (const [input, expected] of [
    ['attributes', names],
    ['parameters', ['addBuildingTessellationRecipe', 'addLocalBuildingTessellationRecipe']]
  ] as const) {
    expect(
      queryGPUAnalysisOperators({input, output: 'summary'})
        .map(record => record.exportName)
        .filter(name => names.includes(name))
        .sort()
    ).toEqual([...expected].sort());
  }
  for (const query of [queryGPUAnalysisOperators, queryGPUSpatialAnalysisOperators]) {
    expect(
      query({input: 'parameters', output: 'summary'}).map(record => record.exportName)
    ).toContain('addBuildingTessellationRecipe');
    expect(
      query({input: 'points', output: 'network'}).map(record => record.exportName)
    ).not.toContain('addBuildingTessellationRecipe');
  }
  expect(getGPUAnalysisOperator('addBuildingTessellationRecipe')?.inputs).toEqual([
    'lines',
    'polygons',
    'attributes',
    'parameters'
  ]);
  expect(getGPUAnalysisOperator('addBuildingTessellationRecipe')?.outputs).toEqual([
    'polygons',
    'attributes',
    'summary'
  ]);
});

it('classifies ensemble reliability outputs with mixed row counts', () => {
  const capability = getGPUAnalysisCapabilityCatalog().find(
    ({id}) => id === 'ensemble-reliability'
  );
  expect(capability?.outputBound).toBe('mixed');
  expect(getGPUAnalysisOperator('GPUEnsembleReliability')?.cardinality).toBe('mixed');
});
it('classifies sensitivity estimates and their scalar completion certificate', () => {
  const capability = getGPUAnalysisCapabilityCatalog().find(
    ({id}) => id === 'dataframe-sensitivity-indices'
  );
  expect(capability).toMatchObject({
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    outputBound: 'mixed',
    operators: ['GPUSensitivityIndices']
  });
  expect(getGPUAnalysisOperator('GPUSensitivityIndices')).toMatchObject({
    cardinality: 'mixed',
    coordinateModels: ['none'],
    status: ['complete'],
    readback: 'none'
  });
});

it('reports label conflicts as both pairs and an adjacency network', () => {
  const capability = getGPUAnalysisCapabilityCatalog().find(
    ({id}) => id === 'label-conflict-graph'
  );
  expect(capability?.outputs).toEqual(['pairs', 'attributes', 'summary', 'network']);
  expect(
    queryGPUAnalysisOperators({output: 'network'}).map(({exportName}) => exportName)
  ).toContain('GPULabelConflictGraph');
});

it('registers image skyline detection with fixed pixel and column outputs', () => {
  const capability = getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'image-skyline');
  expect(capability).toMatchObject({
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    outputBound: 'fixed-sized'
  });
  expect(getGPUAnalysisOperator('GPUImageSkyline')).toMatchObject({
    cardinality: 'fixed-sized',
    status: [
      'complete',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'invalidCount',
      'approximation'
    ],
    readback: 'none'
  });
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'attributes'})).toEqual(
    expect.arrayContaining([expect.objectContaining({exportName: 'GPUImageSkyline'})])
  );
});

it('registers depth-guided image dehazing as a GPU raster transform with fixed outputs', () => {
  const exportName = 'GPUImageHazeFit';
  expect(getGPUAnalysisCapabilityCatalog().find(({id}) => id === 'image-haze-fit')).toMatchObject({
    operators: [exportName],
    stage: 'transform',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    outputBound: 'fixed-sized'
  });
  expect(getGPUAnalysisOperator(exportName)).toMatchObject({
    package: '@luma-contributors/analysis/raster-analysis',
    cardinality: 'fixed-sized',
    status: expect.arrayContaining(['approximation', 'iterationLimitReached', 'invalidCount']),
    readback: 'none'
  });
  expect(queryGPUAnalysisOperators({input: 'surface', output: 'summary'})).toEqual(
    expect.arrayContaining([expect.objectContaining({exportName})])
  );
});

it('finds every catalog identity by its case-insensitive export name', () => {
  const missing = queryGPUAnalysisOperators().filter(
    operator =>
      !searchGPUAnalysisTasks(operator.exportName.toLowerCase()).some(
        result =>
          result.score === 100 &&
          result.identity.package === operator.package &&
          result.identity.exportName === operator.exportName
      )
  );
  expect(missing.map(operator => operator.exportName).slice(0, 10)).toEqual([]);
  expect(searchGPUAnalysisTasks('gpurasterndvi')[0]?.owner).toBe('upstream');
  expect(searchGPUAnalysisTasks('gpuhotspotanalysisrecipe')[0]).toMatchObject({
    identity: {exportName: 'addHotSpotAnalysisRecipe'},
    score: 100
  });
});
