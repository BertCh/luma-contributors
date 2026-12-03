// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as raster from '@luma-contributors/analysis/raster-analysis';
import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {Buffer} from '@luma.gl/core';
import {createGPUCopyCommandNode, type GPUCommandNode} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, vi} from 'vitest';
import * as terrain from '../../../src/gpu-terrain/index';
import * as spatial from '../../../src/gpu-spatial-analysis/index';
import {compileProjectionProgram} from '@luma.gl/graph/gpu-project';
import * as network from '../../../src/gpu-network/index';
import {
  GPUCrossVariogram,
  GPUSpaceTimeVariogram
} from '../../../src/dataframe-analysis/pair-statistics/gpu-cross-variogram';
import {GPUMarkedPointStatistics} from '../../../src/dataframe-analysis/pair-statistics/gpu-marked-point-statistics';
import {planMobileSAMDecoder} from '../../../src/raster-analysis/segment-anything/mobile-sam-decoder';
import {
  band as imageBand,
  outputViews as matchOutputViews
} from '../../gpu-raster/image-feature-match/xfeat-test-data';
import {planMobileSAMEncoder} from '../../../src/raster-analysis/segment-anything/mobile-sam-encoder';
import {resolveMobileSAMGrid} from '../../../src/raster-analysis/segment-anything/mobile-sam-parameters';
import {planEfficientTAMFrame} from '../../../src/raster-analysis/video-segment-anything/efficienttam-frame';
import {EFFICIENT_TAM_MAXIMUM_POINTS} from '../../../src/raster-analysis/video-segment-anything/efficienttam-parameters';
import {
  createHitOutput,
  createSolveOutput
} from '../../gpu-raster/view-factor-radiosity/radiosity-test-ports';
import {
  getDeclaredNodes,
  type KernelAuditCase,
  type KernelAuditContext
} from './kernel-audit-context';
import {EXPANSION_RECIPE_CASES} from './cases-expansion-recipes';
import {randomWeights, skyBand} from '../../gpu-raster/sky-segmentation/sky-test-data';
import {makeConfidenceOutput} from '../../gpu-raster/prediction-confidence/prediction-confidence-test-outputs';
import {getStreetOutputs} from '../../gpu-raster/tensor-street-tracing/street-tracing-fixture';
import {makeModel} from '../../gpu-raster/model-tensor/model-tensor-fixtures';
import {
  band as lightGlueBand,
  outputViews as lightGlueOutputs
} from '../../gpu-raster/image-feature-match-lightglue/lightglue-test-data';
import {
  ALIKED_WEIGHTS,
  LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH,
  LIGHTGLUE_LAYER_WEIGHTS,
  LIGHTGLUE_PROJECTION_WEIGHTS
} from '../../../src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-parameters';

/** Maximal bounded shapes are transient declarations, never CPU allocations or GPU execution. */
const GRID: GPURasterMetadata = {
  width: 128,
  height: 128,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'area'
};
const CELL_COUNT = 16384;
function band(
  context: KernelAuditContext,
  format: 'float32' | 'sint32' = 'float32'
): GPURasterBufferBand {
  return {
    id: 'source',
    format,
    storage: {kind: 'buffer', values: context.view(format, CELL_COUNT)},
    validity: context.view('uint32', CELL_COUNT),
    noDataValue: -9999,
    scale: 2,
    offset: 1
  } as GPURasterBufferBand;
}
function convergence(context: KernelAuditContext) {
  return {converged: context.view('uint32', 1)};
}
function rasterOutput(context: KernelAuditContext) {
  return {
    values: context.view('float32', CELL_COUNT),
    validity: context.view('uint32', CELL_COUNT)
  };
}
const cases: KernelAuditCase[] = [];
function add(exportName: string, name: string, build: KernelAuditCase['build']) {
  cases.push({exportName, name, build});
}

add(
  'GPUViewFactorHits',
  'maximum element and CSR capacities with 32-bit radix keys',
  ({graph, view}) => {
    const elementCount = raster.GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT;
    const grid = raster.makeGPURasterMetadata({width: elementCount / 2, height: 2});
    const elevation = raster.makeGPURasterBand(view('float32', elementCount), grid, {
      validity: view('uint32', elementCount)
    });
    graph.add(
      new raster.GPUViewFactorHits({
        grid,
        elevation,
        includeWalls: false,
        maximumRayCells: raster.GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS,
        maximumVisibilityBytes: raster.GPU_VIEW_FACTOR_MAXIMUM_VISIBILITY_BYTES,
        samplesPerElement: Math.floor(raster.GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT / elementCount),
        parameters: view('uint32', raster.GPU_VIEW_FACTOR_HITS_PARAMETER_LENGTH),
        output: createHitOutput(
          (name, format, length) => view(format, length, name),
          elementCount,
          raster.GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT
        )
      })
    );
  }
);

for (const [name, extraRows] of [
  ['core RGB scratch bound with wide transitions and all outputs', 0],
  ['RGB scratch above the core binding limit', 1]
] as const) {
  add('GPUImageSkyline', name, context => {
    const {device, graph, view} = context;
    const width = 32;
    const height = Math.floor(device.limits.maxStorageBufferBindingSize / (12 * width)) + extraRows;
    const pixelCount = width * height;
    graph.add(
      context.construct(raster.GPUImageSkyline, {
        device,
        grid: {width, height},
        image: {
          id: 'photo',
          format: 'uint32',
          storage: {kind: 'buffer', values: view('uint32', pixelCount)},
          validity: view('uint32', pixelCount)
        },
        parameters: view('float32', raster.GPU_IMAGE_SKYLINE_PARAMETER_LENGTH),
        maximumRowStep: height,
        output: {
          skylineRow: view('float32', width),
          confidence: view('float32', width),
          skyMask: view('uint32', pixelCount),
          skyProbability: view('float32', pixelCount),
          validity: view('uint32', width),
          status: {
            complete: view('uint32', 1),
            iterationCount: view('uint32', 1),
            converged: view('uint32', 1),
            iterationLimitReached: view('uint32', 1),
            approximation: view('uint32', 1),
            invalidCount: view('uint32', 1)
          }
        }
      })
    );
  });
}

add(
  'GPUImageSkySegmentation',
  'resized RGBA, random checkpoint and all outputs',
  ({device, graph, view}) => {
    const grid = {width: 9, height: 7};
    const modelSize = {width: 6, height: 4};
    const pixelCount = grid.width * grid.height;
    graph.add(
      new raster.GPUImageSkySegmentation({
        device,
        grid,
        modelSize,
        image: skyBand(view('uint32', pixelCount), view('uint32', pixelCount)),
        weights: randomWeights().bytes,
        parameters: view('float32', 1),
        output: {
          skyProbability: view('float32', pixelCount),
          rawSkyProbability: view('float32', pixelCount),
          skyMask: view('uint32', pixelCount),
          validity: view('uint32', pixelCount),
          skylineRow: view('float32', grid.width),
          skylineValidity: view('uint32', grid.width),
          status: {complete: view('uint32', 1)}
        }
      })
    );
  }
);

add(
  'GPURasterGuidedFilter',
  'RGB guide with masked scan windows and replay epsilon',
  ({device, graph, view}) => {
    const grid = {width: 33, height: 17};
    const cellCount = grid.width * grid.height;
    const sourceBand = () => skyBand(view('float32', cellCount), view('uint32', cellCount));
    graph.add(
      new raster.GPURasterGuidedFilter({
        device,
        grid,
        source: sourceBand(),
        guide: [sourceBand(), sourceBand(), sourceBand()],
        radius: 12,
        parameters: view('float32', 1),
        output: {
          values: view('float32', cellCount),
          validity: view('uint32', cellCount),
          status: {complete: view('uint32', 1)}
        }
      })
    );
  }
);

for (const configuration of [
  {name: 'core sample scratch limit with dilation and all outputs', extraRows: 0, iterations: 32},
  {name: 'sample scratch above the core binding limit', extraRows: 1, iterations: 32},
  {name: 'robust rounds above the iteration limit', extraRows: 0, iterations: 33}
]) {
  add('GPUImageHazeFit', configuration.name, context => {
    const {device, graph, view} = context;
    const width = 512;
    const height =
      device.limits.maxStorageBufferBindingSize / (16 * width) + configuration.extraRows;
    const pixelCount = width * height;
    const sourceBand = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', pixelCount)},
      validity: view('uint32', pixelCount)
    });
    graph.add(
      context.construct(raster.GPUImageHazeFit, {
        device,
        grid: {...GRID, width, height},
        image: {red: sourceBand('red'), green: sourceBand('green'), blue: sourceBand('blue')},
        range: sourceBand('range'),
        mask: view('uint32', pixelCount),
        skyMask: view('uint32', pixelCount),
        parameters: view('float32', raster.GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH),
        depthEdgeRadius: 8,
        maximumIterations: configuration.iterations,
        output: {
          airlight: view('float32', 3),
          extinction: view('float32', 3),
          darkRadiance: view('float32', 3),
          dehazed: view('float32x3', pixelCount),
          validity: view('uint32', pixelCount),
          skySampleCount: view('uint32', 1),
          bandCount: view('uint32', 1),
          status: {
            approximation: view('uint32', 1),
            complete: view('uint32', 1),
            converged: view('uint32', 1),
            invalidCount: view('uint32', 1),
            iterationCount: view('uint32', 1),
            iterationLimitReached: view('uint32', 1)
          }
        }
      })
    );
  });
}

add('GPURadiositySolve', 'maximum element, CSR and iteration capacities', ({graph, view}) => {
  const elementCount = raster.GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT;
  const capacity = raster.GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT;
  graph.add(
    new raster.GPURadiositySolve({
      hits: {
        offsets: view('uint32', elementCount + 1),
        targets: view('uint32', capacity),
        weights: view('float32', capacity),
        validity: view('uint32', elementCount),
        status: {complete: view('uint32', 1)}
      },
      emission: view('float32', elementCount),
      reflectance: view('float32', elementCount),
      parameters: view('float32', raster.GPU_RADIOSITY_SOLVE_PARAMETER_LENGTH),
      maximumIterations: raster.GPU_RADIOSITY_MAXIMUM_ITERATIONS,
      output: createSolveOutput((name, format, length) => view(format, length, name), elementCount)
    })
  );
});

for (const method of ['nearest', 'inverse-distance'] as const)
  add('GPURasterFillNoData', `${method}, radius256, calibrated masked signed band`, context => {
    context.graph.add(
      new raster.GPURasterFillNoData({
        grid: GRID,
        input: band(context, 'sint32'),
        maximumDistance: 256,
        method,
        output: {
          ...rasterOutput(context),
          filled: context.view('uint32', CELL_COUNT),
          status: {invalidCount: context.view('uint32', 1)}
        }
      })
    );
  });
for (const method of ['nearest', 'inverse-distance', 'gdal-four-quadrant'] as const)
  add(
    'GPURasterFillProvenance',
    `${method}, radius256, calibrated signed band and all ports`,
    context => {
      context.graph.add(
        new raster.GPURasterFillProvenance({
          grid: GRID,
          input: band(context, 'sint32'),
          maximumDistance: 256,
          method,
          affineParameters: context.view(
            'float32',
            raster.GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH
          ),
          variogramParameters: context.view(
            'float32',
            raster.GPU_RASTER_FILL_PROVENANCE_VARIOGRAM_PARAMETER_LENGTH
          ),
          output: {
            ...rasterOutput(context),
            filled: context.view('uint32', CELL_COUNT),
            provenance: context.view('uint32', CELL_COUNT),
            nearestObservedDistance: context.view('float32', CELL_COUNT),
            sampleCount: context.view('uint32', CELL_COUNT),
            standardDeviation: context.view('float32', CELL_COUNT),
            semivariance: context.view('float32', CELL_COUNT),
            status: {invalidCount: context.view('uint32', 1)}
          }
        })
      );
    }
  );
for (const borderMode of ['clamp', 'nodata'] as const)
  for (const noDataPolicy of ['propagate', 'ignore'] as const)
    add('GPURasterRankFilter', `radius8 ${borderMode} ${noDataPolicy}, every output`, context => {
      context.graph.add(
        new raster.GPURasterRankFilter({
          grid: GRID,
          input: band(context),
          radius: 8,
          quantile: 1,
          borderMode,
          noDataPolicy,
          output: {...rasterOutput(context), changed: context.view('uint32', CELL_COUNT)}
        })
      );
    });
for (const method of ['dilation', 'erosion'] as const)
  for (const connectivity of [4, 8] as const)
    add('GPURasterReconstruction', `${method} ${connectivity}-connected,128 rounds`, context => {
      context.graph.add(
        new raster.GPURasterReconstruction({
          grid: GRID,
          marker: context.view('float32', CELL_COUNT),
          mask: context.view('float32', CELL_COUNT),
          method,
          connectivity,
          maximumIterations: 128,
          output: {...rasterOutput(context), status: convergence(context)}
        })
      );
    });
for (const connectivity of [4, 8] as const)
  add('GPURasterFillHoles', `${connectivity}-connected,128 rounds`, context => {
    context.graph.add(
      new raster.GPURasterFillHoles({
        grid: GRID,
        input: context.view('uint32', CELL_COUNT),
        connectivity,
        maximumIterations: 128,
        output: {values: context.view('uint32', CELL_COUNT), status: convergence(context)}
      })
    );
  });
add(
  'GPURasterOpticalFlow',
  'maximum pixel and refinement budgets with masks and history',
  context => {
    const {graph, view} = context;
    const width = raster.MAXIMUM_RASTER_OPTICAL_FLOW_AXIS;
    const pixelCount = raster.MAXIMUM_RASTER_OPTICAL_FLOW_PIXELS;
    const maximumIterations = raster.MAXIMUM_RASTER_OPTICAL_FLOW_ITERATIONS;
    const layout = raster.getRaftSmallWeightLayout();
    const maskedBand = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', pixelCount)},
      validity: view('uint32', pixelCount)
    });
    const components = (length: number) => ({
      u: view('float32', length),
      v: view('float32', length)
    });
    graph.add(
      new raster.GPURasterOpticalFlow({
        grid: {width, height: pixelCount / width},
        first: [maskedBand('first-red'), maskedBand('first-green'), maskedBand('first-blue')],
        second: [maskedBand('second-red'), maskedBand('second-green'), maskedBand('second-blue')],
        weights: {values: view('float32', layout.elementCount), layout},
        normalization: 'minus-one-to-one',
        maximumIterations,
        output: {
          flow: components(pixelCount),
          validity: view('uint32', pixelCount),
          perIteration: components(pixelCount * maximumIterations),
          status: {
            complete: view('uint32', 1),
            converged: view('uint32', 1),
            iterationCount: view('uint32', 1),
            iterationLimitReached: view('uint32', 1)
          }
        }
      })
    );
  }
);
function makeVideoPointTrackingAuditProps(
  {device, graph, view}: KernelAuditContext,
  frameCount: number,
  queryCount: number
): raster.GPUVideoPointTrackingProps {
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const grid = {width: 32, height: 16};
  const initialGrid = {width: 16, height: 16};
  const pixelCount = grid.width * grid.height * frameCount;
  const rowCount = frameCount * queryCount;
  const tensorLengths = Object.entries(raster.getBootsTapirWeightLayout().tensors).map(
    ([name, shape]) => [name, shape.reduce((product, axis) => product * axis, 1)] as const
  );
  const zeroSlab = view(
    'float32',
    Math.max(...tensorLengths.map(([, length]) => length)),
    'zero-tensor-weights'
  );
  const weights = Object.fromEntries(
    tensorLengths.map(([name, length]) => [
      name,
      graph.createDataView(zeroSlab.buffer, {format: 'float32', length})
    ])
  );
  return {
    device,
    grid,
    frameCount,
    queryCount,
    initialGrid,
    video: view('float32', pixelCount * 3),
    mask: view('uint32', pixelCount),
    queries: view('float32', queryCount * 3),
    weights,
    output: {
      positions: view('float32', rowCount * 2),
      occlusion: view('float32', rowCount),
      expectedDistance: view('float32', rowCount),
      validity: view('uint32', rowCount),
      status: {
        complete: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}

add('GPUVideoPointTracking', 'full three-grid mixer schedule with all outputs', context => {
  const props = makeVideoPointTrackingAuditProps(context, 3, 2);
  context.graph.add(
    new raster.GPUVideoPointTracking({
      ...props,
      refinementGrids: [
        {width: 16, height: 16},
        {width: 32, height: 32},
        {width: 48, height: 48}
      ],
      maximumIterations: 12
    })
  );
});
add('GPUVideoPointTracking', 'maximum square model grid near the core binding limit', context => {
  const props = makeVideoPointTrackingAuditProps(context, 7, 1);
  context.graph.add(
    new raster.GPUVideoPointTracking({
      ...props,
      initialGrid: {width: 512, height: 512},
      maximumIterations: 0
    })
  );
});
add('GPUVideoPointTracking', 'model axis is not a multiple of sixteen', context => {
  const props = makeVideoPointTrackingAuditProps(context, 3, 2);
  context.construct(raster.GPUVideoPointTracking, {
    ...props,
    initialGrid: {width: 17, height: 16}
  });
});
add('GPUVideoPointTracking', 'round budget above the configured schedule', context => {
  const props = makeVideoPointTrackingAuditProps(context, 3, 2);
  context.construct(raster.GPUVideoPointTracking, {...props, maximumIterations: 5});
});
add(
  'GPUVideoPointTracking',
  'backbone activation scratch above the core binding limit',
  context => {
    const props = makeVideoPointTrackingAuditProps(context, 8, 1);
    context.graph.add(
      context.construct(raster.GPUVideoPointTracking, {
        ...props,
        initialGrid: {width: 512, height: 512},
        maximumIterations: 0
      })
    );
  }
);
for (const [width, height, description] of [
  [518, 518, 'default maximum native grid with masks and status'],
  [39, 26, 'rectangular grid with RGB and position interpolation']
] as const) {
  add('GPURasterMonocularDepth', description, ({device, graph, view}) => {
    const pixelCount = width * height;
    const layout = raster.getMonocularDepthWeightLayout();
    const band = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', pixelCount)},
      validity: view('uint32', pixelCount)
    });
    graph.add(
      new raster.GPURasterMonocularDepth({
        device,
        grid: {width, height},
        image: [band('red'), band('green'), band('blue')],
        weights: {buffers: layout.bufferLengths.map(length => view('float32', length))},
        output: {
          depth: view('float32', pixelCount),
          validity: view('uint32', pixelCount),
          status: {complete: view('uint32', 1)}
        }
      })
    );
  });
}
for (const [width, viewCount, description] of [
  [14, 3, 'three-view saddle-balanced scene with all raster and camera outputs'],
  [518, 8, 'maximum width and view count on one patch row']
] as const) {
  add('GPUImageMultiviewDepth', description, ({device, graph, view}) => {
    // NullDevice reports WebGL values for these limits.
    Object.assign(device.limits, {
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256
    });
    const height = 14;
    const pixelCount = width * height * viewCount;
    const layout = raster.getMultiviewDepthWeightLayout();
    const band = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', pixelCount)},
      validity: view('uint32', pixelCount)
    });
    graph.add(
      new raster.GPUImageMultiviewDepth({
        device,
        grid: {width, height},
        viewCount,
        image: [band('red'), band('green'), band('blue')],
        weights: {buffers: layout.shardLengths.map(length => view('float32', length))},
        output: {
          depth: view('float32', pixelCount),
          confidence: view('float32', pixelCount),
          validity: view('uint32', pixelCount),
          extrinsics: view('float32', viewCount * 12),
          intrinsics: view('float32', viewCount * 9),
          status: {complete: view('uint32', 1)}
        }
      })
    );
  });
}
for (const [name, imageAxisIncrease, hypothesisIncrease] of [
  ['maximum checkpoint profile with masked RGB and affine fit', 0, 0],
  ['image width above the maximum', 1, 0],
  ['affine hypotheses above the maximum', 0, 1]
] as const) {
  add('GPUImageFeatureMatch', name, context => {
    const {graph, view} = context;
    const axis = raster.MAXIMUM_XFEAT_IMAGE_AXIS;
    const grid = {width: axis, height: axis};
    const keypointCount = raster.MAXIMUM_XFEAT_KEYPOINT_COUNT;
    const layout = raster.getXFeatWeightLayout();
    const makeBand = () => imageBand(view('float32', axis * axis), view('uint32', axis * axis));
    const image = () => ({grid, bands: [makeBand(), makeBand(), makeBand()] as const});
    const first = {...image(), grid: {...grid, width: axis + imageAxisIncrease}};
    graph.add(
      context.construct(raster.GPUImageFeatureMatch, {
        first,
        second: image(),
        weights: {layout, shards: layout.shardLengths.map(length => view('float32', length))},
        keypointCount,
        maximumIterations: raster.MAXIMUM_XFEAT_AFFINE_HYPOTHESES + hypothesisIncrease,
        parameters: view('float32', raster.XFEAT_PARAMETER_COUNT),
        output: matchOutputViews(
          (id, format, length) => view(format, length, id),
          keypointCount,
          keypointCount,
          true
        )
      })
    );
  });
}
add('GPUImageFeatureMatchLightGlue', 'nine layers with masked RGB and tiled attention', context => {
  const {graph, view} = context;
  const grid = {width: 1024, height: 1024};
  const pixelCount = grid.width * grid.height;
  const makeBand = () => lightGlueBand(view('float32', pixelCount), view('uint32', pixelCount));
  const image = () => ({
    grid,
    bands: [makeBand(), makeBand(), makeBand()] as const
  });
  const keypointCount = 1024;
  const maximumIterations = raster.LIGHTGLUE_LAYER_COUNT;
  graph.add(
    new raster.GPUImageFeatureMatchLightGlue({
      first: image(),
      second: image(),
      keypointCount,
      maximumIterations,
      weights: {
        aliked: view('float32', ALIKED_WEIGHTS.length),
        projection: view('float32', LIGHTGLUE_PROJECTION_WEIGHTS.length),
        layers: LIGHTGLUE_LAYER_WEIGHTS.map(layout => view('float32', layout.length)),
        assignment: view('float32', maximumIterations * LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH)
      },
      parameters: view('float32', raster.LIGHTGLUE_PARAMETER_COUNT),
      output: lightGlueOutputs((id, format, length) => view(format, length, id), keypointCount)
    })
  );
});
for (const [width, height, tokenBudget, description] of [
  [518, 518, raster.IMAGE_GEOMETRY_DEFAULT_TOKENS, 'default checkpoint profile with RGB validity'],
  [43, 19, 2, 'rectangular patch grid with antialiasing and position interpolation']
] as const) {
  add('GPUImageGeometryEstimate', description, ({device, graph, view}) => {
    const pixelCount = width * height;
    const layout = raster.getImageGeometryWeightLayout();
    const band = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', pixelCount)},
      validity: view('uint32', pixelCount)
    });
    graph.add(
      new raster.GPUImageGeometryEstimate({
        device,
        grid: {width, height},
        tokenBudget,
        image: [band('red'), band('green'), band('blue')],
        weights: {layout, buffers: layout.bufferLengths.map(length => view('float32', length))},
        output: {
          pointMap: view('float32x3', pixelCount),
          depth: view('float32', pixelCount),
          normals: view('float32x3', pixelCount),
          validity: view('uint32', pixelCount),
          fieldOfView: view('float32x2', 1),
          cameraBoundary: view('uint32', 1),
          status: {
            complete: view('uint32', 1),
            approximation: view('uint32', 1),
            converged: view('uint32', 1),
            iterationCount: view('uint32', 1),
            iterationLimitReached: view('uint32', 1)
          }
        }
      })
    );
  });
}
function makeHeightSurfaceAuditInputs({view}: KernelAuditContext) {
  const makeCalibratedBand = (id: string) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', CELL_COUNT)},
    validity: view('uint32', CELL_COUNT),
    calibration: view('float32', raster.GPU_IMAGE_HEIGHT_SURFACE_BAND_PARAMETER_LENGTH)
  });
  const output = {
    heights: view('float32', CELL_COUNT),
    validity: view('uint32', CELL_COUNT),
    status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
  };
  return {grid: GRID, inputComplete: view('uint32', 1), output, makeCalibratedBand};
}

add('GPUImageHeightSurface', 'nadir with live calibration and input completeness', context => {
  const {makeCalibratedBand, ...base} = makeHeightSurfaceAuditInputs(context);
  context.graph.add(
    new raster.GPUImageHeightSurface({
      ...base,
      mode: 'nadir',
      prediction: makeCalibratedBand('prediction')
    })
  );
});
for (const [name, extraAnchors] of [
  ['relative oblique with all ports and maximum ground controls', 0],
  ['relative oblique with ground controls above the maximum', 1]
] as const) {
  add('GPUImageHeightSurface', name, context => {
    const {makeCalibratedBand, ...base} = makeHeightSurfaceAuditInputs(context);
    const {graph, view} = context;
    graph.add(
      context.construct(raster.GPUImageHeightSurface, {
        ...base,
        mode: 'oblique',
        imageGrid: GRID,
        terrain: makeCalibratedBand('terrain'),
        depth: makeCalibratedBand('depth'),
        parameters: view('float32', raster.GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH),
        depthKind: 'relative-inverse-z',
        anchors: view(
          'uint32x2',
          raster.GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT + extraAnchors
        )
      })
    );
  });
}
const denseFeaturesMaximumAxis = raster.IMAGE_DENSE_FEATURES_MAXIMUM_INPUT_SIZE;
for (const {model, width, height, publishPixels, description} of [
  {
    model: raster.IMAGE_DENSE_FEATURES_SMALL_MODEL,
    width: denseFeaturesMaximumAxis,
    height: denseFeaturesMaximumAxis,
    publishPixels: false,
    description: 'maximum default DINOv3 image with masked RGB and patch validity'
  },
  {
    model: {...raster.IMAGE_DENSE_FEATURES_DEPTH_ANYTHING_SMALL_MODEL, blockCount: 1},
    width: 28,
    height: 14,
    publishPixels: true,
    description: 'DINOv2 rectangular position interpolation and pixel embeddings'
  }
]) {
  add('GPUImageDenseFeatures', description, ({device, graph, view}) => {
    const pixelCount = width * height;
    const patchCount = pixelCount / model.patchSize ** 2;
    const layout = raster.getImageDenseFeaturesWeightLayout(model);
    const band = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', pixelCount)},
      validity: view('uint32', pixelCount)
    });
    graph.add(
      new raster.GPUImageDenseFeatures({
        device,
        model,
        grid: {width, height},
        image: [band('red'), band('green'), band('blue')],
        weights: {layout, buffers: layout.bufferLengths.map(length => view('float32', length))},
        output: {
          patchEmbeddings: view('float32', patchCount * model.embeddingWidth),
          patchValidity: view('uint32', patchCount),
          ...(publishPixels && {
            pixelEmbeddings: view('float32', pixelCount * model.embeddingWidth),
            pixelValidity: view('uint32', pixelCount)
          }),
          status: {complete: view('uint32', 1)}
        }
      })
    );
  });
}
add(
  'GPUImageObjectDetection',
  'RF-DETR Small with masked RGB, maximum class columns and detection capacity',
  ({device, graph, view}) => {
    Object.defineProperty(device, 'limits', {
      value: {
        ...device.limits,
        maxBindGroups: 4,
        maxBindingsPerBindGroup: 1000,
        minStorageBufferOffsetAlignment: 256
      }
    });
    const width = 512;
    const height = 512;
    const classCount = 256;
    const capacity = 300;
    const model = 'small';
    const layout = raster.getImageObjectDetectionWeightLayout({model, classCount});
    const band = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', width * height)},
      validity: view('uint32', width * height)
    });
    graph.add(
      new raster.GPUImageObjectDetection({
        device,
        grid: {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'},
        model,
        classCount,
        image: [band('red'), band('green'), band('blue')],
        weights: {buffers: layout.bufferLengths.map(length => view('float32', length))},
        parameters: view('float32', raster.IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH),
        output: {
          boxes: view('float32x4', capacity),
          scores: view('float32', capacity),
          classIds: view('uint32', capacity),
          queryIds: view('uint32', capacity),
          status: {
            count: view('uint32', 1),
            requiredCount: view('uint32', 1),
            overflow: view('uint32', 1),
            complete: view('uint32', 1),
            invalidCount: view('uint32', 1)
          }
        }
      })
    );
  }
);
add(
  'GPUTiledInference',
  'maximum channel and scratch counts with a masked, calibrated output window',
  ({graph, view}) => {
    const grid = raster.makeGPURasterMetadata({width: 33, height: 17});
    const tileWidth = 17;
    const tileHeight = 9;
    const halo = 1;
    const predictionChannelCount = raster.MAXIMUM_TILED_INFERENCE_CHANNEL_COUNT;
    const outputBounds = [2, 2, 13, 7] as const;
    const window = raster
      .planGPUTiledInference({grid, tileWidth, tileHeight, halo, receptiveFieldRadius: 1})
      .getWindow(outputBounds);
    const inputCellCount = window.inputGrid.width * window.inputGrid.height;
    const cellCount = window.outputGrid.width * window.outputGrid.height;
    const values = view('float32', inputCellCount);
    const validity = view('uint32', inputCellCount);
    const calibration = view('float32', 4);
    const predictionLength = cellCount * predictionChannelCount;
    const scratchByteLengths = Array.from({length: 256}, () => Uint32Array.BYTES_PER_ELEMENT);
    const maximumTileBatchByteLength =
      (3 * tileWidth * tileHeight * predictionChannelCount + predictionLength) *
        Float32Array.BYTES_PER_ELEMENT +
      scratchByteLengths.length * Uint32Array.BYTES_PER_ELEMENT;
    graph.add(
      new raster.GPUTiledInference({
        grid,
        tileWidth,
        tileHeight,
        halo,
        blend: 'gaussian',
        outputBounds,
        maximumTileBatchByteLength,
        graphPartition: {index: 0, correction: view('float32', predictionLength)},
        input: Array.from({length: raster.MAXIMUM_TILED_INFERENCE_CHANNEL_COUNT}, (_, channel) => ({
          id: `band-${channel}`,
          format: 'float32',
          storage: {kind: 'buffer', values},
          validity,
          calibration
        })),
        model: {
          receptiveFieldRadius: 1,
          predictionChannelCount,
          maximumCommandNodeCount: 1,
          scratchByteLengths,
          addTileToGraph(tileGraph, tile) {
            tileGraph.add(
              createGPUCopyCommandNode({
                id: `${tile.id}-identity`,
                resources: [
                  {buffer: tile.input, usage: 'copy-source'},
                  {buffer: tile.prediction, usage: 'copy-destination'}
                ],
                compile: () => ({
                  encode: ({commandEncoder, getBuffer}) =>
                    commandEncoder.copyBufferToBuffer({
                      sourceBuffer: getBuffer(tile.input),
                      sourceOffset: tile.input.byteOffset,
                      destinationBuffer: getBuffer(tile.prediction),
                      destinationOffset: tile.prediction.byteOffset,
                      size: tile.input.length * tile.input.rowByteLength
                    })
                })
              })
            );
          }
        },
        output: {
          values: view('float32', predictionLength),
          weightSum: view('float32', cellCount),
          validity: view('uint32', cellCount),
          labels: view('uint32', cellCount),
          status: {
            tileCount: view('uint32', 1),
            batchCount: view('uint32', 1),
            budgetLimitedBatchCount: view('uint32', 1),
            complete: view('uint32', 1),
            approximation: view('uint32', 1)
          }
        }
      })
    );
  }
);
for (const [modelVersion, name] of [
  [2, 'V2 Dynamic U-Net with two encoders, overlapping tiles and final softmax'],
  [3, 'V3 Dynamic U-Net with two encoders, overlapping tiles and final softmax'],
  [4, 'segmentation-models-pytorch U-Net with two encoders and final softmax']
] as const) {
  add('GPURasterCloudMask', name, ({device, graph, view}) => {
    Object.assign(device.limits, {
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 16,
      minStorageBufferOffsetAlignment: 256
    });
    const grid = raster.makeGPURasterMetadata({width: 48, height: 32, cellSize: 10});
    const cellCount = grid.width * grid.height;
    const input = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount)
    });
    const weights = (['regnety_004', 'edgenext_small'] as const).map(encoder => ({
      encoder,
      buffers: raster
        .planRasterCloudMaskWeights({modelVersion, encoder})
        .bufferLengths.map((length, index) =>
          graph.createDataView(
            graph.importBuffer({
              id: `${encoder}-weights-${index}`,
              byteLength: length * Float32Array.BYTES_PER_ELEMENT,
              usage: Buffer.STORAGE
            }),
            {format: 'float32', length}
          )
        )
    }));
    graph.add(
      new raster.GPURasterCloudMask({
        device,
        grid,
        modelVersion,
        tileWidth: 32,
        tileHeight: 32,
        halo: 8,
        maximumTileBatchByteLength: 8 * 1024 ** 2,
        input: [input('red'), input('green'), input('near-infrared')],
        weights,
        output: {
          probabilities: view('float32', 4 * cellCount),
          labels: view('uint32', cellCount),
          validity: view('uint32', cellCount),
          weightSum: view('float32', cellCount),
          status: {
            complete: view('uint32', 1),
            approximation: view('uint32', 1),
            tileCount: view('uint32', 1),
            batchCount: view('uint32', 1),
            budgetLimitedBatchCount: view('uint32', 1)
          }
        }
      })
    );
  });
}
add('GPUImageSegmentAnything', 'default maximum image encode with RGB validity', context => {
  const {device, graph, view} = context;
  const configuration = raster.MOBILE_SAM_CONFIGURATION;
  const {imageSize} = configuration;
  const grid = resolveMobileSAMGrid('audit-mobile-sam-encode', imageSize, imageSize, imageSize);
  const program = planMobileSAMEncoder(configuration, grid, [true, true, true]);
  const weights = Object.fromEntries(
    Array.from(program.weightGroups, ([name, tensor]) => [name, view('float32', tensor.length)])
  );
  const sizes = raster.getMobileSAMOutputSizes(grid, 0, false, false, configuration);
  const pixelCount = grid.width * grid.height;
  const band = (id: string): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32', pixelCount)},
    validity: view('uint32', pixelCount)
  });
  graph.add(
    new raster.GPUImageSegmentAnything({
      stage: 'encode',
      device,
      grid,
      configuration,
      image: [band('red'), band('green'), band('blue')],
      weights,
      output: {embedding: view('float32', sizes.embedding), status: {complete: view('uint32', 1)}}
    })
  );
});
add(
  'GPUImageSegmentAnything',
  'default maximum image multimask decode with points and box',
  context => {
    const {device, graph, view} = context;
    const configuration = raster.MOBILE_SAM_CONFIGURATION;
    const {imageSize} = configuration;
    const grid = resolveMobileSAMGrid('audit-mobile-sam-decode', imageSize, imageSize, imageSize);
    const pointCount = raster.MOBILE_SAM_MAXIMUM_POINTS;
    const program = planMobileSAMDecoder(configuration, grid, {
      pointCount,
      box: true,
      multimask: true,
      inputComplete: true,
      promptEmbedding: true
    });
    const weights = Object.fromEntries(
      Array.from(program.weightGroups, ([name, tensor]) => [name, view('float32', tensor.length)])
    );
    const sizes = raster.getMobileSAMOutputSizes(grid, pointCount, true, true, configuration);
    graph.add(
      new raster.GPUImageSegmentAnything({
        stage: 'decode',
        device,
        grid,
        configuration,
        weights,
        embedding: view('float32', sizes.embedding),
        inputStatus: {complete: view('uint32', 1)},
        points: {
          count: pointCount,
          coordinates: view('float32', pointCount * 2),
          labels: view('uint32', pointCount)
        },
        box: view('float32', 4),
        multimask: true,
        output: {
          maskLogits: view('float32', sizes.maskLogits),
          lowResolutionLogits: view('float32', sizes.lowResolutionLogits),
          iou: view('float32', sizes.iou),
          promptEmbedding: view('float32', sizes.promptEmbedding),
          status: {complete: view('uint32', 1)}
        }
      })
    );
  }
);
for (const [prompt, name] of [
  ['points and box', 'maximum RGB frame with points and box'],
  ['binary mask', 'maximum RGB frame with binary mask conditioning'],
  ['none', 'maximum prompt-free RGB tracking frame']
] as const) {
  const stage = prompt === 'none' ? 'track' : 'initialize';
  add('GPUVideoSegmentAnything', name, context => {
    const {device, graph, view} = context;
    Object.assign(device.limits, {
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256
    });
    const configuration = raster.EFFICIENT_TAM_CONFIGURATION;
    const grid = {width: 1024, height: 1024};
    const pointCount = prompt === 'points and box' ? EFFICIENT_TAM_MAXIMUM_POINTS : 0;
    const hasBox = prompt === 'points and box';
    const hasMask = prompt === 'binary mask';
    const program = planEfficientTAMFrame(configuration, grid, {
      initialize: stage === 'initialize',
      imageValidity: [true, true, true],
      pointCount,
      hasBox,
      hasMask
    });
    const sizes = raster.getGPUVideoSegmentAnythingOutputSizes(grid, configuration);
    const weights = Object.fromEntries(
      Array.from(program.weightGroups, ([name, tensor]) => [name, view('float32', tensor.length)])
    );
    const band = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', sizes.maskLogits)},
      validity: view('uint32', sizes.maskLogits)
    });
    graph.add(
      new raster.GPUVideoSegmentAnything({
        device,
        grid,
        configuration,
        stage,
        image: [band('red'), band('green'), band('blue')],
        weights,
        memory: view('float32', sizes.memory),
        memoryState: view('uint32', sizes.memoryState),
        points: pointCount
          ? {
              count: pointCount,
              coordinates: view('float32', pointCount * 2),
              labels: view('uint32', pointCount)
            }
          : undefined,
        box: hasBox ? view('float32', 4) : undefined,
        maskPrompt: hasMask ? view('uint32', configuration.imageSize ** 2) : undefined,
        output: {
          maskLogits: view('float32', sizes.maskLogits),
          lowResolutionLogits: view('float32', sizes.lowResolutionLogits),
          iou: view('float32', sizes.iou),
          objectScoreLogit: view('float32', sizes.objectScoreLogit),
          status: {complete: view('uint32', sizes.complete)}
        }
      })
    );
  });
}
add('GPUImageSegmentAnything2', 'Hiera-Tiny image encode with RGB validity', context => {
  const {device, graph, view} = context;
  // The null device leaves these limits unset. Supply WebGPU's portable limits for attention.
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const grid = {width: 1024, height: 1024};
  const sizes = raster.getSAM2OutputSizes(grid);
  const weights = Object.fromEntries(
    Object.entries(raster.getSAM2WeightLayout('encode').groupLengths).map(([name, length]) => [
      name,
      view('float32', length)
    ])
  );
  const pixelCount = grid.width * grid.height;
  const band = (id: string): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32', pixelCount)},
    validity: view('uint32', pixelCount)
  });
  graph.add(
    new raster.GPUImageSegmentAnything2({
      stage: 'encode',
      device,
      grid,
      weights,
      image: [band('red'), band('green'), band('blue')],
      output: {
        embedding: view('float32', sizes.embedding),
        highResolutionFeatures: [
          view('float32', sizes.highResolutionFeatures[0]),
          view('float32', sizes.highResolutionFeatures[1])
        ],
        status: {complete: view('uint32', 1)}
      }
    })
  );
});
for (const multimask of [true, false]) {
  add(
    'GPUImageSegmentAnything2',
    multimask ? 'three masks with all prompt types' : 'dynamic single mask with all prompt types',
    context => {
      const {device, graph, view} = context;
      const grid = {width: 1024, height: 1024};
      const sizes = raster.getSAM2OutputSizes(grid, multimask);
      const weights = Object.fromEntries(
        Object.entries(raster.getSAM2WeightLayout('decode').groupLengths).map(([name, length]) => [
          name,
          view('float32', length)
        ])
      );
      const pointCount = 64;
      graph.add(
        new raster.GPUImageSegmentAnything2({
          stage: 'decode',
          device,
          grid,
          weights,
          multimask,
          features: {
            embedding: view('float32', sizes.embedding),
            highResolutionFeatures: [
              view('float32', sizes.highResolutionFeatures[0]),
              view('float32', sizes.highResolutionFeatures[1])
            ],
            status: {complete: view('uint32', 1)}
          },
          points: {
            count: pointCount,
            coordinates: view('float32', 2 * pointCount),
            labels: view('uint32', pointCount)
          },
          box: view('float32', 4),
          maskPrompt: view('float32', 256 * 256),
          output: {
            lowResolutionLogits: view('float32', sizes.lowResolutionLogits),
            maskLogits: view('float32', sizes.maskLogits),
            iou: view('float32', sizes.iou),
            objectScoreLogit: view('float32', sizes.objectScoreLogit),
            status: {complete: view('uint32', 1)}
          }
        })
      );
    }
  );
}
const PROMPT_EXTRACTION_GRID: GPURasterMetadata = {
  width: 1024,
  height: 256,
  affine: [2, 1, 100, 1, -3, 200],
  pixelInterpretation: 'area'
};

function importPromptAuditView<Format extends 'float32' | 'uint32'>(
  {graph}: KernelAuditContext,
  id: string,
  format: Format,
  length: number
) {
  const buffer = graph.importBuffer({
    id,
    byteLength: 4 * length,
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  return graph.createDataView(buffer, {format, length});
}

add('addPromptExtractionImageRecipe', 'maximum source grid with imported cache', context => {
  const {graph, view} = context;
  const grid = PROMPT_EXTRACTION_GRID;
  const cellCount = grid.width * grid.height;
  const configuration = raster.MOBILE_SAM_CONFIGURATION;
  const modelGrid = resolveMobileSAMGrid(
    'audit-prompt-encode',
    grid.width,
    grid.height,
    configuration.imageSize
  );
  const program = planMobileSAMEncoder(configuration, modelGrid, [true, true, true]);
  const weights = Object.fromEntries(
    Array.from(program.weightGroups, ([name, tensor]) => [name, view('float32', tensor.length)])
  );
  const output = {
    embedding: importPromptAuditView(
      context,
      'prompt-embedding',
      'float32',
      raster.getMobileSAMOutputSizes(grid, 0, false, false, configuration).embedding
    ),
    status: {complete: importPromptAuditView(context, 'prompt-encode-complete', 'uint32', 1)}
  };
  const band = (id: string): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32', cellCount)},
    validity: view('uint32', cellCount)
  });
  raster.addPromptExtractionImageRecipe(graph, {
    grid,
    configuration,
    image: [band('red'), band('green'), band('blue')],
    weights,
    output
  });
});

function makePromptExtractionAuditProps(context: KernelAuditContext) {
  const {view} = context;
  const grid = PROMPT_EXTRACTION_GRID;
  const cellCount = grid.width * grid.height;
  const configuration = raster.MOBILE_SAM_CONFIGURATION;
  const pointCount = raster.MOBILE_SAM_MAXIMUM_POINTS;
  const modelGrid = resolveMobileSAMGrid(
    'audit-prompt-decode',
    grid.width,
    grid.height,
    configuration.imageSize
  );
  const program = planMobileSAMDecoder(configuration, modelGrid, {
    pointCount,
    box: true,
    multimask: true,
    inputComplete: true,
    promptEmbedding: false
  });
  const weights = Object.fromEntries(
    Array.from(program.weightGroups, ([name, tensor]) => [name, view('float32', tensor.length)])
  );
  const lengths = raster.getMobileSAMOutputSizes(grid, pointCount, true, true, configuration);
  return {
    cache: {
      grid,
      configuration,
      embedding: importPromptAuditView(context, 'prompt-embedding', 'float32', lengths.embedding),
      status: {complete: importPromptAuditView(context, 'prompt-encode-complete', 'uint32', 1)}
    },
    weights,
    pointCount,
    hasBox: true,
    multimask: true,
    parameters: view('uint32', 2 + 3 * pointCount + 4),
    output: {
      mask: {
        values: view('uint32', cellCount),
        validity: view('uint32', cellCount),
        status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
      },
      polygons: {
        positions: view('float32x2', 5 * cellCount),
        ringOffsets: view('uint32', cellCount + 1),
        polygonOffsets: view('uint32', cellCount + 1),
        polygonClassValue: view('uint32', cellCount),
        polygonArea: view('float32', cellCount),
        sourceFeatureRows: view('uint32', cellCount),
        status: {
          count: view('uint32', 1),
          requiredCount: view('uint32', 1),
          ringCount: view('uint32', 1),
          requiredRingCount: view('uint32', 1),
          vertexCount: view('uint32', 1),
          requiredVertexCount: view('uint32', 1),
          overflow: view('uint32', 1),
          complete: view('uint32', 1)
        }
      }
    }
  } satisfies raster.GPUPromptExtractionRecipeProps;
}

add(
  'addPromptExtractionRecipe',
  'maximum source grid, multimask, points and box with all polygon ports',
  context => {
    raster.addPromptExtractionRecipe(context.graph, makePromptExtractionAuditProps(context));
  }
);
add('addPromptExtractionRecipe', 'grid cell count above the maximum', context => {
  const props = makePromptExtractionAuditProps(context);
  const grid = {...props.cache.grid, height: props.cache.grid.height + 1};
  context.declare(raster.addPromptExtractionRecipe, context.graph, {
    ...props,
    cache: {...props.cache, grid}
  });
});
add('addPromptExtractionRecipe', 'point count above the maximum', context => {
  const props = makePromptExtractionAuditProps(context);
  context.declare(raster.addPromptExtractionRecipe, context.graph, {
    ...props,
    pointCount: props.pointCount + 1
  });
});
add('addPromptExtractionRecipe', 'prompt view shorter than the declared shape', context => {
  const props = makePromptExtractionAuditProps(context);
  const parameters = context.view('uint32', props.parameters.length - 1);
  context.declare(raster.addPromptExtractionRecipe, context.graph, {...props, parameters});
});
for (const qkNorm of [false, true]) {
  add(
    'GPUTesseraNanoEncoder',
    qkNorm ? 'maximum batch, QK norm and int8' : 'ordinary Nano layout',
    context => {
      const pixelCount = qkNorm ? raster.TESSERA_NANO_MAXIMUM_PIXEL_COUNT : 4;
      const opticalCount = qkNorm ? raster.TESSERA_NANO_MAXIMUM_OBSERVATIONS : 8;
      const descendingCount = 2;
      const ascendingCount = qkNorm ? opticalCount - descendingCount : 3;
      const weightLayout = raster.getTesseraNanoWeightLayout(qkNorm);
      const dimensions = raster.TESSERA_NANO_EMBEDDING_DIMENSIONS;
      context.graph.add(
        new raster.GPUTesseraNanoEncoder({
          pixelCount,
          sentinel2: {
            observationCount: opticalCount,
            observations: context.view('float32', pixelCount * opticalCount * 11),
            mask: context.view('uint32', pixelCount * opticalCount)
          },
          sentinel1Ascending: {
            observationCount: ascendingCount,
            observations: context.view('float32', pixelCount * ascendingCount * 3)
          },
          sentinel1Descending: {
            observationCount: descendingCount,
            observations: context.view('float32', pixelCount * descendingCount * 3)
          },
          weights: context.view('float32', weightLayout.elementCount),
          weightLayout,
          output: {
            vectors: context.view('float32', pixelCount * dimensions),
            validity: context.view('uint32', pixelCount),
            status: {invalidCount: context.view('uint32', 1)},
            ...(qkNorm && {
              quantized: {
                words: context.view('uint32', (pixelCount * dimensions) / 4),
                scales: context.view('float32', pixelCount)
              }
            })
          }
        })
      );
    }
  );
}
function auditPrithviEncoder(
  {device, graph, view, construct}: KernelAuditContext,
  width: number,
  height: number,
  frameCount: number
): void {
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const pixelCount = width * height;
  const patchCount = pixelCount / (16 * 16);
  const frame = (): raster.PrithviRasterFrame => {
    const band = (id: raster.PrithviHLSBand): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', pixelCount)},
      validity: view('uint32', pixelCount)
    });
    return {
      blue: band('blue'),
      green: band('green'),
      red: band('red'),
      narrowNir: band('narrowNir'),
      swir1: band('swir1'),
      swir2: band('swir2')
    };
  };
  const maximumWeightBufferBytes = 2 * 1024 * 1024;
  const layout = raster.getPrithviEncoderWeightLayout(maximumWeightBufferBytes);
  graph.add(
    construct(raster.GPURasterPrithviEncoder, {
      grid: {width, height, affine: [30, 0, 0, 0, -30, 0], pixelInterpretation: 'area'},
      frames: Array.from({length: frameCount}, frame),
      weights: layout.bufferLengths.map(length => view('float32', length)),
      maximumWeightBufferBytes,
      temporalCoordinates: view('float32', frameCount * 2),
      locationCoordinates: view('float32', 2),
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', datum: 'EPSG:4326'},
      output: {
        vectors: view('float32', patchCount * frameCount * 192),
        validity: view('uint32', patchCount),
        status: {complete: view('uint32', 1)}
      }
    })
  );
}
add('GPURasterPrithviEncoder', 'maximum HLS tile with masks and both coordinate views', context =>
  auditPrithviEncoder(context, 224, 224, 4)
);
add('GPURasterPrithviEncoder', 'acquisition count above the maximum', context =>
  auditPrithviEncoder(context, 16, 16, 5)
);
add('GPURasterPrithviEncoder', 'grid axis above the maximum', context =>
  auditPrithviEncoder(context, 240, 16, 1)
);
add(
  'GPURasterGalileoEncoder',
  'Tiny with all group families, 1535 tokens and both output scales',
  ({device, graph, view}) => {
    Object.assign(device.limits, {
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256
    });
    const width = 56;
    const patchSize = 8;
    const timeCount = 4;
    const pixelCount = width ** 2;
    const patchCount = (width / patchSize) ** 2;
    const dimensions = 192;
    const model = 'tiny';
    const bandLengths: [readonly raster.GalileoEncoderGroup[], number][] = [
      [
        ['S1', 'S2_RGB', 'S2_Red_Edge', 'S2_NIR_10m', 'S2_NIR_20m', 'S2_SWIR', 'NDVI'],
        pixelCount * timeCount
      ],
      [['SRTM', 'DW', 'WC'], pixelCount],
      [['ERA5', 'TC', 'VIIRS'], timeCount],
      [['LS', 'location', 'DW_static', 'WC_static'], 1]
    ];
    const groups: raster.GPURasterGalileoEncoderProps['groups'] = Object.fromEntries(
      bandLengths.flatMap(([names, length]) =>
        names.map(name => [
          name,
          raster.getGalileoEncoderGroupBands(name).map(
            (id): GPURasterBufferBand<'float32'> => ({
              id,
              format: 'float32',
              storage: {kind: 'buffer', values: view('float32', length)},
              validity: view('uint32', length),
              noDataValue: -9999
            })
          )
        ])
      )
    );
    const embedding = (count: number) => ({
      vectors: view('float32', count * dimensions),
      validity: view('uint32', count)
    });
    graph.add(
      new raster.GPURasterGalileoEncoder({
        model,
        grid: {...GRID, width, height: width},
        patchSize,
        timeCount,
        groups,
        months: view('uint32', timeCount),
        parameters: view('float32', 1),
        weights: view('float32', raster.getGalileoEncoderWeightLength(model, patchSize)),
        output: {
          patches: embedding(patchCount),
          pixels: embedding(pixelCount),
          status: {complete: view('uint32', 1)}
        }
      })
    );
  }
);
add(
  'GPUFourierNeuralOperator',
  'rectangular grid, maximum hidden channels and signed modes through Nyquist',
  ({device, graph, view}) => {
    Object.assign(device.limits, {
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256
    });
    const grid = {...GRID, width: 8, height: 4};
    const cellCount = grid.width * grid.height;
    const inputChannelCount = 2;
    const hiddenChannelCount = raster.MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT;
    const outputChannelCount = 3;
    const layers = [
      {modeCountX: 3, modeCountY: 2, activation: 'identity'},
      {modeCountX: 5, modeCountY: 3, activation: 'gelu'}
    ] as const;
    const affine = (inputs: number, outputs: number) => ({
      weights: view('float32', inputs * outputs),
      bias: view('float32', outputs)
    });
    graph.add(
      new raster.GPUFourierNeuralOperator({
        grid,
        inputChannelCount,
        hiddenChannelCount,
        outputChannelCount,
        layers,
        input: {
          values: view('float32', cellCount * inputChannelCount),
          validity: view('uint32', cellCount)
        },
        weights: {
          lifting: affine(inputChannelCount, hiddenChannelCount),
          layers: layers.map(({modeCountX}, index) => ({
            spectralWeights: view(
              'float32',
              (index === 0 ? 3 : 4) * modeCountX * hiddenChannelCount ** 2 * 2
            ),
            skip: affine(hiddenChannelCount, hiddenChannelCount)
          })),
          projection: affine(hiddenChannelCount, outputChannelCount)
        },
        output: {
          values: view('float32', cellCount * outputChannelCount),
          validity: view('uint32', cellCount),
          status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
        }
      })
    );
  }
);
for (const encoding of [{kind: 'fourier', frequencyCount: 12}, {kind: 'siren'}] as const) {
  add(
    'GPURasterNeuralField',
    `${encoding.kind} two-band fit and higher resolution decode`,
    context => {
      const {graph, view} = context;
      const grid: GPURasterMetadata = {...GRID, width: 32, height: 16};
      const decodeGrid: GPURasterMetadata = {
        ...grid,
        width: grid.width * 2,
        height: grid.height * 2,
        affine: [0.5, 0, 0, 0, 0.5, 0]
      };
      const model = {bandCount: 2, encoding, hiddenWidths: [8]};
      const layout = raster.getGPURasterNeuralFieldLayout(model);
      const denseControls = view('float32', layout.controlCount);
      const frequencies = layout.frequencyValueCount
        ? view('float32', layout.frequencyValueCount)
        : undefined;
      const weights = view('float32', layout.parameterCount);
      const fitComplete = view('uint32', 1);
      const cellCount = grid.width * grid.height;
      graph.add(
        new raster.GPURasterNeuralField({
          id: 'neural-field-fit',
          mode: 'fit',
          grid,
          model,
          gridParameters: view('float32', 6),
          denseControls,
          frequencies,
          bands: [
            {
              id: 'source',
              format: 'float32',
              storage: {kind: 'buffer', values: view('float32', cellCount)}
            },
            {
              id: 'calibrated',
              format: 'float32',
              storage: {kind: 'buffer', values: view('float32', cellCount)},
              validity: view('uint32', cellCount),
              scale: 2,
              offset: 1
            }
          ],
          initialWeights: view('float32', layout.parameterCount),
          batchSize: 257,
          maximumIterations: 2,
          adamParameters: view('float32', 6),
          minibatchParameters: view('uint32', 3),
          output: {
            weights,
            lossHistory: view('float32', 3),
            status: {
              complete: fitComplete,
              approximation: view('uint32', 1),
              converged: view('uint32', 1),
              invalidCount: view('uint32', 1),
              iterationCount: view('uint32', 1),
              iterationLimitReached: view('uint32', 1)
            }
          }
        })
      );
      graph.add(
        new raster.GPURasterNeuralField({
          id: 'neural-field-decode',
          mode: 'decode',
          grid: decodeGrid,
          model,
          gridParameters: view('float32', 6),
          denseControls,
          frequencies,
          weights,
          fitComplete,
          output: {
            values: view('float32', decodeGrid.width * decodeGrid.height * model.bandCount),
            status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
          }
        })
      );
    }
  );
}

add(
  'GPURasterNeuralTileCodec',
  'maximum tile side, clipped neighbor fit and finer temporal decode',
  ({graph, view}) => {
    const grid: GPURasterMetadata = {...GRID, width: 65, height: 17};
    const model = {
      bandCount: 1,
      encoding: {kind: 'fourier', frequencyCount: 16},
      hiddenWidths: [32, 32]
    } as const;
    const tileSize = 64;
    const haloSize = 4;
    const layout = raster.getGPURasterNeuralTileCodecLayout(grid, model, tileSize, haloSize);
    const common = {
      grid,
      model,
      tileSize,
      haloSize,
      denseControls: view('float32', layout.denseControlCount),
      frequencies: view('float32', layout.frequencyValueCount)
    };
    const cellCount = grid.width * grid.height;
    const resolution = {width: 2 * grid.width, height: 2 * grid.height};
    const encoded = () => ({
      models: view('uint32', layout.modelWordCount),
      validity: view('uint32', layout.validityWordCount)
    });
    const slice = encoded();
    const reconstruction = (length: number) => ({
      values: view('float32', length),
      validity: view('uint32', length)
    });
    const table = (length: number) => ({
      metrics: view('float32x4', length),
      counts: view('uint32x4', length),
      diagnostics: view('uint32x4', length)
    });
    const word = () => view('uint32', 1);
    const status = () => ({complete: word(), approximation: word()});
    graph.add(
      new raster.GPURasterNeuralTileCodec({
        ...common,
        id: 'neural-tile-encode',
        mode: 'encode',
        band: raster.makeGPURasterBand(view('float32', cellCount), grid, {
          id: 'source',
          validity: view('uint32', cellCount),
          scale: 2,
          offset: 1
        }),
        initialWeights: view('float32', layout.parameterCount),
        minibatchParameters: view('uint32', 3),
        adamParameters: view('float32', 6),
        errorParameters: view('float32', raster.GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH),
        maximumIterations: 2,
        batchSize: 257,
        warmStart: {kind: 'neighbor'},
        output: {
          encoded: slice,
          reconstruction: reconstruction(cellCount),
          error: {
            tiles: table(layout.tileCount),
            global: table(1),
            status: {validity: word(), complete: word(), invalidCount: word()}
          },
          status: {
            ...status(),
            converged: word(),
            iterationCount: word(),
            iterationLimitReached: word(),
            invalidCount: word()
          }
        }
      })
    );
    graph.add(
      new raster.GPURasterNeuralTileCodec({
        ...common,
        id: 'neural-tile-decode',
        mode: 'decode',
        resolution,
        encoded: slice,
        temporal: {
          upper: encoded(),
          parameters: view('float32', 3),
          temporalContext: {
            encoding: 'float32-relative',
            epoch: 0n,
            unit: 'second',
            axis: {kind: 'irregular'}
          }
        },
        output: {
          ...reconstruction(resolution.width * resolution.height),
          status: status()
        }
      })
    );
  }
);
function representationErrorProps(
  context: KernelAuditContext
): raster.GPURepresentationErrorReportProps {
  const tileSize = raster.GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_SIZE;
  const grid = raster.makeGPURasterMetadata({width: tileSize + 1, height: tileSize + 1});
  const cellCount = grid.width * grid.height;
  const tileCount = Math.ceil(grid.width / tileSize) * Math.ceil(grid.height / tileSize);
  const table = (length: number) => ({
    metrics: context.view('float32x4', length),
    counts: context.view('uint32x4', length),
    diagnostics: context.view('uint32x4', length)
  });
  return {
    grid,
    tileSize,
    reference: raster.makeGPURasterBand(context.view('sint32', cellCount), grid, {
      id: 'reference',
      validity: context.view('uint32', cellCount),
      scale: 0.5
    }),
    reconstructed: raster.makeGPURasterBand(context.view('float32', cellCount), grid, {
      id: 'reconstructed',
      validity: context.view('uint32', cellCount)
    }),
    parameters: context.view('float32', raster.GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH),
    output: {
      tiles: table(tileCount),
      global: table(1),
      status: {
        validity: context.view('uint32', 1),
        complete: context.view('uint32', 1),
        invalidCount: context.view('uint32', 1)
      }
    }
  };
}
add(
  'GPURepresentationErrorReport',
  'maximum tile side, clipped edges and a global merge',
  context => {
    context.graph.add(new raster.GPURepresentationErrorReport(representationErrorProps(context)));
  }
);
add('GPURepresentationErrorReport', 'tile side above the maximum', context => {
  const props = representationErrorProps(context);
  context.construct(raster.GPURepresentationErrorReport, {...props, tileSize: props.tileSize + 1});
});
add('GPURepresentationErrorReport', 'tile count above the maximum', context => {
  const props = representationErrorProps(context);
  context.construct(raster.GPURepresentationErrorReport, {
    ...props,
    grid: {
      ...props.grid,
      width: raster.GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_COUNT + 1,
      height: 1
    },
    tileSize: 1
  });
});
for (const kind of ['statistic', 'classification'] as const) {
  add(
    'GPUAnalysisAwareCodecSelection',
    `${kind} task with BC4, decoded and raw candidates and packed offsets`,
    ({graph, view}) => {
      const grid = raster.makeGPURasterMetadata({width: 65, height: 65});
      const cellCount = grid.width * grid.height;
      const candidateCount = 3;
      const packed = <Format extends 'float32' | 'uint32'>(format: Format, length: number) => {
        const allocation = view(format, length + 4);
        return graph.createDataView(allocation.buffer, {format, length, byteOffset: 16});
      };
      const band = (id: string) =>
        raster.makeGPURasterBand(packed('float32', cellCount), grid, {
          id,
          validity: packed('uint32', cellCount)
        });
      graph.add(
        new raster.GPUAnalysisAwareCodecSelection({
          grid,
          band: band('source'),
          task: {
            kind,
            rowCount: cellCount,
            estimatedCommandNodeCount: 1,
            getCommandNodes(graph, {id, band, result}) {
              const format = result.kind === 'statistic' ? 'f32' : 'u32';
              return [
                createWGSLKernelNode(graph, {
                  id,
                  operation: 'AnalysisAwareCodecAuditTask',
                  variant: kind,
                  invocationCount: this.rowCount,
                  bindings: [
                    {name: 'samples', view: band.storage.values, type: 'f32', access: 'read'},
                    {name: 'mask', view: band.validity!, type: 'u32', access: 'read'},
                    {name: 'values', view: result.values, type: format, access: 'read_write'},
                    {name: 'validity', view: result.validity, type: 'u32', access: 'read_write'},
                    {
                      name: 'complete',
                      view: result.status.complete,
                      type: 'u32',
                      access: 'read_write'
                    }
                  ],
                  body: /* wgsl */ `
let value = samples[samplesOffset + index];
let finite = (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
let present = finite && mask[maskOffset + index] != 0u;
values[valuesOffset + index] = ${format === 'f32' ? 'value' : 'u32(value >= 0.5)'};
validity[validityOffset + index] = u32(present);
if (index == 0u) { complete[completeOffset] = 1u; }
`
                })
              ];
            }
          },
          candidates: [
            {kind: 'bc4'},
            {
              kind: 'decoded',
              band: band('decoded'),
              encodedByteLength: 512,
              status: {complete: packed('uint32', 1)}
            },
            {kind: 'uncompressed'}
          ],
          parameters: packed('float32', raster.GPU_ANALYSIS_AWARE_CODEC_PARAMETER_LENGTH),
          output: {
            table: {
              encodedByteLength: packed('uint32', candidateCount),
              error: packed('float32', candidateCount),
              count: packed('uint32', candidateCount),
              validity: packed('uint32', candidateCount),
              withinTolerance: packed('uint32', candidateCount)
            },
            selectedCandidateIndex: packed('uint32', 1),
            status: {
              complete: packed('uint32', 1),
              validity: packed('uint32', 1),
              approximation: packed('uint32', 1)
            }
          }
        })
      );
    }
  );
}
add(
  'GPURasterPredictionConfidence',
  'maximum class, member, bin and temperature iteration counts',
  ({graph, view}) => {
    const grid = raster.makeGPURasterMetadata({width: 17, height: 17});
    const cellCount = grid.width * grid.height;
    const classCount = 32;
    const memberCount = 16;
    const binCount = 64;
    const input = Array.from({length: memberCount}, (_, memberIndex) =>
      Array.from({length: classCount}, (_, classIndex) =>
        raster.makeGPURasterBand(view('float32', cellCount), grid, {
          id: `member-${memberIndex}-class-${classIndex}`
        })
      )
    );
    graph.add(
      new raster.GPURasterPredictionConfidence({
        grid,
        input,
        inputKind: 'logit',
        calibration: {
          reference: raster.makeGPURasterBand(view('uint32', cellCount), grid),
          binCount,
          temperatureScaling: {parameters: view('float32', 3), maximumIterations: 32}
        },
        output: makeConfidenceOutput(view, cellCount, classCount, true, binCount, true)
      })
    );
  }
);
add('GPURasterMaskPolygons', 'maximum class mask and all polygon output ports', context => {
  const cellCount = raster.GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT;
  const grid = raster.makeGPURasterMetadata({width: 512, height: 512});
  const scalar = () => context.view('uint32', 1);
  context.graph.add(
    new raster.GPURasterMaskPolygons({
      grid,
      input: raster.makeGPURasterBand(context.view('uint32', cellCount), grid, {
        id: 'classes',
        validity: context.view('uint32', cellCount)
      }),
      connectivity: 4,
      parameters: context.view('float32', raster.GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH),
      output: {
        positions: context.view('float32x2', 5 * cellCount),
        ringOffsets: context.view('uint32', cellCount + 1),
        polygonOffsets: context.view('uint32', cellCount + 1),
        polygonClassValue: context.view('uint32', cellCount),
        polygonArea: context.view('float32', cellCount),
        sourceFeatureRows: context.view('uint32', cellCount),
        status: {
          count: scalar(),
          requiredCount: scalar(),
          ringCount: scalar(),
          requiredRingCount: scalar(),
          vertexCount: scalar(),
          requiredVertexCount: scalar(),
          overflow: scalar(),
          complete: scalar()
        }
      }
    })
  );
});
for (const layout of ['NCHW', 'NHWC'] as const) {
  for (const dtype of ['float32', 'float16'] as const) {
    add(
      'GPUModelTensorInput',
      `${layout} ${dtype} masked texture gather with live parameters`,
      context => {
        const {device, graph, view, texture} = context;
        Object.assign(device.limits, {maxBindingsPerBindGroup: 16, maxBindGroups: 4});
        const supportsFeature = device.features.has.bind(device.features);
        const feature = vi
          .spyOn(device.features, 'has')
          .mockImplementation(name =>
            name === 'shader-f16' ? dtype === 'float16' : supportsFeature(name)
          );
        try {
          const sourceGrid = raster.makeGPURasterMetadata({width: 15, height: 13});
          const model = makeModel({input: {layout, dtype}});
          const geometry = raster.getGPUModelTensorGeometry(sourceGrid, model);
          const bands = [
            {
              id: 'red',
              format: 'float32',
              storage: {
                kind: 'texture',
                view: graph.createTextureView(texture('r32float', 15, 13), {mipLevelCount: 1})
              },
              validity: view('uint32', 15 * 13),
              noDataValue: -9999,
              scale: 0.5,
              offset: 2
            }
          ] as const;
          const parameters = raster.getGPUModelTensorInputParameterValues({
            model: model.input,
            bands
          });
          graph.add(
            new raster.GPUModelTensorInput({
              device,
              model,
              sourceGrid,
              bands,
              parameters: view('uint32', parameters.length),
              output: {
                tensor: view(dtype === 'float16' ? 'uint32' : 'float32', geometry.tensorWordCount),
                validity: view('uint32', geometry.tensorGrid.width * geometry.tensorGrid.height),
                status: {complete: view('uint32', 1)}
              }
            })
          );
        } finally {
          feature.mockRestore();
        }
      }
    );
    add(
      'GPUModelTensorOutput',
      `${layout} ${dtype} stride-two logits with every optional view`,
      context => {
        const {device, graph, view} = context;
        Object.assign(device.limits, {maxBindingsPerBindGroup: 16, maxBindGroups: 4});
        const supportsFeature = device.features.has.bind(device.features);
        const feature = vi
          .spyOn(device.features, 'has')
          .mockImplementation(name =>
            name === 'shader-f16' ? dtype === 'float16' : supportsFeature(name)
          );
        try {
          const sourceGrid = raster.makeGPURasterMetadata({width: 15, height: 13});
          const sourceCellCount = sourceGrid.width * sourceGrid.height;
          const model = makeModel({
            output: {kind: 'logit', layout, dtype, outputStride: 2, classNames: ['land', 'water']}
          });
          const geometry = raster.getGPUModelTensorGeometry(sourceGrid, model);
          const [predictionWidth, predictionHeight] = geometry.predictionSize;
          graph.add(
            new raster.GPUModelTensorOutput({
              device,
              model,
              geometry,
              predictions: view(
                dtype === 'float16' ? 'uint32' : 'float32',
                geometry.predictionWordCount
              ),
              inputValidity: view('uint32', geometry.tensorGrid.width * geometry.tensorGrid.height),
              sourceValidity: view('uint32', sourceCellCount),
              predictionValidity: view('uint32', predictionWidth * predictionHeight),
              predictionStatus: {complete: view('uint32', 1)},
              softmax: true,
              output: {
                values: view('float32', sourceCellCount * 2),
                classIds: view('uint32', sourceCellCount),
                validity: view('uint32', sourceCellCount),
                status: {complete: view('uint32', 1)}
              }
            })
          );
        } finally {
          feature.mockRestore();
        }
      }
    );
  }
}
function fewShotAuditProps(
  {graph, view}: KernelAuditContext,
  method: 'prototype' | 'knn'
): raster.GPUEmbeddingFewShotClassifierProps {
  const width = method === 'knn' ? 16 : 1024;
  const height = width;
  const pixelCount = width * height;
  const dimensions = method === 'knn' ? 1024 : 8;
  const classCount = 32;
  const labelCapacity = raster.GPU_EMBEDDING_FEW_SHOT_MAXIMUM_LABEL_CAPACITY;
  const editCapacity = raster.GPU_EMBEDDING_FEW_SHOT_MAXIMUM_EDIT_CAPACITY;
  const persistent = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) =>
    graph.createDataView(graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}), {
      format,
      length
    });
  return {
    grid: {
      width,
      height,
      affine: [0, 2, 10, -3, 1, 20],
      pixelInterpretation: method === 'knn' ? 'point' : 'area'
    },
    dimensions,
    classCount,
    labelCapacity,
    editCapacity,
    ...(method === 'knn' ? {method, neighborCount: 16} : {method}),
    vectors: view('float32', pixelCount * dimensions),
    mask: view('uint32', pixelCount),
    positions: view('float32', editCapacity * 2),
    edits: view('uint32', editCapacity * 2),
    parameters: view('uint32', raster.GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH),
    state: {
      words: persistent(
        'few-shot-state',
        'uint32',
        raster.getGPUEmbeddingFewShotClassifierStateWordCount(
          pixelCount,
          dimensions,
          classCount,
          labelCapacity
        )
      ),
      memoryVectors: persistent('few-shot-memory-vectors', 'float32', labelCapacity * dimensions),
      memoryClasses: persistent('few-shot-memory-classes', 'uint32', labelCapacity)
    },
    output: {
      labels: view('uint32', pixelCount),
      probabilities: view('float32', pixelCount * classCount),
      margin: view('float32', pixelCount),
      validity: view('uint32', pixelCount),
      prototypes: persistent('few-shot-prototypes', 'float32', classCount * dimensions),
      classCounts: persistent('few-shot-class-counts', 'uint32', classCount),
      suggestions: {
        ids: view('uint32', pixelCount),
        status: {
          count: view('uint32', 1),
          requiredCount: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      },
      status: {
        invalidCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
}

add('GPUEmbeddingFewShotClassifier', 'prototype search at maximum raster and work', context => {
  context.graph.add(
    new raster.GPUEmbeddingFewShotClassifier(fewShotAuditProps(context, 'prototype'))
  );
});
add(
  'GPUEmbeddingFewShotClassifier',
  'kNN search at maximum slot count, dimensions and work',
  context => {
    context.graph.add(new raster.GPUEmbeddingFewShotClassifier(fewShotAuditProps(context, 'knn')));
  }
);
add('GPUEmbeddingFewShotClassifier', 'edit capacity above the maximum', context => {
  const props = fewShotAuditProps(context, 'knn');
  context.construct(raster.GPUEmbeddingFewShotClassifier, {
    ...props,
    editCapacity: props.editCapacity + 1
  });
});
add('GPUEmbeddingFewShotClassifier', 'kNN search work above the maximum', context => {
  const props = fewShotAuditProps(context, 'knn');
  context.construct(raster.GPUEmbeddingFewShotClassifier, {
    ...props,
    grid: {...props.grid, width: props.grid.width + 1}
  });
});
add('GPUVolumeIsosurface', 'maximum volume and packed mesh capacities with validity', context => {
  const sampleCount = raster.GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES;
  const meshCapacity = 11184810;
  context.graph.add(
    new raster.GPUVolumeIsosurface({
      grid: {nx: 256, ny: 256, nz: 128, origin: [0, 0, 0], spacing: [1, 2, 3]},
      values: context.view('float32', sampleCount),
      validity: context.view('uint32', sampleCount),
      parameters: context.view('float32', raster.GPU_VOLUME_ISOSURFACE_PARAMETER_LENGTH),
      output: {
        positions: context.view('float32x3', meshCapacity),
        normals: context.view('float32x3', meshCapacity),
        triangles: context.view('uint32x3', meshCapacity),
        sourceCellRows: context.view('uint32', meshCapacity),
        status: {
          count: context.view('uint32', 1),
          requiredCount: context.view('uint32', 1),
          vertexCount: context.view('uint32', 1),
          requiredVertexCount: context.view('uint32', 1),
          overflow: context.view('uint32', 1),
          complete: context.view('uint32', 1)
        }
      }
    })
  );
});
for (const route of ['extruded-polygons', 'surface', 'solid', 'points'] as const) {
  add(
    'GPUVolumeVoxelization',
    `${route} at bounded volume and work capacities`,
    ({graph, view}) => {
      const dimensions = [256, 256, 124] as const;
      const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
      const rowCount = raster.GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS;
      const featureCount = raster.GPU_VOLUME_VOXELIZATION_MAXIMUM_FEATURES;
      const input: raster.GPUVolumeVoxelizationProps['input'] =
        route === 'extruded-polygons'
          ? {
              kind: route,
              positions: view('float32x2', rowCount),
              featureOffsets: view('uint32', featureCount + 1),
              polygonOffsets: view('uint32', rowCount + 1),
              ringOffsets: view('uint32', rowCount + 1),
              heightRanges: view('float32x2', featureCount),
              crossingCapacity: raster.GPU_VOLUME_VOXELIZATION_MAXIMUM_CROSSINGS
            }
          : route === 'points'
            ? {kind: route, positions: view('float32x3', rowCount)}
            : {
                kind: 'mesh',
                mode: route,
                positions: view('float32x3', rowCount),
                indices: view('uint32x3', rowCount),
                candidateCapacity: raster.GPU_VOLUME_VOXELIZATION_MAXIMUM_CANDIDATES
              };
      graph.add(
        new raster.GPUVolumeVoxelization({
          grid: {dimensions, parameters: view('float32', 4)},
          input,
          output: {
            occupancy: view('uint32', Math.ceil(cellCount / 32)),
            density: view('uint32', cellCount),
            status: {
              invalidCount: view('uint32', 1),
              candidateOverflow: view('uint32', 1),
              complete: view('uint32', 1)
            }
          }
        })
      );
    }
  );
}

function makeEmptySpaceSkipVolumeAuditProps(
  context: KernelAuditContext
): raster.GPUEmptySpaceSkipFieldProps & {
  input: Extract<raster.GPUEmptySpaceSkipFieldProps['input'], {kind: 'volume'}>;
} {
  const cellCount = raster.GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT;
  return {
    input: {
      kind: 'volume',
      dimensions: [16, raster.GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS, 32],
      occupancy: context.view('uint32', cellCount / 32),
      status: {complete: context.view('uint32', 1)}
    },
    output: {
      directionalDistances: context.view('uint32', 6 * cellCount),
      chebyshevDistance: context.view('uint32', cellCount),
      status: {complete: context.view('uint32', 1)}
    }
  };
}

add('GPUEmptySpaceSkipField', 'maximum certified voxel grid and clearance fields', context => {
  context.graph.add(new raster.GPUEmptySpaceSkipField(makeEmptySpaceSkipVolumeAuditProps(context)));
});
add('GPUEmptySpaceSkipField', 'raster validity and padded Chebyshev lines', context => {
  const width = 263;
  const height = 3;
  const cellCount = width * height;
  context.graph.add(
    new raster.GPUEmptySpaceSkipField({
      input: {
        kind: 'raster',
        grid: {width, height},
        band: {
          id: 'occupied',
          format: 'uint32',
          storage: {kind: 'buffer', values: context.view('uint32', cellCount)},
          validity: context.view('uint32', cellCount)
        }
      },
      output: {
        directionalDistances: context.view('uint32', 4 * cellCount),
        chebyshevDistance: context.view('uint32', cellCount),
        status: {complete: context.view('uint32', 1)}
      }
    })
  );
});
add('GPUEmptySpaceSkipField', 'volume axis above the maximum', context => {
  const props = makeEmptySpaceSkipVolumeAuditProps(context);
  props.input.dimensions = [1, raster.GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS + 1, 1];
  context.construct(raster.GPUEmptySpaceSkipField, props);
});
add('GPUEmptySpaceSkipField', 'volume cell count above the maximum', context => {
  const props = makeEmptySpaceSkipVolumeAuditProps(context);
  props.input.dimensions = [16, raster.GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS, 33];
  context.construct(raster.GPUEmptySpaceSkipField, props);
});
add(
  'GPURasterWaveletTransform',
  'odd atlas with two levels and propagated status',
  ({graph, view}) => {
    const grid = raster.makeGPURasterMetadata({width: 37, height: 19, cellSize: [2, 3]});
    const levelCount = 2;
    const {length, levels} = raster.getGPURasterWaveletLayout(grid, levelCount);
    const status = () => ({complete: view('uint32', 1), overflow: view('uint32', 1)});
    const atlas = {values: view('sint32', length), status: status()};
    graph.add(
      new raster.GPURasterWaveletTransform({
        id: 'decompose',
        direction: 'forward',
        grid,
        input: raster.makeGPURasterBand(view('sint32', length), grid),
        levelCount,
        output: atlas
      })
    );
    const reconstructionLevel = 1;
    const {width, height} = levels[reconstructionLevel];
    graph.add(
      new raster.GPURasterWaveletTransform({
        id: 'reconstruct',
        direction: 'inverse',
        grid,
        input: raster.makeGPURasterBand(atlas.values, grid),
        inputStatus: atlas.status,
        levelCount,
        reconstructionLevel,
        output: {values: view('sint32', width * height), status: status()}
      })
    );
  }
);
add(
  'GPUContourBoxplot',
  'maximum cells, members and topology rounds with all output views',
  context => {
    const {graph, view} = context;
    const grid = raster.makeGPURasterMetadata({width: 256, height: 256});
    const cellCount = grid.width * grid.height;
    const memberCount = 16;
    const members = Array.from({length: memberCount}, (_, member) =>
      raster.makeGPURasterBand(view('float32', cellCount), grid, {
        id: `member-${member}`,
        validity: view('uint32', cellCount),
        noDataValue: -9999,
        scale: 2,
        offset: 1
      })
    );
    const mask = () => view('uint32', cellCount);
    const column = () => view('uint32', memberCount);
    const scalar = () => view('uint32', 1);
    graph.add(
      new raster.GPUContourBoxplot({
        grid,
        members,
        parameters: view('float32', raster.GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH),
        maximumIterations: 64,
        output: {
          depth: view('float32', memberCount),
          rank: column(),
          outliers: column(),
          medianMember: scalar(),
          median: mask(),
          centralLower: mask(),
          centralUpper: mask(),
          nonOutlierLower: mask(),
          nonOutlierUpper: mask(),
          validity: mask(),
          topology: {
            componentCounts: column(),
            holeCounts: column(),
            validity: column()
          },
          status: {
            complete: scalar(),
            converged: scalar(),
            iterationCount: scalar(),
            iterationLimitReached: scalar(),
            validCount: scalar()
          }
        }
      })
    );
  }
);
add(
  'GPULabelSurfaceNets',
  'maximum volume and smoothing budget with validity and packed mesh',
  context => {
    const sampleCount = raster.GPU_LABEL_SURFACE_NETS_MAXIMUM_SAMPLES;
    const meshCapacity = 11184810;
    const statusWord = () => context.view('uint32', 1);
    context.graph.add(
      new raster.GPULabelSurfaceNets({
        grid: {nx: 128, ny: 128, nz: 128},
        labels: context.view('uint32', sampleCount),
        validity: context.view('uint32', sampleCount),
        maximumIterations: raster.GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS,
        output: {
          positions: context.view('float32x3', meshCapacity),
          triangles: context.view('uint32x3', meshCapacity),
          labelPairs: context.view('uint32x2', meshCapacity),
          sourceCellRows: context.view('uint32', meshCapacity),
          status: {
            count: statusWord(),
            requiredCount: statusWord(),
            vertexCount: statusWord(),
            requiredVertexCount: statusWord(),
            overflow: statusWord(),
            complete: statusWord(),
            iterationCount: statusWord(),
            converged: statusWord(),
            iterationLimitReached: statusWord()
          }
        }
      })
    );
  }
);
function buildVectorFieldTopology(
  context: KernelAuditContext,
  width: number,
  height: number,
  capacity: number
) {
  const sampleCount = width * height;
  const statusWord = () => context.view('uint32', 1);
  const props: raster.GPUVectorFieldTopologyProps = {
    grid: {...GRID, width, height},
    u: {
      id: 'u',
      format: 'float32',
      storage: {kind: 'buffer', values: context.view('float32', sampleCount)},
      validity: context.view('uint32', sampleCount),
      scale: 2,
      offset: 1,
      noDataValue: -9999
    },
    v: {
      id: 'v',
      format: 'float32',
      storage: {kind: 'buffer', values: context.view('float32', sampleCount)},
      validity: context.view('uint32', sampleCount)
    },
    parameters: context.view('float32', raster.GPU_VECTOR_FIELD_TOPOLOGY_PARAMETER_LENGTH),
    output: {
      diagnostics: context.view('float32x4', sampleCount),
      swirlingStrength: context.view('float32', sampleCount),
      validity: context.view('uint32', sampleCount),
      criticalPoints: {
        ids: context.view('uint32', capacity),
        positions: context.view('float32x2', capacity),
        classes: context.view('uint32', capacity),
        status: {
          count: statusWord(),
          requiredCount: statusWord(),
          overflow: statusWord(),
          unresolvedCount: statusWord(),
          complete: statusWord()
        }
      }
    }
  };
  context.graph.add(context.construct(raster.GPUVectorFieldTopology, props));
}
add(
  'GPUVectorFieldTopology',
  'maximum diagnostic binding and compact capacity with calibration',
  context => {
    buildVectorFieldTopology(
      context,
      4096,
      2048,
      raster.GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CRITICAL_POINT_COUNT
    );
  }
);
add('GPUVectorFieldTopology', 'interpolation cells above the maximum', context => {
  buildVectorFieldTopology(context, 4097, 2050, 1);
});
add('GPUVectorFieldTopology', 'critical point capacity above the maximum', context => {
  buildVectorFieldTopology(
    context,
    3,
    3,
    raster.GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CRITICAL_POINT_COUNT + 1
  );
});
add('GPUTensorFieldEigen', '3D packed tensors with a mask at the core binding limit', context => {
  const tensorCount = context.maximumRows(9 * Float32Array.BYTES_PER_ELEMENT);
  context.graph.add(
    new raster.GPUTensorFieldEigen({
      dimension: 3,
      tensorCount,
      maximumIterations: raster.GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS,
      tensors: context.view('float32', 6 * tensorCount),
      mask: context.view('uint32', tensorCount),
      parameters: context.view('float32', raster.GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH),
      output: {
        eigenvalues: context.view('float32', 3 * tensorCount),
        eigenvectors: context.view('float32', 9 * tensorCount),
        axes: context.view('float32', 3 * tensorCount),
        anisotropy: context.view('float32x4', tensorCount),
        superquadric: context.view('float32x4', tensorCount),
        validity: context.view('uint32', tensorCount)
      }
    })
  );
});
add('GPUTensorFieldEigen', '2D calibrated gradient bands at maximum smoothing radius', context => {
  const grid = {...GRID, width: 4096, height: 2048};
  const cellCount = grid.width * grid.height;
  context.graph.add(
    new raster.GPUTensorFieldEigen({
      dimension: 2,
      maximumIterations: raster.GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS,
      gradient: {
        grid,
        smoothingRadius: raster.GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS,
        column: {
          id: 'column',
          format: 'float32',
          storage: {kind: 'buffer', values: context.view('float32', cellCount)},
          scale: 2,
          noDataValue: -99
        },
        row: {
          id: 'row',
          format: 'float32',
          storage: {kind: 'buffer', values: context.view('float32', cellCount)},
          scale: 3,
          validity: context.view('uint32', cellCount)
        }
      },
      mask: context.view('uint32', cellCount),
      parameters: context.view('float32', raster.GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH),
      output: {
        eigenvalues: context.view('float32', 2 * cellCount),
        eigenvectors: context.view('float32', 4 * cellCount),
        axes: context.view('float32', 2 * cellCount),
        anisotropy: context.view('float32x4', cellCount),
        superquadric: context.view('float32x4', cellCount),
        validity: context.view('uint32', cellCount)
      }
    })
  );
});
add('GPURasterSkeleton', 'Zhang-Suen128 rounds on16384cells', context => {
  context.graph.add(
    new raster.GPURasterSkeleton({
      grid: GRID,
      input: context.view('uint32', CELL_COUNT),
      maximumIterations: 128,
      output: {skeleton: context.view('uint32', CELL_COUNT), status: convergence(context)}
    })
  );
});
function declareSkeletonNetwork(
  context: KernelAuditContext,
  grid: GPURasterMetadata,
  options: Pick<
    raster.GPURasterSkeletonNetworkProps,
    'cellSizeMode' | 'spatialContext' | 'maximumThinningIterations' | 'maximumIterations'
  >
) {
  const {graph, view} = context;
  const cellCount = grid.width * grid.height;
  const edgeCapacity = 4 * cellCount;
  const scalar = (name: string) => view('uint32', 1, name);
  graph.add(
    new raster.GPURasterSkeletonNetwork({
      ...options,
      grid,
      input: {
        id: 'mask',
        format: 'uint32',
        storage: {kind: 'buffer', values: view('uint32', cellCount, 'mask')},
        validity: view('uint32', cellCount, 'validity'),
        noDataValue: 4294967295
      },
      parameters: view(
        'float32',
        raster.getGPURasterSkeletonNetworkParameterValues({grid, ...options}).length,
        'parameters'
      ),
      uint32Parameters: scalar('uint32-parameters'),
      output: {
        nodes: {
          positions: view('float32x2', cellCount, 'positions'),
          status: {
            count: scalar('node-count'),
            requiredCount: scalar('required-node-count'),
            overflow: scalar('node-overflow')
          }
        },
        edges: {
          endpoints: view('uint32x2', edgeCapacity, 'endpoints'),
          polylineOffsets: view('uint32', edgeCapacity + 1, 'polyline-offsets'),
          vertices: view('float32x2', 8 * cellCount, 'vertices'),
          lengths: view('float32', edgeCapacity, 'lengths'),
          sourceFeatureRows: view('uint32', edgeCapacity, 'source-feature-rows'),
          endAttachmentCells: view('uint32', edgeCapacity, 'end-attachment-cells'),
          status: {
            count: scalar('edge-count'),
            requiredCount: scalar('required-edge-count'),
            overflow: scalar('edge-overflow'),
            vertexCount: scalar('vertex-count'),
            requiredVertexCount: scalar('required-vertex-count')
          }
        },
        status: {
          complete: scalar('complete'),
          converged: scalar('converged'),
          iterationCount: scalar('iteration-count'),
          iterationLimitReached: scalar('iteration-limit-reached'),
          approximation: scalar('approximation')
        }
      }
    })
  );
}

add('GPURasterSkeletonNetwork', 'maximum grid and iteration budgets with all ports', context => {
  declareSkeletonNetwork(
    context,
    {...GRID, width: 512, height: 512},
    {
      maximumThinningIterations: raster.GPU_RASTER_SKELETON_NETWORK_MAXIMUM_THINNING_ITERATIONS,
      maximumIterations: raster.GPU_RASTER_SKELETON_NETWORK_MAXIMUM_ITERATIONS
    }
  );
});
add('GPURasterSkeletonNetwork', 'geographic midpoint scaling', context => {
  declareSkeletonNetwork(
    context,
    {
      width: 2,
      height: 1,
      affine: [0.01, 0, -123, 0, -0.01, 49],
      pixelInterpretation: 'point',
      coordinateReferenceSystem: {authority: 'EPSG:4326'}
    },
    {cellSizeMode: 'geographic', maximumThinningIterations: 2, maximumIterations: 2}
  );
});
add('GPURasterSkeletonNetwork', 'relative Web Mercator midpoint scaling', context => {
  declareSkeletonNetwork(
    context,
    {
      width: 2,
      height: 1,
      affine: [100, 0, 0, 0, -100, 0],
      pixelInterpretation: 'point',
      coordinateReferenceSystem: {authority: 'EPSG:3857'}
    },
    {
      cellSizeMode: 'web-mercator',
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        frame: {
          id: 'relative-mercator',
          kind: 'crs',
          crs: 'EPSG:3857',
          anchor: 'relative-origin',
          origin: [0, 8399737.89]
        }
      },
      maximumThinningIterations: 2,
      maximumIterations: 2
    }
  );
});
add('GPURasterMedialAxis', '16384 cells, disk centers and radii', context => {
  context.graph.add(
    new raster.GPURasterMedialAxis({
      grid: GRID,
      input: context.view('uint32', CELL_COUNT),
      output: {
        medialAxis: context.view('uint32', CELL_COUNT),
        radius: context.view('float32', CELL_COUNT)
      }
    })
  );
});
for (const [width, height] of [
  [32768, 1],
  [1, 32768],
  [32768, 1024],
  [1024, 32768]
] as const) {
  add('GPURasterMedialAxis', `exact distance transform ${width}x${height}`, context => {
    const cellCount = width * height;
    context.graph.add(
      new raster.GPURasterMedialAxis({
        grid: {...GRID, width, height},
        input: context.view('uint32', cellCount),
        output: {
          medialAxis: context.view('uint32', cellCount),
          radius: context.view('float32', cellCount)
        }
      })
    );
  });
}
for (const connectivity of [4, 8] as const)
  add(
    'GPURasterWatershedSegmentation',
    `${connectivity}-connected, maximum16384cells and steps`,
    context => {
      context.graph.add(
        new raster.GPURasterWatershedSegmentation({
          grid: GRID,
          input: band(context),
          markers: context.view('uint32', CELL_COUNT),
          connectivity,
          maximumSteps: CELL_COUNT,
          output: {labels: context.view('uint32', CELL_COUNT), status: convergence(context)}
        })
      );
    }
  );
add(
  'GPURasterWatershedSegmentation',
  '8-connected scikit-image, maximum16384cells and steps',
  context => {
    context.graph.add(
      new raster.GPURasterWatershedSegmentation({
        grid: GRID,
        input: band(context),
        markers: context.view('uint32', CELL_COUNT),
        connectivity: 8,
        method: 'scikit-image',
        maximumSteps: CELL_COUNT,
        output: {
          labels: context.view('uint32', CELL_COUNT),
          status: {...convergence(context), iterationLimitReached: context.view('uint32', 1)}
        }
      })
    );
  }
);
for (const connectivity of [4, 8] as const) {
  add(
    'GPURasterWatershedSegmentation',
    `${connectivity}-connected minimum spanning forest, 1024x1024 cells`,
    context => {
      const cellCount = 1024 * 1024;
      context.graph.add(
        new raster.GPURasterWatershedSegmentation({
          grid: {...GRID, width: 1024, height: 1024},
          input: {
            id: 'forest-elevation',
            format: 'float32',
            storage: {kind: 'buffer', values: context.view('float32', cellCount)},
            validity: context.view('uint32', cellCount),
            noDataValue: -9999,
            scale: 2,
            offset: 1
          },
          markers: context.view('uint32', cellCount),
          connectivity,
          method: 'minimum-spanning-forest',
          maximumIterations: 3,
          output: {labels: context.view('uint32', cellCount), status: convergence(context)}
        })
      );
    }
  );
}
function makePersistenceAuditProps(
  context: KernelAuditContext
): raster.GPUScalarFieldPersistenceProps {
  const cellCount = raster.GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT;
  return {
    grid: {...GRID, width: 512, height: 512},
    scalarField: {
      id: 'scalar-field',
      format: 'float32',
      storage: {kind: 'buffer', values: context.view('float32', cellCount)},
      validity: context.view('uint32', cellCount),
      noDataValue: -9999,
      scale: 2,
      offset: 1
    },
    parameters: context.view('float32', raster.GPU_SCALAR_FIELD_PERSISTENCE_PARAMETER_LENGTH),
    connectivity: 8,
    filtration: 'superlevel',
    output: {
      labels: context.view('uint32', cellCount),
      pairs: {
        ids: context.view('uint32', cellCount),
        deathCells: context.view('uint32', cellCount),
        values: context.view('float32x2', cellCount),
        status: {
          count: context.view('uint32', 1),
          requiredCount: context.view('uint32', 1),
          overflow: context.view('uint32', 1),
          complete: context.view('uint32', 1)
        }
      }
    }
  };
}

add('GPUScalarFieldPersistence', '8-connected maximum grid and compact capacity', context => {
  const contributor = new raster.GPUScalarFieldPersistence(makePersistenceAuditProps(context));
  context.graph.add(contributor);
  const nodes = getDeclaredNodes(context) as GPUCommandNode[];
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  for (const stage of [/splice-round-/, /elders-jump-/, /labels-forest-round-\d+-jump-/]) {
    const matching = nodes.filter(node => stage.test(node.id));
    expect(matching.length).toBeGreaterThan(1);
    for (const node of matching) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
  }
});
add('GPUScalarFieldPersistence', 'grid cell count above the maximum', context => {
  const props = makePersistenceAuditProps(context);
  props.grid = {...props.grid, height: props.grid.height + 1};
  context.construct(raster.GPUScalarFieldPersistence, props);
});
add('GPUScalarFieldPersistence', 'label view below the grid cell count', context => {
  const props = makePersistenceAuditProps(context);
  props.output.labels = context.view('uint32', props.output.labels.length - 1);
  context.construct(raster.GPUScalarFieldPersistence, props);
});
add('GPUScalarFieldPersistence', 'status view longer than one row', context => {
  const props = makePersistenceAuditProps(context);
  props.output.pairs.status.complete = context.view('uint32', 2);
  context.construct(raster.GPUScalarFieldPersistence, props);
});
add('GPUScalarFieldPersistence', 'child table above the device binding limit', context => {
  const props = makePersistenceAuditProps(context);
  const childBytes = props.grid.width * props.grid.height * 5 * 2 * Uint32Array.BYTES_PER_ELEMENT;
  (context.device.limits as {maxStorageBufferBindingSize: number}).maxStorageBufferBindingSize =
    childBytes - 1;
  context.graph.add(context.construct(raster.GPUScalarFieldPersistence, props));
});
add('GPUSegmentationTopologyCleanup', 'maximum padded grid and rule and round budgets', context => {
  const grid = {...GRID, width: 510, height: 510};
  const cellCount = grid.width * grid.height;
  const contributor = new raster.GPUSegmentationTopologyCleanup({
    grid,
    probability: {
      id: 'probability',
      format: 'float32',
      storage: {kind: 'buffer', values: context.view('float32', cellCount)},
      validity: context.view('uint32', cellCount),
      noDataValue: -1
    },
    classes: context.view('uint32', cellCount),
    instanceIds: context.view('uint32', cellCount),
    instanceCount: cellCount,
    forbiddenAdjacencies: Array.from({length: 32}, (_, index) => ({
      name: `class 1 and class ${index + 2}`,
      firstClass: 1,
      secondClass: index + 2
    })),
    maximumIterations: 64,
    parameters: context.view('float32', raster.GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH),
    output: {
      classes: context.view('uint32', cellCount),
      instanceIds: context.view('uint32', cellCount),
      validity: context.view('uint32', cellCount),
      status: {
        iterationCount: context.view('uint32', 1),
        converged: context.view('uint32', 1),
        iterationLimitReached: context.view('uint32', 1),
        complete: context.view('uint32', 1)
      }
    }
  });
  context.graph.add(contributor);
  expect(getDeclaredNodes(context).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
});

for (const model of [
  {kind: 'tobler'} as const,
  {kind: 'grass', coefficients: [1, 2, 3, 4], downhillSlopeThreshold: -0.2} as const
])
  add('GPURasterWalkingCost', `${model.kind}, masked calibrated inputs,128 rounds`, context => {
    context.graph.add(
      new raster.GPURasterWalkingCost({
        grid: GRID,
        elevation: band(context),
        friction: band(context, 'sint32'),
        sources: context.view('uint32', CELL_COUNT),
        parameters: context.view('float32', raster.GPU_RASTER_WALKING_COST_PARAMETER_LENGTH),
        model,
        maximumIterations: 128,
        output: {
          costs: context.view('float32', CELL_COUNT),
          validity: context.view('uint32', CELL_COUNT),
          status: convergence(context)
        }
      })
    );
  });
for (const cellSizeMode of ['uniform', 'web-mercator', 'geographic'] as const)
  add('GPURasterWalkingCost', `per-frame parameters, ${cellSizeMode} cells`, context => {
    context.graph.add(
      new raster.GPURasterWalkingCost({
        grid: GRID,
        elevation: band(context),
        friction: band(context, 'sint32'),
        sources: context.view('uint32', CELL_COUNT),
        parameters: context.view('float32', raster.GPU_RASTER_WALKING_COST_PARAMETER_LENGTH),
        cellSizeMode,
        model: {kind: 'grass', coefficients: [1, 2, 3, 4], downhillSlopeThreshold: -0.2},
        maximumIterations: 16,
        output: {
          costs: context.view('float32', CELL_COUNT),
          validity: context.view('uint32', CELL_COUNT),
          status: convergence(context)
        }
      })
    );
  });
for (const projection of [false, true])
  for (const method of ['nearest', 'bilinear', 'cubic', 'lanczos-3'] as const)
    for (const noDataPolicy of ['propagate', 'renormalize'] as const)
      add(
        'GPURasterReprojection',
        `${method} ${noDataPolicy}, rotated source and destination,projection${projection}`,
        context => {
          context.graph.add(
            new raster.GPURasterReprojection({
              sourceGrid: {...GRID, affine: [1, 0.2, 100, 0.1, -1, 200]},
              destinationGrid: GRID,
              input: band(context, 'sint32'),
              method,
              noDataPolicy,
              inverseProjection: projection
                ? compileProjectionProgram({
                    precision: 'local-f32',
                    destinationOrigin: [10, 20],
                    operations: [{type: 'affine', scale: [2, 2], offset: [10, 20]}]
                  })
                : undefined,
              output: rasterOutput(context)
            })
          );
        }
      );
for (const costs of [false, true])
  add(
    'GPUTerrainFlowDistance',
    `16384cells, stream stop, ${costs ? 'explicit costs' : 'affine distances'}`,
    context => {
      context.graph.add(
        new terrain.GPUTerrainFlowDistance({
          grid: GRID,
          flowDirections: context.view('uint32', CELL_COUNT),
          streams: context.view('uint32', CELL_COUNT),
          transitionCosts: costs ? context.view('float32', CELL_COUNT) : undefined,
          maximumSteps: CELL_COUNT,
          output: {
            distance: context.view('float32', CELL_COUNT),
            validity: context.view('uint32', CELL_COUNT),
            terminalCells: context.view('uint32', CELL_COUNT)
          }
        })
      );
    }
  );
add('GPUTerrainStreamNetwork', '16384cells, all compact geometry and status outputs', context => {
  context.graph.add(
    new terrain.GPUTerrainStreamNetwork({
      grid: GRID,
      flowDirections: context.view('uint32', CELL_COUNT),
      streams: context.view('uint32', CELL_COUNT),
      maximumSteps: CELL_COUNT,
      output: {
        sourceCells: context.view('uint32', CELL_COUNT),
        targetCells: context.view('uint32', CELL_COUNT),
        lengths: context.view('float32', CELL_COUNT),
        positions: context.view('float32x2', CELL_COUNT * 2),
        vertexOffsets: context.view('uint32', CELL_COUNT + 1),
        reachCount: context.view('uint32', 1),
        vertexCount: context.view('uint32', 1),
        status: {overflow: context.view('uint32', 1)},
        unresolvedCount: context.view('uint32', 1)
      }
    })
  );
});
function coverage(context: KernelAuditContext) {
  return {
    zoneIds: context.view('uint32', 4194304),
    cellIds: context.view('uint32', 4194304),
    fractions: context.view('float32', 4194304),
    status: {
      count: context.view('uint32', 1),
      requiredCount: context.view('uint32', 1),
      overflow: context.view('uint32', 1)
    },
    zoneValidity: context.view('uint32', 256)
  };
}
add(
  'GPURasterFractionalCoverage',
  'maximum4194304zone-cell candidates, shell/hole layouts',
  context => {
    context.graph.add(
      new raster.GPURasterFractionalCoverage({
        grid: GRID,
        zones: {
          positions: context.view('float32x2', 4096),
          featureOffsets: context.view('uint32', 257),
          polygonOffsets: context.view('uint32', 513),
          ringOffsets: context.view('uint32', 1025)
        },
        parameters: context.view('float32', raster.GPU_RASTER_FRACTIONAL_COVERAGE_PARAMETER_LENGTH),
        output: coverage(context)
      })
    );
  }
);
add('GPURasterFractionalCoverage', 'per-frame georeference parameters', context => {
  context.graph.add(
    new raster.GPURasterFractionalCoverage({
      grid: {...GRID, affine: [0.5, 0, -120, 0, -0.5, -30]},
      zones: {
        positions: context.view('float32x2', 4096),
        featureOffsets: context.view('uint32', 257),
        polygonOffsets: context.view('uint32', 513),
        ringOffsets: context.view('uint32', 1025)
      },
      parameters: context.view('float32', raster.GPU_RASTER_FRACTIONAL_COVERAGE_PARAMETER_LENGTH),
      output: coverage(context)
    })
  );
});
for (const quantity of ['extensive', 'intensive', 'density'] as const)
  add(
    'GPURasterFractionalZonalStatistics',
    `${quantity},maximumcoverage capacity, all outputs`,
    context => {
      context.graph.add(
        new raster.GPURasterFractionalZonalStatistics({
          grid: GRID,
          input: band(context, 'sint32'),
          zoneCount: 256,
          coverage: coverage(context),
          quantity,
          output: {
            totals: context.view('float32', 256),
            mean: context.view('float32', 256),
            coveredArea: context.view('float32', 256),
            validArea: context.view('float32', 256),
            validity: context.view('uint32', 256)
          }
        })
      );
    }
  );

for (const residualPower of [1, 2] as const)
  add(
    'GPULocalSpatialHeteroscedasticity',
    `residual power${residualPower},mask and upstream overflow`,
    context => {
      const weights = {
        ...context.weights(16384, 64),
        status: {overflow: context.view('uint32', 1)}
      };
      context.graph.add(
        new spatial.GPULocalSpatialHeteroscedasticity({
          weights,
          values: context.view('float32', 16384),
          mask: context.view('uint32', 16384),
          residualPower,
          output: {statistic: context.view('float32', 16384), status: context.view('uint32', 16384)}
        })
      );
    }
  );
add('GPUMultivariateLocalGeary', '32variables,masked16384rows and upstream overflow', context => {
  context.graph.add(
    new spatial.GPUMultivariateLocalGeary({
      weights: {...context.weights(16384, 64), status: {overflow: context.view('uint32', 1)}},
      values: context.view('float32', 16384 * 32),
      variableCount: 32,
      mask: context.view('uint32', 16384),
      output: {statistic: context.view('float32', 16384), status: context.view('uint32', 16384)}
    })
  );
});
add('GPUCrossVariogram', 'spatial maximum16384rows128bins,allcomplete-caseinputs', context => {
  context.graph.add(
    new GPUCrossVariogram({
      positions: context.view('float32x2', 16384),
      values: context.view('float32', 16384),
      secondValues: context.view('float32', 16384),
      mask: context.view('uint32', 16384),
      parameters: context.view('float32', 2),
      lagCount: 128,
      output: {
        semivariances: context.view('float32', 128),
        pairCounts: context.view('uint32', 128),
        status: context.view('uint32', 128)
      }
    })
  );
});
// Grid path: 2^24 / 128 rows fill one 128 MiB partial binding.
add('GPUCrossVariogram', 'grid space-time 131072rows128bins,allcomplete-caseinputs', context => {
  context.graph.add(
    new GPUCrossVariogram({
      positions: context.view('float32x2', 131072),
      values: context.view('float32', 131072),
      secondValues: context.view('float32', 131072),
      times: context.view('float32', 131072),
      mask: context.view('uint32', 131072),
      parameters: context.view('float32', 2),
      lagCount: 32,
      temporalLagCount: 4,
      gridSize: [512, 512],
      output: {
        semivariances: context.view('float32', 128),
        pairCounts: context.view('uint32', 128),
        status: context.view('uint32', 128)
      }
    })
  );
});
// 19 + 1 spatial and 19 + 1 temporal classes: 400 bins of the 409 the five-channel pair histogram holds.
add(
  'GPUSpaceTimeVariogram',
  'maximum16384rows400bins,allcomplete-caseinputs,indexed pair histogram',
  context => {
    context.graph.add(
      new GPUSpaceTimeVariogram({
        positions: context.view('float32x2', 16384),
        values: context.view('float32', 16384),
        secondValues: context.view('float32', 16384),
        times: context.view('float32', 16384),
        mask: context.view('uint32', 16384),
        parameters: context.view('float32', 8),
        gridSize: [64, 64],
        lagCount: 19,
        temporalLagCount: 19,
        output: {
          semivariances: context.view('float32', 400),
          pairCounts: context.view('uint32', 400),
          status: context.view('uint32', 400)
        }
      })
    );
  }
);
// Grid path: 2^24 / (3 * 128) rows fill one partial binding of six float32 per row and radius.
add(
  'GPUMarkedPointStatistics',
  'grid translation 43690rows128radii,types marks intensities mask',
  context => {
    context.graph.add(
      new GPUMarkedPointStatistics({
        positions: context.view('float32x2', 43690),
        radiusCount: 128,
        parameters: context.view('float32', 6),
        types: context.view('uint32', 43690),
        typePair: [0, 1],
        marks: context.view('float32', 43690),
        intensities: context.view('float32', 43690),
        mask: context.view('uint32', 43690),
        gridSize: [256, 256],
        output: {
          statistics: context.view('float32', 512),
          pairCounts: context.view('uint32', 128),
          status: context.view('uint32', 128)
        }
      })
    );
  }
);
for (const edgeCorrection of ['translation', 'none'] as const)
  for (const extras of [false, true])
    add(
      'GPUMarkedPointStatistics',
      `${edgeCorrection},16384rows128radii,${extras ? 'types marks intensities mask' : 'homogeneous unmarked'}`,
      context => {
        context.graph.add(
          new GPUMarkedPointStatistics({
            positions: context.view('float32x2', 16384),
            radiusCount: 128,
            parameters: context.view('float32', 6),
            edgeCorrection,
            types: extras ? context.view('uint32', 16384) : undefined,
            typePair: extras ? [0, 1] : undefined,
            marks: extras ? context.view('float32', 16384) : undefined,
            intensities: extras ? context.view('float32', 16384) : undefined,
            mask: extras ? context.view('uint32', 16384) : undefined,
            output: {
              statistics: context.view('float32', 512),
              pairCounts: context.view('uint32', 128),
              status: context.view('uint32', 128)
            }
          })
        );
      }
    );
function regression(context: KernelAuditContext) {
  return {
    positions: context.view('float32x2', 16384),
    predictors: context.view('float32', 16384 * 11),
    response: context.view('float32', 16384),
    predictorCount: 11,
    parameters: context.view('float32', 13),
    mask: context.view('uint32', 16384),
    offset: context.view('float32', 16384),
    maximumIterations: 128
  };
}
for (const family of ['poisson', 'logistic'] as const)
  for (const kernel of ['gaussian', 'bisquare'] as const)
    add(
      'GPUGeneralizedGeographicallyWeightedRegression',
      `${family} ${kernel},11predictors128iterations16384rows,offsetmask`,
      context => {
        context.graph.add(
          new spatial.GPUGeneralizedGeographicallyWeightedRegression({
            ...regression(context),
            family,
            kernel,
            output: {
              coefficients: context.view('float32', 16384 * 12),
              fitted: context.view('float32', 16384),
              status: {
                codes: context.view('uint32', 16384),
                iterationCount: context.view('uint32', 16384)
              }
            }
          })
        );
      }
    );
for (const kernel of ['gaussian', 'bisquare'] as const)
  for (const selection of [false, true])
    add(
      'GPUMultiscaleGeographicallyWeightedRegression',
      `${kernel},11predictors128rounds,${selection ? '32candidateCVandconditionalSE' : 'fixed bandwidths'}`,
      context => {
        const {offset: _offset, ...inputs} = regression(context);
        const props: spatial.GPUMultiscaleGeographicallyWeightedRegressionProps = {
          ...inputs,
          kernel,
          bandwidthCandidates: selection ? context.view('float32', 12 * 32) : undefined,
          bandwidthCandidateCount: selection ? 32 : undefined,
          noiseVariance: context.view('float32', 1),
          output: {
            coefficients: context.view('float32', 16384 * 12),
            fitted: context.view('float32', 16384),
            selectedBandwidths: context.view('float32', 12),
            conditionalStandardErrors: context.view('float32', 16384 * 12),
            status: {
              codes: context.view('uint32', 16384),
              iterationCount: context.view('uint32', 1)
            }
          }
        };
        context.graph.add(new spatial.GPUMultiscaleGeographicallyWeightedRegression(props));
      }
    );
add(
  'GPUSpatialRegimeRegression',
  '11predictors,maximum4096regimes65536maskedrows,alloutputs',
  context => {
    context.graph.add(
      new spatial.GPUSpatialRegimeRegression({
        predictors: context.view('float32', 65536 * 11),
        response: context.view('float32', 65536),
        regimes: context.view('uint32', 65536),
        mask: context.view('uint32', 65536),
        predictorCount: 11,
        regimeCount: 4096,
        output: {
          coefficients: context.view('float32', 4096 * 12),
          fitted: context.view('float32', 65536),
          counts: context.view('uint32', 4096),
          status: context.view('uint32', 4096)
        }
      })
    );
  }
);
for (const instrumentOrder of [1, 2] as const)
  add(
    'GPUSpatialPanelRegression',
    `instrument order${instrumentOrder},maxsecond-orderpredictors,alloutputs`,
    context => {
      context.graph.add(
        new spatial.GPUSpatialPanelRegression({
          weights: {...context.weights(256, 64), status: {overflow: context.view('uint32', 1)}},
          periodCount: 1024,
          predictorCount: instrumentOrder === 2 ? 5 : 8,
          predictors: context.view('float32', 256 * 1024 * (instrumentOrder === 2 ? 5 : 8)),
          response: context.view('float32', 256 * 1024),
          instrumentOrder,
          output: {
            table: context.view('float32', (instrumentOrder === 2 ? 7 : 10) * 4),
            summary: context.view('float32', 32),
            residuals: context.view('float32', 256 * 1024),
            status: {code: context.view('uint32', 1)}
          }
        })
      );
    }
  );

for (const operation of ['directed-edges', 'vertices'] as const)
  add('GPUH3CellIdentities', `${operation},largestbindinglimitedsixkeyoutput`, context => {
    const rows = Math.floor(context.maximumRows(8) / 6);
    context.graph.add(
      new spatial.GPUH3CellIdentities({
        cells: context.view('uint32x2', rows),
        operation,
        output: context.view('uint32x2', rows * 6)
      })
    );
  });
for (const operation of ['p-center', 'capacitated-p-median'] as const)
  for (const [facilityCount, selectCount] of [
    [32, 4],
    [16, 8]
  ])
    add(
      'GPUBoundedFacilityAllocation',
      `${operation},${facilityCount}facilities${selectCount}selected4096demands`,
      context => {
        context.graph.add(
          new spatial.GPUBoundedFacilityAllocation({
            operation,
            facilityCount,
            selectCount,
            costs: context.view('float32', 4096 * facilityCount),
            demand: context.view('float32', 4096),
            capacities: context.view('float32', facilityCount),
            output: {
              selectedFacilities: context.view('uint32', facilityCount),
              assignments: context.view('uint32', 4096),
              objective: context.view('float32', 1),
              status: context.view('uint32', 3)
            }
          })
        );
      }
    );
add('GPURobustFacilityChoice', 'maximum shape with completeness', context => {
  const decisionCount = spatial.GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_DECISION_COUNT;
  const scenarioCount = spatial.GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT;
  const cellCount = decisionCount * scenarioCount;
  context.graph.add(
    new spatial.GPURobustFacilityChoice({
      decisionCount,
      scenarioCount,
      costs: context.view('float32', cellCount),
      parameters: context.view('float32', 1),
      costsComplete: context.view('uint32', 1),
      output: {
        scenarioMinimum: context.view('float32', scenarioCount),
        regrets: context.view('float32', cellCount),
        maximumRegret: context.view('float32', decisionCount),
        conditionalValueAtRisk: context.view('float32', decisionCount),
        expectedCost: context.view('float32', decisionCount),
        selectedDecisions: context.view('uint32', 3),
        status: {
          complete: context.view('uint32', 1),
          invalidCount: context.view('uint32', 1)
        }
      }
    })
  );
});
add('GPUNetworkStronglyConnectedComponents', 'binding-limited CSR,4096steps,allstatus', context => {
  const nodeCount = context.maximumRows(4) - 1;
  context.graph.add(
    new network.GPUNetworkStronglyConnectedComponents({
      topology: {
        offsets: context.view('uint32', nodeCount + 1),
        neighbors: context.view('uint32', context.maximumRows(4))
      },
      maximumIterations: network.GPU_NETWORK_STRONGLY_CONNECTED_COMPONENTS_MAXIMUM_ITERATIONS,
      output: {
        strongComponents: context.view('uint32', nodeCount),
        status: {
          converged: context.view('uint32', 1),
          iterationCount: context.view('uint32', 1),
          iterationLimitReached: context.view('uint32', 1)
        }
      }
    })
  );
});
add('GPUNetworkStructure', '1024vertices65536slots,allfouroutputs', context => {
  context.graph.add(
    new network.GPUNetworkStructure({
      topology: {offsets: context.view('uint32', 1025), neighbors: context.view('uint32', 65536)},
      reverseEdgeSlots: context.view('uint32', 65536),
      output: {
        strongComponents: context.view('uint32', 1024),
        bridges: context.view('uint32', 65536),
        articulationPoints: context.view('uint32', 1024),
        biconnectedComponents: context.view('uint32', 65536)
      }
    })
  );
});
add('GPUAlternativeRoutes', '256nodes32routes10Mexpansions,heapbindingcapacity', context => {
  const queries = Math.floor(context.maximumRows(4) / (1024 * (2 + 2 * 256)));
  context.graph.add(
    new network.GPUAlternativeRoutes({
      topology: {
        offsets: context.view('uint32', 257),
        neighbors: context.view('uint32', 65536),
        weights: context.view('float32', 65536)
      },
      sources: context.view('uint32', queries),
      targets: context.view('uint32', queries),
      routeCount: 32,
      maximumExpansions: 10000000,
      output: {
        vertices: context.view('uint32', queries * 32 * 256),
        edges: context.view('uint32', queries * 32 * 256),
        lengths: context.view('uint32', queries * 32),
        costs: context.view('float32', queries * 32),
        counts: context.view('uint32', queries),
        complete: context.view('uint32', queries)
      }
    })
  );
});

for (const grouped of [false, true])
  add(
    grouped ? 'GPUGroupConcaveHull' : 'GPUConcaveHull',
    '1024points,densemaximumtriangleandboundarycapacity',
    context => {
      const points = 1024,
        groups = grouped ? 8 : 1,
        triangles = (2 * points - 5) * groups;
      const output = {
        triangles: context.view('uint32x3', triangles),
        triangleValidity: context.view('uint32', triangles),
        boundaryEdges: context.view('uint32x2', triangles * 3),
        edgeValidity: context.view('uint32', triangles * 3),
        status: {converged: context.view('uint32', groups)}
      };
      if (grouped)
        context.graph.add(
          new spatial.GPUGroupConcaveHull({
            positions: context.view('float32x2', points),
            groupIds: context.view('uint32', points),
            groupCount: groups,
            maximumCircumradius: 10,
            output
          })
        );
      else
        context.graph.add(
          new spatial.GPUConcaveHull({
            positions: context.view('float32x2', points),
            maximumCircumradius: 10,
            output
          })
        );
    }
  );
// The reference route reserves the final uint32 increment for convergence verification.
// A small round budget also audits the auto-selected parallel route on the same geometry.
for (const useZOrderHash of [false, true])
  for (const largePolygonMethod of ['monotone', 'none'] as const)
    for (const maximumFlips of [0xfffffffe, 3])
      add(
        'GPUConstrainedDelaunayTriangulation',
        `4096vertices,holes and allmeshmetadata,hash${useZOrderHash},${largePolygonMethod}${maximumFlips === 3 ? ',parallel-rounds' : ''}`,
        context => {
          context.graph.add(
            new spatial.GPUConstrainedDelaunayTriangulation({
              positions: context.view('float32x2', 4096),
              featureOffsets: context.view('uint32', 5),
              polygonOffsets: context.view('uint32', 9),
              ringOffsets: context.view('uint32', 17),
              maximumFlips,
              maximumWork: 0xffffffff,
              useZOrderHash,
              largePolygonMethod,
              output: {
                indices: context.view(
                  'uint32',
                  spatial.getPolygonTriangulationIndexCount(4096, 16, 8)
                ),
                valid: context.view('uint32', 8),
                triangleOffsets: context.view('uint32', 9),
                triangleCount: context.view('uint32', 8),
                status: {converged: context.view('uint32', 8)}
              }
            })
          );
        }
      );

for (const edgesOnly of [false, true])
  add(
    'GPUNetworkCentrality',
    `edge betweenness,${edgesOnly ? 'edgeonly' : 'alloutputs'},forwardreverseCSR`,
    context => {
      const topology = {
        offsets: context.view('uint32', 1025),
        neighbors: context.view('uint32', 65536),
        weights: context.view('float32', 65536)
      };
      context.graph.add(
        new network.GPUNetworkCentrality({
          topology,
          reverseTopology: {
            offsets: context.view('uint32', 1025),
            neighbors: context.view('uint32', 65536),
            weights: context.view('float32', 65536)
          },
          pivotNodes: context.view('uint32', 4),
          costLimit: context.view('float32', 1),
          laneCount: 4,
          maximumIterations: network.GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS,
          localIterations: network.GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS,
          output: {
            edgeBetweenness: context.view('float32', 65536),
            betweenness: edgesOnly ? undefined : context.view('float32', 1024),
            closeness: edgesOnly ? undefined : context.view('float32', 4),
            harmonicCloseness: edgesOnly ? undefined : context.view('float32', 4),
            reachedCounts: edgesOnly ? undefined : context.view('uint32', 4),
            status: {converged: context.view('uint32', 1)}
          }
        })
      );
    }
  );
add(
  'GPURasterTravelTime',
  'odd-width geographic grid, multi-level reduction and all status views',
  context => {
    const width = 513;
    const height = 257;
    const cellCount = width * height;
    context.graph.add(
      new raster.GPURasterTravelTime({
        grid: {width, height, affine: [0.01, 0, 0, 0, -0.01, 60], pixelInterpretation: 'area'},
        cellSizeMode: 'geographic',
        mediumKind: 'slowness',
        medium: {
          id: 'travel-time-medium',
          format: 'float32',
          storage: {kind: 'buffer', values: context.view('float32', cellCount)},
          validity: context.view('uint32', cellCount)
        },
        seedMask: context.view('uint32', cellCount),
        parameters: context.view('float32', raster.GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH),
        // Two sweeps cover both colors and reuse the same kernel configurations at any budget.
        maximumIterations: 2,
        output: {
          travelTimes: context.view('float32', cellCount),
          validity: context.view('uint32', cellCount),
          status: {
            converged: context.view('uint32', 1),
            iterationLimitReached: context.view('uint32', 1),
            iterationCount: context.view('uint32', 1)
          }
        }
      })
    );
  }
);

add('GPURasterFireSpread', 'core physics binding limit with every optional port', context => {
  const width = 4096;
  const cellCount = context.maximumRows(16);
  const height = cellCount / width;
  context.graph.add(
    new raster.GPURasterFireSpread({
      grid: {width, height, affine: [0.00001, 0, 0, 0, -0.00001, 44], pixelInterpretation: 'area'},
      cellSizeMode: 'geographic',
      headRate: {
        id: 'head-rate',
        format: 'sint32',
        storage: {kind: 'buffer', values: context.view('sint32', cellCount)},
        validity: context.view('uint32', cellCount),
        noDataValue: -9999,
        scale: 0.01,
        offset: 0.1
      },
      ignitionMask: context.view('uint32', cellCount),
      barrierMask: context.view('uint32', cellCount),
      lengthToBreadth: context.view('float32', cellCount),
      headDirectionRadians: context.view('float32', cellCount),
      parameters: context.view('float32', raster.GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH),
      stencil: 16,
      // Exercise both alternating relaxation kernels without repeating the same shader variants.
      maximumIterations: 2,
      output: {
        arrivalTime: context.view('float32', cellCount),
        spreadDirection: context.view('float32x2', cellCount),
        status: {
          iterationCount: context.view('uint32', 1),
          converged: context.view('uint32', 1),
          iterationLimitReached: context.view('uint32', 1),
          approximation: context.view('uint32', 1)
        }
      }
    })
  );
});

add('GPUReactionDiffusion', 'maximum rectangular grid with both rate bands and mask', context => {
  const width = 8192;
  const cellCount = raster.GPU_REACTION_DIFFUSION_MAXIMUM_CELL_COUNT;
  const height = cellCount / width;
  const rateBand = (id: string) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: context.view('float32', cellCount)},
    validity: context.view('uint32', cellCount)
  });
  context.graph.add(
    new raster.GPUReactionDiffusion({
      grid: {width, height, affine: [1, 0, 0, 0, -2, 0], pixelInterpretation: 'area'},
      state: context.view('float32x2', cellCount),
      mask: context.view('uint32', cellCount),
      rateRaster: {feed: rateBand('feed'), kill: rateBand('kill')},
      parameters: context.view('float32', raster.GPU_REACTION_DIFFUSION_PARAMETER_LENGTH),
      maximumTimeStep: 1,
      maximumDiffusivity: 0.25,
      boundary: 'periodic',
      // Exercise both ping-pong directions and the odd-count publication path.
      stepCount: 3,
      output: {
        alternate: context.view('float32x2', cellCount),
        status: {
          iterationCount: context.view('uint32', 1),
          invalidCount: context.view('uint32', 1),
          complete: context.view('uint32', 1)
        }
      }
    })
  );
});

for (const stepCount of [0, 1]) {
  const description = stepCount
    ? 'maximum raster and waveform table with calibrated speed, walls and receiver sampling'
    : 'zero-step pressure snapshot';
  add('GPUAcousticWaveField', description, ({graph, view}) => {
    const width = stepCount ? 4096 : 32;
    const cellCount = stepCount ? raster.GPU_ACOUSTIC_WAVE_MAXIMUM_CELL_COUNT : width ** 2;
    const grid = raster.makeGPURasterMetadata({width, height: cellCount / width, cellSize: 1});
    const imported = <Format extends 'float32' | 'float32x2' | 'uint32'>(
      id: string,
      format: Format,
      length: number
    ) =>
      graph.createDataView(
        graph.importBuffer({
          id,
          byteLength: length * (format === 'float32x2' ? 8 : 4),
          usage: Buffer.STORAGE
        }),
        {format, length}
      );
    const locations = Array.from(
      {length: raster.GPU_ACOUSTIC_WAVE_MAXIMUM_POINT_COUNT},
      (_, column) => ({
        column,
        row: 1
      })
    );
    const waveformLength = raster.GPU_ACOUSTIC_WAVE_MAXIMUM_WAVEFORM_VALUE_COUNT;
    graph.add(
      new raster.GPUAcousticWaveField({
        grid,
        timeStep: 0.5,
        minimumSoundSpeed: 0.75,
        maximumSoundSpeed: 1.25,
        maximumFrequency: 0.03125,
        stepCount,
        soundSpeed: raster.makeGPURasterBand(view('float32', cellCount), grid, {
          validity: view('uint32', cellCount),
          scale: 0.125,
          offset: 0.75,
          noDataValue: -9999
        }),
        rigidWall: stepCount ? view('uint32', cellCount) : undefined,
        parameters: view('float32', raster.GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH),
        state: {
          particleVelocity: imported('velocity', 'float32x2', cellCount),
          elapsedStepCount: imported('elapsed', 'uint32', 1)
        },
        sources: stepCount
          ? {
              locations,
              sampleCount: waveformLength / locations.length,
              samples: view('float32', waveformLength)
            }
          : undefined,
        output: {
          pressure: imported('pressure', 'float32', cellCount),
          peakPressure: view('float32', cellCount),
          validity: view('uint32', cellCount),
          receivers: stepCount
            ? {locations, samples: view('float32', locations.length)}
            : undefined,
          status: {
            stepCount: view('uint32', 1),
            invalidCount: view('uint32', 1),
            complete: view('uint32', 1),
            approximation: view('uint32', 1),
            propagationLimitReached: view('uint32', 1),
            cursorLimitReached: view('uint32', 1),
            numericalFailure: view('uint32', 1)
          }
        }
      })
    );
  });
}

add('GPURasterCellularAutomaton', 'maximum states, neighbor-sum rule and gated steps', context => {
  const stateCount = raster.MAXIMUM_CELLULAR_AUTOMATON_STATES;
  const transitionColumns = 1 + 8 * (stateCount - 1);
  const parameterLength = 4 + stateCount * transitionColumns;
  const persistent = (id: string, length: number) =>
    context.graph.createDataView(
      context.graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}),
      {format: 'uint32', length}
    );
  context.graph.add(
    new raster.GPURasterCellularAutomaton({
      grid: GRID,
      state: {
        id: 'state',
        format: 'uint32',
        storage: {kind: 'buffer', values: persistent('state', CELL_COUNT)},
        validity: context.view('uint32', CELL_COUNT)
      },
      scratch: persistent('scratch', CELL_COUNT),
      generation: persistent('generation', 1),
      parameters: context.view('uint32', parameterLength),
      stateCount,
      neighborhood: 'moore',
      neighborAggregation: 'sum',
      boundaryMode: 'wrap',
      maximumSteps: raster.MAXIMUM_CELLULAR_AUTOMATON_STEPS,
      output: {
        changeCount: context.view('uint32', 1),
        status: {
          iterationCount: context.view('uint32', 1),
          invalidCount: context.view('uint32', 1),
          complete: context.view('uint32', 1)
        }
      }
    })
  );
});

for (const maximumIterations of [0, 3]) {
  const buildWaveFunctionCollapseCase = (
    context: KernelAuditContext,
    withInitialDomains: boolean
  ) => {
    const width = 257;
    const tileCount = raster.MAXIMUM_WAVE_FUNCTION_COLLAPSE_TILE_COUNT;
    const scalar = () => context.view('uint32', 1);
    const props = {
      grid: {width, height: 1, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'} as const,
      tileCount,
      maximumIterations,
      parameters: context.view('uint32', 1 + 2 * tileCount),
      initialDomains: withInitialDomains ? context.view('uint32', width) : undefined
    };
    const status = {
      complete: scalar(),
      converged: scalar(),
      contradiction: scalar(),
      iterationCount: scalar(),
      iterationLimitReached: scalar()
    };
    return {props, status, values: context.view('uint32', width), scalar};
  };

  for (const withInitialDomains of [false, true]) {
    const description = `${maximumIterations} sweeps with ${withInitialDomains ? 'explicit' : 'implicit'} initial masks`;
    add('GPUWaveFunctionCollapse', description, context => {
      const {props, status, values, scalar} = buildWaveFunctionCollapseCase(
        context,
        withInitialDomains
      );
      context.graph.add(
        new raster.GPUWaveFunctionCollapse({
          ...props,
          maximumRestarts: 1,
          output: {tileIds: values, status: {...status, restartCount: scalar()}}
        })
      );
    });
    add('GPUWaveFunctionCollapsePropagation', description, context => {
      const {props, status, values} = buildWaveFunctionCollapseCase(context, withInitialDomains);
      context.graph.add(
        new raster.GPUWaveFunctionCollapsePropagation({
          ...props,
          output: {domains: values, status}
        })
      );
    });
  }
}
add('GPUPhysarumNetwork', 'maximum cell and agent counts with all optional ports', context => {
  const width = 8192;
  const cellCount = raster.GPU_PHYSARUM_NETWORK_MAXIMUM_CELL_COUNT;
  const height = cellCount / width;
  const agentCount = raster.GPU_PHYSARUM_NETWORK_MAXIMUM_AGENT_COUNT;
  const persistent = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const byteLength = length * (format === 'float32x2' ? 8 : 4);
    return context.graph.createDataView(
      context.graph.importBuffer({id, byteLength, usage: Buffer.STORAGE}),
      {format, length}
    );
  };
  context.graph.add(
    new raster.GPUPhysarumNetwork({
      grid: {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'},
      maximumSteps: raster.GPU_PHYSARUM_NETWORK_MAXIMUM_STEP_COUNT,
      parameters: context.view('float32', raster.GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH),
      uint32Parameters: context.view('uint32', raster.GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH),
      mask: context.view('uint32', cellCount),
      attractor: {
        id: 'attractor',
        format: 'float32',
        storage: {kind: 'buffer', values: context.view('float32', cellCount)},
        validity: context.view('uint32', cellCount)
      },
      state: {
        positions: persistent('positions', 'float32x2', agentCount),
        headings: persistent('headings', 'float32', agentCount),
        trail: {
          id: 'trail',
          format: 'float32',
          storage: {kind: 'buffer', values: persistent('trail', 'float32', cellCount)},
          validity: context.view('uint32', cellCount)
        },
        step: persistent('step', 'uint32', 1)
      },
      output: {
        validity: context.view('uint32', cellCount),
        status: {
          iterationCount: context.view('uint32', 1),
          converged: context.view('uint32', 1),
          iterationLimitReached: context.view('uint32', 1),
          invalidCount: context.view('uint32', 1)
        }
      }
    })
  );
});

function getStreetTracingAuditProps(
  context: KernelAuditContext
): network.GPUTensorFieldStreetTracingProps {
  const width = 4096;
  const height = 256;
  const cellCount = width * height;
  const seedColumns = 128;
  const seedRows = 32;
  const lineCapacity = 2 * seedColumns * seedRows;
  const stepsPerDirection = 128;
  const output = getStreetOutputs(
    (name, format, length) => context.view(format, length, name),
    cellCount,
    lineCapacity,
    lineCapacity * (2 * stepsPerDirection + 1)
  );
  return {
    grid: {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'},
    elevation: {
      id: 'elevation',
      format: 'float32',
      storage: {kind: 'buffer', values: context.view('float32', cellCount)},
      validity: context.view('uint32', cellCount)
    },
    waterMask: {
      id: 'water',
      format: 'uint32',
      storage: {kind: 'buffer', values: context.view('uint32', cellCount)},
      validity: context.view('uint32', cellCount)
    },
    parameters: context.view('float32', network.GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH),
    basis: context.view(
      'float32',
      network.GPU_TENSOR_STREET_MAXIMUM_BASIS_COUNT * network.GPU_TENSOR_STREET_BASIS_STRIDE
    ),
    seed: context.view('uint32', 1),
    snapTolerance: context.view('float32', 1),
    seedColumns,
    seedRows,
    stepsPerDirection,
    maximumIterations: 128,
    intersectionCapacity: 262144,
    output
  };
}

add(
  'GPUTensorFieldStreetTracing',
  'maximum tracing lattice with both raster validity bands',
  context => {
    context.graph.add(new network.GPUTensorFieldStreetTracing(getStreetTracingAuditProps(context)));
  }
);
add('GPUTensorFieldStreetTracing', 'basis row count above the maximum', context => {
  const props = getStreetTracingAuditProps(context);
  props.basis = context.view(
    'float32',
    (network.GPU_TENSOR_STREET_MAXIMUM_BASIS_COUNT + 1) * network.GPU_TENSOR_STREET_BASIS_STRIDE
  );
  context.construct(network.GPUTensorFieldStreetTracing, props);
});
add('GPUTensorFieldStreetTracing', 'pruning rounds above the maximum', context => {
  const props = getStreetTracingAuditProps(context);
  props.maximumIterations = 129;
  context.construct(network.GPUTensorFieldStreetTracing, props);
});
add('GPUCapacityConstrainedAllocation', 'maximum demand, facilities and update budget', context => {
  const pointCount = spatial.GPU_CAPACITY_ALLOCATION_MAXIMUM_POINT_COUNT;
  const facilityCount = spatial.GPU_CAPACITY_ALLOCATION_MAXIMUM_FACILITY_COUNT;
  context.graph.add(
    new spatial.GPUCapacityConstrainedAllocation({
      demandPositions: context.view('float32x2', pointCount),
      demandMass: context.view('float32', pointCount),
      facilityPositions: context.view('float32x2', facilityCount),
      capacities: context.view('float32', facilityCount),
      parameters: context.view('float32', 2),
      maximumIterations: spatial.GPU_CAPACITY_ALLOCATION_MAXIMUM_ITERATIONS,
      output: {
        facilityIds: context.view('uint32', pointCount),
        achievedMass: context.view('float32', facilityCount),
        weights: context.view('float32', facilityCount),
        maximumRelativeCapacityError: context.view('float32', 1),
        status: {
          approximation: context.view('uint32', 1),
          converged: context.view('uint32', 1),
          iterationCount: context.view('uint32', 1),
          iterationLimitReached: context.view('uint32', 1),
          validity: context.view('uint32', 1)
        }
      }
    })
  );
});

for (const [name, objectCount, epochCount] of [
  ['maximum object-epoch rows and epoch count with a mask', 4096, 256],
  ['masked observations across three scan levels', 21846, 3],
  ['zero-epoch status publication', 1, 0]
] as const) {
  add('GPUBayesianChangeAccumulation', name, ({graph, view}) => {
    const rowCount = objectCount * epochCount;
    graph.add(
      new spatial.GPUBayesianChangeAccumulation({
        epochCount,
        priors: view('float32x3', objectCount),
        likelihoods: view('float32x3', rowCount),
        ...(rowCount > 0 ? {mask: view('uint32', rowCount)} : {}),
        output: {
          posterior: view('float32x4', rowCount),
          validity: view('uint32', rowCount),
          status: {
            invalidCount: view('uint32', 1),
            complete: view('uint32', 1),
            approximation: view('uint32', 1)
          }
        }
      })
    );
  });
}
for (const kind of ['rectangle', 'raster'] as const) {
  add('GPUPoissonDiskSample', `maximum sampling grid and budgets, ${kind} domain`, context => {
    const rasterGrid: GPURasterMetadata = {
      width: 512,
      height: 512,
      affine: [1, 0, 0, 0, -1, 512],
      pixelInterpretation: 'area'
    };
    const rasterCellCount = rasterGrid.width * rasterGrid.height;
    const capacity = spatial.POISSON_MAXIMUM_CELL_COUNT;
    context.graph.add(
      new spatial.GPUPoissonDiskSample({
        domain:
          kind === 'rectangle'
            ? {kind, bounds: [0, 0, 712.5, 712.5]}
            : {
                kind,
                grid: rasterGrid,
                mask: {
                  id: 'mask',
                  format: 'uint32',
                  storage: {kind: 'buffer', values: context.view('uint32', rasterCellCount)},
                  validity: context.view('uint32', rasterCellCount),
                  noDataValue: 2
                }
              },
        radius: 1,
        maximumIterations: spatial.POISSON_MAXIMUM_ROUNDS,
        attemptsPerRound: spatial.POISSON_MAXIMUM_ATTEMPTS_PER_ROUND,
        parameters: context.view('uint32', spatial.POISSON_SEED_PARAMETER_LENGTH),
        rasterParameters:
          kind === 'raster'
            ? context.view('float32', spatial.POISSON_RASTER_PARAMETER_LENGTH)
            : undefined,
        output: {
          positions: context.view('float32x2', capacity),
          ids: context.view('uint32', capacity),
          status: {
            count: context.view('uint32', 1),
            requiredCount: context.view('uint32', 1),
            overflow: context.view('uint32', 1),
            complete: context.view('uint32', 1),
            unresolvedCount: context.view('uint32', 1),
            iterationCount: context.view('uint32', 1),
            converged: context.view('uint32', 1),
            iterationLimitReached: context.view('uint32', 1),
            approximation: context.view('uint32', 1)
          }
        }
      })
    );
  });
}

for (const suppression of ['hard', 'linear', 'gaussian'] as const) {
  add('GPUInstanceDeduplication', `maximum ${suppression} NMS boxes`, ({graph, view}) => {
    const maximumBoxes =
      suppression === 'hard'
        ? raster.MAXIMUM_DEDUPLICATION_BOX_COUNT
        : raster.MAXIMUM_SOFT_DEDUPLICATION_BOX_COUNT;
    graph.add(
      new raster.GPUInstanceDeduplication({
        mode: 'boxes',
        suppression,
        maximumBoxes,
        boxes: view('float32x4', maximumBoxes),
        scores: view('float32', maximumBoxes),
        classIds: view('uint32', maximumBoxes),
        parameters: view('float32', 3),
        output: {
          ids: view('uint32', maximumBoxes),
          scores: view('float32', maximumBoxes),
          status: {
            count: view('uint32', 1),
            requiredCount: view('uint32', 1),
            overflow: view('uint32', 1),
            complete: view('uint32', 1),
            invalidCount: view('uint32', 1)
          }
        }
      })
    );
  });
}
add(
  'GPUInstanceDeduplication',
  'maximum placed mask tiles, pairs and union rounds',
  ({graph, view}) => {
    const tileCount = raster.MAXIMUM_DEDUPLICATION_TILE_COUNT;
    const instanceCount = raster.MAXIMUM_DEDUPLICATION_INSTANCE_COUNT;
    const tileCellCount = raster.MAXIMUM_DEDUPLICATION_TILE_CELL_COUNT / tileCount;
    const side = Math.sqrt(tileCellCount);
    const grid = raster.makeGPURasterMetadata({width: side, height: side});
    graph.add(
      new raster.GPUInstanceDeduplication({
        mode: 'masks',
        grid,
        tiles: Array.from({length: tileCount}, (_, index) => ({
          columnOffset: 0,
          rowOffset: 0,
          width: side,
          height: side,
          instanceCount: instanceCount / tileCount,
          labels: raster.makeGPURasterBand(view('uint32', tileCellCount), grid, {
            id: `tile-${index}`,
            validity: view('uint32', tileCellCount)
          })
        })),
        maximumInstances: instanceCount,
        pairCapacity: raster.MAXIMUM_DEDUPLICATION_PAIR_CAPACITY,
        maximumIterations: raster.MAXIMUM_DEDUPLICATION_ITERATIONS,
        parameters: view('float32', 3),
        output: {
          globalIds: view('uint32', instanceCount),
          mergedArea: view('uint32', instanceCount),
          status: {
            candidateOverflow: view('uint32', 1),
            iterationCount: view('uint32', 1),
            converged: view('uint32', 1),
            iterationLimitReached: view('uint32', 1),
            complete: view('uint32', 1),
            invalidCount: view('uint32', 1)
          }
        }
      })
    );
  }
);
export const EXPANSION_CASES: readonly KernelAuditCase[] = [...cases, ...EXPANSION_RECIPE_CASES];
