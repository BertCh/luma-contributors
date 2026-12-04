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
import {
  getParcelNetwork,
  getParcelOutputs
} from '../../gpu-network/street-parcel-extraction/street-parcel-fixture';
import {getRoadSceneFixture} from '../../gpu-network/synthetic-scenes/synthetic-road-scene-fixture';
import {
  declareTerrainEdgeCostsOutputs,
  GRID as TERRAIN_EDGE_COST_GRID
} from '../../gpu-network/terrain-edge-costs/terrain-edge-cost-fixtures';
import {getSubdivisionOutputs} from '../../gpu-network/street-parcel-extraction/street-parcel-subdivision-fixture';
import {createParallelWorldsExample} from '../../gpu-raster/fire-spread/parallel-worlds-example';
import {makeModel} from '../../gpu-raster/model-tensor/model-tensor-fixtures';
import {makeRoadStitchingOutput} from '../../gpu-raster/road-extraction/road-endpoint-stitching-test-ports';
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
function makeSceneFlowAuditProps(
  {view}: KernelAuditContext,
  grid: raster.GPURasterSceneFlowProps['grid']
): raster.GPURasterSceneFlowProps {
  const pixelCount = grid.width * grid.height;
  const depthBand = (id: string): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32', pixelCount)},
    validity: view('uint32', pixelCount)
  });
  return {
    grid,
    firstDepth: depthBand('first-depth'),
    secondDepth: depthBand('second-depth'),
    flow: {u: view('float32', pixelCount), v: view('float32', pixelCount)},
    mask: view('uint32', pixelCount),
    inputComplete: view('uint32', 1),
    parameters: view('float32', raster.GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH),
    output: {
      displacement: view('float32x3', pixelCount),
      validity: view('uint32', pixelCount),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  };
}

const sceneFlowMaximumWidth = raster.MAXIMUM_RASTER_SCENE_FLOW_AXIS;
const sceneFlowMaximumHeight = raster.MAXIMUM_RASTER_SCENE_FLOW_PIXELS / sceneFlowMaximumWidth;
add('GPURasterSceneFlow', 'maximum axis and pixels with every input port', context => {
  const props = makeSceneFlowAuditProps(context, {
    width: sceneFlowMaximumWidth,
    height: sceneFlowMaximumHeight
  });
  context.graph.add(new raster.GPURasterSceneFlow(props));
  expect(getDeclaredNodes(context)).toHaveLength(3);
});
add('GPURasterSceneFlow', 'grid width above the maximum', context => {
  const props = makeSceneFlowAuditProps(context, {width: sceneFlowMaximumWidth + 1, height: 1});
  context.construct(raster.GPURasterSceneFlow, props);
});
add('GPURasterSceneFlow', 'grid pixel count above the maximum', context => {
  const props = makeSceneFlowAuditProps(context, {
    width: sceneFlowMaximumWidth,
    height: sceneFlowMaximumHeight + 1
  });
  context.construct(raster.GPURasterSceneFlow, props);
});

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
for (const [width, viewCount, conditioned, description] of [
  [14, 3, false, 'three-view saddle-balanced scene with all raster and camera outputs'],
  [518, 8, false, 'maximum width and view count on one patch row'],
  [518, 8, true, 'maximum view count with camera conditioning and mutable poses']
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
    const layout = raster.getMultiviewDepthWeightLayout(undefined, conditioned);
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
        ...(conditioned
          ? {
              cameraConditioning: {
                intrinsics: Array.from({length: viewCount}, () => [
                  width,
                  0,
                  width / 2,
                  0,
                  width,
                  height / 2,
                  0,
                  0,
                  1
                ]).flat(),
                extrinsics: Array.from({length: viewCount}, (_, index) => [
                  1,
                  0,
                  0,
                  index,
                  0,
                  1,
                  0,
                  0,
                  0,
                  0,
                  1,
                  0
                ]).flat(),
                extrinsicDirection: 'world-to-camera' as const
              },
              cameraPoseParameters: view('float32', viewCount * 9)
            }
          : {}),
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
add(
  'GPUTwoViewTriangulation',
  'maximum shape with all diagnostics and seed outputs',
  ({device, graph, view}) => {
    Object.assign(device.limits, {
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256
    });
    const cameraCount = 65536;
    const pairCount = 65536;
    const matchCount = 1048576;
    const capacity = matchCount;
    graph.add(
      new raster.GPUTwoViewTriangulation({
        cameraCount,
        pairCount,
        matchCount,
        capacity,
        intrinsics: view('float32', cameraCount * 9),
        extrinsics: view('float32', cameraCount * 12),
        pairs: view('uint32x4', pairCount),
        mask: view('uint32', pairCount),
        observations: view('float32x4', matchCount),
        featureIds: view('uint32x2', matchCount),
        parameters: view('float32', 2),
        output: {
          points: view('float32x4', matchCount),
          depths: view('float32x2', matchCount),
          parallax: view('float32', matchCount),
          reprojectionResiduals: view('float32x2', matchCount),
          validity: view('uint32', matchCount),
          cameraPair: {
            pairRow: view('uint32', 1),
            cameraRows: view('uint32x2', 1),
            intrinsics: view('float32', 18),
            extrinsics: view('float32', 24)
          },
          seed: {
            ids: view('uint32', capacity),
            points: view('float32x4', capacity),
            sourceFeatureIds: view('uint32x2', capacity),
            status: {
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1),
              complete: view('uint32', 1)
            }
          }
        }
      })
    );
  }
);

for (const [name, width, height, viewCount, planeCount, refuse] of [
  ['maximum view, plane and hypothesis counts with every optional port', 256, 128, 8, 64, false],
  ['maximum grid width with every optional port', 2048, 16, 8, 64, false],
  ['view count above the maximum', 256, 128, 9, 64, true],
  ['plane count above the maximum', 256, 128, 8, 65, true],
  ['hypothesis count above the maximum', 256, 129, 8, 64, true],
  ['grid width above the maximum', 2049, 16, 8, 64, true]
] as const) {
  add('GPUImagePlaneSweepDepth', name, context => {
    const {device, graph, view} = context;
    Object.assign(device.limits, {minStorageBufferOffsetAlignment: 256});
    const pixelCount = width * height;
    const band = (id: string, length: number): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', length)},
      validity: view('uint32', length)
    });
    const props: raster.GPUImagePlaneSweepDepthProps = {
      device,
      grid: {width, height},
      spatialContext: {coordinateSpace: 'planar', metric: 'native'},
      viewCount,
      planeCount,
      minimumSupport: 7,
      image: band('luminance', pixelCount * viewCount),
      prior: band('prior', pixelCount),
      intrinsics: view('float32', viewCount * 9),
      extrinsics: view('float32', viewCount * 12),
      parameters: view('float32', 3),
      inputStatus: {complete: view('uint32', 1)},
      output: {
        depth: view('float32', pixelCount),
        selectedPlane: view('uint32', pixelCount),
        support: view('uint32', pixelCount),
        ambiguity: view('float32', pixelCount),
        validity: view('uint32', pixelCount),
        status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
      }
    };
    if (refuse) {
      context.construct(raster.GPUImagePlaneSweepDepth, props);
    } else {
      graph.add(new raster.GPUImagePlaneSweepDepth(props));
    }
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

// Maximum capacity with drift declares 48 command nodes.
for (const [name, widthIncrease, matchIncrease] of [
  ['maximum grids and matches with masks, prior pose and drift', 0, 0],
  ['first grid width above the maximum', 1, 0],
  ['match capacity above the maximum', 0, 1]
] as const) {
  add('GPUDepthOdometry', name, context => {
    const {graph, view} = context;
    const axis = raster.MAXIMUM_DEPTH_ODOMETRY_IMAGE_AXIS;
    const pointCount = raster.MAXIMUM_DEPTH_ODOMETRY_MATCH_COUNT;
    const matchCapacity = pointCount + matchIncrease;
    const scalar = () => view('uint32', 1);
    const transform = () => view('float32', raster.DEPTH_ODOMETRY_TRANSFORM_LENGTH);
    const pose = () => ({transform: transform(), validity: scalar()});
    const frame = (side: 'first' | 'second', width: number): raster.GPUDepthOdometryFrame => ({
      grid: {width, height: axis},
      coordinates: view('float32', 2 * pointCount),
      depth: {
        id: side + '-depth',
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32', width * axis)},
        validity: view('uint32', width * axis)
      }
    });
    graph.add(
      context.construct(raster.GPUDepthOdometry, {
        first: frame('first', axis + widthIncrease),
        second: frame('second', axis),
        matches: {
          leftRows: view('uint32', matchCapacity),
          rightRows: view('uint32', matchCapacity),
          status: {
            count: scalar(),
            requiredCount: scalar(),
            overflow: scalar(),
            complete: scalar(),
            candidateOverflow: scalar()
          }
        },
        parameters: view('float32', raster.DEPTH_ODOMETRY_PARAMETER_COUNT),
        previousPose: pose(),
        knownPose: transform(),
        output: {
          relativeTransform: transform(),
          validity: scalar(),
          inlierCount: scalar(),
          path: pose(),
          drift: {values: view('float32', 2), validity: scalar()},
          status: {
            complete: scalar(),
            invalidCount: scalar(),
            inputIncomplete: scalar(),
            approximation: scalar()
          }
        }
      })
    );
  });
}

add(
  'GPUKeyframeSelection',
  'maximum frame, track and match capacities with all status ports',
  ({graph, view}) => {
    const frameCount = raster.MAXIMUM_KEYFRAME_FRAME_COUNT;
    const trackCount = raster.MAXIMUM_KEYFRAME_TRACK_COUNT;
    const matchCount = raster.MAXIMUM_KEYFRAME_MATCH_COUNT;
    const scalar = () => view('uint32', 1);
    graph.add(
      new raster.GPUKeyframeSelection({
        frameCount,
        trackCount,
        maximumIterations: frameCount,
        poses: view('float32', frameCount * raster.KEYFRAME_POSE_WORD_COUNT),
        positions: view('float32', trackCount * frameCount * 2),
        mask: view('uint32', trackCount * frameCount),
        parameters: view('float32', raster.KEYFRAME_PARAMETER_COUNT),
        observationStatus: {complete: scalar()},
        matches: {
          frameRows: view('uint32', matchCount),
          status: {count: scalar(), overflow: scalar(), complete: scalar()}
        },
        output: {
          ids: view('uint32', frameCount),
          poses: view('float32', frameCount * raster.KEYFRAME_POSE_WORD_COUNT),
          matches: {validity: view('uint32', matchCount)},
          status: {
            count: scalar(),
            requiredCount: scalar(),
            overflow: scalar(),
            invalidCount: scalar(),
            iterationCount: scalar(),
            iterationLimitReached: scalar(),
            complete: scalar(),
            approximation: scalar()
          }
        }
      })
    );
  }
);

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
add('GPUImageHeightSurface', 'relative oblique with maximum ground-control discovery', context => {
  const {makeCalibratedBand, ...base} = makeHeightSurfaceAuditInputs(context);
  const {graph, view} = context;
  graph.add(
    new raster.GPUImageHeightSurface({
      ...base,
      mode: 'oblique',
      imageGrid: GRID,
      terrain: makeCalibratedBand('terrain'),
      depth: makeCalibratedBand('depth'),
      parameters: view('float32', raster.GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH),
      depthKind: 'relative-inverse-z',
      groundControls: {
        mask: view('uint32', CELL_COUNT),
        confidence: view('float32', CELL_COUNT),
        parameters: view('float32', raster.GPU_IMAGE_HEIGHT_SURFACE_CONTROL_PARAMETER_LENGTH),
        tileColumns: 8,
        tileRows: 4,
        maximumSteps: raster.GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_CONTROL_STEPS,
        output: {
          anchors: view('uint32x2', 32),
          status: {unresolvedCount: view('uint32', 1)}
        }
      }
    })
  );
});
for (const withReference of [false, true]) {
  add(
    'GPURasterSpatialSuperResolution',
    withReference
      ? 'area refinement with tiled reference and global report'
      : 'masked area refinement',
    ({graph, view}) => {
      const grid: GPURasterMetadata = {
        width: 3,
        height: 3,
        affine: [9, 3, 10, -6, 12, 7],
        pixelInterpretation: 'area'
      };
      const sourceCount = grid.width * grid.height;
      const refinedGrid = raster.getGPURasterSpatialSuperResolutionGrid(grid);
      const cellCount = refinedGrid.width * refinedGrid.height;
      const tileSize = 4;
      const tileCount =
        Math.ceil(refinedGrid.width / tileSize) * Math.ceil(refinedGrid.height / tileSize);
      const table = (length: number) => ({
        metrics: view('float32x4', length),
        counts: view('uint32x4', length),
        diagnostics: view('uint32x4', length)
      });
      graph.add(
        new raster.GPURasterSpatialSuperResolution({
          grid,
          source: raster.makeGPURasterBand(view('float32', sourceCount), grid, {
            id: 'source',
            validity: view('uint32', sourceCount),
            noDataValue: -9999
          }),
          parameters: view('float32', raster.GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH),
          output: {
            values: view('float32', cellCount),
            validity: view('uint32', cellCount),
            synthesized: view('uint32', cellCount),
            status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
          },
          ...(withReference
            ? {
                reference: {
                  grid: refinedGrid,
                  band: raster.makeGPURasterBand(view('float32', cellCount), refinedGrid, {
                    id: 'reference',
                    validity: view('uint32', cellCount)
                  }),
                  tileSize,
                  parameters: view(
                    'float32',
                    raster.GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH
                  ),
                  output: {
                    tiles: table(tileCount),
                    global: table(1),
                    status: {
                      validity: view('uint32', 1),
                      complete: view('uint32', 1),
                      invalidCount: view('uint32', 1)
                    }
                  }
                }
              }
            : {})
        })
      );
    }
  );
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
          pixelBoxes: view('float32x4', capacity),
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

for (const [model, hiddenWidth] of [
  ['nano', 128],
  ['small', 256]
] as const) {
  add(
    'GPUDFineObjectDetectionHead',
    `D-FINE ${model} head with maximum class columns and detection capacity`,
    ({device, graph, view}) => {
      Object.defineProperty(device, 'limits', {
        value: {
          ...device.limits,
          maxBindGroups: 4,
          maxBindingsPerBindGroup: 1000,
          minStorageBufferOffsetAlignment: 256
        }
      });
      const classCount = 256;
      const capacity = 300;
      const queryCount = 300;
      const maximumBufferBytes = 4 * 1024 * 1024;
      const layout = raster.getDFineObjectDetectionHeadWeightLayout({
        model,
        classCount,
        maximumBufferBytes
      });
      graph.add(
        new raster.GPUDFineObjectDetectionHead({
          device,
          grid: {
            width: 640,
            height: 640,
            affine: [1, 0, 0, 0, -1, 640],
            pixelInterpretation: 'area'
          },
          model,
          classCount,
          decoderQueries: Array.from({length: 3}, () => view('float32', queryCount * hiddenWidth)),
          referenceBoxes: view('float32', queryCount * 4),
          weights: {
            buffers: layout.bufferLengths.map(length => view('float32', length)),
            maximumBufferBytes
          },
          parameters: view('float32', raster.IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH),
          output: {
            boxes: view('float32x4', capacity),
            pixelBoxes: view('float32x4', capacity),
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
}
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

function windowReductionProps(
  {view}: KernelAuditContext,
  format: 'float32' | 'sint32' | 'uint32',
  edgeCount = 257
): raster.GPURasterWindowReductionProps {
  const storageWidth = 4002;
  const storageHeight = 4002;
  const storageCellCount = storageWidth * storageHeight;
  const sumFormat = format === 'float32' ? 'sint32' : 'uint32';
  const sumLength = format === 'float32' ? raster.RASTER_WINDOW_FLOAT_SUM_WORD_COUNT : 4;
  return {
    band: {
      id: 'window-source',
      format,
      storage: {kind: 'buffer', values: view(format, storageCellCount)},
      validity: view('uint32', storageCellCount),
      noDataValue: format === 'uint32' ? 0xffffffff : -9999
    } as GPURasterBufferBand,
    availablePixelBounds: [0, 0, storageWidth, storageHeight],
    corePixelBounds: [1, 1, 4001, 4001],
    histogramEdges: view(format, edgeCount),
    inputComplete: view('uint32', 1),
    output: {
      sum: view(sumFormat, sumLength),
      extent: view(format, 2),
      histogram: view('uint32', 256),
      validCount: view('uint32', 1),
      status: {complete: view('uint32', 1)}
    }
  };
}

for (const format of ['float32', 'sint32', 'uint32'] as const) {
  add('GPURasterWindowReduction', `${format} core at cell and histogram limits`, context => {
    const props = windowReductionProps(context, format);
    context.graph.add(context.construct(raster.GPURasterWindowReduction, props));
  });
}
add('GPURasterWindowReduction', 'histogram edges above the maximum', context => {
  const props = windowReductionProps(context, 'uint32', 258);
  context.graph.add(context.construct(raster.GPURasterWindowReduction, props));
});
add('GPURasterWindowReduction', 'float sum output shorter than the digit layout', context => {
  const props = windowReductionProps(context, 'float32');
  props.output.sum = context.view('sint32', raster.RASTER_WINDOW_FLOAT_SUM_WORD_COUNT - 1);
  context.graph.add(context.construct(raster.GPURasterWindowReduction, props));
});
add(
  'GPURasterWindowReduction',
  'integer preparation exceeds available storage bindings',
  context => {
    const {device, graph} = context;
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBuffersPerShaderStage: 6}
    });
    const props = windowReductionProps(context, 'uint32');
    graph.add(context.construct(raster.GPURasterWindowReduction, props));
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
for (const [name, stage, memoryCapacity] of [
  ['maximum initialization frame with all prompts', 'initialize', 7],
  ['maximum tracking frame with imported memory', 'track', 7],
  ['memory capacity above the maximum', 'track', 8]
] as const) {
  add('GPUVideoSegmentAnything2', name, context => {
    const {device, graph, view} = context;
    Object.assign(device.limits, {
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256
    });
    const grid = {width: 4096, height: 4096};
    const sizes = raster.getSAM2OutputSizes(grid, false);
    const bankSizes = raster.getSAM2VideoMemorySizes();
    const pointCount = 64;
    const route =
      stage === 'initialize'
        ? {
            stage: 'initialize' as const,
            points: {
              count: pointCount,
              coordinates: view('float32', pointCount * 2),
              labels: view('uint32', pointCount)
            },
            box: view('float32', 4),
            maskPrompt: view('float32', sizes.lowResolutionLogits)
          }
        : {stage: 'track' as const};
    graph.add(
      context.construct(raster.GPUVideoSegmentAnything2, {
        ...route,
        device,
        grid,
        memoryCapacity,
        parameters: view('uint32', 3),
        memory: importPromptAuditView(context, 'sam2-video-memory', 'float32', bankSizes.memory),
        memoryState: importPromptAuditView(
          context,
          'sam2-video-state',
          'uint32',
          bankSizes.memoryState
        ),
        weights: Object.fromEntries(
          Object.entries(raster.getSAM2VideoWeightLayout(stage).groupLengths).map(
            ([name, length]) => [name, view('float32', length)]
          )
        ),
        features: {
          embedding: view('float32', sizes.embedding),
          highResolutionFeatures: [
            view('float32', sizes.highResolutionFeatures[0]),
            view('float32', sizes.highResolutionFeatures[1])
          ],
          status: {complete: view('uint32', 1)}
        },
        output: {
          lowResolutionLogits: view('float32', sizes.lowResolutionLogits),
          maskLogits: view('float32', sizes.maskLogits),
          iou: view('float32', sizes.iou),
          objectScoreLogit: view('float32', sizes.objectScoreLogit),
          status: {
            complete: view('uint32', 1),
            overflow: view('uint32', 1),
            inputIncomplete: view('uint32', 1)
          }
        }
      })
    );
  });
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

function makeTrainingSamplesAuditProps(
  {view}: KernelAuditContext,
  {maximum = false, patchRadius = maximum ? 7 : 1}: {maximum?: boolean; patchRadius?: number} = {}
): raster.GPURasterTrainingSamplesProps {
  const grid = maximum ? raster.makeGPURasterMetadata({width: 1024, height: 1024}) : GRID;
  const cellCount = grid.width * grid.height;
  const bandCount = maximum ? 32 : 2;
  const classCount = maximum ? 256 : 3;
  const foldCount = maximum ? 64 : 2;
  const capacity = maximum ? 1 : 11;
  const rows = () => view('uint32', capacity);
  const scalar = () => view('uint32', 1);
  return {
    grid,
    labelBand: raster.makeGPURasterBand(view('uint32', cellCount), grid, {
      id: 'classes',
      validity: view('uint32', cellCount)
    }),
    featureBands: Array.from({length: bandCount}, (_, bandIndex) =>
      raster.makeGPURasterBand(view('float32', cellCount), grid, {
        id: `band-${bandIndex}`,
        validity: view('uint32', cellCount)
      })
    ),
    blockIds: view('uint32', cellCount),
    blockFolds: view('uint32', maximum ? 65536 : 3),
    classCount,
    foldCount,
    patchRadius,
    parameters: view('uint32', raster.GPU_RASTER_TRAINING_SAMPLES_PARAMETER_LENGTH),
    output: {
      ids: rows(),
      labels: rows(),
      blockIds: rows(),
      foldIds: rows(),
      validity: rows(),
      features: view('float32', capacity * (2 * patchRadius + 1) ** 2 * bandCount),
      classCounts: view('uint32', foldCount * classCount),
      status: {count: scalar(), requiredCount: scalar(), overflow: scalar(), complete: scalar()}
    }
  };
}

add('GPURasterTrainingSamples', 'maximum grid, patch, bands and fold-class groups', context => {
  context.graph.add(
    new raster.GPURasterTrainingSamples(makeTrainingSamplesAuditProps(context, {maximum: true}))
  );
});
add('GPURasterTrainingSamples', 'patch radius above the maximum', context => {
  context.construct(
    raster.GPURasterTrainingSamples,
    makeTrainingSamplesAuditProps(context, {patchRadius: 8})
  );
});

function makeTrainingFoldAuditProps(
  {view}: KernelAuditContext,
  binCount = 32
): raster.GPURasterTrainingFoldProps {
  const rowCount = 11;
  const featureCount = 32;
  const foldCount = 2;
  const rows = () => view('uint32', rowCount);
  return {
    samples: {blockIds: rows(), validity: rows(), labels: rows()},
    blockTraining: view('uint32', 3 * foldCount),
    foldCount,
    heldOutFold: view('uint32', 1),
    binning: {
      features: view('float32', rowCount * featureCount),
      boundaries: view('float32', featureCount * (binCount - 1)),
      binCount
    },
    output: {
      validity: rows(),
      labels: rows(),
      featureBins: view('uint32', rowCount * featureCount)
    }
  };
}

add('GPURasterTrainingFold', 'training-mask gather and maximum features and bins', context => {
  context.graph.add(new raster.GPURasterTrainingFold(makeTrainingFoldAuditProps(context)));
});
add('GPURasterTrainingFold', 'bin count above the maximum', context => {
  context.construct(raster.GPURasterTrainingFold, makeTrainingFoldAuditProps(context, 33));
});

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
function createRasterToPointsAuditProps(
  context: KernelAuditContext,
  capacity: number,
  storageKind: 'buffer' | 'texture'
): raster.GPURasterToPointsProps {
  const {graph, texture, view} = context;
  const grid: GPURasterMetadata = {
    width: 19,
    height: 17,
    affine: [2, 1, 100, 0.5, -3, 200],
    pixelInterpretation: 'area'
  };
  const cellCount = grid.width * grid.height;
  const padded = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => {
    const backing = view(format, length + 2);
    return graph.createDataView(backing.buffer, {format, length, byteOffset: 8});
  };
  const validity = padded('uint32', cellCount);
  const values: raster.GPURasterToPointsProps['values'] =
    storageKind === 'buffer'
      ? {
          id: 'padded-native-band',
          format: 'uint32',
          noDataValue: 16_777_217,
          scale: 0.5,
          offset: -1,
          validity,
          storage: {kind: 'buffer', values: padded('uint32', cellCount + 1)}
        }
      : {
          id: 'sampled-float-band',
          format: 'float32',
          noDataValue: -9999,
          scale: 0.5,
          offset: -1,
          validity,
          storage: {
            kind: 'texture',
            view: graph.createTextureView(texture('r32float', grid.width, grid.height))
          }
        };
  return {
    grid,
    values,
    parameters: padded('float32', raster.GPU_RASTER_TO_POINTS_PARAMETER_LENGTH),
    output: {
      ids: padded('uint32', capacity),
      positions: padded('float32x2', capacity),
      values: padded('float32', capacity),
      status: {
        count: padded('uint32', 1),
        requiredCount: padded('uint32', 1),
        overflow: padded('uint32', 1)
      }
    }
  };
}

add('GPURasterToPoints', 'padded native band over multiple scan blocks', context => {
  context.graph.add(
    new raster.GPURasterToPoints(createRasterToPointsAuditProps(context, 257, 'buffer'))
  );
});
add('GPURasterToPoints', 'sampled float texture with bounded scatter', context => {
  context.graph.add(
    new raster.GPURasterToPoints(createRasterToPointsAuditProps(context, 4, 'texture'))
  );
});
add('GPURasterToPoints', 'count-only publication with empty point columns', context => {
  context.graph.add(
    new raster.GPURasterToPoints(createRasterToPointsAuditProps(context, 0, 'buffer'))
  );
});
add('GPURasterToPoints', 'positions view longer than ID capacity', context => {
  const props = createRasterToPointsAuditProps(context, 4, 'buffer');
  const positions = context.view('float32x2', 5);
  context.graph.add(
    context.construct(raster.GPURasterToPoints, {
      ...props,
      output: {...props.output, positions}
    })
  );
});
add('GPURasterToPoints', 'placement view shorter than six words', context => {
  const props = createRasterToPointsAuditProps(context, 4, 'buffer');
  context.graph.add(
    context.construct(raster.GPURasterToPoints, {...props, parameters: context.view('float32', 5)})
  );
});
add(
  'GPURasterMaskPolygonSimplification',
  'staircase tile with both status ports and boundary simplification',
  ({graph, view}) => {
    const grid = raster.makeGPURasterMetadata({width: 4, height: 4});
    const scalar = () => view('uint32', 1);
    const geometry = () => ({
      positions: view('float32x2', 80),
      ringOffsets: view('uint32', 11),
      polygonOffsets: view('uint32', 9),
      polygonClassValue: view('uint32', 8),
      sourceFeatureRows: view('uint32', 8)
    });
    const counts = () => ({
      count: scalar(),
      requiredCount: scalar(),
      ringCount: scalar(),
      requiredRingCount: scalar(),
      vertexCount: scalar(),
      requiredVertexCount: scalar(),
      overflow: scalar(),
      complete: scalar()
    });
    const input = {
      ...geometry(),
      polygonArea: view('float32', 8),
      status: counts()
    };
    graph.add(
      new raster.GPURasterMaskPolygons({
        grid,
        input: raster.makeGPURasterBand(view('uint32', 16), grid),
        parameters: view('float32', raster.GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH),
        output: input
      })
    );
    graph.add(
      new spatial.GPURasterMaskPolygonSimplification({
        input,
        parameters: view('float32', spatial.GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH),
        simplifyBoundary: true,
        maximumIterations: 8,
        output: {
          ...geometry(),
          sourcePolygonArea: view('float32', 8),
          status: {
            ...counts(),
            inputIncomplete: scalar(),
            candidateOverflow: scalar(),
            approximation: scalar(),
            converged: scalar(),
            iterationLimitReached: scalar()
          }
        }
      })
    );
  }
);

const footprintRingCapacity = raster.GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT;
const footprintVertexCapacity = 5 * footprintRingCapacity;
const footprintParameterLength = spatial.GPU_FOOTPRINT_REGULARIZATION_PARAMETER_LENGTH;
for (const {
  name,
  vertexCapacity,
  ringCapacity,
  polygonCapacity,
  parameterLength = footprintParameterLength,
  withOptionalPorts = true
} of [
  {
    name: 'small live footprints with core status views',
    vertexCapacity: 64,
    ringCapacity: 8,
    polygonCapacity: 4,
    withOptionalPorts: false
  },
  {
    name: 'maximum live footprints with provenance and inherited status',
    vertexCapacity: footprintVertexCapacity,
    ringCapacity: footprintRingCapacity,
    polygonCapacity: footprintRingCapacity
  },
  {
    name: 'position capacity above the maximum',
    vertexCapacity: footprintVertexCapacity + 1,
    ringCapacity: footprintRingCapacity,
    polygonCapacity: footprintRingCapacity
  },
  {
    name: 'ring offsets above the maximum',
    vertexCapacity: footprintVertexCapacity,
    ringCapacity: footprintRingCapacity + 1,
    polygonCapacity: footprintRingCapacity
  },
  {
    name: 'polygon offsets above the maximum',
    vertexCapacity: footprintVertexCapacity,
    ringCapacity: footprintRingCapacity,
    polygonCapacity: footprintRingCapacity + 1
  },
  {
    name: 'parameter view shorter than three words',
    vertexCapacity: 64,
    ringCapacity: 8,
    polygonCapacity: 4,
    parameterLength: footprintParameterLength - 1
  }
]) {
  add('GPUFootprintRegularization', name, ({construct, graph, view}) => {
    const scalar = () => view('uint32', 1);
    const liveStatus = () => ({
      count: scalar(),
      ringCount: scalar(),
      vertexCount: scalar(),
      complete: scalar(),
      overflow: scalar()
    });
    graph.add(
      construct(spatial.GPUFootprintRegularization, {
        input: {
          positions: view('float32x2', vertexCapacity),
          ringOffsets: view('uint32', ringCapacity + 1),
          polygonOffsets: view('uint32', polygonCapacity + 1),
          polygonClassValue: view('uint32', polygonCapacity),
          sourceFeatureRows: view('uint32', polygonCapacity),
          ...(withOptionalPorts && {
            sourceFeatureIds: view('uint32', polygonCapacity),
            sourcePolygonArea: view('float32', polygonCapacity)
          }),
          status: {
            ...liveStatus(),
            ...(withOptionalPorts && {
              inputIncomplete: scalar(),
              requiredCount: scalar(),
              requiredRingCount: scalar(),
              requiredVertexCount: scalar(),
              approximation: scalar(),
              candidateOverflow: scalar(),
              converged: scalar(),
              invalidCount: scalar(),
              iterationLimitReached: scalar(),
              unresolvedCount: scalar()
            })
          }
        },
        parameters: view('float32', parameterLength),
        output: {
          positions: view('float32x2', vertexCapacity),
          regularized: view('uint32', polygonCapacity),
          status: {
            ...liveStatus(),
            inputIncomplete: scalar(),
            approximation: scalar()
          }
        }
      })
    );
  });
}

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
for (const dtype of ['float32', 'float16'] as const) {
  add(
    'GPUModelMaskDecoder',
    `${dtype} 32-class stride-two logits with every optional view`,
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
        const classCount = 32;
        const sourceGrid = raster.makeGPURasterMetadata({width: 15, height: 13});
        const cellCount = sourceGrid.width * sourceGrid.height;
        const model = makeModel({
          output: {
            kind: 'logit',
            layout: dtype === 'float16' ? 'NHWC' : 'NCHW',
            dtype,
            outputStride: 2,
            classNames: Array.from({length: classCount}, (_, index) => `class-${index}`)
          }
        });
        const geometry = raster.getGPUModelTensorGeometry(sourceGrid, model);
        const [predictionWidth, predictionHeight] = geometry.predictionSize;
        graph.add(
          new raster.GPUModelMaskDecoder({
            device,
            model,
            geometry,
            predictions: view(
              dtype === 'float16' ? 'uint32' : 'float32',
              geometry.predictionWordCount
            ),
            inputValidity: view('uint32', geometry.tensorGrid.width * geometry.tensorGrid.height),
            predictionValidity: view('uint32', predictionWidth * predictionHeight),
            sourceValidity: view('uint32', cellCount),
            predictionStatus: {complete: view('uint32', 1)},
            parameters: view('float32', 1),
            topK: classCount,
            output: {
              classIds: view('uint32', cellCount),
              validity: view('uint32', cellCount),
              topClassIds: view('uint32', classCount * cellCount),
              topProbabilities: view('float32', classCount * cellCount),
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

add('GPUVolumeGradient', 'maximum volume with validity and runtime spacing', ({graph, view}) => {
  const sampleCount = raster.GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES;
  graph.add(
    new raster.GPUVolumeGradient({
      grid: {dimensions: [256, 256, 128], spacing: [1, 2, 3]},
      boundary: 'periodic',
      values: view('float32', sampleCount),
      validity: view('uint32', sampleCount),
      parameters: view('float32', raster.GPU_VOLUME_GRADIENT_PARAMETER_LENGTH),
      output: {
        gradient: view('float32x3', sampleCount),
        validity: view('uint32', sampleCount),
        status: {complete: view('uint32', 1)}
      }
    })
  );
});
add('GPUVolumeGradient', 'short axes with construction spacing', ({graph, view}) => {
  const sampleCount = 6;
  graph.add(
    new raster.GPUVolumeGradient({
      grid: {dimensions: [1, 2, 3], spacing: [1, 2, 3]},
      boundary: 'one-sided',
      values: view('float32', sampleCount),
      output: {
        gradient: view('float32x3', sampleCount),
        validity: view('uint32', sampleCount),
        status: {complete: view('uint32', 1)}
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

for (const [name, dimensions, rayCount, reset, rayFlags] of [
  ['maximum volume with accumulation and both ray flags', [128, 128, 256], 65793, false, true],
  ['maximum ray rows with reset and both ray flags', [12, 11, 11], 1048576, true, true],
  ['maximum voxel axis with accumulation and default ray flags', [8192, 1, 1], 4096, false, false]
] as const) {
  add('GPUVolumeOccupancyFusion', name, ({graph}) => {
    const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
    const offset = 4;
    const usage = Buffer.STORAGE;
    const packed = <Format extends 'float32' | 'float32x3' | 'sint32' | 'uint32'>(
      id: string,
      format: Format,
      length: number,
      persistent = false
    ) => {
      const byteLength = offset + length * (format === 'float32x3' ? 12 : 4);
      const props = {id, byteLength, usage};
      const buffer = persistent ? graph.importBuffer(props) : graph.createTransientBuffer(props);
      return graph.createDataView(buffer, {format, length, byteOffset: offset});
    };
    graph.add(
      new raster.GPUVolumeOccupancyFusion({
        grid: {dimensions, parameters: packed('grid', 'float32', 4)},
        origins: packed('origins', 'float32x3', rayCount),
        endpoints: packed('endpoints', 'float32x3', rayCount),
        ...(rayFlags
          ? {
              mask: packed('mask', 'uint32', rayCount),
              hits: packed('hits', 'uint32', rayCount)
            }
          : {}),
        parameters: packed('evidence-parameters', 'uint32', 3),
        reset,
        output: {
          logOdds: packed('log-odds', 'sint32', cellCount, true),
          validity: packed('validity', 'uint32', cellCount, true),
          status: {
            invalidCount: packed('invalid-count', 'uint32', 1),
            invalidParameters: packed('invalid-parameters', 'uint32', 1),
            complete: packed('complete', 'uint32', 1)
          }
        }
      })
    );
  });
}

function makeSemanticVoxelFusionAuditProps(
  context: KernelAuditContext,
  dimensions: readonly [number, number, number] = [2, 1, 1],
  width = 2,
  height = 1,
  featureCount = 2
): raster.GPUSemanticVoxelFusionProps {
  const {graph, view} = context;
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const pixelCount = width * height;
  const imported = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) =>
    graph.createDataView(graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}), {
      format,
      length
    });
  return {
    grid: {dimensions, parameters: view('float32', 4)},
    imageGrid: {width, height},
    cameraKind: 'perspective',
    splatCameraParameters: view('float32', 24),
    depth: {
      id: 'camera-z',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', pixelCount)},
      validity: view('uint32', pixelCount)
    },
    featureCount,
    values: view('float32', pixelCount * featureCount),
    mask: view('uint32', pixelCount),
    pixelWeights: view('float32', pixelCount),
    inputComplete: view('uint32', 1),
    occupancy: view('uint32', Math.ceil(cellCount / 32)),
    occupancyComplete: view('uint32', 1),
    parameters: view('float32', raster.GPU_SEMANTIC_VOXEL_FUSION_PARAMETER_LENGTH),
    output: {
      mean: imported('semantic-mean', 'float32', cellCount * featureCount),
      weightSum: imported('semantic-weight-sum', 'float32', cellCount),
      validity: imported('semantic-validity', 'uint32', cellCount),
      status: {
        invalidCount: view('uint32', 1),
        inputIncomplete: view('uint32', 1),
        approximation: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
}

add('GPUSemanticVoxelFusion', 'maximum pixel count and dense scratch with all ports', context => {
  // Two features use 48 scratch bytes per voxel plus a 24-byte frame header.
  // The selected dimensions fit 699,050 voxels, the last whole voxel under the binding cap.
  const props = makeSemanticVoxelFusionAuditProps(context, [550, 31, 41], 8192, 512);
  context.graph.add(new raster.GPUSemanticVoxelFusion(props));
});
add('GPUSemanticVoxelFusion', 'maximum feature count with a full feature binding', context => {
  const props = makeSemanticVoxelFusionAuditProps(
    context,
    [2, 1, 1],
    8192,
    1,
    raster.GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_FEATURE_COUNT
  );
  context.graph.add(new raster.GPUSemanticVoxelFusion(props));
});
add('GPUSemanticVoxelFusion', 'feature count above the maximum', context => {
  const props = makeSemanticVoxelFusionAuditProps(context);
  context.construct(raster.GPUSemanticVoxelFusion, {
    ...props,
    featureCount: raster.GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_FEATURE_COUNT + 1
  });
});
add('GPUSemanticVoxelFusion', 'dense scratch above the binding cap', context => {
  const props = makeSemanticVoxelFusionAuditProps(context);
  context.construct(raster.GPUSemanticVoxelFusion, {
    ...props,
    grid: {...props.grid, dimensions: [551, 31, 41]}
  });
});
add('GPUSemanticVoxelFusion', 'imported state and disjoint status bindings', context => {
  const {graph} = context;
  const props = makeSemanticVoxelFusionAuditProps(context);
  const transientMean = context.view('float32', props.output.mean.length);
  expect(
    () =>
      new raster.GPUSemanticVoxelFusion({
        ...props,
        output: {...props.output, mean: transientMean}
      })
  ).toThrow(
    /^semantic-voxel-fusion output\.mean must use an imported nontransient buffer for replay$/
  );

  const statusBuffer = context.buffer(8, 'semantic-aliased-status');
  const status = {
    ...props.output.status,
    invalidCount: graph.createDataView(statusBuffer, {format: 'uint32', length: 1}),
    complete: graph.createDataView(statusBuffer, {format: 'uint32', length: 1, byteOffset: 4})
  };
  expect(
    () =>
      new raster.GPUSemanticVoxelFusion({
        ...props,
        output: {...props.output, status}
      })
  ).toThrow(
    /^semantic-voxel-fusion output\.status\.invalidCount chunk 0 and output\.status\.complete chunk 0 aligned binding byte ranges must not overlap$/
  );
  graph.add(new raster.GPUSemanticVoxelFusion(props));
});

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

function makeNestedEmptySpaceSkipAuditProps(
  context: KernelAuditContext,
  withAtlas = true
): raster.GPUNestedEmptySpaceSkipTraversalProps {
  const rayCount = raster.GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT;
  return {
    input: {
      dimensions: withAtlas ? [8192, 16, 32] : [8192, 512, 1],
      bricks: context.view('uint32x2', raster.GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT),
      brickCells: withAtlas
        ? context.view('uint32', raster.GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT)
        : undefined
    },
    rayStarts: context.view('sint32x3', rayCount),
    rayEnds: context.view('sint32x3', rayCount),
    output: {hits: context.view('uint32x4', rayCount)}
  };
}

add('GPUNestedEmptySpaceSkipTraversal', 'maximum grid, octets, atlas and rays', context => {
  const props = makeNestedEmptySpaceSkipAuditProps(context);
  context.graph.add(new raster.GPUNestedEmptySpaceSkipTraversal(props));
});
add(
  'GPUNestedEmptySpaceSkipTraversal',
  'tag-only traversal at maximum grid extent sum',
  context => {
    const props = makeNestedEmptySpaceSkipAuditProps(context, false);
    context.graph.add(new raster.GPUNestedEmptySpaceSkipTraversal(props));
  }
);
add('GPUNestedEmptySpaceSkipTraversal', 'grid axis above the maximum', context => {
  const props = makeNestedEmptySpaceSkipAuditProps(context);
  props.input.dimensions = [raster.GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS + 1, 16, 32];
  context.construct(raster.GPUNestedEmptySpaceSkipTraversal, props);
});
add('GPUNestedEmptySpaceSkipTraversal', 'grid cell count above the maximum', context => {
  const props = makeNestedEmptySpaceSkipAuditProps(context);
  props.input.dimensions = [8192, 16, 33];
  context.construct(raster.GPUNestedEmptySpaceSkipTraversal, props);
});
add('GPUNestedEmptySpaceSkipTraversal', 'brick table one octet above the maximum', context => {
  const props = makeNestedEmptySpaceSkipAuditProps(context);
  props.input.bricks = context.view(
    'uint32x2',
    raster.GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT + 8
  );
  context.construct(raster.GPUNestedEmptySpaceSkipTraversal, props);
});
add('GPUNestedEmptySpaceSkipTraversal', 'atlas one word above the maximum', context => {
  const props = makeNestedEmptySpaceSkipAuditProps(context);
  props.input.brickCells = context.view(
    'uint32',
    raster.GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT + 1
  );
  context.construct(raster.GPUNestedEmptySpaceSkipTraversal, props);
});
add('GPUNestedEmptySpaceSkipTraversal', 'ray count above the maximum', context => {
  const props = makeNestedEmptySpaceSkipAuditProps(context);
  const rayCount = raster.GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT + 1;
  props.rayStarts = context.view('sint32x3', rayCount);
  props.rayEnds = context.view('sint32x3', rayCount);
  props.output.hits = context.view('uint32x4', rayCount);
  context.construct(raster.GPUNestedEmptySpaceSkipTraversal, props);
});
add('GPUNestedEmptySpaceSkipTraversal', 'iteration budget above the grid extent sum', context => {
  const props = makeNestedEmptySpaceSkipAuditProps(context, false);
  props.maximumIterations = props.input.dimensions.reduce((sum, extent) => sum + extent, 1);
  context.construct(raster.GPUNestedEmptySpaceSkipTraversal, props);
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

for (const frameCount of [5, 1]) {
  add(
    'GPURasterTemporalWaveletTransform',
    frameCount === 1 ? 'singleton with linked status' : 'five frames with linked status',
    ({graph, view}) => {
      const grid = raster.makeGPURasterMetadata({width: 17, height: 9, cellSize: [2, 3]});
      const length = frameCount * grid.width * grid.height;
      const allocate = () => ({
        values: view('sint32', length),
        status: {complete: view('uint32', 1), overflow: view('uint32', 1)}
      });
      const coefficients = allocate();
      graph.add(
        new raster.GPURasterTemporalWaveletTransform({
          id: 'decompose-time',
          grid,
          frameCount,
          direction: 'forward',
          input: view('sint32', length),
          output: coefficients
        })
      );
      graph.add(
        new raster.GPURasterTemporalWaveletTransform({
          id: 'reconstruct-time',
          grid,
          frameCount,
          direction: 'inverse',
          input: coefficients.values,
          inputStatus: coefficients.status,
          output: allocate()
        })
      );
    }
  );
}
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

function makeRoadStitchingAuditProps(
  {view}: KernelAuditContext,
  mode: 'retrace' | 'explicit',
  refusal?: 'bounds' | 'shape'
): raster.GPURoadEndpointStitchingProps {
  const explicit = mode === 'explicit';
  const grid: GPURasterMetadata = explicit
    ? {
        width: 8,
        height: 12,
        affine: [1, 0, -10, 0, 1, 60],
        pixelInterpretation: 'point',
        coordinateReferenceSystem: {authority: 'EPSG:4326'}
      }
    : {...GRID, width: refusal === 'bounds' ? 513 : 512, height: 512};
  const pixelBounds: raster.GPURoadEndpointStitchingTile['pixelBounds'][] = explicit
    ? [
        [1, 6, 3, 8],
        [3, 8, 5, 10]
      ]
    : [
        [0, 0, 256, grid.height],
        [256, 0, grid.width, grid.height]
      ];
  const tiles = pixelBounds.map((bounds, index): raster.GPURoadEndpointStitchingTile => {
    const cells = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]);
    const prefix = `road-tile-${index}`;
    return {
      pixelBounds: bounds,
      ...(explicit ? {attachmentNodes: view('uint32', cells, `${prefix}-map`)} : {}),
      network: {
        skeleton: {
          nodes: {
            positions: view('float32x2', 4, `${prefix}-positions`),
            status: {count: view('uint32', 1, `${prefix}-node-count`)}
          },
          edges: {
            endpoints: view('uint32x2', 4, `${prefix}-endpoints`),
            lengths: view('float32', 4, `${prefix}-lengths`),
            sourceFeatureRows: view('uint32', 4, `${prefix}-starts`),
            endAttachmentCells: view('uint32', 4, `${prefix}-ends`),
            status: {count: view('uint32', 1, `${prefix}-edge-count`)}
          }
        },
        stitchingMask: {
          values: view('uint32', cells, `${prefix}-mask`),
          validity: view('uint32', cells, `${prefix}-validity`)
        },
        status: {
          complete: view('uint32', 1, `${prefix}-complete`),
          overflow: view('uint32', 1, `${prefix}-overflow`)
        }
      }
    };
  });
  const capacity =
    refusal === 'bounds'
      ? {nodeCapacity: 1, edgeCapacity: 1}
      : raster.getGPURoadEndpointStitchingCapacity(grid, tiles);
  const output = makeRoadStitchingOutput(
    (name, format, length) => view(format, length, `road-stitched-${name}`),
    capacity
  );
  const cellSizeMode = explicit ? 'geographic' : 'uniform';
  const parameterLength = raster.getGPURasterSkeletonNetworkParameterValues({
    grid,
    cellSizeMode
  }).length;
  return {
    grid,
    tiles,
    cellSizeMode,
    maximumIterations: 2,
    maximumThinningIterations: 2,
    parameters: view('float32', parameterLength - Number(refusal === 'shape'), 'road-parameters'),
    output
  };
}

add('GPURoadEndpointStitching', 'maximum retracing window with mask and validity', context => {
  context.graph.add(
    context.construct(
      raster.GPURoadEndpointStitching,
      makeRoadStitchingAuditProps(context, 'retrace')
    )
  );
});

add('GPURoadEndpointStitching', 'explicit geographic corner links and alias guard', context => {
  const props = makeRoadStitchingAuditProps(context, 'explicit');
  expect(
    () =>
      new raster.GPURoadEndpointStitching({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, complete: props.tiles[0].network.status.complete}
        }
      })
  ).toThrow(
    'road-endpoint-stitching outputs must not share buffers with inputs: output.status.complete conflicts with tiles[0].network.status.complete'
  );
  context.graph.add(context.construct(raster.GPURoadEndpointStitching, props));
});

add('GPURoadEndpointStitching', 'retracing window above the maximum', context => {
  context.graph.add(
    context.construct(
      raster.GPURoadEndpointStitching,
      makeRoadStitchingAuditProps(context, 'retrace', 'bounds')
    )
  );
});

add('GPURoadEndpointStitching', 'packed affine shorter than the declared shape', context => {
  context.graph.add(
    context.construct(
      raster.GPURoadEndpointStitching,
      makeRoadStitchingAuditProps(context, 'explicit', 'shape')
    )
  );
});

function makeRoadTilePreparationAuditProps(
  {view}: KernelAuditContext,
  grid: raster.GPURoadTilePreparationProps['grid'],
  cores: readonly Pick<raster.GPURoadTilePreparationTile, 'pixelBounds' | 'grade'>[]
): raster.GPURoadTilePreparationProps {
  const cellCounts = cores.map(
    ({pixelBounds: [left, top, right, bottom]}) => (right - left) * (bottom - top)
  );
  const scalar = (name: string) => view('uint32', 1, `prepare-road-${name}`);
  return {
    grid,
    tiles: cores.map((core, index) => ({
      ...core,
      input: {
        id: `probability-${index}`,
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32', cellCounts[index])},
        validity: view('uint32', cellCounts[index]),
        noDataValue: -1,
        scale: 0.5,
        offset: 0.25
      }
    })),
    thresholds: view('float32', 2),
    closingRadius: raster.GPU_ROAD_EXTRACTION_MAXIMUM_CLOSING_RADIUS,
    maximumIterations: raster.GPU_ROAD_TILE_PREPARATION_MAXIMUM_ITERATIONS,
    output: {
      tiles: cellCounts.map(length => ({
        hysteresis: view('uint32', length),
        values: view('uint32', length),
        validity: view('uint32', length)
      })),
      status: {
        complete: scalar('complete'),
        validity: scalar('threshold-validity'),
        converged: scalar('converged'),
        iterationCount: scalar('iteration-count'),
        iterationLimitReached: scalar('iteration-limit')
      }
    }
  };
}

add('GPURoadTilePreparation', 'same-grade corner and overlapping grade', context => {
  const props = makeRoadTilePreparationAuditProps(context, {width: 8, height: 8}, [
    {pixelBounds: [0, 0, 4, 4]},
    {pixelBounds: [4, 4, 8, 8]},
    {pixelBounds: [4, 4, 8, 8], grade: 1}
  ]);
  context.graph.add(context.construct(raster.GPURoadTilePreparation, props));
});

add(
  'GPURoadTilePreparation',
  'maximum dense window, closing radius and propagation budget',
  context => {
    const tiles: Pick<raster.GPURoadTilePreparationTile, 'pixelBounds'>[] = Array.from(
      {length: raster.GPU_ROAD_TILE_PREPARATION_MAXIMUM_TILES},
      (_, index) => ({pixelBounds: [8 * index, 0, 8 * (index + 1), 512] as const})
    );
    const props = makeRoadTilePreparationAuditProps(context, {width: 512, height: 512}, tiles);
    const larger = makeRoadTilePreparationAuditProps(context, {width: 512, height: 513}, [
      {pixelBounds: [0, 0, 256, 513]},
      {pixelBounds: [256, 0, 512, 513]}
    ]);
    expect(() => new raster.GPURoadTilePreparation(larger)).toThrow(
      'road-tile-preparation tiles padded window cell count must be an integer in [1, 262144]'
    );
    context.graph.add(context.construct(raster.GPURoadTilePreparation, props));
  }
);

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

for (const kind of ['neighbor-mask', 'watershed-equivalence'] as const) {
  add('GPUTiledSegmentationTopologyCleanup', `four-core junction with ${kind}`, context => {
    const {graph, view} = context;
    const grid = raster.makeGPURasterMetadata({width: 6, height: 6});
    const pixelBounds = [
      [3, 3, 6, 6],
      [0, 0, 3, 3],
      [0, 3, 3, 6],
      [3, 0, 6, 3]
    ] as const;
    const output = (length: number): raster.GPUTiledSegmentationTopologyCleanupOutput => ({
      classes: view('uint32', length),
      instanceIds: view('uint32', length),
      validity: view('uint32', length),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        complete: view('uint32', 1)
      }
    });
    const tiles = pixelBounds.map(bounds => ({
      pixelBounds: bounds,
      cleanup: output(9),
      seamEvidence: {kind, values: view('uint32', 9)}
    }));
    const props: raster.GPUTiledSegmentationTopologyCleanupProps = {
      grid,
      probability: raster.makeGPURasterBand(view('float32', 36), grid, {
        validity: view('uint32', 36),
        noDataValue: 0
      }),
      parameters: view('float32', raster.GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH),
      maximumIterations: 16,
      forbiddenAdjacencies: [{name: 'class 1 and class 2', firstClass: 1, secondClass: 2}],
      tiles,
      output: output(36)
    };
    const mixedMode: raster.GPUTileSeamEvidence['kind'] =
      kind === 'neighbor-mask' ? 'watershed-equivalence' : 'neighbor-mask';
    const mixedTiles = [
      tiles[0],
      {...tiles[1], seamEvidence: {...tiles[1].seamEvidence, kind: mixedMode}},
      ...tiles.slice(2)
    ];
    expect(
      () => new raster.GPUTiledSegmentationTopologyCleanup({...props, tiles: mixedTiles})
    ).toThrow('tiled-segmentation-topology-cleanup tiles[1].seamEvidence must use the same mode');
    const shortOutput = {...props.output, validity: view('uint32', 35)};
    expect(
      () => new raster.GPUTiledSegmentationTopologyCleanup({...props, output: shortOutput})
    ).toThrow('tiled-segmentation-topology-cleanup output.validity must have 36 rows');
    const contributor = new raster.GPUTiledSegmentationTopologyCleanup(props);
    graph.add(contributor);
    expect(getDeclaredNodes(context).length).toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
  });
}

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

function makeOrthorectificationAuditProps(
  {graph, texture, view}: KernelAuditContext,
  orthometric: boolean,
  destinationCellCount = raster.GPU_RASTER_ORTHORECTIFICATION_MAXIMUM_CELL_COUNT,
  parameterLength = raster.GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH
): raster.GPURasterOrthorectificationProps {
  // Conversion uses 8 × 8 groups. Keep the integer DEM within the core dispatch limit.
  const elevationWidth = orthometric ? 524280 : 524287;
  const elevationHeight = 64;
  const elevationCellCount = elevationWidth * elevationHeight;
  const elevationGrid: GPURasterMetadata = {
    width: elevationWidth,
    height: elevationHeight,
    affine: [2 ** -23, 0, -120, 0, -(2 ** -23), 40],
    pixelInterpretation: 'area'
  };
  const destinationGrid = {...elevationGrid, width: destinationCellCount, height: 1};
  const imageWidth = orthometric ? 8192 : elevationWidth;
  const imageHeight = orthometric ? 4095 : elevationHeight;
  const imageCellCount = imageWidth * imageHeight;
  return {
    input: orthometric
      ? {
          id: 'image',
          format: 'float32',
          storage: {
            kind: 'texture',
            view: graph.createTextureView(texture('rgba32float', imageWidth, imageHeight), {
              mipLevelCount: 1
            }),
            channel: 1
          },
          validity: view('uint32', imageCellCount),
          scale: 2,
          offset: 1,
          noDataValue: -9999
        }
      : {
          id: 'image',
          format: 'float32',
          storage: {kind: 'buffer', values: view('float32', imageCellCount)},
          validity: view('uint32', imageCellCount)
        },
    imageWidth,
    imageHeight,
    elevation: raster.makeGPURasterBand<'sint32' | 'float32'>(
      orthometric ? view('sint32', elevationCellCount) : view('float32', elevationCellCount),
      elevationGrid,
      {
        id: 'dem',
        validity: view('uint32', elevationCellCount),
        ...(orthometric ? {scale: 2, offset: 1, noDataValue: -9999} : {})
      }
    ),
    elevationGrid,
    elevationVerticalDatum: orthometric ? 'EPSG:5773' : 'ellipsoidal',
    geoid: orthometric
      ? {
          sourceVerticalDatum: 'EPSG:5773',
          grid: {width: 2, height: 2, origin: [-120, 39], spacing: [2, 2]},
          samples: view('float32x3', 4),
          validity: view('uint32', 4)
        }
      : undefined,
    destinationGrid,
    method: orthometric ? 'cubic' : 'bilinear',
    parameters: view('float32', parameterLength),
    output: {
      values: view('float32', destinationCellCount),
      validity: view('uint32', destinationCellCount)
    }
  };
}

for (const [name, orthometric] of [
  ['maximum destination and canonical ellipsoidal bilinear bands', false],
  ['maximum destination with signed geoid and calibrated cubic bands', true]
] as const) {
  add('GPURasterOrthorectification', name, context => {
    const props = makeOrthorectificationAuditProps(context, orthometric);
    context.graph.add(context.construct(raster.GPURasterOrthorectification, props));
  });
}
add('GPURasterOrthorectification', 'destination cell count above the maximum', context => {
  const props = makeOrthorectificationAuditProps(
    context,
    false,
    raster.GPU_RASTER_ORTHORECTIFICATION_MAXIMUM_CELL_COUNT + 1
  );
  context.graph.add(context.construct(raster.GPURasterOrthorectification, props));
});
add('GPURasterOrthorectification', 'parameter view one word short', context => {
  const props = makeOrthorectificationAuditProps(
    context,
    false,
    undefined,
    raster.GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH - 1
  );
  context.graph.add(context.construct(raster.GPURasterOrthorectification, props));
});

const warpControlPoints = [
  {image: [0, 0], ground: [100, 200]},
  {image: [4, 0], ground: [108, 196]},
  {image: [0, 4], ground: [104, 192]}
] as const;
add(
  'GPURasterGCPWarp',
  'Lanczos-3 signed renormalization with a replayable destination affine',
  context => {
    const destinationWidth = 2 ** 24 + 1;
    context.graph.add(
      new raster.GPURasterGCPWarp({
        sourceGrid: GRID,
        destinationGrid: {...GRID, width: destinationWidth, height: 1},
        controlPoints: warpControlPoints,
        input: band(context, 'sint32'),
        method: 'lanczos-3',
        noDataPolicy: 'renormalize',
        parameters: context.view('float32', raster.GPU_RASTER_GCP_WARP_PARAMETER_LENGTH),
        output: {
          values: context.view('float32', destinationWidth),
          validity: context.view('uint32', destinationWidth)
        }
      })
    );
  }
);
add('GPURasterGCPWarp', 'nearest with native integer labels and validity', context => {
  const input = raster.makeGPURasterBand(context.view('sint32', CELL_COUNT), GRID, {
    id: 'source',
    validity: context.view('uint32', CELL_COUNT),
    noDataValue: -9999
  });
  context.graph.add(
    new raster.GPURasterGCPWarp({
      sourceGrid: GRID,
      destinationGrid: GRID,
      controlPoints: warpControlPoints,
      input,
      method: 'nearest',
      parameters: context.view('float32', raster.GPU_RASTER_GCP_WARP_PARAMETER_LENGTH),
      output: {...rasterOutput(context), labels: context.view('sint32', CELL_COUNT)}
    })
  );
});
for (const [name, controlPoints] of [
  [
    'image controls lose design rank',
    warpControlPoints.map(({ground}, index) => ({image: [index, 2 * index] as const, ground}))
  ],
  [
    'ground controls lose transform rank',
    warpControlPoints.map(({image}, index) => ({image, ground: [index, 2 * index] as const}))
  ]
] as const) {
  add('GPURasterGCPWarp', name, context => {
    context.construct(raster.GPURasterGCPWarp, {
      sourceGrid: GRID,
      destinationGrid: GRID,
      controlPoints,
      input: band(context),
      output: rasterOutput(context)
    });
  });
}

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
function getFacilityScenarioEvaluationAuditOutput(
  context: KernelAuditContext,
  decisionCount: number,
  scenarioCount: number
): spatial.GPUFacilityScenarioEvaluationOutput {
  const cellCount = decisionCount * scenarioCount;
  return {
    costs: context.view('float32', cellCount),
    scenarioMinimum: context.view('float32', scenarioCount),
    regrets: context.view('float32', cellCount),
    maximumRegret: context.view('float32', decisionCount),
    conditionalValueAtRisk: context.view('float32', decisionCount),
    expectedCost: context.view('float32', decisionCount),
    selectedDecisions: context.view('uint32', 3),
    selectedDecisionIds: context.view('uint32', 3),
    status: {
      complete: context.view('uint32', 1),
      invalidCount: context.view('uint32', 1),
      inputIncomplete: context.view('uint32', 1)
    }
  };
}

function getFacilityScenarioDemandAuditProps(
  context: KernelAuditContext,
  extraDecisions = 0
): spatial.GPUFacilityScenarioEvaluationProps {
  const scenarioCount = spatial.GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT;
  const facilityCount = spatial.GPU_FACILITY_SCENARIO_MAXIMUM_FACILITY_COUNT;
  const selectCount = spatial.GPU_FACILITY_SCENARIO_MAXIMUM_SELECT_COUNT;
  const demandCount = spatial.GPU_FACILITY_SCENARIO_MAXIMUM_DEMAND_COUNT;
  const decisionCount =
    spatial.GPU_FACILITY_SCENARIO_MAXIMUM_TERM_COUNT / (scenarioCount * demandCount) +
    extraDecisions;
  return {
    decisionCount,
    scenarioCount,
    candidateIds: context.view('uint32', decisionCount),
    candidatesComplete: context.view('uint32', 1),
    parameters: context.view('float32', 1),
    scenario: {
      kind: 'demand',
      facilityCount,
      selectCount,
      demandCount,
      selectedFacilities: context.view('uint32', decisionCount * selectCount),
      travelCosts: context.view('float32', facilityCount * demandCount),
      demand: context.view('float32', scenarioCount * demandCount),
      costsComplete: context.view('uint32', 1),
      demandComplete: context.view('uint32', 1)
    },
    output: getFacilityScenarioEvaluationAuditOutput(context, decisionCount, scenarioCount)
  };
}

add('GPUFacilityScenarioEvaluation', 'maximum demand terms with all certificates', context => {
  context.graph.add(
    new spatial.GPUFacilityScenarioEvaluation(getFacilityScenarioDemandAuditProps(context))
  );
});
for (const allowInfeasibleCosts of [false, true]) {
  add(
    'GPUFacilityScenarioEvaluation',
    `maximum supplied costs with allowInfeasibleCosts ${allowInfeasibleCosts}`,
    context => {
      const decisionCount = spatial.GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_DECISION_COUNT;
      const scenarioCount = spatial.GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT;
      context.graph.add(
        new spatial.GPUFacilityScenarioEvaluation({
          decisionCount,
          scenarioCount,
          candidateIds: context.view('uint32', decisionCount),
          candidatesComplete: context.view('uint32', 1),
          parameters: context.view('float32', 1),
          scenario: {
            kind: 'costs',
            costs: context.view('float32', decisionCount * scenarioCount),
            allowInfeasibleCosts,
            costsComplete: context.view('uint32', 1),
            demandComplete: context.view('uint32', 1)
          },
          output: getFacilityScenarioEvaluationAuditOutput(context, decisionCount, scenarioCount)
        })
      );
    }
  );
}
add('GPUFacilityScenarioEvaluation', 'demand terms above the maximum', context => {
  context.construct(
    spatial.GPUFacilityScenarioEvaluation,
    getFacilityScenarioDemandAuditProps(context, 1)
  );
});
add('GPUFacilityScenarioEvaluation', 'input completeness status above one row', context => {
  const props = getFacilityScenarioDemandAuditProps(context);
  context.construct(spatial.GPUFacilityScenarioEvaluation, {
    ...props,
    output: {
      ...props.output,
      status: {...props.output.status, inputIncomplete: context.view('uint32', 2)}
    }
  });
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

add(
  'GPUWaveRefraction',
  'odd grid, validity, sixteen direction bins, every optional output and the step limit',
  context => {
    const width = 513;
    const height = 257;
    const cellCount = width * height;
    context.graph.add(
      new raster.GPUWaveRefraction({
        grid: {width, height, affine: [25, 0, 0, 0, -25, 6425], pixelInterpretation: 'area'},
        elevation: {
          id: 'wave-refraction-elevation',
          format: 'float32',
          storage: {kind: 'buffer', values: context.view('float32', cellCount)},
          validity: context.view('uint32', cellCount)
        },
        parameters: context.view('float32', raster.GPU_WAVE_REFRACTION_PARAMETER_LENGTH),
        raysPerCell: raster.GPU_WAVE_REFRACTION_MAXIMUM_RAYS_PER_CELL,
        directionBinCount: raster.GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS,
        maximumSteps: raster.GPU_WAVE_REFRACTION_MAXIMUM_STEPS,
        output: {
          energyRatio: context.view('float32', cellCount),
          direction: context.view('float32x2', cellCount),
          rayDensity: context.view('float32', cellCount),
          boundaryShare: context.view('float32', cellCount),
          arrivalTime: context.view('float32', cellCount),
          validity: context.view('uint32', cellCount),
          status: {
            converged: context.view('uint32', 1),
            iterationLimitReached: context.view('uint32', 1)
          }
        }
      })
    );
  }
);

add('GPUWaveBreaking', 'four components with directions, validity and every output', context => {
  const width = 513;
  const height = 257;
  const cellCount = width * height;
  context.graph.add(
    new raster.GPUWaveBreaking({
      grid: {width, height, affine: [25, 0, 0, 0, -25, 6425], pixelInterpretation: 'area'},
      elevation: {
        id: 'wave-breaking-elevation',
        format: 'float32',
        storage: {kind: 'buffer', values: context.view('float32', cellCount)},
        validity: context.view('uint32', cellCount)
      },
      components: Array.from({length: raster.GPU_WAVE_BREAKING_MAXIMUM_COMPONENTS}, () => ({
        energyRatio: context.view('float32', cellCount),
        direction: context.view('float32x2', cellCount)
      })),
      parameters: context.view('float32', raster.GPU_WAVE_BREAKING_PARAMETER_LENGTH),
      output: {
        significantHeight: context.view('float32', cellCount),
        breakingFraction: context.view('float32', cellCount),
        unbrokenHeight: context.view('float32', cellCount),
        direction: context.view('float32x2', cellCount),
        validity: context.view('uint32', cellCount)
      }
    })
  );
});

add(
  'GPUWaveKinematicBathymetry',
  'largest window, most candidates, validity and every output',
  context => {
    const width = 401;
    const height = 233;
    const grid = {
      width,
      height,
      affine: [10, 0, 0, 0, -10, 2330] as [number, number, number, number, number, number],
      pixelInterpretation: 'area' as const
    };
    const windows = raster.getWaveKinematicBathymetryWindowGrid(grid, 96, 7);
    const windowCount = windows.width * windows.height;
    context.graph.add(
      new raster.GPUWaveKinematicBathymetry({
        grid,
        first: context.view('float32', width * height),
        firstValidity: context.view('uint32', width * height),
        second: context.view('float32', width * height),
        secondValidity: context.view('uint32', width * height),
        windowSize: 96,
        windowStride: 7,
        directionCount: raster.GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_DIRECTIONS,
        wavelengthCount: raster.GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_WAVELENGTHS,
        parameters: context.view('float32', raster.GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH),
        output: {
          depth: context.view('float32', windowCount),
          wavelength: context.view('float32', windowCount),
          celerity: context.view('float32', windowCount),
          direction: context.view('float32x2', windowCount),
          quality: context.view('float32', windowCount),
          validity: context.view('uint32', windowCount)
        }
      })
    );
  }
);

add('GPUSurfZoneMetrics', 'odd grid, validity, direction and every output', context => {
  const width = 513;
  const height = 257;
  const cellCount = width * height;
  context.graph.add(
    new raster.GPUSurfZoneMetrics({
      grid: {width, height, affine: [25, 0, 0, 0, -25, 6425], pixelInterpretation: 'area'},
      elevation: {
        id: 'surf-zone-elevation',
        format: 'float32',
        storage: {kind: 'buffer', values: context.view('float32', cellCount)},
        validity: context.view('uint32', cellCount)
      },
      unbrokenHeight: context.view('float32', cellCount),
      direction: context.view('float32x2', cellCount),
      parameters: context.view('float32', raster.GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH),
      output: {
        saturation: context.view('float32', cellCount),
        iribarren: context.view('float32', cellCount),
        peelAngle: context.view('float32', cellCount),
        validity: context.view('uint32', cellCount)
      }
    })
  );
});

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

add('GPURasterFireSpread', 'maximum compacted frontier with every optional port', context => {
  const width = 1024;
  const height = 1024;
  const cellCount = width * height;
  const {graph, view} = context;
  const grid = raster.makeGPURasterMetadata({width, height});
  graph.add(
    new raster.GPURasterFireSpread({
      grid,
      headRate: {
        id: 'head-rate',
        format: 'sint32',
        storage: {kind: 'buffer', values: view('sint32', cellCount)},
        validity: view('uint32', cellCount),
        noDataValue: -9999,
        scale: 0.01,
        offset: 0.1
      },
      ignitionMask: view('uint32', cellCount),
      barrierMask: view('uint32', cellCount),
      lengthToBreadth: view('float32', cellCount),
      headDirectionRadians: view('float32', cellCount),
      parameters: view('float32', raster.GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH),
      stencil: 16,
      maximumIterations: 2,
      dispatchMode: 'active-set',
      frontierCapacity: cellCount,
      output: {
        arrivalTime: view('float32', cellCount),
        spreadDirection: view('float32x2', cellCount),
        status: {
          iterationCount: view('uint32', 1),
          converged: view('uint32', 1),
          iterationLimitReached: view('uint32', 1),
          approximation: view('uint32', 1),
          candidateOverflow: view('uint32', 1)
        }
      }
    })
  );
});

add('GPURasterFireSpreadEnsemble', 'Parallel Worlds declaration and binary fold', context => {
  const {device, graph, construct} = context;
  const example = createParallelWorldsExample(device, {
    grid: raster.makeGPURasterMetadata({width: 5, height: 1}),
    headRate: Float32Array.of(1, 1, 1, 1, 1),
    barrierMask: Uint32Array.of(0, 0, 1, 0, 0),
    arrivalDeadline: 1,
    frontierCapacity: 1,
    worlds: [
      {ignitionMask: Uint32Array.of(1, 0, 0, 0, 0), settings: {}},
      {ignitionMask: Uint32Array.of(1, 0, 0, 0, 1), settings: {lengthToBreadth: 2}},
      {ignitionMask: Uint32Array.of(0, 0, 0, 0, 1), settings: {lengthToBreadth: 2}}
    ]
  });
  const ensemble = construct(raster.GPURasterFireSpreadEnsemble, example.props);
  for (const node of ensemble.getCommandNodes(graph)) {
    // The nested executable compiles on the original null device, outside the shader recorder.
    // Keep its resource declaration. The separate active-set case audits the fire kernels.
    graph.add(
      node.type === 'copy' && node.id === 'parallel-worlds-forward'
        ? {...node, compile: () => ({encode: () => undefined})}
        : node
    );
  }
});

add('GPURasterFireFuel', 'core storage limit with both validity bands and mask', context => {
  const width = 4096;
  const cellCount = context.maximumRows(16);
  const height = cellCount / width;
  const fuelBand = (id: string): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: context.view('float32', cellCount)},
    validity: context.view('uint32', cellCount)
  });
  context.graph.add(
    new raster.GPURasterFireFuel({
      grid: {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
      fuelLoad: fuelBand('fuel-load'),
      fuelMoisture: fuelBand('fuel-moisture'),
      windVelocity: context.view('float32x2', cellCount),
      slopeGradient: context.view('float32x2', cellCount),
      mask: context.view('uint32', cellCount),
      parameters: context.view('float32', raster.GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH),
      output: {
        headRate: context.view('float32', cellCount),
        lengthToBreadth: context.view('float32', cellCount),
        headDirectionRadians: context.view('float32', cellCount),
        validity: context.view('uint32', cellCount),
        status: {approximation: context.view('uint32', 1)}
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

add(
  'GPUAcousticWaveField',
  'maximum layered volume with rigid walls, sources and receivers',
  ({graph, view}) => {
    const width = 256;
    const height = 256;
    const cellCount = raster.GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_CELL_COUNT;
    const volume = {depth: cellCount / (width * height), layerSpacing: 1};
    const grid = raster.makeGPURasterMetadata({width, height, cellSize: 1});
    const locations = [{column: 1, row: 1, layer: volume.depth - 1}];
    const persistent = <Format extends 'float32' | 'float32x3' | 'uint32'>(
      id: string,
      format: Format,
      length: number
    ) =>
      graph.createDataView(
        graph.importBuffer({
          id,
          byteLength: length * (format === 'float32x3' ? 12 : 4),
          usage: Buffer.STORAGE
        }),
        {format, length}
      );
    graph.add(
      new raster.GPUAcousticWaveField({
        grid,
        volume,
        timeStep: 0.25,
        minimumSoundSpeed: 1,
        maximumSoundSpeed: 1,
        maximumFrequency: 1 / 32,
        stepCount: 1,
        soundSpeed: {
          id: 'speed',
          format: 'float32',
          storage: {kind: 'buffer', values: view('float32', cellCount)},
          validity: view('uint32', cellCount)
        },
        rigidWall: view('uint32', cellCount),
        parameters: view('float32', raster.GPU_ACOUSTIC_WAVE_VOLUME_PARAMETER_LENGTH),
        state: {
          particleVelocity: persistent('volume-velocity', 'float32x3', cellCount),
          elapsedStepCount: persistent('volume-elapsed', 'uint32', 1)
        },
        sources: {locations, sampleCount: 1, samples: view('float32', 1)},
        output: {
          pressure: persistent('volume-pressure', 'float32', cellCount),
          peakPressure: view('float32', cellCount),
          validity: view('uint32', cellCount),
          receivers: {locations, samples: view('float32', 1)},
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
  }
);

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

add('GPUStreetParcelExtraction', 'noded streets with all optional source diagnostics', context => {
  const networkViews = getParcelNetwork((name, format, length) =>
    context.view(format, length, `source-${name}`)
  );
  const output = getParcelOutputs((name, format, length) =>
    context.view(format, length, `destination-${name}`)
  );
  context.graph.add(new network.GPUStreetParcelExtraction({network: networkViews, output}));
});

add('GPUSyntheticRoadScene', '256 × 256 lattice with 128 traversals per track', context => {
  const props = getRoadSceneFixture(
    (name, format, length) => context.view(format, length, name),
    256,
    256,
    128
  );
  const trackCount = props.trackIds.length;
  context.graph.add(
    new network.GPUSyntheticRoadScene({
      ...props,
      output: {
        ...props.output,
        demand: {
          originNodes: context.view('uint32', 256 * 256, 'assignment-origin-nodes'),
          origins: context.view('uint32', trackCount, 'assignment-origins'),
          destinations: context.view('uint32', trackCount, 'assignment-destinations'),
          flows: context.view('float32', trackCount, 'assignment-flows')
        }
      }
    })
  );
});

for (const closedLines of [false, true]) {
  add(
    'GPUTerrainEdgeCosts',
    closedLines ? 'closed rings with all ports' : 'open edges with all ports',
    context => {
      const partCount = 2;
      const cellCount = TERRAIN_EDGE_COST_GRID.width * TERRAIN_EDGE_COST_GRID.height;
      const output = declareTerrainEdgeCostsOutputs(
        (name, format, length) => context.view(format, length, `profile-${name}`),
        partCount,
        32
      );
      context.graph.add(
        new network.GPUTerrainEdgeCosts({
          positions: context.view('float32x2', 8, 'source-positions'),
          lineOffsets: context.view('uint32', partCount + 1, 'source-offsets'),
          sourceFeatureRows: context.view('uint32', partCount, 'source-feature-rows'),
          edgeParts: context.view('uint32x2', 4, 'csr-part-direction'),
          grid: TERRAIN_EDGE_COST_GRID,
          elevation: {
            id: 'height',
            format: 'float32',
            storage: {kind: 'buffer', values: context.view('float32', cellCount, 'height')},
            validity: context.view('uint32', cellCount, 'height-validity'),
            scale: 0.125,
            offset: -0.25
          },
          closedLines,
          segmentizeParameters: context.view(
            'float32',
            spatial.GPU_LINE_SEGMENTIZE_PARAMETER_LENGTH,
            'profile-segmentize'
          ),
          samplingParameters: context.view(
            'float32',
            raster.GPU_RASTER_SAMPLING_PARAMETER_LENGTH,
            'profile-sampling'
          ),
          output: {...output, weights: context.view('float32', 4, 'csr-weights')}
        })
      );
    }
  );
}

for (const [name, parents, rings, vertices, children, childVertices] of [
  ['fixed parcel fixture with all outputs', 6, 10, 40, 6, 32],
  ['maximum stored parents, rings and positions', 8192, 8192, 8192, 16384, 40960]
] as const) {
  add('GPUStreetParcelSubdivision', name, context => {
    const blocks = getParcelOutputs(
      (name, format, length) => context.view(format, length, `block-${name}`),
      {parcels: parents, rings, vertices}
    );
    const output = getSubdivisionOutputs(
      (name, format, length) => context.view(format, length, name),
      {parents, children, vertices: childVertices}
    );
    context.graph.add(
      new network.GPUStreetParcelSubdivision({
        blocks,
        parameters: context.view('float32x4', 1, 'cut-line'),
        output
      })
    );
  });
}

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
for (const [name, observationCount, objectCount, epochCount] of [
  ['maximum source history, selected slots and epochs', 262144, 16384, 64],
  ['empty selection with a source history', 1, 0, 1],
  ['selected IDs with no source history', 0, 1, 1]
] as const) {
  add('GPUObjectLineageChange', name, ({graph, view}) => {
    const rowCount = objectCount * epochCount;
    graph.add(
      new spatial.GPUObjectLineageChange({
        epochCount,
        lineage: {
          history: {
            objectIds: view('uint32', observationCount),
            observationRows: view('uint32', observationCount),
            epochs: view('uint32', observationCount)
          },
          status: {complete: view('uint32', 1)}
        },
        objectIds: view('uint32', objectCount),
        priors: view('float32x3', objectCount),
        missedLikelihoods: view('float32x3', objectCount),
        mask: view('uint32', rowCount),
        semanticLabels: view('uint32', observationCount),
        semanticLikelihoods: view('float32x3', observationCount),
        appearanceEvidence: view('float32x3', observationCount),
        output: {
          observationRows: view('uint32', rowCount),
          observationStates: view('uint32', rowCount),
          semanticLabels: view('uint32', rowCount),
          appearanceEvidence: view('float32x3', rowCount),
          posterior: view('float32x4', rowCount),
          validity: view('uint32', rowCount),
          status: {
            invalidCount: view('uint32', 1),
            complete: view('uint32', 1),
            inputIncomplete: view('uint32', 1),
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

add(
  'GPUPoissonDiskSampleElimination',
  '128 candidates, 127 removal rounds and maximum padded output capacity',
  ({graph, view}) => {
    const candidateCount = spatial.POISSON_DISK_SAMPLE_ELIMINATION_MAXIMUM_CANDIDATE_COUNT;
    const capacity = spatial.POISSON_MAXIMUM_CELL_COUNT;
    const byteOffset = 256;
    function paddedView<Format extends 'float32x2' | 'uint32'>(format: Format, length: number) {
      const paddingRows = byteOffset / (format === 'float32x2' ? 8 : 4);
      const backing = view(format, length + 2 * paddingRows);
      return graph.createDataView(backing.buffer, {format, length, byteOffset});
    }
    graph.add(
      new spatial.GPUPoissonDiskSampleElimination({
        candidatePositions: paddedView('float32x2', candidateCount),
        domainArea: 1,
        sampleCount: 1,
        maximumIterations: candidateCount - 1,
        parameters: paddedView('uint32', spatial.POISSON_DISK_SAMPLE_ELIMINATION_PARAMETER_LENGTH),
        output: {
          ids: paddedView('uint32', capacity),
          positions: paddedView('float32x2', capacity),
          status: {
            count: paddedView('uint32', 1),
            requiredCount: paddedView('uint32', 1),
            overflow: paddedView('uint32', 1),
            complete: paddedView('uint32', 1),
            unresolvedCount: paddedView('uint32', 1),
            iterationCount: paddedView('uint32', 1),
            converged: paddedView('uint32', 1),
            iterationLimitReached: paddedView('uint32', 1),
            approximation: paddedView('uint32', 1)
          }
        }
      })
    );
  }
);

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
function auditTinyCLIPEncoder(
  context: KernelAuditContext,
  kind: 'text' | 'image',
  extraPositions = 0
) {
  const {device, view, graph} = context;
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const width = 256;
  const hiddenWidth = 1024;
  const embeddingWidth = 512;
  const contextLength = raster.TINYCLIP_LIMITS.maximumContextLength + extraPositions;
  const vocabularySize = raster.TINYCLIP_LIMITS.maximumVocabularySize;
  const imageSize = 224;
  const patchSize = 16;
  const float = (count: number) => view('float32', count);
  const norm = () => ({scale: float(width), shift: float(width)});
  const linear = (input: number, output: number) => ({
    weights: float(input * output),
    bias: float(output)
  });
  const tower: raster.TinyCLIPTextTower | raster.TinyCLIPImageTower =
    kind === 'text'
      ? {
          kind,
          contextLength,
          vocabularySize,
          startTokenId: vocabularySize - 2,
          endTokenId: vocabularySize - 1,
          tokenIds: view('uint32', contextLength),
          endTokenPosition: view('uint32', 1),
          tokenEmbedding: float(vocabularySize * width)
        }
      : {
          kind,
          imageSize,
          patchSize,
          image: float(3 * imageSize ** 2),
          patchEmbedding: float(width * 3 * patchSize ** 2),
          classEmbedding: float(width),
          inputNorm: norm()
        };
  const rowCount = kind === 'text' ? contextLength : (imageSize / patchSize) ** 2 + 1;
  const blocks = Array.from({length: kind === 'text' ? 3 : 10}, () => ({
    attentionNorm: norm(),
    query: linear(width, width),
    key: linear(width, width),
    value: linear(width, width),
    attentionOutput: linear(width, width),
    feedForwardNorm: norm(),
    feedForwardExpansion: linear(width, hiddenWidth),
    feedForwardOutput: linear(hiddenWidth, width)
  }));
  graph.add(
    context.construct(raster.GPUTinyCLIPEncoder, {
      tower,
      modelWidth: width,
      headCount: 4,
      hiddenWidth,
      embeddingWidth,
      blocks,
      parameters: float(1),
      positionEmbedding: float(rowCount * width),
      outputNorm: norm(),
      projection: float(width * embeddingWidth),
      output: {
        pooledEmbedding: float(embeddingWidth),
        embedding: float(embeddingWidth),
        status: {complete: view('uint32', 1)}
      }
    })
  );
}

add('GPUTinyCLIPEncoder', 'ViT-8M/16 Text-3M text tower with 77 positions', context =>
  auditTinyCLIPEncoder(context, 'text')
);
add('GPUTinyCLIPEncoder', 'ViT-8M/16 image tower with 196 patches plus class token', context =>
  auditTinyCLIPEncoder(context, 'image')
);
add('GPUTinyCLIPEncoder', 'text context above the maximum', context =>
  auditTinyCLIPEncoder(context, 'text', 1)
);

function auditTinyCLIPSelection(
  context: KernelAuditContext,
  capacity: number,
  pixelBoxCount: number
) {
  const {view, graph} = context;
  const embeddingWidth = raster.TINYCLIP_LIMITS.maximumEmbeddingWidth;
  const scalar = () => view('uint32', 1);
  graph.add(
    context.construct(raster.GPUTinyCLIPDetectionSelection, {
      embeddingWidth,
      text: {embedding: view('float32', embeddingWidth), status: {complete: scalar()}},
      imageEmbeddings: view('float32', embeddingWidth * capacity),
      imageComplete: view('uint32', capacity),
      detections: {
        boxes: view('float32x4', capacity),
        pixelBoxes: view('float32x4', pixelBoxCount),
        queryIds: view('uint32', capacity),
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          candidateOverflow: scalar(),
          complete: scalar(),
          invalidCount: scalar()
        }
      },
      objectIds: view('uint32', capacity),
      parameters: view('float32', 1),
      output: {
        scores: view('float32', capacity),
        boxes: view('float32x4', capacity),
        objectRows: view('uint32', capacity),
        objectIds: view('uint32', capacity),
        status: {count: scalar(), requiredCount: scalar(), overflow: scalar(), complete: scalar()}
      }
    })
  );
}

const tinyclipSelectionCapacity = raster.MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT;
add(
  'GPUTinyCLIPDetectionSelection',
  'eight boxes with pixel boxes and all detector status views',
  context => auditTinyCLIPSelection(context, tinyclipSelectionCapacity, tinyclipSelectionCapacity)
);
add('GPUTinyCLIPDetectionSelection', 'detector capacity above the maximum', context =>
  auditTinyCLIPSelection(context, tinyclipSelectionCapacity + 1, tinyclipSelectionCapacity + 1)
);
add('GPUTinyCLIPDetectionSelection', 'pixel box view shorter than the declared shape', context =>
  auditTinyCLIPSelection(context, tinyclipSelectionCapacity, tinyclipSelectionCapacity - 1)
);

export const EXPANSION_CASES: readonly KernelAuditCase[] = [...cases, ...EXPANSION_RECIPE_CASES];
