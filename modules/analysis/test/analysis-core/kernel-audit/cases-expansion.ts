// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as raster from '@luma-contributors/analysis/raster-analysis';
import {Buffer} from '@luma.gl/core';
import type {GPUCommandNode} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect} from 'vitest';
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
  for (const method of ['nearest', 'bilinear'] as const)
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

export const EXPANSION_CASES: readonly KernelAuditCase[] = [...cases, ...EXPANSION_RECIPE_CASES];
