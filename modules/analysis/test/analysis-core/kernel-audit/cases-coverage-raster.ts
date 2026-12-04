// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterConservativeRemapping,
  GPURasterCurvilinearConservativeRemapping,
  GPURasterTexture,
  GPURasterTemporal,
  GPURasterRegistration,
  DENSE_DISPLACEMENT_PARAMETER_COUNT,
  GPURasterDenseDisplacement,
  type GPURasterDenseDisplacementProps,
  MAXIMUM_DENSE_DISPLACEMENT_ITERATIONS,
  MAXIMUM_DENSE_DISPLACEMENT_PYRAMID_LEVELS,
  MAXIMUM_DENSE_DISPLACEMENT_RADIUS,
  GPURasterSimilarityRegistration,
  type GPURasterSimilarityRegistrationProps,
  MAXIMUM_SIMILARITY_REGISTRATION_DIMENSION,
  MAXIMUM_SIMILARITY_REGISTRATION_PYRAMID_LEVELS,
  MAXIMUM_SIMILARITY_REGISTRATION_TILE_COUNT,
  SIMILARITY_REGISTRATION_PARAMETER_COUNT,
  GPURasterMaskWarp,
  type GPURasterMaskWarpProps,
  MAXIMUM_RASTER_MASK_WARP_AXIS,
  type RasterMaskWarpSampling,
  GPURasterSpectralFilter,
  GPURasterRegionGraph,
  GPURasterSpectralUnmixing,
  GPURasterSpectralClassification,
  MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_BANDS,
  MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CLASSES,
  GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH,
  GPURasterEndmemberDiscovery,
  MAXIMUM_SPECTRAL_DISCOVERY_BAND_COUNT,
  MAXIMUM_SPECTRAL_DISCOVERY_CELL_COUNT,
  MAXIMUM_SPECTRAL_DISCOVERY_ENDMEMBER_COUNT,
  MAXIMUM_SPECTRAL_DISCOVERY_ITERATIONS,
  GPURasterSpectralISRA,
  MAXIMUM_SPECTRAL_ISRA_ITERATIONS,
  GPURasterSpectralNMF,
  MAXIMUM_SPECTRAL_NMF_BAND_COUNT,
  MAXIMUM_SPECTRAL_NMF_CELL_COUNT,
  MAXIMUM_SPECTRAL_NMF_ENDMEMBER_COUNT,
  MAXIMUM_SPECTRAL_NMF_ITERATIONS,
  GPURasterPansharpen,
  GPURasterDarkObjectCorrection,
  GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH,
  makeGPURasterBand,
  type GPURasterPansharpenMethod,
  GPURasterSeasonalBreak,
  makeGPURasterMetadata,
  addRasterRegionGraphTiles
} from '@luma-contributors/analysis/raster-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function makeRasterMaskWarpAuditProps(
  {view}: KernelAuditContext,
  sampling: RasterMaskWarpSampling,
  grid = {width: MAXIMUM_RASTER_MASK_WARP_AXIS, height: 2}
): GPURasterMaskWarpProps {
  const pixelCount = grid.width * grid.height;
  const inputValidity = view('uint32', pixelCount);
  const input =
    sampling === 'nearest'
      ? ({
          id: 'instance-ids',
          format: 'uint32',
          storage: {kind: 'buffer', values: view('uint32', pixelCount)},
          validity: inputValidity,
          noDataValue: 0xffffffff
        } as const)
      : ({
          id: 'probabilities',
          format: 'float32',
          storage: {kind: 'buffer', values: view('float32', pixelCount)},
          validity: inputValidity
        } as const);
  return {
    grid,
    input,
    flow: {u: view('float32', pixelCount), v: view('float32', pixelCount)},
    visibility: view('uint32', pixelCount),
    flowValidity: view('uint32', pixelCount),
    inputComplete: view('uint32', 1),
    flowComplete: view('uint32', 1),
    sampling,
    output: {
      values: view(input.format, pixelCount),
      validity: view('uint32', pixelCount),
      coverage: view('uint32', pixelCount),
      status: {complete: view('uint32', 1), unresolvedCount: view('uint32', 1)}
    }
  };
}

function makeSpectralFitAuditStatus(view: KernelAuditContext['view']) {
  return {
    iterationCount: view('uint32', 1),
    converged: view('uint32', 1),
    iterationLimitReached: view('uint32', 1),
    invalidCount: view('uint32', 1)
  };
}

function makeDenseDisplacementAuditProps({
  view
}: KernelAuditContext): GPURasterDenseDisplacementProps {
  const width = 2048;
  const height = 2048;
  const cellCount = width * height;
  const grid = makeGPURasterMetadata({width, height});
  const band = (id: string) =>
    makeGPURasterBand(view('float32', cellCount), grid, {
      id,
      validity: view('uint32', cellCount)
    });
  return {
    grid,
    reference: band('reference'),
    moving: band('moving'),
    radius: MAXIMUM_DENSE_DISPLACEMENT_RADIUS,
    gaussian: true,
    prefilter: true,
    maximumIterations: MAXIMUM_DENSE_DISPLACEMENT_ITERATIONS,
    maximumPyramidLevels: MAXIMUM_DENSE_DISPLACEMENT_PYRAMID_LEVELS,
    parameters: view('float32', DENSE_DISPLACEMENT_PARAMETER_COUNT),
    output: {
      pixelDisplacement: view('float32x2', cellCount),
      worldDisplacement: view('float32x2', cellCount),
      confidence: view('float32', cellCount),
      validity: view('uint32', cellCount),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}
function makePansharpenAuditProps(
  {view}: Parameters<KernelAuditCase['build']>[0],
  method: GPURasterPansharpenMethod,
  width = 65,
  height = 65,
  boxFilterSize = 17
) {
  const grid = makeGPURasterMetadata({width, height});
  const cellCount = width * height;
  const bandIds = ['red', 'green', 'blue', 'nir'];
  return {
    grid,
    method,
    ...(method === 'hpf' ? {boxFilterSize} : {}),
    panchromatic: makeGPURasterBand(view('uint32', cellCount), grid, {
      id: 'pan',
      validity: view('uint32', cellCount),
      scale: 0.5,
      offset: -16777216
    }),
    multispectral: bandIds.map(id => makeGPURasterBand(view('float32', cellCount), grid, {id})),
    reference: bandIds.map(id => makeGPURasterBand(view('float32', cellCount), grid, {id})),
    parameters: view('float32', GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH),
    output: {
      bands: bandIds.map(() => view('float32', cellCount)),
      validity: view('uint32', cellCount),
      status: {validCount: view('uint32', 1)},
      metrics: {
        rmse: view('float32', bandIds.length),
        uiqi: view('float32', bandIds.length),
        meanUiqi: view('float32', 1),
        meanSpectralAngle: view('float32', 1),
        ergas: view('float32', 1),
        q4: view('float32', 1),
        status: {validCount: view('uint32', 1), spectralAngleValidCount: view('uint32', 1)}
      }
    }
  };
}
function makeSimilarityRegistrationAuditProps(
  {view}: KernelAuditContext,
  {
    width = MAXIMUM_SIMILARITY_REGISTRATION_DIMENSION,
    tileWidth = MAXIMUM_SIMILARITY_REGISTRATION_DIMENSION,
    tileCount = MAXIMUM_SIMILARITY_REGISTRATION_TILE_COUNT,
    maximumPyramidLevels = 1
  } = {}
): GPURasterSimilarityRegistrationProps {
  const height = MAXIMUM_SIMILARITY_REGISTRATION_DIMENSION;
  const cellCount = width * height;
  const band = (id: string) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', cellCount)},
    validity: view('uint32', cellCount)
  });
  return {
    grid: makeGPURasterMetadata({width, height}),
    reference: band('reference'),
    moving: band('moving'),
    parameters: view('float32', SIMILARITY_REGISTRATION_PARAMETER_COUNT),
    ...(maximumPyramidLevels > 1 ? {maximumPyramidLevels} : {}),
    tiles: Array.from({length: tileCount}, (_, index) => ({
      id: `tile-${index}`,
      column: 0,
      row: 0,
      width: tileWidth,
      height
    })),
    output: {
      transform: view('float32x4', 1),
      affine: view('float32', 6),
      confidence: view('float32', 1),
      validity: view('uint32', 1),
      tiles: {
        displacement: view('float32x2', tileCount),
        confidence: view('float32', tileCount),
        overlap: view('uint32', tileCount),
        residualError: view('float32', tileCount),
        validity: view('uint32', tileCount)
      },
      status: {
        approximation: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        ...(maximumPyramidLevels > 1
          ? {
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1)
            }
          : {})
      }
    }
  };
}

/** Every bounded remote-sensing kernel variant at documented model and binding limits. */
export const COVERAGE_RASTER_KERNEL_CASES: KernelAuditCase[] = [
  ...(['low-pass', 'high-pass', 'band-pass', 'gaussian', 'notch'] as const).map(filter => ({
    exportName: 'GPURasterSpectralFilter',
    name: `maximum-periodic-dimensions-${filter}`,
    build: ({graph, view}: Parameters<KernelAuditCase['build']>[0]) => {
      const count = 2048 ** 2;
      graph.add(
        new GPURasterSpectralFilter({
          grid: makeGPURasterMetadata({width: 2048, height: 2048}),
          input: {
            id: 'spectral-input',
            format: 'float32',
            storage: {kind: 'buffer', values: view('float32', count)},
            validity: view('uint32', count)
          },
          filter,
          parameters: view('float32', 8),
          output: {
            values: view('float32', count),
            validity: view('uint32', count),
            status: {invalidCount: view('uint32', 1)}
          }
        })
      );
    }
  })),
  ...(['destination-area', 'covered-area', 'extensive'] as const).flatMap(normalization =>
    (['scratch', 'prepare', 'reuse'] as const).map(weightMode => ({
      exportName: 'GPURasterConservativeRemapping',
      name: `maximum-256-overlap-slots-${normalization}-${weightMode}`,
      build: ({graph, view}: Parameters<KernelAuditCase['build']>[0]) => {
        // 131072 destinations * 256 candidate slots * four bytes = one 128 MiB binding.
        const sourceCount = 8192 * 4096;
        const destinationCount = 512 * 256;
        graph.add(
          new GPURasterConservativeRemapping({
            source: {width: 8192, height: 4096, origin: [1e7, 1e7], spacing: [1, 1]},
            destination: {
              width: 512,
              height: 256,
              origin: [1e7 + 0.5, 1e7 + 0.5],
              spacing: [15, 15]
            },
            values: view('float32', sourceCount),
            mask: view('uint32', sourceCount),
            normalization,
            weightMode: weightMode === 'scratch' ? undefined : weightMode,
            preparedWeights:
              weightMode === 'scratch'
                ? undefined
                : {
                    indices: view('uint32', destinationCount * 256),
                    areas: view('float32', destinationCount * 256)
                  },
            output: {
              values: view('float32', destinationCount),
              coveredArea: view('float32', destinationCount),
              status: view('uint32', destinationCount)
            }
          })
        );
      }
    }))
  ),
  ...(['prepare', 'reuse'] as const).map(
    (weightMode): KernelAuditCase => ({
      exportName: 'GPURasterCurvilinearConservativeRemapping',
      name: `masked-${weightMode}-maximum-candidate-and-visit-budgets-with-offset-views`,
      build: ({graph, view, buffer}) => {
        const sourceCount = 256;
        const destinationCount = 256;
        const maximumCandidates = 256;
        const weightCount = destinationCount * maximumCandidates;
        const corners =
          weightMode === 'prepare'
            ? graph.createDataView(buffer(sourceCount * 4 * 8 + 4, 'corners'), {
                format: 'float32x2',
                length: sourceCount * 4,
                byteOffset: 4
              })
            : undefined;
        graph.add(
          new GPURasterCurvilinearConservativeRemapping({
            source: {width: 16, height: 16, corners},
            destination: {width: 16, height: 16, origin: [0, 0], spacing: [2, 3]},
            parameters: view('float32', 1),
            values: view('float32', sourceCount),
            mask: view('uint32', sourceCount),
            normalization: 'covered-area',
            maximumCandidates,
            maximumNodeVisits: 4096,
            weightMode,
            preparedWeights: {
              indices: view('uint32', weightCount),
              areas: graph.createDataView(buffer(weightCount * 8 + 4, 'areas'), {
                format: 'float32x2',
                length: weightCount,
                byteOffset: 4
              }),
              status: view('uint32x2', destinationCount)
            },
            output: {
              values: view('float32', destinationCount),
              coveredArea: view('float32', destinationCount),
              status: view('uint32', destinationCount)
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPURasterRegionGraph',
    name: 'maximum-source-binding-explicit-core-assembly',
    build: ({graph, view}) => {
      const width = 4096,
        height = 8192;
      addRasterRegionGraphTiles(graph, {
        grid: makeGPURasterMetadata({width, height}),
        regionCount: 256,
        maximumIterations: 256,
        mergeThreshold: 1,
        tiles: [0, 4096].map(row => ({
          grid: makeGPURasterMetadata({width, height: 4096}),
          origin: [0, row] as const,
          labels: view('uint32', width * 4096),
          values: view('float32', width * 4096),
          sourceRegionIds: view('uint32', 256)
        })),
        output: {
          adjacency: view('uint32', 256 * 256),
          weights: view('float32', 256 * 256),
          mapping: view('uint32', 256),
          status: {iterationLimitReached: view('uint32', 1)}
        }
      });
    }
  },
  {
    exportName: 'GPURasterTexture',
    name: 'maximum-levels-radius-offset-and-feature-binding',
    build: ({graph, view, maximumRows}) => {
      const count = maximumRows(7 * 4);
      graph.add(
        new GPURasterTexture({
          grid: makeGPURasterMetadata({width: count, height: 1}),
          values: view('float32', count),
          mask: view('uint32', count),
          levels: 32,
          radius: 8,
          offset: [8, -8],
          range: [-100, 100],
          symmetric: true,
          features: view('float32', count * 7),
          pairCount: view('uint32', count)
        })
      );
    }
  },
  ...(['mean', 'minimum', 'maximum', 'median', 'savitzky-golay'] as const).map(operation => ({
    exportName: 'GPURasterTemporal',
    name: `maximum-slices-${operation}`,
    build: ({graph, view, maximumRows}: Parameters<KernelAuditCase['build']>[0]) => {
      const cellCount = Math.floor(maximumRows(4) / 256);
      const length = cellCount * 256;
      const outputLength = operation === 'savitzky-golay' ? length : cellCount;
      graph.add(
        new GPURasterTemporal({
          cellCount,
          sliceCount: 256,
          values: view('float32', length),
          mask: view('uint32', length),
          operation,
          windowLength: 15,
          polynomialOrder: 3,
          edgeMode: 'interp',
          output: {
            values: view('float32', outputLength),
            validCount: view('uint32', outputLength),
            chosenSlice: view('uint32', outputLength),
            status: view('uint32', outputLength)
          }
        })
      );
    }
  })),
  {
    exportName: 'GPURasterTemporal',
    name: 'maximum-sg-truncated-support',
    build: ({graph, view, maximumRows}) => {
      const cellCount = Math.floor(maximumRows(4) / 256);
      const length = cellCount * 256;
      graph.add(
        new GPURasterTemporal({
          cellCount,
          sliceCount: 256,
          values: view('float32', length),
          mask: view('uint32', length),
          operation: 'savitzky-golay',
          windowLength: 15,
          polynomialOrder: 3,
          edgeMode: 'truncate',
          output: {
            values: view('float32', length),
            validCount: view('uint32', length),
            chosenSlice: view('uint32', length),
            status: view('uint32', length)
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterRegistration',
    name: 'maximum-periodic-dimensions-and-refinement',
    build: ({graph, view}) => {
      graph.add(
        new GPURasterRegistration({
          grid: makeGPURasterMetadata({width: 2048, height: 2048}),
          reference: view('float32', 2048 ** 2),
          moving: view('float32', 2048 ** 2),
          upsampleFactor: 32,
          output: {
            shift: view('float32x2', 1),
            peak: view('float32', 1),
            status: view('uint32', 1),
            secondPeakRatio: view('float32', 1)
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterRegistration',
    name: 'maximum-masked-linear-support-and-refinement',
    build: ({graph, view}) => {
      graph.add(
        new GPURasterRegistration({
          mode: 'masked-linear',
          grid: makeGPURasterMetadata({width: 512, height: 512}),
          reference: view('float32', 512 ** 2),
          moving: view('float32', 512 ** 2),
          referenceMask: view('uint32', 512 ** 2),
          movingMask: view('uint32', 512 ** 2),
          maximumShift: [511, 511],
          minimumOverlapFraction: 1,
          minimumOverlapCount: 512 ** 2,
          upsampleFactor: 32,
          output: {
            shift: view('float32x2', 1),
            peak: view('float32', 1),
            status: view('uint32', 1),
            overlap: view('uint32', 1),
            secondPeakRatio: view('float32', 1)
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterDenseDisplacement',
    name: 'maximum cells, Gaussian window, prefilter, warp budget and replay ports',
    build: context => {
      context.graph.add(new GPURasterDenseDisplacement(makeDenseDisplacementAuditProps(context)));
    }
  },
  ...(
    [
      ['radius above the maximum', {radius: MAXIMUM_DENSE_DISPLACEMENT_RADIUS + 1}],
      [
        'warp budget above the maximum',
        {maximumIterations: MAXIMUM_DENSE_DISPLACEMENT_ITERATIONS + 1}
      ]
    ] as const
  ).map(
    ([name, options]): KernelAuditCase => ({
      exportName: 'GPURasterDenseDisplacement',
      name,
      build: context => {
        const props = makeDenseDisplacementAuditProps(context);
        context.construct(GPURasterDenseDisplacement, {...props, ...options});
      }
    })
  ),
  {
    exportName: 'GPURasterDenseDisplacement',
    name: 'moment scratch above the device binding limit',
    build: context => {
      const {device, graph} = context;
      const props = makeDenseDisplacementAuditProps(context);
      Object.assign(device.limits, {maxStorageBufferBindingSize: 117440508});
      graph.add(new GPURasterDenseDisplacement(props));
    }
  },
  {
    exportName: 'GPURasterSimilarityRegistration',
    name: 'maximum dimensions and tile count with masks and replay parameters',
    build: context => {
      context.graph.add(
        new GPURasterSimilarityRegistration(makeSimilarityRegistrationAuditProps(context))
      );
    }
  },
  ...(
    [
      [
        'maximum Gaussian pyramid depth and tile count',
        {
          width: MAXIMUM_SIMILARITY_REGISTRATION_DIMENSION,
          maximumPyramidLevels: MAXIMUM_SIMILARITY_REGISTRATION_PYRAMID_LEVELS
        }
      ],
      ['widest Gaussian pyramid aspect ratio', {width: 64, maximumPyramidLevels: 2}]
    ] as const
  ).map(
    ([name, {width, maximumPyramidLevels}]): KernelAuditCase => ({
      exportName: 'GPURasterSimilarityRegistration',
      name,
      build: context => {
        const props = makeSimilarityRegistrationAuditProps(context, {
          width,
          tileWidth: width,
          maximumPyramidLevels
        });
        context.graph.add(new GPURasterSimilarityRegistration(props));
      }
    })
  ),
  ...(
    [
      ['grid width above the maximum', {width: 1024}],
      [
        'pyramid depth above the short-side maximum',
        {width: 32, tileWidth: 32, maximumPyramidLevels: 2}
      ],
      ['tile width is not a power of two', {tileWidth: 48}],
      ['tile count above the maximum', {tileCount: 17}]
    ] as const
  ).map(
    ([name, options]): KernelAuditCase => ({
      exportName: 'GPURasterSimilarityRegistration',
      name,
      build: context => {
        const props = makeSimilarityRegistrationAuditProps(context, options);
        context.construct(GPURasterSimilarityRegistration, props);
      }
    })
  ),
  ...(['nearest', 'bilinear'] as const).map(
    (sampling): KernelAuditCase => ({
      exportName: 'GPURasterMaskWarp',
      name: `maximum grid with all optional ports (${sampling})`,
      build: context => {
        context.graph.add(new GPURasterMaskWarp(makeRasterMaskWarpAuditProps(context, sampling)));
      }
    })
  ),
  ...(
    [
      ['grid width above the maximum', {width: MAXIMUM_RASTER_MASK_WARP_AXIS + 1, height: 1}],
      ['grid height above the maximum', {width: 1, height: MAXIMUM_RASTER_MASK_WARP_AXIS + 1}],
      ['grid pixel count above the maximum', {width: MAXIMUM_RASTER_MASK_WARP_AXIS, height: 3}]
    ] as const
  ).map(
    ([name, grid]): KernelAuditCase => ({
      exportName: 'GPURasterMaskWarp',
      name,
      build: context => {
        const props = makeRasterMaskWarpAuditProps(context, 'nearest', {width: 1, height: 1});
        context.construct(GPURasterMaskWarp, {...props, grid});
      }
    })
  ),
  ...(['fixed', 'adaptive'] as const).map(mergeMode => ({
    exportName: 'GPURasterRegionGraph',
    name: `maximum-regions-iterations-and-inputs-${mergeMode}`,
    build: ({graph, view, maximumRows}: Parameters<KernelAuditCase['build']>[0]) => {
      const count = maximumRows(4);
      graph.add(
        new GPURasterRegionGraph({
          grid: makeGPURasterMetadata({width: count, height: 1}),
          labels: view('uint32', count),
          values: view('float32', count),
          regionCount: 256,
          mergeMode,
          mergeThreshold: 2,
          maximumIterations: 256,
          output: {
            adjacency: view('uint32', 256 ** 2),
            weights: view('float32', 256 ** 2),
            mapping: view('uint32', 256),
            status: {iterationLimitReached: view('uint32', 1)}
          }
        })
      );
    }
  })),
  ...(['unconstrained', 'nonnegative', 'simplex'] as const).map(constraint => ({
    exportName: 'GPURasterSpectralUnmixing',
    name: `maximum-bands-members-iterations-${constraint}`,
    build: ({graph, view, maximumRows}: Parameters<KernelAuditCase['build']>[0]) => {
      const bandCount = constraint === 'unconstrained' ? 219 : 195;
      const cellCount = Math.floor(maximumRows(4) / bandCount);
      graph.add(
        new GPURasterSpectralUnmixing({
          cellCount,
          bandCount,
          endmemberCount: 8,
          values: view('float32', cellCount * bandCount),
          mask: view('uint32', cellCount * bandCount),
          endmembers: view('float32', bandCount * 8),
          constraint,
          maximumIterations: 4096,
          output: {
            abundances: view('float32', cellCount * 8),
            residual: view('float32', cellCount),
            status: view('uint32', cellCount),
            iterationCounts: view('uint32', cellCount)
          }
        })
      );
    }
  })),
  ...(['minimum-distance', 'spectral-angle'] as const).map(method => ({
    exportName: 'GPURasterSpectralClassification',
    name: `maximum-bands-and-classes-${method}`,
    build: ({graph, view}: KernelAuditContext) => {
      const grid = makeGPURasterMetadata({width: 8, height: 4});
      const cellCount = grid.width * grid.height;
      const bandCount = MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_BANDS;
      const classCount = MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CLASSES;
      const bands = Array.from({length: bandCount}, (_, bandIndex) =>
        makeGPURasterBand(view('float32', cellCount), grid, {
          id: `audit-band-${bandIndex}`,
          validity: view('uint32', cellCount),
          scale: 0.5,
          offset: -1
        })
      );
      graph.add(
        new GPURasterSpectralClassification({
          grid,
          bands,
          zones: view('uint32', cellCount),
          classCount,
          method,
          output: {
            labels: view('uint32', cellCount),
            distance: view('float32', cellCount),
            validity: view('uint32', cellCount),
            mean: view('float32', classCount * bandCount),
            classCounts: view('uint32', classCount),
            status: {
              invalidCount: view('uint32', 1),
              unresolvedCount: view('uint32', 1)
            }
          }
        })
      );
    }
  })),
  ...[false, true].map(
    (reject): KernelAuditCase => ({
      exportName: 'GPURasterEndmemberDiscovery',
      name: reject
        ? 'iteration budget above the maximum'
        : 'maximum spectral shape and iteration budget',
      build: context => {
        const {graph, view} = context;
        const bandCount = MAXIMUM_SPECTRAL_DISCOVERY_BAND_COUNT;
        const endmemberCount = MAXIMUM_SPECTRAL_DISCOVERY_ENDMEMBER_COUNT;
        const cellCount = MAXIMUM_SPECTRAL_DISCOVERY_CELL_COUNT;
        const endmemberDiscovery = {
          cellCount,
          bandCount,
          endmemberCount,
          maximumIterations: MAXIMUM_SPECTRAL_DISCOVERY_ITERATIONS + Number(reject),
          values: view('float32', cellCount * bandCount),
          mask: view('uint32', cellCount * bandCount),
          parameters: view('uint32', GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH),
          output: {
            endmembers: view('float32', bandCount * endmemberCount),
            sourceCellRows: view('uint32', endmemberCount),
            validity: view('uint32', 1),
            status: {...makeSpectralFitAuditStatus(view), approximation: view('uint32', 1)}
          }
        };
        if (reject) context.construct(GPURasterEndmemberDiscovery, endmemberDiscovery);
        else graph.add(new GPURasterEndmemberDiscovery(endmemberDiscovery));
      }
    })
  ),
  ...[false, true].map(
    (reject): KernelAuditCase => ({
      exportName: 'GPURasterSpectralISRA',
      name: reject
        ? 'iteration budget above the maximum'
        : 'maximum spectral shape and iteration budget',
      build: context => {
        const {graph, view, maximumRows} = context;
        const bandCount = 256;
        const endmemberCount = 8;
        const cellCount = Math.floor(maximumRows(4) / bandCount);
        const spectralISRA = {
          cellCount,
          bandCount,
          endmemberCount,
          maximumIterations: MAXIMUM_SPECTRAL_ISRA_ITERATIONS + Number(reject),
          values: view('float32', cellCount * bandCount),
          mask: view('uint32', cellCount * bandCount),
          parameters: view('uint32', GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH),
          endmembers: view('float32', bandCount * endmemberCount),
          output: {
            abundances: view('float32', cellCount * endmemberCount),
            residual: view('float32', cellCount),
            validity: view('uint32', cellCount),
            iterationCount: view('uint32', cellCount),
            converged: view('uint32', cellCount),
            iterationLimitReached: view('uint32', cellCount)
          }
        };
        if (reject) context.construct(GPURasterSpectralISRA, spectralISRA);
        else graph.add(new GPURasterSpectralISRA(spectralISRA));
      }
    })
  ),
  ...[false, true].map(
    (reject): KernelAuditCase => ({
      exportName: 'GPURasterSpectralNMF',
      name: reject
        ? 'iteration budget above the maximum'
        : 'maximum spectral shape and iteration budget',
      build: context => {
        const {graph, view} = context;
        const bandCount = MAXIMUM_SPECTRAL_NMF_BAND_COUNT;
        const endmemberCount = MAXIMUM_SPECTRAL_NMF_ENDMEMBER_COUNT;
        const cellCount = MAXIMUM_SPECTRAL_NMF_CELL_COUNT;
        const spectralNMF = {
          cellCount,
          bandCount,
          endmemberCount,
          maximumIterations: MAXIMUM_SPECTRAL_NMF_ITERATIONS + Number(reject),
          values: view('float32', cellCount * bandCount),
          mask: view('uint32', cellCount * bandCount),
          parameters: view('uint32', GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH),
          output: {
            abundances: view('float32', cellCount * endmemberCount),
            endmembers: view('float32', bandCount * endmemberCount),
            residual: view('float32', 1),
            validity: view('uint32', cellCount),
            status: makeSpectralFitAuditStatus(view)
          }
        };
        if (reject) context.construct(GPURasterSpectralNMF, spectralNMF);
        else graph.add(new GPURasterSpectralNMF(spectralNMF));
      }
    })
  ),
  ...(['brovey', 'fast-ihs', 'gram-schmidt', 'hpf'] as const).map(
    (method): KernelAuditCase => ({
      exportName: 'GPURasterPansharpen',
      name: `four bands with calibrated PAN and all metrics (${method})`,
      build: context => {
        context.graph.add(new GPURasterPansharpen(makePansharpenAuditProps(context, method)));
      }
    })
  ),
  {
    exportName: 'GPURasterPansharpen',
    name: 'grid cell count above the maximum',
    build: context => {
      const props = makePansharpenAuditProps(context, 'brovey', 4097, 4096);
      context.construct(GPURasterPansharpen, props);
    }
  },
  {
    exportName: 'GPURasterPansharpen',
    name: 'HPF box side above the maximum',
    build: context => {
      const props = makePansharpenAuditProps(context, 'hpf', 65, 65, 19);
      context.construct(GPURasterPansharpen, props);
    }
  },
  {
    exportName: 'GPURasterDarkObjectCorrection',
    name: 'multiple statistics reduction groups with input validity and approximation status',
    build: ({graph, view}) => {
      const grid = makeGPURasterMetadata({width: 129, height: 3});
      const cellCount = grid.width * grid.height;
      graph.add(
        new GPURasterDarkObjectCorrection({
          grid,
          input: {
            id: 'toa',
            format: 'float32',
            storage: {kind: 'buffer', values: view('float32', cellCount)},
            validity: view('uint32', cellCount)
          },
          mask: view('uint32', cellCount),
          output: {
            values: view('float32', cellCount),
            validity: view('uint32', cellCount),
            pathReflectance: view('float32', 1),
            status: {approximation: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterSeasonalBreak',
    name: 'maximum-dates-component-binding-and-candidate-boundaries',
    build: ({graph, view, maximumRows}) => {
      const cellCount = Math.floor(maximumRows(4) / (256 * 3));
      const length = cellCount * 256;
      graph.add(
        new GPURasterSeasonalBreak({
          cellCount,
          sliceCount: 256,
          period: 12,
          minimumSegmentLength: 3,
          values: view('float32', length),
          mask: view('uint32', length),
          output: {
            coefficients: view('float32', cellCount * 5),
            components: view('float32', length * 3),
            breakIndex: view('uint32', cellCount),
            improvement: view('float32', cellCount),
            status: view('uint32', cellCount)
          }
        })
      );
    }
  },
  ...(['joint', 'iterative'] as const).map(
    fitMethod =>
      ({
        exportName: 'GPURasterSeasonalBreak',
        name: `dummy-season-${fitMethod}-monitoring-missing-interpolation`,
        build: ({graph, view, maximumRows}) => {
          const cellCount = Math.floor(maximumRows(4) / (256 * 3));
          graph.add(
            new GPURasterSeasonalBreak({
              cellCount,
              sliceCount: 256,
              period: 12,
              minimumSegmentLength: 32,
              seasonality: 'dummy',
              fitMethod,
              maximumIterations: 64,
              missingPolicy: 'interpolate',
              monitoring: {historyLength: 128, threshold: 4, minimumConsecutive: 3},
              values: view('float32', cellCount * 256),
              mask: view('uint32', cellCount * 256),
              output: {
                coefficients: view('float32', cellCount * 14),
                components: view('float32', cellCount * 256 * 3),
                breakIndex: view('uint32', cellCount),
                improvement: view('float32', cellCount),
                status: view('uint32', cellCount),
                diagnostics: view('float32', cellCount * 6)
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  ...Array.from({length: 10}, (_, index) => index + 3).map(
    period =>
      ({
        exportName: 'GPURasterSeasonalBreak',
        name: `dummy-period-${period}-largest-accepted-history`,
        build: ({graph, view}) => {
          const columns = period + 2;
          let historyLength = 256;
          while (
            historyLength * columns + columns ** 2 + 2 * columns + 8 > 2048 ||
            historyLength * columns + historyLength + Math.ceil(historyLength / 32) + columns + 64 >
              2048
          )
            historyLength--;
          graph.add(
            new GPURasterSeasonalBreak({
              cellCount: 1,
              sliceCount: 256,
              period,
              seasonality: 'dummy',
              minimumSegmentLength: 3,
              missingPolicy: 'reject',
              monitoring:
                historyLength < 256
                  ? {historyLength, threshold: 4, minimumConsecutive: 1}
                  : undefined,
              values: view('float32', 256),
              mask: view('uint32', 256),
              output: {
                coefficients: view('float32', columns),
                components: view('float32', 768),
                breakIndex: view('uint32', 1),
                improvement: view('float32', 1),
                status: view('uint32', 1),
                diagnostics: view('float32', 6)
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  )
];
