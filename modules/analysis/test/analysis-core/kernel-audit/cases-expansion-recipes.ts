// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as spatial from '../../../src/gpu-spatial-analysis/index';
import * as network from '../../../src/gpu-network/index';
import {contourGrid, contourOutput} from '../../gpu-raster/contour-boxplot/contour-boxplot-oracle';
import {createPolygonDestination} from '../../gpu-raster/contour-boxplot/contour-boxplot-vector-oracle';
import {makeRoadOutput} from '../../gpu-raster/road-extraction/road-extraction-test-ports';
import * as raster from '../../../src/raster-analysis/index';
import {readScikitLearnForestModel} from '../../../src/dataframe-analysis/index';
import {SKLEARN_FOREST} from '../../gpu-raster/object-classification/object-classification-reference';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getSyntheticMobileSAMWeights,
  SYNTHETIC_MOBILE_SAM_CONFIGURATION
} from '../../gpu-raster/segment-anything/mobile-sam-test-data';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const GRID: GPURasterMetadata = {
  width: 128,
  height: 128,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'area'
};
const ROWS = 16384;
function band(context: KernelAuditContext): GPURasterBufferBand<'sint32'> {
  return {
    id: 'calibrated',
    format: 'sint32',
    storage: {kind: 'buffer', values: context.view('sint32', ROWS)},
    validity: context.view('uint32', ROWS),
    noDataValue: -9999,
    scale: 2,
    offset: 1
  };
}
const cases: KernelAuditCase[] = [];
function add(exportName: string, name: string, build: KernelAuditCase['build']) {
  cases.push({exportName, name, build});
}
add('addContourBoxplotVectorRecipe', 'maximum grid with both optional region stages', context => {
  const grid = contourGrid(256, 256);
  const cellCount = grid.width * grid.height;
  const polygonDestination = () =>
    createPolygonDestination(context.view, cellCount, cellCount, 5 * cellCount);
  context.declare(raster.addContourBoxplotVectorRecipe, context.graph, {
    grid,
    input: contourOutput(context.view, 3, cellCount),
    output: {
      median: polygonDestination(),
      centralLower: polygonDestination(),
      centralUpper: polygonDestination(),
      nonOutlierLower: polygonDestination(),
      nonOutlierUpper: polygonDestination(),
      centralRegion: polygonDestination(),
      nonOutlierEnvelope: polygonDestination()
    }
  });
});
for (const probabilities of [false, true])
  add(
    'addZonalDistributionRecipe',
    `masked zone rows,${probabilities ? '128quantiles' : 'noquantiles'}`,
    context => {
      spatial.addZonalDistributionRecipe(context.graph, {
        source: {
          kind: 'zones',
          zones: context.view('uint32', ROWS),
          zoneCount: 256,
          mask: context.view('uint32', ROWS)
        },
        values: context.view('float32', ROWS),
        probabilities: probabilities ? context.view('float32', 128) : undefined
      });
    }
  );
add('addZonalDistributionRecipe', 'point-polygon assignment with quantiles and holes', context => {
  spatial.addZonalDistributionRecipe(context.graph, {
    source: {
      kind: 'points',
      join: {
        points: {
          kind: 'points',
          positions: context.view('float32x2', ROWS),
          sourceIds: context.view('uint32', ROWS)
        },
        polygons: {
          kind: 'polygons',
          positions: context.view('float32x2', 4096),
          featureOffsets: context.view('uint32', 257),
          polygonOffsets: context.view('uint32', 513),
          ringOffsets: context.view('uint32', 1025)
        },
        leafCapacity: 64,
        candidateCapacity: 1048576,
        spatialSort: true,
        querySort: true,
        edgeSlabs: true
      }
    },
    values: context.view('float32', ROWS),
    probabilities: context.view('float32', 128)
  });
});
add(
  'addRasterZonalDistributionRecipe',
  'calibrated signed validity nodata,128quantiles',
  context => {
    spatial.addRasterZonalDistributionRecipe(context.graph, {
      grid: GRID,
      input: band(context),
      zones: context.view('uint32', ROWS),
      zoneCount: 256,
      probabilities: context.view('float32', 128)
    });
  }
);
for (const weightMeaning of ['count', 'density'] as const)
  add(
    'addExposureByZoneRecipe',
    `${weightMeaning},explicit areas calibrated masked bands`,
    context => {
      spatial.addExposureByZoneRecipe(context.graph, {
        grid: GRID,
        hazard: band(context),
        population: band(context),
        weightMeaning,
        cellAreas: context.view('float32', ROWS),
        zones: context.view('uint32', ROWS),
        zoneCount: 256,
        threshold: context.view('float32', 1)
      });
    }
  );
add('addRegionalRasterChangeRecipe', '8slices,maskedareaweightedzones,allmetrics', context => {
  spatial.addRegionalRasterChangeRecipe(context.graph, {
    grid: GRID,
    change: {
      slices: context.view('float32', ROWS * 8),
      sliceCount: 8,
      parameters: context.view('float32', 16)
    },
    zones: context.view('uint32', ROWS),
    zoneCount: 256,
    cellAreas: context.view('float32', ROWS),
    threshold: context.view('float32', 1)
  });
});
for (const filter of [false, true])
  add(
    'addSurfacePreparationRecipe',
    `radius256IDW,${filter ? 'radius8rankfilter' : 'nofilter'}`,
    context => {
      spatial.addSurfacePreparationRecipe(context.graph, {
        grid: GRID,
        input: band(context),
        maximumDistance: 256,
        method: 'inverse-distance',
        filter: filter
          ? {radius: 8, quantile: 0.5, borderMode: 'nodata', noDataPolicy: 'ignore'}
          : undefined
      });
    }
  );
add(
  'addInterpolationDiagnosticsRecipe',
  '16neighbors,indexed leave-one-out and allresidualmetrics',
  context => {
    spatial.addInterpolationDiagnosticsRecipe(context.graph, {
      kriging: {
        positions: context.view('float32x2', ROWS),
        values: context.view('float32', ROWS),
        grid: GRID,
        indexGridSize: [128, 128],
        indexBounds: [0, 0, 128, 128],
        maximumNeighborCount: 16,
        parameters: context.view('float32', 12)
      }
    });
  }
);
for (const preparation of [false, true])
  add(
    'addDrainageNetworkRecipe',
    `${preparation ? 'fillandflats' : 'raw'},pourpointsandcompactgeometry`,
    context => {
      spatial.addDrainageNetworkRecipe(context.graph, {
        flow: {
          grid: GRID,
          elevation: band(context),
          parameters: context.view('float32', 16),
          fillDepressions: preparation,
          resolveFlats: preparation,
          maximumFillIterations: 128,
          maximumFlatIterations: 128,
          maximumAccumulationIterations: 128
        },
        pourPoints: context.view('uint32', ROWS),
        maximumSteps: ROWS,
        reachCapacity: ROWS,
        vertexCapacity: ROWS * 2
      });
    }
  );
for (const multipleTesting of ['none', 'benjamini-hochberg', 'benjamini-yekutieli'] as const)
  add('addLocalVariabilityRecipe', `${multipleTesting},sharedmaskandupstreamoverflow`, context => {
    spatial.addLocalVariabilityRecipe(context.graph, {
      weights: {...context.weights(ROWS, 64), status: {overflow: context.view('uint32', 1)}},
      values: context.view('float32', ROWS),
      mask: context.view('uint32', ROWS),
      parameters: context.view('float32', 8),
      residualPower: 1,
      minimumNeighbors: 64,
      multipleTesting
    });
  });
add(
  'addCellFlowTopologyRecipe',
  '16384H3cells65536ODrows,boundaryandconservationoutputs',
  context => {
    spatial.addCellFlowTopologyRecipe(context.graph, {
      cells: context.view('uint32x2', ROWS),
      origins: context.view('uint32', 65536),
      destinations: context.view('uint32', 65536),
      values: context.view('float32', 65536)
    });
  }
);
for (const doubles of [false, true])
  for (const matching of [false, true])
    add(
      'addTrackQualityRecipe',
      `${doubles ? 'double-single' : 'single'}timestamps,all4similaritymetricsanddecision,mapmatching${matching}`,
      context => {
        network.addTrackQualityRecipe(context.graph, {
          trajectory: {
            positions: context.view('float32x2', ROWS),
            timestamps: context.view('float32', ROWS),
            timestampsLow: doubles ? context.view('float32', ROWS) : undefined,
            trackOffsets: context.view('uint32', 257)
          },
          thresholds: context.view('float32', 2),
          similarity: {
            pairA: context.view('uint32', 1024),
            pairB: context.view('uint32', 1024),
            activePairCount: context.view('uint32', 1),
            maximumFrechetVertexCount: 2048,
            frechetEpsilon: context.view('float32', 1),
            lcssTolerance: 2,
            lcssBandRadius: 1073741824,
            densify: 1 / 4096
          },
          mapMatching: matching
            ? {
                topology: {
                  offsets: context.view('uint32', 1025),
                  neighbors: context.view('uint32', 65536),
                  nodePositions: context.view('float32x2', 1024)
                },
                parameters: context.view('float32', 8),
                cellSize: 1,
                bounds: {minimum: [0, 0], maximum: [128, 128]},
                entryCapacity: context.maximumRows(4),
                candidateCount: 8,
                routeNodeBudget: 128
              }
            : undefined
        });
      }
    );
for (const retained of [false, true])
  add(
    'addNetworkDisruptionRecipe',
    `${retained ? 'retainedbaseline' : 'twosearches'},closuresandreplacementcosts,targetsubset`,
    context => {
      network.addNetworkDisruptionRecipe(context.graph, {
        search: {
          topology: {
            offsets: context.view('uint32', 1025),
            neighbors: context.view('uint32', 65536),
            weights: context.view('float32', 65536)
          },
          startNodes: context.view('uint32', 128),
          targetNodes: context.view('uint32', 256),
          maximumIterations: 1024
        },
        rowCount: 128,
        edgeMask: context.view('uint32', 65536),
        replacementCosts: context.view('float32', 65536),
        opportunityWeights: context.view('float32', 256),
        parameters: context.view('float32', 4),
        baseline: retained
          ? {
              costs: context.view('float32', 128 * 256),
              status: {converged: context.view('uint32', 1)}
            }
          : undefined
      });
    }
  );
add('addFacilityScenarioRecipe', 'masked512facilities16384demands,reusablecostmatrix', context => {
  network.addFacilityScenarioRecipe(context.graph, {
    costs: context.view('float32', 512 * ROWS),
    demand: context.view('float32', ROWS),
    supply: context.view('float32', 512),
    facilityMask: context.view('uint32', 512),
    parameters: context.view('float32', 4)
  });
});
add('addClusterAndOutlineRecipe', 'alpha outlines,holes disconnectedarea,8groups', context => {
  spatial.addClusterAndOutlineRecipe(context.graph, {
    points: {
      kind: 'points',
      positions: context.view('float32x2', 4096),
      sourceIds: context.view('uint32', 4096)
    },
    clusteringParameters: context.view('float32', 64),
    gridSize: [64, 64],
    geometryParameters: context.view('float32', 64),
    maximumClusterCount: 8,
    maximumVerticesPerHull: 256,
    hullCapacity: 4096,
    outline: {kind: 'alpha', maximumCircumradius: 10}
  });
});
add(
  'addInstanceSegmentationRecipe',
  'maximum tiles and prompt slots, with detector status',
  context => {
    const {device, graph, view} = context;
    const cellCount = raster.GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT;
    const axis = Math.sqrt(cellCount);
    const pointCount = raster.MOBILE_SAM_MAXIMUM_POINTS;
    const uint = (name: string) => view('uint32', 1, name);
    const imageBand = (id: string): GPURasterBufferBand<'float32'> => ({
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount)
    });
    const polygonParameters = new GPUParameterBuffer(device, {
      id: 'instance-polygon-parameters',
      format: 'float32',
      length: raster.GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH
    });
    const weights = Object.fromEntries(
      Object.entries(getSyntheticMobileSAMWeights().groups).map(([name, data]) => [
        name,
        view('float32', data.length, name)
      ])
    );
    const tiles = Array.from(
      {length: raster.MAXIMUM_INSTANCE_SEGMENTATION_TILE_COUNT},
      (): raster.GPUInstanceSegmentationTile => ({
        columnOffset: 0,
        rowOffset: 0,
        width: axis,
        height: axis,
        image: [imageBand('red'), imageBand('green'), imageBand('blue')],
        prompts: [
          {
            box: view('float32', 4),
            points: {
              count: pointCount,
              coordinates: view('float32', pointCount * 2),
              labels: view('uint32', pointCount)
            }
          }
        ],
        detections: {
          boxes: view('float32x4', 1),
          status: {
            count: uint('detector-count'),
            requiredCount: uint('detector-required-count'),
            overflow: uint('detector-overflow'),
            candidateOverflow: uint('detector-candidate-overflow'),
            complete: uint('detector-complete')
          }
        }
      })
    );
    const promptCount = raster.MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT;
    context.declare(raster.addInstanceSegmentationRecipe, graph, {
      grid: {
        width: axis,
        height: axis,
        affine: [1, 0, 0, 0, -1, axis],
        pixelInterpretation: 'area'
      },
      localOrigin: [1, 1],
      tiles,
      weights,
      configuration: SYNTHETIC_MOBILE_SAM_CONFIGURATION,
      parameters: view('float32', raster.INSTANCE_SEGMENTATION_PARAMETER_LENGTH),
      polygonParameters,
      maximumIterations: raster.MAXIMUM_DEDUPLICATION_ITERATIONS,
      output: {
        labels: view('uint32', cellCount),
        lineage: {
          instanceIds: view('uint32', promptCount),
          scores: view('float32', promptCount),
          validity: view('uint32', promptCount),
          ownership: view('uint32', promptCount)
        },
        polygons: {
          positions: view('float32x2', cellCount * 5),
          ringOffsets: view('uint32', cellCount + 1),
          polygonOffsets: view('uint32', cellCount + 1),
          polygonClassValue: view('uint32', cellCount),
          polygonArea: view('float32', cellCount),
          sourceFeatureRows: view('uint32', cellCount),
          scores: view('float32', cellCount),
          status: {
            count: uint('polygon-count'),
            requiredCount: uint('required-polygon-count'),
            ringCount: uint('ring-count'),
            requiredRingCount: uint('required-ring-count'),
            vertexCount: uint('vertex-count'),
            requiredVertexCount: uint('required-vertex-count'),
            overflow: uint('polygon-overflow'),
            complete: uint('polygon-complete')
          }
        },
        status: {
          complete: uint('recipe-complete'),
          labeling: {complete: uint('labels-complete'), invalidCount: uint('invalid-prompts')},
          deduplication: {
            candidateOverflow: uint('deduplication-candidate-overflow'),
            iterationCount: uint('deduplication-iteration-count'),
            converged: uint('deduplication-converged'),
            iterationLimitReached: uint('deduplication-iteration-limit-reached'),
            complete: uint('deduplication-complete'),
            invalidCount: uint('deduplication-invalid-count')
          }
        }
      }
    });
  }
);

function declareObjectClassificationAudit(
  context: KernelAuditContext,
  axis: number,
  bandCount: number,
  watershed: NonNullable<raster.GPURasterObjectClassificationRecipeProps['watershed']>
): void {
  const {graph, view} = context;
  const grid = raster.makeGPURasterMetadata({width: axis, height: axis});
  const cellCount = grid.width * grid.height;
  const segmentCapacity = cellCount;
  const word = () => view('uint32', 1);
  const band = (id: string) =>
    raster.makeGPURasterBand(view('float32', cellCount), grid, {
      id,
      validity: view('uint32', cellCount),
      scale: 2,
      offset: 1
    });
  const model = readScikitLearnForestModel({...SKLEARN_FOREST, n_features_in: bandCount + 2});
  context.declare(raster.addRasterObjectClassificationRecipe, graph, {
    grid,
    input: band('elevation'),
    markers: view('uint32', cellCount),
    watershed,
    bands: Array.from({length: bandCount}, (_, index) => band(`feature-${index}`)),
    forest: {
      model,
      nodes: view('uint32', model.nodes.length),
      trees: view('uint32', model.trees.length),
      leafValues: view('float32', model.leafValues.length),
      parameters: view('float32', model.parameters.length)
    },
    polygonParameters: view('float32', raster.GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH),
    output: {
      segmentLabels: view('uint32', cellCount),
      segmentIds: view('uint32', segmentCapacity),
      features: view('float32', segmentCapacity * (bandCount + 2)),
      segmentPredictions: view('float32', segmentCapacity),
      segmentValidity: view('uint32', segmentCapacity),
      classIds: view('uint32', cellCount),
      validity: view('uint32', cellCount),
      polygons: {
        positions: view('float32x2', 5 * cellCount),
        polygonOffsets: view('uint32', cellCount + 1),
        ringOffsets: view('uint32', cellCount + 1),
        polygonClassValue: view('uint32', cellCount),
        polygonArea: view('float32', cellCount),
        sourceFeatureRows: view('uint32', cellCount),
        status: {
          count: word(),
          requiredCount: word(),
          ringCount: word(),
          requiredRingCount: word(),
          vertexCount: word(),
          requiredVertexCount: word(),
          overflow: word(),
          complete: word()
        }
      },
      status: {
        watershed: {converged: word(), iterationLimitReached: word()},
        segments: {count: word(), requiredCount: word(), overflow: word()},
        features: {invalidCount: word()},
        classification: {invalidCount: word()},
        complete: word()
      }
    }
  });
}

add('addRasterObjectClassificationRecipe', 'maximum reference flood and all ports', context => {
  declareObjectClassificationAudit(context, 128, 16, {method: 'scikit-image', connectivity: 8});
});
add(
  'addRasterObjectClassificationRecipe',
  'maximum spanning forest grid and all ports',
  context => {
    const axis = Math.sqrt(raster.GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT);
    declareObjectClassificationAudit(context, axis, 16, {
      method: 'minimum-spanning-forest',
      connectivity: 8,
      maximumIterations: 32
    });
  }
);
add('addRasterObjectClassificationRecipe', 'band count above the maximum', context => {
  declareObjectClassificationAudit(context, 2, 17, {});
});

add(
  'addRasterStackAlignmentRecipe',
  '128 bands, all resampling routes and publication ports',
  context => {
    const {graph, view} = context;
    const destinationGrid: GPURasterMetadata = {
      ...GRID,
      width: 16,
      height: 16,
      affine: [2, 0, -2, 0, -2, 32]
    };
    const sourceGrid: GPURasterMetadata = {
      ...GRID,
      width: 32,
      height: 32,
      affine: [1, 0, 0, 0, -1, 32]
    };
    const shiftedGrid: GPURasterMetadata = {...sourceGrid, affine: [1, 0, 0.25, 0, -1, 32]};
    const sourceCount = sourceGrid.width * sourceGrid.height;
    const destinationCount = destinationGrid.width * destinationGrid.height;
    const bands = Array.from({length: 128}, (_, index): raster.GPURasterStackAlignmentBand => {
      const route = index % 6;
      const labels = route === 0 || route === 1;
      const input: GPURasterBufferBand<'sint32'> = {
        id: `source-${index}`,
        format: 'sint32',
        storage: {kind: 'buffer', values: view('sint32', sourceCount)},
        validity: view('uint32', sourceCount),
        noDataValue: -9999,
        scale: labels ? 1 : 2,
        offset: labels ? 0 : 1
      };
      switch (route) {
        case 0:
          return {kind: 'categorical', sourceGrid, input};
        case 1:
          return {kind: 'categorical', method: 'nearest', sourceGrid: shiftedGrid, input};
        case 2:
          return {kind: 'continuous', sourceGrid: shiftedGrid, input};
        case 3:
          return {
            kind: 'continuous',
            method: 'average',
            cellSizeMode: 'uniform',
            sourceGrid,
            input
          };
        case 4:
          return {
            kind: 'continuous',
            method: 'average',
            cellSizeMode: 'uniform',
            sourceGrid: shiftedGrid,
            input
          };
        default:
          return {kind: 'total', cellSizeMode: 'uniform', sourceGrid: shiftedGrid, input};
      }
    });
    context.declare(raster.addRasterStackAlignmentRecipe, graph, {
      destinationGrid,
      bands,
      pixelBounds: view('uint32', 4),
      clip: {
        zones: view('uint32', destinationCount),
        status: {overflow: view('uint32', 1)}
      },
      output: {
        bands: bands.map(({kind}, index) => ({
          id: `aligned-${index}`,
          values:
            kind === 'categorical'
              ? view('sint32', destinationCount)
              : view('float32', destinationCount),
          validity: view('uint32', destinationCount),
          status: {invalidCount: view('uint32', 1)}
        }))
      }
    });
  }
);

function declareRoadExtraction(context: KernelAuditContext, sideLength: number, maximum: boolean) {
  const {graph, view} = context;
  const grid = {...GRID, width: sideLength, height: sideLength};
  const cellCount = grid.width * grid.height;
  return raster.addRoadExtractionRecipe(graph, {
    grid,
    input: {
      id: 'road-probability',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount)
    },
    thresholds: view('float32', 2),
    parameters: view('float32', raster.getGPURasterSkeletonNetworkParameterValues({grid}).length),
    closingRadius: maximum ? raster.GPU_ROAD_EXTRACTION_MAXIMUM_CLOSING_RADIUS : 1,
    maximumHysteresisIterations: maximum
      ? raster.GPU_ROAD_EXTRACTION_MAXIMUM_HYSTERESIS_ITERATIONS
      : 8,
    maximumThinningIterations: maximum ? 1024 : 4,
    maximumIterations: maximum ? 64 : 4,
    output: makeRoadOutput((name, format, length) => view(format, length, name), {
      nodeCapacity: cellCount,
      edgeCapacity: 4 * cellCount,
      vertexCapacity: 8 * cellCount
    })
  });
}

add('addRoadExtractionRecipe', 'maximum raster, capacities and iteration budgets', context => {
  declareRoadExtraction(context, 512, true);
});
add(
  'addRoadExtractionRecipe',
  'live road rows and source certificate through cost matrix',
  context => {
    const {outputs} = declareRoadExtraction(context, 4, false);
    const {graph, view} = context;
    network.addRoadExtractionCostMatrix(graph, outputs.routing, {
      startNodes: view('uint32', 1),
      maximumIterations: 8,
      output: {costs: view('float32', 16), status: {sourceComplete: view('uint32', 1)}}
    });
  }
);

add(
  'addPreparedRoadExtractionRecipe',
  'prepared masks and batch certificate through trace',
  context => {
    const {graph, view} = context;
    const grid = {...GRID, width: 4, height: 4};
    const cellCount = grid.width * grid.height;
    const scalar = () => view('uint32', 1);
    const mask = {
      hysteresis: view('uint32', cellCount),
      values: view('uint32', cellCount),
      validity: view('uint32', cellCount)
    };
    const status = {
      complete: scalar(),
      validity: scalar(),
      converged: scalar(),
      iterationCount: scalar(),
      iterationLimitReached: scalar()
    };
    graph.add(
      new raster.GPURoadTilePreparation({
        grid,
        tiles: [
          {
            pixelBounds: [0, 0, grid.width, grid.height],
            input: raster.makeGPURasterBand(view('float32', cellCount), grid, {
              id: 'road-probability'
            })
          }
        ],
        thresholds: view('float32', 2),
        maximumIterations: 2,
        output: {tiles: [mask], status}
      })
    );
    raster.addPreparedRoadExtractionRecipe(graph, {
      grid,
      preparation: {...mask, status},
      parameters: view('float32', raster.getGPURasterSkeletonNetworkParameterValues({grid}).length),
      maximumThinningIterations: 4,
      maximumIterations: 4,
      output: makeRoadOutput((name, format, length) => view(format, length, name), {
        nodeCapacity: cellCount,
        edgeCapacity: 4 * cellCount,
        vertexCapacity: 8 * cellCount
      })
    });
  }
);

/** Shared fixture for maximum-slot audit and the conditional selector witness. */
export function makeTinyCLIPPromptAuditProps(
  view: <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
    format: Format,
    length: number,
    name?: string
  ) => GraphDataView<Format>,
  polygonParameters: GPUParameterBuffer<'float32'>,
  extraDetectorRows: number
): raster.GPUTinyCLIPPromptExtractionRecipeProps {
  const tileCount = raster.MAXIMUM_INSTANCE_SEGMENTATION_TILE_COUNT;
  const promptCount = raster.MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT;
  const side = 4;
  const cellCount = side ** 2;
  const embeddingWidth = 2;
  const scalar = () => view('uint32', 1);
  const imageBand = (id: string): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32', cellCount)},
    validity: view('uint32', cellCount)
  });
  const weights = Object.fromEntries(
    Object.entries(getSyntheticMobileSAMWeights().groups).map(([name, data]) => [
      name,
      view('float32', data.length, name)
    ])
  );
  const tiles = Array.from({length: tileCount}, (_, index) => {
    const capacity = index === tileCount - 1 ? 1 + extraDetectorRows : 1;
    return {
      columnOffset: 0,
      rowOffset: 0,
      width: side,
      height: side,
      image: [imageBand('red'), imageBand('green'), imageBand('blue')] as const,
      prompts: [
        {
          box: view('float32', 4),
          points: {
            count: raster.MOBILE_SAM_MAXIMUM_POINTS,
            coordinates: view('float32', 2 * raster.MOBILE_SAM_MAXIMUM_POINTS),
            labels: view('uint32', raster.MOBILE_SAM_MAXIMUM_POINTS)
          }
        }
      ],
      detections: {
        boxes: view('float32x4', capacity),
        ...(index === 0
          ? {}
          : {
              pixelBoxes: view('float32x4', capacity),
              queryIds: view('uint32', capacity)
            }),
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          candidateOverflow: scalar(),
          complete: scalar(),
          ...(index === 0 ? {} : {invalidCount: scalar()})
        }
      }
    };
  });
  const text = {embedding: view('float32', embeddingWidth), status: {complete: scalar()}};
  return {
    id: 'tinyclip-grounding-audit',
    grid: {width: side, height: side, affine: [2, 1, 25, 1, -3, 50], pixelInterpretation: 'area'},
    localOrigin: [25, 50],
    tiles,
    weights,
    configuration: SYNTHETIC_MOBILE_SAM_CONFIGURATION,
    parameters: view('float32', raster.INSTANCE_SEGMENTATION_PARAMETER_LENGTH),
    polygonParameters,
    maximumIterations: raster.MAXIMUM_DEDUPLICATION_ITERATIONS,
    grounding: tiles.map(({detections}, index) => {
      if (index === 0) return undefined;
      const {length: capacity} = detections.boxes;
      return {
        embeddingWidth,
        text,
        imageEmbeddings: view('float32', capacity * embeddingWidth),
        imageComplete: view('uint32', capacity),
        objectIds: view('uint32', capacity),
        parameters: view('float32', 1),
        output: {
          scores: view('float32', capacity),
          boxes: view('float32x4', capacity),
          objectRows: view('uint32', capacity),
          objectIds: view('uint32', capacity),
          status: {count: scalar(), requiredCount: scalar(), overflow: scalar(), complete: scalar()}
        }
      };
    }),
    output: {
      labels: view('uint32', cellCount),
      lineage: {
        instanceIds: view('uint32', promptCount),
        scores: view('float32', promptCount),
        validity: view('uint32', promptCount),
        ownership: view('uint32', promptCount)
      },
      polygons: {
        positions: view('float32x2', 5 * cellCount),
        ringOffsets: view('uint32', cellCount + 1),
        polygonOffsets: view('uint32', cellCount + 1),
        polygonClassValue: view('uint32', cellCount),
        polygonArea: view('float32', cellCount),
        sourceFeatureRows: view('uint32', cellCount),
        scores: view('float32', cellCount),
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
      },
      status: {
        complete: scalar(),
        labeling: {complete: scalar(), invalidCount: scalar()},
        deduplication: {
          candidateOverflow: scalar(),
          iterationCount: scalar(),
          converged: scalar(),
          iterationLimitReached: scalar(),
          complete: scalar(),
          invalidCount: scalar()
        }
      }
    }
  };
}

for (const [name, extraDetectorRows] of [
  ['four tiles and eight explicit and detector slots with stage status', 0],
  ['total prompt slots above the maximum', 1]
] as const) {
  add('addTinyCLIPPromptExtractionRecipe', name, context => {
    const {device, graph, view} = context;
    const polygonParameters = new GPUParameterBuffer(device, {
      id: 'tinyclip-polygon-parameters',
      format: 'float32',
      length: raster.GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH
    });
    const props = makeTinyCLIPPromptAuditProps(view, polygonParameters, extraDetectorRows);
    context.declare(raster.addTinyCLIPPromptExtractionRecipe, graph, props);
  });
}
for (const snapshotCertificate of [true, false]) {
  add(
    'addPhysarumTrailNetworkRecipe',
    snapshotCertificate ? 'maximum grid with snapshot certificate' : 'executed-step evidence',
    context => {
      const {device, graph, view} = context;
      const sideLength = snapshotCertificate ? 512 : 16;
      const grid = {...GRID, width: sideLength, height: sideLength};
      const cellCount = grid.width * grid.height;
      const edgeCapacity = 4 * cellCount;
      const scalar = (name: string) => view('uint32', 1, name);
      const compactStatus = (name: string) => ({
        count: scalar(`${name}-count`),
        requiredCount: scalar(`${name}-required-count`),
        overflow: scalar(`${name}-overflow`)
      });
      const parameters = new GPUParameterBuffer(device, {
        id: 'trail-network-parameters',
        format: 'float32',
        length: raster.getGPURasterSkeletonNetworkParameterValues({grid}).length
      });
      context.declare(raster.addPhysarumTrailNetworkRecipe, graph, {
        grid,
        input: {
          id: 'trail',
          format: 'float32',
          storage: {kind: 'buffer', values: view('float32', cellCount, 'trail')},
          validity: view('uint32', cellCount, 'trail-validity')
        },
        inputStatus: {
          iterationCount: scalar('simulation-iterations'),
          iterationLimitReached: scalar('simulation-limit'),
          invalidCount: scalar('simulation-invalid-count'),
          ...(snapshotCertificate ? {complete: scalar('snapshot-certificate')} : {})
        },
        threshold: view('float32', 1, 'trail-threshold'),
        parameters,
        minimumSpurLength: 2,
        maximumThinningIterations: snapshotCertificate
          ? raster.GPU_RASTER_SKELETON_NETWORK_MAXIMUM_THINNING_ITERATIONS
          : 4,
        maximumIterations: snapshotCertificate
          ? raster.GPU_RASTER_SKELETON_NETWORK_MAXIMUM_ITERATIONS
          : 4,
        output: {
          nodes: {
            positions: view('float32x2', cellCount, 'positions'),
            status: compactStatus('node')
          },
          edges: {
            endpoints: view('uint32x2', edgeCapacity, 'endpoints'),
            polylineOffsets: view('uint32', edgeCapacity + 1, 'offsets'),
            vertices: view('float32x2', 8 * cellCount, 'vertices'),
            lengths: view('float32', edgeCapacity, 'lengths'),
            sourceFeatureRows: view('uint32', edgeCapacity, 'source-cells'),
            endAttachmentCells: view('uint32', edgeCapacity, 'end-cells'),
            status: {
              ...compactStatus('edge'),
              vertexCount: scalar('vertex-count'),
              requiredVertexCount: scalar('required-vertex-count')
            }
          },
          status: {
            complete: scalar('complete'),
            approximation: scalar('approximation'),
            converged: scalar('converged'),
            iterationCount: scalar('iteration-count'),
            iterationLimitReached: scalar('iteration-limit')
          }
        }
      });
    }
  );
}

export const EXPANSION_RECIPE_CASES: readonly KernelAuditCase[] = cases;
