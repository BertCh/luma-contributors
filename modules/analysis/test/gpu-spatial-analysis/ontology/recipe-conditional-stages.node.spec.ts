// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {VertexFormat} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {makeTinyCLIPPromptAuditProps} from '../../analysis-core/kernel-audit/cases-expansion-recipes';
import * as dataframe from '../../../src/dataframe-analysis/index';
import * as network from '../../../src/gpu-network/index';
import * as terrain from '../../../src/gpu-terrain/index';
import * as raster from '../../../src/raster-analysis/index';
import * as spatial from '../../../src/gpu-spatial-analysis/index';
import {
  getGPUAnalysisOperatorCatalog,
  getGPUAnalysisOperatorForms
} from '../../../src/gpu-spatial-analysis/ontology/all-entry-points/analysis-operator-catalog';
import {contourOutput} from '../../gpu-raster/contour-boxplot/contour-boxplot-oracle';
import {createPolygonDestination} from '../../gpu-raster/contour-boxplot/contour-boxplot-vector-oracle';
import {createMeanRadiantTemperatureRecipeProps} from '../../gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-fixture';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

const SPATIAL = '@luma-contributors/analysis/gpu-spatial-analysis';
const NETWORK = '@luma-contributors/analysis/gpu-network';
const TERRAIN = '@luma-contributors/analysis/gpu-terrain';
const RASTER = '@luma-contributors/analysis/raster-analysis';
const ENTRY_POINTS: Record<string, Record<string, unknown>> = {
  [SPATIAL]: spatial,
  [NETWORK]: network,
  [TERRAIN]: terrain,
  '@luma-contributors/analysis/dataframe-analysis': dataframe,
  [RASTER]: raster
};
const GEOGRAPHIC = {coordinateSpace: 'longitude-latitude', metric: 'great-circle'} as const;

it('publishes the space-time hot-spot route, occupancy, and truncation contract', () => {
  const notes = getGPUAnalysisOperatorForms({
    package: SPATIAL,
    exportName: 'addSpaceTimeHotSpotsRecipe'
  })?.contractNotes?.join(' ');
  expect(notes).toContain('`output.status.groupOverflow`');
  expect(notes).toContain('`output.status.groupRequiredCount`');
  expect(notes).not.toContain('`outputs.status.groupOverflow`');
  expect(notes).toMatch(
    /`occupiedCellsOnly` defaults to `true` for event lattices without a `cellMask`/
  );
  expect(notes).toContain('When sorted counting completes without truncation');
});

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const buffers: {destroy(): void}[] = [];
  let serial = 0;
  const view = <Format extends VertexFormat>(format: Format, length: number) =>
    createTransientView(graph, `input-${serial++}`, format, length);
  const parameters = <Format extends 'float32' | 'uint32'>(format: Format) => {
    const buffer = new GPUParameterBuffer(device, {
      id: `parameters-${serial++}`,
      format,
      length: 16
    });
    buffers.push(buffer);
    return buffer;
  };
  const polygonFields = (featureCount = 1) => ({
    positions: view('float32x2', featureCount * 4),
    featureOffsets: view('uint32', featureCount + 1),
    polygonOffsets: view('uint32', featureCount + 1),
    ringOffsets: view('uint32', featureCount + 1)
  });
  const polygons = (featureCount = 1) => ({
    kind: 'polygons' as const,
    ...polygonFields(featureCount),
    candidateCapacity: 64,
    crossingCapacity: 64
  });
  const points = (count = 4) => ({kind: 'points' as const, positions: view('float32x2', count)});
  const color = () => ({
    classBreaksParameters: view('float32', 16),
    maximumClassCount: 2,
    methods: ['equal-interval'] as const,
    colorScaleParameters: view('float32', 16),
    palette: view('uint32', 4),
    maximumPaletteCount: 4
  });
  const prepare = () => ({
    spatialContext: GEOGRAPHIC,
    prepare: true,
    preparedPositionCapacity: 32,
    preparationParameters: view('float32', 4)
  });
  const permutation = () => ({parameters: parameters('uint32'), maximumPermutations: 9});
  const countStatus = () => ({
    count: view('uint32', 1),
    requiredCount: view('uint32', 1),
    overflow: view('uint32', 1)
  });
  const topology = () => ({
    offsets: view('uint32', 4),
    neighbors: view('uint32', 4),
    weights: view('float32', 4),
    nodePositions: view('float32x2', 3)
  });
  const grid = raster.makeGPURasterMetadata({width: 4, height: 4});
  const band = () => ({
    id: 'band',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', 16)}
  });
  const tessellation = () => ({
    segments: view('float32x4', 4),
    segmentBuildingIds: view('uint32', 4),
    buildingCount: 1,
    enclosure: view('float32x2', 4),
    enclosureMode: 'simple' as const,
    sampleCapacity: 8,
    sampleSpacing: 1,
    vertexTolerance: 1 / 1024,
    capacity: {intersections: 64, nodedSegments: 128, vertices: 64, rings: 16}
  });
  return {
    graph,
    view,
    parameters,
    polygons,
    polygonFields,
    points,
    color,
    prepare,
    permutation,
    countStatus,
    topology,
    grid,
    band,
    tessellation,
    destroy() {
      for (const buffer of buffers) buffer.destroy();
      device.destroy();
    }
  };
}

type Fixture = ReturnType<typeof createFixture>;

// Each invocation gets fresh views and a fresh caller graph. Calls are typed against the recipes.
const declarations: Record<string, readonly ((fixture: Fixture) => void)[]> = {
  [`${TERRAIN}:addTerrainStaticInundationRecipe`]: [false, true].map(
    fractional =>
      ({graph, grid, band, view}: Fixture) => {
        const cellCount = grid.width * grid.height;
        const word = () => view('uint32', 1);
        terrain.addTerrainStaticInundationRecipe(graph, {
          mode: 'hand',
          grid,
          elevation: band(),
          parameters: view('float32', terrain.GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH),
          streams: view('uint32', cellCount),
          ...(fractional
            ? {flowFractions: view('float32', cellCount * 8)}
            : {flowDirections: view('uint32', cellCount), directionEncoding: 'taudem' as const}),
          output: {
            wetExtent: view('uint32', cellCount),
            depth: view('float32', cellCount),
            validity: view('uint32', cellCount),
            status: {
              complete: word(),
              converged: word(),
              iterationCount: word(),
              iterationLimitReached: word()
            }
          }
        });
      }
  ),
  [`${RASTER}:addContourBoxplotVectorRecipe`]: [
    ({graph, grid, view}) => {
      const polygon = () => createPolygonDestination(view, 4, 4, 32);
      const result = raster.addContourBoxplotVectorRecipe(graph, {
        grid,
        input: contourOutput(view, 3, grid.width * grid.height),
        output: {
          median: polygon(),
          centralLower: polygon(),
          centralUpper: polygon(),
          nonOutlierLower: polygon(),
          nonOutlierUpper: polygon(),
          centralRegion: polygon(),
          nonOutlierEnvelope: polygon()
        }
      });
      expect(
        result.contributors.filter(
          contributor => contributor instanceof raster.GPURasterMaskPolygons
        )
      ).toHaveLength(7);
    }
  ],
  [`${RASTER}:addRasterStackAlignmentRecipe`]: [
    ({graph, grid, band, view}) => {
      const shiftedGrid = {...grid, affine: [1, 0, 0.5, 0, -1, 0] as const};
      const cellCount = grid.width * grid.height;
      const destination = (id: string) => ({
        id,
        values: view('float32', cellCount),
        validity: view('uint32', cellCount),
        status: {invalidCount: view('uint32', 1)}
      });
      raster.addRasterStackAlignmentRecipe(graph, {
        destinationGrid: grid,
        bands: [
          {kind: 'total', sourceGrid: shiftedGrid, input: band(), cellSizeMode: 'uniform'},
          {kind: 'continuous', sourceGrid: shiftedGrid, input: band(), method: 'bilinear'}
        ],
        output: {bands: [destination('total'), destination('continuous')]}
      });
    }
  ],
  [`${RASTER}:addStationStackRecipe`]: (['mean', 'first'] as const).map(
    duplicateObservations =>
      ({graph, view}: Fixture) => {
        const stationCount = 2;
        const periodCount = 3;
        const rowCount = 4;
        const slotCount = stationCount * periodCount;
        raster.addStationStackRecipe(graph, {
          stationCount,
          stationIds: view('uint32', rowCount),
          timestamps: view('uint32x2', rowCount),
          values: view('float32', rowCount),
          temporalContext: {
            encoding: 'int64-words',
            epoch: 'unix',
            unit: 'millisecond',
            axis: {kind: 'irregular'}
          },
          periodAxis: {kind: 'fixed', count: periodCount, origin: 0n, width: 1n},
          duplicateObservations,
          output: {
            values: view('float32', slotCount),
            validity: view('uint32', slotCount),
            validCount: view('uint32', slotCount),
            rowSlots: view('uint32', rowCount),
            status: {invalidCount: view('uint32', 1)}
          },
          rollingMean: {
            windowLength: 2,
            values: view('float32', slotCount),
            rows: {values: view('float32', rowCount), validity: view('uint32', rowCount)}
          }
        });
      }
  ),
  '@luma-contributors/analysis/raster-analysis:addTinyCLIPPromptExtractionRecipe': [
    ({graph, view}) => {
      const polygonParameters = new GPUParameterBuffer(graph.device, {
        id: 'tinyclip-conditional-polygon-parameters',
        format: 'float32',
        length: raster.GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH
      });
      try {
        raster.addTinyCLIPPromptExtractionRecipe(
          graph,
          makeTinyCLIPPromptAuditProps(view, polygonParameters, 0)
        );
      } finally {
        polygonParameters.destroy();
      }
    }
  ],
  [`${SPATIAL}:addHotSpotAnalysisRecipe`]: [
    ({graph, points, polygons, prepare, parameters, color, permutation}) =>
      spatial.addHotSpotAnalysisRecipe(graph, {
        ...prepare(),
        source: {...points(), family: 'h3', resolution: 5, studyArea: polygons(), cellCapacity: 16},
        analyze: 'density',
        parameters: parameters('float32'),
        color: color(),
        permutation: permutation()
      }),
    ({graph, view, points, polygons, parameters}) =>
      spatial.addHotSpotAnalysisRecipe(graph, {
        source: {
          ...points(),
          family: 'h3',
          resolution: 5,
          studyArea: polygons(),
          cellCapacity: 16,
          distanceBand: {
            spatialContext: GEOGRAPHIC,
            neighborSearchParameters: view('float32', 16),
            gridSize: [8, 8],
            neighborCapacity: 64
          }
        },
        parameters: parameters('float32')
      }),
    ({graph, view, parameters}) =>
      spatial.addHotSpotAnalysisRecipe(graph, {
        parameters: parameters('float32'),
        source: {
          kind: 'lattice',
          width: 2,
          height: 2,
          values: view('float32', 4),
          neighborCapacity: 16
        },
        minimumNeighbors: 0
      })
  ],
  [`${SPATIAL}:addRateClusterMapRecipe`]: [
    ({graph, view, polygons, parameters, permutation}) =>
      spatial.addRateClusterMapRecipe(graph, {
        events: view('float32', 4),
        populations: view('float32', 4),
        polygons: polygons(4),
        parameters: parameters('float32'),
        neighborCapacity: 8,
        pairCapacity: 8,
        palette: view('uint32', 5),
        permutation: permutation()
      })
  ],
  [`${SPATIAL}:addSpatialRegressionRecipe`]: [
    ({graph, view, parameters}) =>
      spatial.addSpatialRegressionRecipe(graph, {
        predictors: view('float32', 4),
        response: view('float32', 4),
        predictorCount: 1,
        parameters: parameters('float32'),
        weights: {
          offsets: view('uint32', 5),
          neighbors: view('uint32', 8),
          weights: view('float32', 8)
        },
        localFits: {positions: view('float32x2', 4), parameters: view('float32', 128)}
      })
  ],
  [`${SPATIAL}:addSpaceTimeHotSpotsRecipe`]: [
    ({graph, view, parameters, points}) =>
      spatial.addSpaceTimeHotSpotsRecipe(graph, {
        timestamps: view('uint32x2', 4),
        calendarParameters: view('sint32', 2),
        slices: {step: 'month', origin: {year: 2023}, count: 6},
        cells: {
          kind: 'lattice',
          positions: points().positions,
          width: 2,
          height: 2,
          bounds: [0, 0, 2, 2]
        },
        settings: {temporalWindow: 1},
        parameters: parameters('float32'),
        scratch: {keys: view('uint32', 4)},
        color: {palette: view('uint32', 18), parameters: view('float32', 16)}
      })
  ],
  [`${SPATIAL}:addPointsInPolygonsChoroplethRecipe`]: [
    ({graph, points, polygons, prepare, color}) =>
      spatial.addPointsInPolygonsChoroplethRecipe(graph, {
        points: points(),
        polygons: polygons(),
        backend: 'group',
        ...prepare(),
        color: color()
      }),
    ({graph, points, polygons}) =>
      spatial.addPointsInPolygonsChoroplethRecipe(graph, {
        points: points(),
        polygons: polygons(),
        backend: 'zonal'
      })
  ],
  [`${SPATIAL}:addClusterAndOutlineRecipe`]: [
    undefined,
    {kind: 'alpha', maximumCircumradius: 1} as const
  ].map(
    outline =>
      ({graph, view, points}) =>
        spatial.addClusterAndOutlineRecipe(graph, {
          points: points(),
          clusteringParameters: view('float32', 8),
          gridSize: [2, 2],
          geometryParameters: view('float32', 8),
          maximumClusterCount: 4,
          maximumVerticesPerHull: 4,
          hullCapacity: 16,
          outline
        })
  ),
  [`${SPATIAL}:addChangeOfSupportRecipe`]: [
    ({graph, view, grid, polygons, prepare}) =>
      spatial.addChangeOfSupportRecipe(graph, {
        grid,
        parameters: view('float32', 4),
        source: polygons(),
        target: polygons(),
        pairCapacity: 8,
        ...prepare(),
        sourceValues: view('float32', 1)
      })
  ],
  [`${SPATIAL}:addZonalDistributionRecipe`]: [
    ({graph, view, points, polygons}) =>
      spatial.addZonalDistributionRecipe(graph, {
        source: {
          kind: 'points',
          join: {points: points(), polygons: polygons(), candidateCapacity: 16}
        },
        values: view('float32', 4)
      })
  ],
  [`${SPATIAL}:addSurfacePreparationRecipe`]: [
    ({graph, grid, band}) =>
      spatial.addSurfacePreparationRecipe(graph, {
        grid,
        input: band(),
        maximumDistance: 1,
        filter: {radius: 1}
      })
  ],
  [`${SPATIAL}:addDasymetricRedistributionRecipe`]: [
    ({graph, view, grid, polygonFields, band}) =>
      spatial.addDasymetricRedistributionRecipe(graph, {
        grid,
        source: {
          kind: 'polygons',
          zones: polygonFields(),
          tupleCapacity: 16,
          parameters: view('float32', 8)
        },
        sourceTotals: view('float32', 1),
        targetZones: view('uint32', 16),
        targetZoneCount: 2,
        ancillary: band(),
        pairCapacity: 16
      })
  ],
  [`${SPATIAL}:addBuildingAdjacencyRecipe`]: [
    ({graph, view, polygons}) =>
      spatial.addBuildingAdjacencyRecipe(graph, {
        sharedPaths: {
          runs: {
            leftSourceIds: view('uint32', 1),
            rightSourceIds: view('uint32', 1),
            forward: view('uint32', 1),
            offsets: view('uint32', 2),
            positions: view('float32x2', 2)
          },
          status: {
            count: view('uint32', 1),
            overflow: view('uint32', 1),
            uncertainCount: view('uint32', 1)
          }
        },
        lineBuildingIds: view('uint32', 1),
        orientations: view('float32', 2),
        contiguity: view('uint32x2', 1),
        structures: {
          geometry: polygons(2),
          vertexTolerance: 1 / 1024,
          capacity: {intersections: 16, nodedSegments: 32, vertices: 32, rings: 4}
        }
      })
  ],
  [`${SPATIAL}:addBuildingTessellationRecipe`]: [
    ({graph, tessellation}) =>
      spatial.addBuildingTessellationRecipe(graph, {
        ...tessellation(),
        mode: 'local',
        candidateRadius: 2
      }),
    ({graph, tessellation}) =>
      spatial.addBuildingTessellationRecipe(graph, {
        ...tessellation(),
        mode: 'reference'
      })
  ],
  [`${SPATIAL}:addBuildingTessellationReferenceRecipe`]: [
    ({graph, tessellation}) => spatial.addBuildingTessellationReferenceRecipe(graph, tessellation())
  ],
  [`${SPATIAL}:addLocalBuildingTessellationRecipe`]: [
    ({graph, tessellation}) =>
      spatial.addLocalBuildingTessellationRecipe(graph, {
        ...tessellation(),
        candidateRadius: 2
      })
  ],
  [`${NETWORK}:addDriveTimeCatchmentRecipe`]: [
    ({graph, view, topology, points, countStatus}) => {
      const capacity = 64;
      return network.addDriveTimeCatchmentRecipe(graph, {
        topology: topology(),
        facilities: points(2).positions,
        demand: points().positions,
        costBreaks: view('float32', 4),
        spatialContext: GEOGRAPHIC,
        isochrones: {
          costBreaks: view('float32', 4),
          parameters: view('float32', 16),
          cellOutline: {
            family: 'h3',
            resolution: 8,
            table: {
              cells: view('uint32x2', capacity),
              rowCount: view('uint32', capacity),
              status: countStatus()
            },
            output: {
              rows: view('uint32', capacity),
              cells: view('uint32x2', capacity),
              edgeIndices: view('uint32', capacity),
              endpoints: view('float32x4', capacity),
              status: countStatus()
            },
            rings: {
              output: {
                ringOffsets: view('uint32', capacity + 1),
                positions: view('float32x2', capacity),
                polygons: {
                  kind: 'polygons',
                  positions: view('float32x2', capacity),
                  ringOffsets: view('uint32', capacity + 1),
                  polygonOffsets: view('uint32', capacity + 1),
                  featureOffsets: view('uint32', capacity + 1)
                },
                status: countStatus()
              }
            }
          },
          joinDemand: {candidateCapacity: capacity}
        }
      });
    }
  ],
  [`${NETWORK}:addTrackQualityRecipe`]: [
    ({graph, view, topology, points}) =>
      network.addTrackQualityRecipe(graph, {
        trajectory: {
          positions: points(2).positions,
          timestamps: view('float32', 2),
          trackOffsets: view('uint32', 2)
        },
        thresholds: view('float32', 2),
        similarity: {pairA: view('uint32', 2), pairB: view('uint32', 2)},
        mapMatching: {
          topology: topology(),
          parameters: view('float32', network.GPU_MAP_MATCHING_PARAMETER_LENGTH),
          cellSize: 1,
          bounds: {minimum: [-1, -1], maximum: [2, 1]}
        }
      })
  ],
  [`${NETWORK}:addNetworkDisruptionRecipe`]: [
    ({graph, view, topology}) =>
      network.addNetworkDisruptionRecipe(graph, {
        search: {topology: topology(), startNodes: view('uint32', 2), maximumIterations: 2},
        rowCount: 2,
        edgeMask: view('uint32', 4),
        opportunityWeights: view('float32', 3),
        parameters: view('float32', 4)
      })
  ],
  [`${NETWORK}:addVisibilityGraphRecipe`]: [
    ({graph, view, points}) =>
      network.addVisibilityGraphRecipe(graph, {
        mode: 'csr',
        positions: points().positions,
        segments: view('float32x4', 4),
        maximumDistance: 10,
        edgeCapacity: 16
      })
  ],
  [`${TERRAIN}:addMeanRadiantTemperatureRecipe`]: (
    ['solar-irradiance', 'solar-shadow-mask', 'terrain-cast-shadow'] as const
  ).map(
    source =>
      ({graph}: Fixture) =>
        terrain.addMeanRadiantTemperatureRecipe(
          graph,
          createMeanRadiantTemperatureRecipeProps(graph, source)
        )
  )
};

const recipes = getGPUAnalysisOperatorCatalog().flatMap(
  ({package: packageName, exportName, forms}) => {
    const stages = forms?.recipeStages?.filter(
      ({appliesWhen}) => appliesWhen && appliesWhen !== 'always'
    );
    return stages?.length ? [{packageName, exportName, stages}] : [];
  }
);

it.each(recipes)('$packageName:$exportName can declare each conditional stage', ({
  packageName,
  exportName,
  stages
}) => {
  const witnesses = declarations[`${packageName}:${exportName}`];
  expect(witnesses).toBeDefined();
  const declared = new Set<(typeof stages)[number]>();
  const observers = stages.map(stage => {
    // Some stages expand into raw nodes instead of registering a producer with graph.add.
    const producer = ENTRY_POINTS[stage.package]?.[stage.exportName] as {
      prototype: Pick<GPUCommandNodeProducer, 'getCommandNodes'>;
    };
    return {stage, commands: vi.spyOn(producer.prototype, 'getCommandNodes')};
  });
  try {
    for (const declare of witnesses) {
      const fixture = createFixture();
      try {
        declare(fixture);
        for (const {stage, commands} of observers) {
          if (commands.mock.calls.some(([graph]) => graph === fixture.graph)) {
            declared.add(stage);
          }
          commands.mockClear();
        }
      } finally {
        fixture.destroy();
      }
    }
  } finally {
    for (const {commands} of observers) commands.mockRestore();
  }
  expect(declared).toEqual(new Set(stages));
});

it('reuses a caller-owned prepared join without declaring a join preparation stage', () => {
  const {graph, view, points, polygons, destroy} = createFixture();
  const geometry = polygons();
  const prepared = new spatial.GPUSpatialJoinPrepared({geometry, edgeSlabs: true});
  try {
    graph.add(prepared);
    const result = spatial.addZonalDistributionRecipe(graph, {
      source: {
        kind: 'points',
        join: {points: points(), polygons: geometry, prepared, candidateCapacity: 16}
      },
      values: view('float32', 4)
    });
    const join = result.contributors.find(
      contributor => contributor instanceof spatial.GPUPointInPolygonJoin
    );
    expect(join?.props.prepared).toBe(prepared);
    expect(result.contributors).not.toContain(prepared);
    expect(
      getGPUAnalysisOperatorForms({package: SPATIAL, exportName: 'addZonalDistributionRecipe'})
        ?.recipeStages
    ).toEqual([
      {
        package: SPATIAL,
        exportName: 'GPUPointInPolygonJoin',
        appliesWhen: "source.kind === 'points'"
      },
      {
        package: '@luma-contributors/analysis/dataframe-analysis',
        exportName: 'GPUGroupStatistics',
        appliesWhen: 'always'
      }
    ]);
  } finally {
    prepared.destroy();
    destroy();
  }
});
