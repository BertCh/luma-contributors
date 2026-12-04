// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUNetworkCirculation,
  GPUCapacitatedPMedian,
  GPUNetworkDeltaSteppingRouting,
  type GPUNetworkDeltaSteppingRoutingProps,
  GPUNetworkFlow,
  GPUNetworkLouvain,
  GPUNetworkPointRouting,
  GPUNetworkTimeRouting,
  GPUNetworkFacilityOptimization,
  GPUNetworkRationalAccess
} from '../../../src/gpu-network/network-optimization/index';
import {
  GPUTrafficAssignment,
  type GPUTrafficAssignmentProps
} from '../../../src/gpu-network/traffic-assignment/index';
import {
  GPUVehicleRelocation,
  GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT,
  GPU_VEHICLE_RELOCATION_MAXIMUM_VEHICLE_COUNT
} from '../../../src/gpu-network/index';
import {GPUTrajectoryKalman} from '../../../src/gpu-spatial-analysis/trajectory-estimation/index';
import {GPUTrajectoryRestriction} from '../../../src/gpu-spatial-analysis/trajectory-restriction/index';
import {GPUTrackSimilaritySearch} from '../../../src/gpu-spatial-analysis/track-similarity/index';
import type {KernelAuditCase} from './kernel-audit-context';

function createTrafficAssignmentAuditProps(
  {view}: import('./kernel-audit-context').KernelAuditContext,
  {edgeCount = 10, rowCount = 8, originCount = 3} = {}
): GPUTrafficAssignmentProps {
  return {
    topology: {
      offsets: view('uint32', 6),
      neighbors: view('uint32', edgeCount),
      weights: view('float32', edgeCount)
    },
    originNodes: view('uint32', originCount),
    origins: view('uint32', rowCount),
    destinations: view('uint32', rowCount),
    flows: view('float32', rowCount),
    maximumIterations: 8,
    maximumTieIterations: 4,
    localIterations: 32,
    maximumPathLength: 1024,
    output: {
      edgeVolumes: view('float32', edgeCount),
      totalLoadedDemand: view('float32', 1),
      unreachableDemand: view('float32', 1),
      unresolvedDemand: view('float32', 1),
      status: {
        complete: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        numericalOverflow: view('uint32', 1)
      }
    }
  };
}

export function createDeltaSteppingRoutingAuditProps(
  {view}: import('./kernel-audit-context').KernelAuditContext,
  nodeCount = 8,
  sourceCount = 2
): GPUNetworkDeltaSteppingRoutingProps {
  return {
    topology: {
      offsets: view('uint32', nodeCount + 1),
      neighbors: view('uint32', 12),
      weights: view('float32', 12)
    },
    sources: view('uint32', sourceCount),
    parameters: view('float32', 1),
    bucketCount: 16777216,
    maximumIterations: 2,
    output: {
      costs: view('float32', nodeCount * sourceCount),
      predecessorEdges: view('uint32', nodeCount * sourceCount),
      routingStatus: view('uint32', sourceCount),
      status: {
        complete: view('uint32', 1),
        converged: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  };
}

export const COVERAGE_NETWORK_MOVEMENT_CASES: readonly KernelAuditCase[] = [
  {
    exportName: 'GPUTrajectoryRestriction',
    name: 'pairwise temporal distance and bounded intervals',
    build: ({graph, view}) =>
      graph.add(
        new GPUTrajectoryRestriction({
          positions: view('float32x2', 1024),
          timestamps: view('float32', 1024),
          trackOffsets: view('uint32', 129),
          parameters: view('float32', 7),
          pairwiseTracks: [
            [0, 1],
            [2, 3]
          ],
          intervalsPerPair: 65536,
          geometryBoundary: 'open',
          timeBoundary: 'right-closed',
          output: {
            intervals: view('float32x2', 131072),
            positions: view('float32x4', 131072),
            status: view('uint32', 131072),
            relationships: view('uint32x4', 2)
          }
        })
      )
  },
  {
    exportName: 'GPUNetworkRationalAccess',
    name: 'fractional demand and absolute shifts',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkRationalAccess({
          demandMode: 'fractional',
          stepMode: 'absolute',
          costs: view('float32', 2048),
          demand: view('float32', 64),
          supply: view('float32', 32),
          parameters: view('float32', 6),
          output: {
            assignments: view('float32', 2048),
            scores: view('float32', 64),
            unservedDemand: view('float32', 64),
            summary: view('uint32', 4)
          }
        })
      )
  },
  {
    exportName: 'GPUNetworkFlow',
    name: 'exact integer objective words',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkFlow({
          nodeCount: 128,
          edges: view('uint32x2', 1024),
          capacities: view('uint32', 1024),
          costs: view('uint32', 1024),
          parameters: view('uint32', 3),
          output: {
            flow: view('uint32', 1024),
            cut: view('uint32', 128),
            summary: view('uint32', 8),
            exactCost: view('uint32x2', 1)
          }
        })
      )
  },
  {
    exportName: 'GPUNetworkFlow',
    name: 'parallel path decomposition above reference limits with all path status ports',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkFlow({
          nodeCount: 130,
          solver: 'parallel',
          maximumAugmentations: 2,
          maximumRelaxationRounds: 8,
          pathDecomposition: {maximumIterations: 2, maximumSearchDepth: 5},
          edges: view('uint32x2', 1025),
          capacities: view('uint32', 1025),
          costs: view('uint32', 1025),
          parameters: view('uint32', 3),
          output: {
            flow: view('uint32', 1025),
            cut: view('uint32', 130),
            summary: view('uint32', 8),
            exactCost: view('uint32x2', 1),
            paths: {
              edgeRows: view('uint32', 1025 * 129),
              lengths: view('uint32', 1025),
              volumes: view('uint32', 1025),
              status: {
                count: view('uint32', 1),
                requiredCount: view('uint32', 1),
                overflow: view('uint32', 1),
                invalidCount: view('uint32', 1),
                converged: view('uint32', 1),
                iterationLimitReached: view('uint32', 1),
                iterationCount: view('uint32', 1)
              }
            }
          }
        })
      )
  },
  {
    exportName: 'GPUNetworkCirculation',
    name: 'maximum original edges and iterations with signed costs and lower bounds',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkCirculation({
          nodeCount: 128,
          edges: view('uint32x2', 1024),
          capacities: view('uint32', 1024),
          costs: view('sint32', 1024),
          lowerBounds: view('uint32', 1024),
          maximumIterations: 256,
          output: {
            flow: view('uint32', 1024),
            exactCost: view('uint32x2', 1),
            validity: view('uint32', 1),
            status: {
              complete: view('uint32', 1),
              converged: view('uint32', 1),
              invalidCount: view('uint32', 1),
              iterationCount: view('uint32', 1),
              iterationLimitReached: view('uint32', 1)
            }
          }
        })
      )
  },
  {
    exportName: 'GPUTrafficAssignment',
    name: 'diamond dimensions with three origin searches and all status ports',
    build: context =>
      context.graph.add(new GPUTrafficAssignment(createTrafficAssignmentAuditProps(context)))
  },
  {
    exportName: 'GPUTrafficAssignment',
    name: 'empty demand on a network with edges',
    build: context =>
      context.graph.add(
        new GPUTrafficAssignment(
          createTrafficAssignmentAuditProps(context, {rowCount: 0, originCount: 0})
        )
      )
  },
  {
    exportName: 'GPUTrafficAssignment',
    name: 'demand on a network with no edges',
    build: context =>
      context.graph.add(
        new GPUTrafficAssignment(createTrafficAssignmentAuditProps(context, {edgeCount: 0}))
      )
  },
  {
    exportName: 'GPUTrafficAssignment',
    name: 'path length above the maximum',
    build: context =>
      context.graph.add(
        context.construct(GPUTrafficAssignment, {
          ...createTrafficAssignmentAuditProps(context),
          maximumPathLength: 1025
        })
      )
  },
  {
    exportName: 'GPUNetworkLouvain',
    name: 'directed seeded modularity',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkLouvain({
          nodeCount: 32,
          directed: true,
          seed: 0xffffffff,
          weights: view('float32', 1024),
          parameters: view('float32', 2),
          output: {
            communities: view('uint32', 32),
            objectiveTrace: view('float32', 129),
            summary: view('uint32', 4)
          }
        })
      )
  },
  {
    exportName: 'GPUNetworkTimeRouting',
    name: '256 samples per transition, FIFO waiting',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkTimeRouting({
          stateVertices: view('uint32', 256),
          transitions: view('uint32x2', 4096),
          costs: view('float32x2', 4096 * 256),
          costModel: 'piecewise-arrival',
          samplesPerTransition: 256,
          waitingPolicy: 'wait-until-first-sample',
          endpoints: view('uint32', 2),
          departure: view('float32', 1),
          output: {
            arrivals: view('float32', 256),
            predecessorTransitions: view('uint32', 256),
            summary: view('uint32', 4)
          }
        })
      )
  },
  {
    exportName: 'GPUTrajectoryKalman',
    name: 'full correlated covariance and pivoted RTS',
    build: ({graph, view}) =>
      graph.add(
        new GPUTrajectoryKalman({
          covarianceMode: 'full',
          positions: view('float32x2', 1024),
          timestamps: view('float32', 1024),
          trackOffsets: view('uint32', 129),
          parameters: view('float32', 10),
          output: {
            filteredState: view('float32x4', 1024),
            filteredCovariance: view('float32x4', 4096),
            smoothedState: view('float32x4', 1024),
            smoothedCovariance: view('float32x4', 4096),
            status: view('uint32', 1024)
          }
        })
      )
  },
  {
    exportName: 'GPUTrajectoryRestriction',
    name: '128 polygon vertices,256 slots,open/half-open,merged compaction',
    build: ({graph, view}) =>
      graph.add(
        new GPUTrajectoryRestriction({
          positions: view('float32x2', 1024),
          timestamps: view('float32', 1024),
          trackOffsets: view('uint32', 129),
          parameters: view('float32', 263),
          polygonRingVertexCounts: [64, 64],
          intervalsPerSegment: 256,
          geometryBoundary: 'open',
          timeBoundary: 'left-closed',
          mergeIntervals: true,
          output: {
            intervals: view('float32x2', 262144),
            positions: view('float32x4', 262144),
            status: view('uint32', 262144),
            relationships: view('uint32x4', 128),
            compactIntervals: view('float32x2', 1024),
            compactPositions: view('float32x4', 1024),
            compactSources: view('uint32x2', 1024),
            compactStatus: view('uint32', 1024),
            compactSummary: view('uint32', 3)
          }
        })
      )
  },
  {
    exportName: 'GPUTrackSimilaritySearch',
    name: 'bounded survivor compaction and exact top1024',
    build: ({graph, view}) =>
      graph.add(
        new GPUTrackSimilaritySearch({
          linesA: {
            kind: 'lines',
            positions: view('float32x2', 1024),
            lineOffsets: view('uint32', 129)
          },
          pairA: view('uint32', 4096),
          pairB: view('uint32', 4096),
          threshold: view('float32', 1),
          metric: 'frechet',
          survivorCapacity: 1024,
          topK: 1024,
          output: {
            distance: view('float32', 4096),
            lowerBound: view('float32', 4096),
            matched: view('uint32', 4096),
            status: view('uint32', 4096),
            survivorSummary: view('uint32', 3),
            topKIndices: view('uint32', 131072),
            topKSummary: view('uint32x2', 128)
          }
        })
      )
  },
  ...[false, true].map(
    (costs): KernelAuditCase => ({
      exportName: 'GPUNetworkFlow',
      name: `128 nodes,1024 edges,65536 augmentations,costs=${costs}`,
      build: ({graph, view}) =>
        graph.add(
          new GPUNetworkFlow({
            nodeCount: 128,
            maximumAugmentations: 65536,
            edges: view('uint32x2', 1024),
            capacities: view('uint32', 1024),
            costs: costs ? view('uint32', 1024) : undefined,
            parameters: view('uint32', 3),
            output: {
              flow: view('uint32', 1024),
              cut: view('uint32', 128),
              summary: view('uint32', 8)
            }
          })
        )
    })
  ),
  {
    exportName: 'GPUNetworkLouvain',
    name: '32 vertices,32 levels,64 iterations',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkLouvain({
          nodeCount: 32,
          maximumLevels: 32,
          maximumIterations: 64,
          weights: view('float32', 1024),
          parameters: view('float32', 2),
          output: {
            communities: view('uint32', 32),
            objectiveTrace: view('float32', 2049),
            summary: view('uint32', 4)
          }
        })
      )
  },
  {
    exportName: 'GPUNetworkPointRouting',
    name: 'reference 128 edges,4096 turns,binding-limited queries,65536 relaxations',
    build: ({graph, view, maximumRows}) => {
      const queryCount = maximumRows(128 * 4);
      graph.add(
        new GPUNetworkPointRouting({
          mode: 'reference',
          maximumRelaxations: 65536,
          costs: view('float32', 128),
          turns: view('uint32x2', 4096),
          queries: view('uint32x2', queryCount),
          fractions: view('float32x2', queryCount),
          output: {
            costs: view('float32', queryCount),
            status: view('uint32', queryCount),
            predecessorEdges: view('uint32', queryCount * 128)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUNetworkPointRouting',
    name: 'scalable 128 edges,4096 turns,one query,1024 relaxations',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkPointRouting({
          mode: 'scalable',
          maximumRelaxations: 1024,
          costs: view('float32', 128),
          turns: view('uint32x2', 4096),
          queries: view('uint32x2', 1),
          fractions: view('float32x2', 1),
          output: {
            costs: view('float32', 1),
            status: view('uint32', 1),
            predecessorEdges: view('uint32', 128)
          }
        })
      )
  },
  {
    exportName: 'GPUNetworkDeltaSteppingRouting',
    name: 'two independent sources and all aggregate status ports',
    build: context =>
      context.graph.add(
        context.construct(
          GPUNetworkDeltaSteppingRouting,
          createDeltaSteppingRoutingAuditProps(context)
        )
      )
  },
  {
    exportName: 'GPUNetworkDeltaSteppingRouting',
    name: 'bucket count above the maximum',
    build: context =>
      context.graph.add(
        context.construct(GPUNetworkDeltaSteppingRouting, {
          ...createDeltaSteppingRoutingAuditProps(context),
          bucketCount: 16777217
        })
      )
  },
  {
    exportName: 'GPUNetworkDeltaSteppingRouting',
    name: 'iteration budget above the maximum',
    build: context =>
      context.graph.add(
        context.construct(GPUNetworkDeltaSteppingRouting, {
          ...createDeltaSteppingRoutingAuditProps(context),
          maximumIterations: 1025
        })
      )
  },
  {
    exportName: 'GPUNetworkDeltaSteppingRouting',
    name: 'label scratch above the core storage binding limit',
    build: context =>
      context.graph.add(
        context.construct(
          GPUNetworkDeltaSteppingRouting,
          createDeltaSteppingRoutingAuditProps(context, context.maximumRows(16) + 1, 1)
        )
      )
  },
  ...[
    {
      name: 'maximum stops and vehicles with reverse matrix and both certificates',
      stopCount: GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT,
      vehicleCount: GPU_VEHICLE_RELOCATION_MAXIMUM_VEHICLE_COUNT,
      withCertificates: true
    },
    {
      name: 'minimum stops and one vehicle with forward matrix',
      stopCount: 2,
      vehicleCount: 1,
      withCertificates: false
    },
    {
      name: 'matrix rows above the maximum',
      stopCount: GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT + 1,
      vehicleCount: GPU_VEHICLE_RELOCATION_MAXIMUM_VEHICLE_COUNT,
      withCertificates: false
    },
    {
      name: 'vehicles above the maximum',
      stopCount: GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT,
      vehicleCount: GPU_VEHICLE_RELOCATION_MAXIMUM_VEHICLE_COUNT + 1,
      withCertificates: false
    }
  ].map(
    ({name, stopCount, vehicleCount, withCertificates}): KernelAuditCase => ({
      exportName: 'GPUVehicleRelocation',
      name,
      build: ({graph, view, construct}) => {
        const customerCount = stopCount - 1;
        const candidateCount = customerCount * (customerCount + vehicleCount);
        graph.add(
          construct(GPUVehicleRelocation, {
            matrix: {
              values: view('float32', stopCount * stopCount),
              startNodes: view('uint32', stopCount),
              targetNodes: view('uint32', stopCount),
              rowCount: stopCount,
              columnCount: stopCount,
              startsPerRow: 1,
              direction: withCertificates ? 'target-to-start' : 'start-to-target',
              ...(withCertificates && {
                converged: view('uint32', 1),
                sourceComplete: view('uint32', 1),
                costLimit: view('float32', 1)
              })
            },
            customerRows: view('uint32', customerCount),
            routeOffsets: view('uint32', vehicleCount + 1),
            vehicleCapacities: view('uint32', vehicleCount),
            customerDemands: view('uint32', customerCount),
            output: {
              customerRows: view('uint32', customerCount),
              routeOffsets: view('uint32', vehicleCount + 1),
              routeLoads: view('uint32', vehicleCount),
              cost: view('float32', 1),
              selectedMove: view('uint32', 1),
              validity: view('uint32', 1),
              candidateDelta: view('float32', candidateCount),
              candidateValidity: view('uint32', candidateCount),
              status: {complete: view('uint32', 1), code: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUNetworkTimeRouting',
    name: '256 states,4096 transitions,65536 relaxations',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkTimeRouting({
          maximumRelaxations: 65536,
          stateVertices: view('uint32', 256),
          transitions: view('uint32x2', 4096),
          costs: view('float32x2', 4096),
          endpoints: view('uint32', 2),
          departure: view('float32', 1),
          output: {
            arrivals: view('float32', 256),
            predecessorTransitions: view('uint32', 256),
            summary: view('uint32', 4)
          }
        })
      )
  },
  ...(['time-windows', 'transit-timetable'] as const).map(
    (kind): KernelAuditCase => ({
      exportName: 'GPUNetworkTimeRouting',
      name: `256 states,4096 transitions,65536 sweeps,${kind},all destinations`,
      build: ({graph, view}) =>
        graph.add(
          new GPUNetworkTimeRouting({
            schedule: {
              kind,
              temporalContext: {
                unit: 'second',
                encoding: 'float32-relative',
                epoch: 0n,
                axis: {kind: 'irregular'}
              },
              maximumIterations: 65536
            },
            stateVertices: view('uint32', 256),
            transitions: view('uint32x2', 4096),
            costs: view('float32x2', kind === 'time-windows' ? 8192 : 4096),
            endpoints: view('uint32', 2),
            departure: view('float32', 1),
            output: {
              arrivals: view('float32', 256),
              elapsedTimes: view('float32', 256),
              predecessorTransitions: view('uint32', 256),
              summary: view('uint32', 4),
              status: {
                invalidCount: view('uint32', 1),
                converged: view('uint32', 1),
                iterationCount: view('uint32', 1),
                iterationLimitReached: view('uint32', 1)
              }
            }
          })
        )
    })
  ),
  ...(['backup-coverage', 'p-dispersion', 'capacitated-p-median'] as const).map(
    (operation): KernelAuditCase => ({
      exportName: 'GPUNetworkFacilityOptimization',
      name: `16 facilities,maximal bounded ${operation}`,
      build: ({graph, view}) => {
        const demandCount = operation === 'capacitated-p-median' ? 5 : 64;
        graph.add(
          new GPUNetworkFacilityOptimization({
            operation,
            facilityCount: 16,
            selectCount: operation === 'backup-coverage' ? undefined : 16,
            maximumCandidates: 1048576,
            costs: view('float32', 16 * (operation === 'p-dispersion' ? 16 : demandCount)),
            demand: view('float32', demandCount),
            capacities: view('float32', 16),
            threshold: view('float32', 1),
            output: {
              selectedFacilities: view('uint32', 16),
              assignments: view('uint32', demandCount),
              objective: view('float32', 1),
              summary: view('uint32', 4)
            }
          })
        );
      }
    })
  ),
  ...([false, true] as const).map(
    (fixed): KernelAuditCase => ({
      exportName: 'GPUCapacitatedPMedian',
      name: fixed
        ? '59 demand rows,8 fixed sites from 16 candidates with cost and unsplit witnesses'
        : '59 demand rows,16 candidate facilities,32 joint rounds with cost and unsplit witnesses',
      build: ({graph, view}) => {
        const demandCount = 59;
        const facilityCount = 16;
        const pairCount = demandCount * facilityCount;
        const word = () => view('uint32', 1);
        graph.add(
          new GPUCapacitatedPMedian({
            selectCount: 8,
            costs: view('uint32', pairCount),
            demand: view('uint32', demandCount),
            capacities: view('uint32', facilityCount),
            fixedFacilities: fixed ? view('uint32', facilityCount) : undefined,
            unsplitAssignments: view('uint32', demandCount),
            costsComplete: word(),
            costLimit: view('float32', 1),
            maximumIterations: 32,
            transport: {maximumIterations: 256},
            output: {
              selectedFacilities: view('uint32', facilityCount),
              allocation: view('uint32', pairCount),
              objective: word(),
              lowerBound: word(),
              optimalityGap: word(),
              unsplit: {objective: word(), optimalityGap: word()},
              status: {
                complete: word(),
                invalidCount: word(),
                iterationCount: word(),
                converged: word(),
                iterationLimitReached: word(),
                approximation: word(),
                inputIncomplete: word()
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUNetworkRationalAccess',
    name: '64 origins,32 facilities,4096 cycles and initial limiting',
    build: ({graph, view}) =>
      graph.add(
        new GPUNetworkRationalAccess({
          costs: view('float32', 2048),
          demand: view('float32', 64),
          supply: view('float32', 32),
          parameters: view('float32', 6),
          maximumCycles: 4096,
          initialLimitCycles: 4096,
          output: {
            assignments: view('float32', 2048),
            scores: view('float32', 64),
            unservedDemand: view('float32', 64),
            summary: view('uint32', 4)
          }
        })
      )
  },
  {
    exportName: 'GPUTrajectoryKalman',
    name: 'binding-limited observations,filter and smoother',
    build: ({graph, view, maximumRows}) => {
      // Metadata stores four header words plus four words per observation.
      const observationCount = maximumRows(16) - 1;
      graph.add(
        new GPUTrajectoryKalman({
          positions: view('float32x2', observationCount),
          timestamps: view('float32', observationCount),
          trackOffsets: view('uint32', 2),
          parameters: view('float32', 4),
          output: {
            filteredState: view('float32x4', observationCount),
            filteredCovariance: view('float32x4', observationCount),
            smoothedState: view('float32x4', observationCount),
            smoothedCovariance: view('float32x4', observationCount),
            status: view('uint32', observationCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUTrajectoryRestriction',
    name: 'binding-limited observations,all interval and relationship outputs',
    build: ({graph, view, maximumRows}) => {
      const observationCount = maximumRows(16);
      graph.add(
        new GPUTrajectoryRestriction({
          positions: view('float32x2', observationCount),
          timestamps: view('float32', observationCount),
          trackOffsets: view('uint32', 2),
          parameters: view('float32', 7),
          output: {
            positions: view('float32x4', observationCount),
            intervals: view('float32x2', observationCount),
            status: view('uint32', observationCount),
            relationships: view('uint32x4', 1)
          }
        })
      );
    }
  },
  ...(['dynamic-time-warping', 'frechet', 'longest-common-subsequence'] as const).map(
    (metric): KernelAuditCase => ({
      exportName: 'GPUTrackSimilaritySearch',
      name: `${metric},2048 DP columns,binding-limited pair scratch,maximal bands`,
      build: ({graph, view, maximumRows}) => {
        const pairCount = maximumRows(2048 * 4);
        const subsequence = metric === 'longest-common-subsequence';
        graph.add(
          new GPUTrackSimilaritySearch({
            metric,
            maximumFrechetVertexCount: 2048,
            dynamicTimeWarpingBandRadius: 2 ** 30,
            lcssBandRadius: 2 ** 30,
            lcssTolerance: 1000,
            linesA: {
              kind: 'lines',
              positions: view('float32x2', 4096),
              lineOffsets: view('uint32', 3)
            },
            linesB: {
              kind: 'lines',
              positions: view('float32x2', 4096),
              lineOffsets: view('uint32', 3)
            },
            pairA: view('uint32', pairCount),
            pairB: view('uint32', pairCount),
            threshold: view('float32', 1),
            output: {
              distance: subsequence ? undefined : view('float32', pairCount),
              lowerBound: subsequence ? undefined : view('float32', pairCount),
              similarity: subsequence ? view('float32', pairCount) : undefined,
              upperBound: subsequence ? view('float32', pairCount) : undefined,
              matched: view('uint32', pairCount),
              status: view('uint32', pairCount)
            }
          })
        );
      }
    })
  )
];
