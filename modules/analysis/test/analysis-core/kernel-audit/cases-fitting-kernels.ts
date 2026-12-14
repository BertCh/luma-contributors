// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {Buffer} from '@luma.gl/core';

import {
  getAnalysisMaximumRowCount,
  getGPUDenseNetworkControlValues,
  getGPUDenseNetworkLayout,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_CELL_COUNT,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_ITERATION_COUNT,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_STEP_COUNT,
  GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,
  GPUAdaptiveTimeStep,
  GPUActiveSet,
  GPUActiveSetPropagation,
  GPUAdamStep,
  GPUCertifiedDecision,
  GPUCounterRandomStream,
  GPUEnsembleCMAES,
  GPUEnsembleCMAESBatch,
  GPUDenseNetwork,
  GPUDirtyRegionInvalidation,
  GPU_DIRTY_REGION_TILE_SIZE,
  GPUEnsembleKalmanFilter,
  GPUFittingCoordinateEncoder,
  GPUFittingGradientSums,
  GPUFittingMinibatchOrder,
  GPUMultilevelMonteCarlo,
  MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS,
  MAXIMUM_ACTIVE_SET_ROW_COUNT,
  GPUScenarioEnsemble,
  MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT,
  MAXIMUM_MULTILEVEL_MONTE_CARLO_LEVEL_COUNT,
  MAXIMUM_MULTILEVEL_MONTE_CARLO_SAMPLE_COUNT,
  MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT,
  MAXIMUM_ENSEMBLE_KALMAN_ITERATIONS,
  MAXIMUM_ENSEMBLE_KALMAN_MEMBER_COUNT,
  MAXIMUM_ENSEMBLE_KALMAN_OBSERVATION_COUNT,
  GPUParticleFilterLocalization,
  MAXIMUM_PARTICLE_LOCALIZATION_COUNT,
  type GPUParticleFilterLocalizationObservation,
  type GPUParticleFilterLocalizationProps,
  MAXIMUM_CERTIFIED_DECISION_ROW_COUNT,
  type GPUCertifiedDecisionKind,
  type GPUDenseNetworkLayer
} from '../../../src/analysis-core/index';
import {createSearchFixture, getLossModel} from '../cma-es/ensemble-cma-es-fixture';
import {POSE_LEAST_SQUARES_AUDIT_CASES} from '../pose-least-squares/pose-least-squares-kernel-audit';
import {createScenarioFixture} from '../scenario-ensemble/scenario-ensemble-fixture';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function createParticleLocalizationAuditProps(
  {view}: KernelAuditContext,
  observation: GPUParticleFilterLocalizationObservation,
  particleCount = MAXIMUM_PARTICLE_LOCALIZATION_COUNT
): GPUParticleFilterLocalizationProps {
  return {
    particleCount,
    observation,
    poses: view('float32x3', particleCount),
    weights: view('float32', particleCount),
    parameters: view('float32', 7),
    randomKey: view('uint32', 3),
    output: {
      poses: view('float32x3', particleCount),
      weights: view('float32', particleCount),
      posteriorWeights: view('float32', particleCount),
      validity: view('uint32', particleCount),
      ancestorIds: view('uint32', particleCount),
      estimate: view('float32x3', 1),
      effectiveSampleSize: view('float32', 1),
      resampled: view('uint32', 1),
      status: {
        approximation: view('uint32', 1),
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        unresolvedCount: view('uint32', 1)
      }
    }
  };
}

function createParticleLocalizationOccupancyAuditObservation(
  {view}: KernelAuditContext,
  width = 4096,
  height = 4096
): GPUParticleFilterLocalizationObservation {
  const cellCount = width * height;
  return {
    kind: 'occupancy',
    grid: {width, height, affine: [0, -2, 12, 2, 0, 20], pixelInterpretation: 'point'},
    band: {
      id: 'occupancy',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount),
      noDataValue: -9999
    }
  };
}
function createCertifiedDecisionAuditProps(
  {view}: KernelAuditContext,
  kind: GPUCertifiedDecisionKind,
  wordsPerRow: number,
  rowCount: number,
  capacity = rowCount
) {
  return {
    kind,
    parameters: view('uint32', wordsPerRow * rowCount),
    output: {
      decisions: view('sint32', rowCount),
      uncertain: {
        ids: view('uint32', capacity),
        status: {
          count: view('uint32', 1),
          requiredCount: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      },
      status: {unresolvedCount: view('uint32', 1), complete: view('uint32', 1)}
    }
  };
}

/** Caller-owned persistent Adam state, every status present. */
export function createAdamAuditProps(
  {view}: KernelAuditContext,
  parameterCount = 100_000,
  maximumIterations = 10_000
) {
  return {
    gradients: view('float32', parameterCount),
    loss: view('float32', 1),
    parameters: view('float32', 6),
    maximumIterations,
    output: {
      weights: view('float32', parameterCount),
      firstMoment: view('float32', parameterCount),
      secondMoment: view('float32', parameterCount),
      lossHistory: view('float32', maximumIterations + 1),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  };
}

/** Maximal compatible shapes, including default WebGPU binding/work limits. */
export const FITTING_KERNEL_AUDIT_CASES: KernelAuditCase[] = [
  ...POSE_LEAST_SQUARES_AUDIT_CASES,
  ...(['letkf', 'stochastic'] as const).map(
    (method): KernelAuditCase => ({
      exportName: 'GPUEnsembleKalmanFilter',
      name: `${method} at the core storage binding limit with maximum members and observations`,
      build: ({device, graph, view}) => {
        const memberCount = MAXIMUM_ENSEMBLE_KALMAN_MEMBER_COUNT;
        const observationCount = MAXIMUM_ENSEMBLE_KALMAN_OBSERVATION_COUNT;
        const width = Math.min(
          MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT,
          getAnalysisMaximumRowCount(device.limits, memberCount * Float32Array.BYTES_PER_ELEMENT)
        );
        graph.add(
          new GPUEnsembleKalmanFilter({
            method,
            width,
            height: 1,
            memberCount,
            maximumIterations: method === 'letkf' ? MAXIMUM_ENSEMBLE_KALMAN_ITERATIONS : undefined,
            background: view('float32', width * memberCount),
            observations: {
              cellRows: view('uint32', observationCount),
              values: view('float32x2', observationCount),
              mask: view('uint32', observationCount)
            },
            perturbations:
              method === 'stochastic' ? view('float32', observationCount * memberCount) : undefined,
            parameters: view('float32', 2),
            output: {
              values: view('float32', width * memberCount),
              validity: view('uint32', width),
              status: {
                approximation: view('uint32', 1),
                complete: view('uint32', 1),
                converged: view('uint32', 1),
                invalidCount: view('uint32', 1),
                iterationCount: view('uint32', 1),
                iterationLimitReached: view('uint32', 1),
                unresolvedCount: view('uint32', 1)
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUParticleFilterLocalization',
    name: 'maximum particles and occupancy cells with validity and no-data',
    build: context => {
      const observation = createParticleLocalizationOccupancyAuditObservation(context);
      const props = createParticleLocalizationAuditProps(context, observation);
      context.graph.add(new GPUParticleFilterLocalization(props));
    }
  },
  {
    exportName: 'GPUParticleFilterLocalization',
    name: 'maximum particles with double-single landmark range scoring',
    build: context => {
      const observation = {kind: 'range', values: context.view('float32x4', 1)} as const;
      const props = createParticleLocalizationAuditProps(context, observation);
      context.graph.add(new GPUParticleFilterLocalization(props));
    }
  },
  {
    exportName: 'GPUParticleFilterLocalization',
    name: 'particle count above the maximum',
    build: context => {
      const observation = {kind: 'range', values: context.view('float32x4', 1)} as const;
      const props = createParticleLocalizationAuditProps(
        context,
        observation,
        MAXIMUM_PARTICLE_LOCALIZATION_COUNT + 1
      );
      context.construct(GPUParticleFilterLocalization, props);
    }
  },
  {
    exportName: 'GPUParticleFilterLocalization',
    name: 'occupancy cell count above the maximum',
    build: context => {
      // Both axes are in range and their product is 2^24 + 1.
      const observation = createParticleLocalizationOccupancyAuditObservation(context, 97, 172_961);
      const props = createParticleLocalizationAuditProps(context, observation);
      context.construct(GPUParticleFilterLocalization, props);
    }
  },
  {
    exportName: 'GPUEnsembleCMAESBatch',
    name: '256-score clear and forward evaluation with 100 parameters',
    build: ({graph, view}) =>
      graph.add(
        new GPUEnsembleCMAESBatch({
          parameterCount: 100,
          populationSize: 256,
          parameters: view('float32', 256 * 100),
          seed: view('uint32', 1),
          scores: view('float32', 256),
          maximumModelCommandNodes: 1,
          addModelNodes: getLossModel(
            'scores[scoresOffset + index] = abs(parameters[base]) + f32(seed[seedOffset] & 1u);'
          )
        })
      )
  },
  {
    exportName: 'GPUEnsembleCMAES',
    name: 'graph form clears a full hosted population',
    build: ({device, graph}) => {
      const {props} = createSearchFixture(device, Array(100).fill(0), 256);
      graph.add(new GPUEnsembleCMAES({...props, maximumIterations: 4096}));
    }
  },
  {
    exportName: 'GPUAdaptiveTimeStep',
    name: 'maximum cells, trial slots, accepted steps and retries with all status views',
    build: ({graph, view}) => {
      const cellCount = GPU_ADAPTIVE_TIME_STEP_MAXIMUM_CELL_COUNT;
      const maximumSteps = GPU_ADAPTIVE_TIME_STEP_MAXIMUM_STEP_COUNT;
      graph.add(
        new GPUAdaptiveTimeStep({
          initialValues: view('float32', cellCount),
          parameters: view('float32', GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH),
          maximumSteps,
          maximumIterations: GPU_ADAPTIVE_TIME_STEP_MAXIMUM_ITERATION_COUNT,
          maximumRetries: GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT,
          output: {
            values: view('float32', cellCount),
            acceptedTimeSteps: view('float32', maximumSteps),
            status: {
              stepCount: view('uint32', 1),
              rejectionCount: view('uint32', 1),
              iterationCount: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              retryLimitReached: view('uint32', 1),
              validity: view('uint32', 1),
              approximation: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUActiveSet',
    name: 'maximum mask, truncated prefix and indirect dispatch record',
    build: ({graph, view}) => {
      const producer = new GPUActiveSet({
        mask: view('uint32', MAXIMUM_ACTIVE_SET_ROW_COUNT),
        workgroupSize: 64,
        output: {
          ids: view('uint32', MAXIMUM_ACTIVE_SET_ROW_COUNT - 1),
          status: {
            count: view('uint32', 1),
            requiredCount: view('uint32', 1),
            overflow: view('uint32', 1)
          }
        }
      });
      graph.add(producer);
      graph.add(producer.getDispatch(graph).updateNode);
    }
  },
  {
    exportName: 'GPUActiveSetPropagation',
    name: 'maximum adaptive frontier, budget and per-round counts',
    build: ({graph, view}) =>
      graph.add(
        new GPUActiveSetPropagation({
          grid: {width: 1024, height: 1024},
          mask: view('uint32', MAXIMUM_ACTIVE_SET_ROW_COUNT),
          seedMask: view('uint32', MAXIMUM_ACTIVE_SET_ROW_COUNT),
          dispatchMode: 'adaptive',
          maximumIterations: MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS,
          output: {
            arrivalIterations: view('uint32', MAXIMUM_ACTIVE_SET_ROW_COUNT),
            activeCounts: view('uint32', MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS),
            status: {
              iterationCount: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              activeCellCount: view('uint32', 1),
              processedCellCount: view('uint32', 1),
              wholeGridIterationCount: view('uint32', 1)
            }
          }
        })
      )
  },
  ...(
    [
      ['orientation', 6],
      ['incircle', 8],
      ['threshold', 4]
    ] as const
  ).map(
    ([kind, wordsPerRow]): KernelAuditCase => ({
      exportName: 'GPUCertifiedDecision',
      name: `maximum ${kind} rows and fallback IDs`,
      build: context =>
        context.graph.add(
          new GPUCertifiedDecision(
            createCertifiedDecisionAuditProps(
              context,
              kind,
              wordsPerRow,
              MAXIMUM_CERTIFIED_DECISION_ROW_COUNT
            )
          )
        )
    })
  ),
  {
    exportName: 'GPUCertifiedDecision',
    name: 'empty batch writes all status words',
    build: context =>
      context.graph.add(
        new GPUCertifiedDecision(createCertifiedDecisionAuditProps(context, 'threshold', 4, 0))
      )
  },
  {
    exportName: 'GPUCertifiedDecision',
    name: 'nonempty batch with no fallback ID capacity',
    build: context =>
      context.graph.add(
        new GPUCertifiedDecision(createCertifiedDecisionAuditProps(context, 'threshold', 4, 3, 0))
      )
  },
  {
    exportName: 'GPUCertifiedDecision',
    name: 'threshold rows above the maximum',
    build: context => {
      const props = createCertifiedDecisionAuditProps(
        context,
        'threshold',
        4,
        MAXIMUM_CERTIFIED_DECISION_ROW_COUNT + 1,
        0
      );
      context.construct(GPUCertifiedDecision, props);
    }
  },
  ...[
    {rowCount: MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT, name: 'maximum packed key rows'},
    {rowCount: 0, name: 'empty stream writes status only'}
  ].map(
    ({rowCount, name}): KernelAuditCase => ({
      exportName: 'GPUCounterRandomStream',
      name,
      build: ({graph, view}) =>
        graph.add(
          new GPUCounterRandomStream({
            keys: view('uint32x4', rowCount),
            parameters: view('uint32', 1),
            output: {
              uint32: view('uint32', rowCount),
              uniform: view('float32', rowCount),
              normal: view('float32', rowCount),
              exponential: view('float32', rowCount),
              status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
            }
          })
        )
    })
  ),
  {
    exportName: 'GPUScenarioEnsemble',
    name: 'packed tail batch with validity, thresholds and percentiles',
    build: ({device, graph, construct}) => {
      const scenariosPerBatch = 2;
      const {props} = createScenarioFixture(device, scenariosPerBatch, true, true);
      const length = scenariosPerBatch * props.cellCount;
      const mask = device.createBuffer({
        data: new Uint32Array(length).fill(1),
        usage: Buffer.STORAGE | Buffer.COPY_SRC
      });
      graph.add(
        construct(GPUScenarioEnsemble, {
          ...props,
          shared: {mask: {format: 'uint32', length, buffer: mask}},
          // The nested adapter compiles on the declaring device. Use copies here so the null
          // device can compile it while the audit records the contributor's fold shaders.
          addModelNodes: ({state, shared, output}) => {
            if (!output.validity) throw new Error('Scenario audit requires output.validity');
            const copies = [
              {source: state['height'], destination: output.values},
              {source: shared['mask'], destination: output.validity}
            ];
            return [
              {
                type: 'copy',
                id: 'copy-scenario-results',
                resources: copies.flatMap(({source, destination}) => [
                  {buffer: source, usage: 'copy-source' as const},
                  {buffer: destination, usage: 'copy-destination' as const}
                ]),
                compile: () => ({
                  encode: ({commandEncoder, getBuffer}) => {
                    for (const {source, destination} of copies) {
                      commandEncoder.copyBufferToBuffer({
                        sourceBuffer: getBuffer(source),
                        sourceOffset: source.byteOffset,
                        destinationBuffer: getBuffer(destination),
                        destinationOffset: destination.byteOffset,
                        size: length * Uint32Array.BYTES_PER_ELEMENT
                      });
                    }
                  }
                })
              } satisfies GPUCommandGraphCopyNode
            ];
          }
        })
      );
    }
  },
  ...(
    [
      ['multilevel', 'maximum level and sample capacities'],
      ['control-variate', 'maximum sample capacity with bound model parameters']
    ] as const
  ).map(
    ([method, name]): KernelAuditCase => ({
      exportName: 'GPUMultilevelMonteCarlo',
      name,
      build: ({graph, view}) => {
        const controlVariate = method === 'control-variate';
        const levelCount = controlVariate ? 2 : MAXIMUM_MULTILEVEL_MONTE_CARLO_LEVEL_COUNT;
        const termCount = controlVariate ? 1 : levelCount;
        graph.add(
          new GPUMultilevelMonteCarlo({
            method,
            levelCount,
            pilotSampleCount: MAXIMUM_MULTILEVEL_MONTE_CARLO_SAMPLE_COUNT,
            maximumSampleCount: MAXIMUM_MULTILEVEL_MONTE_CARLO_SAMPLE_COUNT,
            modelWGSL: /* wgsl */ `
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let draw = counterRandomUniform(multilevelMonteCarloRandomKey(key, 0u, 0u));
  return f32(level) + draw${controlVariate ? ' * readMultilevelMonteCarloModelParameter(level)' : ''};
}`,
            parameters: view('uint32', 4 + levelCount),
            modelParameters: controlVariate ? view('float32', levelCount) : undefined,
            output: {
              mean: view('float32', termCount),
              variance: view('float32', termCount),
              pilotVariance: view('float32', termCount),
              sampleCount: view('uint32', termCount),
              estimate: view('float32', 1),
              estimatedMSE: view('float32', 1),
              estimatedCost: view('float32', 1),
              controlCoefficient: view('float32', 1),
              validity: view('uint32', 1),
              status: {invalidCount: view('uint32', 1), approximation: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUDirtyRegionInvalidation',
    name: 'two-stage indirect replay with a nonzero radius and partial edge tiles',
    build: ({graph, view}) => {
      const width = 19;
      const height = 17;
      const cellCount = width * height;
      const tileCount =
        Math.ceil(width / GPU_DIRTY_REGION_TILE_SIZE) *
        Math.ceil(height / GPU_DIRTY_REGION_TILE_SIZE);
      const persistent = (id: string) =>
        graph.createDataView(
          graph.importBuffer({id, byteLength: 4 * cellCount, usage: Buffer.STORAGE}),
          {format: 'float32', length: cellCount}
        );
      const smoothed = persistent('dirty-smoothed');
      const result = persistent('dirty-result');
      const stages = [
        {
          radius: 1,
          bindings: [
            {name: 'samples', view: view('float32', cellCount), kind: 'raster', access: 'read'},
            {name: 'cache', view: smoothed, kind: 'raster', access: 'read_write'}
          ],
          source: /* wgsl */ `
fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  let neighbor = row * RASTER_WIDTH + min(column + 1u, RASTER_WIDTH - 1u);
  cache[cacheOffset + cellIndex] =
    (samples[samplesOffset + cellIndex] + samples[samplesOffset + neighbor]) * 0.5;
}`
        },
        {
          radius: 0,
          bindings: [
            {name: 'samples', view: smoothed, kind: 'raster', access: 'read'},
            {name: 'cache', view: result, kind: 'raster', access: 'read_write'}
          ],
          source: /* wgsl */ `
fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  cache[cacheOffset + cellIndex] = samples[samplesOffset + cellIndex];
}`
        }
      ] as const;
      graph.add(
        new GPUDirtyRegionInvalidation({
          width,
          height,
          parameters: view('uint32', 5),
          stages,
          output: {
            stages: stages.map(() => ({
              pixelBounds: view('uint32', 4),
              tileMask: view('uint32', tileCount),
              status: {count: view('uint32', 1)}
            })),
            status: {complete: view('uint32', 1), invalidCount: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPUFittingGradientSums',
    name: 'maximum parameter count, odd tiles and mask',
    build: context =>
      context.graph.add(
        new GPUFittingGradientSums({
          rowCount: 257,
          parameterCount: 100_000,
          gradients: context.view('float32', 257 * 100_000),
          mask: context.view('uint32', 257),
          output: {sums: context.view('float32', 100_000)}
        })
      )
  },
  {
    exportName: 'GPUFittingGradientSums',
    name: 'maximum rows and depth',
    build: context =>
      context.graph.add(
        new GPUFittingGradientSums({
          rowCount: 2 ** 24,
          parameterCount: 1,
          gradients: context.view('float32', 2 ** 24),
          output: {sums: context.view('float32', 1)}
        })
      )
  },
  {
    exportName: 'GPUAdamStep',
    name: 'maximum parameters and history with eight control bindings',
    build: context => context.graph.add(new GPUAdamStep(createAdamAuditProps(context)))
  },
  {
    exportName: 'GPUFittingMinibatchOrder',
    name: 'maximum rows and sort scratch',
    build: context =>
      context.graph.add(
        new GPUFittingMinibatchOrder({
          rowCount: 2 ** 24,
          parameters: context.view('uint32', 3),
          output: {order: context.view('uint32', 2 ** 24)}
        })
      )
  },
  {
    exportName: 'GPUFittingCoordinateEncoder',
    name: 'maximum Fourier width, three dimensions and mask',
    build: context =>
      context.graph.add(
        new GPUFittingCoordinateEncoder({
          encoding: 'fourier',
          dimensions: 3,
          rowCount: 65536,
          frequencyCount: 256,
          coordinates: context.view('float32', 65536 * 3),
          frequencies: context.view('float32', 256 * 3),
          mask: context.view('uint32', 65536),
          output: {
            features: context.view('float32', 65536 * 512),
            validity: context.view('uint32', 65536)
          }
        })
      )
  },
  {
    exportName: 'GPUFittingCoordinateEncoder',
    name: 'degree 39 and binding-limited rows',
    build: context =>
      context.graph.add(
        new GPUFittingCoordinateEncoder({
          encoding: 'spherical-harmonics',
          maximumDegree: 39,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'},
          rowCount: 20971,
          coordinates: context.view('float32', 20971 * 2),
          mask: context.view('uint32', 20971),
          output: {
            features: context.view('float32', 20971 * 1600),
            validity: context.view('uint32', 20971)
          }
        })
      )
  },
  {
    exportName: 'GPUDenseNetwork',
    name: 'normalized sine and GELU with Huber gradients across three row tiles',
    build: ({graph, view}) => {
      const rowCount = 517;
      const inputWidth = 2;
      const layers = [
        {width: 3, activation: 'sine', layerNorm: true},
        {width: 2, activation: 'gelu'}
      ] as const satisfies readonly GPUDenseNetworkLayer[];
      const layout = getGPUDenseNetworkLayout(inputWidth, layers);
      const predictionLength = rowCount * layout.outputWidth;
      graph.add(
        new GPUDenseNetwork({
          rowCount,
          inputWidth,
          layers,
          inputs: view('float32', rowCount * inputWidth),
          parameters: view('float32', layout.parameterCount),
          controls: view('float32', getGPUDenseNetworkControlValues(layout).length),
          output: {
            predictions: view('float32', predictionLength),
            status: {complete: view('uint32', 1)}
          },
          backward: {
            targets: view('float32', predictionLength),
            loss: 'huber',
            meanLoss: view('float32', 1),
            parameterGradients: view('float32', layout.parameterCount),
            inputGradients: view('float32', rowCount * inputWidth)
          }
        })
      );
    }
  }
];
