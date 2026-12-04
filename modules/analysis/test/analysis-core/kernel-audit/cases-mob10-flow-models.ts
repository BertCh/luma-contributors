// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_KERNEL_FLOW_SMOOTHING_MAXIMUM_ZONES,
  GPU_RADIATION_FLOW_MODEL_MAXIMUM_ZONES,
  GPUKernelFlowSmoothing,
  GPURadiationFlowModel
} from '../../../src/gpu-network/flow-aggregation/index';
import {
  GPU_SCALABLE_RADIATION_FLOW_MODEL_MAXIMUM_ZONES,
  GPUScalableRadiationFlowModel
} from '../../../src/gpu-spatial-analysis/radiation-flow-model/index';
import type {KernelAuditCase} from './kernel-audit-context';

const RADIATION_ZONES = GPU_RADIATION_FLOW_MODEL_MAXIMUM_ZONES;
const SMOOTHING_ZONES = GPU_KERNEL_FLOW_SMOOTHING_MAXIMUM_ZONES;

/** Kernel-audit cases of the radiation model and kernel flow smoothing (MOB-10). */
export const MOB10_FLOW_MODELS_AUDIT_CASES: readonly KernelAuditCase[] = [
  ...(['none', 'finite-size'] as const).map(
    (normalization): KernelAuditCase => ({
      exportName: 'GPURadiationFlowModel',
      name: `maximum zones, ${normalization} normalization, great circle`,
      build: ({graph, view}) =>
        graph.add(
          new GPURadiationFlowModel({
            spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'},
            positions: view('float32x2', RADIATION_ZONES),
            populations: view('float32', RADIATION_ZONES),
            outflows: view('float32', RADIATION_ZONES),
            normalization,
            output: {flows: view('float32', RADIATION_ZONES * RADIATION_ZONES)}
          })
        )
    })
  ),
  {
    exportName: 'GPUScalableRadiationFlowModel',
    name: 'maximum zones with finite-size great-circle order and per-origin status',
    build: ({graph, view}) => {
      const zoneCount = GPU_SCALABLE_RADIATION_FLOW_MODEL_MAXIMUM_ZONES;
      graph.add(
        new GPUScalableRadiationFlowModel({
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'},
          positions: view('float32x2', zoneCount),
          populations: view('float32', zoneCount),
          outflows: view('float32', zoneCount),
          normalization: 'finite-size',
          output: {
            flows: view('float32', zoneCount ** 2),
            status: {invalidInput: view('uint32', zoneCount)}
          }
        })
      );
    }
  },
  ...(
    [
      [1024, '1,024-zone reference route, dense matrix, with radii'],
      [SMOOTHING_ZONES, 'maximum zones, dense matrix, with radii']
    ] as const
  ).map(
    ([zoneCount, name]): KernelAuditCase => ({
      exportName: 'GPUKernelFlowSmoothing',
      name,
      build: ({graph, view}) =>
        graph.add(
          new GPUKernelFlowSmoothing({
            positions: view('float32x2', zoneCount),
            locationWeights: view('float32', zoneCount),
            flows: {kind: 'matrix', matrix: view('float32', zoneCount ** 2)},
            parameters: view('float32', 4),
            output: {
              smoothed: view('float32', zoneCount ** 2),
              radii: view('float32', zoneCount)
            }
          })
        )
    })
  ),
  ...(['producer', 'producer-without-candidate-word', 'legacy-import'] as const).map(
    (mode): KernelAuditCase => ({
      exportName: 'GPUKernelFlowSmoothing',
      name: `maximum zones, aggregation pairs, planar ${mode}`,
      build: ({graph, view}) =>
        graph.add(
          new GPUKernelFlowSmoothing({
            positions: view('float32x2', SMOOTHING_ZONES),
            locationWeights: view('float32', SMOOTHING_ZONES),
            flows: {
              kind: 'pairs',
              originZoneIds: view('uint32', 65536),
              destinationZoneIds: view('uint32', 65536),
              weights: view('float32', 65536),
              ...(mode === 'legacy-import'
                ? {count: view('uint32', 1), completeness: 'known-complete' as const}
                : {
                    status: {
                      count: view('uint32', 1),
                      overflow: view('uint32', 1),
                      ...(mode === 'producer' ? {candidateOverflow: view('uint32', 1)} : {})
                    }
                  })
            },
            parameters: view('float32', 4),
            output: {
              smoothed: view('float32', SMOOTHING_ZONES * SMOOTHING_ZONES),
              status: {complete: view('uint32', 1)}
            }
          })
        )
    })
  )
];
