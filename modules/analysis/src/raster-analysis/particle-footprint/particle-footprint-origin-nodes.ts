// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUHistogram} from '@luma.gl/graph/gpu-primitives';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getParticleFootprintOriginAccumulatorLength,
  type GPUParticleFootprintOriginAttribution,
  type GPUParticleFootprintOriginOutput
} from './particle-footprint-origin-attribution';
import {PARTICLE_FOOTPRINT_OPERATION} from './particle-footprint-parameters';

// Endpoint cell indices are below the core storage row cap. None can equal a sentinel.
/** @internal */
export const PARTICLE_FOOTPRINT_ENDPOINT_CODES_WGSL = /* wgsl */ `
const ENDPOINT_UNKNOWN: u32 = 0xffffffffu;
const ENDPOINT_OUTSIDE: u32 = 0xfffffffeu;
const ENDPOINT_NO_RELEASE: u32 = 0xfffffffdu;
`;

/** @internal One classifier, a histogram clear and single packed accumulation, and one publisher. */
export const PARTICLE_FOOTPRINT_ORIGIN_NODE_COUNT = 4;

/** @internal */
export function createParticleFootprintOriginNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  inputs: {
    attribution: Readonly<GPUParticleFootprintOriginAttribution>;
    endpoints: GraphDataView<'uint32'>;
    receptors: GraphDataView<'uint32'>;
    maskCount?: GraphDataView<'uint32'>;
    footprintComplete: GraphDataView<'uint32'>;
  },
  output: Readonly<GPUParticleFootprintOriginOutput>
): GPUCommandNode<Parameters>[] {
  const {attribution, endpoints, receptors, maskCount, footprintComplete} = inputs;
  const {regionCount, regionLabels} = attribution;
  const {validity, noDataValue} = regionLabels;
  const {originRegionId, status, transitionCounts} = output;
  const matrixLength = regionCount ** 2;
  const binCount = getParticleFootprintOriginAccumulatorLength(regionCount);
  const operation = PARTICLE_FOOTPRINT_OPERATION;
  const originCounts = createTransientView(graph, `${id}-origin-counts`, 'uint32', binCount);
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-attribute-origins`,
      operation,
      invocationCount: endpoints.length,
      bindings: [
        {name: 'endpoints', view: endpoints, type: 'u32', access: 'read_write'},
        {name: 'receptors', view: receptors, type: 'u32', access: 'read'},
        ...(maskCount
          ? [{name: 'maskCount', view: maskCount, type: 'u32', access: 'read'} as const]
          : []),
        {name: 'regionLabels', view: regionLabels.storage.values, type: 'u32', access: 'read'},
        ...(validity
          ? [{name: 'labelValidity', view: validity, type: 'u32', access: 'read'} as const]
          : []),
        ...(originRegionId
          ? [
              {
                name: 'originRegionId',
                view: originRegionId,
                type: 'u32',
                access: 'read_write'
              } as const
            ]
          : [])
      ],
      declarations: /* wgsl */ `
${PARTICLE_FOOTPRINT_ENDPOINT_CODES_WGSL}
override REGION_COUNT: u32;
override MATRIX_LENGTH: u32;

fn readRegionLabel(cell: u32) -> u32 {
  ${validity ? 'if (labelValidity[labelValidityOffset + cell] == 0u) { return ENDPOINT_UNKNOWN; }' : ''}
  let label = regionLabels[regionLabelsOffset + cell];
  ${noDataValue === undefined ? '' : `if (label == ${noDataValue}u) { return ENDPOINT_UNKNOWN; }`}
  return select(ENDPOINT_UNKNOWN, label, label < REGION_COUNT);
}`,
      constants: {REGION_COUNT: regionCount, MATRIX_LENGTH: matrixLength},
      body: /* wgsl */ `
  let particleSlot = endpointsOffset + index;
  let endpoint = endpoints[particleSlot];
  var label = ENDPOINT_UNKNOWN;
  if (endpoint < ENDPOINT_NO_RELEASE) {
    label = readRegionLabel(endpoint);
  }
  ${originRegionId ? 'originRegionId[originRegionIdOffset + index] = label;' : ''}
  // Each invocation replaces only its own endpoint with its histogram key.
  var binKey = ENDPOINT_UNKNOWN;
  if (endpoint == ENDPOINT_OUTSIDE) {
    binKey = MATRIX_LENGTH + 1u;
  } else if (endpoint != ENDPOINT_NO_RELEASE) {
    binKey = MATRIX_LENGTH;
    if (label != ENDPOINT_UNKNOWN) {
      // A usable endpoint implies a valid receptor index and a nonempty mask on the mask route.
      let releaseIndex = ${maskCount ? 'index % maskCount[maskCountOffset]' : 'index'};
      let releaseLabel = readRegionLabel(receptors[receptorsOffset + releaseIndex]);
      if (releaseLabel != ENDPOINT_UNKNOWN) {
        binKey = releaseLabel * REGION_COUNT + label;
      }
    }
  }
  endpoints[particleSlot] = binKey;`
    }),
    // For binCount bins over [0, binCount - 1], every uint32 key in range maps to its own bin.
    // The unused-slot sentinel is outside this domain. Counts are bounded by the particle count.
    ...new GPUHistogram({
      id: `${id}-origin-histogram`,
      input: endpoints,
      output: originCounts,
      domain: [0, binCount - 1]
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-origins`,
      operation,
      invocationCount: matrixLength,
      bindings: [
        {name: 'originCounts', view: originCounts, type: 'u32', access: 'read'},
        {name: 'footprintComplete', view: footprintComplete, type: 'u32', access: 'read'},
        {name: 'transitionCounts', view: transitionCounts, type: 'u32', access: 'read_write'},
        {name: 'unknownCount', view: status.unknownCount, type: 'u32', access: 'read_write'},
        {
          name: 'outOfDomainCount',
          view: status.outOfDomainCount,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'}
      ],
      declarations: 'override MATRIX_LENGTH: u32;',
      constants: {MATRIX_LENGTH: matrixLength},
      body: /* wgsl */ `
  transitionCounts[transitionCountsOffset + index] = originCounts[originCountsOffset + index];
  if (index == 0u) {
    let unknown = originCounts[originCountsOffset + MATRIX_LENGTH];
    unknownCount[unknownCountOffset] = unknown;
    outOfDomainCount[outOfDomainCountOffset] = originCounts[originCountsOffset + MATRIX_LENGTH + 1u];
    complete[completeOffset] = u32(footprintComplete[footprintCompleteOffset] == 1u && unknown == 0u);
  }`
    })
  ];
}
