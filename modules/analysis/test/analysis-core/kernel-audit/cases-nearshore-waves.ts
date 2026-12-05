// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect} from 'vitest';
import {
  GPUNearshoreWaves,
  GPU_NEARSHORE_WAVES_PARAMETER_LENGTH,
  makeGPURasterMetadata,
  type GPUNearshoreWavesProps
} from '../../../src/raster-analysis/index';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

export function createNearshoreAuditProps(
  {view}: KernelAuditContext,
  maximum = true
): GPUNearshoreWavesProps {
  const width = maximum ? 1024 : 8;
  const height = width;
  const count = width * height;
  const gaugeCount = maximum ? 1024 : 3;
  // The product is limited by the 128 MiB storage binding even when both independent maxima fit.
  const sampleCapacity = maximum ? 32768 : 9;
  return {
    grid: makeGPURasterMetadata({width, height}),
    maximumDepth: maximum ? 32 : 2,
    maximumComponentCount: maximum ? 1024 : 3,
    waveMakerSide: 'first-row',
    solidSides: ['west'],
    spongeWidth: width / 2,
    elevation: {
      id: 'bed',
      format: 'float32',
      validity: view('uint32', count),
      storage: {kind: 'buffer', values: view('float32', count)}
    },
    initialState: view('float32x4', count),
    components: maximum ? view('float32x4', 1024) : view('float32', 12),
    parameters: view('float32', GPU_NEARSHORE_WAVES_PARAMETER_LENGTH),
    output: {
      surfaceElevation: view('float32', count),
      wet: view('uint32', count),
      velocity: view('float32x2', count),
      breaking: view('float32', count),
      status: {unstable: view('uint32', 1)},
      statistics: {
        significantHeight: view('float32', count),
        maximumCrest: view('float32', count),
        breakingShare: view('float32', count),
        meanCurrent: view('float32x2', count)
      },
      gauges: {
        cells: view('uint32', gaugeCount),
        sampleCapacity,
        surfaceElevation: view('float32', gaugeCount * sampleCapacity),
        time: view('float32', sampleCapacity),
        cursor: view('uint32x2', 1)
      }
    }
  };
}

export const NEARSHORE_WAVES_AUDIT_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUNearshoreWaves',
    name: '1024-square with maximum component and gauge count, depth ratio, and 128 MiB gauge ring',
    build(context) {
      const contributor = context.construct(GPUNearshoreWaves, createNearshoreAuditProps(context));
      const nodes = contributor.getCommandNodes(context.graph);
      expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
      for (const node of nodes) context.graph.add(node);
    }
  },
  {
    exportName: 'GPUNearshoreWaves',
    name: 'component count above the maximum',
    build(context) {
      context.construct(GPUNearshoreWaves, {
        ...createNearshoreAuditProps(context),
        maximumComponentCount: 1025
      });
    }
  },
  {
    exportName: 'GPUNearshoreWaves',
    name: 'gauge sample capacity above the maximum',
    build(context) {
      const props = createNearshoreAuditProps(context);
      context.construct(GPUNearshoreWaves, {
        ...props,
        output: {...props.output, gauges: {...props.output.gauges!, sampleCapacity: 65537}}
      });
    }
  }
];

export const NEARSHORE_WAVES_REJECTIONS: KernelAuditRejection[] = [
  {
    exportName: 'GPUNearshoreWaves',
    name: 'component count above the maximum',
    kind: 'dispatch',
    limit: 1024,
    rejects: /^Error: nearshore-waves maximumComponentCount must be an integer in \[1, 1024\]$/
  },
  {
    exportName: 'GPUNearshoreWaves',
    name: 'gauge sample capacity above the maximum',
    kind: 'binding',
    limit: 65536,
    rejects:
      /^Error: nearshore-waves output\.gauges\.sampleCapacity must be an integer in \[1, 65536\]$/
  }
];
