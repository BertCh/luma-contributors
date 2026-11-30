// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatToPointCloud,
  GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS,
  GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT,
  GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED,
  GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SIGMA,
  GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH,
  type GPUSplatToPointCloudSettings
} from '@luma-contributors/analysis/splat-analysis';
import {makeSampleStatus} from '../../gpu-splat/gpu-splat-to-point-cloud-test-utils';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';
import {SPLAT_SAMPLE_REJECTIONS} from './rejections-splat-sample';

const EXPORT_NAME = 'GPUSplatToPointCloud';

type SampleCaseOptions = GPUSplatToPointCloudSettings & {
  rowCount?: number;
  samplesPerSplat?: number;
  compact?: boolean;
  capacity?: number;
  runtime?: boolean;
  bindingLimit?: number;
};

function buildSample(context: KernelAuditContext, options: SampleCaseOptions) {
  const {graph, view, device} = context;
  const {
    rowCount = 1,
    samplesPerSplat = 8,
    capacity = rowCount * samplesPerSplat,
    compact = false,
    runtime = false,
    bindingLimit,
    seed = GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED,
    maximumSigma = GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SIGMA,
    minimumOpacity = 1
  } = options;
  const contributor = context.construct(GPUSplatToPointCloud, {
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount),
      colors: view('float32x4', rowCount),
      mask: view('uint32', rowCount)
    },
    samplesPerSplat,
    includeCenters: samplesPerSplat !== 1,
    compact,
    ...(runtime
      ? {parameters: view('uint32', GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH)}
      : {seed, maximumSigma, minimumOpacity}),
    output: {
      positions: view('float32x3', capacity),
      sourceRows: view('uint32', capacity),
      validity: view('uint32', capacity),
      weights: view('float32', capacity),
      colors: view('float32x4', capacity),
      status: makeSampleStatus(() => view('uint32', 1))
    }
  });
  if (bindingLimit !== undefined) {
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: bindingLimit}
    });
  }
  context.declare(() => graph.add(contributor));
}

const REJECTION_OPTIONS: SampleCaseOptions[] = [
  {samplesPerSplat: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT + 1},
  {
    rowCount: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS + 1,
    samplesPerSplat: 1,
    capacity: 1,
    compact: true
  },
  {maximumSigma: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SIGMA + 1},
  {seed: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED + 1},
  {minimumOpacity: 2},
  {capacity: 1, compact: true, bindingLimit: 31},
  {samplesPerSplat: 1, compact: true, capacity: 2}
];

/** Maximal layouts and named-limit companion cases for the sampler. */
export const SPLAT_SAMPLE_CASES: KernelAuditCase[] = [
  {
    exportName: EXPORT_NAME,
    name: 'maximum samples and points, fixed layout',
    build: context =>
      buildSample(context, {
        rowCount:
          GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS /
          GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT,
        samplesPerSplat: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT
      })
  },
  {
    exportName: EXPORT_NAME,
    name: 'maximum rows and points, compact runtime layout',
    build: context =>
      buildSample(context, {
        rowCount: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS,
        samplesPerSplat: 1,
        runtime: true,
        compact: true
      })
  },
  {
    exportName: EXPORT_NAME,
    name: 'compact fallback flags at the device binding size',
    build: context => buildSample(context, {capacity: 1, compact: true, bindingLimit: 32})
  },
  {
    exportName: EXPORT_NAME,
    name: 'compact capacity equal to a single requested sample',
    build: context => buildSample(context, {samplesPerSplat: 1, compact: true, capacity: 1})
  },
  ...SPLAT_SAMPLE_REJECTIONS.map(({exportName, name}, index) => ({
    exportName,
    name,
    build: (context: KernelAuditContext) => buildSample(context, REJECTION_OPTIONS[index])
  }))
];
