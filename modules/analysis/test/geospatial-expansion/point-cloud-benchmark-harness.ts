// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device, QuerySet} from '@luma.gl/core/api';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUCommandGraphAutotuner,
  GPUCommandGraphInspector,
  type GPUCommandGraphAdapterIdentity
} from '@luma.gl/graph/api/diagnostics';
import {getBenchmarkDistribution, type getBenchmarkSettings} from '../utils/benchmark-settings';
import {submitGraph} from '../utils/gpu-contributor-test-utils';

/** Keep the instrumented passes separate from end-to-end measurements on the same fixture. */
export async function measurePointCloudGraph(
  device: Device,
  graph: GPUCommandGraph,
  validate: () => Promise<void>,
  settings: Pick<ReturnType<typeof getBenchmarkSettings>, 'warmupCount' | 'sampleCount'>
) {
  const compileStarted = performance.now();
  const compiled = graph.compile();
  const compileMilliseconds = performance.now() - compileStarted;
  const execute = async () => {
    const started = performance.now();
    const encodeStarted = performance.now();
    submitGraph(device, compiled, undefined);
    const encodeSubmitMilliseconds = performance.now() - encodeStarted;
    await (device.handle as GPUDevice).queue.onSubmittedWorkDone();
    return {wallMilliseconds: performance.now() - started, encodeSubmitMilliseconds};
  };
  let querySet: QuerySet | undefined;
  try {
    const firstExecution = await execute();
    await validate();
    for (let warmup = 0; warmup < settings.warmupCount; warmup++) await execute();
    const wallSamples = [];
    for (let sample = 0; sample < settings.sampleCount; sample++) wallSamples.push(await execute());
    await validate();
    const profileSamples = [];
    let profileSummary = null;
    if (device.features.has('timestamp-query')) {
      querySet = device.createQuerySet({
        type: 'timestamp',
        count: 2 * (compiled.stats.nodeOrder.length + 1)
      });
      const inspector = new GPUCommandGraphInspector({maxSamples: settings.sampleCount});
      const observation = inspector.observeGraph(compiled);
      for (let sample = -settings.warmupCount; sample < settings.sampleCount; sample++) {
        const encoder = device.createCommandEncoder({timeProfilingQuerySet: querySet});
        const target = sample < 0 ? compiled : observation;
        const encoding = target.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
        if (sample < 0) {
          await encoding.readTimings();
          continue;
        }
        // Reuse this single read for the existing raw samples. Preserve failure on rejected reads.
        const timings = await observation.recordGPUTimings(encoding);
        if (!timings)
          throw new Error(`Could not read GPU timings for ${compiled.id} sample ${sample}`);
        profileSamples.push({
          cpuEncodeTimeMilliseconds: timings.cpuEncodeTimeMilliseconds,
          gpuStartTimeMilliseconds: timings.gpuStartTimeMilliseconds ?? null,
          gpuEndTimeMilliseconds: timings.gpuEndTimeMilliseconds ?? null,
          nodes: timings.nodes.map(node => ({
            id: node.id,
            hasGPUTimestamps: node.hasGPUTimestamps,
            gpuTimeMilliseconds: node.gpuTimeMilliseconds ?? null,
            cpuEncodeTimeMilliseconds: node.cpuEncodeTimeMilliseconds
          }))
        });
      }
      await validate();
      const {encodingCount, totals, nodes} = inspector.getSnapshot().graphs[0];
      profileSummary = {
        encodingCount,
        totals,
        nodes: nodes.map(({id, type, cpu, gpu}) => ({id, type, cpu, gpu}))
      };
    }
    return {
      compileMilliseconds,
      firstExecution,
      wallSamples,
      wallDistribution: getBenchmarkDistribution(
        wallSamples.map(sample => sample.wallMilliseconds)
      ),
      profileSamples: querySet ? profileSamples : null,
      profileSummary,
      nodeOrder: compiled.stats.nodeOrder,
      physicalTransientBytes: compiled.stats.physicalTransientResourceBytes,
      logicalTransientBytes: compiled.stats.logicalTransientBytes,
      correctnessStatus: 'passed' as const
    };
  } finally {
    querySet?.destroy();
    compiled.destroy();
  }
}

type Measurement = Awaited<ReturnType<typeof measurePointCloudGraph>>;
type Strategy = 'serial' | 'cooperative';

/** Compare only the query kernel of two validated runs on the exact same workload. */
export function calibrateNeighborhoodStrategies(
  adapter: GPUCommandGraphAdapterIdentity,
  workload: string,
  queryCount: number,
  measurements: Partial<Record<Strategy, Pick<Measurement, 'profileSamples' | 'correctnessStatus'>>>
) {
  const sampleCount = measurements.serial?.profileSamples?.length;
  if (!sampleCount || measurements.cooperative?.profileSamples?.length !== sampleCount) return null;
  const tuner = new GPUCommandGraphAutotuner({adapter, minimumSampleCount: sampleCount});
  const strategies = ['serial', 'cooperative'] as const;
  for (const variant of strategies) {
    const measurement = measurements[variant];
    if (measurement?.correctnessStatus !== 'passed' || !measurement.profileSamples) return null;
    for (const sample of measurement.profileSamples) {
      const kernel = sample.nodes.find(node => node.id === 'neighborhoods');
      const duration = kernel?.gpuTimeMilliseconds;
      // Missing or quantized-to-zero GPU timestamps cannot distinguish implementations.
      if (!kernel?.hasGPUTimestamps || !duration || !Number.isFinite(duration) || duration < 0) {
        return null;
      }
      tuner.observeKernel({
        operation: workload,
        variant,
        workloadSize: queryCount,
        durationMilliseconds: duration
      });
    }
  }
  const {calibrations} = tuner.exportProfile();
  const tied =
    calibrations[0].meanDurationMilliseconds === calibrations[1].meanDurationMilliseconds;
  const selection = tied
    ? null
    : tuner.selectKernel({
        operation: workload,
        candidates: strategies.map(id => ({id})),
        workloadSize: queryCount
      });
  return {calibrations, selection};
}
