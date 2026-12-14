// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';

type Condition = 'baseline' | 'transfer' | 'webgpu' | 'webgpu-without-detach';
type WorkerResult =
  | {
      probeByteLength: number;
      measurements: {loop: string; median: number; checksum: number}[];
    }
  | {skipped: string};

// Serialized as a standalone worker entry point. Keep all of its runtime dependencies local.
async function measureInWorker(condition: Condition): Promise<WorkerResult> {
  const probe = new ArrayBuffer(4);
  if (condition === 'transfer') {
    structuredClone(probe, {transfer: [probe]});
  }
  let probeByteLength = probe.byteLength;
  if (condition === 'webgpu-without-detach') {
    // Same WebGPU setup and buffer, but never mapped, so nothing is detached in this isolate.
    const adapter = await globalThis.navigator.gpu?.requestAdapter();
    if (!adapter) return {skipped: 'No WebGPU adapter in the dedicated worker'};
    const device = await adapter.requestDevice();
    const staging = device.createBuffer({
      size: probeByteLength,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    });
    staging.destroy();
    device.destroy();
  }
  if (condition === 'webgpu') {
    const adapter = await globalThis.navigator.gpu?.requestAdapter();
    if (!adapter) return {skipped: 'No WebGPU adapter in the dedicated worker'};
    const device = await adapter.requestDevice();
    const staging = device.createBuffer({
      size: probeByteLength,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    });
    try {
      await staging.mapAsync(GPUMapMode.READ);
      const mapped = staging.getMappedRange();
      staging.unmap();
      probeByteLength = mapped.byteLength;
    } finally {
      staging.destroy();
      device.destroy();
    }
  }

  const frameCount = 512;
  const channelCount = 18;
  const input = new Float32Array(frameCount * channelCount).fill(0.25);
  const mixed = new Float32Array(frameCount);
  // Shared memory can be used locally even if the test page has no COOP/COEP headers.
  const sharedMemory = new WebAssembly.Memory({initial: 1, maximum: 1, shared: true});
  const shared = new Float32Array(sharedMemory.buffer, 0, input.length);

  function mixAndGain(): number {
    mixed.fill(0);
    for (let channel = 0; channel < channelCount; channel++) {
      const offset = channel * frameCount;
      for (let frame = 0; frame < frameCount; frame++) {
        mixed[frame] += input[offset + frame] * 0.5;
      }
    }
    return mixed[0];
  }

  function sum(): number {
    let total = 0;
    for (let index = 0; index < input.length; index++) total += input[index];
    return total;
  }

  function updateShared(): number {
    for (let index = 0; index < shared.length; index++) shared[index] = 1 - shared[index];
    return shared[0];
  }

  function measure(loop: string, run: () => number) {
    let checksum = 0;
    // Warm under the condition being measured so timings exclude startup and recompilation.
    for (let repetition = 0; repetition < 4000; repetition++) run();
    const repetitionsPerSample = 2500;
    const samples: number[] = [];
    for (let sample = 0; sample < 9; sample++) {
      const start = performance.now();
      for (let repetition = 0; repetition < repetitionsPerSample; repetition++) checksum += run();
      samples.push(((performance.now() - start) * 1e6) / (repetitionsPerSample * input.length));
    }
    samples.sort((left, right) => left - right);
    return {loop, median: samples[4], checksum};
  }

  return {
    probeByteLength,
    measurements: [
      measure('18-channel mix/gain', mixAndGain),
      measure('Float32 sum', sum),
      measure('shared Float32 read/write', updateShared)
    ]
  };
}

async function runFreshWorker(condition: Condition): Promise<WorkerResult> {
  const script = `(${measureInWorker.toString()})(${JSON.stringify(condition)}).then(
    result => postMessage(result),
    error => postMessage({error: String(error)})
  );`;
  const url = URL.createObjectURL(new Blob([script], {type: 'text/javascript'}));
  try {
    const worker = new Worker(url, {type: 'module'});
    try {
      return await new Promise<WorkerResult>((resolve, reject) => {
        worker.onmessage = (event: MessageEvent<WorkerResult | {error: string}>) => {
          if ('error' in event.data) reject(new Error(event.data.error));
          else resolve(event.data);
        };
        worker.onerror = event => reject(new Error(event.message));
      });
    } finally {
      worker.terminate();
    }
  } finally {
    URL.revokeObjectURL(url);
  }
}

test.skipIf(import.meta.env['VITE_ARRAY_BUFFER_DETACH_BENCHMARK'] !== 'true')(
  'measures typed-array loops in fresh isolates before and after detachment',
  {timeout: 60_000},
  async () => {
    // Run sequentially to avoid contention between the test conditions.
    const baseline = await runFreshWorker('baseline');
    const transfer = await runFreshWorker('transfer');
    const webgpu = await runFreshWorker('webgpu');
    const webgpuWithoutDetach = await runFreshWorker('webgpu-without-detach');
    if ('skipped' in baseline || 'skipped' in transfer) throw new Error('Missing CPU measurements');
    expect(baseline.probeByteLength).toBe(4);
    expect(transfer.probeByteLength).toBe(0);
    if ('skipped' in webgpu) console.log(`WebGPU detach condition skipped: ${webgpu.skipped}`);
    else expect(webgpu.probeByteLength).toBe(0);

    const lines = [
      navigator.userAgent,
      'Loop | Baseline (ns/element) | Transfer (ns/element, × baseline) | WebGPU map/unmap (ns/element, × baseline) | WebGPU without mapping (ns/element, × baseline)'
    ];
    for (const [index, {loop, median, checksum}] of baseline.measurements.entries()) {
      const transferred = transfer.measurements[index];
      const mapped = 'skipped' in webgpu ? undefined : webgpu.measurements[index];
      const unmapped =
        'skipped' in webgpuWithoutDetach ? undefined : webgpuWithoutDetach.measurements[index];
      expect(transferred.checksum).toBe(checksum);
      if (mapped) expect(mapped.checksum).toBe(checksum);
      lines.push(
        `${loop} | ${median.toFixed(3)} | ${formatTiming(transferred.median)} | ${mapped ? formatTiming(mapped.median) : 'skipped'} | ${unmapped ? formatTiming(unmapped.median) : 'skipped'}`
      );

      function formatTiming(timing: number): string {
        return `${timing.toFixed(3)}, ${(timing / median).toFixed(2)}×`;
      }
    }
    console.log(lines.join('\n'));
  }
);
