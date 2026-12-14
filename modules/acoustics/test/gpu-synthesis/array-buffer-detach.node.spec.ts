// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Worker} from 'node:worker_threads';
import {expect, test} from 'vitest';

type WorkerResult = ReturnType<typeof measureInWorker>;

// Serialized into a fresh worker so Vitest's isolate and its setup cannot affect the baseline.
function measureInWorker(shouldDetach: boolean) {
  const probe = new Float32Array([42]);
  const unrelated = new Float32Array([7]);
  const copy = shouldDetach
    ? structuredClone(probe.buffer, {transfer: [probe.buffer]})
    : probe.buffer;
  const frameCount = 512;
  const channelCount = 18;
  const input = new Float32Array(frameCount * channelCount).fill(0.25);
  const mixed = new Float32Array(frameCount);
  const shared = new Float32Array(new SharedArrayBuffer(input.byteLength));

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
    probe: probe.length,
    copy: new Float32Array(copy)[0],
    unrelated: unrelated[0],
    measurements: [
      measure('18-channel mix/gain', mixAndGain),
      measure('Float32 sum', sum),
      measure('shared Float32 read/write', updateShared)
    ]
  };
}

async function runFreshWorker(shouldDetach: boolean): Promise<WorkerResult> {
  const script = `
    const {parentPort, workerData} = require('node:worker_threads');
    parentPort.postMessage((${measureInWorker.toString()})(workerData));
  `;
  const worker = new Worker(script, {eval: true, workerData: shouldDetach});
  try {
    return await new Promise<WorkerResult>((resolve, reject) => {
      worker.once('message', resolve);
      worker.once('error', reject);
      worker.once('exit', code =>
        reject(new Error(`Worker exited before reporting results (${code})`))
      );
    });
  } finally {
    await worker.terminate();
  }
}

test('detaches only the transferred backing buffer in a fresh Node worker', {
  timeout: 15_000
}, async () => {
  const baseline = await runFreshWorker(false);
  const transfer = await runFreshWorker(true);
  expect(baseline).toMatchObject({probe: 1, copy: 42, unrelated: 7});
  expect(transfer).toMatchObject({probe: 0, copy: 42, unrelated: 7});

  const lines = [
    `Node ${process.version}, V8 ${process.versions.v8}`,
    'Loop | Baseline (ns/element) | Transfer (ns/element, × baseline)'
  ];
  for (const [index, {loop, median, checksum}] of baseline.measurements.entries()) {
    const transferred = transfer.measurements[index];
    expect(transferred.checksum).toBe(checksum);
    lines.push(
      `${loop} | ${median.toFixed(3)} | ${transferred.median.toFixed(3)}, ${(transferred.median / median).toFixed(2)}×`
    );
  }
  console.log(lines.join('\n'));
});
