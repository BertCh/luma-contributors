// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// node scripts/experiments/vertical-slice-waves.mjs [--capture 0.1|0.05]
// Load the private TypeScript reference without building packages or timing compilation.
import {cpus} from 'node:os';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';

async function loadReference(relativeFile) {
  const compiled = await build({
    entryPoints: [fileURLToPath(new URL(relativeFile, import.meta.url))],
    bundle: true,
    format: 'esm',
    write: false
  });
  return import(
    `data:text/javascript;base64,${Buffer.from(compiled.outputFiles[0].contents).toString('base64')}`
  );
}

if (process.argv[2] === '--capture') {
  const cellSize = Number(process.argv[3] ?? 0.1);
  if (cellSize !== 0.1 && cellSize !== 0.05)
    throw new Error('capture spacing must be 0.1 or 0.05 m');
  const {runPlungingWave} = await loadReference(
    '../../modules/analysis/test/gpu-raster/vertical-slice-waves/plunging-fixture.ts'
  );
  const {PARTICLE} = await loadReference(
    '../../modules/analysis/src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state.ts'
  );
  runPlungingWave(cellSize, (model, tipX) => {
    const positions = [];
    const {data, count} = model.particles;
    for (let row = 0; row < count; row++) {
      const start = row * PARTICLE.stride;
      const x = data[start + PARTICLE.x];
      if (Math.abs(x - tipX) <= 2)
        positions.push([x, data[start + PARTICLE.z], data[start + PARTICLE.surfaceColumn]]);
    }
    console.log(
      JSON.stringify({
        seconds: model.time,
        tipX,
        columns: ['x_m', 'z_m', 'initialSurfaceColumn'],
        positions
      })
    );
  });
} else {
  const {CPUVerticalSliceModel} = await loadReference(
    '../../modules/analysis/src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves.ts'
  );
  console.log(
    `${process.version}, ${cpus()[0].model}, median of seven five-step batches after 12 warmup steps`
  );
  for (const [width, cellSize] of [
    [5, 0.1],
    [20, 0.1],
    [5, 0.05],
    [20, 0.05],
    [60, 0.05]
  ]) {
    const model = new CPUVerticalSliceModel({
      columns: Math.round(width / cellSize),
      rows: Math.round(10 / cellSize),
      cellSize,
      floorElevation: 0,
      waterLevel: 5,
      soundSpeed: 70,
      speedBudget: 10,
      waveNumber: 0,
      bedElevation: Float64Array.of(0, 0),
      surfaceElevation: Float64Array.of(0, 0),
      meanVelocity: Float64Array.of(0, 0)
    });
    model.advance(12);
    const timings = [];
    for (let batch = 0; batch < 7; batch++) {
      const start = performance.now();
      model.advance(5);
      timings.push((performance.now() - start) / 5);
    }
    timings.sort((a, b) => a - b);
    console.log(
      JSON.stringify({
        width,
        cellSize,
        particles: model.particles.count,
        timeStep: model.timeStep,
        minimumMilliseconds: timings[0],
        medianMilliseconds: timings[3],
        maximumMilliseconds: timings[6]
      })
    );
  }
}
