// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUVerticalSliceModel} from '../../../src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {
  PARTICLE,
  WATER_DENSITY
} from '../../../src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';
import {WAVE_GRAVITY} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';
import {makeFlume} from './slice-fixtures';

// Column-integrated liquid elevation, including particles admitted at the inlet.
export function gauge(model: CPUVerticalSliceModel, spacing: number, x: number, depth: number) {
  const {data, count} = model.particles;
  let area = 0;
  for (let index = 0; index < count; index++) {
    const start = index * PARTICLE.stride;
    const distance = Math.abs(x - data[start + PARTICLE.x]) / spacing;
    if (distance >= 1.5) continue;
    const weight = distance < 0.5 ? 0.75 - distance ** 2 : 0.5 * (1.5 - distance) ** 2;
    area +=
      (weight * data[start + PARTICLE.mass] * Math.min(1, data[start + PARTICLE.volumeRatio])) /
      WATER_DENSITY;
  }
  return area / spacing - depth;
}

export function measureBoundary(mode: 'characteristic' | 'velocity') {
  const depth = 0.5;
  const speed = Math.sqrt(WAVE_GRAVITY * depth);
  const traces = [];
  for (const forcing of ['rest', 'outgoing', 'head']) {
    const props = makeFlume(12, 1, 0.1, depth);
    if (forcing === 'outgoing') {
      props.surfaceElevation = props.surfaceElevation.map(
        (_, i) => 0.03 * Math.exp(-((i * props.cellSize - 5) ** 2) / 0.7 ** 2)
      );
      props.meanVelocity = props.surfaceElevation.map(level => (-speed * level) / depth);
    }
    props.inlet = {
      mode,
      sampleSeconds: 0.01,
      meanVelocity: new Float64Array(201),
      surfaceElevation: Float64Array.from({length: 201}, (_, i) =>
        forcing === 'head' ? 0.05 * Math.sin((i * Math.PI) / 200) ** 2 : 0
      )
    };
    const model = new CPUVerticalSliceModel(props);
    const trace = [];
    for (let frame = 0; frame <= 230; frame++) {
      model.advance(Math.round((frame / 50 - model.time) / model.timeStep));
      trace.push(gauge(model, props.cellSize, 2, depth));
    }
    traces.push(trace);
  }
  const [rest, pulse, head] = traces;
  const peak = (trace: number[], from: number, to: number) =>
    Math.max(...trace.slice(from, to).map((v, i) => Math.abs(v - rest[from + i])));
  const incident = peak(pulse, 35, 100),
    reflected = peak(pulse, 120, 230);
  return {
    mode,
    gaugeX: 2,
    incident,
    reflected,
    amplitudeRatio: reflected / incident,
    headOnlyPeak: peak(head, 0, 190),
    restMaximum: Math.max(...rest.map(Math.abs))
  };
}
