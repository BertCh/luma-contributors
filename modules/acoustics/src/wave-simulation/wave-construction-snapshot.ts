// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {WaveGridDescriptor, WaveSimulationParameters} from './wave-simulation-types';

/** Captures declared fields once, including getter-backed fields, preserving view identities. */
export function captureWaveConstructionFields<
  Props extends object,
  const Fields extends readonly (keyof Props)[]
>(
  props: Props,
  fields: Fields & (number extends Fields['length'] ? never : unknown)
): Readonly<Pick<Props, Fields[number]>> {
  const entries: [keyof Props, unknown][] = [];
  for (const field of fields) {
    const value = props[field];
    if (value !== undefined || field in props) entries.push([field, value]);
  }
  return Object.freeze(Object.fromEntries(entries)) as Readonly<Pick<Props, Fields[number]>>;
}

/** Captures the lattice and physical coefficients used by a deferred graph declaration. */
export function captureWaveDomain(grid: WaveGridDescriptor, simulation: WaveSimulationParameters) {
  return {
    grid: captureWaveConstructionFields(grid, [
      'dimensions',
      'cellCountX',
      'cellCountY',
      'cellSize',
      'waveSpeed',
      'timeStep'
    ]),
    simulation: captureWaveConstructionFields(simulation, ['stiffness', 'damping', 'boundary'])
  };
}
