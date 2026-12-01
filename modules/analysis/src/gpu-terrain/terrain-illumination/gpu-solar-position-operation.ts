// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUSolarPosition} from './gpu-solar-position';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {TerrainAtLeastOne} from '../hydrology/terrain-output';

/** Packed positions and getGPUSolarPositionParameterValues parameters, named as graph values. */
export type SolarPositionOperationProps = {
  id?: string;
  positions: string;
  parameters: string;
  /** Explicit number of float32x2 position rows. */
  rowCount: number;
  refraction?: boolean;
  output: TerrainAtLeastOne<{azimuth?: string; altitude?: string; daylight?: string}>;
};

const OUTPUT_FIELDS = [
  'azimuth',
  'altitude',
  'daylight'
] as const satisfies readonly (keyof SolarPositionOperationProps['output'])[];

/** @internal Capture shared CPU/GPU topology, including inherited declared getters. */
export function snapshotSolarPositionOperationProps(props: SolarPositionOperationProps) {
  const captured = captureConstructionFields(props, [
    'id',
    'positions',
    'parameters',
    'rowCount',
    'refraction',
    'output'
  ]);
  const output = captureConstructionFields(captured.output, OUTPUT_FIELDS);
  validateSolarPositionOutput(captured.id ?? 'solar-position', output);
  return Object.freeze({...captured, output});
}

function validateSolarPositionOutput(
  id: string,
  output: Readonly<Pick<SolarPositionOperationProps['output'], (typeof OUTPUT_FIELDS)[number]>>
): asserts output is Readonly<SolarPositionOperationProps['output']> {
  validateRequirement(
    id,
    output.azimuth !== undefined || output.altitude !== undefined || output.daylight !== undefined,
    'output must contain azimuth, altitude or daylight; received an empty selection'
  );
}

/** GPU solar position as an operation; all props are compile-time except the input contents. */
export class GPUSolarPositionOperation extends GPUContributorOperation {
  constructor(inputProps: SolarPositionOperationProps) {
    const props = snapshotSolarPositionOperationProps(inputProps);
    const id = props.id ?? 'solar-position';
    super({
      id,
      inputs: {positions: props.positions, parameters: props.parameters},
      outputs: Object.fromEntries(
        (['azimuth', 'altitude', 'daylight'] as const)
          .filter(name => props.output[name] !== undefined)
          .map(name => [
            name,
            {
              value: props.output[name]!,
              format: name === 'daylight' ? ('uint32' as const) : ('float32' as const),
              length: props.rowCount
            }
          ])
      ),
      createContributor: getView => {
        const output = {
          azimuth: props.output.azimuth !== undefined ? getView<'float32'>('azimuth') : undefined,
          altitude:
            props.output.altitude !== undefined ? getView<'float32'>('altitude') : undefined,
          daylight: props.output.daylight !== undefined ? getView<'uint32'>('daylight') : undefined
        };
        return new GPUSolarPosition({
          id,
          positions: getView('positions', 'float32x2'),
          parameters: getView('parameters', 'float32'),
          refraction: props.refraction,
          output:
            output.azimuth !== undefined
              ? {...output, azimuth: output.azimuth}
              : output.altitude !== undefined
                ? {...output, altitude: output.altitude}
                : {...output, daylight: getView<'uint32'>('daylight')}
        });
      }
    });
  }
}
