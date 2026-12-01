// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {TerrainFlowDistanceOperationProps} from './gpu-terrain-flow-distance-operation';
import {snapshotRasterGrid} from '../../raster-analysis/raster-band-utils';

const KNOWN_OUTPUTS = ['distance', 'validity', 'terminalCells'] as const;

/** Construction-time props and the selected graph ports. @internal */
export type TerrainFlowDistanceOperationPorts = Readonly<{
  /** Construction-time copy of the caller's props for deferred execution. */
  props: Readonly<TerrainFlowDistanceOperationProps>;
  /** Logical input port to graph value name. */
  inputs: Readonly<Record<string, string>>;
  /** Selected output ports, including their graph value names, formats and lengths. */
  outputs: Readonly<Record<string, GPUContributorOperationOutput>>;
}>;

/** Capture and validate graph port names without applying either backend's limits. @internal */
export function getTerrainFlowDistanceOperationPorts(
  inputProps: TerrainFlowDistanceOperationProps
): TerrainFlowDistanceOperationPorts {
  const inputId = inputProps.id;
  const id = inputId ?? 'terrain-flow-distance';
  const inputOutput = inputProps.output;
  const outputKeys = Object.keys(inputOutput);
  for (const key of outputKeys) {
    if (KNOWN_OUTPUTS.some(port => port === key)) continue;
    validateRequirement(
      id,
      false,
      `output.${key} is not an output of this operation (known: ${KNOWN_OUTPUTS.join(', ')})`
    );
  }
  const settings = snapshotConstructionFields(inputProps, [
    'grid',
    'flowDirections',
    'directionEncoding',
    'streams',
    'transitionCosts',
    'cellSizeMode',
    'maximumSteps'
  ]);
  const props = Object.freeze({
    ...settings,
    id: inputId,
    grid: snapshotRasterGrid(settings.grid),
    output: snapshotConstructionFields(inputOutput, [
      ...(outputKeys as (typeof KNOWN_OUTPUTS)[number][]),
      ...KNOWN_OUTPUTS.filter(port => !outputKeys.includes(port))
    ])
  });
  const inputs = Object.freeze({
    flowDirections: props.flowDirections,
    ...(props.streams === undefined ? {} : {streams: props.streams}),
    ...(props.transitionCosts === undefined ? {} : {transitionCosts: props.transitionCosts})
  });
  const length = props.grid.width * props.grid.height;
  const outputs: Readonly<Record<string, GPUContributorOperationOutput>> = Object.freeze({
    distance: Object.freeze({value: props.output.distance, format: 'float32', length}),
    validity: Object.freeze({value: props.output.validity, format: 'uint32', length}),
    terminalCells: Object.freeze({value: props.output.terminalCells, format: 'uint32', length})
  });
  validateOperationGraphNames(
    id,
    inputs,
    Object.fromEntries(Object.entries(outputs).map(([port, output]) => [port, output.value]))
  );
  return Object.freeze({props, inputs, outputs});
}
