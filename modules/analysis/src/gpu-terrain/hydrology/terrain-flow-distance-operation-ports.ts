// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {TerrainFlowDistanceOperationProps} from './gpu-terrain-flow-distance-operation';
import {snapshotRasterGrid} from '../../raster-analysis/raster-band-utils';

const KNOWN_OUTPUTS = ['distance', 'validity', 'terminalCells'] as const;
type OutputPort = (typeof KNOWN_OUTPUTS)[number];

/** Construction-time props and the selected graph ports. @internal */
export type TerrainFlowDistanceOperationPorts = ReturnType<
  typeof getTerrainFlowDistanceOperationPorts
>;

/** Capture and validate graph port names without applying either backend's limits. @internal */
export function getTerrainFlowDistanceOperationPorts(
  inputProps: TerrainFlowDistanceOperationProps
) {
  const inputId = inputProps.id;
  const id = inputId ?? 'terrain-flow-distance';
  const inputOutput = inputProps.output;
  const outputKeys = Object.keys(inputOutput).filter((key): key is OutputPort => {
    if (KNOWN_OUTPUTS.some(port => port === key)) return true;
    validateRequirement(
      id,
      false,
      `output.${key} is not an output of this operation (known: ${KNOWN_OUTPUTS.join(', ')})`
    );
    return false;
  });
  const settings = captureConstructionFields(inputProps, [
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
    // Each declared port appears either in caller order or in the appended keys.
    output: captureConstructionFieldSubset(inputOutput, [
      ...outputKeys,
      ...KNOWN_OUTPUTS.filter(port => !outputKeys.includes(port))
    ]) as Readonly<Pick<TerrainFlowDistanceOperationProps['output'], OutputPort>>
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
