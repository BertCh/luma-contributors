// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureCrowdGrid,
  captureCrowdNavigationStack,
  CROWD_STATUS_KEYS,
  GPUCrowdSimulation,
  validateCrowdAgentCount,
  validateCrowdBandMetadata,
  validateCrowdOptions,
  validateCrowdStatus,
  type CrowdNavigationStack,
  type GPUCrowdSimulationProps,
  type GPUCrowdSimulationStatus
} from './gpu-crowd-simulation';
import {CROWD_SIMULATION_ID, validateCrowdGridCRS} from './crowd-simulation-parameters';

type CrowdOperationBand<Format extends 'float32' | 'uint32'> = {
  id: string;
  format: Format;
  storage: {kind: 'buffer'; values: string};
  validity?: string;
  scale?: number;
  offset?: number;
  noDataValue?: number;
};

/** Logical graph-value names and output shapes for the GPU simulation operation. */
export type CrowdSimulationOperationProps = Pick<
  GPUCrowdSimulationProps,
  'id' | 'grid' | 'cellSizeMode' | 'spatialContext' | 'maximumSteps'
> & {
  agentCount: number;
  positions: string;
  velocities: string;
  goals: string;
  /** A shared raster band or a destination stack with logical graph-value names. */
  navigation: CrowdOperationBand<'float32'> | CrowdNavigationStack<string, string>;
  passability: CrowdOperationBand<'uint32'>;
  parameters: string;
  output: {
    positions: string;
    velocities: string;
    validity: string;
    arrived: string;
    arrivalCount: string;
    density: {values: string; validity: string};
    status: Record<keyof GPUCrowdSimulationStatus, string>;
  };
};

/** Crowd simulation as a buffer-backed GPUGraph operation. */
export class GPUCrowdSimulationOperation extends GPUContributorOperation {
  constructor(props: CrowdSimulationOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'spatialContext',
      'maximumSteps',
      'agentCount',
      'positions',
      'velocities',
      'goals',
      'navigation',
      'passability',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? CROWD_SIMULATION_ID;
    const {grid} = captureCrowdGrid(id, captured.grid);
    const spatialContext = validateCrowdOptions(id, captured);
    validateCrowdGridCRS(id, grid, spatialContext.frame);
    const {agentCount, maximumSteps, cellSizeMode} = captured;
    validateCrowdAgentCount(id, agentCount);
    const cellCount = grid.width * grid.height;
    const inputNavigation = captured.navigation;
    const navigation =
      inputNavigation && typeof inputNavigation === 'object' && 'kind' in inputNavigation
        ? captureCrowdNavigationStack(id, inputNavigation, cellCount)
        : snapshotOperationBand(id, 'navigation', inputNavigation, 'float32');
    const passability = snapshotOperationBand(id, 'passability', captured.passability, 'uint32');

    validateRequirement(
      id,
      captured.output != null,
      'output must supply agent, density and status names'
    );
    const output = captureConstructionFields(captured.output, [
      'positions',
      'velocities',
      'validity',
      'arrived',
      'arrivalCount',
      'density',
      'status'
    ]);
    validateRequirement(
      id,
      output.density != null,
      'output.density must supply values and validity'
    );
    const density = captureConstructionFields(output.density, ['values', 'validity']);
    validateCrowdStatus(id, output.status);
    const status = captureConstructionFields(output.status, CROWD_STATUS_KEYS);
    super({
      id,
      inputs: {
        initialPositions: captured.positions,
        initialVelocities: captured.velocities,
        goals: captured.goals,
        parameters: captured.parameters,
        navigation: 'kind' in navigation ? navigation.values : navigation.storage.values,
        passability: passability.storage.values,
        ...('kind' in navigation ? {agentDestinationRows: navigation.agentDestinationRows} : {}),
        ...(navigation.validity === undefined ? {} : {navigationValidity: navigation.validity}),
        ...(passability.validity === undefined ? {} : {passabilityValidity: passability.validity})
      },
      outputs: {
        positions: {value: output.positions, format: 'float32x2', length: agentCount},
        velocities: {value: output.velocities, format: 'float32x2', length: agentCount},
        validity: {value: output.validity, format: 'uint32', length: agentCount},
        arrived: {value: output.arrived, format: 'uint32', length: agentCount},
        arrivalCount: {value: output.arrivalCount, format: 'uint32', length: 1},
        density: {value: density.values, format: 'float32', length: cellCount},
        densityValidity: {value: density.validity, format: 'uint32', length: cellCount},
        stepCount: {value: status.stepCount, format: 'uint32', length: 1},
        invalidCount: {value: status.invalidCount, format: 'uint32', length: 1},
        unresolvedCount: {value: status.unresolvedCount, format: 'uint32', length: 1},
        candidateOverflow: {value: status.candidateOverflow, format: 'uint32', length: 1},
        complete: {value: status.complete, format: 'uint32', length: 1},
        approximation: {value: status.approximation, format: 'uint32', length: 1}
      },
      emptyOutputPorts: ['positions', 'velocities', 'validity', 'arrived'],
      createContributor: getView =>
        new GPUCrowdSimulation({
          id,
          grid,
          cellSizeMode,
          spatialContext,
          maximumSteps,
          positions: getView('initialPositions', 'float32x2'),
          velocities: getView('initialVelocities', 'float32x2'),
          goals: getView('goals', 'float32x2'),
          parameters: getView('parameters', 'float32'),
          navigation:
            'kind' in navigation
              ? {
                  kind: navigation.kind,
                  count: navigation.count,
                  agentDestinationRows: getView('agentDestinationRows', 'uint32'),
                  values: getView('navigation', 'float32'),
                  validity:
                    navigation.validity === undefined
                      ? undefined
                      : getView('navigationValidity', 'uint32')
                }
              : {
                  ...navigation,
                  storage: {kind: 'buffer', values: getView('navigation', 'float32')},
                  validity:
                    navigation.validity === undefined
                      ? undefined
                      : getView('navigationValidity', 'uint32')
                },
          passability: {
            ...passability,
            storage: {kind: 'buffer', values: getView('passability', 'uint32')},
            validity:
              passability.validity === undefined
                ? undefined
                : getView('passabilityValidity', 'uint32')
          },
          output: {
            positions: getView<'float32x2'>('positions'),
            velocities: getView<'float32x2'>('velocities'),
            validity: getView<'uint32'>('validity'),
            arrived: getView<'uint32'>('arrived'),
            arrivalCount: getView<'uint32'>('arrivalCount'),
            density: {
              values: getView<'float32'>('density'),
              validity: getView<'uint32'>('densityValidity')
            },
            status: {
              stepCount: getView<'uint32'>('stepCount'),
              invalidCount: getView<'uint32'>('invalidCount'),
              unresolvedCount: getView<'uint32'>('unresolvedCount'),
              candidateOverflow: getView<'uint32'>('candidateOverflow'),
              complete: getView<'uint32'>('complete'),
              approximation: getView<'uint32'>('approximation')
            }
          }
        })
    });
  }
}

function snapshotOperationBand<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  band: CrowdOperationBand<Format>,
  format: Format
): CrowdOperationBand<Format> {
  validateRequirement(id, band != null, `${name} must supply a ${format} buffer band`);
  const captured = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateCrowdBandMetadata(id, name, captured, format);
  const storage =
    captured.storage && captureConstructionFields(captured.storage, ['kind', 'values']);
  validateRequirement(
    id,
    storage?.kind === 'buffer',
    `${name}.storage must use ${format} buffer storage`
  );
  return {...captured, storage};
}
