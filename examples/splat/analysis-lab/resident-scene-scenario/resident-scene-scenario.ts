// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {Device} from '@luma.gl/core';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {LabBuffers} from '../src/lab-buffers';
import {addSceneComparison} from './scene-comparison';
import {
  CELL_COUNT,
  resolveSceneScenarioOptions,
  SCENE_SCENARIO_ID,
  SCENARIOS,
  type ResidentSceneScenarioOptions
} from './scene-parameters';
import {addSceneReadback, type ResidentSceneReadback, type SceneScalarView} from './scene-readback';
import {addSceneFrame, addSceneRunoff, addSceneSensor, addSceneSurfaces} from './scene-stages';

export type ResidentSceneScenarioReport = ResidentSceneReadback & {readonly complete: boolean};

function prefixColumns(prefix: string, columns: Record<string, SceneScalarView>) {
  return Object.fromEntries(
    Object.entries(columns).map(([name, column]) => [`${prefix}.${name}`, column])
  );
}

/** Build one fixed analysis graph over imported buffers owned by the example's caller. */
export function createResidentSceneScenario(device: Device, options: ResidentSceneScenarioOptions) {
  const {pairCapacity, maximumIterations} = resolveSceneScenarioOptions(options);
  validateRequirement(SCENE_SCENARIO_ID, device?.type === 'webgpu', 'device must be WebGPU');
  const buffers = new LabBuffers(device);
  let comparison: ReturnType<typeof addSceneComparison> | undefined;
  try {
    const frame = addSceneFrame(buffers, pairCapacity);
    const surfaces = addSceneSurfaces(buffers, frame);
    const scenarios = SCENARIOS.map(({name, rainfallRate}) => {
      const {terrain, exposed} = surfaces;
      const runoff = addSceneRunoff(buffers, name, terrain, rainfallRate);
      const sensor = addSceneSensor(
        buffers,
        name,
        terrain,
        exposed.elevations,
        {
          depth: runoff.state.depth,
          validity: runoff.output.validity,
          complete: runoff.output.status.complete
        },
        maximumIterations
      );
      return {name, runoff, sensor};
    });
    comparison = addSceneComparison(buffers, [
      scenarios[0].sensor.comparison,
      scenarios[1].sensor.comparison
    ]);

    const {status: comparisonStatus, ...summary} = comparison.summary;
    const reportColumns = {
      ...prefixColumns('frame', frame.status),
      ...prefixColumns('ground', surfaces.ground.status),
      ...prefixColumns('exposed', surfaces.exposed.status)
    };
    for (const {name, runoff, sensor} of scenarios) {
      const {massBalance, ...runoffStatus} = runoff.output.status;
      const {status: cameraStatus, ...camera} = sensor.output;
      Object.assign(
        reportColumns,
        prefixColumns(`${name}.runoff`, runoffStatus),
        prefixColumns(`${name}.runoff.massBalance`, massBalance),
        prefixColumns(`${name}.camera`, {
          ...camera,
          ...cameraStatus,
          acceptedValidity: sensor.comparison.validity
        })
      );
    }
    Object.assign(reportColumns, prefixColumns('comparison', {...summary, ...comparisonStatus}));
    const readback = addSceneReadback(buffers, reportColumns);

    return {
      buffers,
      frame,
      surfaces,
      scenarios,
      summary: comparison.summary,
      async readReport(): Promise<ResidentSceneScenarioReport> {
        const report = await readback.read();
        const {values} = report;
        const complete =
          values['frame.count'] === values['frame.requiredCount'] &&
          values['frame.overflow'] === 0 &&
          values['frame.invalidCount'] === 0 &&
          values['frame.precisionCullCount'] === 0 &&
          values['ground.validCount'] === CELL_COUNT &&
          values['ground.candidateOverflow'] === 0 &&
          values['exposed.validCount'] === CELL_COUNT &&
          values['exposed.candidateOverflow'] === 0 &&
          scenarios.every(
            ({name}) =>
              values[`${name}.runoff.complete`] === 1 &&
              values[`${name}.camera.complete`] === 1 &&
              values[`${name}.camera.acceptedValidity`] === 1
          ) &&
          values['comparison.complete'] === 1 &&
          values['comparison.validCount'] === SCENARIOS.length;
        return {...report, complete};
      },
      destroy(): void {
        comparison?.destroy();
        readback.destroy();
        buffers.destroy();
      }
    };
  } catch (error) {
    comparison?.destroy();
    buffers.destroy();
    throw error;
  }
}

/** Run the bounded synthetic example once and read a single packed final report. */
export async function runResidentSceneScenario(
  device: Device,
  options: ResidentSceneScenarioOptions = {}
): Promise<ResidentSceneScenarioReport> {
  const scenario = createResidentSceneScenario(device, options);
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    compiled = scenario.buffers.graph.compile();
    const commandEncoder = device.createCommandEncoder();
    try {
      compiled.encode(commandEncoder, {parameters: undefined});
      device.submit(commandEncoder.finish());
    } finally {
      commandEncoder.destroy();
    }
    return await scenario.readReport();
  } finally {
    compiled?.destroy();
    scenario.destroy();
  }
}
