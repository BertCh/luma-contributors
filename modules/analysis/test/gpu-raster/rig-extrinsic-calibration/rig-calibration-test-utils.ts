// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import type {GPURigExtrinsicCalibrationOutput} from '../../../src/raster-analysis/rig-extrinsic-calibration/gpu-rig-extrinsic-calibration';
import {RIG_STATUS_FIELDS} from '../../../src/raster-analysis/rig-extrinsic-calibration/gpu-rig-extrinsic-calibration';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32
} from '../../utils/gpu-contributor-test-utils';

type RigTestFormat = 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32';

export function createRigTestGraph(device: Device, cameraCount: number, edgeCount: number) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const input = <Format extends RigTestFormat>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array,
    length?: number
  ) => {
    const buffer = track(createInputBuffer(device, data));
    return {view: importGraphBuffer(graph, name, buffer, format, length), buffer};
  };
  const output = <Format extends RigTestFormat>(
    name: string,
    format: Format,
    length: number,
    components = 1
  ) => {
    const buffer = track(createOutputBuffer(device, length * components));
    return {
      view: importGraphBuffer(graph, name, buffer, format, length),
      read: () => (format === 'uint32' ? readUint32(buffer) : readFloat32(buffer))
    };
  };
  const cameraToRig = output('camera-to-rig-out', 'float32', 12 * cameraCount);
  const validity = output('validity-out', 'uint32', cameraCount);
  const residuals = output('residuals-out', 'float32x2', cameraCount, 2);
  const edgeCounts = output('edge-counts-out', 'uint32', cameraCount);
  const edgeStatus = output('edge-status-out', 'uint32', edgeCount);
  const scalarOutputs = {
    code: output('code-out', 'uint32', 1),
    complete: output('complete-out', 'uint32', 1),
    inputIncomplete: output('input-incomplete-out', 'uint32', 1),
    iterationCount: output('iteration-count-out', 'uint32', 1),
    converged: output('converged-out', 'uint32', 1),
    iterationLimitReached: output('iteration-limit-reached-out', 'uint32', 1)
  };
  const rigOutput: GPURigExtrinsicCalibrationOutput = {
    cameraToRig: cameraToRig.view,
    validity: validity.view,
    residuals: residuals.view,
    edgeCounts: edgeCounts.view,
    edgeStatus: edgeStatus.view,
    status: {
      code: scalarOutputs.code.view,
      complete: scalarOutputs.complete.view,
      inputIncomplete: scalarOutputs.inputIncomplete.view,
      iterationCount: scalarOutputs.iterationCount.view,
      converged: scalarOutputs.converged.view,
      iterationLimitReached: scalarOutputs.iterationLimitReached.view
    }
  };
  return {
    graph,
    input,
    output,
    rigOutput,
    async read() {
      const [transformWords, valid, residualWords, counts, edgeCodes, scalars] = await Promise.all([
        cameraToRig.read(),
        validity.read(),
        residuals.read(),
        edgeCounts.read(),
        edgeStatus.read(),
        Promise.all(
          RIG_STATUS_FIELDS.map(
            async name => [name, (await scalarOutputs[name].read())[0]] as const
          )
        )
      ]);
      return {
        cameraToRig: transformWords,
        validity: valid,
        residuals: residualWords,
        edgeCounts: counts,
        edgeStatus: edgeCodes,
        status: Object.fromEntries(scalars) as Record<(typeof RIG_STATUS_FIELDS)[number], number>
      };
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

export type RigTestFixture = ReturnType<typeof createRigTestGraph>;
type CompiledRigTestGraph = ReturnType<RigTestFixture['graph']['compile']>;

export async function withRigTestGraph<Result>(
  device: Device,
  cameraCount: number,
  edgeCount: number,
  run: (fixture: RigTestFixture, compile: () => CompiledRigTestGraph) => Promise<Result>
): Promise<Result> {
  const fixture = createRigTestGraph(device, cameraCount, edgeCount);
  let compiled: CompiledRigTestGraph | undefined;
  try {
    return await run(fixture, () => (compiled = fixture.graph.compile()));
  } finally {
    try {
      compiled?.destroy();
    } finally {
      fixture.destroy();
    }
  }
}
