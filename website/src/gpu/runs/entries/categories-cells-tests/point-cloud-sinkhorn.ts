// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointCloudSinkhornParameterValues,
  GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH,
  GPUPointCloudSinkhorn
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {parameters} from './point-cloud-sinkhorn.parameters';

const REST = [0.62, 0.45] as const;
// Fold the analytic line fixture into two dimensions and give the target a third point to move.
const SOURCE_MASS = Float32Array.of(2, 2);
const TARGET_MASS = Float32Array.of(3, 3, 2);
const SOURCE_COUNT = SOURCE_MASS.length;
const TARGET_COUNT = TARGET_MASS.length;

export default defineOperationRun({
  parameters,
  caption:
    'Links show how much mass moves between two synthetic clouds. Dot sizes show the two marginals. Drag the middle target dot to change the coupling.',
  createInputs: ({world}) => ({
    sourcePositions: Float32Array.of(0.15 * world.width, 0.76, 0.29 * world.width, 0.25),
    targetPositions: Float32Array.of(
      0.75 * world.width,
      0.79,
      0.83 * world.width,
      0.26,
      REST[0] * world.width,
      1 - REST[1]
    )
  }),
  build(builder, inputs, values) {
    const sourcePositions = builder.upload('source-positions', 'float32x2', inputs.sourcePositions);
    const targetPositions = builder.upload('target-positions', 'float32x2', inputs.targetPositions);
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH
    );
    const sourceLogMass = builder.allocate('source-log-mass', 'float32', SOURCE_COUNT);
    const targetLogMass = builder.allocate('target-log-mass', 'float32', TARGET_COUNT);
    const sourcePotential = builder.allocate('source-potential', 'float32', SOURCE_COUNT);
    const targetPotential = builder.allocate('target-potential', 'float32', TARGET_COUNT);
    const sourceMarginal = builder.allocate('source-marginal', 'float32', SOURCE_COUNT);
    const targetMarginal = builder.allocate('target-marginal', 'float32', TARGET_COUNT);
    const transportCost = builder.allocate('transport-cost', 'float32', 1);
    const marginalError = builder.allocate('marginal-error', 'float32', 1);
    const iterationCount = builder.allocate('iteration-count', 'uint32', 1);
    builder.graph.add(
      new GPUPointCloudSinkhorn({
        sourcePositions: sourcePositions.view,
        targetPositions: targetPositions.view,
        sourceMass: builder.upload('source-mass', 'float32', SOURCE_MASS).view,
        targetMass: builder.upload('target-mass', 'float32', TARGET_MASS).view,
        parameters: parameterBuffer.view,
        maximumIterations: values.maximumIterations,
        output: {
          sourceLogMass: sourceLogMass.view,
          targetLogMass: targetLogMass.view,
          sourcePotential: sourcePotential.view,
          targetPotential: targetPotential.view,
          sourceMarginal: sourceMarginal.view,
          targetMarginal: targetMarginal.view,
          transportCost: transportCost.view,
          marginalError: marginalError.view,
          validity: builder.allocate('validity', 'uint32', 1).view,
          status: {
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationCount: iterationCount.view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        sourcePositions,
        targetPositions,
        parameterBuffer,
        sourceLogMass,
        targetLogMass,
        sourcePotential,
        targetPotential,
        sourceMarginal,
        targetMarginal,
        transportCost,
        marginalError,
        iterationCount
      },
      update(current) {
        targetPositions.write(inputs.targetPositions);
        parameterBuffer.write(getGPUPointCloudSinkhornParameterValues({epsilon: current.epsilon}));
      }
    };
  },
  rebuildOn: ['maximumIterations'],
  async afterRun({outputs, read, upload}) {
    // Reconstruct the six illustrative links from the GPU factors using the public float32 rules.
    const readFloats = async (buffer: RunBuffer<'float32' | 'float32x2'>) => {
      const length = buffer.length * (buffer.format === 'float32x2' ? 2 : 1);
      const bytes = await read(buffer, 0, length * 4);
      return new Float32Array(bytes.buffer, bytes.byteOffset, length);
    };
    const [
      sourcePoints,
      targetPoints,
      packed,
      sourceLogMass,
      targetLogMass,
      sourcePotential,
      targetPotential
    ] = await Promise.all([
      readFloats(outputs.sourcePositions),
      readFloats(outputs.targetPositions),
      readFloats(outputs.parameterBuffer),
      readFloats(outputs.sourceLogMass),
      readFloats(outputs.targetLogMass),
      readFloats(outputs.sourcePotential),
      readFloats(outputs.targetPotential)
    ]);
    const segments = new Float32Array(SOURCE_COUNT * TARGET_COUNT * 4);
    const masses = new Float32Array(SOURCE_COUNT * TARGET_COUNT);
    const round = Math.fround;
    for (let row = 0; row < SOURCE_COUNT; row++) {
      for (let column = 0; column < TARGET_COUNT; column++) {
        const index = row * TARGET_COUNT + column;
        const sourceX = sourcePoints[row * 2];
        const sourceY = sourcePoints[row * 2 + 1];
        const targetX = targetPoints[column * 2];
        const targetY = targetPoints[column * 2 + 1];
        segments.set([sourceX, sourceY, targetX, targetY], index * 4);
        const differenceX = round(sourceX - targetX);
        const differenceY = round(sourceY - targetY);
        const cost = round(round(differenceX ** 2) + round(differenceY ** 2));
        const product = round(cost * packed[2]);
        const scaledCost = product >= 2 ** -126 ? product : 0;
        const high = Math.max(sourcePotential[row], targetPotential[column]);
        const low = Math.min(sourcePotential[row], targetPotential[column]);
        const shift =
          -low > scaledCost
            ? round(round(high + low) - scaledCost)
            : round(round(high - scaledCost) + low);
        masses[index] = Math.exp(round(round(sourceLogMass[row] + targetLogMass[column]) + shift));
      }
    }
    return {
      segments: upload('coupling-links', 'float32x4', segments),
      masses: upload('coupling-mass', 'float32', masses)
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move the target',
    rest: REST,
    resolve(pointer, {inputs, outputs, world, peek}) {
      const x = Math.fround(Math.max(0.08, Math.min(0.92, pointer.unitX)) * world.width);
      const y = Math.fround(1 - Math.max(0.1, Math.min(0.76, pointer.unitY)));
      const moved = inputs.targetPositions[4] !== x || inputs.targetPositions[5] !== y;
      inputs.targetPositions[4] = x;
      inputs.targetPositions[5] = y;
      const cost = peek(outputs.transportCost)?.[0];
      const residual = peek(outputs.marginalError)?.[0];
      const sweeps = peek(outputs.iterationCount)?.[0];
      return {
        rerun: moved,
        glyphs: [{shape: 'ring', at: [x, y], radius: 0.034}],
        readout: `cost ${cost?.toFixed(3) ?? '…'} · L1 ${residual?.toExponential(1) ?? '…'} · ${sweeps ?? '…'} sweeps`
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'dots', context: true, positions: outputs.sourcePositions, radius: 5},
    {layer: 'dots', context: true, positions: outputs.targetPositions, radius: 5},
    ...(extra
      ? [
          {
            layer: 'lines' as const,
            segments: extra.segments,
            segmentValues: extra.masses,
            range: [0, 0.375] as [number, number],
            radius: 3,
            fade: true
          }
        ]
      : []),
    {
      layer: 'dots',
      positions: outputs.sourcePositions,
      values: outputs.sourceMarginal,
      range: [0, 0.75],
      radius: 8,
      sizeByValue: true
    },
    {
      layer: 'dots',
      positions: outputs.targetPositions,
      values: outputs.targetMarginal,
      range: [0, 0.75],
      radius: 8,
      sizeByValue: true
    }
  ]
});
