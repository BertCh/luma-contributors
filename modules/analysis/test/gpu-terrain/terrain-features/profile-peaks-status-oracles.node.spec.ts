// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUProfilePeaks} from '../../../src/gpu-terrain/terrain-features/gpu-profile-peaks';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  computeProfilePeaksOnCPU,
  CPUProfilePeaksOperation
} from '../../../src/gpu-terrain/terrain-features/cpu-profile-peaks-operation';
import {
  PROFILE_STATUS_PORTS,
  PROFILE_STATUS_VALUES,
  PROFILE_STATUS_CASES,
  PROFILE_EMPTY_STATUS,
  createProfileStatusProps
} from './profile-peaks-status-oracles-fixtures';

it('accepts compact-profile dependencies on pending state without a candidate overflow output', () => {
  const device = createNullWebGPUDevice();
  try {
    const variants = [false, true].map(hasCandidateOutput => {
      const graph = new GPUCommandGraph(device);
      const contributor = new GPUProfilePeaks({
        values: createTransientView(graph, 'values', 'float32', 5),
        offsets: createTransientView(graph, 'offsets', 'uint32', 2),
        parameters: createTransientView(graph, 'parameters', 'float32', 1),
        window: 2,
        maximumSuppressionIterations: 0,
        output: {
          peaks: {
            ids: createTransientView(graph, 'ids', 'uint32', 1),
            status: {
              count: createTransientView(graph, 'count', 'uint32', 1),
              overflow: createTransientView(graph, 'overflow', 'uint32', 1),
              candidateOverflow: hasCandidateOutput
                ? createTransientView(graph, 'candidate', 'uint32', 1)
                : undefined
            }
          }
        }
      });
      const nodes = contributor.getCommandNodes(graph);
      const compile = () => ({encode() {}, destroy() {}});
      for (const node of nodes) graph.add(node.type === 'compute' ? {...node, compile} : node);
      graph.addComputePass({
        id: 'readout',
        dependsOn: ['profile-peaks-incomplete'],
        resources: [],
        compile
      });
      const compiled = graph.compile();
      try {
        const order = compiled.stats.nodeOrder;
        expect(order).toContain('profile-peaks-incomplete');
        expect(order.indexOf('profile-peaks-incomplete')).toBeLessThan(order.indexOf('readout'));
      } finally {
        compiled.destroy();
      }
      return nodes.map(node => node.id);
    });
    const [withoutCandidateOutput, withCandidateOutput] = variants;
    expect(withoutCandidateOutput.slice(-2)).toEqual([
      'profile-peaks-incomplete-clear',
      'profile-peaks-incomplete'
    ]);
    expect(withCandidateOutput).toEqual([
      ...withoutCandidateOutput,
      'profile-peaks-publish-unconverged'
    ]);
  } finally {
    device.destroy();
  }
});

for (const testCase of PROFILE_STATUS_CASES) {
  it(`CPU profile status has an independent two-peak oracle: ${testCase.name}`, async () => {
    for (const hasCandidates of [true, false]) {
      const validity = new Uint32Array(10).fill(Number(hasCandidates));
      const inputs = {
        values: new Float32Array(PROFILE_STATUS_VALUES),
        validity,
        offsets: new Uint32Array([0, 10]),
        parameters: new Float32Array([1])
      };
      const expected = hasCandidates ? testCase.expected : PROFILE_EMPTY_STATUS;
      const result = computeProfilePeaksOnCPU(
        inputs.values,
        inputs.offsets,
        inputs.parameters,
        {
          window: 2,
          minimumSide: 1,
          suppressionRadius: 0,
          capacity: testCase.capacity,
          maximumSuppressionIterations: testCase.maximumSuppressionIterations
        },
        validity
      );
      expect(PROFILE_STATUS_PORTS.map(port => Array.from(result[port]))).toEqual(
        expected.map(value => [value])
      );
      const operation = new CPUProfilePeaksOperation(createProfileStatusProps(testCase));
      const output = await operation.execute({
        inputs: Object.fromEntries(
          Object.entries(inputs).map(([port, values]) => [
            port,
            {
              format:
                port === 'values' || port === 'parameters'
                  ? ('float32' as const)
                  : ('uint32' as const),
              length: values.length,
              chunks: [{values, length: values.length}],
              pack: () => values
            }
          ])
        )
      });
      expect(PROFILE_STATUS_PORTS.map(port => Array.from(output[port] as Uint32Array))).toEqual(
        expected.map(value => [value])
      );
    }
  });
}
