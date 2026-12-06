// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {maskWGSLComments} from '@luma.gl/shaders/wgsl';
import {expect, it, vi} from 'vitest';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../../modules/analysis/src/testing/gpu-contributor-test-utils';
import {WalkaroundPipeline} from '../walkaround/src/pipeline';
import {ReplayPipeline} from './src/pipeline';
import {CAMERAS} from './src/scene';

it('assembles the rig and Walkaround TSDF passes without duplicate shader declarations', () => {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {
    maxBindingsPerBindGroup: 1000,
    maxBindGroups: 4,
    maxBufferSize: 256 * 1024 * 1024,
    maxStorageBuffersPerShaderStage: 12,
    minStorageBufferOffsetAlignment: 256
  });
  const addPass = vi.spyOn(GPUCommandGraph.prototype, 'addComputePass');
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compile')
    .mockReturnValue({destroy() {}} as ReturnType<GPUCommandGraph['compile']>);
  const passIds = [
    'fuse-north',
    'fuse-east',
    'fuse-south',
    'fuse-west',
    'depth-tsdf-fusion'
  ].flatMap(id => [`${id}-prepare`, `${id}-integrate`]);
  let rig: ReplayPipeline | undefined;
  let walkaround: WalkaroundPipeline | undefined;
  let estimatedWalkaround: WalkaroundPipeline | undefined;
  try {
    rig = new ReplayPipeline(device, CAMERAS);
    walkaround = new WalkaroundPipeline(device);
    estimatedWalkaround = new WalkaroundPipeline(device, {
      kind: 'replay',
      mapWithEstimatedPose: true
    });
    const passes = addPass.mock.calls
      .map(([pass]) => pass)
      .filter(pass => passIds.includes(pass.id));
    expect(passes.map(pass => pass.id).sort()).toEqual(
      [...passIds, 'depth-tsdf-fusion-prepare', 'depth-tsdf-fusion-integrate'].sort()
    );
    const shaders = getParsedKernelSources(passes);
    expect(shaders.size).toBe(passIds.length);
    for (const {id, source} of shaders.configurations) {
      // The reflector can parse repeated functions. WebGPU rejects them at module scope.
      const names = new Set<string>();
      const repeated = new Set<string>();
      for (const [, name] of maskWGSLComments(source).matchAll(/\b(?:fn|struct|alias)\s+(\w+)/g)) {
        if (names.has(name)) repeated.add(name);
        names.add(name);
      }
      expect([...repeated], id).toEqual([]);
    }
  } finally {
    addPass.mockRestore();
    compile.mockRestore();
    estimatedWalkaround?.destroy();
    walkaround?.destroy();
    rig?.destroy();
    device.destroy();
  }
});
