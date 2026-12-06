// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import type {RecordedGPUKernelSource} from '../../utils/gpu-contributor-test-utils';

export function dispatchTrackKernel(
  kernel: RecordedGPUKernelSource,
  arrays: Readonly<Record<string, Uint32Array | Float32Array>>
): void {
  const bindings = Object.fromEntries(
    new WgslReflect(kernel.source).storage.map(({binding, name}) => {
      const data = arrays[name];
      if (!data) throw new Error(`Missing Node test storage for ${kernel.id}.${name}`);
      return [binding, data];
    })
  );
  // wgsl_reflect does not model WGSL phony assignments.
  const source = kernel.source.replace(/^\s*_ = [^;]+;$/gm, '');
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
    kernel.entryPoint,
    1,
    {0: bindings},
    {constants: kernel.constants}
  );
}
