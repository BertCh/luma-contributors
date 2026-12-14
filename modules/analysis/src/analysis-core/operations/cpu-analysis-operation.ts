// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  cpuCallback,
  gpuCommand,
  type GPUCommandOperation,
  type GPUCommandProps,
  gpuGraphOperationConfiguration,
  type CPUCallbackProps,
  type GPUGraphOperationContract
} from '@luma.gl/graph/api';

type AnalysisCallback = CPUCallbackProps & {
  readonly type: 'cpu';
  readonly contract: GPUGraphOperationContract;
};

// Mixed execution checks the identity of the configured callback. Derive the base from a
// public callback so analysis subclasses retain their own methods and that identity.
const CallbackBase: new (props: CPUCallbackProps) => AnalysisCallback = Object.getPrototypeOf(
  cpuCallback[gpuGraphOperationConfiguration]({
    id: 'analysis-callback',
    inputs: {},
    outputs: {},
    execute: () => ({})
  })
).constructor;

/** Host stage of a mixed analysis program. */
export class CPUAnalysisOperation extends CallbackBase {}

export const AnalysisCommandOperation: new (props: GPUCommandProps) => GPUCommandOperation =
  Object.getPrototypeOf(
    gpuCommand[gpuGraphOperationConfiguration]({
      id: 'analysis-command',
      ports: {},
      contract: {values: []},
      createNodes: () => []
    })
  ).constructor;
