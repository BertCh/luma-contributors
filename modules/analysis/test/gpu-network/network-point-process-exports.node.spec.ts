// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUNetworkInhomogeneousK as PublicGPUNetworkInhomogeneousK,
  GPUNetworkKernelDensity as PublicGPUNetworkKernelDensity
} from '@luma-contributors/analysis/gpu-network';
import {GPUNetworkInhomogeneousK} from '../../src/gpu-network/network-point-process/gpu-network-inhomogeneous-k';
import {GPUNetworkKernelDensity} from '../../src/gpu-network/network-point-process/gpu-network-kernel-density';

it('exports the two point-process constructors directly from the public network entry', () => {
  expect(PublicGPUNetworkInhomogeneousK).toBe(GPUNetworkInhomogeneousK);
  expect(PublicGPUNetworkKernelDensity).toBe(GPUNetworkKernelDensity);
});
