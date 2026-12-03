// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUEnsembleCMAES} from '../../src/analysis-core/index';
import {createSearchFixture} from './cma-es/ensemble-cma-es-fixture';
import {
  createKernelAuditContext,
  getDeclaredNodes,
  recordShaderModules
} from './kernel-audit/kernel-audit-context';
import {auditWGSLModule} from './kernel-audit/kernel-audit-wgsl';

import {describe, expect, it, vi} from 'vitest';
import {FITTING_KERNEL_AUDIT_CASES} from './kernel-audit/cases-fitting-kernels';
import {auditKernelCase, formatKernelAuditFindings} from './kernel-audit/kernel-audit-runner';

// The library-wide discovery includes core; retain this focused suite for fitting-kernel changes.
describe('kernel audit: shared fitting kernels', () => {
  it('audits hosted publication of 256 scores and the completion token', async () => {
    const {device, ...context} = createKernelAuditContext('ensemble-cma-es-hosted');
    const {props} = createSearchFixture(device, Array(100).fill(0), 256);
    const stopBeforeSubmitting = new Error('stop after observing hosted compilation');
    const optimizer = new GPUEnsembleCMAES({...props, maximumIterations: 1});
    const compile = vi
      .spyOn(GPUCommandGraph.prototype, 'compileAsync')
      .mockImplementation(async function (this: GPUCommandGraph) {
        const nodes = getDeclaredNodes({...context, device, graph: this});
        const publication = nodes.find(
          node => (node as {id: string}).id === 'ensemble-cma-es-complete-generation'
        ) as {workload: {maximumInvocationCount: number}} | undefined;
        expect(publication?.workload.maximumInvocationCount).toBe(257);
        let publicationCount = 0;
        recordShaderModules([...nodes], module => {
          if (module.nodeId !== 'ensemble-cma-es-complete-generation') return;
          publicationCount++;
          expect(auditWGSLModule(module.source, module.constants, module.declaredBindings)).toEqual(
            []
          );
        });
        expect(publicationCount).toBe(1);
        throw stopBeforeSubmitting;
      });
    try {
      await expect(optimizer.run()).rejects.toBe(stopBeforeSubmitting);
      expect(compile).toHaveBeenCalledTimes(1);
    } finally {
      compile.mockRestore();
      optimizer.destroy();
      device.destroy();
    }
  });
  for (const auditCase of FITTING_KERNEL_AUDIT_CASES) {
    it(`${auditCase.exportName} ${auditCase.name}`, () => {
      const result = auditKernelCase(auditCase);
      if (result.rejected) {
        expect(result.nodeCount).toBe(0);
        return;
      }
      expect(result.findings, formatKernelAuditFindings(result.findings)).toEqual([]);
      expect(result.nodeCount).toBeGreaterThan(0);
    });
  }
});
