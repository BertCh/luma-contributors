// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUPartitionWindows,
  type GPUPartitionWindowsProps
} from '@luma-contributors/analysis/dataframe-analysis';

import {DATAFRAME_CASES} from './kernel-audit/cases-dataframe';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('dataframe', DATAFRAME_CASES);

// W3-03: source capture and parsing alone cannot establish device module validity.
// Audit every generated module; the lead also runs representative joins on a real device.
import {expect, it} from 'vitest';
import {
  createKernelAuditContext,
  getDeclaredNodes,
  recordShaderModules
} from './kernel-audit/kernel-audit-context';
import {auditWGSLModule} from './kernel-audit/kernel-audit-wgsl';

it('refuses incompatible partition-window context and aliased destinations at construction', () => {
  const context = createKernelAuditContext('GPUPartitionWindows');
  const {graph, view} = context;
  const createProps = (rowCount: number): GPUPartitionWindowsProps => ({
    partitionIds: view('uint32', rowCount),
    timestamps: view('float32', rowCount),
    values: view('float32', rowCount),
    parameters: view('uint32', 2),
    output: {
      rank: view('uint32', Math.max(1, rowCount)),
      lag: view('float32', rowCount),
      lead: view('float32', rowCount),
      sum: view('float32', rowCount),
      validity: view('uint32x3', rowCount),
      status: {count: view('uint32', 1)}
    }
  });
  const expectRefusal = (props: GPUPartitionWindowsProps, message: RegExp) => {
    expect(() => context.construct(GPUPartitionWindows, props)).toThrow(message);
    expect(context.rejectionObservation?.phase).toBe('construction');
    expect(context.rejectionObservation?.after).toEqual(context.rejectionObservation?.before);
  };

  try {
    const active = createProps(3);
    expectRefusal(
      {
        ...active,
        temporalContext: {
          encoding: 'int64-words',
          epoch: 'unix',
          unit: 'second',
          axis: {kind: 'irregular'}
        }
      },
      /^partition-windows temporalContext does not support int64-words times; it reads float32-relative/
    );
    expectRefusal(
      {...active, output: {...active.output, sum: active.output.lag}},
      /^partition-windows output.lag.*output.sum.*must not overlap/
    );

    const empty = createProps(0);
    expectRefusal(
      {...empty, output: {...empty.output, status: {count: empty.output.rank}}},
      /^partition-windows output.status.count and output.rank logical byte ranges must not overlap/
    );
    const parameters = view('uint32', 2);
    const parameterCount = graph.createDataView(parameters.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expectRefusal(
      {...empty, parameters, output: {...empty.output, status: {count: parameterCount}}},
      /^partition-windows output.status.count and parameters logical byte ranges must not overlap/
    );
  } finally {
    context.device.destroy();
  }
});

const joinVariants = DATAFRAME_CASES.filter(
  auditCase =>
    auditCase.exportName === 'GPUKeyLookup' &&
    /every option|rows at the binding limit/.test(auditCase.name)
);
it('W3-03 retains all six join module variants', () => {
  expect(joinVariants).toHaveLength(6);
});
for (const auditCase of joinVariants) {
  it(`W3-03 resolves every scale, accumulation and publication call: ${auditCase.name}`, () => {
    const context = createKernelAuditContext(auditCase.exportName);
    try {
      auditCase.build(context);
      const stages = new Set<string>();
      let moduleCount = 0;
      recordShaderModules(getDeclaredNodes(context), module => {
        moduleCount++;
        for (const stage of ['sum-scale', 'accumulate', 'finish'])
          if (module.nodeId.endsWith(stage)) stages.add(stage);
        expect(
          auditWGSLModule(module.source, module.constants, module.declaredBindings).filter(
            finding => finding.check === 'undeclared call'
          ),
          module.nodeId
        ).toEqual([]);
      });
      expect(moduleCount).toBeGreaterThan(0);
      expect([...stages].sort()).toEqual(['accumulate', 'finish', 'sum-scale']);
    } finally {
      context.device.destroy();
    }
  });
}

it('records the area-adjusted accuracy dispatch overrides and storage slots at capacity', () => {
  const auditCase = DATAFRAME_CASES.find(
    candidate => candidate.exportName === 'GPUAreaAdjustedAccuracy'
  );
  if (!auditCase) throw new Error('Missing maximum-shape area-adjusted accuracy audit case');
  const context = createKernelAuditContext(auditCase.exportName);
  try {
    auditCase.build(context);
    const configurations: [string, Readonly<Record<string, number>>, number | undefined][] = [];
    recordShaderModules(getDeclaredNodes(context), module => {
      configurations.push([
        module.nodeId.replace('area-adjusted-accuracy-', ''),
        module.constants,
        module.declaredBindings?.length
      ]);
    });
    const dispatch = (invocationCount: number) => ({
      INVOCATION_COUNT: invocationCount,
      WGSL_KERNEL_DISPATCH_X: Math.ceil(invocationCount / 32),
      WGSL_KERNEL_DISPATCH_Y: 1
    });
    expect(configurations).toEqual([
      ...Array.from({length: 64}, (_, stratumIndex) => [
        `ingest-${stratumIndex}`,
        {...dispatch(65), STRATUM_INDEX: stratumIndex},
        stratumIndex < 2 ? 7 : 4
      ]),
      ['check-strata', dispatch(64), 4],
      ['summarize-design', dispatch(1), 3],
      ['publish-area-proportions', dispatch(4096), 5],
      ['publish-estimates', dispatch(65), 7],
      ['publish-status', dispatch(1), 6]
    ]);
  } finally {
    context.device.destroy();
  }
});
