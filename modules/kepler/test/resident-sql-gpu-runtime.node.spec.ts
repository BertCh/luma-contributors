// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, ComputePipeline, type ComputePipelineProps, type Device} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {CompiledGPUCommandGraph, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUSQLQuery} from '@luma.gl/graph/gpu-sql';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {KeplerComputeSession} from '../src/session/compute-session';
import {ResidentSqlGpuRuntime} from '../../../examples/deck/kepler-compute/src/resident-sql-gpu-runtime';
import * as distinct from '../../../examples/deck/kepler-compute/src/resident-sql-distinct';

class PlanningPipeline extends ComputePipeline {
  readonly device: Device;
  readonly handle = null;

  constructor(device: Device, props: ComputePipelineProps) {
    super(device, props);
    this.device = device;
  }

  setBindings(): void {}
  protected override destroyHandle(): void {}
}

test.each([
  {
    sql: 'SELECT x FROM observations WHERE x > 0',
    expectedIds: ['sql-out-x-0']
  },
  {
    sql: 'SELECT * FROM observations WHERE "x-validity" > 0',
    expectedIds: ['sql-out-x-0', 'sql-out-x-validity-0', 'sql-out-4']
  }
])('gather preserves legacy resource IDs when possible for $sql', async ({sql, expectedIds}) => {
  const device = createPlanningDevice();
  const session = new KeplerComputeSession({
    device,
    memoryBudgetBytes: 16 * 1024 * 1024
  });
  const runtime = new ResidentSqlGpuRuntime(session);
  const compileQuery = GPUSQLQuery.prototype.compile;
  const compile = vi.spyOn(GPUSQLQuery.prototype, 'compile').mockImplementation(function (
    this: GPUSQLQuery,
    graph
  ) {
    const compiled = compileQuery.call(this, graph);
    const selectedCount = compiled.selectedCounts.data[0];
    const buffer =
      selectedCount.buffer instanceof Buffer ? selectedCount.buffer : selectedCount.buffer.buffer;
    buffer.write(new Uint32Array([1]), selectedCount.byteOffset);
    return compiled;
  });
  // Execute the real planning and publication paths while supplying the selected count above.
  const encode = vi
    .spyOn(CompiledGPUCommandGraph.prototype, 'encode')
    .mockReturnValue({} as ReturnType<CompiledGPUCommandGraph['encode']>);
  const importBuffer = vi.spyOn(GPUCommandGraph.prototype, 'importBuffer');
  try {
    session.importArrowDataset({
      id: 'observations',
      table: new arrow.Table({
        x: sql.startsWith('SELECT *')
          ? arrow.vectorFromArray([1, null], new arrow.Int32())
          : arrow.makeVector(new Int32Array([1, 0])),
        'x-validity': arrow.makeVector(new Uint32Array([1, 0]))
      })
    });
    const result = await runtime.execute(runtime.planner.query(sql));
    expect(result).toMatchObject({
      rowCount: 1,
      materialization: 'resident'
    });
    expect(
      importBuffer.mock.calls.map(([props]) => props.id).filter(id => id?.startsWith('sql-out-'))
    ).toEqual(expectedIds);
  } finally {
    importBuffer.mockRestore();
    encode.mockRestore();
    compile.mockRestore();
    runtime.destroy();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

function createPlanningDevice(): NullDevice {
  const device = new NullDevice({
    _cachePipelines: false,
    _cacheShaders: false
  });
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.defineProperty(device.limits, 'maxComputeWorkgroupsPerDimension', {
    value: 65535
  });
  Object.defineProperty(device.limits, 'maxBufferSize', {value: 2 ** 30});
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {
    value: 2 ** 28
  });
  Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {
    value: 16
  });
  vi.spyOn(device, 'createComputePipeline').mockImplementation(
    props => new PlanningPipeline(device, props!)
  );
  return device;
}

test('plain uint32 grouping retains the dense plan under a 100 KiB allowance', async () => {
  const device = createPlanningDevice();
  const readDistinct = vi.spyOn(distinct, 'findResidentSqlDistinctKeys');
  const session = new KeplerComputeSession({
    device,
    memoryBudgetBytes: 16 * 1024 * 1024
  });
  const runtime = new ResidentSqlGpuRuntime(session);
  let headroom;
  try {
    session.importArrowDataset({
      id: 'keys',
      table: new arrow.Table({
        k: arrow.makeVector(Uint32Array.from({length: 4096}, (_, row) => row % 2))
      })
    });
    const allowance = 100 * 1024;
    headroom = session.registry.reserveMemory(
      session.registry.memoryUsage.availableBytes - allowance
    );
    const sql = 'SELECT k, COUNT(*) AS n FROM keys GROUP BY k';
    readDistinct.mockResolvedValueOnce([0, 1]);
    const dense = runtime.planner.query(sql);
    if (dense.kind !== 'dataframe' || !dense.refine) throw new Error('Expected dense refinement');
    const resolved = await dense.refine();
    try {
      expect(resolved.query.explain().execution).toBe('dense-grouping');
      const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile');
      try {
        const compiled = resolved.query.compile(new GPUCommandGraph(device));
        try {
          expect(compile.mock.results[0].value.stats.physicalTransientResourceBytes).toBeLessThan(
            allowance
          );
        } finally {
          compiled.destroy();
        }
      } finally {
        compile.mockRestore();
      }
    } finally {
      resolved.release();
    }
  } finally {
    headroom?.release();
    readDistinct.mockRestore();
    runtime.destroy();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});
