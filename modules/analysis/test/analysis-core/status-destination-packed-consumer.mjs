// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Runs inside the isolated packed consumer so both package conditions resolve there. */
export async function checkPackedStatusDestinations(packageName = '@luma-contributors/analysis') {
  const {default: assert} = await import('node:assert/strict');
  const {createRequire} = await import('node:module');
  const {Buffer} = await import('@luma.gl/core');
  const {NullDevice} = await import('@luma.gl/core/test-utils');
  const {createTransientView, GPUCommandGraph} = await import('@luma.gl/graph/gpu-core');
  const {GPUData} = await import('@luma.gl/graph/gpu-data');
  const require = createRequire(import.meta.url);
  const requiredGraph = require('@luma.gl/graph/gpu-core');
  const spatialEntry = `${packageName}/gpu-spatial-analysis`;
  const {GPUTransitionDiagnostics} = require(spatialEntry);
  const importedSpatial = await import(spatialEntry);
  assert.notStrictEqual(GPUCommandGraph, requiredGraph.GPUCommandGraph);
  assert.notStrictEqual(GPUTransitionDiagnostics, importedSpatial.GPUTransitionDiagnostics);

  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  try {
    const graph = new GPUCommandGraph(device);
    const id = 'packed-import-to-require-status';
    const counts = createTransientView(graph, 'counts', 'uint32', 4);
    const converged = createTransientView(graph, 'converged', 'uint32', 1);
    const steadyStates = createTransientView(graph, 'steady-states', 'float32', 2);
    const completeView = createTransientView(graph, 'complete', 'uint32', 1);
    const completeVector = graph.importGPUVector('complete-vector', {
      length: 1,
      data: [new GPUData({buffer, format: 'uint32', length: 1, ownsBuffer: false})]
    });
    const props = {id, counts, classCount: 2};
    assert.strictEqual(
      new GPUTransitionDiagnostics({...props, output: {steadyStates, status: {converged}}})
        .props.output.status.converged,
      converged
    );
    for (const complete of [completeView, completeVector]) {
      assert.throws(
        () =>
          new GPUTransitionDiagnostics({
            ...props,
            output: {steadyStates, status: {converged, complete}}
          }),
        {message: `${id} output.status.complete has no writer; supported fields: converged`}
      );
    }
  } finally {
    buffer.destroy();
    device.destroy();
  }
}
