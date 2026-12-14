// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatChangeDetection,
  GPUSplatDepth,
  GPUSplatDepthToPointCloud,
  GPUSplatFrame,
  GPUSplatNormals,
  type GPUSplatDepthRasterPort
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {createSplatChangeAuditProps} from '../analysis-core/kernel-audit/cases-splat-change';
import {createSplatFrameAuditProps} from '../analysis-core/kernel-audit/cases-splat-frame';
import {createKernelAuditContext} from '../analysis-core/kernel-audit/kernel-audit-context';

const CONSUMERS = [
  ['normals', 'depthRaster.status'],
  ['depth-to-point-cloud', 'depthRaster.status'],
  ['change-detection', 'before.depthRaster.status'],
  ['change-detection', 'after.depthRaster.status']
] as const;

function withDepthRaster(
  name: (typeof CONSUMERS)[number][0],
  path: string,
  check: (
    depthRaster: GPUSplatDepthRasterPort,
    getNodes: (raster: GPUSplatDepthRasterPort) => readonly GPUCommandNode<void>[]
  ) => void
) {
  const {device, graph, view} = createKernelAuditContext(`splat-${name}`);
  try {
    const frame = new GPUSplatFrame(
      createSplatFrameAuditProps(
        {view},
        {width: 1, height: 1, tileSize: 1, rowCount: 1, pairCapacity: 1}
      )
    );
    const candidateOverflow = view('uint32', 1);
    const depth = new GPUSplatDepth({
      frame: frame.port,
      output: {
        firstSurface: {depth: view('float32', 1), validity: view('uint32', 1)},
        status: {candidateOverflow}
      }
    });
    const depthRaster = depth.port.firstSurface;
    const outputLoss = view('uint32', 1);
    if (name === 'normals') {
      const output = {
        normals: view('float32x3', 1),
        validity: view('uint32', 1),
        status: {candidateOverflow: outputLoss}
      };
      check(depthRaster, raster =>
        new GPUSplatNormals({
          method: 'depth',
          space: 'scene',
          depthRaster: raster,
          output
        }).getCommandNodes(graph)
      );
    } else if (name === 'depth-to-point-cloud') {
      const output = {
        positions: view('float32x3', 1),
        validity: view('uint32', 1),
        status: {invalidDepthCount: view('uint32', 1), candidateOverflow: outputLoss}
      };
      check(depthRaster, raster =>
        new GPUSplatDepthToPointCloud({depthRaster: raster, output}).getCommandNodes(graph)
      );
    } else {
      const {output, before, parameters} = createSplatChangeAuditProps(view, 1, 1);
      const raw = {
        ...before,
        depthKind: 'z',
        cameraKind: depthRaster.cameraKind,
        splatDepth: depthRaster.splatDepth
      } as const;
      const {gainVolume: _gainVolume, lossVolume: _lossVolume, ...status} = output.status;
      check(depthRaster, raster => {
        const typed = {
          ...raw,
          depthRaster: raster,
          surface: undefined,
          validity: undefined,
          surfaceStatus: undefined
        };
        return new GPUSplatChangeDetection({
          width: 1,
          height: 1,
          surfaceKind: 'depth',
          before: path.startsWith('before') ? typed : raw,
          after: path.startsWith('after') ? typed : raw,
          parameters,
          output: {...output, status}
        }).getCommandNodes(graph);
      });
    }
  } finally {
    device.destroy();
  }
}

it.each(CONSUMERS)('%s requires both loss words at %s', (name, path) => {
  withDepthRaster(name, path, (raster, getNodes) => {
    for (const field of ['precisionCullCount', 'candidateOverflow'] as const) {
      const status = {...raster.status};
      const incomplete = {...raster, status: {...status, [field]: undefined}};
      expect(() => getNodes(incomplete as GPUSplatDepthRasterPort)).toThrow(
        `gpu-splat-${name} ${path}.${field} must be given`
      );
    }
  });
});

it.each(CONSUMERS)('%s captures hidden and inherited loss views once at %s', (name, path) => {
  withDepthRaster(name, path, (raster, getNodes) => {
    const {candidateOverflow, precisionCullCount} = raster.status;
    const getCapacity = vi.fn().mockReturnValueOnce(candidateOverflow);
    const getPrecision = vi.fn().mockReturnValueOnce(precisionCullCount);
    const getCameraParameters = vi.fn().mockReturnValueOnce(raster.cameraParameters);
    const status = Object.defineProperty(
      Object.create({
        get candidateOverflow() {
          return getCapacity();
        }
      }),
      'precisionCullCount',
      {get: getPrecision}
    );
    const describedDepth = Object.defineProperty({...raster, status}, 'cameraParameters', {
      get: getCameraParameters
    });
    const resources = getNodes(describedDepth).flatMap(node => node.resources ?? []);
    expect(getCapacity).toHaveBeenCalledOnce();
    expect(getPrecision).toHaveBeenCalledOnce();
    expect(getCameraParameters).toHaveBeenCalledOnce();
    for (const buffer of [candidateOverflow, precisionCullCount]) {
      expect(resources).toContainEqual({buffer, usage: 'storage-read'});
    }
  });
});
