// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spyOnGraphEntries} from '../../../../../test/utils/graph-entry-spy';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import type {
  OperationRunSpec,
  RunBuffer,
  RunBuilder,
  RunFormat
} from '../../../../../website/src/gpu/runs/define-run';
import scene from '../../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/terrain-flow-field';
import type {createTerrainInputsWithDetail} from '../../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/shared/terrain';

type TerrainInputs = Awaited<ReturnType<typeof createTerrainInputsWithDetail>>;
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {createCPUGraphMemory} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {computeTerrainFlowField} from '../../gpu-terrain/terrain-flow-field/terrain-flow-field-oracle';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: (specification: unknown) => specification
}));

it('traces a 45-degree wind toward the northeast in north-first image rows', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph<void>(device);
    const memory = createCPUGraphMemory();
    spyOnGraphEntries(graph).mockImplementation(() => {});
    const views = new Map<string, RunBuffer['view']>();
    const allocate: RunBuilder['allocate'] = <Format extends RunFormat>(
      id: string,
      format: Format,
      length: number
    ): RunBuffer<Format> => {
      const view = createTransientView(graph, id, format, length);
      views.set(id, view);
      return {
        id,
        format,
        length,
        view,
        buffer: device.createBuffer({
          byteLength: length * getGPUVectorFormatInfo(format).byteLength
        }),
        write: data => memory.write(view, data)
      };
    };
    const builder: RunBuilder = {
      graph,
      device,
      allocate,
      upload(id, format, data) {
        const result = allocate(
          id,
          format,
          data.byteLength / getGPUVectorFormatInfo(format).byteLength
        );
        result.write(data);
        return result;
      },
      own: resource => resource
    };
    const specification = scene as unknown as OperationRunSpec<
      TerrainInputs,
      Record<string, RunBuffer>
    >;
    const terrain: TerrainInputs = {
      columns: 2,
      rows: 2,
      cellCount: 4,
      cellSize: 1,
      grid: makeGPURasterMetadata({width: 2, height: 2, cellSize: 1, rowDirection: 'north'}),
      elevation: Float32Array.of(0, 1, 2, 3),
      elevationRange: [0, 3],
      pitCells: new Uint32Array(),
      detail: {columns: 2, rows: 2, elevation: Float32Array.of(0, 1, 2, 3)}
    };
    const controls = {windDirection: 45, verticalExaggeration: 0};
    const {update} = specification.build(builder, terrain, controls);
    update!(controls);
    const settings = memory.readFloat32(views.get('flow-field-parameters')!);
    const velocities = computeTerrainFlowField({
      grid: terrain.grid,
      elevation: terrain.elevation,
      settings: {wind: [settings[4], settings[5]], verticalExaggeration: settings[6]}
    });
    const velocity = Math.fround(Math.SQRT1_2);
    expect(Array.from(velocities)).toEqual(
      Array.from({length: 8}, (_, component) => (component % 2 === 0 ? velocity : -velocity))
    );
    // LIC uses the same raster-local frame: a negative second component moves to a lower row index.
    expect(memory.readFloat32(views.get('lic-parameters')!)[7]).toBe(0.5);
  } finally {
    device.destroy();
  }
});
