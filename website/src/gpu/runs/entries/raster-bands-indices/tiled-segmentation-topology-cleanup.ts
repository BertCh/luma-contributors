// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSegmentationTopologyCleanupParameterValues,
  GPUSegmentationTopologyCleanup,
  GPUTiledSegmentationTopologyCleanup,
  GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH,
  GPU_TILE_SEAM_NEIGHBOR_BITS,
  GPU_TILE_SEAM_NO_LABEL,
  makeGPURasterBand,
  makeGPURasterMetadata,
  type GPUTiledSegmentationTopologyCleanupTile
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {drawRaster} from './support/bands';
import {getCellBox, getCellCenter} from './support/gestures';
import {parameters} from './tiled-segmentation-topology-cleanup.parameters';

// Adapted from the four-tile GPU fixture. The ring crosses each seam around its hole.
// The same-class cells at the top touch without evidence and have distinct instance IDs.
const SCENE = ['..UV..', '.RRRR.', '.RhhR.', '.RhhR.', '.RRRR.', '......'];
const TILE_SIZE = 3;
const TILES = [
  [3, 3, 6, 6],
  [0, 0, 3, 3],
  [0, 3, 3, 6],
  [3, 0, 6, 3]
] as const satisfies readonly GPUTiledSegmentationTopologyCleanupTile['pixelBounds'][];
const TILE_INSTANCE_IDS = [9, 2, 7, 5];

function allocateCleanup(builder: RunBuilder, prefix: string, cellCount: number) {
  const words = (name: string, length = 1) =>
    builder.allocate(`${prefix}-${name}`, 'uint32', length);
  const instanceIds = words('instances', cellCount);
  return {
    instanceIds,
    output: {
      classes: words('classes', cellCount).view,
      instanceIds: instanceIds.view,
      validity: words('validity', cellCount).view,
      status: {
        iterationCount: words('rounds').view,
        converged: words('converged').view,
        iterationLimitReached: words('iteration-limit').view,
        complete: words('complete').view
      }
    }
  };
}

export default defineOperationRun({
  parameters,
  caption:
    'Probe the instance IDs across four tile cores and adjust the cuts to reopen the central hole.',
  createInputs({world}) {
    const rows = SCENE.length;
    const columns = SCENE[0].length;
    const symbols = Array.from(SCENE.join(''));
    const probabilities = Float32Array.from(symbols, symbol => {
      if (symbol === '.') return 0;
      if (symbol === 'h') return 0.375;
      return symbol === 'R' ? 0.625 : 0.875;
    });
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    });
    const middleX = world.width / 2;
    const middleY = world.height / 2;
    const seams = Float32Array.of(
      middleX,
      0,
      middleX,
      world.height,
      0,
      middleY,
      world.width,
      middleY
    );
    const centers = symbols.flatMap((_, index) =>
      getCellCenter({columns, rows}, world, index % columns, Math.floor(index / columns))
    );
    return {
      columns,
      rows,
      symbols,
      probabilities,
      grid,
      seams,
      centers: createPointIndex(centers),
      probe: -1
    };
  },
  build(builder, {columns, symbols, probabilities, grid, seams}) {
    const probability = builder.upload('probability', 'float32', probabilities);
    const settingsLength = GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH;
    const tileSettings = builder.allocate('tile-settings', 'float32', settingsLength);
    const globalSettings = builder.allocate('global-settings', 'float32', settingsLength);
    const tiles = TILES.map((pixelBounds, tileIndex): GPUTiledSegmentationTopologyCleanupTile => {
      const [left, top] = pixelBounds;
      const cellCount = TILE_SIZE * TILE_SIZE;
      const cells = Array.from(
        {length: cellCount},
        (_, index) => (top + Math.floor(index / TILE_SIZE)) * columns + left + (index % TILE_SIZE)
      );
      const tileGrid = makeGPURasterMetadata({width: TILE_SIZE, height: TILE_SIZE});
      const prefix = `tile-${tileIndex}`;
      const tileProbability = builder.upload(
        `${prefix}-probability`,
        'float32',
        Float32Array.from(cells, cell => probabilities[cell])
      );
      const classes = Uint32Array.from(cells, cell =>
        Number(symbols[cell] === 'R' || symbols[cell] === 'U' || symbols[cell] === 'V')
      );
      const instances = Uint32Array.from(cells, cell =>
        symbols[cell] === 'R'
          ? TILE_INSTANCE_IDS[tileIndex]
          : Number(symbols[cell] === 'U' || symbols[cell] === 'V')
      );
      const evidence = Uint32Array.from(cells, cell => {
        if (cell === 8 || cell === 26) return GPU_TILE_SEAM_NEIGHBOR_BITS.east;
        if (cell === 13 || cell === 16) return GPU_TILE_SEAM_NEIGHBOR_BITS.south;
        return 0;
      });
      const {output: cleanup} = allocateCleanup(builder, prefix, cellCount);
      builder.graph.add(
        new GPUSegmentationTopologyCleanup({
          id: `${prefix}-cleanup`,
          grid: tileGrid,
          probability: makeGPURasterBand(tileProbability.view, tileGrid),
          classes: builder.upload(`${prefix}-class-proposals`, 'uint32', classes).view,
          instanceIds: builder.upload(`${prefix}-instance-proposals`, 'uint32', instances).view,
          instanceCount: cellCount,
          maximumIterations: 16,
          parameters: tileSettings.view,
          output: cleanup
        })
      );
      return {
        pixelBounds,
        cleanup,
        seamEvidence: {
          kind: 'neighbor-mask',
          values: builder.upload(`${prefix}-seam-evidence`, 'uint32', evidence).view
        }
      };
    });
    const {instanceIds, output} = allocateCleanup(builder, 'mosaic', probabilities.length);
    builder.graph.add(
      new GPUTiledSegmentationTopologyCleanup({
        grid,
        tiles,
        probability: makeGPURasterBand(probability.view, grid),
        parameters: globalSettings.view,
        maximumIterations: 16,
        output
      })
    );
    return {
      outputs: {probability, instanceIds, seams: builder.upload('seams', 'float32x4', seams)},
      update(values) {
        tileSettings.write(
          getGPUSegmentationTopologyCleanupParameterValues(values.probabilityThreshold, 0.375)
        );
        globalSettings.write(
          getGPUSegmentationTopologyCleanupParameterValues(
            values.probabilityThreshold,
            values.persistenceThreshold
          )
        );
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe an instance',
    rest: [5 / 12, 5 / 12],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const index = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.probe);
      inputs.probe = index;
      const column = index % inputs.columns;
      const row = Math.floor(index / inputs.columns);
      const instanceId = peek(outputs.instanceIds)?.[index];
      const glyphs = [getCellBox(inputs, world, column, row)];
      if (instanceId === undefined) return {glyphs, readout: 'Reconciling instances'};
      if (instanceId === GPU_TILE_SEAM_NO_LABEL) return {glyphs, readout: 'No data'};
      return {glyphs, readout: instanceId === 0 ? 'Background' : `Instance ID ${instanceId}`};
    }
  },
  draw: ({inputs, outputs, theme}) => [
    drawRaster(inputs, outputs.probability, {context: true, ramp: 'grey', range: [0, 1]}),
    drawRaster(inputs, outputs.instanceIds, {categories: [[0, 0, 0, 0], ...theme.categories]}),
    {layer: 'lines', segments: outputs.seams, context: true, alpha: 0.65}
  ]
});
