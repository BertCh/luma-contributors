// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDemoTheme} from '../../../../demos/kit';
import type {GpuTheme} from '../../../../types';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import {chooseSticky, createPointIndex} from '../../../pick';
import {addSplatDisplayKernel, formatFloat, getSplatCellCentre} from './display';
import {addSplatFrame, getSplatMapCamera, getSplatMapGrid, uploadSplatScene} from './graph';
import {createSplatSceneData} from './scene';

const MAP_ROWS = 128;

export function createSplatMapInputs(aspect: number, world: {width: number; height: number}) {
  const data = createSplatSceneData(aspect);
  const grid = getSplatMapGrid(data, MAP_ROWS);
  const cellCount = grid.width * grid.height;
  const centres = new Float32Array(2 * cellCount);
  for (let index = 0; index < cellCount; index++) {
    const column = index % grid.width;
    const row = Math.floor(index / grid.width);
    centres.set(getSplatCellCentre(grid, world, column, row), 2 * index);
  }
  const cellIndex = createPointIndex(centres);
  let previous = -1;
  return {
    data,
    grid,
    cellCount,
    probeCell(x: number, y: number) {
      const index = chooseSticky(cellIndex, x, y, previous);
      previous = index;
      const column = index % grid.width;
      const row = Math.floor(index / grid.width);
      return {index, column, row, centre: getSplatCellCentre(grid, world, column, row)};
    }
  };
}

export function addSplatMapFrame(
  builder: RunBuilder,
  {data, grid}: ReturnType<typeof createSplatMapInputs>
) {
  const {scene} = uploadSplatScene(builder, data);
  const frame = addSplatFrame(builder, {
    id: 'frame',
    scene,
    cameraKind: 'orthographic',
    width: grid.width,
    height: grid.height,
    // At 7.5 m per pixel the radius is at most 4 px, so at most four 8 px tiles can touch.
    tileSize: 8,
    pairsPerRow: 4
  });
  const camera = getSplatMapCamera(data, grid);
  frame.writeCamera(camera);
  return {scene, frame: frame.port};
}

function getLinearBackground(theme: GpuTheme): string {
  // Match the inverse of the image layer's display transfer.
  return getDemoTheme(theme)
    .background.slice(0, 3)
    .map(channel => formatFloat(channel ** 2.2))
    .join(', ');
}

/** Prepare an opaque display color over each theme's background, in linear light. */
export function addSplatMosaicDisplay(builder: RunBuilder, colors: RunBuffer<'float32x4'>) {
  const dark = builder.allocate('mosaic-dark-display', 'float32x4', colors.length);
  const light = builder.allocate('mosaic-light-display', 'float32x4', colors.length);
  addSplatDisplayKernel(builder, {
    id: 'mosaic-display',
    count: colors.length,
    bindings: {
      colors: {buffer: colors, type: 'f32', access: 'read'},
      dark: {buffer: dark, type: 'f32', access: 'read_write'},
      light: {buffer: light, type: 'f32', access: 'read_write'}
    },
    body: `let rowOffset = index * 4u;
let source = colorsOffset + rowOffset;
let opacity = colors[source + 3u];
let displayOpacity = select(0.0, 1.0, opacity > 0.0);
let darkBackground = vec3f(${getLinearBackground('dark')});
let lightBackground = vec3f(${getLinearBackground('light')});
for (var channel = 0u; channel < 3u; channel++) {
  let color = colors[source + channel];
  dark[darkOffset + rowOffset + channel] =
    displayOpacity * (color + (1.0 - opacity) * darkBackground[channel]);
  light[lightOffset + rowOffset + channel] =
    displayOpacity * (color + (1.0 - opacity) * lightBackground[channel]);
}
dark[darkOffset + rowOffset + 3u] = displayOpacity;
light[lightOffset + rowOffset + 3u] = displayOpacity;`
  });
  return {dark, light};
}
