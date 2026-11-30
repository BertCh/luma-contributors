// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getRasterCellCenter} from '../../../pick';
import {getSplatPixel} from './display';
import type {SplatImageSize} from './graph';
import {SPLAT_CLASS, type SplatSceneData} from './scene';

/** Leave room for crowns to increase opacity over the ground, and let the lake transmit more. */
export function getSplatCoverageScene(data: SplatSceneData): SplatSceneData {
  const opacities = data.opacities.map((opacity, index) => {
    const landCover = data.semanticIds[index];
    if (landCover === SPLAT_CLASS.water) return 0.18;
    if (
      landCover === SPLAT_CLASS.meadow ||
      landCover === SPLAT_CLASS.rock ||
      landCover === SPLAT_CLASS.snow
    ) {
      return 0.55;
    }
    return opacity;
  });
  return {...data, opacities};
}

/** A probe that holds its pixel until the pointer is clearly nearer another centre. */
export function createSplatRasterProbe(
  size: SplatImageSize,
  world: {width: number; height: number}
) {
  const bounds = [0, 0, world.width, world.height] as const;
  let previous: {index: number; centre: [number, number]} | undefined;
  return (x: number, y: number) => {
    const {index, column, row} = getSplatPixel(size, world, x, y);
    if (previous?.index === index) return previous;
    const centre = getRasterCellCenter(size.width, size.height, bounds, column, row);
    // Match the 15% margin of chooseSticky using just the two relevant centres.
    if (previous) {
      const distance = Math.hypot(centre[0] - x, centre[1] - y);
      const previousDistance = Math.hypot(previous.centre[0] - x, previous.centre[1] - y);
      if (distance >= previousDistance * 0.85) return previous;
    }
    previous = {index, centre};
    return previous;
  };
}
