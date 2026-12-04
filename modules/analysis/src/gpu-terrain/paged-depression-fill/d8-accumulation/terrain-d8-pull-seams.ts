// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {TerrainDepressionTile} from '../terrain-depression-page';
import {
  accumulateTerrainD8PageWithSeams,
  accumulateTerrainD8PullPage,
  TERRAIN_D8_MAXIMUM_EXACT_FLOAT32_COUNT,
  type TerrainD8Page
} from './terrain-d8-accumulation-page';

type TerrainD8PullTransfer = {
  receiver: number;
  accumulation?: number;
};

/** Retain each seam donor separately so it occupies its own slot in the receiver's pull sum. */
export class TerrainD8PullSeams {
  private readonly transfers = new Map<number, TerrainD8PullTransfer>();
  private readonly replays: {donor: number; cellCount: number; transfer: TerrainD8PullTransfer}[] =
    [];

  constructor(
    private readonly id: string,
    private readonly grid: GPURasterMetadata
  ) {}

  recordTransfer = (donor: number, receiver: number, cellCount: number): void => {
    const transfer: TerrainD8PullTransfer = {receiver};
    this.transfers.set(donor, transfer);
    if (cellCount <= TERRAIN_D8_MAXIMUM_EXACT_FLOAT32_COUNT) {
      transfer.accumulation = cellCount;
    } else {
      this.replays.push({donor, cellCount, transfer});
    }
  };

  getContribution = (donor: number, receiver: number): number | undefined => {
    const transfer = this.transfers.get(donor);
    if (!transfer || transfer.receiver !== receiver) return undefined;
    validateRequirement(
      this.id,
      transfer.accumulation !== undefined,
      'readTile must preserve cross-tile pull dependencies across reads'
    );
    return transfer.accumulation;
  };

  async resolve(
    tileSize: number,
    incomingCounts: ReadonlyMap<number, number>,
    readPage: (tile: TerrainDepressionTile) => TerrainD8Page | Promise<TerrainD8Page>
  ): Promise<void> {
    // The exact transfer graph records these in donor-before-receiver order, even if a route
    // revisits a tile. Each replay uses one page and releases it before the next exit.
    for (const {donor, cellCount, transfer} of this.replays) {
      const donorColumn = donor % this.grid.width;
      const donorRow = Math.floor(donor / this.grid.width);
      const column = Math.floor(donorColumn / tileSize) * tileSize;
      const row = Math.floor(donorRow / tileSize) * tileSize;
      const tile = Object.freeze({
        column,
        row,
        width: Math.min(tileSize, this.grid.width - column),
        height: Math.min(tileSize, this.grid.height - row)
      });
      const exitCell = (donorRow - row) * tile.width + donorColumn - column;
      const page = await readPage(tile);
      accumulateTerrainD8PageWithSeams(this.id, this.grid, tile, page, incomingCounts);
      validateRequirement(
        this.id,
        page.seamReceivers.get(exitCell) === transfer.receiver &&
          page.cellCount[exitCell] === cellCount,
        'readTile must preserve cross-tile exits and their contributing counts across reads'
      );
      const accumulation = accumulateTerrainD8PullPage(
        this.grid,
        tile,
        page,
        this.getContribution,
        exitCell
      );
      transfer.accumulation = accumulation[exitCell];
    }
  }
}
