// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_TERRAIN_FLOW_NONE} from '../../hydrology/gpu-terrain-flow';
import type {TerrainDepressionTile} from '../terrain-depression-page';
import {getTerrainTilePerimeterCells} from '../terrain-depression-spill-graph';
import {
  accumulateTerrainD8Page,
  getTerrainD8GlobalCell,
  type TerrainD8Page
} from './terrain-d8-accumulation-page';

type TerrainD8Transfer = {
  donor: number;
  receiver: number;
  cellCount: number;
  pendingDonorCount: number;
  downstream?: TerrainD8Transfer;
};

/**
 * One vertex per tile exit. Its weight is the number of owned cells whose first cross-tile move
 * leaves from that exit. Each owned cell has a single first exit at most, so the initial vertex
 * counts are disjoint. An edge lands at an entry cell, whose in-tile path reaches either the next
 * exit vertex or a terminal. Cell-level dependencies let an acyclic route revisit a tile.
 */
export class TerrainD8TransferGraph {
  private readonly transfers = new Map<number, TerrainD8Transfer>();
  private readonly exitsByEntry = new Map<number, number>();

  constructor(
    private readonly id: string,
    private readonly grid: GPURasterMetadata
  ) {}

  addTile(tile: TerrainDepressionTile, page: TerrainD8Page): void {
    accumulateTerrainD8Page(page);
    const exitCells = new Uint32Array(page.cellCount.length);
    // Reverse topological order visits the local receiver before its donors.
    for (let position = page.order.length - 1; position >= 0; position--) {
      const cell = page.order[position];
      const receiver = page.receivers[cell];
      exitCells[cell] =
        receiver !== GPU_TERRAIN_FLOW_NONE
          ? exitCells[receiver]
          : this.addTerminalOrExit(tile, page, cell);
    }
    for (const cell of getTerrainTilePerimeterCells(tile)) {
      if (page.cellCount[cell]) {
        this.exitsByEntry.set(getTerrainD8GlobalCell(this.grid, tile, cell), exitCells[cell]);
      }
    }
  }

  solve(
    visitTransfer?: (donor: number, receiver: number, cellCount: number) => void
  ): ReadonlyMap<number, number> {
    for (const transfer of this.transfers.values()) {
      const exit = this.exitsByEntry.get(transfer.receiver);
      // D8 edges crossing a page boundary always end at a perimeter position, even diagonally.
      validateRequirement(
        this.id,
        exit !== undefined,
        'readTile flowDirections must route only to valid cells (cross-tile receiver is no-data)'
      );
      const downstream = this.transfers.get(exit);
      if (downstream) {
        transfer.downstream = downstream;
        downstream.pendingDonorCount++;
      }
    }

    const incomingCounts = new Map<number, number>();
    const ready: TerrainD8Transfer[] = [];
    for (const transfer of this.transfers.values()) {
      if (transfer.pendingDonorCount === 0) ready.push(transfer);
    }
    for (let head = 0; head < ready.length; head++) {
      const transfer = ready[head];
      visitTransfer?.(transfer.donor, transfer.receiver, transfer.cellCount);
      incomingCounts.set(
        transfer.receiver,
        (incomingCounts.get(transfer.receiver) ?? 0) + transfer.cellCount
      );
      const {downstream} = transfer;
      if (downstream) {
        downstream.cellCount += transfer.cellCount;
        if (--downstream.pendingDonorCount === 0) ready.push(downstream);
      }
    }
    validateRequirement(
      this.id,
      ready.length === this.transfers.size,
      'readTile flowDirections must be acyclic across tiles'
    );
    return incomingCounts;
  }

  private addTerminalOrExit(
    tile: TerrainDepressionTile,
    page: TerrainD8Page,
    cell: number
  ): number {
    const receiver = page.seamReceivers.get(cell);
    if (receiver === undefined) return GPU_TERRAIN_FLOW_NONE;
    const exit = getTerrainD8GlobalCell(this.grid, tile, cell);
    this.transfers.set(exit, {
      donor: exit,
      receiver,
      cellCount: page.cellCount[cell],
      pendingDonorCount: 0
    });
    return exit;
  }
}
