// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {TerrainDepressionTile} from '../../paged-depression-fill/terrain-depression-page';
import {getDepressionTiles} from '../../paged-depression-fill/terrain-depression-spill-graph';
import {TerrainBranchingBoundary} from './terrain-branching-boundary';
import {createTerrainBranchingPageGPU} from './terrain-branching-page-gpu';
import {
  captureTerrainBranchingPagingProps,
  validateTerrainBranchingPageInput,
  type TerrainPagedBranchingFlowProps,
  type TerrainPagedBranchingFlowStatus
} from './terrain-paged-branching-flow-parameters';

/**
 * Pages pre-routed branching transport through the resident WebGPU solver. A page solves its
 * owned cells given the previous sweep's finalized donor states. A donor can feed any of its
 * eight neighbors using the original fractions, and each receiver pulls those terms once.
 *
 * Grid, device, tile size, sweep budget and callbacks are fixed at construction. Callbacks supply
 * one stable source snapshot per run. Invalid and unresolved cells publish resident status codes.
 * Each sink receives a separate owned page, in row-major tile order. For atomic cross-page
 * publication, stage the writes and use the returned status to decide whether to commit.
 */
export class TerrainPagedBranchingFlow {
  readonly id: string;
  private readonly props: ReturnType<typeof captureTerrainBranchingPagingProps>;
  private running = false;

  constructor(props: TerrainPagedBranchingFlowProps) {
    this.props = captureTerrainBranchingPagingProps(props);
    this.id = this.props.id;
  }

  async run(): Promise<TerrainPagedBranchingFlowStatus> {
    validateRequirement(this.id, !this.running, 'run must have at most one active invocation');
    this.running = true;
    try {
      const {grid, tileSize, perimeterCount, device} = this.props;
      const gpu = createTerrainBranchingPageGPU(device, this.id, grid, tileSize);
      let result: TerrainPagedBranchingFlowStatus;
      try {
        const boundary = new TerrainBranchingBoundary(grid, tileSize, perimeterCount);
        for (const {tile} of getDepressionTiles(grid, tileSize)) {
          const input = await this.readTile(tile);
          boundary.recordRouting(tile, input.fractions);
        }
        result = await this.solve(boundary, gpu);
      } catch (error) {
        try {
          gpu.destroy();
        } catch (cleanupError) {
          throw new AggregateError([error, cleanupError], `${this.id} run and GPU cleanup failed`);
        }
        throw error;
      }
      gpu.destroy();
      return result;
    } finally {
      this.running = false;
    }
  }

  private async solve(
    boundary: TerrainBranchingBoundary,
    gpu: ReturnType<typeof createTerrainBranchingPageGPU>
  ): Promise<TerrainPagedBranchingFlowStatus> {
    for (let iterationCount = 1; ; iterationCount++) {
      const last = iterationCount === this.props.maximumIterations;
      const sweep = await this.sweep(boundary, gpu, last);
      if (last || !sweep.changed || sweep.unresolvedCount === 0) {
        // Replay on the same frozen input snapshot when we stopped early. This keeps the result
        // bounded to the documented sweeps without retaining the pages from an exploratory sweep.
        const publication = last ? sweep : await this.sweep(boundary, gpu, true);
        const {invalidCount, injectedMass, outletMass, unresolvedCount} = publication;
        return {
          complete: invalidCount === 0 && unresolvedCount === 0 ? 1 : 0,
          converged: unresolvedCount === 0 ? 1 : 0,
          iterationCount,
          iterationLimitReached: last && sweep.changed && unresolvedCount !== 0 ? 1 : 0,
          invalidCount,
          unresolvedCount,
          injectedMass,
          outletMass,
          ...boundary.measureFlux()
        };
      }
      boundary.advance();
    }
  }

  private async sweep(
    boundary: TerrainBranchingBoundary,
    gpu: ReturnType<typeof createTerrainBranchingPageGPU>,
    publish: boolean
  ) {
    const {grid, tileSize, writeTile} = this.props;
    let changed = false;
    let invalidCount = 0;
    let unresolvedCount = 0;
    let injectedMass = 0;
    let outletMass = 0;
    for (const {tile} of getDepressionTiles(grid, tileSize)) {
      const input = await this.readTile(tile);
      const page = await gpu.solve(tile, input, boundary);
      if (boundary.recordValues(tile, page.values)) changed = true;
      for (let cell = 0; cell < page.status.length; cell++) {
        const status = page.status[cell];
        if (status === 0) invalidCount++;
        else if (status === 2) unresolvedCount++;
        if (publish && status !== 0) injectedMass += input.values[cell];
        if (publish && status === 1 && isOutlet(input.fractions, cell * 8)) {
          outletMass += page.values[cell];
        }
      }
      if (publish) await writeTile(tile, page);
    }
    return {changed, invalidCount, unresolvedCount, injectedMass, outletMass};
  }

  private async readTile(tile: TerrainDepressionTile) {
    return validateTerrainBranchingPageInput(this.id, tile, await this.props.readTile(tile));
  }
}

function isOutlet(fractions: Float32Array, offset: number): boolean {
  for (let direction = 0; direction < 8; direction++) {
    if (fractions[offset + direction] !== 0) return false;
  }
  return true;
}
