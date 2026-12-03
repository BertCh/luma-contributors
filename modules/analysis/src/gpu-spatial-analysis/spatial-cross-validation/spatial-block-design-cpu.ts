// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';
import {
  getHierarchicalCutSizes,
  type SpatialValidationResponseStrata
} from './spatial-block-design-parameters';

const MISSING = 0xffffffff;

/** The histogram objective and assignment decisions use integer counts and costs. */
export function getBalancedBlockFoldsOnCPU(
  blocks: Uint32Array,
  response: Uint32Array | Float32Array,
  usable: readonly boolean[],
  design: SpatialValidationResponseStrata,
  foldCount: number,
  seed: number
): {folds: Uint32Array; blockCount: number; squaredImbalance: number} {
  const responseStrata = new Map<number, number>();
  const stratumCount = design.responseKind === 'classes' ? design.classCount : design.quantileCount;
  if (design.responseKind === 'quantiles') {
    const ordered = response
      .filter((value, row) => usable[row] && blocks[row] !== MISSING && Number.isFinite(value))
      .sort();
    const count = BigInt(ordered.length);
    const strata = BigInt(stratumCount);
    for (const [index, value] of ordered.entries()) {
      // At the first occurrence, the zero-based rank gives the first edge with
      // a nearest rank high enough to include this value. Tied values share that edge.
      if (!responseStrata.has(value))
        responseStrata.set(value, Number((BigInt(index) * strata) / count));
    }
  }
  type Block = {members: number[]; histogram: Map<number, number>; key: number; block: number};
  const groups = new Map<number, Block>();
  const stratumTotals = new Map<number, number>();
  for (const [row, value] of response.entries()) {
    const block = blocks[row];
    if (!usable[row] || block === MISSING || !Number.isFinite(value)) continue;
    const stratum = design.responseKind === 'classes' ? value : responseStrata.get(value)!;
    if (stratum >= stratumCount) continue;
    let group = groups.get(block);
    if (!group) {
      group = {
        members: [],
        histogram: new Map(),
        key: getPhilox4x32(
          [block, 0, 0, 0],
          [seed, PHILOX_PURPOSES.spatialCrossValidationBlockOrder.id]
        )[0],
        block
      };
      groups.set(block, group);
    }
    group.members.push(row);
    group.histogram.set(stratum, (group.histogram.get(stratum) ?? 0) + 1);
    stratumTotals.set(stratum, (stratumTotals.get(stratum) ?? 0) + 1);
  }
  const folds = new Uint32Array(blocks.length).fill(MISSING);
  const blockCount = groups.size;
  if (blockCount < foldCount) return {folds, blockCount, squaredImbalance: NaN};
  const orderedBlocks = [...groups.values()].sort(
    (first, second) =>
      second.members.length - first.members.length ||
      first.key - second.key ||
      first.block - second.block
  );
  const foldLoads = new Uint32Array(foldCount);
  const histograms = Array.from({length: foldCount}, () => new Map<number, number>());
  for (const [rank, group] of orderedBlocks.entries()) {
    let destination = rank;
    if (rank >= foldCount) {
      let best = Infinity;
      for (let fold = 0; fold < foldCount; fold++) {
        let cost = 0;
        for (const [stratum, count] of group.histogram) {
          cost += count * (histograms[fold].get(stratum) ?? 0);
        }
        if (cost < best || (cost === best && foldLoads[fold] < foldLoads[destination])) {
          best = cost;
          destination = fold;
        }
      }
    }
    for (const row of group.members) folds[row] = destination;
    foldLoads[destination] += group.members.length;
    const histogram = histograms[destination];
    for (const [stratum, count] of group.histogram) {
      histogram.set(stratum, (histogram.get(stratum) ?? 0) + count);
    }
  }
  let squaredImbalance = 0;
  for (const histogram of histograms) {
    for (const [stratum, total] of stratumTotals) {
      squaredImbalance += (foldCount * (histogram.get(stratum) ?? 0) - total) ** 2;
    }
  }
  return {folds, blockCount, squaredImbalance};
}

/**
 * Float64 Ward agglomeration and PCA ordering. Float32 rounding on GPU can change decisions
 * near tied merge costs or centroid projections.
 */
export function getHierarchicalBlockCandidatesOnCPU(
  positions: Float32Array,
  foldCount: number,
  candidateCount: number
): Uint32Array {
  type Cluster = {root: number; members: number[]; residualX: number; residualY: number};
  const rowCount = positions.length / 2;
  const candidates = new Uint32Array(candidateCount * rowCount);
  const clusters: (Cluster | undefined)[] = Array.from({length: rowCount}, (_, row) => ({
    root: row,
    members: [row],
    residualX: 0,
    residualY: 0
  }));
  const differenceX = (first: Cluster, second: Cluster) =>
    positions[2 * first.root] - positions[2 * second.root] + (first.residualX - second.residualX);
  const differenceY = (first: Cluster, second: Cluster) =>
    positions[2 * first.root + 1] -
    positions[2 * second.root + 1] +
    (first.residualY - second.residualY);
  let scatterX = 0;
  let scatterY = 0;
  let scatterXY = 0;
  for (let first = 0; first < rowCount; first++) {
    for (let second = first + 1; second < rowCount; second++) {
      const offsetX = positions[2 * first] - positions[2 * second];
      const offsetY = positions[2 * first + 1] - positions[2 * second + 1];
      scatterX += offsetX * offsetX;
      scatterY += offsetY * offsetY;
      scatterXY += offsetX * offsetY;
    }
  }
  const angle = 0.5 * Math.atan2(2 * scatterXY, scatterX - scatterY);
  // Keep axis-aligned projections exact and use +x for isotropic data.
  const axisX = scatterXY ? Math.cos(angle) : Number(scatterX >= scatterY);
  const axisY = scatterXY ? Math.sin(angle) : Number(scatterY > scatterX);
  const cuts = getHierarchicalCutSizes(rowCount, foldCount, candidateCount);
  let candidate = cuts.length - 1;

  for (let liveCount = rowCount; liveCount >= foldCount; liveCount--) {
    if (liveCount === cuts[candidate]) {
      const ordered = clusters
        .filter((cluster): cluster is Cluster => Boolean(cluster))
        .sort(
          (first, second) =>
            axisX * differenceX(first, second) + axisY * differenceY(first, second) ||
            first.root - second.root
        );
      const putInFold = (cluster: Cluster, fold: number) => {
        for (const row of cluster.members) candidates[candidate * rowCount + row] = fold;
      };
      if (liveCount === foldCount) {
        ordered.forEach(putInFold);
      } else {
        const large = ordered.filter(cluster => cluster.members.length * foldCount >= rowCount);
        const small = ordered.filter(cluster => cluster.members.length * foldCount < rowCount);
        large.forEach(putInFold);
        small.forEach((cluster, rank) =>
          putInFold(cluster, large.length + (rank % (foldCount - large.length)))
        );
      }
      candidate--;
    }
    if (liveCount === foldCount) break;

    let best = Infinity;
    let first = 0;
    let second = 0;
    for (let left = 0; left < rowCount; left++) {
      const leftCluster = clusters[left];
      if (!leftCluster) continue;
      for (let right = left + 1; right < rowCount; right++) {
        const rightCluster = clusters[right];
        if (!rightCluster) continue;
        const leftSize = leftCluster.members.length;
        const rightSize = rightCluster.members.length;
        const squaredDistance =
          differenceX(leftCluster, rightCluster) ** 2 + differenceY(leftCluster, rightCluster) ** 2;
        const cost = ((leftSize * rightSize) / (leftSize + rightSize)) * squaredDistance;
        if (cost < best) {
          best = cost;
          first = left;
          second = right;
        }
      }
    }
    const retained = clusters[first]!;
    const merged = clusters[second]!;
    const fraction = merged.members.length / (retained.members.length + merged.members.length);
    retained.residualX += differenceX(merged, retained) * fraction;
    retained.residualY += differenceY(merged, retained) * fraction;
    for (const row of merged.members) retained.members.push(row);
    clusters[second] = undefined;
  }
  return candidates;
}
