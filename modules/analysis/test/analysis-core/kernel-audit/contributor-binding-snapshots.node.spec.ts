// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {ANALYSIS_BARRELS, getAnalysisContributors} from './analysis-contributors';
import {KERNEL_AUDIT_CASES} from './kernel-audit-cases';
import {createKernelAuditContext, getDeclaredNodes} from './kernel-audit-context';
import {getExpectedRejection} from './kernel-audit-runner';

const CONTRIBUTORS = [
  'GPURasterSkeleton',
  'GPURasterMedialAxis',
  'GPUColumnProfile',
  'GPUCompositeScore',
  'GPURipleyDistanceFunctions',
  'GPURipley',
  'GPUAdjacencyMatrixOrder',
  'GPUAdjacencyMatrix',
  'GPUEdgeBundling',
  'GPUNetworkNeighborhood',
  'GPUNetworkCentralityScheduleStep',
  'GPUNetworkKFunction',
  'GPUNetworkLineGraph',
  'GPUNetworkLouvain',
  'GPUNetworkPointRouting',
  'GPUNetworkRationalAccess',
  'GPUNetworkStatistics',
  'GPUNetworkSubgraphFilter',
  'GPUConcaveHull',
  'GPUShapeGenerator',
  'GPULineChunk',
  'GPULineLocate',
  'GPULonLatPolygonPreparation',
  'GPUOffsetExpansion',
  'GPUOffsetCurve',
  'GPUOutlineGeometry',
  'GPUCoverageValidity',
  'GPUConstrainedDelaunayTriangulation',
  'GPUShapeDescriptors',
  'GPUHDBSCAN',
  'GPUOPTICS',
  'GPUTrajectoryMetrics',
  'GPUTrajectoryOutlierFlags',
  'GPUTrajectoryTrackRelativeTimes',
  'GPUTrajectoryPlayhead',
  'GPUZoneEvents',
  'GPUGeomorphons',
  'GPUTerrainHeightAboveDrainage',
  'GPUTerrainStreamOrder',
  'GPUPointHorizonProfile',
  'GPUPointHorizonVisibility',
  'GPULocalDominance',
  'GPUMultiScaleRelief',
  'GPUSimpleLocalRelief',
  'GPUTerrainCumulativeViewshed',
  'GPUTerrainLineOfSight',
  'GPUTerrainViewshed',
  'GPUTerrainCurvature',
  'GPUTerrainRGBDecode',
  'GPUProfilePeaks',
  'GPUTerrainCriticalPoints',
  'GPUTerrainPeakProminence',
  'GPUTerrainPeakSnap',
  'GPUTerrainSummits',
  'GPUTerrainFlowField',
  'GPUReliefShading',
  'GPUSolarPosition',
  'GPUSolarShadowMask',
  'GPUTextureShading',
  'GPUDistanceField',
  'GPUIsobands',
  'GPUIsolines',
  'GPUPolygonRasterization',
  'GPURasterJoin',
  'GPURasterArithmetic',
  'GPURasterCellStatistics',
  'GPURasterConditional',
  'GPURasterReclassify',
  'GPUWeightedOverlay',
  'GPURasterPatchMetrics',
  'GPURasterSieve',
  'GPURasterExtremaPyramid',
  'GPURasterProfile',
  'GPURasterSampling',
  'GPURasterWhittakerSmoother',
  'GPURasterNDWI',
  'GPURasterSAVI',
  'GPURasterNBR',
  'GPURasterContrastEqualization',
  'GPURasterEVI'
];

type Contributor = {
  readonly props: object;
  getCommandNodes(graph: GPUCommandGraph): unknown;
};

/** Callers can recycle every descriptor after construction. The graph resources stay live. */
function constructFromTemporaryRecords(entry: Contributor): Contributor {
  const Constructor = entry.constructor as new (props: object) => Contributor;
  const revoke: (() => void)[] = [];
  const records = new Map<object, object>();
  function borrow(value: unknown): unknown {
    if (!value || typeof value !== 'object') return value;
    if (records.has(value)) return records.get(value);
    if (!Array.isArray(value) && Object.getPrototypeOf(value) !== Object.prototype) return value;
    if (
      ('buffer' in value && 'byteStride' in value) ||
      ('texture' in value && 'baseMipLevel' in value) ||
      'graph' in value ||
      'getViews' in value
    )
      return value;
    const target: Record<string, unknown> | unknown[] = Array.isArray(value) ? [] : {};
    const handle = Proxy.revocable(target, {});
    records.set(value, handle.proxy);
    revoke.push(handle.revoke);
    for (const [key, field] of Object.entries(value)) {
      const nested = borrow(field);
      let read = false;
      Object.defineProperty(target, key, {
        get() {
          if (read) throw new Error(`${Constructor.name} read ${key} twice`);
          read = true;
          return nested;
        },
        enumerable: Array.isArray(value),
        configurable: true
      });
    }
    return handle.proxy;
  }
  const props = borrow(entry.props) as object;
  const result = new Constructor(props);
  for (const release of revoke) release();
  return result;
}

const cases = Object.values(KERNEL_AUDIT_CASES).flat();

for (const name of CONTRIBUTORS) {
  const entry = getAnalysisContributors().get(name);
  if (!entry) throw new Error(`Missing public contributor ${name}`);
  const {prototype} = ANALYSIS_BARRELS[entry][name] as {prototype: Contributor};
  const fixtures = cases.filter(
    candidate => candidate.exportName === name && !getExpectedRejection(candidate)
  );
  if (!fixtures.length) throw new Error(`Missing positive fixture for ${name}`);
  for (const fixture of fixtures) {
    it(`${name} binds after the caller releases its records (${fixture.name})`, () => {
      const context = createKernelAuditContext(name);
      // Intercept declaration so fixtures that lower directly and those using graph.add
      // both bind a contributor reconstructed from temporary caller records.
      const declare = prototype.getCommandNodes;
      const binding = vi.spyOn(prototype, 'getCommandNodes').mockImplementation(function (
        this: Contributor,
        graph
      ) {
        return declare.call(constructFromTemporaryRecords(this), graph);
      });
      try {
        fixture.build(context);
        expect(binding).toHaveBeenCalled();
        expect(getDeclaredNodes(context).length).toBeGreaterThan(0);
      } finally {
        binding.mockRestore();
        context.device.destroy();
      }
    });
  }
}
