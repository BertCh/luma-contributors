// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {GPU_MAP_MATCHING_PARAMETER_LENGTH} from '../../../src/gpu-network/map-matching/index';
import {GPUNetworkCostMatrix} from '../../../src/gpu-network/network-accessibility/index';
import {
  addDriveTimeCatchmentRecipe,
  addNetworkDisruptionRecipe,
  addTrackQualityRecipe,
  type GPUDriveTimeCatchmentRecipeProps
} from '../../../src/gpu-network/recipes/index';
import type {GPURecipeResult} from '../../../src/gpu-spatial-analysis/recipes/recipe-utils';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createIsochroneOracleHarness,
  createOracleRingOutput
} from '../network-isochrones/isochrones-output-oracle-utils';
import {createRecipeCellReviewProps} from '../network-isochrones/recipe-cell-review-fixture';

function createFixture() {
  const device = createNullWebGPUDevice();
  const harness = createIsochroneOracleHarness(device);
  const compute = vi.spyOn(harness.graph, 'addComputePass');
  const copy = vi.spyOn(harness.graph, 'addCopyPass');
  function hasWriter(view: GraphDataView): boolean {
    return [...compute.mock.calls, ...copy.mock.calls].some(([node]) =>
      node.resources?.some(resource => {
        if (!('buffer' in resource)) return false;
        const buffer =
          resource.buffer instanceof GraphDataView ? resource.buffer.buffer : resource.buffer;
        return (
          buffer === view.buffer &&
          ['storage-write', 'storage-read-write', 'copy-destination'].includes(resource.usage)
        );
      })
    );
  }
  return {
    ...harness,
    hasWriter,
    destroy() {
      harness.destroy();
      device.destroy();
    }
  };
}

type Fixture = ReturnType<typeof createFixture>;

const STAGE_STATUS_FIELDS: Readonly<Record<string, readonly string[]>> = {
  'snap-facilities': ['overflow'],
  'snap-demand': ['overflow'],
  'service-areas': ['converged'],
  'band-statistics': ['count', 'overflow', 'requiredCount'],
  'isochrone-bands': ['count', 'overflow'],
  'isochrone-band-edges': ['count', 'overflow'],
  'isochrone-band-rings': ['candidateOverflow', 'complete', 'count', 'overflow'],
  'isochrone-cells': ['candidateOverflow', 'count', 'overflow'],
  'isochrone-outline': ['candidateOverflow', 'count', 'overflow'],
  'isochrone-rings': ['candidateOverflow', 'complete', 'count', 'overflow', 'requiredCount'],
  'isochrone-demand': ['candidateOverflow', 'overflow', 'uncertainCount'],
  'baseline-routing': ['complete', 'converged'],
  'scenario-routing': ['complete', 'converged'],
  'baseline-accessibility': ['complete'],
  'scenario-accessibility': ['complete'],
  accessibility: ['complete'],
  similarity: [],
  'map-matching-candidates': ['candidateOverflow'],
  'map-matching-routes': ['candidateOverflow']
};

function definedKeys(record: Record<string, unknown>): string[] {
  return Object.keys(record)
    .filter(name => record[name] !== undefined)
    .sort();
}

function expectRecipeResult(
  fixture: Fixture,
  result: GPURecipeResult,
  expected: {outputs: string[]; intermediates: string[]; stages: string[]},
  retainedStatus?: GraphDataView<'uint32'>
) {
  expect(result.contributors.length).toBeGreaterThan(0);
  expect(definedKeys(result.outputs)).toEqual(expected.outputs.sort());
  expect(definedKeys(result.intermediates)).toEqual(expected.intermediates.sort());
  expect(result.status.stages.map(stage => stage.stage).sort()).toEqual(expected.stages.sort());
  for (const {stage, status} of result.status.stages) {
    expect(definedKeys(status), `${stage} status fields`).toEqual(STAGE_STATUS_FIELDS[stage]);
    for (const [name, view] of Object.entries(status)) {
      if (view === undefined) continue;
      expect(view.format, `${stage}.${name}`).toBe('uint32');
      expect(view.length, `${stage}.${name}`).toBe(1);
      expect(fixture.hasWriter(view), `${stage}.${name} has a scheduled writer`).toBe(
        view !== retainedStatus
      );
    }
  }
  return result;
}

it.each([
  'minimal',
  'indexed and weighted',
  'raster classes',
  'raster triangles and edges',
  'raster rings',
  'cell outline',
  'cell table and rings',
  'cell rings and demand join'
])('consumes drive-time catchment as a generic recipe result (%s)', route => {
  const fixture = createFixture();
  const {graph, input, output} = fixture;
  try {
    const cellPath = route.startsWith('cell ');
    const props: GPUDriveTimeCatchmentRecipeProps = cellPath
      ? createRecipeCellReviewProps(fixture)
      : {
          topology: {
            offsets: input('uint32', [0, 1, 2]),
            neighbors: input('uint32', [1, 0]),
            weights: input('float32', [1, 1]),
            nodePositions: input('float32x2', [0, 0, 1, 0])
          },
          facilities: input('float32x2', [0, 0]),
          demand: input('float32x2', [1, 0]),
          costBreaks: input('float32', [2])
        };
    props.maximumIterations = 2;
    const assignments = output('assignments', 'uint32', 2);
    const startNodes = output('start-nodes', 'uint32', 2);
    const serviceAreaConverged = output('service-area-converged', 'uint32', 1);
    props.output = {assignments, status: {serviceAreaConverged}};
    props.scratch = {startNodes};
    const stages = ['service-areas', 'band-statistics'];
    const outputs = ['assignments', 'nodeCosts', 'status', 'demandTimes', 'demandBands', 'bands'];
    if (route === 'indexed and weighted') {
      props.demandValues = input('float32', [3]);
      props.maximumSnapDistance = input('float32', [2]);
      props.candidateCapacity = 4;
      stages.push('snap-facilities', 'snap-demand');
      outputs.push('snapping');
    }
    if (route.startsWith('raster ')) {
      const rasterOutput: NonNullable<GPUDriveTimeCatchmentRecipeProps['isochrones']>['raster'] = {
        width: 2,
        height: 2,
        output: {bandClasses: output('classes', 'uint32', 4)}
      };
      if (route === 'raster triangles and edges') {
        Object.assign(rasterOutput.output, {
          triangles: output('triangles', 'float32x2', 12),
          triangleBands: output('triangle-bands', 'uint32', 4),
          edges: output('band-edges', 'float32x4', 8),
          edgeBands: output('edge-bands', 'uint32', 8),
          status: {
            count: output('triangle-count', 'uint32', 1),
            overflow: output('triangle-overflow', 'uint32', 1),
            edgeCount: output('edge-count', 'uint32', 1),
            edgeOverflow: output('edge-overflow', 'uint32', 1)
          }
        });
        stages.push('isochrone-bands', 'isochrone-band-edges');
      }
      if (route === 'raster rings') {
        const rings = createOracleRingOutput(fixture, 'minimal', 4);
        rasterOutput.rings = {
          edgeCapacity: 8,
          output: {
            ...rings,
            status: {
              ...rings.status,
              edgeOverflow: output('ring-edge-overflow', 'uint32', 1),
              complete: output('ring-complete', 'uint32', 1)
            }
          }
        };
        stages.push('isochrone-band-rings');
      }
      props.isochrones = {
        costBreaks: props.costBreaks,
        parameters: input('float32', Array(12).fill(0)),
        raster: rasterOutput
      };
    }
    if (cellPath) {
      const isochrones = props.isochrones!;
      const outline = isochrones.cellOutline!;
      stages.push('isochrone-outline');
      if (route === 'cell outline') {
        delete outline.table;
        delete outline.rings;
      } else {
        stages.push('isochrone-cells', 'isochrone-rings');
      }
      if (route === 'cell rings and demand join') {
        isochrones.joinDemand = {candidateCapacity: 8};
        stages.push('isochrone-demand');
        outputs.push('isochroneDemand');
      }
    }

    const recipe = addDriveTimeCatchmentRecipe(graph, props);
    const generic = expectRecipeResult(fixture, recipe, {
      outputs,
      stages,
      intermediates: ['startNodes', 'startCosts']
    });
    expect(generic.outputs['assignments']).toBe(assignments);
    expect(generic.intermediates['startNodes']).toBe(startNodes);
    expect(fixture.hasWriter(assignments)).toBe(true);
    expect(fixture.hasWriter(startNodes)).toBe(true);
    expect(
      generic.status.stages.find(entry => entry.stage === 'service-areas')?.status.converged
    ).toBe(serviceAreaConverged);
    expect(Boolean(recipe.bands.sum)).toBe(Boolean(props.demandValues));
    expect(Boolean(recipe.bands.mean)).toBe(Boolean(props.demandValues));
    if (recipe.bands.sum) expect(fixture.hasWriter(recipe.bands.sum)).toBe(true);
    if (recipe.bands.mean) expect(fixture.hasWriter(recipe.bands.mean)).toBe(true);
    expect(recipe.isochroneRings?.ringOffsets).toBe(
      props.isochrones?.cellOutline?.rings?.output.ringOffsets
    );
    if (recipe.isochroneDemand)
      expect(fixture.hasWriter(recipe.isochroneDemand.pointFeatureIds)).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {noded: false, retained: false},
  {noded: false, retained: true},
  {noded: true, retained: false},
  {noded: true, retained: true}
])('consumes network disruption as a generic recipe result ($noded noded, $retained retained)', ({
  noded,
  retained
}) => {
  const fixture = createFixture();
  const {graph, input, output} = fixture;
  try {
    const topology = {
      offsets: input('uint32', [0, 1, 2]),
      neighbors: input('uint32', [1, 0]),
      weights: input('float32', [1, 1])
    };
    const network = noded
      ? {
          nodedTopology: {
            topology,
            nodes: {status: {count: input('uint32', [2])}},
            pieces: {status: {count: input('uint32', [2]), overflow: input('uint32', [0])}}
          }
        }
      : {topology};
    const originNodes = input('uint32', [0]);
    const targetNodes = retained ? input('uint32', [1]) : undefined;
    const columnCount = targetNodes?.length ?? 2;
    const baseline = retained
      ? {
          costs: input('float32', [1]),
          status: {
            converged: input('uint32', [1]),
            sourceComplete: noded ? input('uint32', [1]) : undefined
          }
        }
      : undefined;
    const baselineCosts = baseline?.costs ?? output('baseline-costs', 'float32', columnCount);
    const costDifferences = output('cost-differences', 'float32', columnCount);
    const recipe = addNetworkDisruptionRecipe(graph, {
      search: {...network, startNodes: originNodes, targetNodes, maximumIterations: 2},
      rowCount: 1,
      opportunityWeights: input('float32', Array(columnCount).fill(1)),
      parameters: input('float32', [0, 0, 0, 0]),
      baseline,
      ...(noded
        ? {edgeMask: input('uint32', [1, 0]), replacementCosts: input('float32', [2, 2])}
        : {}),
      outputs: {baselineCosts, costDifferences}
    });
    const generic = expectRecipeResult(
      fixture,
      recipe,
      {
        outputs: [
          'baselineCosts',
          'scenarioCosts',
          'costDifferences',
          'newlyUnreachable',
          'baselineAccessibility',
          'scenarioAccessibility',
          'accessibilityDifferences'
        ],
        intermediates: [
          'weights',
          'originNodes',
          'topology',
          ...(targetNodes ? ['targetNodes'] : [])
        ],
        stages: [
          'baseline-routing',
          'scenario-routing',
          'baseline-accessibility',
          'scenario-accessibility',
          'accessibility'
        ]
      },
      baseline?.status.converged
    );
    expect(generic.outputs['baselineCosts']).toBe(baselineCosts);
    expect(generic.outputs['costDifferences']).toBe(costDifferences);
    expect(generic.intermediates['originNodes']).toBe(originNodes);
    expect(generic.intermediates['targetNodes']).toBe(targetNodes);
    expect(fixture.hasWriter(baselineCosts)).toBe(!retained);
    expect(fixture.hasWriter(costDifferences)).toBe(true);
    expect(
      generic.contributors.filter(contributor => contributor instanceof GPUNetworkCostMatrix)
    ).toHaveLength(retained ? 1 : 2);
    const routing = generic.status.stages.find(entry => entry.stage === 'baseline-routing')!;
    expect(routing.status.complete).toBe(recipe.status.baselineRoutingComplete);
    if (baseline) expect(routing.status.converged).toBe(baseline.status.converged);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {similarity: false, decision: false, matching: false},
  {similarity: true, decision: false, matching: false},
  {similarity: false, decision: false, matching: true},
  {similarity: true, decision: true, matching: true}
])('consumes track quality as a generic recipe result ($similarity similarity, $decision decision, $matching matching)', ({
  similarity,
  decision,
  matching
}) => {
  const fixture = createFixture();
  const {graph, input} = fixture;
  try {
    const positions = input('float32x2', [0, 0, 1, 0, 0, 1, 1, 1]);
    const trackOffsets = input('uint32', [0, 2, 4]);
    const recipe = addTrackQualityRecipe(graph, {
      trajectory: {positions, timestamps: input('float32', [0, 1, 0, 1]), trackOffsets},
      thresholds: input('float32', [5, 100]),
      similarity: similarity
        ? {
            pairA: input('uint32', [0]),
            pairB: input('uint32', [1]),
            ...(decision ? {frechetEpsilon: input('float32', [2])} : {})
          }
        : undefined,
      mapMatching: matching
        ? {
            topology: {
              offsets: input('uint32', [0, 1, 2]),
              neighbors: input('uint32', [1, 0]),
              weights: input('float32', [1, 1]),
              nodePositions: input('float32x2', [0, 0, 1, 0])
            },
            parameters: input('float32', Array(GPU_MAP_MATCHING_PARAMETER_LENGTH).fill(1)),
            cellSize: 1,
            bounds: {minimum: [-1, -1], maximum: [2, 2]}
          }
        : undefined
    });
    const generic = expectRecipeResult(fixture, recipe, {
      outputs: [
        'metrics',
        'flags',
        'flaggedCounts',
        ...(similarity ? ['similarity'] : []),
        ...(matching ? ['matching'] : [])
      ],
      intermediates: ['positions', 'trackOffsets'],
      stages: [
        ...(similarity ? ['similarity'] : []),
        ...(matching ? ['map-matching-candidates', 'map-matching-routes'] : [])
      ]
    });
    expect(generic.intermediates['positions']).toBe(positions);
    expect(generic.intermediates['trackOffsets']).toBe(trackOffsets);
    expect(fixture.hasWriter(recipe.outputs.flags)).toBe(true);
    expect(fixture.hasWriter(recipe.outputs.flaggedCounts)).toBe(true);
    expect(Boolean(recipe.outputs.similarity?.frechetWithin)).toBe(decision);
    if (recipe.outputs.similarity) {
      const layout = recipe.status.stages.find(stage => stage.stage === 'similarity')?.layout;
      expect(layout?.kind).toBe('per-pair-bits');
      expect(layout?.view).toBe(recipe.outputs.similarity.pairStatus);
      expect(fixture.hasWriter(recipe.outputs.similarity.pairStatus)).toBe(true);
      if (recipe.outputs.similarity.frechetWithin)
        expect(fixture.hasWriter(recipe.outputs.similarity.frechetWithin)).toBe(true);
    }
    if (recipe.outputs.matching) {
      expect(fixture.hasWriter(recipe.outputs.matching.matchedEdges)).toBe(true);
      expect(
        generic.status.stages.find(entry => entry.stage === 'map-matching-routes')?.status
          .candidateOverflow
      ).toBe(recipe.outputs.matching.status.routeOverflow);
    }
  } finally {
    fixture.destroy();
  }
});
