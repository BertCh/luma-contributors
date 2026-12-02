// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUCartogramQualityReport,
  getGPUCartogramQualityReportParameterValues,
  type GPUCartogramQualityGeometry,
  type GPUCartogramQualityReportProps
} from '../../../src/gpu-spatial-analysis/cartogram-quality';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  ADJACENT_CELL_CARTOGRAM,
  ANISOTROPIC_CARTOGRAM,
  BOTH_EDGES_SUBDIVIDED_CARTOGRAM,
  NORMAL_TINY_CARTOGRAM,
  OVERLAPPING_RING_CARTOGRAM,
  CYCLIC_CARTOGRAM,
  exactCartogramOrientation,
  MIXED_CROSSING_CARTOGRAM,
  PAPER_MOVEMENT_CARTOGRAM,
  PAPER_TRANSLATION_CARTOGRAM,
  PAPER_UNPAIRED_CARTOGRAM,
  PARTIAL_CARTOGRAM,
  SMALL_TARGET_CARTOGRAM,
  SMALL_CARTOGRAM_SHEAR,
  SMALL_SHEAR_CARTOGRAM,
  SUBDIVIDED_FOLD_CARTOGRAM,
  SUBNORMAL_CARTOGRAM,
  UNEQUAL_FOLD_CARTOGRAM,
  computeCartogramQualityReference,
  FOLDED_CARTOGRAM,
  IDENTITY_CARTOGRAM,
  MULTIPOLYGON_CARTOGRAM,
  OVERLAPPING_CARTOGRAM,
  packCartogramGeometry,
  RADIAL_CARTOGRAM,
  SHARED_BORDER_CARTOGRAM,
  STRETCHED_CARTOGRAM,
  THIN_HOLE_CARTOGRAM,
  THIN_HOLE_RELATIVE_AREA_ERROR
} from './cartogram-quality-reference';
import {ELECTORAL_COLLEGE_CARTOGRAM} from './electoral-college-fixture';
import {createCartogramOutputViews} from './cartogram-quality-test-views';

function makeProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let sequence = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${name}-${sequence++}`, format, length);
  const geometry = (): GPUCartogramQualityGeometry => ({
    positions: view('positions', 'float32x2', 8),
    featureOffsets: view('feature-offsets', 'uint32', 3),
    polygonOffsets: view('polygon-offsets', 'uint32', 3),
    ringOffsets: view('ring-offsets', 'uint32', 3)
  });
  const props: GPUCartogramQualityReportProps = {
    before: geometry(),
    after: geometry(),
    values: view('values', 'float32', 2),
    parameters: view('parameters', 'float32', 1),
    deformationGradients: view('gradients', 'float32x4', 2),
    output: createCartogramOutputViews(view, 2, 4, true, true)
  };
  return {graph, props, view};
}

it('refuses unsupported coordinate systems and named grid, work and crossing limits', () => {
  const {props, view} = makeProps();
  const refuse = (overrides: Partial<GPUCartogramQualityReportProps>, message: RegExp) =>
    expect(() => new GPUCartogramQualityReport({...props, ...overrides})).toThrow(message);
  refuse(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    /^cartogram-quality-report .*longitude-latitude.*planar/
  );
  refuse({shapeGridSize: 129}, /^cartogram-quality-report shapeGridSize.*\[2, 128\]/);
  refuse({topologyGridSize: 1}, /^cartogram-quality-report topologyGridSize.*\[2, 128\]/);
  refuse({maximumCrossingPairs: -1}, /^cartogram-quality-report maximumCrossingPairs.*65536/);
  refuse({maximumCrossingPairs: 65537}, /^cartogram-quality-report maximumCrossingPairs.*65536/);
  refuse(
    {shapeGridSize: 128, before: {...props.before, positions: view('many', 'float32x2', 1024)}},
    /^cartogram-quality-report shapeGridSize squared times total before and after positions rows.*16777216/
  );
  refuse(
    {after: {...props.after, positions: view('many', 'float32x2', 8193)}},
    /^cartogram-quality-report after.positions rows.*\[3, 8192\]/
  );
  refuse(
    {before: {...props.before, featureOffsets: view('too-many', 'uint32', 258)}},
    /^cartogram-quality-report before.featureOffsets region count.*\[1, 256\]/
  );
});

it('refuses unsupported writable destinations inherited by either status record', () => {
  const {props, view} = makeProps();
  const {output} = props;
  const destination = view('unsupported-status', 'uint32', 1);
  const status = Object.assign(Object.create({complete: destination}), output.status);
  const crossingStatus = Object.assign(
    Object.create({approximation: destination}),
    output.crossings.status
  );
  expect(() => new GPUCartogramQualityReport({...props, output: {...output, status}})).toThrow(
    /^cartogram-quality-report output.status.complete has no writer/
  );
  expect(
    () =>
      new GPUCartogramQualityReport({
        ...props,
        output: {...output, crossings: {...output.crossings, status: crossingStatus}}
      })
  ).toThrow(/^cartogram-quality-report output.crossings.status.approximation has no writer/);
});

it('refuses malformed port formats, row counts, aliases and unsupported status', () => {
  const {props, view} = makeProps();
  const refuse = (overrides: Partial<GPUCartogramQualityReportProps>, message: RegExp) =>
    expect(() => new GPUCartogramQualityReport({...props, ...overrides})).toThrow(message);
  refuse(
    {values: view('wrong', 'float32', 1)},
    /^cartogram-quality-report values must have 2 rows/
  );
  refuse(
    {values: view('wrong', 'uint32', 2) as unknown as typeof props.values},
    /^cartogram-quality-report values must be packed.*float32/
  );
  refuse(
    {parameters: view('wrong', 'float32', 2)},
    /^cartogram-quality-report parameters must have 1 rows/
  );
  refuse(
    {after: {...props.after, featureOffsets: view('different', 'uint32', 2)}},
    /^cartogram-quality-report after.featureOffsets must have 3 rows/
  );
  refuse(
    {before: {...props.before, polygonOffsets: view('wrong', 'uint32', 1)}},
    /^cartogram-quality-report before.polygonOffsets rows.*\[2, 9\]/
  );
  refuse(
    {after: {...props.after, ringOffsets: view('wrong', 'uint32', 10)}},
    /^cartogram-quality-report after.ringOffsets rows.*\[2, 9\]/
  );
  refuse(
    {maximumCrossingPairs: 3},
    /^cartogram-quality-report output.crossings.leftRows must have 3 rows/
  );
  refuse(
    {
      output: {
        ...props.output,
        crossings: {...props.output.crossings, rightRows: view('short', 'uint32', 3)}
      }
    },
    /^cartogram-quality-report output.crossings.rightRows must have 4 rows/
  );
  refuse(
    {output: {...props.output, meanAreaError: view('wrong', 'float32', 2)}},
    /^cartogram-quality-report output.meanAreaError must have 1 rows/
  );
  const {output} = props;
  refuse(
    {output: {...output, status: {...output.status, invalidCount: view('wrong', 'uint32', 2)}}},
    /^cartogram-quality-report output.status.invalidCount must have 1 rows/
  );
  const wrongStatus = {...output.status, converged: view('wrong', 'uint32', 1)};
  refuse(
    {output: {...output, status: wrongStatus}},
    /^cartogram-quality-report output.status.converged.*supported/
  );
  const {crossings} = output;
  const wrongCrossingStatus = {...crossings.status, candidateOverflow: view('wrong', 'uint32', 1)};
  refuse(
    {output: {...output, crossings: {...crossings, status: wrongCrossingStatus}}},
    /^cartogram-quality-report output.crossings.status.candidateOverflow.*supported/
  );
  refuse(
    {deformationGradients: undefined},
    /^cartogram-quality-report deformationGradients and output.tissot.*together/
  );
  refuse(
    {deformationGradients: view('many', 'float32x4', 65537)},
    /^cartogram-quality-report deformationGradients rows.*65536/
  );
  refuse(
    {output: {...output, relativeAreaError: props.values}},
    /^cartogram-quality-report outputs must not share buffers with inputs/
  );
  refuse(
    {output: {...output, positionError: output.shapeError}},
    /^cartogram-quality-report shapeError and positionError must not overlap/
  );
  expect(() => getGPUCartogramQualityReportParameterValues(Infinity)).toThrow(
    /^getGPUCartogramQualityReportParameterValues positionScale must be a finite number/
  );
  expect(() => getGPUCartogramQualityReportParameterValues(0)).toThrow(
    /positionScale.*\[9.313225746154785e-10, 2000000000\]/
  );
  expect(() => getGPUCartogramQualityReportParameterValues(1, new Float32Array(2))).toThrow(
    /target length must be 1/
  );
  expect([...getGPUCartogramQualityReportParameterValues(10)]).toEqual([10]);
});

it('snapshots construction fields and audits the generated grid, sampling and publication kernels', () => {
  const {graph, props, view} = makeProps();
  const contributor = new GPUCartogramQualityReport(props);
  const topology = contributor.topologyGridSize;
  props.shapeGridSize = 0;
  props.output.crossings.leftRows = view('replacement', 'uint32', 1);
  props.before.featureOffsets = view('replacement', 'uint32', 1);
  const nodes = contributor.getCommandNodes(graph);
  const sources = getParsedKernelSources(
    nodes.filter(node => node.workload?.operation === contributor.id)
  );
  expect(sources.configurations.length).toBeGreaterThan(12);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const sourceFor = (suffix: string) => sources.get(`cartogram-quality-report-${suffix}`);
  expect(sourceFor('grid-coordinates')).toContain(`vec2f(${topology - 1}.0)`);
  expect(sourceFor('test-neighbor-edges')).toContain('classifySegments(start, end');
  expect(sourceFor('publish-crossing-pairs')).toContain('firstTrailingBit');
  expect(sourceFor('rasterize-after')).toContain('sourceInside ^ inside');
  expect(sourceFor('paper-compare-feature-offsets')).toContain(
    'beforeFeatures[beforeFeaturesOffset + index] != afterFeatures[afterFeaturesOffset + index]'
  );
  for (const statistic of ['shape', 'position']) {
    expect(sourceFor(`paper-publish-${statistic}`)).toContain('mismatch[mismatchOffset] == 0u');
    expect(sourceFor(`paper-publish-${statistic}`)).not.toContain('beforeFeatures');
  }
  const otherGraph = new GPUCommandGraph(createNullWebGPUDevice());
  expect(() => contributor.getCommandNodes(otherGraph)).toThrow(
    /^cartogram-quality-report views must belong to the target graph/
  );
});

it('keeps the candidate tests and omits pair storage in count-only mode', () => {
  const {graph, props, view} = makeProps();
  const contributor = new GPUCartogramQualityReport({
    ...props,
    maximumCrossingPairs: 0,
    deformationGradients: undefined,
    output: createCartogramOutputViews(view, 2, 0, false)
  });
  const nodes = contributor.getCommandNodes(graph);
  const sources = getParsedKernelSources(
    nodes.filter(node => node.workload?.operation === contributor.id)
  );
  expect(sources.get('cartogram-quality-report-test-neighbor-edges')).toContain('count++');
  expect(sources.get('cartogram-quality-report-test-neighbor-edges')).not.toContain('bitsOffset');
  expect(sources.has('cartogram-quality-report-clear-crossings')).toBe(false);
  expect(sources.has('cartogram-quality-report-publish-crossing-pairs')).toBe(false);
  expect(sources.has('cartogram-quality-report-publish-crossing-status')).toBe(true);
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('checks identity, the closed-form radial case, and area-preserving stretching', () => {
  const identity = computeCartogramQualityReference(IDENTITY_CARTOGRAM);
  expect(identity.relativeAreaError).toEqual([0, 0]);
  expect(identity.shapeError).toEqual([0, 0]);
  expect(identity.positionError).toEqual([0, 0]);
  expect(identity.validity).toEqual([1, 1]);
  expect(identity.crossings.status.requiredCount).toBe(0);

  const radial = computeCartogramQualityReference(RADIAL_CARTOGRAM);
  expect(radial.relativeAreaError[0]).toBeCloseTo(13 / 3, 12);
  expect(radial.relativeAreaError[1]).toBeCloseTo(1, 12);
  expect(radial.meanAreaError).toBeCloseTo(8 / 3, 12);
  expect(radial.maximumAreaError).toBeCloseTo(13 / 3, 12);
  expect(radial.shapeError).toEqual([0, 0]);
  expect(radial.positionError[0]).toBeCloseTo(Math.sqrt(5) / 10, 12);
  expect(radial.positionError[1]).toBeCloseTo(Math.sqrt(20.5) / 10, 12);
  expect(radial.tissot?.meanLogAxisRatio).toBeCloseTo(Math.log(2) / 2, 12);
  expect(radial.tissot?.maximumAngularDistortion).toBeCloseTo(2 * Math.asin(1 / 3), 12);
  expect(radial.tissot?.validCount).toBe(2);

  const stretched = computeCartogramQualityReference(STRETCHED_CARTOGRAM);
  expect(stretched.relativeAreaError).toEqual([0]);
  expect(stretched.shapeError).toEqual([0.5]);
  expect(stretched.positionError).toEqual([0]);
});

it('handles independent multipart layouts, folds, crossings between regions and valid shared borders', () => {
  const multipart = computeCartogramQualityReference(MULTIPOLYGON_CARTOGRAM);
  expect(multipart.shapeError).toEqual([0]);
  expect(multipart.relativeAreaError).toEqual([0]);
  expect(multipart.positionError[0]).toBeCloseTo(0.5, 12);
  const folded = computeCartogramQualityReference(FOLDED_CARTOGRAM);
  expect(folded.crossings).toEqual({
    leftRows: [0],
    rightRows: [2],
    status: {count: 1, requiredCount: 2, unresolvedCount: 0, overflow: 1, complete: 0}
  });
  expect(folded.relativeAreaError.every(Number.isNaN)).toBe(true);
  expect(folded.shapeError.every(Number.isNaN)).toBe(true);
  expect(folded.positionError.every(Number.isNaN)).toBe(true);
  expect(folded.validity).toEqual([0, 0]);
  expect(
    computeCartogramQualityReference(SHARED_BORDER_CARTOGRAM).crossings.status.requiredCount
  ).toBe(0);
  const overlap = computeCartogramQualityReference(OVERLAPPING_CARTOGRAM);
  expect(overlap.crossings.leftRows).toEqual([0]);
  expect(overlap.crossings.rightRows).toEqual([7]);
  expect(overlap.crossings.status.requiredCount).toBe(2);
  const adjacent = computeCartogramQualityReference(ADJACENT_CELL_CARTOGRAM);
  expect(adjacent.crossings.leftRows).toEqual([4, 5]);
  expect(adjacent.crossings.rightRows).toEqual([11, 10]);
  expect(adjacent.crossings.status.complete).toBe(1);
});

it('names missing required containers and packed views', () => {
  const {props} = makeProps();
  const omitStatus = {...props, output: {...props.output, status: undefined}};
  const omitOffset = {...props, before: {...props.before, featureOffsets: undefined}};
  expect(
    () => new GPUCartogramQualityReport(omitStatus as unknown as GPUCartogramQualityReportProps)
  ).toThrow(/^cartogram-quality-report output.status must be an object/);
  expect(
    () => new GPUCartogramQualityReport(omitOffset as unknown as GPUCartogramQualityReportProps)
  ).toThrow(/^cartogram-quality-report before.featureOffsets must be one packed view/);
});

it('bounds the command plan at the named geometry, topology, and Tissot maxima', () => {
  const {graph, props, view} = makeProps();
  const geometry = {...props.before, positions: view('maximum-vertices', 'float32x2', 8192)};
  const contributor = new GPUCartogramQualityReport({
    ...props,
    before: geometry,
    after: {...props.after, positions: view('maximum-after-vertices', 'float32x2', 8192)},
    topologyGridSize: 128,
    maximumShapeShiftCells: 16,
    maximumCrossingPairs: 65536,
    deformationGradients: view('maximum-gradients', 'float32x4', 65536),
    output: createCartogramOutputViews(view, 2, 65536, true, true)
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(contributor.estimatedCommandNodeCount).toBeGreaterThan(100);
});

it('uses the correct identity area after cycling the first vertex and retains the finite tiny-target error', () => {
  const [first, second, third] = CYCLIC_CARTOGRAM.before[0][0][0];
  expect(Number(exactCartogramOrientation(third, first, second)) * 2 ** -299).toBe(2 ** 25);
  const cyclic = computeCartogramQualityReference(CYCLIC_CARTOGRAM);
  expect(cyclic.relativeAreaError).toEqual([0]);

  const smallTarget = computeCartogramQualityReference(SMALL_TARGET_CARTOGRAM);
  expect(smallTarget.relativeAreaError[0]).toBe(2 ** 77);
  expect(smallTarget.maximumAreaError).toBe(2 ** 77);
  expect(smallTarget.meanAreaError).toBe(2 ** 76);
  expect(smallTarget.validity).toEqual([1, 1]);
});

it('invalidates unequal folds and keeps the crossing when subdividing at the contact', () => {
  const repeated = computeCartogramQualityReference(OVERLAPPING_RING_CARTOGRAM);
  expect(repeated.validity).toEqual([0]);
  expect(repeated.crossings.status.requiredCount).toBe(0);
  const unequal = computeCartogramQualityReference(UNEQUAL_FOLD_CARTOGRAM);
  // The two filled lobes have areas 9 and 1. Their signed difference of 8 is not a valid footprint.
  expect(unequal.crossings.status.requiredCount).toBe(1);
  expect(unequal.relativeAreaError[0]).toBeNaN();
  expect(unequal.positionError[0]).toBeNaN();
  expect(unequal.validity).toEqual([0]);
  const both = computeCartogramQualityReference(BOTH_EDGES_SUBDIVIDED_CARTOGRAM);
  expect(both.crossings.leftRows).toEqual([0]);
  expect(both.crossings.rightRows).toEqual([3]);
  const subdivided = computeCartogramQualityReference(SUBDIVIDED_FOLD_CARTOGRAM);
  expect(subdivided.crossings.leftRows).toEqual([0, 5]);
  expect(subdivided.crossings.rightRows).toEqual([3, 7]);
  expect(subdivided.crossings.status.requiredCount).toBe(
    computeCartogramQualityReference(FOLDED_CARTOGRAM).crossings.status.requiredCount
  );
});

it('separates paper metrics from the original metrics and checks near-singular finite Tissot scores', () => {
  const separated = computeCartogramQualityReference(PAPER_TRANSLATION_CARTOGRAM);
  expect(separated.shapeError).toEqual([1]);
  expect(separated.paper).toEqual({
    totalShapeError: 0,
    relativePositionError: 0,
    shapeValidCount: 2,
    positionPairCount: 1
  });
  const unmatched = computeCartogramQualityReference(PAPER_UNPAIRED_CARTOGRAM);
  expect(unmatched.paper).toEqual({
    totalShapeError: NaN,
    relativePositionError: NaN,
    shapeValidCount: 0,
    positionPairCount: 0
  });
  const beforeLayout = packCartogramGeometry(PAPER_UNPAIRED_CARTOGRAM.before);
  const afterLayout = packCartogramGeometry(PAPER_UNPAIRED_CARTOGRAM.after);
  expect([...beforeLayout.featureOffsets]).toEqual([0, 2, 3]);
  expect([...afterLayout.featureOffsets]).toEqual([0, 1, 3]);
  expect(afterLayout.ringOffsets).toEqual(beforeLayout.ringOffsets);
  expect(unmatched.validity).toEqual([1, 1]);
  expect(unmatched.crossings.status.complete).toBe(1);
  const translated = computeCartogramQualityReference(PAPER_MOVEMENT_CARTOGRAM);
  expect(translated.positionError).toEqual([0.5, 0.5]);
  expect(translated.paper?.relativePositionError).toBe(0);
  expect(translated.paper?.positionPairCount).toBe(1);
  const high = computeCartogramQualityReference(ANISOTROPIC_CARTOGRAM).tissot;
  const angular = 2 * Math.asin((1 - 2 ** -24) / (1 + 2 ** -24));
  expect(high?.maximumLogAxisRatio).toBeCloseTo(24 * Math.LN2, 12);
  expect(high?.meanLogAxisRatio).toBeCloseTo(12 * Math.LN2, 12);
  expect(high?.maximumAngularDistortion).toBeCloseTo(angular, 12);
  expect(high?.meanAngularDistortion).toBeCloseTo(angular / 2, 12);
  expect(high?.validCount).toBe(2);
  expect(high?.complete).toBe(1);
});

it('retains the analytic thin-hole area change and small-shear distortion in the reference', () => {
  const thinHole = computeCartogramQualityReference(THIN_HOLE_CARTOGRAM);
  expect(thinHole.relativeAreaError[0]).toBeCloseTo(THIN_HOLE_RELATIVE_AREA_ERROR, 8);
  const shear = computeCartogramQualityReference(SMALL_SHEAR_CARTOGRAM).tissot;
  expect(shear?.validCount).toBe(1);
  expect(shear?.complete).toBe(1);
  for (const score of [
    shear?.meanLogAxisRatio,
    shear?.maximumLogAxisRatio,
    shear?.meanAngularDistortion,
    shear?.maximumAngularDistortion
  ]) {
    expect(Math.abs(Number(score) / SMALL_CARTOGRAM_SHEAR - 1)).toBeLessThan(1e-6);
  }
});

it('keeps topology coverage independent of the metric flags and uses exact packed crossing predicates', () => {
  const measurableTopology = computeCartogramQualityReference(NORMAL_TINY_CARTOGRAM);
  expect(measurableTopology.validity).toEqual([0, 0]);
  expect(measurableTopology.crossings.status.complete).toBe(1);
  const subnormal = computeCartogramQualityReference(SUBNORMAL_CARTOGRAM);
  expect(subnormal.crossings.status).toEqual({
    count: 0,
    requiredCount: 0,
    overflow: 0,
    complete: 0,
    unresolvedCount: 2
  });
  const partial = computeCartogramQualityReference(PARTIAL_CARTOGRAM);
  expect(partial.validity).toEqual([1, 0]);
  expect(partial.meanAreaError).toBe(0);
  expect(partial.crossings.status.unresolvedCount).toBe(1);
  const tiny = 2 ** -60;
  expect(exactCartogramOrientation([1, 1], [0, 0], [tiny, 0])).toBeGreaterThan(0n);
  expect(exactCartogramOrientation([1, 1], [0, 0], [0, tiny])).toBeLessThan(0n);
  const mixed = computeCartogramQualityReference(MIXED_CROSSING_CARTOGRAM);
  expect(mixed.crossings.leftRows[0]).toBe(0);
  expect(mixed.crossings.rightRows[0]).toBe(35);
});

it('checks paper statistics on published electoral data with a controlled quarter-turn', () => {
  const report = computeCartogramQualityReference(ELECTORAL_COLLEGE_CARTOGRAM);
  expect(report.paper?.relativePositionError).toBeCloseTo(0.5, 12);
  expect(report.paper?.positionPairCount).toBe(3);
  expect(report.paper?.shapeValidCount).toBe(3);
  expect(report.paper?.totalShapeError).toBeGreaterThan(0);
  expect(report.paper?.totalShapeError).toBeLessThanOrEqual(
    report.shapeError.reduce((sum, score) => sum + score, 0)
  );
});
