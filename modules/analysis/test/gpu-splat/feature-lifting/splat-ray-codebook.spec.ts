// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUSplatCodebookQuery} from '../../../src/splat-analysis/feature-lifting/codebook-query/gpu-splat-codebook-query';
import {GPU_SPLAT_RAYCAST_STATUS} from '../../../src/splat-analysis/operations/gpu-splat-raycast';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {addRaycast, uploadRaycastGrid, uploadRaycastScene} from '../gpu-splat-raycast-test-utils';
import type {SplatReferenceRay} from '../reference/splat-ray-reference';
import {packSplatTestScene} from '../reference/splat-test-scenes';
import {gatherSplatRayCodebookReference} from './splat-ray-codebook-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type ResidentView = ReturnType<Fixture['view']>;
const SCORE_TOLERANCE = 3e-6;
const MISSING_SCORE_WORD = 0x7fc00000;

function readWords({buffer, view}: ResidentView) {
  return readIntegers(buffer, view.byteOffset).then(words => words.slice(0, view.length));
}

function writeWords({buffer, view}: ResidentView, ...words: number[]) {
  buffer.write(Uint32Array.from(words), view.byteOffset);
}

function makeCodebookInputs(fixture: Fixture) {
  const codeComplete = fixture.view('uint32', Uint32Array.of(1), 4);
  const codeApproximation = fixture.view('uint32', Uint32Array.of(1), 8);
  const props = {
    rowCount: 4,
    featureCount: 2,
    codebookCount: 3,
    codebook: fixture.view('float32', Float32Array.of(1, 0, 0, 1, -1, 0), 12).view,
    codes: fixture.view('uint32', Uint32Array.of(0xffff0000, 0x00020001), 4).view,
    query: fixture.view('float32', Float32Array.of(1, 0), 8).view,
    sourceIds: fixture.view('uint32', Uint32Array.of(40, 88, 0xffffffff, 40), 16).view,
    inputStatus: {complete: codeComplete.view, approximation: codeApproximation.view}
  };
  return {props, codeComplete, codeApproximation};
}

function makeResult(fixture: Fixture, rowCount: number) {
  const scores = fixture.view('float32', new Float32Array(rowCount).fill(-17), 12);
  const validity = fixture.view('uint32', new Uint32Array(rowCount).fill(42), 20);
  const sourceIds = fixture.view('uint32', new Uint32Array(rowCount).fill(42), 28);
  const complete = fixture.view('uint32', Uint32Array.of(77), 4);
  const inputIncomplete = fixture.view('uint32', Uint32Array.of(77), 8);
  const approximation = fixture.view('uint32', Uint32Array.of(77), 12);
  return {
    views: {
      scores: scores.view,
      validity: validity.view,
      sourceIds: sourceIds.view,
      status: {
        complete: complete.view,
        inputIncomplete: inputIncomplete.view,
        approximation: approximation.view
      }
    },
    async readColumns() {
      const [scoreWords, validityWords, idWords] = await Promise.all([
        readWords(scores),
        readWords(validity),
        readWords(sourceIds)
      ]);
      return {scoreWords, validity: validityWords, sourceIds: idWords};
    },
    async readStatus() {
      return (
        await Promise.all([
          readWords(complete),
          readWords(inputIncomplete),
          readWords(approximation)
        ])
      ).flat();
    }
  };
}

it('gathers raycast hits from unchanged scene scores, including duplicates and misses', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = packSplatTestScene({
      positions: [0, 4, 0, 3, 4, 0, 6, 4, 0, 9, 4, 0],
      scales: new Array<number>(12).fill(0.125),
      rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.8, 0.8, 0.8, 0.8]
    });
    const rays = [9, 0, 6, 12, 3, 9].map(
      (horizontalPosition): SplatReferenceRay => ({
        origin: [horizontalPosition, 0, 0],
        direction: [0, 1, 0],
        tMin: 0,
        tMax: 8
      })
    );
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-1, -1, -2], cellSize: 1},
      [14, 10, 4]
    );
    const sceneViews = uploadRaycastScene(fixture, grid.scene);
    const baselineRaycast = addRaycast(fixture, sceneViews, grid.port, rays, {id: 'baseline-rays'});
    const fedRaycast = addRaycast(fixture, sceneViews, grid.port, rays, {id: 'semantic-rays'});

    const {props, codeComplete} = makeCodebookInputs(fixture);
    const baseline = makeResult(fixture, 4);
    const actual = makeResult(fixture, 4);
    const gathered = makeResult(fixture, rays.length);
    fixture.graph.add(
      new GPUSplatCodebookQuery({
        ...props,
        id: 'baseline-codebook',
        output: baseline.views
      })
    );
    fixture.graph.add(
      new GPUSplatCodebookQuery({
        ...props,
        rayHits: fedRaycast.output,
        output: {...actual.views, rayHits: gathered.views}
      })
    );

    const expectedRows = [3, 0, 2, 0xffffffff, 1, 3];
    async function checkSubmission(codeCertificate: number, gridCertificate: number) {
      writeWords(codeComplete, codeCertificate);
      writeWords(grid.complete, gridCertificate);
      await fixture.run();
      const [raycast, baselineRays, sceneResult, baselineScene, rayResult] = await Promise.all([
        fedRaycast.read(),
        baselineRaycast.read(),
        actual.readColumns(),
        baseline.readColumns(),
        gathered.readColumns()
      ]);
      expect(raycast).toEqual(baselineRays);
      expect(raycast.rows).toEqual(expectedRows);
      expect(raycast.loss).toEqual([1 - gridCertificate]);
      expect(sceneResult).toEqual(baselineScene);
      expect(sceneResult.validity).toEqual([1, 0, 1, 1]);
      expect(sceneResult.sourceIds).toEqual([40, 88, 0xffffffff, 40]);
      expect(sceneResult.scoreWords[1]).toBe(MISSING_SCORE_WORD);
      const scores = new Float32Array(Uint32Array.from(sceneResult.scoreWords).buffer);
      for (const [index, expected] of [
        [0, 1],
        [2, 0],
        [3, -1]
      ]) {
        expect(Number.isFinite(scores[index])).toBe(true);
        expect(Math.abs(scores[index] - expected)).toBeLessThanOrEqual(SCORE_TOLERANCE);
      }
      expect(rayResult).toEqual(gatherSplatRayCodebookReference(raycast.rows, baselineScene));
      expect(rayResult.scoreWords[3]).toBe(MISSING_SCORE_WORD);
      const sceneStatus = [codeCertificate, 1 - codeCertificate, 1];
      expect(await actual.readStatus()).toEqual(sceneStatus);
      expect(await baseline.readStatus()).toEqual(sceneStatus);
      expect(await gathered.readStatus()).toEqual([0, 1 - codeCertificate * gridCertificate, 1]);
    }
    await checkSubmission(1, 1);
    await checkSubmission(0, 1);
    await checkSubmission(1, 0);
    await checkSubmission(1, 1);
  } finally {
    fixture.destroy();
  }
});

it('replays shifted hit rows and the scene approximation flag', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {props, codeApproximation} = makeCodebookInputs(fixture);
    const hitRows = fixture.view('uint32', Uint32Array.of(0, 3), 12);
    const complete = fixture.view('uint32', Uint32Array.of(1), 8);
    const scene = makeResult(fixture, props.rowCount);
    const gathered = makeResult(fixture, hitRows.view.length);
    fixture.graph.add(
      new GPUSplatCodebookQuery({
        ...props,
        rayHits: {hitRows: hitRows.view, status: {complete: complete.view}},
        output: {...scene.views, rayHits: gathered.views}
      })
    );

    async function checkSubmission(selectedRows: number[], approximation: number) {
      await fixture.run();
      expect(await gathered.readColumns()).toEqual(
        gatherSplatRayCodebookReference(selectedRows, await scene.readColumns())
      );
      expect(await scene.readStatus()).toEqual([1, 0, approximation]);
      expect(await gathered.readStatus()).toEqual([1, 0, approximation]);
    }
    await checkSubmission([0, 3], 1);
    writeWords(hitRows, 3, 0xffffffff);
    writeWords(codeApproximation, 0);
    await checkSubmission([3, 0xffffffff], 0);
  } finally {
    fixture.destroy();
  }
});

it('reports malformed hits and ray loss on empty scenes and batches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const words = (values: number[], offset = 0) =>
      fixture.view('uint32', Uint32Array.from(values), offset);
    const hitRows = words([0xffffffff, 0xffffffff], 12);
    const emptyHits = words([]);
    const rowStatus = words([GPU_SPLAT_RAYCAST_STATUS.NO_HIT, GPU_SPLAT_RAYCAST_STATUS.NO_HIT], 16);
    const complete = words([1], 20);
    const inputIncomplete = words([0], 24);
    const candidateOverflow = words([0], 28);
    const status = {
      complete: complete.view,
      inputIncomplete: inputIncomplete.view,
      candidateOverflow: candidateOverflow.view
    };
    const props = {
      rowCount: 0,
      featureCount: 1,
      codebookCount: 1,
      codebook: fixture.view('float32', Float32Array.of(1)).view,
      codes: words([]).view,
      query: fixture.view('float32', Float32Array.of(1)).view,
      sourceIds: words([]).view
    };
    const certified = [1, 0, 1];
    const uncertified = [0, 0, 1];
    const incomplete = [0, 1, 1];
    const variants = [
      ['combined', {hitRows: hitRows.view, rowStatus: rowStatus.view, status}, certified],
      ['certificate-only', {hitRows: hitRows.view, status: {complete: complete.view}}, certified],
      [
        'overflow-only',
        {hitRows: hitRows.view, status: {candidateOverflow: candidateOverflow.view}},
        uncertified
      ],
      ['unknown', {hitRows: hitRows.view}, uncertified],
      ['empty', {hitRows: emptyHits.view, status}, certified]
    ] as const;
    const results = variants.map(([name, rayHits, defaultStatus]) => {
      const rayCount = rayHits.hitRows.length;
      const result = makeResult(fixture, rayCount);
      fixture.graph.add(
        new GPUSplatCodebookQuery({
          ...props,
          id: `${name}-rays`,
          rayHits,
          output: {...makeResult(fixture, 0).views, rayHits: result.views}
        })
      );
      return {name, rayCount, result, defaultStatus};
    });

    async function checkStatus(
      overrides: Partial<Record<(typeof variants)[number][0], number[]>> = {}
    ) {
      await fixture.run();
      for (const {name, rayCount, result, defaultStatus} of results) {
        expect(await result.readColumns(), name).toEqual({
          scoreWords: new Array<number>(rayCount).fill(MISSING_SCORE_WORD),
          validity: new Array<number>(rayCount).fill(0),
          sourceIds: new Array<number>(rayCount).fill(0xffffffff)
        });
        expect(await result.readStatus(), name).toEqual(overrides[name] ?? defaultStatus);
      }
    }
    await checkStatus();
    writeWords(hitRows, 0, 0xffffffff);
    await checkStatus({
      combined: incomplete,
      'certificate-only': incomplete,
      'overflow-only': incomplete,
      unknown: incomplete
    });
    writeWords(hitRows, 0xffffffff, 0xffffffff);
    writeWords(rowStatus, GPU_SPLAT_RAYCAST_STATUS.TRUNCATED, GPU_SPLAT_RAYCAST_STATUS.NO_HIT);
    await checkStatus({combined: incomplete});
    writeWords(rowStatus, GPU_SPLAT_RAYCAST_STATUS.NO_HIT, GPU_SPLAT_RAYCAST_STATUS.NO_HIT);
    writeWords(complete, 0);
    await checkStatus({combined: incomplete, 'certificate-only': incomplete, empty: incomplete});
    writeWords(complete, 1);
    writeWords(inputIncomplete, 1);
    await checkStatus({combined: incomplete, empty: incomplete});
    writeWords(inputIncomplete, 0);
    writeWords(candidateOverflow, 1);
    await checkStatus({combined: incomplete, 'overflow-only': incomplete, empty: incomplete});
    writeWords(candidateOverflow, 0);
    await checkStatus();
  } finally {
    fixture.destroy();
  }
});
