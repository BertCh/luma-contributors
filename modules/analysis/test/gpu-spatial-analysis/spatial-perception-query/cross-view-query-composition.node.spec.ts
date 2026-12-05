// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {publishCrossView} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-geometry';
import {GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS} from '../../../src/raster-analysis/cross-view-point-query/index';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';

it('decodes each cross-view row code and withholds invalid coordinates and lines', async () => {
  const {view, device} = createKernelAuditContext('cross-view-query-publication');
  try {
    const outputs = {
      pixels: view('float32x2', 1),
      rowStatus: view('uint32', 1),
      epipolarLines: view('float32x3', 1),
      status: {complete: view('uint32', 1)}
    };
    const codes = GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS;
    const cases = [
      [codes.unavailable, 'no-depth'],
      [codes.visible, 'visible'],
      [codes.hidden, 'hidden'],
      [codes.outsideImage, 'outside'],
      [codes.predicted, 'projected'],
      [codes.invalidInput, 'invalid'],
      [0xffffffff, 'invalid']
    ] as const;
    const media = {kind: 'image', mediaIndex: 1, width: 3, height: 2} as const;
    for (const [code, visibility] of cases) {
      const complete = visibility === 'invalid' ? 0 : 1;
      // Even a finite payload cannot authorize an invalid row.
      const words = new Map<GraphDataView, Uint32Array>([
        [outputs.pixels, new Uint32Array(Float32Array.of(1.25, 0.25).buffer)],
        [outputs.rowStatus, Uint32Array.of(code)],
        [outputs.epipolarLines, new Uint32Array(Float32Array.of(0, 1, -0.25).buffer)]
      ]);
      const publication = publishCrossView(
        {
          check(name, port, format, length) {
            expect(port.format, name).toBe(format);
            expect(port.length, name).toBe(length);
          },
          copyWords(port, count) {
            const payload = words.get(port);
            if (!payload) throw new Error('Unexpected cross-view publication port');
            expect(payload).toHaveLength(count);
            return async () => payload;
          },
          status(ports) {
            expect(ports?.complete).toBe(outputs.status.complete);
            return async () => ({complete});
          }
        },
        outputs,
        media
      );

      expect(await publication.read()).toMatchObject({
        value: {
          visibility,
          point: complete ? {x: 1.25, y: 0.25, mm_ix: 1, pixelOrigin: 'center'} : null,
          epipolarLine: complete ? [0, 1, -0.25] : undefined
        },
        status: {complete}
      });
    }
  } finally {
    device.destroy();
  }
});
