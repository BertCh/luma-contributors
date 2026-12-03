// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import path from 'node:path';
import type {Plugin} from 'vite';
import {
  prepareDisplayRasters,
  verifyDisplayRasterOutput
} from '../scripts/prepare-display-rasters.mjs';

export function displayRasterPlugin(): Plugin {
  return {
    name: 'gridlight-display-rasters',
    apply: 'build',
    async configResolved(config) {
      await prepareDisplayRasters(undefined, config.publicDir);
    },
    async writeBundle() {
      if (this.environment.name !== 'client') return;
      const {root, build} = this.environment.config;
      await verifyDisplayRasterOutput(path.resolve(root, build.outDir));
    }
  };
}
