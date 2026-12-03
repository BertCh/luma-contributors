// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fileURLToPath} from 'node:url';
import {createExampleViteConfig} from '../../vite.config.shared';

export default createExampleViteConfig({
  websiteExampleName: 'splat-analysis-lab',
  config: {
    build: {
      rolldownOptions: {
        input: {
          lab: fileURLToPath(new URL('./index.html', import.meta.url)),
          residentSceneScenario: fileURLToPath(
            new URL('./resident-scene-scenario/index.html', import.meta.url)
          )
        }
      }
    }
  }
});
