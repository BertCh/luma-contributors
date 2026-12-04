// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getGPUAnalysisCapabilityCatalog} from '../../../src/gpu-spatial-analysis/ontology/index';

it('uses subject names for every capability ID', () => {
  const capabilities = getGPUAnalysisCapabilityCatalog();
  const capabilityIds = capabilities.map(({id}) => id);
  const passName = /^(coverage|expansion|wave|tranche|platform|kepler|spatiotemporal-review)(-|$)/;
  // Wave refraction is the physical process named by the documented raster capability.
  expect(capabilityIds.filter(id => passName.test(id) && id !== 'wave-refraction')).toEqual([]);
});

it('resolves every related capability ID against the public catalog', () => {
  const capabilities = getGPUAnalysisCapabilityCatalog();
  const capabilityIds = new Set(capabilities.map(({id}) => id));
  for (const capability of capabilities) {
    for (const relatedId of capability.relatedCapabilities ?? []) {
      expect(capabilityIds.has(relatedId), `${capability.id} links to ${relatedId}`).toBe(true);
    }
  }
});
