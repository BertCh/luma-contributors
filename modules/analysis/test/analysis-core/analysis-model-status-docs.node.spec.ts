// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {readDocPage} from './doc-program';

it('documents separate formats for output status counts and measured scalars', () => {
  const model = readDocPage('model.md').replace(/\s+/g, ' ');

  expect(model).toContain('one `uint32` row for each scalar output status flag or integer count');
  expect(model).toContain("For measured scalars, use the operator's declared format.");
  expect(model).toContain('`gainVolume` and `lossVolume` each use one `float32` row.');
});

it('distinguishes status causes from completeness certificates in the analysis model', () => {
  const model = readDocPage('model.md').replace(/\s+/g, ' ');

  expect(model).toContain('For compact outputs, `overflow` reports final output truncation');
  expect(model).toContain(
    '`describeGPUSpatialWeights` preserves inherited completeness and loss views.'
  );
  expect(model).toContain(
    'A supplied zero weights certificate suppresses permutation inference even when both inherited capacity flags are clear.'
  );
  expect(model).toContain('use `invalidInput` for invalid draw counts.');
  expect(model).toContain(
    'Splat fusion reports upstream capacity loss in `candidateOverflow`, projection precision culls in `precisionCullCount` and invalid live settings in `invalidParameters`.'
  );
  expect(model).toContain(
    '`nonfiniteDepthCount` counts voxel lookups that find a nonfinite depth at a pixel marked valid.'
  );
  expect(model).toContain("Fusion's `complete` certifies only the current submission.");
});
