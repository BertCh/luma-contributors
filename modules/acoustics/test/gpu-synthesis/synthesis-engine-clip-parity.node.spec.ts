// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {CPUSynthesisEngine} from '../../src/gpu-synthesis/synthesis-engine-cpu';
import {
  createClipParityCases,
  expectEngineClipParity,
  TWIN_CLIP_PARITY_LIMITS
} from './clip-parity-helpers';

test('the CPU synthesis engine matches percussion clips and measures harp differences', async () => {
  await expectEngineClipParity(
    'CPU engine',
    props => new CPUSynthesisEngine(props),
    TWIN_CLIP_PARITY_LIMITS
  );
});

test('modal events use the default vertex for out-of-range scalars and honor explicit vertices', async () => {
  const {element, events} = createClipParityCases().find(
    ({instrument, clip}) => instrument === 'timpani' && clip === 'solo'
  )!;
  const engine = new CPUSynthesisEngine({elements: [{...element, id: 'timpani', kind: 'modal'}]});
  try {
    const [event] = events;
    expect(engine.schedule('timpani', 0, {...event, position: 1.25})).toEqual({
      status: 'scheduled',
      frame: 0
    });
    expect(engine.schedule('timpani', 1, {...event, vertexIndex: 1})).toEqual({
      status: 'scheduled',
      frame: 1
    });
    expect((await engine.exportState()).schedule.pending).toMatchObject([
      {positionX: element.excitationVertexIndex},
      {positionX: 1}
    ]);
  } finally {
    engine.destroy();
  }
});
