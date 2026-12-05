// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';

export const REPLAY_TEXTURE_USAGE = Texture.SAMPLE | Texture.COPY_DST | Texture.RENDER_ATTACHMENT;

/** The same luma.gl upload path as a decoded camera frame, with a generated RGBA source. */
export function uploadReplayVideoFrame(
  texture: Texture,
  rgba: Uint8Array<ArrayBuffer>,
  timestamp: number
) {
  const frame = new VideoFrame(rgba, {
    format: 'RGBA',
    codedWidth: texture.width,
    codedHeight: texture.height,
    timestamp,
    colorSpace: {primaries: 'bt709', transfer: 'iec61966-2-1', matrix: 'rgb', fullRange: true}
  });
  try {
    texture.copyExternalImage({image: frame, width: texture.width, height: texture.height});
  } finally {
    frame.close();
  }
}
