// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

declare module 'utif' {
  interface ImageFileDirectory {
    t270?: string[] | Uint8Array;
    t277?: number[];
    t33550?: number[];
    t33922?: number[];
    t42112?: string[] | Uint8Array;
    t42113?: string[] | Uint8Array;
    width?: number;
    height?: number;
    data?: Uint8Array;
  }

  const decoder: {
    decode(buffer: ArrayBuffer): ImageFileDirectory[];
    decodeImage(buffer: ArrayBuffer, directory: ImageFileDirectory): void;
  };

  export default decoder;
}
