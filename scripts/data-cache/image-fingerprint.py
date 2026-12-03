# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Hash canonical RGB or RGBA pixels with the dimensions and mode in the hash input."""

import hashlib
import json
import sys

from PIL import Image


def fingerprint_image(path):
    with Image.open(path) as image:
        mode = 'RGBA' if 'A' in image.getbands() or 'transparency' in image.info else 'RGB'
        pixels = image.convert(mode)
        width, height = pixels.size
        digest = hashlib.sha256(f'{width} {height} {mode}\n'.encode('ascii'))
        digest.update(pixels.tobytes())
        return {'width': width, 'height': height, 'mode': mode, 'sha256': digest.hexdigest()}


if __name__ == '__main__':
    print(json.dumps([fingerprint_image(path) for path in sys.argv[1:]]))
