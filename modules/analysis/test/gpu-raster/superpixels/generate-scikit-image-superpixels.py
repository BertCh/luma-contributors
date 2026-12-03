# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate the aligned 6 by 6 SLIC labels with scikit-image 0.26.0.

The four scikit-image grid seeds are at (1, 1), (1, 4), (4, 1), (4, 4) in
row, column order, with step 3. Their initial feature is zero in both
implementations. The image already spans [0, 1] and the windows cover the
whole fixture in both implementations. Component postprocessing is disabled.
Redirect the JSON to scikit-image-0.26.0-slic.json when regenerating the fixture.
"""

import json

import numpy as np
import skimage
from skimage.segmentation import slic


def main():
    if skimage.__version__ != "0.26.0":
        raise RuntimeError("Fixture requires scikit-image 0.26.0")
    image = np.zeros((6, 6), dtype=np.float32)
    image[:, 0] = 1
    cases = []
    for compactness in (0.25, 2.0):
        labels = slic(
            image,
            n_segments=4,
            compactness=compactness,
            max_num_iter=10,
            sigma=0,
            convert2lab=False,
            enforce_connectivity=False,
            slic_zero=False,
            start_label=0,
            channel_axis=None,
        )
        cases.append({"compactness": compactness, "labels": labels.ravel().tolist()})
    print(json.dumps({
        "SPDX-License-Identifier": "MIT",
        "SPDX-FileCopyrightText": "Copyright (c) vis.gl contributors",
        "scikitImageVersion": skimage.__version__,
        "width": 6,
        "height": 6,
        "seedSpacing": 3,
        "cases": cases,
    }, indent=2))


if __name__ == "__main__":
    main()
