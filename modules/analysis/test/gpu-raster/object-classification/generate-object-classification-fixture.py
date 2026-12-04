# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Print reference values for the original fixture (scikit-image 0.26, scikit-learn 1.8).

This optional generator is independent of Vitest and only uses tiny synthetic data.
"""

import json

import numpy as np
from skimage.measure import label, regionprops
from skimage.segmentation import watershed
from sklearn.tree import DecisionTreeClassifier


def generate():
    """Run the two upstream libraries and report the expected fixture values."""
    donut, right_edge, inner_right = 16777217, 16777216, 7
    elevation = np.broadcast_to(np.arange(4)[:, None], (4, 6))
    markers = np.array([
        [donut, 0, 0, 0, inner_right, right_edge],
        [0, 99, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ])
    mask = np.array([
        [1, 1, 1, 0, 1, 1],
        [1, 0, 1, 0, 1, 1],
        [1, 1, 1, 0, 1, 1],
        [0, 0, 0, 0, 0, 0],
    ], dtype=bool)
    segments = watershed(elevation, markers=markers, mask=mask, connectivity=1)
    first = np.array([[1, 2, 3, 99, 2, 4], [4, 90, 5, 99, 4, 6],
                      [6, 7, -99, 99, 6, 8], [99, 99, 99, 99, 99, 99]], dtype=float)
    first[first == -99] = np.nan
    first[1, 0] = np.nan
    second = np.array([[4, 4, 4, 99, 10, 8], [4, 99, 4, 99, 10, 8],
                       [4, 4, 4, 99, 10, 8], [99, 99, 99, 99, 99, 99]], dtype=float)
    segment_ids = np.unique(segments[segments != 0])
    rows = []
    for segment_id in segment_ids:
        inside = segments == segment_id
        padded = np.pad(inside, 1).astype(np.int32)
        faces = np.abs(np.diff(padded, axis=0)).sum() + np.abs(np.diff(padded, axis=1)).sum()
        rows.append([np.nanmean(first[inside] * 2 + 1), np.mean(second[inside]),
                     inside.sum(), faces])
    # Fit on the threshold boundary at the second band and perimeter. Duplicate the
    # high-second-band examples so the first split is unique, then check the learned splits.
    training_features = [[0, 9, 0, 9]] * 4 + [[0, 9, 0, 11]] + [[0, 11, 0, 9]] * 9
    training_classes = [0] * 4 + [1] * 10
    classifier = DecisionTreeClassifier(max_depth=2, random_state=0).fit(
        training_features, training_classes
    )
    tree = classifier.tree_
    assert tree.feature[0] == 1 and tree.threshold[0] == 10
    assert tree.feature[1] == 3 and tree.threshold[1] == 10
    assert tree.missing_go_to_left[:2].tolist() == [0, 1]
    print("forest", json.dumps({
        "format": "sklearn-forest",
        "version": 1,
        "estimator": "RandomForestClassifier",
        "n_features_in": classifier.n_features_in_,
        "classes": ["short", "large"],
        "trees": [{
            "children_left": tree.children_left.tolist(),
            "children_right": tree.children_right.tolist(),
            "feature": tree.feature.tolist(),
            "threshold": tree.threshold.tolist(),
            "missing_go_to_left": tree.missing_go_to_left.tolist(),
            "value": tree.value[:, 0, :].tolist(),
        }],
    }))
    print("segments", segments.tolist())
    print("ids and features", segment_ids.tolist(), rows)
    report_regions("ordinary", classifier, rows, segments, segment_ids)

    missing_rows = np.array(rows, dtype=float)
    missing_rows[segment_ids == inner_right, 1] = np.nan
    report_regions("missing second band", classifier, missing_rows, segments, segment_ids)

    above_threshold_rows = np.array(rows, dtype=float)
    above_threshold_rows[segment_ids == inner_right, 1] = 11
    report_regions("above threshold", classifier, above_threshold_rows, segments, segment_ids)


def report_regions(name, classifier, rows, segments, segment_ids):
    """Print classifier predictions and four-connected class regions for one frame."""
    predictions = classifier.predict(rows)
    classes = np.full(segments.shape, -1)
    for segment_id, prediction in zip(segment_ids, predictions):
        classes[segments == segment_id] = prediction
    regions = []
    for class_id in np.unique(predictions):
        for region in regionprops(label(classes == class_id, connectivity=1)):
            cells = sorted(row * 6 + column for row, column in region.coords.tolist())
            regions.append((cells[0], int(class_id), cells, int(region.euler_number)))
    print(name, "predictions", predictions.tolist())
    print(name, "regions (source, class, cells, Euler number)", sorted(regions))


if __name__ == "__main__":
    generate()
