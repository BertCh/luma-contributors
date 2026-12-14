# Landscape patterns and map disagreement

Use these moving windows to compare the arrangement of habitat, the mix of land covers,
or the spatial pattern of errors in a predicted map. For whole patches and areas, see
[landscape metrics and proximity](../gpu-spatial-analysis/landscape-ecology.md).

Import all four contributors from `@luma-contributors/analysis/raster-analysis`. Each accepts
`{id?, grid, radius, input, output}`. Set `radius` to an integer from 1 through 8 pixels.
A radius of 2 examines a 5 × 5 square around each center. Each observed cell has equal
weight. Use an equal-area grid to interpret cell fractions as area fractions.

**Inputs and missing values.** Each named input is a co-registered, packed uint32
`GPURasterBufferBand` with identity scale and offset. A zero validity mask, the band's
raw `noDataValue`, or `0xffffffff` marks a cell missing. A missing center invalidates
the result. Missing neighbors are omitted, and a pair or box must have all its members.
An observed code outside the specified range invalidates the whole window. For paired
maps the range check applies only to jointly observed cells.

**Outputs and replay.** Allocate a separate storage buffer per output, disjoint from all
inputs. Each plane has exactly `grid.width * grid.height` packed values and must fit the
device's storage binding limit. Each contributor writes two float32 metrics, a uint32
class or count, and uint32 `validity` (1 valid, 0 invalid). Invalid windows get NaN in
both float planes, zero counts and `0xffffffff` for a missing class. Grid, radius, band
metadata and view bindings are fixed at construction. Values and masks can change on
replay. A single dispatch visits at most 289 cells per window and needs no scratch buffers.

**Tile boundaries.** Each stage exposes `requiredHalo` equal to its radius. Expand the
input labels and masks on every side by that many cells, clip at the physical raster
edge, and retain only the original tile core. For example, a radius-two core covering
columns 20 through 29 requires input columns 18 through 31. Only the physical domain
edge should shorten a window. See [planning raster windows](./operations.md#planrasterwindows).

## `GPURasterForestFragmentation`

Pass `input.forest` with 1 for forest and 0 for background. Classify only forest centers.
The [Riitters method](https://research.fs.usda.gov/download/treesearch/5379.pdf) uses
two fractions. `forestDensity` (Pf) is the forest share of observed cells.
`forestConnectivity` (Pff) is the fraction of forest-touching cardinal pairs with
forest at both ends. Count each horizontal or vertical pair once within the window.
There must be at least one such forest-touching pair anywhere in the window. An isolated
center can still be classified if a pair elsewhere qualifies.

The `fragmentationClass` codes use the [GRASS threshold conventions](https://grass.osgeo.org/grass-stable/manuals/addons/r.forestfrag.html).
The classifier compares integer products to preserve ties before float rounding.

| Code | Class | Rule |
| --- | --- | --- |
| 1 | Patch | Pf below 0.4 |
| 2 | Transitional | Pf at least 0.4 and below 0.6 |
| 3 | Edge | Pf at least 0.6 and below Pff |
| 4 | Perforated | Pf at least 0.6, below 1 and above Pff |
| 5 | Undetermined | Pf at least 0.6, below 1 and equal to Pff |
| 6 | Interior | Pf equals 1 |

In the two windows below, both centers have six forest cells out of nine. Of ten
forest-touching pairs, seven connect forest cells on the left, six on the right.
The results are edge and perforated respectively.

```text
111    111
111    110
000    100
```

## `GPURasterLocalLacunarity`

Pass `input.foreground` with 1 for habitat and 0 for background. The center can be either.
The [gliding-box method](https://www.geobabble.org/~hnw/plotnick.pdf) measures variation
in mass, the number of occupied cells in each box. Slide a **fixed 2 × 2 box** by one
pixel over every complete position inside the moving window. The radius changes the
region summarized, while the box size stays fixed.

`boxCount` is the number of complete observed boxes and `meanMass` is their mean mass.
`lacunarity` is the mean squared mass divided by the square of the mean mass.
Include empty boxes. If no complete box has positive mass, all outputs are invalid.
One occupied cell at the center of a 3 × 3 window produces four equal masses and
lacunarity 1. Moving it to a corner gives masses 1, 0, 0, 0 and lacunarity 4.

## `GPURasterLandscapeDiversity`

Pass `input.landCover` with class codes 0 through 15. Zero is a real class. Recode sparse
categories upstream. Following the [moving-window landscape metrics](https://r-spatialecology.github.io/landscapemetrics/articles/guide_moving_window.html)
approach, each window has its own class proportions `p` over observed cells.

- `richness` counts classes present.
- [Shannon diversity](https://r-spatialecology.github.io/landscapemetrics/reference/lsm_l_shdi.html)
  (`shannon`) is the sum of `−p ln(p)` over classes present.
- [Simpson diversity](https://r-spatialecology.github.io/landscapemetrics/reference/lsm_l_sidi.html)
  (`simpson`) is one minus the sum of squared proportions.

Two equally represented classes give richness 2, Shannon ln(2) and Simpson 0.5.
Both diversity indices are zero for a single observed class.

## `GPURasterMapDisagreement`

Pass binary `input.reference` and `input.comparison` bands. Each window decomposes
the fraction of mismatched labels into [quantity and allocation disagreement](https://commons.clarku.edu/faculty_geography/760/).
Let `omissions` count cells with reference 1 and comparison 0, and `commissions`
count the reverse. `sampleCount` counts all jointly observed cells, including matches.

- `quantity` is `abs(omissions − commissions) / sampleCount`.
- `allocation` is `2 × min(omissions, commissions) / sampleCount`.

One omission and one commission among four observed cells give quantity 0 and allocation
0.5. Two omissions give quantity 0.5 and allocation 0. Both windows have the same
overall mismatch. The outputs describe local observations. Overlapping windows share
cells, so averaging the results does not recover a global confusion matrix.
