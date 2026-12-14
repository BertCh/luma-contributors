# Measure connected regions in an occupied volume

Pass `output.regions` to `GPUVolumeVoxelization` or `GPUVolumeOccupancyFusion` to label
connected occupied cells and measure their voxel counts and bounding boxes in the same
WebGPU graph. Import both contributors and the `GPUOccupiedVolumeRegionsOutput` type from
`@luma-contributors/analysis/raster-analysis`. Omitting `regions` adds no GPU work.

- Voxelization uses nonzero `density`. Several points in one voxel contribute one occupied
  cell to its region. The bit-packed `occupancy` field remains available.
- Fusion uses observed cells with signed `logOdds >= 0`. A negative observed value is free.
  An unobserved cell is invalid, even when its stored log odds are zero.

The graph uses the published `@luma.gl/graph/gpu-volume` threshold for fusion, then connected
components and region measurements for either source. No CPU readback separates these stages.

## Example

Given an existing graph and voxelization props, allocate downstream views before adding
the contributor. This example uses transient views for consumption by later graph nodes.
Use imported buffers for any results that need to survive after execution.

```ts
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUVolumeVoxelization,
  type GPUVolumeVoxelizationProps,
  type GPUOccupiedVolumeRegionsOutput
} from '@luma-contributors/analysis/raster-analysis';

export function addVolumeRegions(graph: GPUCommandGraph, props: GPUVolumeVoxelizationProps) {
  const [width, height, depth] = props.grid.dimensions;
  const cells = width * height * depth;
  const regions: GPUOccupiedVolumeRegionsOutput = {
    connectivity: 6,
    labels: createTransientView(graph, 'labels', 'uint32', cells),
    validity: createTransientView(graph, 'observed', 'uint32', cells),
    voxelCounts: createTransientView(graph, 'counts', 'uint32', cells),
    minimumCoordinates: createTransientView(graph, 'lower', 'uint32x3', cells),
    maximumCoordinates: createTransientView(graph, 'upper', 'uint32x3', cells),
    status: {
      converged: createTransientView(graph, 'converged', 'uint32', 1),
      overflow: createTransientView(graph, 'overflow', 'uint32', 1)
    }
  };
  graph.add(new GPUVolumeVoxelization({...props, output: {...props.output, regions}}));
  return regions;
}
```

## Reading the result

Choose connectivity at construction. The default of 6 connects face neighbors. Select
18 to include edges or 26 to include corners. Labels use the lowest linear cell index
`x + width * (y + height * z)` in each component plus one. Label zero denotes background
or invalid data. Use `regions.validity` to distinguish them.

A positive label `L` addresses measurement slot `L - 1`. The three measurement arrays must
have the same positive capacity up to the grid's cell count. For example, a single occupied
voxel at linear index 7 has label 8 and needs eight slots. Full capacity covers any root
location. Empty slots have zero counts and coordinates. Minimum coordinates are inclusive
and maximum coordinates are exclusive in grid cells. Convert each corner to the scene
frame with `origin + voxelSize * corner`.

Each view uses its own packed buffer. Caller storage takes eight bytes per cell for labels
and validity, 28 bytes per measurement slot and eight bytes for the two status flags.
Device binding and dispatch limits apply. The graph also needs a parent word per cell
and, for fusion, a threshold mask word per cell.

**Check all three status words before consuming complete measurements.**

| Word | Required value | Meaning |
| --- | --- | --- |
| `output.status.complete` | 1 | The source volume completed. For fusion this certifies only the current frame. Invalid frame parameters leave the previous state in place, which may still yield converged labels. |
| `output.regions.status.converged` | 1 | Labeling stabilized. On exhaustion all labels, validity flags and measurements are zero. |
| `output.regions.status.overflow` | 0 | Every positive label fit the measurement capacity. On overflow labels and in-range measurements remain available. |

The optional construction parameter `regions.maximumIterations` accepts 1 through 64 and
defaults to `ceil(log2(cells)) + 2`. The budget includes a final no-change round. Input
data and grid placement remain live between submissions. Reset persistent fusion state
when changing the grid placement.
