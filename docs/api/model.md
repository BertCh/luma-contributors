---
title: Analysis model
description: Choose an execution form and understand views, outputs, status and context before your first analysis.
---

# Analysis model

Find an analysis, then choose how to run it. Start with the [task chooser](./README.md#find-an-operation)
or look up a known method in the [analysis catalog](./analysis-catalog.md). Check the operator's
reference for its available forms, input formats, output layout and limits.

## Choose how to run it

| Form | When to use it |
| --- | --- |
| GPU contributor | Use a class whose `getCommandNodes(graph)` declares work on a `GPUCommandGraph` when you have GPU views and want to control allocation and submission. [Running contributors](./gpu-spatial-analysis/concepts.md#running-contributors) |
| GPU operation | Use a `GPU…Operation` when a `GPUGraph` should resolve named values and plan intermediate storage for the same GPU algorithm. [Graph walkthrough](./operation-forms-and-cpu-twins.md#the-same-fit-inside-a-graph) |
| CPU operation | Use a `CPU…Operation` for a named-value CPU stage when its workload and the cost of transfers at CPU/GPU boundaries suit CPU execution. [Choosing CPU or GPU](./operation-forms-and-cpu-twins.md#choosing-cpu-or-gpu) |
| CPU function | Call `compute…OnCPU` directly when your inputs are host arrays and you want a host result. [CPU walkthrough](./operation-forms-and-cpu-twins.md#variogram-fitting-without-a-graph) |
| Recipe | Use an `add…Recipe` when you want a predefined workflow on your command graph. Check its return type for outputs and diagnostics. [Recipe examples](./gpu-spatial-analysis/recipes.md) |

## Own the resources and submission

For the direct GPU path, your application creates the `GPUCommandGraph` on a WebGPU device it
creates or borrows. It imports input and output buffers, whose owners retain them, and the compiled
graph manages its transient storage. The application compiles the graph, encodes its commands and
submits them on the device. Read results after submission. Destroy the compiled graph first, then
any contributor-owned resources and the buffers you allocated. The owner of a borrowed device
keeps responsibility for that device. [Device-to-readback walkthrough](./operation-forms-and-cpu-twins.md#point-density-from-device-to-readback)
· [Contributor cleanup](./gpu-spatial-analysis/concepts.md#running-contributors)
· [Borrowing Deck's device](./README.md#using-a-deck-owned-device)

For a mixed logical graph, the application supplies the device and binds inputs. `compiled.run()`
submits GPU stages as needed, and returned output vectors belong to the caller.
[Mixed graph walkthrough](./operation-forms-and-cpu-twins.md#the-same-fit-inside-a-graph)

A `GraphDataView` identifies a range of a graph buffer with a byte offset, a format and a length
in rows. A `float32x2` row has two float components. A port groups or names the views used for a
particular input or output. [View setup](./operation-forms-and-cpu-twins.md#point-density-from-device-to-readback)
· [Shared ports](./gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning)

## Bind inputs and read results

Pass input views, settings and writable destinations as constructor props. Check the reference for
the views you must allocate and for any output the producer publishes as a readable port. After
`graph.add(contiguity)`, pass `contiguity.outputWeights` to the consumer, where `contiguity` is your
`GPUContiguityWeights` instance. It carries the views, weights metadata and loss evidence together.
[Contiguity weights](./gpu-spatial-analysis/operators-weights.md#gpucontiguityweights)

Use one `uint32` row for each scalar output status flag or integer count. For measured scalars,
use the operator's declared format. In splat change detection, `gainVolume` and `lossVolume` each
use one `float32` row. [Change detection](./splat-analysis.md#gpusplatchangedetection)

For compact outputs, `overflow` reports final output truncation and the documented live count
bounds the readable prefix. `candidateOverflow` can report earlier capacity loss, including
inherited loss. `iterationLimitReached` reports an exhausted iteration budget before convergence.
A `complete` value of `1` certifies the result or stage named by the producer. Status views can
share an allocation where the operator permits it. Population support alignment exposes named
stage views into one packed destination. [Shared status](./gpu-spatial-analysis/concepts.md#conventions)
· [Population support alignment](./gpu-spatial-analysis/urban-ecology-lenses.md#addpopulationsupportalignmentrecipe)
· [Packed destination contract](https://github.com/visgl/luma-contributors/blob/master/dev-docs/contributor-contract.md#1-shape)

`describeGPUSpatialWeights` preserves inherited completeness and loss views. A supplied zero
weights certificate suppresses permutation inference even when both inherited capacity flags are
clear. Derived weights use `candidateOverflow` for capacity loss. A failed input certificate
clears `outputWeights.status.complete` and sets the optional caller-owned
`output.status.inputIncomplete`. The permutation tests use `invalidInput` for invalid draw counts.
[Spatial weights](./gpu-spatial-analysis/operators-weights.md#spatial-weights)
· [Permutation tests](./gpu-spatial-analysis/operators-statistics.md#gpulocalpermutationtest-and-gpuglobalpermutationtest)

Splat fusion reports upstream capacity loss in `candidateOverflow`, projection precision culls in
`precisionCullCount` and invalid live settings in `invalidParameters`. `nonfiniteDepthCount` counts
voxel lookups that find a nonfinite depth at a pixel marked valid. Fusion's `complete` certifies only
the current submission.
[Splat fusion](./splat-analysis.md#gpusplattsdffusion)

## Supply the context

- **Spatial context** answers how to interpret coordinates and measure distance or area in the
  applicable frame and units. [Spatial frames](./gpu-spatial-analysis/spatial-frames.md)
- **Temporal context** answers how to interpret timestamps, their encoding and units, and the time
  axis when the calculation uses one. [Temporal context](./gpu-spatial-analysis/temporal-context.md)
- **Raster grid** answers where each row and column lands in world coordinates and how many cells
  the raster has along each axis. Check alignment before extracting bands for a joint calculation.
  [Raster alignment](./gpu-raster/README.md#check-alignment-before-extracting-bands)

## Reuse a compiled graph

Per-frame inputs include new contents in the same bound views, such as coordinates or a parameter
buffer. Update them before encoding and submitting again. A change to a
compile-time setting such as view length, grid dimensions or the set of optional outputs calls for
a new graph. Use each operator's reference to tell which settings are per-frame.
[Reusing a compiled graph](./gpu-spatial-analysis/concepts.md#running-contributors)

## Glossary

| Term | Meaning |
| --- | --- |
| Row | One record at an ordinal in a specified table or vector. [Row domains](./gpu-spatial-analysis/movement-semantics.md#row-domains-and-gathers) |
| Feature | One logical geometry-bearing observation, which may have multiple parts. [Geometry ports](./gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning) |
| Position | Coordinate tuple locating an observation in a specified frame. [Spatial frames](./gpu-spatial-analysis/spatial-frames.md#frame-model) |
| Vertex | Position used by a geometric primitive, such as a line or ring. [Geometry ports](./gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning) |
| Node | Member of a specified graph, such as a network junction or a command in a command graph. [Network concepts](./gpu-network/concepts.md) · [Command graphs](./gpu-spatial-analysis/concepts.md#running-contributors) |
| Edge | Connection between two nodes in a specified graph. [Network conventions](./gpu-network/concepts.md#conventions) |
| Segment | Bounded portion of a line or track. [Trajectory segments](./gpu-spatial-analysis/movement-semantics.md#gputrajectorysegments) |
| Track | Ordered sequence of fixes for one moving object. [Movement semantics](./gpu-spatial-analysis/movement-semantics.md) |
| Ring | One closed polygon boundary, either a shell or a hole. [Polygon ports](./gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning) |
| Cell | One addressable unit of a tessellation. [Cell operators](./gpu-spatial-analysis/operators-cells.md) |
| Tile | Rectangular block used to partition a grid or image. [Raster tiles](./gpu-raster/isolines-tiles.md) |
| Band | One sampled value plane of a raster. [Raster bands](./gpu-raster/README.md) |
| Grid | Addressing and placement of samples. [Raster alignment](./gpu-raster/README.md#check-alignment-before-extracting-bands) |
| Zone | Spatial support over which observations are aggregated. [Zonal statistics](./gpu-raster/operations-analysis.md#gpurasterzonalstatistics) |
| Region | Spatially defined group. [Region statistics](./gpu-spatial-analysis/operators-statistics.md#gpuregionstatistics) |
| Group | Set of observations sharing an aggregation key. [Group statistics](./gpu-dataframe-analysis.md#gpugroupstatistics) |
| Class | Category assigned under a stated classification. [Class assignment](./gpu-spatial-analysis/operators-dynamics.md#gpuclassassignment) |
| Label | Value indicating group membership. [Clustering labels](./gpu-spatial-analysis/operators-statistics.md#gpudbscan) |
| Key | Value used for lookup or grouping in a key space. [Dataframe analysis](./gpu-dataframe-analysis.md) |
| ID | Identifier in a stated identity space. [Row domains and IDs](./gpu-spatial-analysis/movement-semantics.md#row-domains-and-gathers) |
| Index | Ordinal into a specified collection. [Compact pairs](./gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning) |
| Offset | Boundary or displacement measured in a specified target and unit. [Geometry offsets](./gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning) |
| Count | Number of members of the named population. [Compact output and status](./gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning) |
| Capacity | Maximum number of slots available for the specified output or working set. [Compact output and status](./gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning) |
| Weight | Scalar contribution under a stated model, such as network traversal cost or statistical influence. [Costs and influence](./gpu-network/concepts.md#routing-costs-versus-statistical-influence) |
| Neighbor | Target satisfying a specified relationship to a query. [Spatial weights operators](./gpu-spatial-analysis/operators-weights.md) |
| Pair | Association of two entities. [Compact pairs](./gpu-spatial-analysis/concepts.md#shared-ports-status-and-planning) |
| Candidate | Entity selected for possible acceptance in later refinement. [Spatial joins](./gpu-spatial-analysis/operators-joins.md) |
| Mask | Selection predicate for an input population. [Spatial conventions](./gpu-spatial-analysis/concepts.md#conventions) |
| Validity | Whether a value is usable in its own row domain. [Raster bands and status](./gpu-raster/README.md#wiring-uint32-planes-and-compact-status) |
| Contributor | Class declaring GPU command nodes against bound views. [Running contributors](./gpu-spatial-analysis/concepts.md#running-contributors) |
| Operator | Discoverable analysis entry identified by its package entry point and export name. [Catalog identity](./analysis-catalog.md) |
| Operation | Named-value execution form when used as a class suffix. [Operation forms](./operation-forms-and-cpu-twins.md) |
| Kernel | Device computation used to implement a stage. [Computation records](./computation-record.md) |
| Recipe | A function that declares a named analysis workflow on a command graph. [Recipes](./gpu-spatial-analysis/recipes.md) |
| Form | Way to invoke an analytical contract. [Choose how to run it](#choose-how-to-run-it) |
| Twin | CPU counterpart of a GPU analysis in the execution guides. [CPU twins](./operation-forms-and-cpu-twins.md) |
| Lens | View for inspecting one aspect of a recorded computation. [Computation views](./computation-views.md) |
| Family | Group of related analyses within the stated package, catalog or algorithm grouping. [Catalog families](./analysis-catalog.md) |
| Capability | Catalog grouping that can also record an analytical opportunity. [Capability catalog](./gpu-spatial-analysis/concepts.md#ontology-and-capability-catalogue) |
