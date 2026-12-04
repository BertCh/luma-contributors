var e={slug:`api/pointcloud-analysis`,title:`Point cloud analysis`,html:`<h1 id="point-cloud-analysis">Point cloud analysis</h1>
<p><code>@luma-contributors/analysis/pointcloud-analysis</code> provides experimental WebGPU point-cloud
neighborhoods, local shape, terrain surfaces, ground classification, rigid registration, and
surface change as operations in a caller-owned <code>GPUCommandGraph</code>. Voxel downsampling, radius
filtering and octree construction (<code>GPUPointCloudVoxelDownsample</code>, <code>GPUPointCloudRadiusFilter</code>,
<code>GPUPointCloudOctree</code>) are owned by luma.gl: see
<a href="https://luma.gl/docs/api-reference/experimental/gpu-pointcloud"><code>@luma.gl/graph/gpu-pointcloud</code></a>.</p>
<table>
<thead>
<tr>
<th>Operation</th>
<th>Result</th>
<th>Cost</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUPointCloudNeighborhoods</code></td>
<td>Bounded nearest 3D neighbors and actual radius support</td>
<td>With <code>grid</code>: sort + visited candidates × capacity. Without: O(queries × points × capacity), refused above 2^27 query-point pairs</td>
</tr>
<tr>
<td><code>GPUPointCloudFeatures</code></td>
<td>Oriented normals, covariance eigenvalues, shape measures</td>
<td>O(points × capacity)</td>
</tr>
<tr>
<td><code>GPUPointCloudStatisticalFilter</code></td>
<td>Mean neighbor distance and neighborhood-query-aligned inlier mask</td>
<td>O(queries × capacity) + bounded-count published reductions</td>
</tr>
<tr>
<td><code>GPUPointCloudSurfaces</code> / <code>GPUPointCloudHeight</code></td>
<td>Indexed DTM/DSM/CHM and cell, bilinear or bounded-IDW HAG</td>
<td>Sort + O(points + cells); HAG O(points × sampling window)</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#addpointcloudtreecrownsrecipe"><code>addPointCloudTreeCrownsRecipe</code></a></td>
<td>Crown labels per raster cell and original return, plus a compact tree table</td>
<td>Point sorting, bounded summit-disc searches and a four-connected FIFO flood on up to 16,384 cells</td>
</tr>
<tr>
<td><code>GPUPointCloudGroundHeight</code></td>
<td>Signed height over scattered ground with optional geoid correction</td>
<td>Ground index build, optional Delaunay tessellation and O(queries × maximumNodeVisits) traversal</td>
</tr>
<tr>
<td><code>GPUPointCloudCoordinateViews</code></td>
<td>Packed XY, local Z, source rows and independent validity for a resident XYZ view</td>
<td>O(points) with one scalar publication</td>
</tr>
<tr>
<td><code>GPUPointCloudRasterize</code></td>
<td>Count, minimum, maximum, mean, population standard deviation and IDW from points</td>
<td>Bin: O(points + cells). Radius: O(points × stencil cells + cells)</td>
</tr>
<tr>
<td><code>COPCPointCloudPages</code></td>
<td>Bounded LAS column batches from selected COPC nodes in one local Cartesian frame</td>
<td>Host decode and O(points) packing per node</td>
</tr>
<tr>
<td><code>GPUCOPCPageOctree</code></td>
<td>Independent additive octree and page-local point indices</td>
<td>Stable Morton sort plus work bounded by page size and octree depth</td>
</tr>
<tr>
<td><code>GPUPointCloudPlotMetrics</code></td>
<td>Height percentiles, canopy cover, point density and LAS return ratios by cell or plot</td>
<td>Two stable sorts of membership rows, bounded segment searches and dense output writes</td>
</tr>
<tr>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupointcloudsection"><code>GPUPointCloudSection</code></a></td>
<td>Compact source rows, chainage, signed offset and elevation within a polyline slab</td>
<td>Segment BVH build, candidate traversal and refinement, and a source-row scan</td>
</tr>
<tr>
<td><code>GPUPointCloudGround</code> / <code>GPUPointCloudSMRF</code></td>
<td>Progressive morphology / SMRF ground mask/classification</td>
<td>O(cells × sum(windowArea) + points × stages)</td>
</tr>
<tr>
<td><code>GPUPointCloudClothGround</code></td>
<td>Inverted-cloth terrain estimate and source-row ground labels</td>
<td>O(points + cells × (1 + executed sweeps))</td>
</tr>
<tr>
<td><code>GPUPointCloudRuleClassification</code></td>
<td>Source-row ground, building, vegetation and unknown labels with validity</td>
<td>O(points + plane capacity), including the invalid-row reduction</td>
</tr>
<tr>
<td><code>GPUPointCloudICP</code></td>
<td>Point-to-point, point-to-plane or generalized rigid transform, robust weights, status/history</td>
<td>With <code>targetGrid</code>: O(iterations × visited candidates + sourcePoints). Without: O(iterations × source × target), refused above 2^27 pairs</td>
</tr>
<tr>
<td><code>GPUPointCloudChange</code></td>
<td>Signed cylinder change, confidence interval and support</td>
<td>With <code>grid</code>: sort + O(cores × points in the cylinder's cells). Without: O(cores × totalPoints), refused above 2^27 core-point pairs</td>
</tr>
<tr>
<td><code>GPUPointCloudVoxelCentroids</code></td>
<td>Per-voxel XYZ means, populations and minimum source rows</td>
<td>Sort + O(points + voxels × log(points + 2))</td>
</tr>
<tr>
<td><code>GPUPointCloudVoxelMerge</code></td>
<td>Associative merge of per-part voxel counts, centroids, representatives and attribute means</td>
<td>O(voxels × parts)</td>
</tr>
</tbody>
</table>
<h2 id="runtime-parameter-updates">Runtime parameter updates</h2>
<p>For features, statistical filtering, progressive ground filtering, SMRF, ICP and M3C2 change, import a caller-owned
<code>GPUParameterBuffer</code> from <code>@luma-contributors/analysis/analysis-core</code>, initialize it with the
contributor's <code>getGPUPointCloud*ParameterValues</code> packer, and pass its graph view as <code>parameters</code>.
Writing new packed values before the next submission changes that encoding without rebuilding the
graph or shaders. Parameter views support nonzero byte offsets. Values must satisfy the packer's
limits; do not write unchecked raw settings. Destroy the compiled graph before destroying the buffer.
Constructor threshold/orientation props remain available for existing callers; a supplied parameter
view takes precedence over those numeric defaults.</p>
<p>Constructors capture declared props and caller-owned <code>output</code> fields, including inherited and
non-enumerable getters. The captured bindings remain fixed after construction; buffer contents
remain per-frame data. This includes voxel-merge output attribute fields and a statistical-filter
<code>standardDeviations</code> value of zero, which retains the global-mean threshold instead of the default
two-deviation threshold.</p>
<h2 id="grid-index-compatibility">Grid-index compatibility</h2>
<p>The local point-cloud index remains necessary with published luma.gl <code>10.0.0-alpha.16</code>:</p>
<ul>
<li>Point-cloud cells use float32 <code>(position - origin) / cellSize</code>; <code>GPUGridIndex</code> normalizes through
inclusive bounds and gridSize, which need not produce the same float32 cell edges.</li>
<li>Point-cloud domains are half-open and exclude the upper edge; the published index includes it.</li>
<li>Point-cloud IDs are ascending within each cell for reproducible sums and tie handling; published
IDs within a cell have unspecified order after atomic scatter.</li>
<li>Raster indexing ignores Z while retaining <code>float32x3</code> positions and supports north/south row
order. The published index requires position and grid dimensions to match and has no raster mode.</li>
</ul>
<p>Published caller-owned <code>cellOffsets</code> and <code>objectIds</code> already provide the needed output views;
output access is not a blocker. Replacing the local helper would require the four semantic
contracts above to match. Existing half-open, ordering and raster-direction specs pin them.</p>
<h2 id="quick-start">Quick start</h2>
<p>Run the <a href="/luma-contributors/docs/api#first-run-point-cloud-statistical-filter">complete statistical-filter example</a>
for a four-row fixture with allocation, submission, readback and cleanup.</p>
<p>Follow the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#point-density-from-device-to-readback">complete GPU walkthrough</a>
for device creation, allocation, imports, submission, typed readback and cleanup. Statistical
filtering consumes neighborhoods rather than raw positions: first run <code>GPUPointCloudNeighborhoods</code>
for your <code>float32x3</code> points, or supply equivalent packed squared distances and counts.</p>
<table>
<thead>
<tr>
<th>Input</th>
<th>Format and rows</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>squaredDistances</code></td>
<td><code>float32</code>, queryCount × capacity</td>
<td>Row-major retained neighbor distances squared, with <code>capacity</code> slots per neighborhood query.</td>
</tr>
<tr>
<td><code>counts</code></td>
<td><code>uint32</code>, queryCount</td>
<td>Radius support per neighborhood query; may exceed <code>capacity</code>. The filter uses <code>min(count, capacity)</code> retained slots.</td>
</tr>
<tr>
<td><code>capacity</code></td>
<td>optional constructor number, 1–64</td>
<td>Slots per query; inferred as <code>squaredDistances.length / counts.length</code> for nonempty exact shapes. Explicit for zero query rows.</td>
</tr>
<tr>
<td><code>neighborhoodStatus</code></td>
<td>optional <code>uint32</code>, queryCount</td>
<td>The producer's status in the same query order; invalid/unsupported support suppresses the whole mask.</td>
</tr>
</tbody>
</table>
<p>Add <code>GPUPointCloudStatisticalFilter</code> with these inputs, <code>standardDeviations: 2</code>, and separate
output buffers passed as <code>output: {meanDistances, validity}</code>:</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Format and rows</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>meanDistances</code></td>
<td><code>float32</code>, queryCount</td>
<td>Mean retained neighbor distance in neighborhood-query order; -1 when no neighbors exist.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td><code>uint32</code>, queryCount</td>
<td>Neighborhood-query-aligned flags: 1 for inliers, 0 for outliers, rows without neighbors, or globally suppressed classifications.</td>
</tr>
<tr>
<td><code>thresholdComplete</code></td>
<td>optional <code>uint32</code>, 1</td>
<td>0 for supplied invalid/unsupported neighborhood evidence, otherwise 1.</td>
</tr>
</tbody>
</table>
<p>For a small filter-only fixture, set <code>capacity: 1</code>, squared distances <code>[1, 1, 100, 0]</code>, and
counts <code>[1, 1, 1, 0]</code>. Mean distances are <code>[1, 1, 10, -1]</code>; the last row is excluded from
the global mean and population standard deviation and has validity 0. With multiplier 2,
the first three rows are inliers, giving validity <code>[1, 1, 1, 0]</code>. Read both outputs using the
walkthrough's lifecycle, then destroy the compiled graph before the imported buffers. Pass the
producer's query-aligned <code>status</code> as <code>neighborhoodStatus</code> to preserve evidence of missing support.
Invalid or unsupported queries are excluded from both global moments. If any supplied status word
reports either condition, <strong>every</strong> output validity becomes zero and optional
<code>output.thresholdComplete: uint32[1]</code> becomes 0: a partial population cannot certify the threshold.
It is 1 otherwise, including empty input. Mean-distance diagnostics remain query aligned.
Without <code>neighborhoodStatus</code>, the filter assumes complete spatial support; it cannot detect omitted
halos. Truncation alone permits intentional nearest-K filtering and does not suppress the mask.
Per-tile thresholds still differ from a global-cloud threshold.</p>
<h2 id="ownership-and-batching">Ownership and batching</h2>
<p>Every contributor takes its caller-owned result views in <code>output</code>, typed as
<code>GPUPointCloud&#x3C;Name>Output</code>. Inputs stay at the top level. For example, neighborhood <code>counts</code>
is <code>output.counts</code> on the producer and becomes the top-level <code>counts</code> input of features:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPointCloudNeighborhoods,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPointCloudFeatures,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPointCloudStatisticalFilter</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPointCloudNeighborhoodsProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: caller-owned, separately allocated views on graph.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Caller certifies a complete point population within these minimum/maximum XYZ bounds.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> supportBounds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUPointCloudNeighborhoodsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'supportBounds'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> indices</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> squaredDistances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> counts</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> neighborhoodStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> normals</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> eigenvalues</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> shapes</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> featureStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> meanDistances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> queryValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> thresholdComplete</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// one word, not one per query</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudNeighborhoods</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, radius: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, capacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, supportBounds,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {indices, squaredDistances, counts, status: neighborhoodStatus}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudFeatures</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, indices, counts, capacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, neighborhoodStatus,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {normals, eigenvalues, shapes, status: featureStatus}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudStatisticalFilter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  squaredDistances, counts, capacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, neighborhoodStatus,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {meanDistances, validity: queryValidity, thresholdComplete}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>The <code>Outputs</code> lists below name fields inside <code>output</code>; formats, lengths and status values are
unchanged. Update an output override as <code>{...props, output: {...props.output, normals}}</code> so the
other result views remain present. Ground filtering still receives <code>minimumSurface</code> and <code>coverage</code>
as inputs, and height sampling still receives <code>terrain</code> and <code>coverage</code> as inputs. Voxel merge
keeps each part's statistics in <code>parts</code>, and writes merged statistics to <code>output</code>, including
<code>output.attribute</code> when requested. Statistical filtering publishes flags at <code>output.validity</code>
(also available through <code>contributor.props.output.validity</code>); the former top-level props and
<code>contributor.validity</code> access have been removed.
Authored catalog and showcase examples use the same nested <code>output</code> contract; the catalog examples
are typechecked against the public point-cloud package entry point, separately from its generated
inventory. Their parameter lists expose the output object instead of repeating writable fields as inputs.
Status views keep their producer's row domain: SMRF's <code>smrfStatus</code> has one word per point, while
voxel merge's separate <code>mergedStatus</code> has one word per voxel, even when both run on the same graph.</p>
<p>Inputs and outputs are non-owning <code>GraphDataView</code>s with support for nonzero byte offsets. Output
buffers must be separate from input buffers. Writable output storage bindings must remain disjoint
after their start offsets are rounded down to 256-byte alignment; disjoint logical views alone are
not sufficient. Use separate buffers or leave sufficient aligned space between output views. The caller owns
allocation, graph compilation, encoding, submission, rendering and optional readback. Destroying
compiled kernels does not destroy imported buffers.</p>
<p>Initial operations accept one resident packed view per attribute, fitting device storage-binding
limits. They never concatenate streaming chunks. Aligned chunked inputs or outputs are accepted by <code>GPUPointCloudHeight</code> (queries and aligned outputs), <code>GPUPointCloudFeatures</code> (query-aligned fields and outputs, including optional <code>neighborhoodStatus</code>; resident <code>positions</code> and runtime <code>parameters</code> stay packed), <code>GPUPointCloudGround</code> (point rows and outputs; the raster stays packed) and <code>GPUPointCloudVoxelMerge</code> (every voxel-aligned field). <code>GPUPointCloudVoxelMerge</code> explicitly merges disjoint owned-row reductions on an identical grid; it never infers overlap or deduplicates halo copies.</p>
<h2 id="laspointcloud"><code>LASPointCloud</code></h2>
<p>{/* lens:LASPointCloud */}</p>
<p>Import <code>LASPointCloud</code> from <code>@luma-contributors/analysis/pointcloud-analysis</code> and use
<code>@loaders.gl/pointclouds</code> <code>~5.0.3</code> for its LAS loader and public types.</p>
<p><code>LASPointCloud</code> prepares one contiguous batch of decoded LAS rows on the host. Decode with
<code>LASColumnLoader</code> and <code>{las: {shape: 'arrow', fp64: true}}</code>, then pass the result to
<code>new LASPointCloud(result, options)</code>. Choose optional LAS dimensions with <code>las.columns</code>.
The adapter reads logical Arrow types across supported Arrow versions. Raw Int32 XYZ requires
positive finite scales and finite offsets, which it applies once in binary64. It consumes
scaled Float64 XYZ directly. Float32 source coordinates are refused because their original
spacing may already be lost. Supply finite coordinates that remain finite after translation
and narrowing. An already materialized packed compatibility mesh with the same position types
and unnormalized attributes can also be supplied. Use Arrow with the installed loader because
its synchronous mesh converter expects batch metadata absent in its Arrow 17 resolution.</p>
<h3 id="laspointcloud-options">LASPointCloud options</h3>
<ul>
<li><code>spatialContext</code> declares planar Cartesian XYZ, a native metric and one finite positive
metres-per-unit factor repeated in <code>axisMetersPerUnit</code>. Set <code>units: 'meters'</code> and
<code>axisMetersPerUnit: [1, 1, 1]</code> for metres. Use <code>units: 'native'</code> for another common linear
unit. Supply the declaration even when the source omits WKT or vertical units.</li>
<li><code>origin</code> optionally sets the binary64 XYZ translation in source units. A relative frame
supplies XY and requires any explicit XY to agree. A projection-center frame keeps zero XY
translation. Without either constraint the adapter uses the explicit XY or the batch bounds
midpoint and publishes it in a relative storage frame. Z independently uses the supplied
value or the elevation bounds midpoint.</li>
<li><code>sourceRowOffset</code> is the first file row for the batch and defaults to zero. The largest
representable source row is 4,294,967,294. Each output view must also fit the device's
storage-binding limits.</li>
<li><code>id</code> optionally names the adapter in validation errors and defaults to <code>las-point-cloud</code>.</li>
</ul>
<p>Source metadata must describe projected or local Cartesian coordinates with an optional
vertical CRS. When the caller and the source supply recognizable horizontal CRS identifiers,
their normalized identifiers must agree. WKT and resolved GeoKeys must also agree when both
identify the CRS. Compound WKT vertical units are checked separately. Legacy GeoKey units
include metres, international feet, US survey feet and a user-defined projected linear unit
with an explicit metre factor. Equal-area projection centers are preserved. Consumers apply
their own metric restrictions.</p>
<h3 id="storage-views-and-composition">Storage views and composition</h3>
<p><code>cloud.data</code> holds packed <code>float32x3</code> positions, <code>uint32</code> source rows and available
classification, intensity and return dimensions as <code>uint32</code>. Absent dimensions are undefined.
GPS time uses <code>uint32x2</code>, with the low and high IEEE 754 binary64 words in that order.
Reinterpret both words together to recover the source time, and use <code>gpsTimeEncoding</code> for the
header's global encoding and optional time offset when carried through. The adapter transports
GPS time without converting it to UTC.</p>
<p>Provide one distinct caller-owned imported <code>STORAGE | COPY_DST</code> buffer and packed view per
available column to <code>cloud.addToGraph(graph, views)</code>. Each view has exactly <code>cloud.pointCount</code>
rows and backing storage for at least one row. The adapter validates all views before writing
live bytes. The caller retains graph and buffer ownership and submits with the imported default
buffers.</p>
<p>Keep <code>cloud.frame.origin</code> and <code>cloud.frame.spatialContext</code> together. Add the origin in
binary64 to reconstruct source coordinates to the precision of the stored local positions.
The frame also retains the common metres-per-unit factor and any source WKT. Use the same
published spatial context and origin across comparable batches. A frame without a supplied ID
or horizontal authority receives an identity scoped to that prepared context.</p>
<p>Pass <code>views.positions</code> and <code>views.classifications</code> to <code>GPUPointCloudSurfaces</code> with a grid in
the same local frame. Surface elevations are relative to <code>cloud.frame.origin[2]</code> and canopy
height is already a difference. <code>GPUPointCloudFeatures</code> takes <code>views.positions</code> and
neighborhoods indexed by local view row. Use <code>views.sourceRows</code> to trace results to file rows.
Pass the recorded origin and spatial context to <code>GPUPointCloudCoordinateViews</code>. Pass its XY
origin to the raster sampling parameter packer for sampling at source-space locations.</p>
<p>The composition fixture uses synthetic LAS 1.2 records. Independent PDAL comparison of XYZ
and the mapped LAS dimensions is pending. Computation lens coverage is pending (RO-IO-03).</p>
<h2 id="contributor-reference">Contributor reference</h2>
<p>Each contributor below implements <code>GPUCommandNodeProducer</code>, takes non-owning
<code>GraphDataView</code>s (one packed view per attribute, except where a class says it accepts aligned chunks), and refuses bad props at construction with a message that starts with the
contributor ID (default <code>gpu-pointcloud-&#x3C;name></code>) and names the prop and its accepted range. Numeric
props use the per-frame parameter views described below where available. Constructor numeric
props remain compatible defaults when no parameter view is supplied; those defaults are compiled
into the shader. Capacities, view shapes, grid geometry and morphology windows are compile-time.
The limits are exported from <code>pointcloud-analysis/operations/pointcloud-limits.ts</code> as
<code>GPU_POINT_CLOUD_MAXIMUM_*</code>. Status bit and code values are exported as
<code>GPU_POINT_CLOUD_&#x3C;NAME>_STATUS_*</code>.</p>
<h3 id="gpupointcloudneighborhoods">GPUPointCloudNeighborhoods</h3>
<ul>
<li>Props: <code>positions</code> (<code>float32x3</code>), <code>radius</code> (inclusive, positive), optional <code>capacity</code>,
optional <code>queryRows</code>, <code>strategy</code> (<code>'serial'</code> default, <code>'cooperative'</code> or <code>'cooperative-wide'</code>),
<code>supportBounds</code> (requires <code>status</code>) and <code>grid</code>. Runtime <code>parameters</code> also require <code>status</code>,
since they can enable <code>supportBounds</code> on any frame. Retain 1 to 64 neighbors with serial or
cooperative (<code>GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY</code>), or up to 256 with cooperative-wide
(<code>GPU_POINT_CLOUD_MAXIMUM_WIDE_NEIGHBOR_CAPACITY</code>). When omitted, the output slot length
determines capacity for nonempty queries. Statistical filtering, features and normal-scale
consumers accept up to 64 slots per query.</li>
</ul>
<p>All three indexed strategies accept positions at both finite float32 endpoints, subject to
membership in the half-open grid. The index checks the lower face in position units before
division. Query rows below that face receive the invalid-query bit. When an opposite-sign
displacement can overflow, integer division determines the cell before conversion to float32.
Ordinary cell calculations keep their float32 rounding.</p>
<ul>
<li>Outputs: <code>indices</code> and <code>squaredDistances</code> (<code>capacity</code> slots per query), <code>counts</code> (full radius
support), optional <code>status</code>.</li>
<li>Status bits: 1 <code>..._NEIGHBORHOODS_STATUS_INVALID_QUERY</code> (query row out of range, not finite or outside
<code>grid</code>; the list is empty), 2 <code>..._TRUNCATED</code> (support above <code>capacity</code>), 4 <code>..._UNSUPPORTED</code>
(the search sphere crosses <code>supportBounds</code>). Truncation and support bits combine for valid
queries. An addressable point outside the grid retains its support diagnostic (bits 1 | 4
when its sphere also crosses the bounds). A nonexistent query has only bit 1 and an empty
list: it has no position whose search sphere could be tested. Higher bits are zero.</li>
<li>Limits: <code>grid</code> axes at most 2^24 cells (<code>GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS</code>, exact float32 cell
coordinates), total cells ≤ 4,294,967,294 (<code>GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS</code>),
offsets within one storage binding. Every 3-D search-grid origin coordinate must remain finite
after float32 conversion. For example, finite JavaScript <code>1e40</code> in <code>targetGrid.origin</code> is rejected
by ICP with <code>gpu-pointcloud-icp targetGrid.origin coordinates must remain finite when converted to float32</code>.
The same requirement applies to neighborhood, normal-scale and change <code>grid.origin</code>. Without <code>grid</code>,
queries × positions at most 2^27 (<code>GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK</code>).</li>
</ul>
<p><code>outputNeighbors</code> returns the original GPU views for indices, counts, squared distances and supplied status, along with the source positions and resolved capacity. Its <code>radius</code> is the fixed radius or the borrowed runtime parameters view, whose first word is the current radius. <code>queryOrder.kind</code> is <code>'identity'</code> when query row i is source row i and <code>'explicit'</code> when <code>queryOrder.queryRows</code> maps queries to source rows. Pass the identity-order result directly to splat consumers that use those source rows. Construction captures the grid and support-bounds descriptors and their coordinate tuples.</p>
<p>{/* parameters: GPUPointCloudNeighborhoods generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudneighborhoods-parameters"><code>GPUPointCloudNeighborhoods</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudNeighborhoods</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudGridParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>gridParameters</code>.</li>
</ul>
</li>
<li>Packer: <code>getGPUPointCloudNeighborhoodsParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_NEIGHBORHOODS_PARAMETER_LENGTH</code> (9) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudGridParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number] | readonly [number, number, number]</code></td>
<td>Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero.</td>
</tr>
<tr>
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>Positive cell width along each grid axis, in local point-cloud coordinate units.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudNeighborhoodsParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>radius</code></td>
<td><code>number</code></td>
<td>Inclusive Euclidean search radius in local point-cloud units, with a finite nonzero float32 square.</td>
</tr>
<tr>
<td><code>supportBounds</code> (optional)</td>
<td><code>{ minimum: readonly [number, number, number]; maximum: readonly [number, number, number]; }</code></td>
<td>Certified complete extent in the local point-cloud frame, with omission disabling the boundary check.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudfeatures"><code>GPUPointCloudFeatures</code></h3>
<ul>
<li>Props: <code>positions</code>, <code>indices</code>, <code>counts</code>, optional <code>capacity</code> (1 to 64), optional <code>viewpoint</code> (finite)
and query-aligned <code>neighborhoodStatus: uint32</code>.</li>
<li>Outputs: <code>normals</code>, <code>eigenvalues</code>, <code>shapes</code> (<code>float32x3</code>), <code>status</code>, optional packed <code>covariance</code>
(6 values per row).</li>
<li>Status bits: 1 <code>..._FEATURES_STATUS_DEGENERATE</code> (fewer than three neighbors, or collinear or
coincident neighbors: normal and shape are zero), 2 <code>..._TRUNCATED</code> (counts above <code>capacity</code>),
4 <code>..._NOT_CONVERGED</code> (eight cyclic Jacobi sweeps, at most 24 pair rotations, were not enough),
8 <code>GPU_POINT_CLOUD_FEATURES_STATUS_INCOMPLETE_SUPPORT</code> (supplied neighborhood status reports
invalid or unsupported queries). Producer truncation maps to feature bit 2; producer support
bit 4 maps to feature bit 8, never feature solve-failure bit 4. Without the input, complete
spatial support is assumed.</li>
<li>Per-frame: optional <code>parameters: float32[4]</code> from <code>getGPUPointCloudFeaturesParameterValues</code>
overrides <code>viewpoint</code>, including enabling/disabling it. The constructor copies a literal viewpoint. Other input contents are per-frame.</li>
<li>Compile-time: capacity, view shapes and optional covariance output. Runtime orientation uses a
second bounded-neighborhood pass so covariance output still fits eight storage bindings.</li>
<li>Limits: capacity 64, per-lane arrays and the shared eigensolve's eight-sweep budget.</li>
</ul>
<p>{/* parameters: GPUPointCloudFeatures generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudfeatures-parameters"><code>GPUPointCloudFeatures</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudFeatures</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudFeaturesParameterValues(settings?)</code>, writes <code>GPU_POINT_CLOUD_FEATURES_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudFeaturesParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>viewpoint</code> (optional)</td>
<td><code>readonly [number, number, number]</code></td>
<td>Orient normals toward this point; omitted chooses nonnegative z, then y, then x.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudnormalorientation"><code>GPUPointCloudNormalOrientation</code></h3>
<h4 id="supplied-neighbor-orientation">Supplied-neighbor orientation</h4>
<p>Run this optional stage after <code>GPUPointCloudFeatures</code> to orient fitted axes consistently along
the selected links. Pass <code>normals</code> as packed <code>float32x3</code> source rows in one Cartesian basis.
Supply <code>neighbors</code> in identity query order using packed <code>uint32</code> <code>indices</code> and <code>counts</code>, a
fixed <code>capacity</code> from 1 to 64, and optional neighborhood <code>status</code>. A row contributes the first
<code>min(counts[row], capacity)</code> entries. One listed direction makes an undirected link. Duplicate
slots and self links in the neighbor lists are harmless. Pass <code>featureStatus</code> to use the fit's
per-row diagnostics.</p>
<p>For the augmented graph in <a href="https://hhoppe.com/recon.pdf#page=3">Hoppe et al. (1992), section 3.3</a>,
pass <code>euclideanTreeEdges</code>, a packed <code>uint32x2</code> view with <code>max(0, pointCount - 1)</code> source-row
pairs. The caller computes the Euclidean minimum spanning tree of tangent-plane centers and
is responsible for its geometry and connectivity. The stage uses the supplied adjacency as-is
and performs no spatial search. Omitting the backbone leaves disconnected neighbor components
independent.</p>
<p>The forest orders links by angular cost <code>1 - |dot(unitNormalA, unitNormalB)|</code>. Equal float32
affinities favor lower fixed-stride slots, followed by Euclidean edges in input order. Tiny
scaled lanes can underflow when ranking links. The exact sign of the original float32 dot
product determines relative flips along selected edges. A zero dot product leaves the two
relative flip bits equal. Each tree preserves the input sign of its smallest source row. That
anchor also determines the absolute sign of an isolated usable row.</p>
<p>Bind distinct caller-owned views. <code>output.normals</code> retains the original magnitudes,
<code>output.validity</code> is one for every usable row, and <code>output.componentRows</code> gives the current
tree's smallest source row. Nonfinite, zero or subnormal-only normals and rows marked as invalid
queries, degenerate fits or failed eigensolves produce zero normals, zero validity and root
<code>0xffffffff</code>. Truncated lists and incomplete-support rows still contribute their usable edges.</p>
<table>
<thead>
<tr>
<th><code>output.status</code> view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>complete</code></td>
<td>The usable supplied graph converged and reported neither truncation nor incomplete input. The empty forest is complete.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>No usable edge connects two different current components.</td>
</tr>
<tr>
<td><code>iterationCount</code></td>
<td>Merge rounds that joined at least two components.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>A cross-component edge remains. Outputs describe the current forest.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>A count exceeded capacity or supplied status reported truncation.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>Nonfinite input, out-of-range live edge endpoints, Euclidean self edges, an invalid query, incomplete support or a failed eigensolve was reported.</td>
</tr>
</tbody>
</table>
<p>Each status view is one <code>uint32</code> row. <code>maximumIterations</code> accepts 0 to 30 and defaults to
<code>ceil(log2(max(1, pointCount)))</code>. A zero budget preserves the input signs of usable rows. All
views are packed. The point count is bounded by 1,073,741,823, and the sum of allocated neighbor
slots and Euclidean edges by 2,147,483,647 before device storage-binding limits. Scratch is
linear in points plus slots. View shapes, capacity, optional inputs and the iteration budget are
fixed at construction. Buffer contents may change on replay.</p>
<p>Add the stage to the graph with <code>graph.add(new GPUPointCloudNormalOrientation(props))</code>.</p>
<h4 id="automatic-3d-euclidean-orientation">Automatic 3D Euclidean orientation</h4>
<p>Use <code>GPUPointCloudAutomaticNormalOrientationProps</code> with packed <code>float32x3</code> <code>positions</code> and
<code>normals</code> in the same source-row order. Supply local Cartesian tangent-plane centers with the
same linear unit on all three axes and finite coordinates of magnitude at most <code>2^61</code>. If
supplied, <code>spatialContext</code> uses planar coordinates and the native metric for this local frame.
Set any row of the optional packed <code>uint32</code> <code>mask</code> to zero to exclude that row and ignore its
position, normal and feature flags. Choose either <code>positions</code> or <code>neighbors</code> at construction.
<code>euclideanTreeEdges</code> is available with <code>neighbors</code>.</p>
<h5 id="exhaustive-candidate-search">Exhaustive candidate search</h5>
<p>Omit <code>candidateCapacity</code> to use the exhaustive search.</p>
<p>The exhaustive route tests all pairs of usable rows against the inclusive radius. To set the
radius, initialize a caller-owned <code>GPUParameterBuffer</code> with
<code>getGPUPointCloudNormalOrientationParameterValues({radius})</code> and pass its graph view as
<code>parameters</code>. The radius is expressed in position units and accepts zero, finite values from
<code>2^-62</code> through <code>2^63</code>, or <code>+Infinity</code> (the default). Zero admits coincident centers. Update
the buffer contents before replaying the graph.</p>
<p>Radius admission compares exact squared XYZ distances on the uploaded float32 values. The
forest orders eligible edges by the nearest-even float32 rounding of those squared distances,
then by the smaller and larger endpoint rows in ascending order. Distinct exact distances can
share a rounded key. Relative signs use the exact dot product sign of the input normals.
Each tree, including each isolated usable row, keeps its smallest source row's input sign.</p>
<p>Use the same caller-owned output views and merge budget. Masked rows and rows with unusable
positions or normals write zero normals, zero validity and component row <code>0xffffffff</code>. An
unusable unmasked position sets <code>inputIncomplete</code>. An invalid raw radius also sets
<code>inputIncomplete</code> and leaves usable rows in singleton trees. <code>candidateOverflow</code> reports
truncation flagged by unmasked <code>featureStatus</code> rows. <code>converged</code> means no eligible edge
crosses the current forest. <code>complete</code> also requires that the graph reported neither
truncation nor incomplete input.</p>
<p><code>GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_AUTOMATIC_POINT_COUNT</code> caps exhaustive orientation
at 1,024 rows and 4 MiB of edge scratch. Device storage binding limits apply.</p>
<h5 id="indexed-candidate-search">Indexed candidate search</h5>
<p>Set <code>candidateCapacity</code> with <code>positions</code> to use the sorted radius index. It is a compile-time
integer from 1 through <code>GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_CANDIDATE_CAPACITY</code> (1,024).
The supplied-neighbor mode forbids this prop. The indexed route supports up to
<code>GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_POINT_COUNT</code> (32,768) input rows. It allocates
<code>pointCount * min(candidateCapacity, max(1, pointCount - 1))</code> edge words, capped by
<code>GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_SLOT_COUNT</code> (16,777,216 words, 64 MiB).
Device storage binding limits also apply.</p>
<p>On each submission, the index uses <code>GPUReduction</code> to find usable coordinate extrema and
compares the exact squared spans of the stored float32 values. The largest span selects the
axis, with ties favoring X, then Y, then Z. <code>GPUSort</code> orders usable rows by their coordinate on
that axis. The integer keys preserve subnormal coordinates and order both zero signs as the
same coordinate. Each pair belongs to its earlier sorted row. Rows whose exact squared axis
separation exceeds the squared radius can be skipped. Radius zero preserves coincident centers,
and <code>+Infinity</code> makes every later usable row a candidate. Masked and unusable rows consume no
candidate slots.</p>
<p>Within the retained window, the stage uses the same exact inclusive XYZ test, nearest-even
float32 squared-distance order and original endpoint-row tie breaks as exhaustive search. For
complete inputs within the exhaustive row limit and with enough merge rounds, both routes
produce the same component anchor rows and oriented normal words.</p>
<p>If a sorted axis window exceeds the effective capacity, the stage publishes the forest built
from retained candidates, sets <code>candidateOverflow</code>, and clears <code>complete</code> and <code>converged</code>.
This is a conservative loss flag. A discarded row can be within the axis window and outside the
3D sphere. <code>iterationLimitReached</code> separately reports a known cross-component edge among the
examined candidates after the merge budget. The existing feature and input-loss flags also
apply. Input buffers, including positions, normals, mask, feature status and radius, are read
again on replay. Unlimited enumeration and multidimensional pruning remain open.</p>
<p>{/* lens:GPUPointCloudNormalOrientation */}</p>
<p>{/* parameters: GPUPointCloudNormalOrientation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudnormalorientation-parameters"><code>GPUPointCloudNormalOrientation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudNormalOrientation</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudNormalOrientationParameterValues(settings?)</code>, writes <code>GPU_POINT_CLOUD_NORMAL_ORIENTATION_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudNormalOrientationParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>radius</code> (optional)</td>
<td><code>number</code></td>
<td>Automatic-forest edge cutoff. Accepts zero, [2^-62, 2^63], or +Infinity (the default).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudplanesegmentation"><code>GPUPointCloudPlaneSegmentation</code></h3>
<p>Add <code>new GPUPointCloudPlaneSegmentation({positions, output, distanceThreshold})</code> to a command
graph. Supply packed <code>float32x3</code> positions in local Cartesian XYZ, with a planar/native spatial
context and the same linear unit on all three axes. A <code>mask</code> of one <code>uint32</code> word per row excludes
zero-valued rows. Nonfinite positions or positions with a component magnitude above <code>2^120</code> are
excluded.</p>
<p>Optional packed <code>float32x3</code> normals use source-row order and an inclusive unoriented angular
cutoff. The test ignores magnitude and sign. At zero degrees it checks exact proportionality
against the float32 triangle area direction before normalization. A normal must be finite with
maximum component magnitude in <code>[2^-60, 2^120]</code>. Pass <code>GPUPointCloudFeatures</code> normals and
<code>normalStatus: features.status</code> in identity query order to exclude any row with a nonzero feature
status. An explicitly supplied <code>maximumNormalAngleDegrees</code> and a <code>normalStatus</code> both require normals.</p>
<p>Each proposal draws three distinct source indices using Philox key <code>(seed, pointCount)</code> and
counter <code>(proposal, 1, 0, purpose)</code>. A proposal is skipped if a sampled row is excluded or the
triangle is degenerate. Degeneracy means the largest absolute component across the three edges
is below <code>2^-60</code>, or the doubled area is at most <code>10^-6</code> times the square of that component.
The graph scores the infinite plane over the whole cloud, including points in widely separated
cells. Results rank by greatest support, then lowest sum of squared inlier residuals, then
earliest proposal. Compaction reuses the same packed membership decisions.</p>
<p><code>output.coefficients</code> is one <code>float32x4</code> row <code>[nx, ny, nz, offset]</code> for <code>dot(normal, XYZ) + offset = 0</code>.
The largest-magnitude normal component is positive, with X, Y, Z breaking axis ties. The selected
triangle supplies these coefficients and the sampled <code>float32x3</code> <code>output.anchor</code>. Use
<code>abs(dot(normal, XYZ - anchor))</code> for cutoff decisions and residual checks, since the separate
offset can lose precision far from the origin. <code>output.rootMeanSquareError</code> is one <code>float32</code> value
over the full support. Recenter large working coordinates when using a small distance cutoff.</p>
<p>Read <code>output.validity</code> before consuming the plane. Invalid fits publish zero support and NaN
coefficients, anchor and RMS. All eight fields in <code>output.status</code> are required one-row <code>uint32</code>
views.</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Number of written entries in <code>output.sourceRows</code>. The live prefix contains ascending <code>uint32</code> input row indices. Tail entries are unspecified.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Full winning support, including inliers outside the output capacity.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One when the capacity drops inliers. A valid plane can still be used.</td>
</tr>
<tr>
<td><code>iterationCount</code>, <code>iterationLimitReached</code>, <code>approximation</code>, <code>converged</code></td>
<td>With at least three rows and usable parameters, the graph attempts the full proposal budget. The iteration-limit and approximation flags are one and convergence is zero. Short clouds and invalid parameters report zero attempts.</td>
</tr>
<tr>
<td><code>code</code></td>
<td><code>GPU_POINT_CLOUD_PLANE_SEGMENTATION_STATUS</code>: 0 valid, 1 degenerate, 2 usable sampled proposal with insufficient support, 3 invalid runtime parameter words on a cloud with at least three rows.</td>
</tr>
</tbody>
</table>
<p>The input and output-row capacity each range from 0 to 131,072. The proposal budget ranges from 1
to 256 and defaults to 128. The largest shape tests up to 33,554,432 proposal-row pairs. The
largest score and packed membership bindings can each reach 4 MiB, subject to device binding
limits. The bounded search can miss the dominant plane, particularly if many rows are excluded.
Float32 membership and near ties can vary by backend. A residual below <code>2^-63</code> times the cutoff
can make no contribution to the ranking on a device that flushes subnormal squares. Choose a
cutoff on the scale of the residuals.</p>
<p>The view shapes, optional ports, spatial context and proposal budget are fixed at construction.
An optional <code>parameters</code> view overrides the literal seed and thresholds on each submission. Use
the packer below for the three <code>uint32</code> words: seed, float32 distance bits and float32 squared
angular sine bits.</p>
<h4 id="gpupointcloudplanesegmentationoperation"><code>GPUPointCloudPlaneSegmentationOperation</code></h4>
<p>Use the named GPU graph form to connect positions, optional mask, normals, normal status and
parameters by graph-value name. Provide the names of all outputs and status fields. Set
<code>sourceRowCapacity</code> to the required allocation length. At zero capacity the stage still publishes
support and overflow, and the zero-length source-row view is never bound. The plane outputs can
feed <code>GPUPointCloudRuleClassification</code>. Co-bound writable views require disjoint aligned storage
ranges. Status words written in different dispatches can share a buffer at disjoint logical
offsets.</p>
<p>{/* lens:GPUPointCloudPlaneSegmentation */}</p>
<p>{/* parameters: GPUPointCloudPlaneSegmentation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudplanesegmentation-parameters"><code>GPUPointCloudPlaneSegmentation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudPlaneSegmentation</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudPlaneSegmentationParameterValues(settings?)</code>, writes <code>GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH</code> (3) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudPlaneSegmentationParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Unsigned 32-bit Philox seed. Defaults to zero.</td>
</tr>
<tr>
<td><code>distanceThreshold</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive orthogonal distance in XYZ units, in [2^-60, 2^24]. Defaults to 0.1.</td>
</tr>
<tr>
<td><code>maximumNormalAngleDegrees</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive unoriented normal angle in degrees, in [0, 90]. Defaults to 30.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudstatisticalfilter"><code>GPUPointCloudStatisticalFilter</code></h3>
<ul>
<li>Props include <code>squaredDistances</code>, <code>counts</code>, optional <code>capacity</code> (1 to 64), optional
query-aligned <code>neighborhoodStatus: uint32</code> and the optional shared <code>partitionedThreshold</code>.
Use the multiplier <code>standardDeviations</code> (default 2) for the resident route.</li>
<li>Outputs include query-aligned <code>meanDistances</code> (<code>-1</code> without support) and <code>validity</code>
(<code>1</code> for an inlier, <code>0</code> otherwise). Optional <code>thresholdComplete: uint32[1]</code> is <code>0</code> for
invalid or unsupported neighborhood status or an unusable shared threshold. Such loss
suppresses the entire validity mask. Truncation preserves nearest-K semantics, and omitted
neighborhood evidence assumes complete local support.</li>
<li>For per-frame updates, write <code>parameters: float32[1]</code> from
<code>getGPUPointCloudStatisticalFilterParameterValues</code> on the resident route to override
<code>standardDeviations</code>. The static and packed multipliers must be nonnegative and finite in
float32. The partitioned route uses the shared threshold and certificate words on each replay.</li>
<li>At construction, fix the capacity, view shapes and choice of route. An empty query set needs
an explicit capacity. A query without neighbors is an outlier.</li>
<li>The resident threshold uses published reductions for the supported reference minimum, count,
centered mean and variance sums. Supplied status adds a support-loss maximum reduction on
either route. A single-row kernel builds the resident threshold.</li>
</ul>
<h4 id="partitioned-statistical-outlier-filtering">Partitioned statistical outlier filtering</h4>
<p>Give each partition disjoint owned query rows and enough neighbors for its required support.
Halo points can supply neighbors. Summarize only the owned queries, using the same distance
units and neighborhood policy across partitions. Call
<code>summarizePointCloudStatisticalFilterPartition(meanDistances, neighborhoodStatus?)</code> with
CPU-resident <code>Float32Array</code> row means and optional matching <code>Uint32Array</code> status. Count finite,
nonnegative means. Invalid or unsupported status excludes that row and clears the certificate.
Truncated nearest-K support participates. Omitting status treats local support as complete.</p>
<p>An equivalent caller-produced summary has <code>validCount</code>, <code>mean</code>, <code>sumSquaredDeviations</code> (M2)
and <code>status.complete</code>. An empty summary uses zero mean and M2. A singleton uses zero M2.
The total valid count is limited to <code>Number.MAX_SAFE_INTEGER</code>, and the GPU keeps the same
1–64 retained slots per query and device storage-binding limits as the resident route.</p>
<p><code>mergePointCloudStatisticalFilterPartitions(partitions, standardDeviations = 2)</code> merges those
summaries in caller order. For counts <code>countA</code> and <code>countB</code>, let <code>count = countA + countB</code> and
<code>difference = meanB - meanA</code>. The pooled mean is <code>meanA + difference * countB / count</code>. The
pooled M2 is <code>M2A + M2B + difference² * countA * countB / count</code>. The population standard
deviation is <code>sqrt(M2 / count)</code>. These identities are exact in real arithmetic. The host uses
float64 for the moments, so regrouping or reordering can change rounding. The multiplier is
encoded as float32. The host computes the cutoff once, clamps it to the largest finite
float32, and rounds it to nearest float32 with ties to even. Rows at the cutoff are inliers.
Boundary classifications can differ from the resident float32 reduction.</p>
<p>Broadcast the same one-row <code>float32</code> threshold and <code>uint32</code> certificate to each partition before
submission. Use a distinct <code>id</code> for each partition filter on a graph. Omit <code>parameters</code> and
<code>standardDeviations</code> from the GPU props when using <code>partitionedThreshold</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Buffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPointCloudStatisticalFilter,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  mergePointCloudStatisticalFilterPartitions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  summarizePointCloudStatisticalFilterPartition,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPointCloudStatisticalFilterPartitionedThreshold,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPointCloudStatisticalFilterProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> partitionedThreshold</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudStatisticalFilterPartitionedThreshold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// The shared scalar views in this example start at byte zero of these buffers.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> thresholdBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">certificateBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Buffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ownedPartitions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Pick</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPUPointCloudStatisticalFilterProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">  'squaredDistances'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'counts'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'capacity'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'neighborhoodStatus'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>[];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ownedRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> readonly</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">meanDistances</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">neighborhoodStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">?:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}[];</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> summaries</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ownedRows.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(({</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">meanDistances</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">neighborhoodStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=></span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  summarizePointCloudStatisticalFilterPartition</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(meanDistances, neighborhoodStatus)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> merged</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> mergePointCloudStatisticalFilterPartitions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(summaries, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">thresholdBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Float32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(merged.threshold));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">certificateBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(merged.status.complete));</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">index</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">partition</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> ownedPartitions.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">entries</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">()) {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudStatisticalFilter</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">partition,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">\`statistical-filter-partition-\${</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">index</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">}\`</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    partitionedThreshold</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>If the row means come from this same graph, first submit with a cutoff of <code>-1</code> and certificate
<code>0</code>, read back the means and matching neighborhood status, and then write both merged words
and replay. The views stay fixed and both scalar contents can change between frames. Merge and
certify the same neighborhood inputs that the GPU will classify.</p>
<p>A complete empty population returns <code>threshold = -1</code> and <code>status.complete = 1</code>. An incomplete
population returns <code>threshold = -1</code> and <code>status.complete = 0</code> and suppresses every partition's
mask. The returned mean and standard deviation are <code>NaN</code> in either case. A malformed cutoff
word or local support loss also suppresses the affected partition's mask, even with an uploaded
certificate of <code>1</code>. Row means are still written. Optional <code>output.thresholdComplete</code> reports
the combined certificate, cutoff validity and local support. The partitioned route skips the
resident moment reductions.</p>
<p>{/* parameters: GPUPointCloudStatisticalFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudstatisticalfilter-parameters"><code>GPUPointCloudStatisticalFilter</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudStatisticalFilter</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudStatisticalFilterParameterValues(settings?)</code>, writes <code>GPU_POINT_CLOUD_STATISTICAL_FILTER_PARAMETER_LENGTH</code> (1) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudStatisticalFilterParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>standardDeviations</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative multiplier of the population standard deviation; default 2.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudsurfaces">GPUPointCloudSurfaces</h3>
<p>Surfaces and Height copy the grid dimensions, row direction, cell size and origin at construction.
Later edits to the caller's grid cannot put the two contributors in different frames. Update the
captured <code>gridParameters</code> buffer for supported runtime origin/cell-size changes, or construct new
contributors to change the static grid.
Each call to <code>getGPUPointCloudGridParameterValues</code> reads the origin coordinates and cell size
once and packs the same values it validates.</p>
<ul>
<li>Props: <code>positions</code>, <code>classifications</code>, <code>grid</code> (<code>PointCloudRasterGrid</code>), <code>groundClass</code> (default 2).</li>
<li>Outputs: <code>terrain</code>, <code>surface</code>, <code>canopy</code>, <code>coverage</code> (one per cell).</li>
<li>Coverage masks are 1 (<code>GPU_POINT_CLOUD_COVERAGE_ANY_POINT</code>), 2
(<code>GPU_POINT_CLOUD_COVERAGE_GROUND</code>) and 4 (<code>GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW</code>).
A canopy difference that overflows float32 writes zero and leaves terrain and surface valid.</li>
<li>Limits: <code>width × height ≤ 4,294,967,294</code> (<code>GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS</code>),
each axis at most 2^24 cells; grid-index scratch must fit device storage bindings.</li>
<li>Row order defaults to <code>'south'</code>, starting at the maximum Y and matching the raster and
terrain families. Set <code>grid.rowDirection: 'north'</code> to start at the minimum Y. Use the
same row direction and membership in every stage sharing the grid.</li>
<li>Membership defaults to the half-open bounds of the rounded float32 quotient. Set
<code>grid.cellMembership: 'exact'</code> to compare against the half-open world-space faces of
the stored float32 grid. A point on an interior Y face belongs to the cell north of
that face in exact mode, regardless of row order.</li>
</ul>
<p>{/* parameters: GPUPointCloudSurfaces generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudsurfaces-parameters"><code>GPUPointCloudSurfaces</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudSurfaces</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudGridParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>gridParameters</code>.</li>
</ul>
</li>
<li>Packer: <code>getGPUPointCloudSurfacesParameterValues(settings?)</code>, writes <code>GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudGridParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number] | readonly [number, number, number]</code></td>
<td>Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero.</td>
</tr>
<tr>
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>Positive cell width along each grid axis, in local point-cloud coordinate units.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudSurfacesParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>groundClass</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudcoveragevalidity-coverage-to-a-terrain-band"><code>GPUPointCloudCoverageValidity</code>: coverage to a terrain band</h3>
<p>A cell containing only non-ground points has coverage bit 1 and can support the surface. A terrain
cell requires ground coverage bit 2. For a fixed grid, configure <code>GPUPointCloudSurfaces.elevationRaster</code>
with three caller-owned validity outputs. Adding the surfaces contributor schedules the conversion.
Its <code>outputElevation</code> getter supplies the <code>grid</code>, <code>band</code>, optional <code>verticalDatum</code> and original
<code>status.coverage</code> view. If the origin or cell size changes, rebuild the producer and its raster
consumers. Use a fixed grid when supplying <code>elevationRaster</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPointCloudSurfaces} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Example points [105,205,7], [105,215,0], [115,210,5], classes [1,2,2].</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> classifications</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Each cell view below has four rows in a separate caller-owned buffer.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> terrain</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> surface</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> canopy</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coverage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> surfaceValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> terrainValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> canopyValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">200</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  rowDirection: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'south'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> surfaces</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudSurfaces</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, classifications, grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  elevationRaster: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    coverageValidity: {output: {surfaceValidity, terrainValidity, canopyValidity}}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  },</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {terrain, surface, canopy, coverage}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(surfaces);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> elevation</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> surfaces.outputElevation;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">elevation) </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">throw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'Ground elevation raster is required'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">grid</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">rasterGrid</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">band</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">terrainBand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> elevation;</span></span></code></pre>
<p><code>GPUPointCloudCoverageValidity</code> takes <code>coverage: uint32[cellCount]</code> and writes all rows of three
<code>uint32[cellCount]</code> outputs. Surface validity tests mask <code>1</code> (<code>GPU_POINT_CLOUD_COVERAGE_ANY_POINT</code>),
and terrain validity tests mask <code>2</code> (<code>GPU_POINT_CLOUD_COVERAGE_GROUND</code>). Canopy validity requires
mask <code>2</code> with overflow mask <code>4</code> clear. Each output is 0 or 1. Coverage <code>7</code> yields surface, terrain
and canopy validity <code>[1, 1, 0]</code>.
For the fixture above, southward coverage is <code>[3,3,1,0]</code>, terrain is <code>[0,5,0,0]</code>, surface validity
is <code>[1,1,1,0]</code> and terrain/canopy validity is <code>[1,1,0,0]</code>. The northwest ground elevation of zero
is valid; the southwest non-ground-only cell's terrain placeholder of zero is invalid. Never
infer validity from elevation, or use nonzero coverage as terrain validity.</p>
<p>The grid origin is its lower-left corner in the input Cartesian coordinate units. For southward
rows, raster row zero starts at <code>[originX, originY + height * cellSize]</code>, with negative Y step;
for northward rows it starts at <code>[originX, originY]</code>, with positive Y step. The helper uses the
producer's <strong>float32-rounded</strong> static origin and cell size before constructing that affine;
fractional large coordinates can move a column relative to the unrounded JavaScript values.
The snippet therefore yields affine <code>[10,0,100,0,-10,220]</code> and shared footprint
<code>[100,120] × [200,220]</code>. Cell-area alignment does not equate edge assignment: the point at
Y=210 belongs to the northern cell in either point-cloud row order, whereas southward raster
snapping assigns an interior Y edge to the southern cell.</p>
<p>For runtime origin/cell-size changes, omit <code>elevationRaster</code> and supply <code>gridParameters</code> packed with
<code>getGPUPointCloudGridParameterValues(settings)</code> to Surfaces and other point-cloud consumers
sharing that frame. Width, height and row direction stay fixed. Build raster metadata from the
same effective settings (<code>getRasterMetadataFromPointCloudGrid({...grid, ...settings})</code> for XY
<code>settings.origin</code> and <code>settings.cellSize</code>). The helper describes host settings; it does not read
or track a parameter buffer. Recreate the band and any consumers that capture static raster
metadata when that frame changes. Coverage conversion itself needs no grid parameters because
it preserves cell order.</p>
<h3 id="gpupointcloudsurfacesoperation"><code>GPUPointCloudSurfacesOperation</code></h3>
<p>Use the named operation in a <code>GPUGraph</code> to connect uploaded point columns to terrain and
canopy consumers. Supply a single packed <code>float32x3</code> position column in local Cartesian XYZ
and a single packed <code>uint32</code> classification column of equal length. Both may be empty. The
grid uses the point coordinates' units and its origin is the minimum XY corner. Rows run
south by default, and the default membership uses the rounded float32 quotient. With
<code>grid.cellMembership: 'exact'</code>, membership compares against the half-open world-space faces
of the stored float32 grid. Share both settings with point-cloud stages that use the grid.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPointCloudSurfacesOperation} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUGraph} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// cloudXYZ and cloudClasses are named graph inputs.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudSurfacesOperation</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cloudXYZ'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  classifications: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'cloudClasses'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid: {width: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, height: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, origin: [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">], cellSize: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    terrain: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'terrain'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    surface: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'surface'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    canopy: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'canopy'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    coverage: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'coverage'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    validity: {terrain: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'terrainValidity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, surface: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'surfaceValidity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, canopy: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'canopyValidity'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Each output has <code>grid.width * grid.height</code> rows. Terrain is the minimum classified ground
elevation, surface the maximum finite elevation, and canopy their difference where ground
exists. The operation sorts points by cell and reduces extrema in parallel. It performs
no interpolation, datum conversion or readback. Unsupported numeric results are zero.
Coverage uses mask 1 for any finite point, mask 2 for ground and mask 4 for canopy overflow.
Overflow writes zero canopy and keeps surface and terrain valid. Optional <code>output.validity</code>
writes three <code>uint32</code> masks with values 0 or 1. Pair a raster with its validity and metadata
when passing it to a consumer.</p>
<p>The grid accepts up to 16,777,216 cells per axis and 4,294,967,294 total, subject to device
storage and dispatch limits. The default ground class is 2. A named one-row <code>uint32</code>
<code>parameters</code> vector can supply it at execution. A named four-row <code>float32</code> <code>gridParameters</code>
vector can supply origin and cell size at execution, with dimensions and row direction
fixed. Nonfinite XY origins and nonpositive or nonfinite cell sizes clear the raster
values and coverage. Use coverage with runtime grid parameters and build downstream
metadata from the effective grid. The optional validity destinations require a fixed grid.</p>
<p>For GPU-only execution, <code>outputTargets</code> can bind caller-owned packed <code>GPUVector</code>s. Each
target requires a distinct backing buffer, separate from every other target and input.
Mixed runs allocate result vectors through the executor. Reserve the
<code>&#x3C;operation-id>-internal-</code> prefix for scratch IDs and destroy the compiled program before
disposing of the operation.</p>
<p>Computation lens coverage is pending in the point-cloud journey (RO-FORM-02).</p>
<p>{/* lens:GPUPointCloudSurfacesOperation */}</p>
<p>{/* parameters: GPUPointCloudSurfacesOperation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudsurfacesoperation-parameters"><code>GPUPointCloudSurfacesOperation</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudSurfacesOperation</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudGridParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>gridParameters</code>.</li>
</ul>
</li>
<li>Packer: <code>getGPUPointCloudSurfacesParameterValues(settings?)</code>, writes <code>GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH</code> (1) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudGridParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number] | readonly [number, number, number]</code></td>
<td>Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero.</td>
</tr>
<tr>
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>Positive cell width along each grid axis, in local point-cloud coordinate units.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudSurfacesParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>groundClass</code> (optional)</td>
<td><code>number</code></td>
<td>-</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudheight">GPUPointCloudHeight</h3>
<p>Height queries and aligned outputs accept chunked GraphVectorView input. Height sampling settings
are runtime inputs; grid axes and float32 support bounds are validated at construction.</p>
<ul>
<li>Props: <code>positions</code>, <code>grid</code>, <code>terrain</code>, <code>coverage</code>, <code>coverageBit</code>, <code>interpolation</code> (<code>bilinear</code> or
<code>idw</code> with <code>radius</code>, <code>power</code>, <code>minimumSupport</code>).</li>
<li>Outputs: <code>heights</code>, <code>status</code>.</li>
<li>Status codes (values, not bits): 0 <code>GPU_POINT_CLOUD_HEIGHT_STATUS_VALID</code>, 1 <code>..._INVALID_POINT</code>,
2 <code>..._UNSUPPORTED_TERRAIN</code>, 3 <code>..._NONFINITE</code>, 4 <code>..._PRECISION_LIMIT</code>.</li>
<li>Limits: IDW radius at most 64 cells (<code>GPU_POINT_CLOUD_MAXIMUM_IDW_REACH_CELLS</code>, each point visits that many cells squared),
power in (0, 8] (<code>GPU_POINT_CLOUD_MAXIMUM_IDW_POWER</code>, higher powers underflow the normalized weights).</li>
</ul>
<p>{/* parameters: GPUPointCloudHeight generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudheight-parameters"><code>GPUPointCloudHeight</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudHeight</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudGridParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>gridParameters</code>.</li>
</ul>
</li>
<li>Packer: <code>getGPUPointCloudHeightParameterValues(settings, grid)</code>, writes <code>GPU_POINT_CLOUD_HEIGHT_PARAMETER_LENGTH</code> (5) <code>uint32</code> values.
<ul>
<li><code>grid</code> (<code>PointCloudRasterGrid</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudGridParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number] | readonly [number, number, number]</code></td>
<td>Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero.</td>
</tr>
<tr>
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>Positive cell width along each grid axis, in local point-cloud coordinate units.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudHeightParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>coverageBit</code> (optional)</td>
<td><code>number</code></td>
<td>Mask of accepted terrain coverage bits, defaulting to all 32 bits.</td>
</tr>
<tr>
<td><code>interpolation</code> (optional)</td>
<td><code>{ method: 'bilinear'; } | { method: 'idw'; radius: number; power?: number; minimumSupport?: number; }</code></td>
<td>Supplies numeric settings for inverse-distance weighting, with radius in grid coordinate units and the method fixed at construction.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudgroundheight">GPUPointCloudGroundHeight</h3>
<p>Import <code>GPUPointCloudGroundHeight</code> from <code>@luma-contributors/analysis/pointcloud-analysis</code> and
add it with <code>graph.add(new GPUPointCloudGroundHeight(props))</code>. Pass packed query XYZ in
<code>positions</code> and scattered ground XYZ in <code>groundPositions</code>, both in the same native planar XY
frame. An optional <code>mask</code> admits nonzero ground rows. Nonfinite ground rows are excluded.
Allocate <code>output.heights</code>, <code>output.validity</code> and <code>output.pointStatus</code> with one packed row per
query. Each submission overwrites all three views.</p>
<ul>
<li><code>method: 'nearest'</code> uses the ground row with the smallest XY distance and chooses the earliest
eligible row on a tie. It accepts up to <code>GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_NEAREST_SITE_COUNT</code>
(1,048,576) ground rows.</li>
<li><code>method: 'delaunay'</code> uses barycentric interpolation on the closed Delaunay hull and keeps the
earliest eligible row at duplicate XY sites. Empty or collinear input and queries outside the
hull have no support. The tessellator's coordinate exponent-span and convergence limits apply.
This route accepts up to <code>GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_DELAUNAY_SITE_COUNT</code> (2,048) rows.</li>
<li>Both methods use a bounds hierarchy. <code>maximumNodeVisits</code> defaults to the smaller of the tree
size and <code>GPU_POINT_CLOUD_GROUND_HEIGHT_DEFAULT_MAXIMUM_NODE_VISITS</code> (4,096). An explicit budget
can be as large as the full tree's node count, or one for an empty tree.</li>
</ul>
<p>When the query and ground datums differ, supply <code>geoid</code> with a buffer-backed <code>float32</code> band of
undulations, its <code>grid</code> and the packed <code>parameters</code> view. Use <code>ellipsoidal-to-orthometric</code> to
subtract the sampled undulation from query Z and <code>orthometric-to-ellipsoidal</code> to add it. The
ground elevations must use the resulting datum. Both heights and the undulations use the same
vertical unit.</p>
<p>Pass <code>geoid.positions</code> for sampling in another horizontal frame. The view has one XY row per
query, expressed in the grid's CRS and relative to the <code>localOrigin</code> passed to the packer, if any.
A known CRS conflict is refused when sampling directly at query XY. The raster affine defines
sample centers and row direction. Bilinear interpolation is confined to the closed rectangle of
sample centers. Every positive-weight tap must be finite and valid. The sampler compares raw
values to the packed nodata sentinel before applying scale and offset. The grid allows 8,388,608
sample centers per axis and at most 2,147,483,647 cells, subject to device binding limits.</p>
<p>A usable row has <code>output.validity</code> equal to 1 and a signed height. Invalid rows have zero height
and validity. <code>output.pointStatus</code> contains one value from <code>GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS</code>
per query.</p>
<table>
<thead>
<tr>
<th>Code</th>
<th>Name</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td>0</td>
<td><code>valid</code></td>
<td>Valid signed height</td>
</tr>
<tr>
<td>1</td>
<td><code>invalidPoint</code></td>
<td>Nonfinite query XYZ</td>
</tr>
<tr>
<td>2</td>
<td><code>unsupportedTerrain</code></td>
<td>No eligible nearest site or containing triangle</td>
</tr>
<tr>
<td>3</td>
<td><code>nonfinite</code></td>
<td>Barycentric calculation or height outside the supported float32 range</td>
</tr>
<tr>
<td>4</td>
<td><code>unsupportedGeoid</code></td>
<td>Outside the sample-center domain or missing a required tap</td>
</tr>
<tr>
<td>5</td>
<td><code>inputIncomplete</code></td>
<td>Tessellation failed certification or overflowed</td>
</tr>
<tr>
<td>6</td>
<td><code>searchLimitReached</code></td>
<td>Visit budget ended before the result was resolved</td>
</tr>
<tr>
<td>7</td>
<td><code>arithmeticLimitReached</code></td>
<td>An intermediate exceeded the supported float32 range</td>
</tr>
</tbody>
</table>
<p>The ground difference and each signed addition must fit in finite <code>float32</code>, even if a later
correction could cancel an overflow. Nonvertex Delaunay relative heights are bounded in magnitude
by 2^126. When the magnitude of geoid scale exceeds one, the scaled undulation is bounded by
2^127 before applying the calibration offset. Use local coordinates if barycentric areas fall
outside the normal <code>float32</code> range.</p>
<p>Replays read the current query positions, ground positions, mask, geoid samples and validity,
and the packed geoid affine and calibration. Repack <code>geoid.parameters</code> with
<code>getGPUPointCloudGeoidParameterValues(grid, localOrigin, band)</code> to change affine, scale, offset
or numeric nodata without rebuilding. The 13-word view holds the local affine origin, forward
and inverse axes, scale, offset and raw nodata sentinel. Row counts, optional binding layouts,
method, visit budget, grid shape, pixel interpretation, CRS and conversion direction are fixed at
construction.</p>
<p>{/* lens:GPUPointCloudGroundHeight */}</p>
<p>{/* parameters: GPUPointCloudGroundHeight generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudgroundheight-parameters"><code>GPUPointCloudGroundHeight</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudGroundHeight</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudGeoidParameterValues(grid, localOrigin?, calibration?)</code>, writes <code>GPU_POINT_CLOUD_GEOID_PARAMETER_LENGTH</code> (13) <code>float32</code> values.
<ul>
<li>Input port: <code>geoid.parameters</code>.</li>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>localOrigin</code> (<code>readonly [number, number]</code>)</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudGeoidParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>offset</code> (optional)</td>
<td><code>number</code></td>
<td>Explicit source-domain calibration offset. Defaults to zero.</td>
</tr>
<tr>
<td><code>scale</code> (optional)</td>
<td><code>number</code></td>
<td>Explicit source-domain calibration multiplier. Defaults to one.</td>
</tr>
<tr>
<td><code>noDataValue</code> (optional)</td>
<td><code>number</code></td>
<td>Raw source-domain nodata value, compared before calibration.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudcoordinateviews"><code>GPUPointCloudCoordinateViews</code></h3>
<p>Import <code>GPUPointCloudCoordinateViews</code> from <code>@luma-contributors/analysis/pointcloud-analysis</code>
and add it to a caller-owned graph before the XY consumers. The split writes one row per input
XYZ slot. Pass its packed <code>float32x2</code> XY view to polygon joins or raster sampling and keep
attributes aligned using the source rows.</p>
<h4 id="parameters-and-outputs">Parameters and outputs</h4>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td><code>GraphDataView&#x3C;'float32x3'></code></td>
<td>One packed XYZ view in the supplied storage frame.</td>
</tr>
<tr>
<td><code>pointCount</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code>, optional</td>
<td>One row giving the live prefix length. Omission uses the full XYZ view.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code>, optional</td>
<td>One row per XYZ slot. Nonzero admits the row.</td>
</tr>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number, number]</code>, optional</td>
<td>Finite float64 storage origin. Defaults to the frame's relative XY origin or zero for XY, and zero for Z.</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td><code>GPUSpatialContext</code>, optional</td>
<td>XY coordinate context. Defaults to native planar.</td>
</tr>
<tr>
<td><code>output.positions</code></td>
<td><code>GraphDataView&#x3C;'float32x2'></code></td>
<td>Packed XY. Both components are NaN when XY is invalid.</td>
</tr>
<tr>
<td><code>output.elevations</code></td>
<td><code>GraphDataView&#x3C;'float32'></code></td>
<td>Local Z in the original vertical units and datum, or NaN for invalid Z.</td>
</tr>
<tr>
<td><code>output.sourceRows</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>Zero-based index in the input XYZ view for every slot.</td>
</tr>
<tr>
<td><code>output.validity</code>, <code>output.elevationValidity</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code> each</td>
<td>Independent XY and Z validity flags.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td><code>GraphDataView&#x3C;'uint32'></code></td>
<td>One word certifying that the requested live prefix fit in the XYZ view.</td>
</tr>
</tbody>
</table>
<p>Use packed, four-byte-aligned views on the same graph. The row outputs and mask have exactly
the XYZ view's row count. Use disjoint writable binding ranges and physical buffers separate
from the inputs. <code>GPU_POINT_CLOUD_COORDINATE_VIEWS_MAXIMUM_POINT_COUNT</code> is 357,913,941 rows
to bound the packed XYZ byte span. Device storage limits can reduce it. The split uses at most
eight storage bindings and the scalar publication at most two. The contributor owns no buffers,
allocates no scratch and does no CPU readback.</p>
<p>The optional-view layout, view shapes, frame and origin are fixed at construction. Every replay
rewrites the rows and status from current XYZ, mask and count contents. Masked and inactive rows
have NaN XY and Z with zero validity. Active unmasked rows require finite X and Y for XY validity
and finite Z for elevation validity. Valid coordinates are copied bit for bit. A valid XY with
missing Z can still join a polygon or sample a raster. An oversized <code>pointCount</code> processes the
available prefix and writes <code>complete = 0</code>. A prefix that fits, including a zero-length prefix on
an empty view, writes <code>complete = 1</code>.</p>
<p>The contributor snapshots <code>origin</code> and <code>spatialContext</code> and preserves the stored coordinate
values. An explicit XY origin must match an already-relative frame. A CRS frame with a nonzero
XY storage translation can be published as relative with the same CRS and frame ID. Frames that
cannot represent this translation while preserving projection metadata require zero XY origin.
Use metric <code>none</code>, linear edges and zero XY origin for longitude/latitude. Put the polygon in
the same stored frame and provide its context separately so the join can detect an
absolute/relative mismatch.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPointInPolygonJoin,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPointInPolygonJoinProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPUPointCloudCoordinateViews,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUPointCloudCoordinateViewsProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPURasterSamplingParameterValues,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPURasterSampling,</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPURasterSamplingProps</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> splitProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudCoordinateViewsProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> joinProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">  GPUPointInPolygonJoinProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'points'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'spatialContext'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'polygonsSpatialContext'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'boundaryRule'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonsSpatialContext</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointInPolygonJoinProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygonsSpatialContext'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterSamplingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">];</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> samplingProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Omit</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">GPURasterSamplingProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'grid'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'positions'</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'parameters'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> samplingParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> split</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudCoordinateViews</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(splitProps);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(split);</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointInPolygonJoin</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">joinProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  points: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'points'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions: split.output.positions, sourceIds: split.output.sourceRows},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  spatialContext: split.spatialContext,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  polygonsSpatialContext,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  boundaryRule: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'closed'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">originX</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">originY</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">] </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> split.origin;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">samplingParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPURasterSamplingParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  method: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'nearest'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  localOrigin: [originX, originY]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, grid));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPURasterSampling</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  ...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">samplingProps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions: split.output.positions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: samplingParameters.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p>Read compact polygon match IDs through the published match count. Those IDs index the attribute
table identified by <code>points.sourceIds</code>. If the input XYZ was gathered from a parent table,
compose its row map with the split's source rows using <code>GPUGather</code> from
<code>@luma.gl/graph/gpu-core</code> and pass the composed map as <code>points.sourceIds</code>. Raster samples are
already aligned with source rows. The raster sampler's mask is for raster pixels. The split's
NaN XY marks invalid query rows. For point aggregations that accept a point mask, use
<code>output.validity</code> with the packed XY.</p>
<p>With an absolute DEM in the same vertical datum and units, <code>origin[2] + Z - DEM</code> gives signed
height above the DEM for rows with valid Z and valid samples. The original fixture uses an
independent analytic triangle crop and a known north-up 3 × 3 grid. The point on the sloping
boundary with missing Z still has a crop match and raster sample. The corner at <code>(3, 0)</code> samples
the last cell, <code>152</code>, under the sampler's closed-extent rule. A host calculation for the first
point gives <code>128.25 + 40 - 150 = 18.25</code>.</p>
<p>{/* lens:GPUPointCloudCoordinateViews */}</p>
<h3 id="gpupointcloudrasterize">GPUPointCloudRasterize</h3>
<p>Add <code>GPUPointCloudRasterize</code> to a caller-owned command graph with <code>graph.add(producer)</code>. Supply
packed <code>float32x3</code> positions, the affine raster <code>grid</code> and caller-owned <code>output</code> views. The
statistic uses position Z by default. An aligned <code>float32</code> <code>values</code> view selects another
dimension. The XY coordinates and selected value must be finite. An optional aligned <code>uint32</code>
<code>mask</code> skips rows with value zero.</p>
<ul>
<li>Radius mode (default) admits points strictly closer than <code>radius</code> to each cell centre, including
exterior points whose support reaches the centre. All six statistics share this support. The
radius defaults to the longer affine pixel diagonal. IDW uses inverse distance raised to
<code>power</code>, with a default power of 1. An exact centre hit takes precedence, with ties resolved
by the lowest input row. Population standard deviation divides by <code>pointCount</code>. The strict
radius, exact-centre precedence and population divisor follow <a href="https://github.com/PDAL/PDAL/blob/master/io/private/GDALGrid.cpp">PDAL's GDAL grid implementation</a>.</li>
<li>Bin mode assigns a point to the containing half-open pixel. An interior edge belongs to the
larger pixel index, and the terminal edge is excluded. Bin IDW takes the lowest admitted input
row. The inverse affine proposes a pixel and forward-affine edge checks correct the proposal.</li>
<li>Optional <code>output.cellRows</code> in bin mode writes one <code>uint32</code> per input point. It uses the same
half-open classifier and admission checks as the count band. An admitted point receives
<code>row * grid.width + column</code>. An excluded point receives <code>0xffffffff</code>. Pass this view and the
optional <code>output.status.complete</code> word to <code>GPUPointCloudPlotMetrics</code> for cell metrics.</li>
<li>The affine maps <code>(column, row)</code> to planar coordinates and defines storage row order. An area
pixel's centre is half a pixel inward on each axis. For point pixels the affine maps the centre
directly. Use planar native distances with uniform cell-size mode.</li>
<li>The <code>pointCount</code>, <code>minimum</code>, <code>maximum</code>, <code>mean</code>, <code>standardDeviation</code>, <code>idw</code> and <code>validity</code>
views write exactly the <code>grid.width * grid.height</code> prefix. Use disjoint output bindings in
buffers separate from the inputs. Empty cells have zero count and validity, and all five float
bands receive <code>emptyCellValue</code> (default <code>-9999</code>). Use <code>output.validity</code> to distinguish a real
statistic that equals the sentinel. Wrap the views in published <code>GPURaster</code> buffer bands with
the active grid metadata and attach that validity to each band for downstream raster consumers.</li>
<li>Optional scalar <code>output.status.complete</code> is 1 when the settings were usable and all admitted
rows were processed. Malformed borrowed settings produce empty bands and clear the status.
A malformed borrowed empty sentinel falls back to <code>-9999</code>.</li>
</ul>
<p>For replay, write values from <code>getGPUPointCloudRasterizeParameterValues(settings)</code> into a
caller-owned float32 <code>GPUParameterBuffer</code> and supply its graph view as <code>parameters</code> in place of
inline <code>radius</code>, <code>power</code> and <code>emptyCellValue</code>. The seven words hold radius, power, the empty
sentinel, rounded XY origin and XY origin residuals. To translate the grid, change affine
coefficients 2 and 5 in the settings passed to the packer. The linear affine, grid shape, pixel
interpretation, mode, view lengths and optional bindings stay fixed.</p>
<p>Count and extrema use integer atomics. The 320-bit mean accumulator sums finite float32
significands in units of <code>2^-149</code>. IDW keeps an exponent with each distance ratio and sums the
products and their rounding residuals in a signed 480-bit accumulator with unit <code>2^-320</code>. IDW
weights and centred moment sums use 96-bit fixed-point accumulators. The sums are independent of
GPU thread scheduling. Geometry and distance weights use float32, including compensated tests
near bin edges and the radius boundary. Float32 weights, centred moments, final rounding and
device treatment of subnormal coordinates limit precision.</p>
<p>Limits are 11,184,810 points, 1,157,049 cells, 131,072 cells per axis, an affine infinity-norm
condition number of 32 and a projected radius of 16 cells along either axis. Radius is at most
<code>2^127</code>. Radius and power are at least the smallest positive normal float32, and power is at
most 8. The affine must remain invertible after float32 packing. Origin components must be within
half the float32 range. The circular test filters a stencil of at most 37 × 37 candidate cells.
Scratch uses 160 bytes per cell, of which the largest binding uses 116 bytes per cell. Device
storage and allocation limits also apply. PDAL window fill, percentiles, file output and
reprojection are outside the contributor's scope.</p>
<p>Computation lens coverage is pending.</p>
<p>{/* parameters: GPUPointCloudRasterize generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudrasterize-parameters"><code>GPUPointCloudRasterize</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudRasterize</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudRasterizeParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH</code> (7) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudRasterizeParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td><code>GPUPointCloudRasterizeGrid</code></td>
<td>-</td>
</tr>
<tr>
<td><code>mode</code> (optional)</td>
<td><code>'radius' | 'bin'</code></td>
<td>Radius mode (default) uses a circle about each centre. Bin mode uses the containing pixel.</td>
</tr>
<tr>
<td><code>radius</code> (optional)</td>
<td><code>number</code></td>
<td>Strict radius in planar units. Defaults to the longer affine pixel diagonal in radius mode.</td>
</tr>
<tr>
<td><code>power</code> (optional)</td>
<td><code>number</code></td>
<td>IDW exponent in radius mode. Defaults to 1.</td>
</tr>
<tr>
<td><code>emptyCellValue</code> (optional)</td>
<td><code>number</code></td>
<td>Finite float32 no-data value for the five float outputs. Defaults to -9999.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudplotmetrics">GPUPointCloudPlotMetrics</h3>
<p>Add <code>GPUPointCloudPlotMetrics</code> to the same command graph as its membership producer. For cells,
pass the bin <code>grid</code> and <code>GPUPointCloudRasterize.output.cellRows</code> as <code>membership.cellRows</code>.
A compatible producer can supply one <code>uint32</code> cell row per membership point using
<code>row * grid.width + column</code> and <code>0xffffffff</code> for excluded points. For polygons, use
<code>GPUPointInPolygonJoin.output.featurePolygonMembership</code>. Matrix entry
<code>pointRow * areas.length + polygonRow</code> is nonzero for a match. Request closed boundaries from the
join for inventory plots with inclusive edges. Each overlapping plot receives the point independently.</p>
<p>Supply <code>elevations</code> and optional <code>mask</code> and <code>returnNumber</code> in the source-row domain. Use
<code>GPUPointCloudCoordinateViews.output.sourceRows</code> as <code>sourceRows</code> when splitting or reordering
points through that producer, and pass its <code>output.status</code> as <code>sourceStatus</code> when available.
A composed remap must index all three source attributes in its destination domain. A point is
admitted when its source row is in range, its elevation is finite and its optional mask is nonzero.
Both signs of zero represent the same height.</p>
<p>Supply one explicit area per group in consistent squared units. For instance, uniformly sized
planar cells can use the absolute affine determinant. Polygon areas can account for holes in the
chosen area system. The metric contributor uses prepared memberships and performs no coordinate
arithmetic. Its dense output order is raster storage order or polygon feature order.</p>
<ul>
<li><code>pointCount</code> counts admitted points. <code>validity</code> is one for a populated group and zero for an
empty group.</li>
<li><code>canopyCover</code> is the fraction of admitted heights strictly above <code>heightThreshold</code>.</li>
<li><code>pointDensity</code> divides count by area. A positive finite area gives zero for an empty group.
An invalid area or a density above <code>2^127</code> gives NaN. The density bound is checked before division.</li>
<li><code>heightPercentile</code> stores one value per requested probability in each group. Type-7 interpolation
uses the zero-based rank <code>(n - 1) * p</code> between adjacent sorted heights and retains ties. The smaller
endpoint weight is formed from the integer rank remainder or its complement. A nonzero weight below
<code>2^-126</code> between distinct bracket heights gives NaN.</li>
<li><code>returnRatio</code> stores 15 adjacent values per group for LAS return numbers 1 through 15. Each
denominator includes all admitted points, including missing or out-of-range return numbers.
Out-of-range numbers add to no numerator, and an absent return column gives NaN ratios.</li>
</ul>
<p>Empty groups publish NaN for cover, percentiles and return ratios. Replay the packed
<code>[heightThreshold, ...percentileProbabilities]</code> values through the resident <code>parameters</code> view.
A malformed runtime threshold or probability affects only its corresponding metric. The number
of probabilities, membership kind, grid and view shapes are fixed at construction.</p>
<p><code>output.status.complete</code> is one caller-owned <code>uint32</code> word. Pass membership and source completeness
words when provided. For cell membership, either overflow flag signals loss. For polygon membership,
<code>candidateOverflow</code> takes precedence over aggregate <code>overflow</code>. A complete dense matrix can stay
complete when only the compact output truncates. Pass geographic <code>antimeridianUncertainCount</code> and
<code>poleUncertainCount</code> when the join publishes them. Nonzero applicable uncertainty or overflow
words and incomplete upstream certificates clear completeness while leaving available metrics readable.</p>
<p>Supply exact-length caller-owned output views, in buffers separate from the inputs. All output
logical ranges must be disjoint. Outputs in separate dispatches may use adjacent logical ranges in
one buffer. <code>pointCount</code>, <code>validity</code>, <code>canopyCover</code> and <code>pointDensity</code> share a dispatch and must also
have disjoint aligned binding ranges.</p>
<p>The limits are 4,194,304 source or membership rows, 1,048,576 groups and 1–32 percentile
probabilities. The polygon limit includes the full point-count × polygon-count matrix, including
zero entries. Cell grids inherit the rasterizer’s affine limits, including a maximum affine
condition number of 32 and a maximum of 131,072 cells per axis. Device binding limits also apply.</p>
<p>Compare matching populations using R <code>quantile(type = 7)</code> and caller-defined lidR <code>pixel_metrics</code>
and <code>plot_metrics</code>. Divide built-in return percentages for ordinals 1–5 by 100 and use a custom
metric for ordinals 6–15 and explicit area. The repository’s
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-pointcloud/plot-metrics/generate-lidr-plot-metrics.R">fixture generator</a>
uses original returns and writes versioned rows for cell and plot populations, including overlaps,
ties, empty groups and missing return numbers. Separate GPU fixtures cover exact grid and plot edges.</p>
<p>Computation lens coverage is pending (RO-PC-03).</p>
<p>{/* parameters: GPUPointCloudPlotMetrics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudplotmetrics-parameters"><code>GPUPointCloudPlotMetrics</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudPlotMetrics</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudPlotMetricsParameterValues(settings)</code>, writes the <code>float32</code> parameter view.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudPlotMetricsParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>heightThreshold</code></td>
<td><code>number</code></td>
<td>Strict threshold in the units of the supplied elevations.</td>
</tr>
<tr>
<td><code>percentileProbabilities</code></td>
<td><code>readonly number[]</code></td>
<td>One to 32 probabilities in [0, 1]. Output uses the given order, including repeats.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudground"><code>GPUPointCloudGround</code></h3>
<ul>
<li>Props include <code>positions</code>, <code>classifications</code>, <code>grid</code>, <code>minimumSurface</code>, <code>coverage</code> and <code>radii</code>.</li>
<li>Supply <code>initialThreshold</code>, <code>slope</code> and <code>maximumThreshold</code> when <code>parameters</code> is absent. This also applies when <code>gridParameters</code> supplies the origin and cell size.</li>
<li>A resident <code>parameters</code> view supplies one float32 threshold per radius and takes precedence over any literal thresholds. To fill the view on the CPU, call <code>getGPUPointCloudGroundParameterValues(settings, grid, radii)</code> using the same grid and radii as the contributor. The packer uses the constructor's radius limits and rounds each computed threshold to float32 once.</li>
<li>Compile-time: grid, radii and view shapes.</li>
<li>Outputs: <code>groundMask</code>, <code>outputClassifications</code>, <code>status</code>.</li>
<li>Status bits: 1 <code>..._GROUND_STATUS_UNSUPPORTED</code> (outside the grid, not finite, uncovered cell, or a
covered cell whose terrain elevation is nonfinite),
2 <code>..._INCOMPLETE_WINDOW</code> (the final window reaches past covered cells). Bit 1 excludes bit 2.</li>
<li>Limits: 1 to 32 radii (<code>GPU_POINT_CLOUD_MAXIMUM_GROUND_RADIUS_COUNT</code>, three kernels each), each radius 1 to 32
cells (<code>GPU_POINT_CLOUD_MAXIMUM_GROUND_RADIUS_CELLS</code>, each cell scans (2r+1)² neighbors).</li>
</ul>
<p>{/* parameters: GPUPointCloudGround generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudground-parameters"><code>GPUPointCloudGround</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudGround</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudGridParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>gridParameters</code>.</li>
</ul>
</li>
<li>Packer: <code>getGPUPointCloudGroundParameterValues(settings, grid, radii)</code>, writes <code>getGPUPointCloudGroundParameterLength(...)</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>PointCloudRasterGrid</code>): The contributor's compile-time grid.</li>
<li><code>radii</code> (<code>readonly number[]</code>): The contributor's compile-time radii, in cells.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudGridParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number] | readonly [number, number, number]</code></td>
<td>Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero.</td>
</tr>
<tr>
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>Positive cell width along each grid axis, in local point-cloud coordinate units.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudGroundParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>initialThreshold</code></td>
<td><code>number</code></td>
<td>Nonnegative elevation threshold added at every stage, in z units.</td>
</tr>
<tr>
<td><code>slope</code></td>
<td><code>number</code></td>
<td>Nonnegative terrain slope per cell of radius increment.</td>
</tr>
<tr>
<td><code>maximumThreshold</code></td>
<td><code>number</code></td>
<td>Nonnegative upper threshold, at least initialThreshold.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudsmrf"><code>GPUPointCloudSMRF</code></h3>
<ul>
<li>Props: <code>positions</code>, <code>classifications</code>, <code>grid</code> (at least 2 by 2), <code>mask</code>, <code>slope</code>, <code>scalar</code>,
<code>threshold</code>, <code>window</code>, <code>cut</code>, <code>groundClass</code>, <code>otherClass</code>, <code>onlyGround</code>.</li>
<li>Per-frame: optional <code>parameters: float32[2 + maximumRadius]</code> from
<code>getGPUPointCloudSMRFParameterValues(settings, grid, maximumRadius)</code> overrides <code>slope</code>, <code>scalar</code>
and <code>threshold</code>. The packer rounds per-radius slope products once, matching constructor thresholds.
Pass the contributor's <code>maximumRadius</code> and grid.</li>
<li>Compile-time: grid, window, cut, class labels, onlyGround, optional mask and view shapes.
Construction captures the grid, including its origin and row direction, and retains the supplied
GPU views for subsequent submissions.</li>
<li><code>mask</code> is source-position-row aligned: nonzero keeps a point; zero excludes it and retains its
original classification.</li>
<li>Outputs: <code>groundSurface</code> (per cell), <code>groundMask</code>, <code>outputClassifications</code>, <code>status</code> (per point).</li>
<li>Status bits: 1 <code>..._SMRF_STATUS_INVALID</code>, 2 <code>..._NO_TERRAIN</code>, 4 <code>..._EXCLUDED</code>, 8 <code>..._INPAINTED</code>
(inpainted terrain, or within the filter margin of the grid edge). Bits 1, 2 and 4 are exclusive
and exclude bit 8.</li>
<li>Limits: window at most 64 cells (<code>GPU_POINT_CLOUD_MAXIMUM_SMRF_WINDOW_CELLS</code>; the openings are unrolled
into published <code>GPURasterErosion</code> and <code>GPURasterDilation</code> passes of radius at most 8, about 50 passes at
the default 18 and 350 at 64), cut at most 32 cells
(<code>GPU_POINT_CLOUD_MAXIMUM_SMRF_CUT_CELLS</code>). The inpainting valid counts are published <code>GPUReduction</code> sums. The
inpainting ring search is still a per-cell loop that can reach <code>max(width, height)</code> rings on sparse coverage.</li>
</ul>
<p>{/* parameters: GPUPointCloudSMRF generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudsmrf-parameters"><code>GPUPointCloudSMRF</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudSMRF</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudSMRFParameterValues(settings, grid, maximumRadius)</code>, writes <code>getGPUPointCloudSMRFParameterLength(...)</code> <code>float32</code> values.
<ul>
<li><code>grid</code> (<code>PointCloudRasterGrid</code>): The contributor's compile-time grid.</li>
<li><code>maximumRadius</code> (<code>number</code>): The contributor's compile-time maximumRadius, in cells.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudSMRFParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>slope</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative terrain slope; default 0.15.</td>
</tr>
<tr>
<td><code>scalar</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative multiplier of the terrain gradient; default 1.25.</td>
</tr>
<tr>
<td><code>threshold</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative elevation threshold in z units; default 0.5.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudclothground"><code>GPUPointCloudClothGround</code></h3>
<p>Import <code>GPUPointCloudClothGround</code> from <code>@luma-contributors/analysis/pointcloud-analysis</code>
and add it with <code>graph.add(new GPUPointCloudClothGround(props))</code>. Provide packed <code>float32x3</code>
positions in native planar XY and calibrated positive-up Z in one vertical datum. An optional
packed <code>uint32</code> mask admits nonzero source rows. The caller owns the packed <code>float32</code>
<code>output.groundSurface</code> with one row per grid cell and the packed <code>uint32</code> <code>output.groundMask</code>
and <code>output.validity</code> with one row per source position. The five <code>output.status</code> views each
hold one <code>uint32</code> word. Computation stays on the GPU.</p>
<p>Set the grid dimensions, row direction and sweep budget at construction. Use a caller-owned
<code>GPUParameterBuffer</code> and <code>getGPUPointCloudGridParameterValues</code> to pack the current lower-left
origin and positive square-cell size into <code>gridParameters</code>. The mapper reads X, Y and cell size.
The Z origin word has no effect. Rows default to southward order. The grid uses half-open cells
and an interior horizontal edge belongs to the cell on its north side in either row order.
Scatter checks the lower XY faces before dividing by cell size, so a point below either lower
face is excluded even if the quotient rounds to zero. Rows with a zero mask, nonfinite XYZ,
unrepresentable float32 XY offsets, out-of-grid positions or Z magnitude above 2^120 receive
zero ground mask and validity.</p>
<p>The lowest admitted return in each occupied cell supplies the collision height on the inverted
surface. The cloth starts at the highest inverted collision. Each sweep applies a downward
displacement and spring forces from in-grid axial neighbors, then projects onto the collision
constraint. Empty cells can bridge between neighbors, with their fall bounded by the deepest
occupied collision. Integration and point classification use heights relative to the lowest
occupied return. The published surface restores the input datum and rounds to float32. A point
counts as ground when its absolute vertical distance to the relative cloth height in its
containing cell is at most <code>threshold</code> in the input's elevation units.</p>
<p>Pack <code>gravityStep</code>, <code>stiffness</code>, <code>convergenceTolerance</code> and <code>threshold</code> into <code>parameters</code> with
<code>getGPUPointCloudClothGroundParameterValues</code>. The accepted ranges are <code>[2^-100, 2^120]</code> for
<code>gravityStep</code>, <code>[0, 0.25]</code> for <code>stiffness</code>, <code>[0, gravityStep / 2]</code> for
<code>convergenceTolerance</code> using the float32-encoded gravity step, and <code>[0, 2^120]</code> for <code>threshold</code>.
Rewrite either four-word parameter buffer before submission to change its contents without
rebuilding the graph.</p>
<p><code>maximumIterations</code> is an integer from 0 through 256 and defaults to 128. <code>iterationCount</code>
counts executed sweeps. The GPU gates each sweep, reduction and scalar decision. It stops
when no cell moves farther than the tolerance in one sweep. On budget exhaustion the current
surface and valid-row labels are provisional, with <code>iterationLimitReached = 1</code>, <code>converged = 0</code>
and <code>complete = 0</code>. A zero budget publishes the initialized plane when there is support.
A valid empty cloud publishes zero surface and point values, zero sweeps and <code>complete = 1</code>
and <code>converged = 1</code>. Invalid uploaded cloth or grid settings clear every output and status word.
<code>approximation = 1</code> marks a supported cloth estimate. <code>complete</code> certifies the sweep criterion
for admitted points, including a valid empty result.</p>
<p>Packed XYZ addressing allows at most 1,431,655,743 source rows. Grid axes allow at most 2^24
cells each and the grid at most 2^32 − 2 cells total. Device storage bindings and allocation
limits further restrict these counts. The convergence reduction requires at least 256 workgroup
invocations along X and 3,072 bytes of workgroup storage. A nonempty position view or nonzero
budget requires seven storage buffers per shader stage. The empty zero-budget case requires six.</p>
<p>This implementation uses an overdamped four-neighbor float32 update with one particle per cell.
Large elevation ranges can limit relative-height resolution. Steep terrain, wide unsupported
gaps, low outliers and cell-size choice can affect classification. Real-scene parameter
calibration remains open. The inverted-cloth method is described by Zhang et al. (2016).
<a href="https://doi.org/10.3390/rs8060501">An Easy-to-Use Airborne LiDAR Data Filtering Method Based on Cloth Simulation</a></p>
<p>{/* lens:GPUPointCloudClothGround */}</p>
<p>{/* parameters: GPUPointCloudClothGround generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudclothground-parameters"><code>GPUPointCloudClothGround</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudClothGround</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudClothGroundParameterValues(settings?)</code>, writes <code>GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
<li>Packer: <code>getGPUPointCloudGridParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>gridParameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudClothGroundParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gravityStep</code> (optional)</td>
<td><code>number</code></td>
<td>Free-fall displacement in elevation units per round, default 0.25.</td>
</tr>
<tr>
<td><code>stiffness</code> (optional)</td>
<td><code>number</code></td>
<td>Dimensionless per-neighbor spring coefficient in [0, 0.25], default 0.1875.</td>
</tr>
<tr>
<td><code>convergenceTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute movement tolerance in elevation units, default min(0.001, gravityStep / 2).</td>
</tr>
<tr>
<td><code>threshold</code> (optional)</td>
<td><code>number</code></td>
<td>Inclusive vertical distance to the cloth in elevation units, default 0.5.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudGridParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number] | readonly [number, number, number]</code></td>
<td>Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero.</td>
</tr>
<tr>
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>Positive cell width along each grid axis, in local point-cloud coordinate units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudruleclassification"><code>GPUPointCloudRuleClassification</code></h3>
<p>Import <code>GPUPointCloudRuleClassification</code> from <code>@luma-contributors/analysis/pointcloud-analysis</code>.
Supply packed views from <code>GPUPointCloudFeatures</code> and <code>GPUPointCloudHeight</code> in original source order.
The middle component of <code>features.shapes</code> is planarity. Height thresholds use the units of supplied
height above ground. Use a common grid placement and vertical datum when preparing heights.</p>
<p>Pass the ground filter as <code>ground: {kind: 'ground' | 'smrf', groundMask, status}</code> with the matching
literal kind. Nonzero per-row status withholds the prediction, including uncertified morphology
windows and SMRF inpainted rows. For <code>GPUPointCloudClothGround</code> supply
<code>ground: {kind: 'cloth', groundMask, validity, status}</code> with <code>status.complete</code>. An uncertified
cloth withholds both ground and non-ground predictions.</p>
<p>Pass the winning <code>GPUPointCloudPlaneSegmentation</code> output as <code>plane</code>. Building requires membership
in a plane that meets the support cutoff based on <code>requiredCount</code>. The classifier reads only
the ascending live prefix of <code>sourceRows</code>. With consistent overflow, a listed member remains
known and an unlisted row before the prefix endpoint is a known nonmember. If the omitted count
fills the entire remaining source-row range, every row in that range is a known member. Otherwise
a building candidate in that range can have unresolved membership. Malformed plane evidence
withholds predictions that depend on plane membership. An empty, degenerate or insufficient-support
result supplies zero membership with separate search diagnostics.</p>
<p>A plane search on a compacted cloud needs remapped original source-row IDs. When the result
overflows, the remap must preserve the retained prefix order. A complete result may be sorted
after an arbitrary remap. A source-aligned mask can restrict the search to non-ground candidates.
The search estimates one plane and can miss other planes or roof faces.</p>
<p>A nonzero source mask admits the row. A usable ground result gives class 2. Non-ground rules
require zero feature and height status, usable finite height, planarity in [0, 1] and LAS return
number in [1, 15]. Building (6) requires a qualifying plane membership, minimum height and
planarity, and an early enough return. Vegetation (5) requires minimum height, maximum planarity
and a late enough return. Comparisons are inclusive, and building wins when both rules match.
A usable row that meets neither rule is unknown (1) with validity one. Excluded rows and rows
with withheld predictions receive <code>0xffffffff</code> with validity zero.</p>
<p>All destinations are caller-owned and refreshed on submission. <code>invalidCount</code> counts selected rows
with withheld predictions. <code>inputIncomplete</code> signals overflow, malformed plane evidence or an
uncertified cloth. <code>complete</code> requires usable parameters, complete supplied evidence and usable
predictions on every selected row. That certificate is scoped to the supplied plane result and
allows valid rule-unknown rows. Evaluate thresholds against labeled data before transferring them
to another landscape.</p>
<p>The classifier accepts 0 to 16,777,216 rows and 0 to 131,072 plane slots before device storage
and dispatch limits. A zero-capacity plane view may sit at the end of its backing buffer. Scratch
uses three row-proportional uint32 arrays, three plane control words and reduction partials.
The classifier adds at most ten command nodes and uses at most eight storage bindings per pass.</p>
<p>Pack seven thresholds into a caller-owned float32 view. The graph replays with new threshold
contents. Heights are nonnegative and finite in float32. Threshold words must encode zero or a
normal float32 value, with smallest positive normal 2⁻¹²⁶. A raw subnormal threshold word
invalidates non-ground rules for that submission. A nonzero subnormal planarity or height word
invalidates the corresponding non-ground row. The shader examines raw bits before comparison.</p>
<p>{/* lens:GPUPointCloudRuleClassification */}</p>
<p>{/* parameters: GPUPointCloudRuleClassification generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudruleclassification-parameters"><code>GPUPointCloudRuleClassification</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudRuleClassification</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudRuleClassificationParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH</code> (7) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudRuleClassificationParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>minimumBuildingPlanarity</code></td>
<td><code>number</code></td>
<td>Inclusive minimum planarity in [0, 1].</td>
</tr>
<tr>
<td><code>minimumBuildingHeight</code></td>
<td><code>number</code></td>
<td>Inclusive minimum height above ground in input elevation units, finite and nonnegative.</td>
</tr>
<tr>
<td><code>maximumBuildingReturnNumber</code></td>
<td><code>number</code></td>
<td>Inclusive upper LAS return number in [1, 15].</td>
</tr>
<tr>
<td><code>minimumPlaneSupport</code></td>
<td><code>number</code></td>
<td>Minimum number of distinct live source rows in a usable plane, from 3 to the plane row limit.</td>
</tr>
<tr>
<td><code>maximumVegetationPlanarity</code></td>
<td><code>number</code></td>
<td>Inclusive maximum planarity in [0, 1].</td>
</tr>
<tr>
<td><code>minimumVegetationHeight</code></td>
<td><code>number</code></td>
<td>Inclusive minimum height above ground in input elevation units, finite and nonnegative.</td>
</tr>
<tr>
<td><code>minimumVegetationReturnNumber</code></td>
<td><code>number</code></td>
<td>Inclusive lower LAS return number in [1, 15].</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="addpointcloudruleclassificationrecipe"><code>addPointCloudRuleClassificationRecipe</code></h3>
<p>Schedule the feature, height, ground and plane producers first, then pass their views and the
classifier destinations as <code>classification</code>. Pass the original LAS classification or another
source-aligned reference as <code>referenceLabels.values</code>, plus an optional reference mask.
Supply the caller-owned <code>GPUClassificationAgreement</code> destinations as <code>agreement</code>.</p>
<p>The original reference stays read-only. The recipe groups LAS vegetation codes 3, 4 and 5 into
evaluation bucket 5 in <code>intermediates.referenceLabels</code>. It uses one extra 32-bit word per row
and one normalization pass when rows are present. The agreement result arranges reference rows
against prediction columns. Default class order is [1, 2, 5, 6]. A custom order must include
those four values and may include other reference classes up to the agreement limit of 64 classes.
Withheld predictions and rows rejected by the reference mask are excluded. The agreement
certificate covers the evaluated subset.</p>
<p>The <code>plane</code> stage reports the borrowed upstream <code>code</code>, <code>count</code>, <code>requiredCount</code>, <code>overflow</code>,
<code>iterationCount</code>, <code>converged</code>, <code>iterationLimitReached</code> and <code>approximation</code> views. The search
diagnostics distinguish a budget-exhausted miss from a short input with zero members. The
<code>classification</code> stage reports evidence loss independently of the <code>agreement</code> stage.</p>
<p>{/* lens:addPointCloudRuleClassificationRecipe */}</p>
<h3 id="gpupointcloudicp"><code>GPUPointCloudICP</code></h3>
<ul>
<li>Props: <code>source</code>, <code>target</code>, <code>maximumDistance</code>, <code>maximumIterations</code> (1 to 100 inclusive, default 20,
<code>GPU_POINT_CLOUD_MAXIMUM_ICP_ITERATIONS</code>), <code>targetGrid</code>, <code>metric</code>, <code>targetNormals</code>, <code>robust</code>,
<code>initialTransform</code>, <code>origin</code>, tolerances.</li>
<li>Per-frame: optional <code>parameters: float32[22]</code> from <code>getGPUPointCloudICPParameterValues(settings, origin)</code>
overrides maximum distance, robust scale, both tolerances and the initial transform. Pass the
same origin as the contributor so the packer converts absolute transforms to its local frame.
Set the packer's <code>robustMethod</code> to the contributor's compile-time <code>robust.method</code> (the packer
defaults to <code>'tukey'</code> to preserve earlier validation). Huber accepts every positive finite
float32 scale; only Tukey requires a finite, nonzero float32 square. When a Huber square is out
of range, the unused square slot is 1; the unsquared scale retains its requested float32 value.</li>
<li>Compile-time: maximumIterations, metric, robust method (including whether it is enabled), targetGrid,
origin and view shapes.</li>
<li>Construction captures <code>targetGrid</code>, <code>origin</code> and the fallback <code>initialTransform</code>. The constructor
and parameter packer both require all 16 finite entries when an initial matrix is supplied.</li>
<li><code>maximumIterations</code> fixes the graph passes and history length. The producer accepts 1–100
and defaults to 20. Kepler's <code>pointcloud-icp</code> binding accepts 1–30 and defaults to 10.</li>
<li>Outputs: <code>transform</code> (16), <code>history</code> (exactly <code>maximumIterations</code> resolved <code>float32x3</code> rows),
<code>inlierMask</code>, <code>status</code> (1 row).</li>
<li>Status codes (values, not bits): 0 <code>..._ICP_STATUS_CONVERGED</code>, 1 <code>..._ITERATION_LIMIT</code>,
2 <code>..._INSUFFICIENT_MATCHES</code>, 3 <code>..._DEGENERATE</code>, 4 <code>..._EIGENSOLVE_EXHAUSTED</code>.
Generalized ICP also reports 5, <code>GPU_POINT_CLOUD_ICP_STATUS_INVALID_COVARIANCE</code>, and publishes
the initial pose with zero history and a zero inlier mask when any input covariance fails validation.</li>
<li>Limits: iterations are unrolled graph nodes. Without <code>targetGrid</code>, source × target at most 2^27.</li>
</ul>
<p>A supplied <code>targetGrid</code> admits target coordinates at both finite float32 endpoints when they
fall inside the half-open grid. Integer division places targets whose opposite-sign displacement
can overflow. The transformed-source search takes the outer bounds of the origin-first and
cutoff-first calculations to preserve correspondence coverage when position and cutoff nearly
cancel. The one-cell guard and inclusive distance test still apply.</p>
<p>The target grid allows up to 2^24 cells per axis and 4,294,967,294 total cells, subject to the
device's storage binding limits. The origin must remain finite when converted to float32.
The rigid fit still depends on the conditioning of the float32 positions.</p>
<h4 id="trimmed-icp-and-coarse-initialization">Trimmed ICP and coarse initialization</h4>
<p>Set <code>overlapRatio</code> to a fixed fraction in <code>(0, 1]</code> for unweighted point-to-point ICP with
<code>robust</code> omitted. Each round finds the nearest eligible target within the inclusive
<code>maximumDistance</code> for each source row and fits the smallest <code>ceil(source.length × overlapRatio)</code>
float32 squared residuals. Equal ranking keys keep source row order. The ratio counts every source
row, including rows without a match. A ratio of one requires an eligible match for every source
row. Trimming accepts up to 16,777,216 source rows, subject to device binding and graph limits.</p>
<p>The fit needs at least three retained pairs and the full requested overlap. History reports
retained support and pre-update RMSE. The final <code>inlierMask</code> marks the ranked prefix at the
published transform, in original source order. An update that loses support reports
<code>GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES</code>, restores the last accepted pose and reports
a zero translation step. When the initial pose has too few pairs, ICP returns it with its partial
mask. After the trimmed fit stops, later history rows repeat the last accepted count and RMSE
with zero step.</p>
<p>Set <code>globalAlignment: true</code> to try a bounded, descriptor-free pose search before local ICP.
Supply a writable one-row <code>GraphDataView&#x3C;'uint32'></code> at
<code>output.globalAlignment.status.approximation</code>. It receives 1 when the search is enabled,
including fallback to the caller pose, and 0 when the view is supplied with the option disabled.
The main <code>status</code> describes the subsequent local fit.</p>
<p>The search samples at most 16 eligible positions per cloud. A supplied <code>targetGrid</code> restricts
the sample to indexed target rows. The candidates include the caller pose, four proper PCA
axis-sign poses and rigid fits to approximately congruent four-point tuples. Up to four source
bases each consider up to 16⁴ ordered target tuples. A four-point fit must pass all six edge
length comparisons, yield a unique proper rotation and place all four pairs within the cutoff.
Missing sample slots are excluded.</p>
<p>Coarse scoring prefers greater support within <code>maximumDistance</code>, then lower quantized squared
Euclidean residual. Ties keep the earlier candidate, starting with the caller pose. The nearest
sampled target must also have a usable normal for point-to-plane and positive weight when robust
weighting is enabled. An alternative pose needs at least three supported sample rows for
point-to-point or six for point-to-plane. The local solver still determines rank.</p>
<p>Sampling can miss overlap or select an ambiguous pose. PCA requires the second eigenvalue of the
centered, scaled scatter matrix to exceed both <code>1e-30</code> and <code>1e-6</code> times the largest eigenvalue.
Positions are scaled by the largest absolute sample coordinate. Use origin-relative positions
when a large shared offset pushes the scatter below that floor. The four-point and caller-pose
candidates remain available within their eligibility rules.</p>
<p>Both options are fixed at construction. The 22-word per-frame <code>parameters</code> view still supplies
the live cutoff and caller pose.</p>
<h4 id="generalized-icp">Generalized ICP</h4>
<p>Set <code>metric: 'generalized'</code> and supply <code>sourceCovariance</code> and <code>targetCovariance</code>. Each view
contains exactly six packed <code>float32</code> words per point in <code>xx, xy, xz, yy, yz, zz</code> order, matching
<code>GPUPointCloudFeatures.output.covariance</code>. Use each cloud's own axes and squared position units.
Supply positive definite matrices and regularize singular neighborhood estimates before upload.
Each submission checks all input covariances with diagonally equilibrated Cholesky factorization
and a minimum pivot ratio of <code>1e-6</code>. Nonfinite, non-positive-definite or numerically singular
input reports status 5, <code>GPU_POINT_CLOUD_ICP_STATUS_INVALID_COVARIANCE</code>.</p>
<p>With otherwise valid inputs, an empty source or target reports <code>INSUFFICIENT_MATCHES</code> (2) and
publishes the initial pose, zero history and zero source inlier flags. All views must belong to the
graph. An unused empty view may end exactly at its backing buffer boundary.</p>
<p>Nearest-target matching uses Euclidean distance with inclusive <code>maximumDistance</code> and an optional
<code>targetGrid</code>. At pose <code>(R, t)</code>, a match has error <code>d = q − (R p + t)</code> and combined covariance
<code>C = C_target + R C_source Rᵀ</code>. The fit uses the squared Mahalanobis residual <code>dᵀ C⁻¹ d</code>.
<code>robust.method</code> applies optional Huber or Tukey weights to the Mahalanobis norm, with <code>robust.scale</code>
in dimensionless units. A pair is excluded if the combined covariance fails factorization, the
whitening or its derivatives are nonfinite, or any unweighted whitened component exceeds <code>2^63</code>
in magnitude before weighting. Moment sums and the weighted mean square must fit in float32.</p>
<p>Each Gauss–Newton round holds correspondences and robust weights fixed and differentiates the
transformed positions and covariance whitening. It needs at least three positive-weight pairs.
The second eigenvalue of the unweighted scatter of positive-weight matched targets must exceed
<code>1e-6</code> times the largest. A failed rank check, a pose-system pivot ratio below <code>1e-5</code> or a nonfinite
solve reports <code>DEGENERATE</code> (3). Each update rotates about the weighted source centroid and scales
the angular and translation increments together to cap rotation at <code>0.25</code> radians and centroid
translation at <code>maximumDistance</code>. The fit is local and depends on the starting pose and overlap.
On iteration exhaustion it publishes the last iterate with <code>ITERATION_LIMIT</code> (1).</p>
<p>History stores the pre-update positive-weight pair count, dimensionless weighted Mahalanobis
RMSE <code>sqrt(sum(weight × dᵀ C⁻¹ d) / sum(weight))</code>, and the applied centroid translation length in
coordinate units. Frozen rounds repeat the last count and RMSE with zero step. A nonfinite
aggregate RMSE on a failed solve is stored as NaN. The final source-order <code>inlierMask</code> is recomputed
at the published pose using the same eligibility and positive-weight checks.</p>
<p>Generalized ICP accepts 1–100 iterations, at most 16,777,216 source rows for exact float32 history
counts, and at most 715,827,872 target rows for uint32 covariance addressing with the worst
aligned-binding prefix. Device binding and allocation limits can be lower. The largest generalized
per-source-row scratch view uses 100 bytes per row. The 2^27 unindexed pair limit still applies.
Omit <code>overlapRatio</code> and leave <code>globalAlignment</code> disabled. If supplied, its <code>approximation</code> output
receives zero. The 22-word <code>parameters</code> view can update the cutoff, robust scale, stopping
tolerances and initial pose. Rebuild for changes to the metric, robust method or view shapes.</p>
<p>{/* parameters: GPUPointCloudICP generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudicp-parameters"><code>GPUPointCloudICP</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudICP</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudICPParameterValues(settings, origin?)</code>, writes <code>GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH</code> (22) <code>float32</code> values.
<ul>
<li><code>origin</code> (<code>readonly [number, number, number]</code>): The contributor's compile-time local origin, when present.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudICPParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>maximumDistance</code></td>
<td><code>number</code></td>
<td>Positive inclusive correspondence distance with a finite, nonzero float32 square.</td>
</tr>
<tr>
<td><code>translationTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative translation-step tolerance; default 1e-5.</td>
</tr>
<tr>
<td><code>rotationTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative rotation-column-change tolerance; default 1e-5.</td>
</tr>
<tr>
<td><code>robustScale</code> (optional)</td>
<td><code>number</code></td>
<td>Positive finite float32 scale; default 1. Dimensionless for generalized ICP. Tukey also requires a finite nonzero square.</td>
</tr>
<tr>
<td><code>robustMethod</code> (optional)</td>
<td><code>'huber' | 'tukey'</code></td>
<td>Match the contributor's compile-time robust.method; default tukey preserves earlier validation.</td>
</tr>
<tr>
<td><code>initialTransform</code> (optional)</td>
<td><code>readonly number[]</code></td>
<td>Absolute column-major rigid initial transform; default identity.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudchange"><code>GPUPointCloudChange</code></h3>
<ul>
<li>Props: <code>reference</code>, <code>comparison</code>, <code>cores</code>, <code>normals</code>, <code>alignment</code>, <code>radius</code>, <code>halfDepth</code>,
<code>minimumSupport</code>, uncertainty options, optional <code>grid</code>. Cylinder <code>halfDepth</code> uses input
coordinate units and must remain strictly positive and finite after float32 rounding.
<code>confidenceMultiplier</code> is dimensionless, default 1.96, with the same positive finite float32
requirement at construction and in <code>getGPUPointCloudChangeParameterValues</code>. For example,
<code>1e-100</code> is rejected because it rounds to 0; errors report both values.</li>
<li>Per-frame: optional <code>parameters: uint32[12]</code> from <code>getGPUPointCloudChangeParameterValues</code>
overrides minimum support, registration error/covariance, confidence multiplier and the supplied
sampling covariance values. Word 0 holds exact uint32 support; other words carry float32 bit
patterns. Covariance model presence and uncertainty combination stay compile-time.</li>
<li>Compile-time: radius, halfDepth (bounded cylinder candidate loops), grid, optional covariance
model, uncertainty combination, alignment-view presence and view shapes. Construction captures
the grid and covariance descriptors. The alignment transform view remains a per-frame input.
With parameters, one extra per-core pass projects registration covariance and grid support into
a <code>float32x3</code> scratch view, keeping every stage at eight or fewer storage bindings.</li>
<li>Outputs: <code>changes</code>, <code>roughness</code> (<code>float32x3</code> per core), <code>counts</code> (two per core), <code>status</code>.</li>
<li>Status codes (values, not bits): 0 <code>..._CHANGE_STATUS_VALID</code>, 1 <code>..._INVALID_CORE</code>,
2 <code>..._INSUFFICIENT_SUPPORT</code>, 3 <code>..._NONFINITE_UNCERTAINTY</code>. In grid mode the flag
<code>GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE</code> (0x100) is OR-ed onto any code except
<code>..._INVALID_CORE</code> when a cell the core's cylinder needs lies outside the grid, so its counts may
be incomplete. Use <code>decodeGPUPointCloudChangeStatus</code> to read the base <code>outcome</code> independently
of <code>gridIncomplete</code>, and <code>decodeGPUPointCloudChangeRow</code> to read a complete core row below.</li>
<li>Grid limit: each core visits <code>(ceil(2 * sqrt(halfDepth^2 + radius^2) / cellSize) + 3)^3</code> cells, at
most <code>GPU_POINT_CLOUD_MAXIMUM_CHANGE_CELLS_PER_CORE</code> (2^20, about 4,800 times the largest use in
the tests); the constructor asks for a larger <code>cellSize</code> above it.</li>
<li>Limits: without <code>grid</code>, cores × (reference + comparison) at most 2^27; with <code>samplingCovariance</code>,
at most 32768 points per cloud (<code>GPU_POINT_CLOUD_MAXIMUM_SAMPLING_COVARIANCE_POINTS</code>).</li>
<li>Grid path: pass a <code>grid</code> of the same kind <code>GPUPointCloudNeighborhoods</code> takes. The reference and
the aligned comparison are indexed once per encoding, and each core visits only the cells that the
bounding box of its cylinder touches (half-depth along the normal, radius across it, plus one cell of margin).
When both routes retain the same samples, counts agree exactly and base outcomes agree after
masking off <code>GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE</code> (0x100). Changes and roughness then
agree up to float32 summation order (the tests compare to four decimals on the PDAL golden fixture
and on a random cloud with tilted normals, alignment and sampling covariance). A cylinder can
cross the grid edge while all three samples from each epoch remain inside: both routes then
publish counts <code>[3,3]</code> and the same displacement, but indexed status is 256 and unindexed status is 0.
Points outside the half-open grid do not participate, so cover both aligned clouds to retain the
same samples; covering every cylinder's needed cells also avoids the incomplete-grid flag.
The work is one kernel per cloud and a final
combining kernel in both modes.</li>
</ul>
<p>A published displacement can still have incomplete grid support. For example, raw status word
<code>256</code> (<code>0x100</code>) has base outcome <code>GPU_POINT_CLOUD_CHANGE_STATUS_VALID</code> (0) and the
<code>GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE</code> flag. With readback <code>changes = [2,1,3]</code>,
<code>roughness = [0,0,1]</code> and <code>counts = [8,6]</code> for core row 0, the signed
comparison-minus-reference displacement is +2 coordinate units, interval bounds are [1,3],
detection limit is 1 coordinate unit, and reference/comparison supports are 8 and 6 respectively.
Those are retained support counts, not a certification that the cylinder is complete. The base
outcome says the measurement is published; the independent flag says its spatial support is
incomplete. Preserve the raw word when logging. Do not test <code>word === 0</code> to distinguish an invalid
core from a published but incomplete measurement. This hand-worked example uses constant epoch
elevations differing by 2, <code>registrationError: 1</code>, <code>confidenceMultiplier: 1</code> and linear uncertainty
combination: zero sampling variance plus unit registration error gives detection limit 1.</p>
<p>Decode the typed readbacks or their offset-aware raw bytes through the public entry:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUPointCloudChangeStatus,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUPointCloudChangeRow</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Literal one-core readbacks for the hand-worked example above.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> typed</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  changes: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  roughness: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  counts: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  status: </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">([</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">256</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">])</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> typedRow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudChangeRow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(typed, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> status</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudChangeStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(typed.status);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// status: {word: 256, code: 0, outcome: 'valid', gridIncomplete: true}</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// typedRow: displacement 2, lowerBound 1, upperBound 3,</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// referenceRoughness 0, comparisonRoughness 0, detectionLimit 1,</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// referenceCount 8, comparisonCount 6, status as above.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> offsetReadback</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">values</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Float32Array</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint32Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> storage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(values.byteLength </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> 3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  storage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">set</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Uint8Array</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(values.buffer, values.byteOffset, values.byteLength), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> storage.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">subarray</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// deliberately unaligned, nonzero byteOffset</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> raw</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  changes: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">offsetReadback</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(typed.changes),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  roughness: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">offsetReadback</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(typed.roughness),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  counts: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">offsetReadback</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(typed.counts),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  status: </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">offsetReadback</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(typed.status)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">};</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rawRow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudChangeRow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(raw, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// same fields and values</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rawStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudChangeStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(raw.status); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// same status</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bufferStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudChangeStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(typed.status.buffer);</span></span></code></pre>
<p><code>changes</code> and <code>roughness</code> require <code>Float32Array</code>; <code>counts</code> and <code>status</code> require <code>Uint32Array</code>.
Every port also accepts little-endian <code>Uint8Array</code> or <code>ArrayBuffer</code> readbacks. A byte subview's
own offset and length are respected, including unaligned offsets: do not pass its entire backing
buffer when it contains a prefix or unrelated data. Decoding a row reads only its lanes without
copying all result buffers. Displacement, interval bounds, both sample roughnesses and detection
limit have the input coordinate units; counts are numbers of retained samples in the two epochs.
Status remains in core-row order, one word per core.</p>
<p>Malformed element types, byte lengths not divisible by four, and reads shorter than the requested
row's layout are rejected. Row <code>r</code> needs at least <code>3 * (r + 1)</code> floats in each float port,
<code>2 * (r + 1)</code> count words and <code>r + 1</code> status words. The status-only decoder needs one whole word;
it also accepts a numeric word. Missing words never imply success. Accept a published result by
<code>status.outcome === 'valid'</code> and separately apply your policy for <code>status.gridIncomplete</code>; raw
word equality with zero conflates these two decisions.</p>
<p>{/* parameters: GPUPointCloudChange generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudchange-parameters"><code>GPUPointCloudChange</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudChange</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudChangeParameterValues(settings?)</code>, writes <code>GPU_POINT_CLOUD_CHANGE_PARAMETER_LENGTH</code> (12) <code>uint32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudChangeParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>minimumSupport</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum points required in each epoch's cylinder, an integer of at least 2 that defaults to 3.</td>
</tr>
<tr>
<td><code>registrationError</code> (optional)</td>
<td><code>number</code></td>
<td>Nonnegative registration uncertainty in coordinate units, added to the sampling standard error.</td>
</tr>
<tr>
<td><code>registrationCovariance</code> (optional)</td>
<td><code>readonly [number, number, number, number, number, number]</code></td>
<td>Optional aligned-frame translation covariance [xx,xy,xz,yy,yz,zz]; projected along each normal.</td>
</tr>
<tr>
<td><code>confidenceMultiplier</code> (optional)</td>
<td><code>number</code></td>
<td>Dimensionless two-sided normal quantile, default 1.96 (95%); must remain finite and strictly positive in float32.</td>
</tr>
<tr>
<td><code>samplingCovariance</code> (optional)</td>
<td><code>{ referenceVariance: number; comparisonVariance: number; correlationLength: number; }</code></td>
<td>Optional known covariance of normal-direction measurement error: sigma² exp(-distance²/(2 length²)). Uses all within-cylinder pairs exactly; variances are supplied separately from empirical roughness.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudvoxelcentroids"><code>GPUPointCloudVoxelCentroids</code></h3>
<p>Add <code>GPUPointCloudVoxelCentroids</code> to a caller-owned command graph with <code>graph.add(producer)</code>.
Supply packed <code>float32x3</code> positions in a local Cartesian frame with native linear units on all
three axes. An optional aligned <code>uint32</code> mask excludes rows with a zero word. The caller-owned
parameter view holds four float32 words for the grid origin and voxel size. Pack them with
<code>getGPUPointCloudVoxelCentroidsParameterValues({origin, voxelSize})</code> and write them before
submission. The origin defaults to <code>[0, 0, 0]</code>. Position, mask and parameter contents can change
between submissions. Grid dimensions and view layouts are fixed at construction.</p>
<p>Packed float32 positions, origin and voxel size define the faces. An interior face belongs to
the positive-side voxel. The minimum faces are included and the upper outer faces are excluded.
Nonfinite, masked and out-of-grid rows are excluded. Voxel <code>(x, y, z)</code> occupies row
<code>x + width * (y + height * z)</code>.</p>
<p>Supply one row per voxel in the caller-owned <code>output.counts</code> (<code>uint32</code>), <code>output.centroids</code>
(<code>float32x3</code>) and <code>output.representatives</code> (<code>uint32</code>). Populated voxels contain the exact
population, an arithmetic XYZ mean and the minimum original source row. Empty voxels contain
count zero, mean <code>[0, 0, 0]</code> and representative <code>0xffffffff</code>. Stable sort and a fixed
pairwise mean tree determine the order of float32 arithmetic. Centroid precision is subject to
float32 rounding and device treatment of subnormal results.</p>
<p>The required one-row <code>uint32</code> output <code>status.complete</code> is 1 for a valid grid, including a valid
empty cloud. Invalid runtime parameters publish empty voxels and clear completeness. Choose a
positive normal float32 voxel size at most <code>2 ** (127 - ceil(log2(max(gridSize))))</code>. This
bounds each axis span by 2^127. Limits are 2^24 input points, 2^24 cells per axis and
4,294,967,294 total voxels, subject to the device's buffer and storage binding limits. The
nonempty route stores a packed float32x3 mean tree with fewer than twice the input row count
and a uint32 segment-offset array with one more row than the voxel count.</p>
<p>For partitioned clouds, use an identical grid for every part and mask out any halo replicas.
Pass <code>{...producerOutput, sourceRowOffset}</code> to <code>GPUPointCloudVoxelMerge</code>. Attribute means,
when needed, are a separate input to the merge.</p>
<p>{/* parameters: GPUPointCloudVoxelCentroids generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpupointcloudvoxelcentroids-parameters"><code>GPUPointCloudVoxelCentroids</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudVoxelCentroids</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudVoxelCentroidsParameterValues(inputSettings)</code>, writes <code>GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudVoxelCentroidsParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>origin</code> (optional)</td>
<td><code>readonly [number, number, number]</code></td>
<td>Local coordinate of the minimum corner of voxel [0, 0, 0]. Defaults to [0, 0, 0].</td>
</tr>
<tr>
<td><code>voxelSize</code></td>
<td><code>number</code></td>
<td>Common voxel edge length, in the same units as positions.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gpupointcloudvoxelmerge">GPUPointCloudVoxelMerge</h3>
<p>Construction captures the <code>parts</code> array, each part's view handles and <code>sourceRowOffset</code>, and nested
attribute <code>means</code>/<code>counts</code> and completeness descriptors. Later descriptor edits cannot redirect
bindings. Contents of the captured GPU buffers remain live.</p>
<ul>
<li>Props: <code>parts</code> (counts, centroids, representatives, <code>sourceRowOffset</code>, optional attribute and
optional <code>status.complete</code>), <code>partitionPolicy: 'disjoint-owned-rows'</code> and merged outputs.</li>
<li>Outputs: <code>counts</code>, <code>centroids</code>, <code>representatives</code>, <code>status</code>, optional attribute means and counts.</li>
<li>Status bits: 1 <code>..._VOXEL_MERGE_STATUS_COUNT_OVERFLOW</code> (merged count above uint32),
2 <code>..._REPRESENTATIVE_OVERFLOW</code> (representative plus offset above the largest row ID), and
4 <code>GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_INPUT_INCOMPLETE</code> (a supplied part certificate differs
from 1). The incompleteness bit is set for every voxel, combines with either overflow bit,
and clears on a later complete submission. The merge still writes its payload for inspection.
Reject voxels with nonzero status.</li>
<li>Limits: part <code>sourceRowOffset</code> below 2^32 - 1. Supply one packed <code>uint32</code> completeness word
per certified part, including when the voxel-aligned views are chunked.</li>
</ul>
<h3 id="gpulidarnoisemodel"><code>GPULidarNoiseModel</code></h3>
<p>Add <code>GPULidarNoiseModel</code> from <code>@luma-contributors/analysis/pointcloud-analysis</code> to a
<code>GPUCommandGraph</code> after the clean ray pass. Supply a stable, unique <code>uint32</code> ID and a nominal
scene-frame direction for each pulse. In a common local Cartesian frame, trace equally weighted
sub-rays over the largest aperture needed. Store clean ranges and
<code>(incidence cosine, reflectance, off-axis angle in radians)</code> in pulse-major order. Supply angles
for misses too. Valid ranges are in <code>[1e-4, 1e7]</code> local units. Cosine and reflectance are in
<code>[0, 1]</code>. A NaN range or a zero in the optional <code>mask</code> marks a miss.</p>
<p>With <a href="/luma-contributors/docs/api/splat-analysis#gpusplatsimulatelidar"><code>GPUSplatSimulateLiDAR</code></a>, trace the expanded
directions in pulse-major order with noise disabled. Reuse its first-return <code>ranges</code> and
<code>validity</code> as <code>ranges</code> and <code>mask</code>, and pass <code>status.candidateOverflow</code> as upstream evidence.
Supply the nominal pulse directions, incidence cosines, normalized reflectances and off-axis angles
alongside those views. The stage uses one hit per sub-ray. A single center ray supports range error,
intensity and dropout for its hit. Mixed edges require clean samples on both sides of the edge.</p>
<p>Use <code>getGPULidarNoiseParameterValues</code> to pack a <code>GPUParameterBuffer&#x3C;'uint32'></code> of length
<code>GPU_LIDAR_NOISE_PARAMETER_LENGTH</code>. Replay the graph with a new seed, scanner origin or
calibration by rewriting that buffer. The caller owns the parameters, input and output views.</p>
<p>The model selects rays inside <code>beamHalfAngleRadians</code> and groups ranges within <code>rangeResolution</code>
of the nearest hit in each group. A group at mean clean range <code>r</code> adds zero-mean Gaussian range
error with standard deviation <code>rangeSigmaIntercept + rangeSigmaSlope * r</code>. The measured range
has a positive floor at <code>GPU_LIDAR_NOISE_MINIMUM_RANGE</code>. The retention probability averages
<code>(1 - incidenceDropout * (1 - incidenceCosine)) * (1 - reflectanceDropout * (1 - reflectance))</code>
over the group's hits. Hits with zero cosine or reflectance contribute zero retention. A zero
intensity scale suppresses all returns. Intensity sums
<code>intensityScale * reflectance * incidenceCosine / range²</code> over each group's clean hits and
divides by the total number of in-aperture sub-rays, including misses. Default settings select
the center ray, zero range error, zero additional stochastic dropout and unit intensity scale.</p>
<p>Output points lie at the noisy range along the nominal pulse axis from the scanner origin.
They are ordered by input pulse row and then by one-based <code>returnNumbers</code> in clean-range order.
<code>maximumReturns</code> retains the nearest surviving groups. Seeded draws use the pulse ID and clean
group ordinal, preserving a pulse's draws when rows are reordered.</p>
<p>Each output array has capacity <code>output.ids.length</code>. Only rows in <code>[0, output.status.count)</code>
are live. Status fields are one-row <code>uint32</code> views.</p>
<table>
<thead>
<tr>
<th>Status view</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Number of live returns written.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Modeled return count after the per-pulse cap, before final output truncation.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>Final output capacity dropped one or more returns.</td>
</tr>
<tr>
<td><code>candidateOverflow</code></td>
<td>The clean pass reported nonzero <code>overflow</code> or <code>candidateOverflow</code>.</td>
</tr>
<tr>
<td><code>inputIncomplete</code></td>
<td>Optional. The clean pass reported nonzero <code>unresolvedCount</code> or zero <code>complete</code>.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the modeled result fits and the supplied upstream evidence reports no loss.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One for the discrete beam footprint and simplified sensor response.</td>
</tr>
</tbody>
</table>
<p>The four fields listed as upstream evidence are the supported <code>inputStatus</code> ports. Packed
views and scratch must fit device storage limits. Limits include 32 sub-rays and 8 returns per
pulse, 1,048,576 pulses, 11,184,810 total sub-ray samples and 8,388,608 output rows. The maximum
returns per pulse is also bounded by the sub-ray count.</p>
<h4 id="datasheet-anchored-example-in-metres">Datasheet-anchored example in metres</h4>
<p>The Ouster OS1 Rev D (firmware 2.2.x) gives one-standard-deviation range precision of 1 cm at
1–20 m and 2 cm at 20–50 m for a 10% Lambertian target in 1,024 samples at 10 Hz mode. Its beam
divergence is 0.18° full width at half maximum. <a href="https://data.ouster.io/downloads/datasheets/datasheet-revd-v2p2-os1.pdf">Ouster OS1 Rev D datasheet</a></p>
<p>Using representative ranges of 10 m and 35 m, the line through those two precision values gives
<code>rangeSigmaIntercept = 0.006</code> m and <code>rangeSigmaSlope = 0.0004</code> m/m. A hard aperture of radius
0.09° (0.0015708 rad) approximates the half-maximum width. The WebGPU fixture uses 8,192
analytic sphere intersections per cohort and compares residual statistics and survival with
the CPU oracle. It uses one center ray and assumed <code>incidenceDropout = 0.6</code> and
<code>reflectanceDropout = 0.25</code> to exercise the simplified response.</p>
<p>Computation lens coverage is pending.</p>
<p>{/* parameters: GPULidarNoiseModel generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gpulidarnoisemodel-parameters"><code>GPULidarNoiseModel</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPULidarNoiseModel</code>.</p>
<ul>
<li>Packer: <code>getGPULidarNoiseParameterValues(settings?)</code>, writes <code>GPU_LIDAR_NOISE_PARAMETER_LENGTH</code> (11) <code>uint32</code> values.
<ul>
<li>Input port: <code>parameters</code>.</li>
</ul>
</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPULidarNoiseParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>seed</code> (optional)</td>
<td><code>number</code></td>
<td>Full uint32 seed. Defaults to zero.</td>
</tr>
<tr>
<td><code>beamHalfAngleRadians</code> (optional)</td>
<td><code>number</code></td>
<td>Angular radius in radians of the included clean sub-rays. Defaults to zero.</td>
</tr>
<tr>
<td><code>rangeResolution</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum distance from the nearest sample in a group to join that group. Defaults to zero.</td>
</tr>
<tr>
<td><code>rangeSigmaIntercept</code> (optional)</td>
<td><code>number</code></td>
<td>Constant term of range sigma in local length units. Defaults to zero.</td>
</tr>
<tr>
<td><code>rangeSigmaSlope</code> (optional)</td>
<td><code>number</code></td>
<td>Proportional term of range sigma in length units per length unit. Defaults to zero.</td>
</tr>
<tr>
<td><code>intensityScale</code> (optional)</td>
<td><code>number</code></td>
<td>Multiplier of reflectance times incidence cosine over range squared. Zero suppresses returns. Defaults to one.</td>
</tr>
<tr>
<td><code>incidenceDropout</code> (optional)</td>
<td><code>number</code></td>
<td>Dropout strength at grazing incidence, in [0, 1]. Defaults to zero.</td>
</tr>
<tr>
<td><code>reflectanceDropout</code> (optional)</td>
<td><code>number</code></td>
<td>Dropout strength at zero reflectance, in [0, 1]. Defaults to zero.</td>
</tr>
<tr>
<td><code>scannerOrigin</code> (optional)</td>
<td><code>readonly [number, number, number]</code></td>
<td>Common scanner origin for all pulses. Defaults to [0, 0, 0].</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="3d-neighborhoods-normals-and-shape">3D neighborhoods, normals and shape</h2>
<p><code>GPUPointCloudNeighborhoods</code> accepts packed Cartesian <code>float32x3</code> positions. Distances use all
three axes. <code>radius</code> is inclusive; each row excludes itself, while separate duplicate rows count.
<code>capacity</code> is an optional allocation stride of 1–64
(<code>GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY = 64</code>). With <code>Q = queryRows.length</code> when supplied,
otherwise <code>positions.length</code>, allocate <code>indices: uint32[Q * capacity]</code>,
<code>squaredDistances: float32[Q * capacity]</code>, and <code>counts: uint32[Q]</code>.</p>
<p>All three contributors infer omitted capacity from <strong>nonempty logical shapes</strong>, independent of
whether the count values themselves are zero:</p>
<table>
<thead>
<tr>
<th>Contributor</th>
<th>Inferred capacity</th>
<th>Required matching row domain</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPUPointCloudNeighborhoods</code></td>
<td><code>output.indices.length / Q</code></td>
<td>Distances have exactly the same slot count; counts and optional status have <code>Q</code> rows.</td>
</tr>
<tr>
<td><code>GPUPointCloudFeatures</code></td>
<td><code>indices.length / counts.length</code></td>
<td>Each result/status has <code>counts.length</code> queries; covariance has six floats per query. Chunk boundaries and per-chunk slot strides agree.</td>
</tr>
<tr>
<td><code>GPUPointCloudStatisticalFilter</code></td>
<td><code>squaredDistances.length / counts.length</code></td>
<td>Mean distances, validity and optional neighborhood status have <code>counts.length</code> query rows.</td>
</tr>
</tbody>
</table>
<p>The quotient must be an integer in 1–64, and every related view must have its exact required
logical length. For example, three query rows and six slots infer capacity 2; seven slots reject.
For zero query rows, supply an explicit capacity (for example <code>capacity: 1</code> with zero-length row
views); there is no stride to infer from <code>0 / 0</code>. Explicit capacity is checked against the same
shapes and limit. Neighborhood status and feature status stay query aligned even when candidate
positions include extra halo rows.</p>
<p>Neighbors sort by squared distance, breaking exact norm ties by original row ID. Squared distances
have squared Cartesian coordinate units. Missing slots have ID <code>0xffffffff</code> and exact maximum
finite float32 squared-distance word <strong><code>0x7f7fffff</code></strong>; this placeholder is not usable support.
Read only the first <code>min(counts[query], capacity)</code> retained slots, checking the sentinel ID rather
than interpreting a maximum-finite word alone as a neighbor. <code>counts</code> contains the <strong>full radius
support</strong>, so <code>counts > capacity</code> explicitly identifies truncation. A finite radius covering the
cloud gives bounded k-nearest neighbors. Nonfinite points do not participate. This fixed-stride representation is not CSR.</p>
<p><code>strategy: 'serial'</code> is the default. For dense candidate sets, <code>strategy: 'cooperative'</code> assigns
one workgroup to each query, scans candidates across its lanes and merges local nearest-neighbor
lists. Both strategies preserve full support counts, distance/ID ordering, radius boundaries and
status bits, with or without a grid. Cooperative selection uses at most 8,704 bytes of workgroup
storage and adds no global partial-list buffer. It can cost more on sparse queries; compare the
complete grid-and-query workflow before choosing it. Strategy selection is explicit.</p>
<p><code>GPUPointCloudFeatures</code> consumes neighborhood <code>indices</code> and <code>counts</code>, resident <code>positions</code>, and
optional query-aligned <code>neighborhoodStatus</code>; it does not require squared distances.
Allocate <code>normals</code>, <code>eigenvalues</code>, and <code>shapes</code> as <code>float32x3[Q]</code>, and <code>status</code> as <code>uint32[Q]</code>.
Optional <code>covariance: float32[Q * 6]</code> exposes population moments in xx, xy, xz, yy, yz, zz order.
It centers coordinates relative to each query before accumulating population covariance, then
uses the shared symmetric eigensolver with at most eight cyclic sweeps (24 pair rotations) and
relative tolerance 1e-6. The solver returns ascending eigenpairs internally; this contributor keeps
its descending output order and the existing degeneracy thresholds. Eigenvalues are descending. Shape components are
<code>(largest-middle)/largest</code>, <code>(middle-smallest)/largest</code>, and <code>smallest/largest</code>.
Normals are unit vectors toward the supplied <code>viewpoint</code>; without one, z is nonnegative, then y,
then x at exact ties. This is a local orientation convention, not globally consistent orientation.</p>
<p>Feature status is a bitmask: 1 means fewer than three retained neighbors or insufficient spread
in the second principal direction (middle eigenvalue at most 1e-6 of the largest, or largest at
most 1e-30). A planar support with a zero smallest eigenvalue remains usable when its second
principal direction has sufficient spread. Bit 2 means radius support exceeded capacity or
supplied producer truncation; bit 4 means the eigensolver exhausted its bound; bit 8 means
supplied neighborhood status reports invalid or unsupported spatial support. Degenerate
neighborhoods produce a zero normal and zero shape. Use <code>decodeGPUPointCloudFeaturesStatus</code>
to distinguish reported support loss from fit failure.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUPointCloudNeighborhoodsStatus,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUPointCloudFeaturesStatus,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_UNSUPPORTED,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_POINT_CLOUD_FEATURES_STATUS_NOT_CONVERGED,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_POINT_CLOUD_FEATURES_STATUS_INCOMPLETE_SUPPORT,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_POINT_CLOUD_FEATURES_STATUS_DEGENERATE</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> neighborhood</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudNeighborhoodsStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_UNSUPPORTED</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// incompleteSupport true, invalidInput false, truncated false, complete false</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> solveFailure</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudFeaturesStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  GPU_POINT_CLOUD_FEATURES_STATUS_NOT_CONVERGED</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// notConverged true, converged false, supportComplete true, featureComplete false</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> supportLoss</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudFeaturesStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  GPU_POINT_CLOUD_FEATURES_STATUS_INCOMPLETE_SUPPORT</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// notConverged false, converged true, supportComplete false, featureComplete false</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> degenerate</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudFeaturesStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  GPU_POINT_CLOUD_FEATURES_STATUS_DEGENERATE</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// notConverged false, converged false, supportComplete true, featureComplete false</span></span></code></pre>
<p><code>supportComplete</code> means no reported truncation or invalid/unsupported support; it does not
certify a usable fit or detect unreported loss. <code>featureComplete</code> additionally requires a
nondegenerate, converged feature. Spatial certification requires a known-complete point population
or valid <code>supportBounds</code> with neighborhood status propagated into features. Without <code>supportBounds</code>,
a producer can report word zero despite a missing halo neighbor: both <code>supportComplete</code> and
<code>featureComplete</code> can then be true. Wiring status alone does not establish population completeness.</p>
<p><code>notConverged</code> is
only the observed solve-failure bit; a degenerate row does not certify convergence even if that
bit is clear. Neighborhood decoder <code>complete</code> checks all three neighborhood flags.</p>
<p>Both decoders read one word in the neighborhood-query row domain, not the source-position row
domain when <code>queryRows</code> is reordered or partial. For query row <code>r</code> in a typed readback, pass
<code>words.subarray(r, r + 1)</code>; chunked features use the corresponding chunk and local query row.
<code>Uint8Array</code> and <code>ArrayBuffer</code> reads are accepted with whole four-byte words, preserving a byte
subview's offset and length. Missing or partial words are rejected. Neither decoder combines
words from different producers.</p>
<p>Without a <code>grid</code> the search costs O(Q × positions.length × capacity) and uses O(Q × capacity)
output storage; the constructor refuses queries × positions above <code>GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK</code> (2^27) and
asks for a <code>grid</code>. The optional
<code>grid: {origin: [x,y,z], cellSize, dimensions: [width,height,depth]}</code> adds a GPU sorted 3D grid.
The grid bounds are half-open: points outside them do not participate. Grid key sorting, cell offset
construction, candidate search and features stay in the graph and rebuild on each encoding.
The exact distance test and deterministic nearest-ID order are identical to the reference path.
A conservative extra cell around the query protects inclusive boundaries from float32 bin rounding.
Optional neighborhood <code>status: uint32[Q]</code> reports bit 1 for invalid/outside-grid queries, bit 2
for truncation and bit 4 for uncertified support when <code>supportBounds</code> is supplied. Choose grid
bounds that cover the source and any required tile halos.</p>
<p>Indexed work is the GPU sort plus O(cells × log(points)) offset construction and the visited
candidate pairs × capacity; dense/skewed cells can still approach quadratic work. Scratch is
O(points + cells). The octree does not participate in this grid. The opt-in scaled benchmark
measures the complete indexed-neighborhood-plus-features graph rather than the eigensolve alone.</p>
<h2 id="statistical-filtering-and-voxel-averaging">Statistical filtering and voxel averaging</h2>
<p><code>GPUPointCloudStatisticalFilter</code> consumes neighborhood <code>squaredDistances</code> and <code>counts</code>, with
optional <code>capacity</code> inferred from their exact nonempty query-aligned shapes as above.
It writes the mean distance to retained neighbors (<code>-1</code> without support), and a
<code>uint32</code> mask, both in neighborhood-query order. Its threshold is the population mean of supported rows' mean distances plus
<code>standardDeviations</code> (default 2) times their population standard deviation. Zero-support rows are
rejected. Radius truncation remains observable through the input counts. The implementation is
O(Q × capacity) for neighbor means. With <code>neighborhoodStatus</code>, only supported, valid queries
contribute to the population moments; any invalid/unsupported query suppresses the entire mask
and sets optional <code>thresholdComplete</code> to 0. With no evidence, complete support is assumed.
Truncation alone retains nearest-K semantics. A masked minimum reduction supplies a supported
reference distance; centered row and population moments preserve constant distances exactly,
including at <code>standardDeviations: 0</code>. Valid count, centered mean and variance use three published
<code>GPUReduction</code> sums, scaling terms by the valid count before summing. It performs no compaction
or attribute rewriting.
A point exactly at the threshold can classify differently across devices, because the sums are
tree-ordered and the reduction strategy depends on the device.</p>
<p>If neighborhoods use <code>queryRows</code>, scatter the filter's query mask before passing it as SMRF's
source-row <code>mask</code>. For source X coordinates <code>[0,1,10]</code>, <code>queryRows = [2,0,1]</code>, radius 20,
capacity 1 and <code>standardDeviations: 0</code>, nearest distances in query order are <code>[9,1,1]</code>.
Their mean is 11/3, so query validity <code>[0,1,1]</code> must become source validity <code>[1,1,0]</code>:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUTransferMask} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPointCloudSMRF} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPointCloudSMRFProps} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> queryRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// [2,0,1], indices into smrfProps.positions</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> queryValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// filter output.validity: [0,1,1]</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> sourceValidity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// separate three-row output buffer</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> smrfProps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudSMRFProps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// original positions, classes, grid and outputs</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTransferMask</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  id: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'query-inliers-to-source'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, source: queryValidity,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  relation: {layout: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'index'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, targets: queryRows}, target: sourceValidity, mode: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'any'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Clear the legacy spelling when replacing a mask supplied by existing caller props.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudSMRF</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">smrfProps, mask: sourceValidity}));</span></span></code></pre>
<p>The transfer clears the target before scattering. Unqueried source rows remain zero and are
excluded by SMRF, retaining their original classifications. All views must belong to this graph.</p>
<p>The published <code>GPUPointCloudVoxelDownsample</code> (<code>@luma.gl/graph/gpu-pointcloud</code>, 10.0.0-alpha.10)
takes <code>positions</code>, <code>origin</code>, <code>voxelSize</code> and <code>gridSize</code> and writes <code>representatives</code> (the smallest
source row ID per voxel), <code>counts</code> and <code>output</code> (the representative's position). It has no
<code>centroids</code> and no <code>attribute</code> option: an earlier version of this page described both, and they
are not in the published release. Gather sampled attributes using the representative IDs.</p>
<p><code>GPUPointCloudVoxelCentroids</code> provides the coordinate means, counts and representative source
rows consumed by <code>GPUPointCloudVoxelMerge</code>. When using the published downsampler, compute
coordinate means separately. Its <code>output</code> contains selected source positions. Using those
positions as <code>centroids</code> gives a count-weighted mean of representatives. Optional attribute
means and counts are supplied separately. Applications must supply complete neighborhood halos
for tiled filtering. Per-tile statistical thresholds differ from a global-cloud threshold.</p>
<p>The website voxel-merge example and lidar support showcase compute each tile's arithmetic means
with <code>computePointCloudVoxelMeans(ownedPositions, voxelSize, gridSize, origin)</code> from the public
point-cloud entry point. This helper accepts CPU-owned float32 XYZ rows and returns dense float32
voxel means in the same coordinate frame; empty voxels contain zero. The helper rejects trailing
partial XYZ rows and voxel sizes that are not positive and finite after float32 rounding
(including zero, underflow and overflow). The helper also requires three positive safe-integer
grid dimensions, a safe-integer total cell
count below 4,294,967,295, and three origin coordinates finite after float32 rounding, matching
<code>GPUPointCloudVoxelDownsample</code>. Invalid grids and origins are rejected before allocation.
Upload those means separately from the downsampler's selected positions. The merge
consumes GPU counts and representative rows. Feature and change displays retain their status,
suppress unusable measurements, and explicitly label truncated or insufficient support.</p>
<p>Height displays accept status 0 only: unsupported terrain (status 2) is shown as unavailable,
distinct from a supported height of zero. ICP displays show aligned geometry only for status 0
(converged); an exhausted budget or failed fit is labelled and the alignment is hidden. Ground
and SMRF displays exclude every nonzero-status classification from ground counts and colored
point geometry, and report the number of incomplete or unsupported points. The SMRF raster is
explicitly provisional, including its inpainted terrain.</p>
<h2 id="terrain-surfaces-and-height-above-ground">Terrain surfaces and height above ground</h2>
<p><code>GPUPointCloudSurfaces</code> uses a caller-supplied planar grid (<code>origin: [x, y]</code>, <code>cellSize</code>, <code>width</code>,
<code>height</code>) and one <code>uint32</code> classification per point. Cells are row-major with x varying fastest.
The default membership computes the quotient in float32 and uses its half-open cell bounds.
Set <code>grid.cellMembership: 'exact'</code> to compare against the world-space faces of the stored float32
grid. Use the same grid membership and row direction for all point-cloud stages sharing the
raster. Height interpolation weights still use float32. Each cell produces four results.</p>
<ul>
<li><code>terrain</code>: minimum elevation among finite <code>groundClass</code> points (default LAS class 2).</li>
<li><code>surface</code>: maximum elevation among all finite points.</li>
<li><code>canopy</code> is surface minus terrain where both exist and the result fits float32. Canopy overflow
writes zero and leaves the terrain and surface values intact.</li>
<li><code>coverage</code> uses mask <code>1</code> for any point, mask <code>2</code> for classified ground, and mask <code>4</code> for canopy
overflow.</li>
</ul>
<p>Points with an infinite or NaN coordinate are excluded. Every finite float32 elevation is eligible.
Outputs are zero where unsupported, so always consume coverage. After sorting, a parallel
reduction accumulates extrema per cell and publishes one result per cell.</p>
<p>For a raster/terrain handoff, convert both validity and geometry. Surface validity requires
<code>(coverage &#x26; 1) != 0</code>. Terrain validity requires <code>(coverage &#x26; 2) != 0</code>. Canopy validity also
requires <code>(coverage &#x26; 4) == 0</code>. For terrain coverage <code>[1, 3, 7]</code>, the ground validity is
<code>[0, 1, 1]</code>. Keep a ground elevation of zero valid by passing a separate ground-validity buffer
to <code>makeGPURasterBand</code>.</p>
<p>Point-cloud <code>origin</code> is the minimum XY corner. Raster affine origin is the corner of row zero.
A southward 2×2 point-cloud grid with origin <code>[100,200]</code> and cell size 10 needs raster origin
<code>[100,220]</code>, hence affine <code>[10,0,100,0,-10,220]</code>. Passing the point-cloud origin unchanged
would move the raster 20 units south. Northward rows keep origin <code>[100,200]</code> and positive row step.
For the <a href="/luma-contributors/docs/api/splat-analysis#ground-model-composition">classified DTM and splat DSM recipe</a>, use
southward point-cloud rows and the same raster affine. When binning points on exact Y edges, the
southward point-cloud grid assigns y=210 to row 0 and excludes y=220 at the far edge. The north-up
splat grid assigns y=210 to row 1 and includes y=220 in row 0. Cell centres align.</p>
<p>When using classified-ground Surfaces terrain to seed Ground, first derive a separate nonzero
seed mask from <code>(coverage &#x26; GPU_POINT_CLOUD_COVERAGE_GROUND) != 0</code>; occupancy bit 1 alone is
insufficient. The lidar-ground showcase uses this mask and suppresses class-2 classifications
with any nonzero Ground status before the second Surfaces pass. Thus absent seeds and incomplete
morphology support cannot become recovered terrain. A filter deliberately initialized from all
returns can instead prepare an unclassified minimum surface with every point eligible.</p>
<p>The showcase uses a radius-one window on its sparse class-2 seed grid so that some recovered
terrain remains fully supported. Its ground colors and legend distinguish supported acceptance,
supported rejection, provisional incomplete windows, and unsupported/invalid rows. In particular,
<code>groundMask = 1</code> with status 2 is provisional, never accepted ground for the height pipeline.
Surfaces, Ground and Height capture nested grid settings (including a copy of the origin) at construction;
Ground also copies the radii and Height captures interpolation settings. Mutating caller settings
later does not change the declared passes or sampling frame. Buffer contents and explicit runtime
parameter buffers remain the per-frame inputs.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUPointCloudSurfaces, GPUPointCloudHeight, GPU_POINT_CLOUD_COVERAGE_GROUND}</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {PointCloudRasterGrid} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Fragment inputs: caller-owned views, with raster outputs sized width * height.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> grid</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> PointCloudRasterGrid</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x3'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> classifications</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> terrain</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> surface</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> canopy</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> coverage</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> heights</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> heightStatus</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudSurfaces</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, classifications, grid,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {terrain, surface, canopy, coverage}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUPointCloudHeight</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  positions, grid, terrain, coverage,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  coverageBit: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">GPU_POINT_CLOUD_COVERAGE_GROUND</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {heights, status: heightStatus}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}));</span></span></code></pre>
<p><code>GPUPointCloudHeight</code> samples the containing terrain cell and subtracts its elevation from each
point's z. Pass the same caller-owned <code>coverage</code> view as Surfaces' <code>output.coverage</code> and Height's
<code>coverage</code> input, with <code>coverageBit: 2</code> to require classified-ground support; otherwise any
nonzero bit is accepted. Heights remain signed. Status is 0 for a supported sample, 1 for an invalid
or outside point, 2 for unsupported terrain, 3 for a nonfinite interpolated elevation or height
difference, and 4 for a detected precision limit during extreme interpolation. The displayed
lidar pipeline uses ground-only <code>groundSeedCoverage</code> for classification
and <code>coverageBit: 2</code> for height sampling, matching the live scene: coverage word 1 alone cannot
establish ground support. Every invalid result is zero and must be masked by status. The default is <strong>cell-constant raster sampling</strong>; optional bilinear and bounded IDW sampling are described below. Direct nearest-ground and Delaunay interpolation are not provided. Inputs and
outputs retain the caller's units and vertical datum; no datum transform is performed.</p>
<h2 id="progressive-morphological-ground-classification">Progressive morphological ground classification</h2>
<p><code>GPUPointCloudGround</code> consumes an <strong>unclassified cell-minimum surface</strong>, its nonzero coverage,
original point positions and original classifications. Use <code>GPUPointCloudSurfaces</code> with an
all-equal classification input and that value as <code>groundClass</code> to prepare such a minimum surface.
<code>radii</code> is a strictly increasing array of 1–32 cell radii. Each stage opens the original minimum
surface using square erosion then dilation, and rejects points whose elevation above the opening
exceeds <code>min(maximumThreshold, initialThreshold + slope * cellSize * radiusIncrement)</code>, where
<code>radiusIncrement</code> is <code>radii[k] - radii[k - 1]</code> and the first stage uses <code>radii[0]</code>.
A point rejected at an earlier stage stays rejected. Negative residuals remain ground candidates.</p>
<p>This threshold is a convention of this class, not equation 7 of Zhang et al. (2003). Zhang uses
<code>initialThreshold</code> alone while the window is at most 3 cells wide, and
<code>initialThreshold + slope * (w[k] - w[k - 1]) * cellSize</code> afterwards, with the full window width
<code>w = 2 * radius + 1</code>. So the first stage here already adds <code>slope * cellSize * radii[0]</code>, and at
later stages the same <code>slope</code> is half as permissive, because a radius increment is half a
window-width increment: pass twice the slope to match Zhang's later stages. With <code>radii: [1, 2]</code>,
<code>cellSize: 1</code>, <code>slope: 0.1</code> and <code>initialThreshold: 0.2</code> the thresholds here are 0.3 and 0.3;
Zhang's are 0.2 and 0.4. No PCL or PDAL <code>filters.pmf</code> fixture pins this class.</p>
<p>The output <code>groundMask</code> identifies survivors. <code>outputClassifications</code> sets survivors to LAS ground
class 2, changes rejected former ground points to unclassified class 1, and retains other rejected
classes. The original classification input is never changed. Status bit 1 means outside/unsupported;
bit 2 means incomplete morphological support, including holes or grid edges. Incomplete windows
still use available samples; treat the flag according to the application's edge policy. The
algorithm is a documented progressive square-window morphological filter, <strong>not PDAL SMRF parity</strong>.
SMRF slope/scalar/cut semantics, hole filling, automatic cell sizing, and authoritative ground truth
are outside this implementation. Work is O(cells × sum(windowArea) + points × stages).</p>
<h2 id="simple-morphological-filtering-smrf">Simple morphological filtering (SMRF)</h2>
<p><code>GPUPointCloudSMRF</code> separately implements the SMRF stages described by
<a href="https://github.com/PDAL/PDAL/blob/2.8.4/filters/SMRFilter.cpp">PDAL 2.8.4 SMRFilter</a>, using
<a href="https://github.com/PDAL/PDAL/blob/2.8.4/pdal/private/MathUtils.hpp">PDAL's diamond morphology and finite differences</a>.
It accepts <code>positions</code>, original <code>classifications</code>, optional source-row <code>mask</code>, and a caller-owned
grid. See the query-to-source scatter example for constructing the mask.
For the PDAL grid alignment, use the selected cloud's minimum XY as origin, <code>cellSize</code> as PDAL's
<code>cell</code>, and <code>floor(extent / cellSize) + 1</code> dimensions. Dimensions must be at least 2 × 2.</p>
<p>The parameters preserve SMRF meanings: <code>slope</code> defaults to 0.15; <code>scalar</code> to 1.25; <code>threshold</code> to
0.5; <code>window</code> to 18 times <code>cellSize</code>; and <code>cut</code> to zero. <code>window</code> is a physical radius, converted
with <code>ceil(window / cellSize)</code>, bounded to 64 cells. Nonzero <code>cut</code> is physical net spacing, rounded
up to at most 32 cells. Unlike the square-window PMF above, this operation:</p>
<ol>
<li>Rasterizes selected points to cell minima and fills empty cells from eight nearest valid cells.</li>
<li>Detects low outlier cells by opening the inverted surface with a one-cell diamond and a 5 × cell
elevation threshold.</li>
<li>Optionally cuts a grid net using a diamond opening of radius twice the net spacing.</li>
<li>Erodes progressively by one cell and dilates to each radius. It flags differences from the
<strong>previous opening</strong> above <code>slope * cellSize * radius</code>.</li>
<li>Removes object, low-outlier and net cells, then fills the provisional DEM from eight nearest
remaining cells.</li>
<li>Computes central interior and one-sided edge gradients, and accepts absolute point-to-DEM
residuals up to <code>threshold + scalar * gradientMagnitude</code>.</li>
</ol>
<p>Allocate <code>groundSurface: float32[width * height]</code>, <code>groundMask: uint32[N]</code>,
<code>outputClassifications: uint32[N]</code>, and <code>status: uint32[N]</code>. <code>groundClass</code> defaults to 2 and
<code>otherClass</code> to 1. <code>onlyGround: true</code> preserves rejected original classes. Original input classes
are always retained separately. Rows with zero in the resolved <code>mask</code> preserve their original class and never
contribute to the terrain; construct this mask explicitly for return-number, class-bit and ignored
range policies. No LAS return inference or implicit point deletion occurs.</p>
<p>Status is 0 for supported interior samples, 1 for invalid/outside points, 2 when no terrain anchors
survive, 4 for excluded rows, and 8 for inpainted/edge-supported results. Code 8 still has a valid
classification under clipped-window semantics; it exposes the support limitation. Unsupported
results retain original classifications and have zero ground masks and zero terrain. This is a
classification estimate, not a claim of universal ground truth.</p>
<p>Eight-neighbor fill ties use column-major source-cell order deterministically. PDAL's KD-tree tie
ordering is not a portable public contract; equally distant cutoff ties may select different
anchors. The independent SciPy oracle covers holes, low outliers, slope scaling, scalar zero and
net cutting. Its checked-in generator optionally invokes the actual PDAL CLI for differential
classifications. Arithmetic is float32, so threshold-boundary decisions can differ from PDAL's
double-precision implementation. Inpainting expands square rings and stops only after visiting every
cell capable of beating or tying the eighth distance. It is exact and remains quadratic for large
unsupported regions. Completely anchorless grids are detected once and bypass searching.
Diamond morphology uses <code>GPURasterErosion</code> and <code>GPURasterDilation</code> (<code>@luma.gl/graph/gpu-raster</code>)
with the <code>'cross'</code> structuring element, a <code>'nodata'</code> border and the <code>'ignore'</code> policy, so cells
outside the grid do not take part. Each pass covers a radius of one cell. Repeating that pass
forms the larger clipped diamond exactly. A headless spec compares the windows with a full
diamond scan for radii 1 to 37. Cell minima use a sorted index. Provide full halos for tiled use
to reproduce the untiled classification.</p>
<h2 id="bounded-rigid-registration">Bounded rigid registration</h2>
<p><code>GPUPointCloudICP</code> estimates a source-to-target rigid transform and defaults to point-to-point ICP.
See <a href="#generalized-icp">Generalized ICP</a> for covariance-weighted alignment.
In point-to-point mode, a caller
may supply a column-major rigid <code>initialTransform</code>; identity is the default. Every iteration finds
exact nearest targets within inclusive <code>maximumDistance</code>, accumulates centered correspondences,
and solves Horn's quaternion system using the shared symmetric eigensolver with at most eight
cyclic sweeps (48 pair rotations) and relative tolerance 1e-6. The largest ascending eigenpair
supplies the quaternion; the existing eigenvalue-gap degeneracy check and status codes remain. Optional <code>robust: {method: 'huber' | 'tukey', scale}</code> applies distance-based iteratively reweighted least squares. Tukey rejects residuals at or above its scale; Huber downweights them. Reflection and scale are not estimated.</p>
<p>Allocate <code>transform: float32[16]</code>, <code>history: float32x3[maximumIterations]</code>, <code>inlierMask: uint32[sourceCount]</code>,
and <code>status: uint32[1]</code>. Set the construction budget with <code>maximumIterations</code> (1–100 inclusive,
default 20). History must have exactly that many rows. The Kepler <code>pointcloud-icp</code> host binding
defaults to 10 and accepts 1–30, using the same resolved budget for execution and history.
Iterations are emitted as graph passes;
there is no intermediate host readback. The GPU freezes updates after convergence or failure.
History records pre-update support, RMSE, and translation step length. Final inlier flags are
recomputed using the returned transform. A zero-support RMSE of zero is <strong>not</strong> success: inspect
status (0 converged, 1 budget exhausted, 2 insufficient matches, 3 underdetermined rotation,
4 eigensolve exhaustion). Convergence requires both translation and rotation-column change below
their respective tolerances (default <code>1e-5</code>). Frozen history entries repeat the current residual
with zero step.</p>
<p>Without <code>targetGrid</code>, correspondence work is O(iterations × sourceCount × targetCount). Supply
<code>targetGrid.origin</code> and <code>targetGrid.dimensions</code> as populated three-entry XYZ tuples. The target is
indexed once per encoding and every iteration searches intersecting cells. Target rows outside the
half-open grid are excluded, so supply a grid covering the full intended target. Both routes refine
distances near the inclusive cutoff and when squared distances are close. When coordinate or
displacement exponents span at least 24 steps or include a subnormal, the refinement compares
integer squared norms to preserve small displacements. Ties after refinement retain the lowest
target row ID.
Stable weighted moments are computed in 256-row blocks and merged before the small transform
solve. Independent scans can be represented by independent operations. Poor initialization,
partial overlap, repeated structures or high outlier rates can lead to local minima. Use the
optional <a href="#trimmed-icp-and-coarse-initialization">trimmed objective and coarse initializer</a> for
fixed source overlap or a bounded pose search.</p>
<h3 id="local-origin-and-work-limits">Local origin and work limits</h3>
<p>Positions are float32. At projected magnitudes near 1e6 m the float32 spacing is about 0.06 m, which
destroys millimetre registration. Recenter on the CPU with a shared float64 origin: call
<code>getPointCloudLocalOrigin(positions)</code>, upload <code>makePointCloudLocalPositions(positions, origin)</code> for the source,
target, cores and any <code>targetGrid</code>, and pass the same <code>origin</code> to <code>GPUPointCloudICP</code>. The GPU runs in the
local frame; <code>initialTransform</code> stays absolute and is converted for you. The published <code>transform</code> is in the
local frame. Convert a readback with <code>icp.getAbsoluteTransform(transform)</code>, which uses the origin
captured at construction. <code>getPointCloudAbsoluteTransform</code> and <code>getPointCloudLocalTransform</code> also
convert between frames given an explicit origin. Every cloud in a registration or comparison must
use the same origin. <code>GPUPointCloudChange</code> consumes local-frame clouds and an ICP transform in
that frame.</p>
<p>The origin bounds use only points whose three coordinates are finite. For an audit count, call
<code>getPointCloudLocalOriginSummary(positions)</code> to obtain <code>{origin, skippedPointCount}</code>; a point with
any non-finite coordinate counts once and contributes none of its axes to the bounds. Empty or
all-invalid clouds return <code>[0, 0, 0]</code>. Both origin helpers and <code>makePointCloudLocalPositions</code> reject
a trailing partial XYZ triple. Recentering preserves invalid rows and row order; only originally
invalid points remain invalid when finite local coordinates fit float32.</p>
<p>Without <code>targetGrid</code>, <code>GPUPointCloudICP</code> refuses <code>sourceCount * targetCount</code> above
<code>GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK</code> (2^27, about 11,585 by 11,585) and asks for <code>targetGrid</code>.
<code>GPUPointCloudChange</code> does the same for <code>coreCount * (referenceCount + comparisonCount)</code> and asks for
<code>grid</code>; <code>GPUPointCloudNeighborhoods</code> does the same for <code>queryCount * positionCount</code>. With a grid there
is no cap on the pair count, because the work follows the points near each query. With
<code>samplingCovariance</code> each cloud is also limited to 32768 points because the in-cylinder correlation
sum is quadratic. Subsample or tile larger inputs.</p>
<p>How the limit was chosen: the largest unindexed run in the tests and the website is 5,000 by 5,000
points (25 million pairs, the feature-extraction page), and the largest kernel-audit case is 4,096
squared (16.8 million). 2^27 is about five to eight times those, so no existing run changes.</p>
<h2 id="surface-change-and-confidence">Surface change and confidence</h2>
<p><code>GPUPointCloudChange</code> requires explicit alignment. With <code>alignment: 'already-aligned'</code>, the caller
certifies that reference, comparison, core points and normals share a coordinate frame. Alternatively
<code>alignment: {transform}</code> applies a resident column-major comparison-to-reference rigid transform
in a GPU graph pass. An ICP operation with comparison as source and reference as target can supply
this view directly; the caller must inspect/accept its convergence status. No alignment is guessed. Each core
uses its normalized oriented normal and a cylinder with inclusive <code>radius</code> and <code>halfDepth</code>.
All finite points in the cylinder contribute, without truncation. <code>radius</code> and <code>halfDepth</code> use
the input Cartesian coordinate units. <code>halfDepth</code> must be positive and finite after float32
rounding; a positive double such as <code>1e-100</code> rounds to zero and is rejected.</p>
<p><code>counts: uint32[coreCount * 2]</code> contains paired reference/comparison sample support. <code>changes</code> and
<code>roughness</code> are <code>float32x3[coreCount]</code>. Changes contain signed comparison-minus-reference mean
normal distance and its lower/upper confidence bounds (95% by default). Roughness contains the two
sample standard deviations and the detection limit. For the default independent-sample, linear
uncertainty model without registration covariance, the detection limit is:</p>
<p><code>confidenceMultiplier * (sqrt(referenceVariance/referenceCount + comparisonVariance/comparisonCount) + registrationError)</code>.</p>
<p><code>confidenceMultiplier</code> defaults to 1.96 for a two-sided 95% Gaussian interval; a different supplied
multiplier changes the confidence bounds. It is dimensionless and must remain positive and
finite after float32 rounding in both the constructor and host packer (<code>1e-100</code> is rejected as
rounded zero). With displacement +2, zero sampling variance and
<code>registrationError: 1</code>, multiplier 1 gives bounds <code>[1,3]</code>, while the default 1.96 gives <code>[0.04,3.96]</code>.</p>
<p>Registration uncertainty is nonnegative, defaults to zero, and has coordinate units. Reversing
normal orientation reverses the signed change. <code>minimumSupport</code> defaults to 3 and must be at least
2. Use <code>decodeGPUPointCloudChangeStatus</code> for the independent base outcome and <code>gridIncomplete</code>
flag, and <code>decodeGPUPointCloudChangeRow</code> for displacement, interval, roughness, detection limit and
paired counts; the contributor reference above shows typed and offset-aware byte readbacks.
Base code 0 is valid, 1 is an invalid core/normal, 2 is insufficient support, and 3 is nonfinite
accumulated uncertainty or confidence endpoints. The independent incomplete-grid flag can accompany
a published valid measurement (raw word 256); it does not change the base outcome. Invalid result
values stay zero and must be masked; support counts remain available. This M3C2-style estimator uses caller-selected
projection scales and independent-sample Gaussian intervals by default. Compose <code>GPUPointCloudNormalScale</code> below for automatic normal-scale selection. Optional known spatial covariance is described below. Work is O(coreCount × totalCloudPoints) without <code>grid</code> and O(coreCount × points in the cells the cylinder touches) with it.</p>
<h2 id="numerical-evidence-and-current-limits">Numerical evidence and current limits</h2>
<p>The numerical browser suite checks translated tilted planes against NumPy 2.2.6 <code>eigh</code> fixtures,
rigid registration against independent NumPy SVD Kabsch, analytic signed surface change/roughness,
3D-only neighbor separation, truncation and ties, collinear degeneracy, distinct samples/centroids,
statistical outliers, signed HAG, missing coverage, morphological edge support and no-match failure.
The fixture generator is checked in beside the tests. All kernels use baseline float32 arithmetic:
choose a local coordinate origin and scale that avoids distance/covariance overflow. No CPU fallback,
implicit concatenation, or hidden data-dependent readback is used. The opt-in benchmark records full indexed-pipeline timing phases, storage limits and scratch memory.
PDAL differential fixture coverage is recorded explicitly by the SMRF generator; these contracts do not establish PDAL
algorithm equivalence or global streaming/partition equivalence.</p>
<h3 id="measured-indexed-neighborhood-and-feature-scope">Measured indexed-neighborhood and feature scope</h3>
<p>The October 23, 2026 native Apple WebGPU run completed the entire sorted 3D index rebuild,
nearest-eight radius query and feature graph at all four tested sizes. Radius was 1.5 on a unit
Cartesian lattice, with cell size 1. Each warm number below is the median of three full
encode/submit/queue-fence measurements; it includes host overhead and is not an isolated GPU timestamp.</p>
<table>
<thead>
<tr>
<th>Points</th>
<th>Allocate/upload</th>
<th>Graph compile</th>
<th>Cold encode/execute</th>
<th>Warm resident median</th>
<th>Physical scratch</th>
<th>Input + output + scratch</th>
</tr>
</thead>
<tbody>
<tr>
<td>1,000</td>
<td>1.7 ms</td>
<td>1.6 ms</td>
<td>153.7 ms</td>
<td>5.1 ms</td>
<td>20,068 bytes</td>
<td>140,068 bytes</td>
</tr>
<tr>
<td>10,000</td>
<td>1.4 ms</td>
<td>0.9 ms</td>
<td>151.8 ms</td>
<td>3.2 ms</td>
<td>202,916 bytes</td>
<td>1,402,916 bytes</td>
</tr>
<tr>
<td>100,000</td>
<td>7.0 ms</td>
<td>1.1 ms</td>
<td>151.9 ms</td>
<td>3.2 ms</td>
<td>2,018,448 bytes</td>
<td>14,018,448 bytes</td>
</tr>
<tr>
<td>1,000,000</td>
<td>65.3 ms</td>
<td>1.1 ms</td>
<td>167.9 ms</td>
<td>19.1 ms</td>
<td>20,031,424 bytes</td>
<td>140,031,424 bytes</td>
</tr>
</tbody>
</table>
<p>Cold execution includes lazy pipeline creation. Two four-byte result reads cost 0.7–4.1 ms after
the resident samples. Graphs used 28 nodes for the two smaller sizes and 44 for the two larger sizes;
each measurement made four submissions. The million-point case used 108 MB of output and 12 MB of
input; its largest output binding was 32 MB. The native device advertised approximately 4 GiB
storage-binding/buffer limits, though these individual outputs fit the baseline 128 MiB binding limit.</p>
<p><strong>Which path these numbers measured.</strong> The neighborhood run used the indexed path: the benchmark
passes <code>grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [side, side, side]}</code>
(<code>gpu-pointcloud-benchmark.spec.ts</code>). It did not measure the default path without a grid, which tests
every point for every query and is now refused above 2^27 pairs. The advanced table below used
<code>targetGrid</code> for ICP, and for SMRF a grid capped at 256 by 256 cells with <code>window: 4</code> (the default
window is 18 cells), so its cost follows the raster and the window, not the point count. No
one-million-point measurement of the unindexed path, of <code>GPUPointCloudChange</code> or of <code>grid</code>-indexed
change exists.</p>
<p>These numbers establish this lattice workload and device only. Dense coincident points, highly
uneven cells, larger capacities, wide radii, and other GPUs can behave differently. The scaled
canary checks known first-point support and numerical status; the separate numerical suites compare
full small-case outputs to independent NumPy/SciPy and all-pairs references. Raw timing samples,
device metadata, phase definitions and invocation are recorded in
<code>dev-docs/evidence/pointcloud-coverage-2026-10-23.json</code> in the repository.</p>
<h2 id="owned-rows-halos-and-explicit-partition-merges">Owned rows, halos and explicit partition merges</h2>
<p><code>GPUPointCloudNeighborhoods.queryRows</code> selects owned query rows while <code>positions</code> contains both
owned and halo points. Output row order follows <code>queryRows</code>; neighbor IDs always index the supplied
local position view, so callers retain the local-to-global mapping. Invalid query IDs set status
bit 1. <code>supportBounds</code> certifies the extent whose point population is complete; bit 4 marks a
query whose radius exceeds any coordinate margin to that extent. On every axis, certification
requires both <code>query - minimum >= radius</code> and <code>maximum - query >= radius</code>; equality is supported.
These comparisons use the represented float32 coordinates and radius, with refined margin
subtraction near the boundary, on static and runtime parameter routes. Do not certify using
rounded <code>query ± radius</code> endpoints: at X=2^24, a lower bound equal to X and radius 0.5 can round
<code>X - radius</code> back to X, but its zero lower margin is still unsupported. Translation does not
create halo space.</p>
<p>Without <code>supportBounds</code>, bit 4 cannot diagnose missing halo support. Truncation remains bit 2;
full counts over supplied candidates cannot count omitted halo points. Status bits combine.
Supply halos at least as wide as the query radius, keep grid and certified support extents
consistent, and compare only owned outputs when stitching tiles. The operator cannot detect an
omitted point inside a falsely certified extent.</p>
<p><code>GPUPointCloudFeatures</code> accepts a neighborhood row count independent of the number of candidate
positions, so owned-row neighborhoods compose directly. Covariance is centered on each
neighborhood; viewpoint orientation uses its centroid. Pass query-aligned producer status as
<code>neighborhoodStatus</code> to features and statistical filtering, as in the ownership example above.
Features translate invalid/unsupported producer flags to feature support bit 8; feature solve
bit 4 and neighborhood unsupported bit 4 are different layouts. Never OR the raw words.
Truncation (bit 2) remains distinct from uncertified spatial support. Filtering excludes
invalid/unsupported queries from its moments and suppresses every classification with
<code>thresholdComplete = 0</code> if any occur. Reading status only after filtering cannot repair a
threshold computed without that evidence. Omitting evidence assumes complete spatial support.</p>
<p>For chunked features, <code>indices</code>, <code>counts</code>, optional <code>neighborhoodStatus</code>, and every output must
have matching query correspondence and chunk boundaries, with <code>capacity</code> indices per query
and six covariance values per query when requested. Keep resident <code>positions</code> packed. The
filter accepts packed views: supply matching packed distances, counts and status, or run a
separate filter per packed part, accepting that each part then has its own threshold. Scatter
query rows to source rows only when a downstream consumer needs source alignment, such as
SMRF's <code>mask</code>; features and filtering consume query-aligned evidence directly.</p>
<p>The <code>attribute</code> of <code>GPUPointCloudVoxelMerge</code> accepts matching float32 scalar or x2/x3/x4 means for
the parts and the merged output. Its finite-support count is separate from the geometric
population. Count only vectors whose components are all finite. Construction checks the required
views and their formats for packed and chunked inputs. The merge is linear in voxels times parts.</p>
<p><code>GPUPointCloudVoxelMerge</code> combines counts, centroids, minimum global representative IDs and
optional vector means from aligned per-grid reductions. Every part declares <code>sourceRowOffset</code>,
and the caller certifies <code>partitionPolicy: 'disjoint-owned-rows'</code>. Exclude halo replicas before
voxel reduction. Geometric and attribute means use their own population weights. For components
near the float32 limit, the merge keeps the result within the range of the finite part means.
Status bit 1 reports uint32 population overflow and bit 2 reports representative-ID overflow.
Reject flagged cells. Floating-point merge order can affect the last bits. Gather sampled
positions from the returned global representative IDs through the caller's global source mapping.</p>
<h2 id="interpolated-height-sampling">Interpolated height sampling</h2>
<p><code>GPUPointCloudHeight.interpolation</code> defaults to the containing cell. <code>{method: 'bilinear'}</code> interpolates cell-centre samples and requires every positive-weight corner to be finite and covered; it does not extrapolate across the grid edge. <code>{method: 'idw', radius, power, minimumSupport}</code> samples supported cell centres inside an inclusive physical radius, with power default 2, minimumSupport default 1 and radius at most 64 cells. An exact supported centre is reproduced even when its other neighbors are missing. IDW fills a query's missing terrain support, not the input raster. Both modes preserve negative heights and return status 2 if their declared support is unavailable. Status 3 reports a nonfinite interpolated elevation or height difference and leaves the output zero, including overflow from finite input values. Their parameters are the interpolation provenance; all heights retain the input vertical datum. Datum conversion, direct Delaunay ground interpolation and automatic extrapolation are separate operations.</p>
<p>Status 4 writes zero height when scaled IDW over nonconstant terrain loses the previous total
during rescaling or loses either positive addend when combining weights. For scaled bilinear
interpolation, status 4 covers a residual less than one float32 endpoint ULP (<code>2^104</code>) from zero
when the support spans both signs and includes a nonzero elevation smaller than that ULP.</p>
<p>Bilinear and IDW accumulation switch to half-scale units when a contributing terrain elevation
exceeds half the finite float32 maximum in magnitude. A finite scaled interpolated elevation is
clamped to the scaled support range before restoring the original units. The final height
difference still uses float32 and can overflow with status 3. The
<code>GPU_POINT_CLOUD_HEIGHT_STATUS_PRECISION_LIMIT</code> checks can withhold a mathematically
representable height. Other extreme results remain subject to float32 rounding and cancellation.</p>
<h2 id="point-to-plane-registration">Point-to-plane registration</h2>
<p>Set <code>metric: 'point-to-plane'</code> and supply target-row <code>targetNormals</code>. Nearest correspondence still uses Euclidean distance; the update minimizes weighted normal residuals through a six-parameter Gauss–Newton system. Normals are normalized, zero/nonfinite normals do not contribute, and the final mask includes normal validity. Six independent constraints and a full-rank system are required. The moments are taken about the centroid of the matched source points (256-row blocks, each about its own centre, moved to the common centroid before the solve), and the normal matrix is scaled to a unit diagonal before elimination, so the rank test does not depend on the coordinate unit or on how far the cloud lies from the origin: a room corner 500 m from the origin, a scene 10 km across and a scene in millimetres all solve. A pivot at or below 1e-5 of that scaled matrix is rank loss. Rank-deficient configurations, including an isolated flat plane, return status 3 rather than an arbitrary translation/rotation. The rotational increment uses Rodrigues' formula about the centroid and is composed back into the transform about the origin; the history's translation step is the change of that origin-frame translation, as in point-to-point mode. Float32 coordinates still limit the result to their own spacing, so use <code>origin</code> for large projected coordinates. History RMSE is the normal residual for this mode, versus Euclidean residual for point-to-point. Both remain local algorithms whose initialization matters.</p>
<h2 id="declared-uncertainty-models">Declared uncertainty models</h2>
<p><code>registrationCovariance: [xx,xy,xz,yy,yz,zz]</code> supplies positive-semidefinite translation covariance in the aligned frame. Each core projects it along its oriented normal. Its projected variance is added to <code>registrationError²</code>. The default <code>uncertaintyCombination: 'linear'</code> retains the M3C2-style addition of sampling and registration standard errors. <code>'quadrature'</code> combines their independent variances. <code>confidenceMultiplier</code> defaults to 1.96 and explicitly sets the two-sided Gaussian quantile.</p>
<p>Optional <code>samplingCovariance: {referenceVariance, comparisonVariance, correlationLength}</code> uses a supplied Gaussian measurement-error model, <code>Cov(i,j) = variance × exp(-distance(i,j)² / (2 × correlationLength²))</code>. The mean variance is the exact within-cylinder double covariance sum divided by support squared. These supplied normal-direction variances are distinct from observed roughness; the GPU contributor does not estimate a covariance model from the sample. The explicit CPU helper <code>fitPointCloudSamplingCovariance</code> below fits detrended residuals. The two clouds are assumed independent. This mode costs O(cores × cloudPoints²), targets bounded supports, and is tested against independent SciPy distance-matrix integration. It is not a correction for an unknown correlation process.</p>
<p>Above 4,096 points of support in an epoch, both traversal orders reduce per-point correlations
in bounded blocks so unit contributions keep accumulating beyond the float32 exact integer range.
When the variance-times-correlation product risks overflow, the kernel divides by support squared
before multiplying by the supplied variance. Large finite variances are scaled before addition
and square root so a detection limit can remain finite even when the variance sum exceeds
float32 range.</p>
<h2 id="actual-external-references-and-advanced-scaling">Actual external references and advanced scaling</h2>
<p>The pinned generators now execute PDAL 2.8.4 directly. Four SMRF fixtures (holes, low outliers, slope sensitivity, scalar zero and net cutting) agree on every classification. Planar normals agree with PDAL <code>filters.normal</code>; that fixture uses PDAL's self-inclusive support and compares orientation only, not covariance eigenvalues across differing supports. Point-to-point ICP agrees with PDAL's composed source-to-target matrix, including its centroid adjustment. Outlier classifications agree on a separated-cluster fixture; PDAL uses sample standard deviation while this API explicitly uses population standard deviation, so exact threshold parity is not claimed. Raster HAG agrees with <code>hag_nn(count=1)</code> where queries share ground samples' cell-centre XY, including negative heights; this is not general nearest-ground interpolation parity. <code>pdal-pointcloud.json</code> and <code>smrf.json</code> retain the version and actual reference outputs. Independent NumPy/SciPy fixtures still check covariance, interpolation and uncertainty conventions.</p>
<p>The advanced native Apple WebGPU measurements rebuild their indexes every encoding. ICP ran with <code>targetGrid</code> and SMRF with a 256 by 256 grid and <code>window: 4</code> (see the note above); neither measures the default window or an unindexed search. Warm values are medians of three full encode/submit/queue-fence wall measurements, including host overhead. No individual binding exceeds 128 MiB.</p>
<table>
<thead>
<tr>
<th>Workload</th>
<th>10,000 points</th>
<th>100,000 points</th>
<th>1,000,000 points</th>
</tr>
</thead>
<tbody>
<tr>
<td>SMRF, window4, small raised objects, maximum256×256 cells</td>
<td>3.1ms</td>
<td>4.6ms</td>
<td>12.8ms</td>
</tr>
<tr>
<td>Indexed point-to-point ICP, four iterations, Huber weights</td>
<td>4.7ms</td>
<td>6.4ms</td>
<td>27.6ms</td>
</tr>
<tr>
<td>Coincident cloud,64 owned exact queries, nearest4 plus full counts</td>
<td>5.0ms</td>
<td>43.9ms</td>
<td>439.4ms</td>
</tr>
</tbody>
</table>
<p>The skew test deliberately exposes occupancy-dependent cost: it does not establish that querying every point in a million-point coincident cloud is practical. SMRF evidence covers the stated grid/window/object pattern, not every sparse-hole morphology. ICP evidence checks known rigid translation and status; the small numerical cases separately cover rotation, outliers, point-to-plane rank loss and invalid support. Raw records, native device limits, cold timings, readback timing, scratch memory and exact workload definitions are in <code>dev-docs/evidence/pointcloud-advanced-2026-10-23.json</code>.</p>
<p>The executed PDAL 2.8.4 and isolated 2.9.0/2.9.2 cores did not include <code>filters.m3c2</code>. The attempted 2.10.2 core required a newer GDAL ABI unavailable in the isolated reference environment. Temporary reference installations were removed after fixture generation to reclaim disk space; the pinned generators and outputs remain in the repository. M3C2 known correlated-noise fixtures use independent NumPy/SciPy references. A separate executed
GPU comparison now covers the actual upstream PDAL M3C2 golden fixture, without claiming a local
PDAL binary execution: tree <code>0e64af327cba0a4c54e501db0d61b62390b69a79</code>,
<code>M3C2FilterTest.cpp</code> / <code>verifyPoints</code>, two Autzen BMX LAS epochs (829 and 687 points), normal radius
1.390432, cylinder radius 2.890432 and half-depth 5.5. All 91 golden rows having at least two
samples in both epochs pass signed-distance error below 0.01 coordinate units and exact support
counts. The remaining 12 rows have no reported reference solution and are explicitly listed;
they do not establish GPU behavior outside its minimum sample-variance support contract.</p>
<p>The caller-supplied normals are independently prepared with NumPy 2.2.6 eigendecomposition of
reference neighbors at the upstream radius and oriented upward. Coordinates are recentered before
f32 upload. Core row zero runs separately with the first source point omitted, reproducing PDAL's
explicit first-point exclusion. PDAL reports population standard deviations; the GPU reports
sample standard deviations. Converting the GPU values back to the population convention agrees
with the rounded golden roughness and detection limits within 0.002 coordinate units, and all
significance classifications agree. This is explicit convention-aware comparison, not identical
uncertainty APIs or automatic normal-scale selection. The repository fixture record at <code>modules/analysis/test/oracles/upstream-golden/README.md</code>
retains unmodified source data, expected outputs, filter/test sources, copyright/license and SHA-256
hashes. Two GPU batches and three provenance-integrity node tests passed.</p>
<h2 id="gpupointcloudnormalscale"><code>GPUPointCloudNormalScale</code></h2>
<p>Minimum population plane roughness over supplied radii, excluding the query itself. Each scale uses
four compute stages plus parameter uploads, with at most 32 scales. Truncated scales are rejected;
grid coverage must include intended support.</p>
<p><code>GPUPointCloudNormalScale</code> selects the minimum-roughness plane over 1–32 supplied spherical
<code>radii</code>. Radii are strictly increasing <strong>radii</strong>, in local Cartesian coordinate units;
CloudCompare's UI normal scale uses diameters. Construction captures the radii and search grid.
The selection rule is the smallest population covariance eigenvalue (squared orthogonal
roughness), with exact ties resolved by the smaller radius.
This implements the minimum-roughness option, not Brodu–Lague dimensionality classification.
See the <a href="https://www.cloudcompare.org/doc/wiki/index.php/PluginM3C2">CloudCompare M3C2 multiscale description</a>.</p>
<p>Supply <code>positions: float32x3</code>, optional owned <code>queryRows: uint32</code>, <code>capacity</code> (3–64), and
<code>parameters: float32[5]</code> packed by <code>getGPUPointCloudNormalScaleParameterValues</code>. The settings
<code>minimumSupport</code> (3–64, default 3) and <code>viewpoint</code> are per-frame; support above capacity gives
no usable scale. Each query excludes its own source row; other coincident
rows remain separate samples. <code>viewpoint</code> orients from each core toward a sensor, otherwise normals face positive
z (then y, then x). <code>spatialContext</code> defaults to native planar Cartesian coordinates; geographic
coordinates are refused. Recenter large absolute coordinates before upload.</p>
<p>Caller-owned outputs have one row per query: <code>normals: float32x3</code>, <code>normalScales: float32</code>
(selected radius), <code>normalVariances: float32</code> (squared population roughness), <code>status: uint32</code>.
Use the exported flag names and <code>decodeGPUPointCloudNormalScaleStatus</code>:</p>
<table>
<thead>
<tr>
<th>Flag</th>
<th>Value</th>
<th>Meaning in this query's scale search</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_NO_USABLE_SCALE</code></td>
<td>1</td>
<td>No scale produced a usable normal; every other output is zero.</td>
</tr>
<tr>
<td><code>GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_CANDIDATE_OVERFLOW</code></td>
<td>2</td>
<td>At least one scale exceeded candidate capacity.</td>
</tr>
<tr>
<td><code>GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_EIGENSOLVE_EXHAUSTED</code></td>
<td>4</td>
<td>At least one scale exhausted its eigensolve budget.</td>
</tr>
</tbody>
</table>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  decodeGPUPointCloudNormalScaleStatus,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_NO_USABLE_SCALE,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_CANDIDATE_OVERFLOW,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_EIGENSOLVE_EXHAUSTED</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/pointcloud-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> rejectedCandidates</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudNormalScaleStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(Uint32Array.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_CANDIDATE_OVERFLOW</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> |</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_EIGENSOLVE_EXHAUSTED</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">));</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// word 6, noUsableScale false: a normal was selected at another eligible scale.</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// candidateOverflow true, eigensolveExhausted true: preserve these rejected-scale diagnostics.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> noNormal</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> decodeGPUPointCloudNormalScaleStatus</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">  GPU_POINT_CLOUD_NORMAL_SCALE_STATUS_NO_USABLE_SCALE</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">); </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// word 1, noUsableScale true, other flags false</span></span></code></pre>
<p>This is a third layout: its bit 4 records exhaustion at <strong>any</strong> scale for a query, versus feature
bit 4 for that query's one eigensolve and neighborhood bit 4 for unsupported query extent. Words
stay in their producer's query row domain; select the corresponding one-word subview for a later
query. The decoder accepts a numeric word, <code>Uint32Array</code>, or offset-aware raw <code>Uint8Array</code> /
<code>ArrayBuffer</code>, rejecting missing or partial words. Do not copy words between layouts.
Only complete, converged, nondegenerate supports participate. A normal can be published while
other scales overflow or fail; inspect all decoded fields. Invalid IDs, empty supports and
collinear supports cannot produce a normal. Exact flat-plane ties select the smallest eligible radius.</p>
<p>The largest-radius nearest list is reused. If it overflows, a smaller radius is still complete
when its boundary precedes the last retained neighbor; a boundary tied with that neighbor is
conservatively rejected. Missing slots never contribute. The optional <code>grid</code> is built once per
encoding and must cover the full intended support; outside-grid points are excluded, and missing
halos cannot be inferred. Without a grid, query-count times position-count is limited to 2^27.
Scratch is checked against the storage binding limit before nodes are constructed. The exposed
<code>estimatedCommandNodeCount</code> includes a conservative 512-node allowance for the published index.</p>
<p>Radii, capacity, grid and view shapes are compile-time. Position, query-row and parameter contents
can change per encoding. Write packed settings into a caller-owned <code>GPUParameterBuffer</code> to change
support eligibility and orientation without recompiling. Each scale emits three kernels with no
readback. Pass <code>normals</code> directly to <code>GPUPointCloudChange</code>; its <code>cores</code> must be the same owned
positions, in the same row order. Inspect selector status before accepting change results.
<code>gpu-pointcloud-normal-scale.spec.ts</code> exercises this full GPU path against NumPy eigendecomposition
and cylinder means, sample variances and confidence intervals on planes with known offsets.</p>
<p>{/* parameters: GPUPointCloudNormalScale generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpupointcloudnormalscale-parameters"><code>GPUPointCloudNormalScale</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/pointcloud-analysis</code>: <code>GPUPointCloudNormalScale</code>.</p>
<ul>
<li>Packer: <code>getGPUPointCloudGridParameterValues(settings)</code>, writes <code>GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH</code> (4) <code>float32</code> values.
<ul>
<li>Input port: <code>gridParameters</code>.</li>
</ul>
</li>
<li>Packer: <code>getGPUPointCloudNormalScaleParameterValues(settings?)</code>, writes <code>GPU_POINT_CLOUD_NORMAL_SCALE_PARAMETER_LENGTH</code> (5) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudGridParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number] | readonly [number, number, number]</code></td>
<td>Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero.</td>
</tr>
<tr>
<td><code>cellSize</code></td>
<td><code>number</code></td>
<td>Positive cell width along each grid axis, in local point-cloud coordinate units.</td>
</tr>
</tbody>
</table>
<p>Parameter-buffer settings packed by <code>getGPUPointCloudNormalScaleParameterValues</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>minimumSupport</code> (optional)</td>
<td><code>number</code></td>
<td>Minimum other points for a candidate plane, 3–64, default 3. Above capacity no scale qualifies.</td>
</tr>
<tr>
<td><code>viewpoint</code> (optional)</td>
<td><code>readonly [number, number, number]</code></td>
<td>Orient toward this viewpoint; omitted uses positive z, then y, then x.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="fitting-sampling-covariance">Fitting sampling covariance</h2>
<p><code>fitPointCloudSamplingCovariance(positions, residuals, correlationLengths)</code> is an explicit CPU
fit of the Gaussian model already accepted by <code>GPUPointCloudChange.samplingCovariance</code>.
Inputs are packed XYZ positions and detrended normal-direction residuals. For every unordered
pair, its observed semivariance is half the squared residual difference. At each supplied length,
the helper fits a nonnegative variance to <code>variance * (1 - exp(-distance² / (2 * length²)))</code>
by ordinary least squares. It returns <code>variance</code>, <code>correlationLength</code> and <code>meanSquaredError</code>;
exact ties choose the smaller length. With two distinct points, every candidate fits the single
semivariance exactly: the error is analytically zero and the smallest length wins. Fits with more
pairs retain direct residual errors without an error tolerance. This is a finite candidate search,
not a continuous optimizer.</p>
<p>The float64 reference fit is bounded to 4,096 points and 32 candidate lengths because its work
is quadratic in point count. Fit epochs separately with a common fixed length to populate
<code>referenceVariance</code>, <code>comparisonVariance</code>, and <code>correlationLength</code>. The helper does not infer
surface detrending, fit a nugget, or combine registration uncertainty. Constant residuals give
zero variance; coincident-only positions cannot identify a length and are refused. The NumPy
fixture uses an independent vectorized least-squares solve.</p>
<h3 id="executable-backed-m3c2-check">Executable-backed M3C2 check</h3>
<p><code>gpu-pointcloud-m3c2-binary.node.spec.ts</code> runs a supplied PDAL executable through CSV readers,
<code>filters.m3c2</code> and a CSV writer, comparing distance, population roughness, support, detection limit
and significance against independent NumPy synthetic planes. Run with:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">PDAL_M3C2_BINARY</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">/path/to/pdal</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> yarn</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> vitest</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> run</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> --project</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> node</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> --maxWorkers=2</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> modules/analysis/test/gpu-pointcloud/gpu-pointcloud-m3c2-binary.node.spec.ts</span></span></code></pre>
<p>The test is explicitly skipped when no executable is configured; an explicitly configured binary
that lacks the stage fails. This staging environment has no PDAL/CloudCompare executable, so the
new binary test has <strong>not been executed</strong> here. The existing upstream golden evidence above remains
distinct from local binary execution. GPU confidence uses sample variance; PDAL reports population
variance, and the executable test checks PDAL's convention directly.</p>
<h2 id="kepler-catalog-bindings">Kepler catalog bindings</h2>
<p>The Kepler contributor catalog binds the following eleven point-cloud operations through
<code>modules/kepler/src/analysis/catalog-pointcloud-bindings.ts</code>. Operation IDs use the <code>pointcloud-</code>
prefix: <code>ground</code>, <code>smrf</code>, <code>surfaces</code>, <code>height</code>, <code>neighborhoods</code>, <code>features</code>, <code>statistical-filter</code>,
<code>normal-scale</code>, <code>icp</code>, <code>change</code> and <code>voxel-merge</code>. Import <code>GPUPointCloudHeight</code> from the public
<code>@luma-contributors/analysis/pointcloud-analysis</code> entry point; it computes height above explicit
class-2 terrain support. The ground
binding first runs GPUPointCloudSurfaces with every point eligible to prepare the unclassified
cell minima and coverage consumed by GPUPointCloudGround; original LAS classes are kept separate
for the final classification pass. The catalog preserves finite covariance and converged
eigenvalues for adequately supported collinear neighborhoods while publishing null normals and
shape descriptors. Voxel-merge centering ignores zero-count entries, retaining their slots with
local zero coordinates so arbitrary empty-cell placeholders cannot reduce occupied-centroid precision.</p>
<p>These GPU-only host adapters consume bounded XYZ Point inputs, preserve source row identity and
altitude, and publish Arrow columns through native Sources for point color/size/altitude styling.
Geographic inputs use the catalog local metric frame and a shared binary64 origin; planar inputs
keep their Cartesian unit. The host form exposes a bounded subset of each contributor's options,
not a new numerical implementation. Voxel merge requires sufficient statistics, identical voxel
IDs/grid and explicit disjoint ownership; it is not raw-point voxel downsampling. See the
<a href="https://github.com/visgl/luma-contributors/blob/master/examples/deck/kepler-compute/README.md#point-cloud-contributor-catalog">Kepler example contract and output table</a>
for input aliases, capacities, output columns, publication steps and remaining form limitations.</p>
<h2 id="copc-point-cloud-pages">COPC point-cloud pages</h2>
<h3 id="copcpointcloudpages">COPCPointCloudPages</h3>
<p>Import <code>COPCPointCloudPages</code> from <code>@luma-contributors/analysis/pointcloud-analysis</code>. Create a public
<code>COPCTileSource</code> from <code>@loaders.gl/tiles-3d</code> <code>~5.0.3</code> and pass it to
<code>await COPCPointCloudPages.create(props)</code>. Choose
nodes with <code>source.getRootTile()</code> and <code>source.getChildren(tile)</code> and iterate
<code>pages.readNode(tile, signal)</code> for each selected node. Close the source when paging finishes.
The caller owns hierarchy traversal, cancellation, scheduling, and source lifetime.</p>
<h4 id="copcpointcloudpages-parameters"><code>COPCPointCloudPages</code> parameters</h4>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>id</code></td>
<td><code>string</code></td>
<td>Optional error prefix.</td>
</tr>
<tr>
<td><code>source</code></td>
<td><code>COPCPointCloudPagesProps['source']</code></td>
<td>Loader metadata and progressive node reads.</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td><code>LASPointCloudSpatialContext</code></td>
<td>Planar native Cartesian coordinates with equal linear XYZ units. For metres, use <code>coordinateSpace: 'planar'</code>, <code>metric: 'native'</code>, <code>units: 'meters'</code> and <code>axisMetersPerUnit: [1, 1, 1]</code>.</td>
</tr>
<tr>
<td><code>origin</code></td>
<td><code>readonly [number, number, number]</code></td>
<td>Shared binary64 origin in native Cartesian units. Defaults to the file-wide bounds midpoint, with XY taken from the frame's storage convention when required. Supplied XY must agree with that convention.</td>
</tr>
<tr>
<td><code>batchSize</code></td>
<td><code>number</code></td>
<td>Maximum decoded rows per page, from 1 to 65,536. Defaults to 65,536.</td>
</tr>
<tr>
<td><code>unprojectPosition</code></td>
<td><code>COPCUnprojectPosition</code></td>
<td>Required for <code>lnglat-offsets</code>. Invert the loader's exact transform, including the tile origin's Z, with a height-independent horizontal inverse. The per-point Z offsets already use native units.</td>
</tr>
</tbody>
</table>
<p>A full node read checks its decoded count against the descriptor. The count is a nonnegative
signed int32 and the canonical <code>depth-x-y-z</code> key has depth at most 31, with each coordinate in
the depth's range. Even a zero-count descriptor is checked against the source. An empty node can
have children. Stopping iteration early gives only the consumed prefix.</p>
<p>Every page includes its <code>nodeId</code>, first node ordinal <code>nodeRowOffset</code>, and <code>LASPointCloud</code>.
Use <code>(source identity, nodeId, cloud.data.sourceRows[row])</code> to identify the original stored record.
Ordinals are zero-based within a node and stable across batching and traversal order. Re-reading
a node returns the same identities. Coincident points remain distinct records. Output columns
include packed <code>float32x3</code> positions, <code>uint32</code> source ordinals, classifications, intensities and
return dimensions, and GPS time as low then high <code>uint32</code> words of the original binary64 value
with its LAS header encoding carried by the cloud.</p>
<p>The loader applies the LAS scale and offset in binary64 and stores tile offsets in float32.
The adapter reconstructs coordinates and subtracts the common origin in binary64 before packing
the local analysis positions. The public progressive API exposes float32 tile offsets, so native
precision is limited and the page reports <code>approximation = 1</code>. Every page shares the pager's
resolved spatial context, frame identity and XYZ storage origin, including sources without an
explicit frame ID.
Consume and release one page at a time to bound decoded columns and per-page GPU
scratch. Budget compressed storage separately for each active node read. The loader can retain
received chunks and allocate a contiguous buffer for the full compressed node even with
<code>batchSize: 1</code>.</p>
<h3 id="gpucopcpageoctree">GPUCOPCPageOctree</h3>
<p>Import <code>GPUCOPCPageOctree</code> from <code>@luma-contributors/analysis/pointcloud-analysis</code>.
Call <code>page.cloud.addToGraph(graph, views)</code> with distinct caller-owned imported buffers with
<code>STORAGE | COPY_DST</code>, packed formats and exact page row counts. Then add
<code>new GPUCOPCPageOctree({page, positions: views.positions, output})</code> to the graph. Keep the packed
position bytes immutable for the tree's lifetime. Each page produces its own tree.</p>
<h4 id="gpucopcpageoctree-parameters"><code>GPUCOPCPageOctree</code> parameters</h4>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>id</code></td>
<td><code>string</code></td>
<td>Unique graph ID. Defaults to a name derived from the node ID and batch offset. Supply distinct IDs when those identities coincide in a graph.</td>
</tr>
<tr>
<td><code>page</code></td>
<td><code>COPCPointCloudPage</code></td>
<td>Decoded page with 1–65,536 rows.</td>
</tr>
<tr>
<td><code>positions</code></td>
<td><code>GraphDataView&#x3C;'float32x3'></code></td>
<td>One immutable packed XYZ view matching the page.</td>
</tr>
<tr>
<td><code>maximumDepth</code></td>
<td><code>number</code></td>
<td>Number of subdivisions below the root, 0–10. Defaults to 6.</td>
</tr>
<tr>
<td><code>nodePointLimit</code></td>
<td><code>number</code></td>
<td>Maximum points sampled at a nonterminal node, 1–65,536. Defaults to 64.</td>
</tr>
<tr>
<td><code>samplingLevels</code></td>
<td><code>number</code></td>
<td>Log2 sampling cell count per axis, 1–10. Defaults to 2.</td>
</tr>
<tr>
<td><code>output</code></td>
<td><code>GPUCOPCPageOctreeOutput</code></td>
<td>Packed caller-owned point indices, node records and six separate scalar views.</td>
</tr>
</tbody>
</table>
<p>Construction uses the minimum packed XYZ corner as the cube <code>origin</code>. The widest axis span plus
<code>max(2^-126, 2^-23 × maxAbsCoordinate)</code> gives the padded <code>size</code> after rounding to float32.
The padded extent and all upper faces must be finite and each axis must have positive span.
This can reject extreme spans whose unpadded extent fits float32. The reported <code>origin</code> and
<code>size</code> use the shared local frame and can be used to interpret Morton prefixes.</p>
<p>Allocate one <code>uint32</code> index per page row and eight <code>uint32</code> words per node, with 1–65,536 nodes
of capacity. Capacity equal to the page's point count suffices. The breadth-first record layout is
prefix, level, parent, first child, child mask, point offset, point count, and subtree point count.
<code>0xffffffff</code> marks an absent parent or first child. Node ranges are additive and own each
accepted point once. Map these page-local indices through <code>sourceRows</code> to recover original node
ordinals. Output views can share storage at disjoint logical ranges. The six co-bound status
scalars must also have disjoint aligned binding ranges.</p>
<table>
<thead>
<tr>
<th>Scalar</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>count</code></td>
<td>Stored node count.</td>
</tr>
<tr>
<td><code>requiredCount</code></td>
<td>Unclamped node requirement.</td>
</tr>
<tr>
<td><code>overflow</code></td>
<td>One when the required node records exceed capacity.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Rejected position rows.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when every resident row belongs to the tree and all node records fit. Check before consuming the output. Whole-file coverage also requires independent node-selection evidence.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One for loader tile-offset rounding.</td>
</tr>
</tbody>
</table>
<p>The standalone PDAL qualification compares the same two-node, five-record synthetic COPC file with
<code>readers.copc</code>. It checks projected decoding and the inverse, native coordinates and bounds
within <code>2e-8</code> metres, and exact counts, attributes and record-to-node ordinals. The headless
fixture exercises additive ownership, overflow, adjacent storage ranges and repeated graph
submission. The PDAL comparison and GPU execution remain qualification steps.</p>
<p>{/* lens:GPUCOPCPageOctree */}</p>`};export{e as default};