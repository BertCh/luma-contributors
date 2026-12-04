var e={slug:`api/gpu-spatial-analysis/movement-semantics`,title:`Movement semantics`,html:`<h1 id="movement-semantics">Movement semantics</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.</p>
<p>Staypoints, locations, triplegs, mobility indicators and trajectory cleaning use the shared
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts"><code>GPUTrajectoryGeometryPort</code></a> layout with <code>positions</code> (<code>float32x2</code>),
<code>trackOffsets</code> and <code>timestamps</code> (<code>float32</code> relative or <code>uint32x2</code> Int64 words, with an optional
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/temporal-context"><code>temporalContext</code></a>). Durations and <code>maximumGap</code> use the timestamp unit.
A step is a gap if it is strictly longer than the limit. A value of 0 or an omitted limit allows
any gap. The <a href="#gpuscalableradiationflowmodel">scalable radiation model</a> works on zone centroids
and population and outflow columns.</p>
<p>The families follow, in order, trackintel (MIT), scikit-mobility 1.3.1 (BSD) and MovingPandas 0.23
(BSD-3); fixtures from those packages check them. Parameters are per-frame packed float32
buffers unless a section says otherwise.</p>
<p>Out of scope (as the 2026-11 spatiotemporal review concluded): exact
flocks and convoys, TRACLUS, T-LoCoH, and continuous-time movement model fitting (CTMM, OU/OUF).</p>
<h2 id="staypoints-locations-and-triplegs">Staypoints, locations and triplegs</h2>
<p>The contributors compose, each reading the columns the previous one writes:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPUTrajectoryStaypointsParameterValues, GPUTrajectoryStaypoints} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">export</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addMovementSemanticsExample0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">inputs</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'positions'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  timestamps</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'timestamps'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  trackOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'trackOffsets'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  parameterBuffer</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  ids</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'ids'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  count</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'count'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  overflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  candidateOverflow</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'status'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'candidateOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  startRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'startRows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  finishRows</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'finishRows'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  centroids</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'centroids'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  durations</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'durations'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#E36209;--shiki-dark:#FFAB70">  staypointIds</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">NonNullable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">ConstructorParameters</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">typeof</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> GPUTrajectoryStaypoints>[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">][</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'output'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'staypointIds'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">]>;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">positions</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">timestamps</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">trackOffsets</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">parameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">ids</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">count</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">overflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">candidateOverflow</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">startRows</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">finishRows</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">centroids</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">durations</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">staypointIds</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">write</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUTrajectoryStaypointsParameterValues</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      distanceThreshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      timeThreshold: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">300_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      maximumGap: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">900_000</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      includeLast: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">true</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    }));</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  graph.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">add</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    new</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUTrajectoryStaypoints</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      spatialContext: {coordinateSpace: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'longitude-latitude'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, metric: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'great-circle'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      positions,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      timestamps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      trackOffsets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      parameters: parameterBuffer.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">importToGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      output: {ids, status: {count, overflow, candidateOverflow}, startRows, finishRows, centroids, durations, staypointIds}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    })</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  );</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span></code></pre>
<p>For three coincident fixes at timestamps <code>[0, 300000, 600000]</code> milliseconds, these settings
emit one stay of <code>600000 ms</code>. Without <code>includeLast: true</code>, the final open window is not emitted.</p>
<table>
<thead>
<tr>
<th>Definition</th>
<th>Spatial test and equality</th>
<th>Time and end rows</th>
<th>Final window</th>
</tr>
</thead>
<tbody>
<tr>
<td>MovingPandas maximum-diameter stop</td>
<td>Minimum rotated rectangle diagonal is strictly below <code>max_diameter</code> (metres for geographic coordinates, CRS units for planar); equality breaks the stop; no exact counterpart here</td>
<td>Duration is at least <code>min_duration</code> (a timedelta); start/end timestamps select included observations</td>
<td>Detector evaluates the final candidate</td>
</tr>
<tr>
<td><code>GPUTrajectoryMetrics</code> stop</td>
<td>Consecutive steps with zero distance, or distance strictly below <code>stopSpeedThreshold * deltaTime</code>, with nonnegative delta time</td>
<td><code>stopMinimumDuration</code> and durations use timestamp units; start row is the fix before the first slow step, end row is the last slow step's destination (inclusive)</td>
<td>Final slow run is evaluated</td>
</tr>
<tr>
<td><code>GPUTrajectoryStaypoints</code></td>
<td>Distance from window anchor is strictly below <code>distanceThreshold</code>; equality closes the window</td>
<td>Duration at least <code>timeThreshold</code>, in timestamp units; <code>endRows</code> exclusive, <code>finishRows</code> selects finish time (the closing fix on a distance break)</td>
<td>Omitted unless <code>includeLast: true</code></td>
</tr>
</tbody>
</table>
<h3 id="gputrajectorystaypoints"><code>GPUTrajectoryStaypoints</code></h3>
<p>Detects staypoints with trackintel's <code>sliding</code> rule (Li et al. 2008) in a bounded number of passes:
every row searches forward independently for its first break (a gap, or a fix at or beyond
<code>distanceThreshold</code>), at most <code>maximumSearchRows</code> rows ahead (default 4,096, at most 16,777,216 per anchor). Pointer doubling in
<code>ceil(log2(rowCount))</code> fixed passes then keeps the rows reachable from each track's first row. That
reproduces the sequential chain exactly as long as no search hits the cap. Supply a one-row
uint32 <code>output.status.candidateOverflow</code> to detect a cut search. Every staypoint on a track
whose chain was cut has NaN <code>durations</code> and <code>centroids</code>.</p>
<p><code>output.status.overflow</code> reports final staypoint-table capacity only. A capped search can set
<code>candidateOverflow</code> while all retained staypoints fit and final overflow stays zero. Both words
are rewritten each submission, so a frame whose searches fit the bound clears candidate loss.</p>
<p><code>status.count</code> is the retained staypoint count, <code>requiredCount</code> is the count before final
capacity clamping, and <code>drawInstanceCount</code> equals the retained count. Two independent stationary
tracks each meeting the duration threshold require two stays: capacity one gives
<code>[count,requiredCount,overflow]=[1,2,1]</code>, while capacity two gives <code>[2,2,0]</code>.</p>
<p>Compact candidate-status words on trajectory metrics stops and trajectory segments are outputs,
too. They must be separate from input <code>trackOffsets</code> and the other output words; publication
must never alter the trajectory used by the next submission.</p>
<p>Planar trajectory metrics rescale very large or very small step displacements before squaring the
components. This avoids overflow or underflow in the squared length when computing distance and speed.</p>
<p>Unlike a per-step speed test, one parked stop stays one stop under GPS jitter: the window restarts
only when a fix leaves <code>distanceThreshold</code> of its anchor. The cost is <code>N * min(maximumSearchRows, L)</code> distance tests for stays of <code>L</code> rows, so 1 Hz data parked for a long time needs a cap of at least
that many rows, or thinning first.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>parameters</code></td>
<td>Packed <code>getGPUTrajectoryStaypointsParameterValues</code>: distance, time, gap, include-last</td>
</tr>
<tr>
<td><code>maximumSearchRows</code></td>
<td>Forward search cap per row, compile-time, default 4096</td>
</tr>
<tr>
<td><code>output.ids</code></td>
<td>Track ordinal per emitted staypoint, ordered by track then time</td>
</tr>
<tr>
<td><code>output.startRows</code>, <code>output.endRows</code>, <code>output.finishRows</code></td>
<td>First row, exclusive end row and the row whose time is <code>finished_at</code></td>
</tr>
<tr>
<td><code>output.centroids</code></td>
<td>Mean of the staypoint's distinct coordinates (trackintel <code>union_all</code>)</td>
</tr>
<tr>
<td><code>output.durations</code></td>
<td><code>finished_at - started_at</code></td>
</tr>
<tr>
<td><code>output.staypointIds</code></td>
<td>Emitted staypoint row per input fix, <code>0xffffffff</code> outside staypoints</td>
</tr>
</tbody>
</table>
<p>Distinct votes use raw coordinates in planar contexts. In great-circle contexts, voting and
anchor-relative center offsets use one canonical geographic representative: longitude wraps to
<code>[-180,180)</code>, so <code>180</code>, <code>-180</code> and <code>540</code> identify the same point, and longitude is zero for voting
at an exact north or south pole. Original coordinates and row IDs are preserved. Thus the three
equatorial tracks <code>[180,180,177]</code>, <code>[180,-180,177]</code> and <code>[180,540,177]</code> each center at <code>178.5°</code>.
Longitude is reduced modulo 360 before testing interval endpoints, preserving equivalent
spellings immediately beside the antimeridian, including <code>180-2^-16</code> and <code>-180-2^-16</code> degrees.
Nearest-even half-turn offsets are applied after canonicalization: <code>[0,180]</code> and <code>[0,-180]</code>
both center at <code>-90°</code>. A pole-only center has longitude zero.
The CPU staypoint output also corrects the endpoint after float32 rounding, so a rounded <code>180°</code>
is published as <code>-180°</code>, matching CPU locations.</p>
<p>{/* lens:GPUTrajectoryStaypoints */}</p>
<p>{/* parameters: GPUTrajectoryStaypoints generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputrajectorystaypoints-parameters"><code>GPUTrajectoryStaypoints</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTrajectoryStaypoints</code>.</p>
<ul>
<li>Packer: <code>getGPUTrajectoryStaypointsParameterValues(settings)</code>, writes <code>GPU_TRAJECTORY_STAYPOINTS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTrajectoryStaypointsParameterValues</code>:</p>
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
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>Spatial context of the positions, for the short-distance warning only.</td>
</tr>
<tr>
<td><code>distanceThreshold</code></td>
<td><code>number</code></td>
<td>Distance at or beyond which a fix leaves the current staypoint (trackintel <code>dist_threshold</code>), in position units, or the context length unit for great-circle. Finite and positive.</td>
</tr>
<tr>
<td><code>timeThreshold</code></td>
<td><code>number</code></td>
<td>Smallest staypoint duration (<code>finished - started</code>, trackintel <code>time_threshold</code>) in the timestamps' unit. Finite and non-negative.</td>
</tr>
<tr>
<td><code>maximumGap</code> (optional)</td>
<td><code>number</code></td>
<td>Shared gap rule (<code>GPUTrajectoryGeometryPort</code>): a step is a gap only when strictly longer than this limit, in the timestamps' unit; 0 or absent means no limit. A gap restarts the search at the fix after it without emitting a staypoint (trackintel <code>gap_threshold</code>).</td>
</tr>
<tr>
<td><code>includeLast</code> (optional)</td>
<td><code>boolean</code></td>
<td>Emit a staypoint for the window still open at the end of a track (trackintel <code>include_last</code>).</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputrajectorylocations"><code>GPUTrajectoryLocations</code></h3>
<p>Staypoint locations per track with trackintel's <code>generate_locations</code> (<code>dbscan</code>, <code>num_samples=1</code>,
<code>agg_level='user'</code>): the connected components of staypoints of one track within <code>epsilon</code>
(inclusive), labelled by bounded min-label hooking with path compression (<code>maximumIterations</code>
rounds, <code>status.converged</code>). Locations are numbered by first visit within a track, tracks in order.
When the labels do not settle within <code>maximumIterations</code> (default 32, at most 256; a chain in
random row order can need many more rounds than its length suggests), no partial labels are
published: every <code>locationIds</code> row is <code>0xffffffff</code>, <code>status.count</code> is 0, GPU <code>centers</code> are not
written and the required one-row uint32 <code>output.status.iterationLimitReached</code> is 1. Raise
<code>maximumIterations</code> to allow more rounds.
Optional <code>status.iterationCount</code> reports the hook/compress rounds actually executed, equal to
<code>maximumIterations</code>, even if the labels stabilize earlier; the final convergence check is not a
round. Centers average distinct coordinates within each location, using the same canonical
geographic voting and offset rule as staypoint centroids (raw equality in planar contexts).</p>
<p>The CPU locations operation honors an explicit <code>maximumIterations</code> with the same bounded
hook/compress rounds and stopping flags. Without an explicit budget or requested iteration count
its component calculation remains exact. Bounded CPU calls also suppress unsettled labels:
IDs are <code>0xffffffff</code>, location count is 0, and the returned center capacity is zero-filled.
<code>maximumIterations</code> must be an integer from 0 through 256 in every form. Zero executes no
hook/compress rounds, then checks the initial labels; they are published only if already settled.
Only an omitted or <code>undefined</code> budget selects the default; an explicit <code>null</code> is rejected.
The pure CPU function captures the budget once on entry, so an accessor cannot change the
validated round limit or the reported iteration count during execution.
Both graph operations accept optional <code>output.status.iterationCount</code>. A CPU operation requesting
it runs the explicit budget, or 32 rounds by default, so it reports work actually executed.
The pure CPU function reports zero hook/compress rounds on its exact union-find path.
Bounded CPU neighbor scans and the final convergence check stay within each contiguous track
range; one round costs <code>O(sum m²)</code> for per-track staypoint counts <code>m</code>.
The GPU finds sorted track ranges with one lower/upper binary-search pair per input row.
Per-label atomic minima select the first member of each location, then published stable
<code>GPUCompaction</code> assigns IDs in first-visit order. Neither preparation nor relabeling scans the
entire staypoint table in one invocation. IDs and centers are recomputed on every complete
submission, so no location borrows another track's ID.
Construction snapshots the output and status maps, retaining the original view identities;
later caller edits to those maps do not redirect writes. Graph operations likewise snapshot
their graph value names and iteration settings.
Dataset-level locations and <code>num_samples > 1</code> are <code>GPUDBSCAN</code> jobs; the convex-hull
<code>extent</code> is not produced.</p>
<p><code>GPUTrajectoryLocationsOperation</code> / <code>CPUTrajectoryLocationsOperation</code> accept graph value names
for stay <code>centroids</code>, <code>tracks</code>, <code>count</code> and <code>parameters</code>, with an explicit table <code>capacity</code>.
Their outputs are location IDs, optional centers, <code>output.status.count</code> and the required
<code>output.status.iterationLimitReached</code>. The <code>iterationCount</code> and <code>converged</code> outputs are optional.
The graph compiler lowers the GPU form directly.</p>
<p>{/* lens:GPUTrajectoryLocations */}</p>
<p>{/* parameters: GPUTrajectoryLocations generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputrajectorylocations-parameters"><code>GPUTrajectoryLocations</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTrajectoryLocations</code>.</p>
<ul>
<li>Packer: <code>getGPUTrajectoryLocationsParameterValues(settings)</code>, writes <code>GPU_TRAJECTORY_LOCATIONS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTrajectoryLocationsParameterValues</code>:</p>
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
<td><code>spatialContext</code> (optional)</td>
<td><code>GPUSpatialContext</code></td>
<td>Spatial context of the positions, for the short-distance warning only.</td>
</tr>
<tr>
<td><code>epsilon</code></td>
<td><code>number</code></td>
<td>Clustering radius (trackintel <code>epsilon</code>, inclusive), in position or context length units.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputrajectorysegments"><code>GPUTrajectorySegments</code></h3>
<p>Triplegs (<code>between_staypoints</code>) and trips (<code>generate_trips</code>) from the per-row staypoint IDs and the
staypoint table. A tripleg is a maximal run of rows outside every staypoint, broken at a gap, with
at least two rows that are not all the same coordinate. A trip aggregates triplegs and non-activity
staypoints between activities (staypoints strictly longer than <code>activityMinimumDuration</code>), breaks at
a gap between events, and starts at the last activity of an activity run. Origin and destination
staypoints are the activities directly around a trip, unknown across a gap or at a track end, as
<code>origin_staypoint_id</code> and <code>destination_staypoint_id</code> are in trackintel. <code>triplegTripIds</code> is the
<code>trip_id</code> of each tripleg. The <code>overlap_staypoints</code> method is not implemented.</p>
<p>Supply available staypoint <code>status.overflow</code> and <code>status.candidateOverflow</code> beside <code>status.count</code>.
Their loss is propagated into <code>triplegs.status.candidateOverflow</code> and <code>trips.status.candidateOverflow</code>.
Trips consume only the stored tripleg prefix, so tripleg capacity loss also sets trip candidate
overflow. Each table's <code>status.overflow</code> still means only that table's final output capacity was
exceeded. A trip count/required count derived from an incomplete input describes the partial result;
the candidate flag must be checked before treating it as a complete trip table.
Trip construction requires a caller-visible <code>trips.status.candidateOverflow</code> destination. Supplying
either staypoint loss input also requires <code>triplegs.status.candidateOverflow</code>. Both operation forms
and the direct contributor reject omitted destinations at construction; private scratch never
substitutes for a public loss diagnostic.</p>
<p>Pass both tripleg <code>overflow</code> and <code>candidateOverflow</code> to modal split and tracking quality. If either
supplied flag is nonzero, modal split suppresses every aggregate to NaN and every predicted mode to
<code>0xffffffff</code>; tracking quality suppresses every track's value to NaN. The flags describe whole-table
loss, so these consumers cannot identify unaffected tracks. Omitting both flags asserts that the
input table is complete. Complete empty tracks still produce zero. Website views hide incomplete
modal bars/classes and label tracking quality unavailable; Kepler exports unavailable numeric values
as null. Never interpret NaN or the missing-mode sentinel as a count or a speed class.</p>
<p>The thinning and staypoint CPU twins honor an explicit <code>maximumSearchRows</code>, including the GPU's
anchor jumps/window splits and candidate-overflow flag. Omitted CPU search budgets remain uncapped.
Thinning count and candidate-overflow words have separate writers, so adjacent non-overlapping
scalar subviews of one status allocation are supported.</p>
<p>{/* lens:GPUTrajectorySegments */}</p>
<p>{/* parameters: GPUTrajectorySegments generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputrajectorysegments-parameters"><code>GPUTrajectorySegments</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTrajectorySegments</code>.</p>
<ul>
<li>Packer: <code>getGPUTrajectorySegmentsParameterValues(settings)</code>, writes <code>GPU_TRAJECTORY_SEGMENTS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTrajectorySegmentsParameterValues</code>:</p>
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
<td><code>maximumGap</code> (optional)</td>
<td><code>number</code></td>
<td>Shared gap rule (<code>GPUTrajectoryGeometryPort</code>): a step strictly longer than this limit breaks a tripleg and a trip (trackintel <code>gap_threshold</code>); 0 or absent means no limit.</td>
</tr>
<tr>
<td><code>activityMinimumDuration</code></td>
<td><code>number</code></td>
<td>A staypoint is an activity when its duration is strictly longer than this, in the timestamps' unit (trackintel <code>create_activity_flag</code>). Finite and non-negative.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="mobility-indicators">Mobility indicators</h2>
<h3 id="gpumobilityindicators"><code>GPUMobilityIndicators</code></h3>
<p>Per-track indicators on the staypoint table (and, for tracking quality, the tripleg table),
following scikit-mobility 1.3.1 <code>individual</code> measures and trackintel:</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Definition</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>radiusOfGyration</code></td>
<td>RMS Euclidean distance from the coordinate mean in planar contexts; great-circle distance from the spherical mean in great-circle contexts by default. Explicit <code>gyrationCenter: 'coordinate-mean'</code> retains arithmetic centering.</td>
</tr>
<tr>
<td><code>jumpLengths</code></td>
<td>Distance between consecutive staypoints (0 for a track's first)</td>
</tr>
<tr>
<td><code>waitingTimes</code></td>
<td>Difference between consecutive staypoint start times</td>
</tr>
<tr>
<td><code>randomEntropy</code></td>
<td><code>log2(distinct locations)</code></td>
</tr>
<tr>
<td><code>uncorrelatedEntropy</code></td>
<td>Shannon entropy in bits of location shares</td>
</tr>
<tr>
<td><code>realEntropy</code></td>
<td>Lempel-Ziv estimator of the location sequence, <code>n * log2(n) / sum(lambda)</code> as in scikit-mobility</td>
</tr>
<tr>
<td><code>homeLocations</code>, <code>workLocations</code></td>
<td>Locations with the longest and second longest summed duration (trackintel FREQ, no pre-filter)</td>
</tr>
<tr>
<td><code>trackingQuality</code></td>
<td>Sum of positive durations over staypoints and triplegs, divided by the extent from first start to last finish (trackintel <code>temporal_tracking_quality</code>, granularity <code>all</code>)</td>
</tr>
</tbody>
</table>
<p>After a linear pass over staypoints, location statistics are <code>O(m^2)</code> per track and real entropy
is <code>O(m^3)</code> in the worst case for <code>m</code> usable location keys. The GPU
<code>maximumEntropySequenceRows</code> defaults to 1,024 and accepts at most 16,384 keys per track. An
over-cap track gets NaN <code>realEntropy</code> and sets <code>status.candidateOverflow</code>. The CPU function applies the cap
only when its <code>maximumEntropySequenceRows</code> option is given, and the CPU operation passes the prop
through, so an omitted prop leaves the CPU twin uncapped.
Pass available staypoint <code>status.overflow</code> and <code>status.candidateOverflow</code> alongside <code>status.count</code>,
including when the table comes directly from <code>GPUTrajectoryStaypoints</code>. Either nonzero input
suppresses every numeric indicator to NaN and both location outputs to <code>0xffffffff</code>, across all
tracks and all capacity rows. The optional output <code>status.candidateOverflow</code> is the OR of supplied
staypoint loss (<code>overflow</code> or <code>candidateOverflow</code>), entropy sequence loss, and supplied
<code>locationIterationLimitReached</code>; it resets on each frame, including when real entropy is not
requested. Suppression remains observable when that optional status destination is omitted.
The CPU function takes the same loss arrays beside <code>staypoints.count</code>. Omitting both loss inputs
asserts completeness. Website views hide these indicators and label them unavailable for incomplete
staypoints; Kepler exports missing numeric and location values as null.</p>
<p>Bind Locations' <code>status.iterationLimitReached</code> as
<code>staypoints.status.locationIterationLimitReached</code>. A nonzero value applies to the whole table.
Every active key is excluded, every track's three entropies are NaN, and home/work IDs are
<code>0xffffffff</code>. The optional <code>status.candidateOverflow</code> is 1. Radius of gyration, jump lengths,
waiting times and tracking quality still use the full staypoint sequence. The pure CPU
function takes the flag as <code>staypoints.locationIterationLimitReached</code>, beside <code>staypoints.count</code>.</p>
<p>With a clear or omitted flag, sentinel IDs (<code>0xffffffff</code>) are excluded from all location
indicators. Omitting <code>staypoints.locationIds</code> makes every active key missing. The retained keys
keep their visit order for real entropy, and only their durations contribute to home/work.
A track with stays but zero usable keys has NaN entropies and sentinel home/work IDs. A track
with no stays has zero entropies and sentinel home/work IDs unless the global loss flag is set.
Supply the optional one-row uint32 <code>output.status.excludedLocationCount</code> to read the number of
active rows with missing or unsettled keys, summed over all tracks and rewritten each frame.
The pure CPU result always returns this count.</p>
<p>{/* lens:GPUMobilityIndicators */}</p>
<h3 id="gpumodalsplit"><code>GPUModalSplit</code></h3>
<p>Per-(track, mode) accumulation of tripleg count, distance or duration (trackintel
<code>calculate_modal_split</code>). Modes come from <code>modes</code>, or are predicted from average tripleg speed when
<code>modeSpeedUpperBoundsFloat32</code> is given (trackintel <code>simple-coarse</code>, left-closed classes, for example
<code>[15 / 3.6, 100 / 3.6, Infinity]</code> in metres per second). The last class has no upper bound, so a
speed at or above a finite last break stays in the last class. A tripleg with no speed (no time
between its first and last row, or a non-finite length) gets the missing key <code>0xffffffff</code> in
<code>output.predictedModes</code> and is left out of the split; the same key in a caller's <code>modes</code> is left
out too. Prediction rounds each step length to binary32, then accumulates those lengths in row
order with binary32 rounding after every addition. It compares <code>length &#x3C; duration * encodedBound</code>
strictly, using the exact product of the encoded duration and bound, without a rounded speed
quotient or product. A requested <code>output.predictedModes</code> on a supplied-<code>modes</code> run receives
<code>0xffffffff</code> in every capacity row; the supplied IDs still determine the split.</p>
<p>Modal split accepts an optional irregular <code>temporalContext</code> that matches its timestamp format.
Use <code>float32-relative</code> for <code>float32</code>, or <code>int64-words</code> for <code>uint32x2</code>. Both operation forms
default to <code>timestampFormat: 'float32'</code>.</p>
<p>{/* lens:GPUModalSplit */}</p>
<h2 id="zone-to-zone-flow-models">Zone-to-zone flow models</h2>
<h3 id="gpuscalableradiationflowmodel"><code>GPUScalableRadiationFlowModel</code></h3>
<p>Import <code>GPUScalableRadiationFlowModel</code> from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Supply caller-owned packed views and add the model with <code>graph.add(model)</code>. The centroid view
sets <code>zoneCount</code>, from 2 through 4,096. Positions default to planar Euclidean coordinates.
With <code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code>,
positions are longitude and latitude in degrees and the sphere radius cancels in distance ordering.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Format</th>
<th>Rows and contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td><code>float32x2</code></td>
<td>One finite centroid per zone.</td>
</tr>
<tr>
<td><code>populations</code></td>
<td><code>float32</code></td>
<td>One finite nonnegative population or opportunity weight per zone.</td>
</tr>
<tr>
<td><code>outflows</code></td>
<td><code>float32</code></td>
<td>One finite nonnegative trip weight leaving each zone, excluding trips within that zone.</td>
</tr>
<tr>
<td><code>output.flows</code></td>
<td><code>float32</code></td>
<td>Exactly <code>zoneCount ** 2</code> rows, at <code>origin * zoneCount + destination</code>.</td>
</tr>
<tr>
<td><code>output.status.invalidInput</code></td>
<td><code>uint32</code></td>
<td>Optional, one validation flag per origin on every submission.</td>
</tr>
</tbody>
</table>
<p>For origin population <code>m</code>, destination population <code>n</code> and intervening population <code>s</code>, the
expected flow is <code>T * m * n / ((m + s) * (m + n + s))</code>, where <code>T</code> is the origin outflow.
<code>s</code> counts zones strictly nearer than the destination and excludes the origin. Equally distant
destinations share the same <code>s</code>. Other zones coincident with the origin form the distance-zero
shell. <a href="https://www.nature.com/articles/nature10856">Simini et al. (2012), radiation model</a></p>
<p><code>normalization</code> defaults to <code>'none'</code>. <code>'finite-size'</code> multiplies by the total population divided
by the population outside the origin. With distinct destination distances and positive origin
and outside populations, the corrected row sums to its outflow up to rounding. Ties can change
the row sum.</p>
<p>The diagonal is always zero. Valid pairs with a zero population or zero origin outflow receive
zero. A nonfinite centroid or invalid population sets every origin flag to 1. An invalid outflow
sets its own origin flag to 1. A flagged origin has NaN off the diagonal, including when the
optional flag view is omitted. Other origins receive flag 0. Buffer contents can change per
submission. View layouts, spatial context and normalization are fixed at construction. Import
each physical buffer once. Outputs use separate storage from inputs, and the two outputs may
share one backing buffer with disjoint, binding-aligned ranges.</p>
<p>Published <code>GPUSegmentedSort</code> sorts runs of up to 256 destinations. Stable rank merges combine
runs. A parallel doubling scan accumulates populations and the GPU writes flows in original
destination order. The merge work is bounded by <code>O(zoneCount² log² zoneCount)</code> and the prefix
phase costs <code>O(zoneCount² log zoneCount)</code>. A tile holds up to 127 origins and reuses its scratch.
At the cap the dense output occupies 64 MiB and scratch stays below 16 MiB. The final scatter
requires seven storage bindings in one stage. The graph checks device binding, allocation and
workgroup limits before declaring scratch.</p>
<p>Float32 distance keys determine ties. The scaled planar distance avoids intermediate squaring
overflow. Planar separations below the normal float32 range can become zero and distances beyond
the finite range can compare as infinity. Earlier arithmetic can round an exact flow just above
half the smallest positive float32 to zero.</p>
<p>{/* lens:GPUScalableRadiationFlowModel */}</p>
<h2 id="cleaning">Cleaning</h2>
<h3 id="gputrajectoryoutlierflags"><code>GPUTrajectoryOutlierFlags</code></h3>
<p>Point-centred speed and acceleration flags. The speed bit flags a fix when both adjacent steps fail,
so the valid fix after a spike is not. The acceleration bit flags a fix when the step speed rises by
more than the limit into it and falls by more than the limit after the step out of it (the two
accelerations on either side of the two fast steps; the one between them is near zero), so a
sustained jump flags no row. At a track end the missing side is waived. A single pass; two
consecutive displaced fixes are not caught (the step between them is slow), unlike
<code>movingpandas.OutlierCleaner</code>, which compares each fix to the last kept one. <code>addTrackQualityRecipe</code>
also defaults to <code>speedOutlierMode: 'point-centred'</code>. Its endpoint rule checks the sole step and
suppresses the endpoint flag if the next step inward also fails. Use <code>speedOutlierMode: 'step'</code> to
audit arriving segments. See <a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage">network movement coverage</a>.</p>
<p>{/* lens:GPUTrajectoryOutlierFlags */}</p>
<p>{/* parameters: GPUTrajectoryOutlierFlags generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputrajectoryoutlierflags-parameters"><code>GPUTrajectoryOutlierFlags</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTrajectoryOutlierFlags</code>.</p>
<ul>
<li>Packer: <code>getGPUTrajectoryOutlierFlagsParameterValues(settings)</code>, writes <code>GPU_TRAJECTORY_OUTLIER_FLAGS_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTrajectoryOutlierFlagsParameterValues</code>:</p>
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
<td><code>maximumSpeed</code></td>
<td><code>number</code></td>
<td>Speed limit, length unit per timestamp unit. Finite and non-negative; 0 disables the test.</td>
</tr>
<tr>
<td><code>maximumAcceleration</code> (optional)</td>
<td><code>number</code></td>
<td>Acceleration limit, length per timestamp unit squared. 0 disables the test.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputrajectoryhampel"><code>GPUTrajectoryHampel</code></h3>
<p>Hampel filter per track (the <code>hampel</code> package used by PTRAIL): a value is an outlier when
<code>|value - median| > numberOfSigmas * 1.4826 * MAD</code> over a window centred on it; outliers become the
window median, and rows within half a window of a track end pass through unchanged. Compile-time
<code>windowSize</code> is at most 129. The contributor captures the <code>filtered</code>, <code>flags</code>, and <code>outlierCount</code>
views at construction. Their buffer contents can change between submissions.</p>
<p>{/* lens:GPUTrajectoryHampel */}</p>
<p>{/* parameters: GPUTrajectoryHampel generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputrajectoryhampel-parameters"><code>GPUTrajectoryHampel</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTrajectoryHampel</code>.</p>
<ul>
<li>Packer: <code>getGPUTrajectoryHampelParameterValues(settings)</code>, writes <code>GPU_TRAJECTORY_HAMPEL_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTrajectoryHampelParameterValues</code>:</p>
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
<td><code>numberOfSigmas</code></td>
<td><code>number</code></td>
<td>Number of scaled median absolute deviations above which a value is an outlier.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputrajectorysplit"><code>GPUTrajectorySplit</code></h3>
<p>Splits tracks and rewrites offsets: <code>'gap'</code> (MovingPandas <code>ObservationGapSplitter</code>), <code>'stop'</code>
(maximal runs of rows outside every staypoint, the trackintel tripleg rule: the rows of a staypoint
are in no segment, unlike the MovingPandas <code>StopSplitter</code>, which keeps the boundary fixes of each
stop), and <code>'value-change'</code> (MovingPandas <code>ValueChangeSplitter</code>, where each segment but the last
repeats the first row of the next segment, so <code>rowIds</code> can reference a row twice). Segments need at
least two rows. The output is <code>segmentOffsets</code>, <code>segmentTracks</code> and <code>rowIds</code>
with optional copied <code>positions</code> and <code>timestamps</code>, so a split feeds the next contributor without
readback.</p>
<p>The GPU and CPU split publish the longest prefix of whole segments that fits the segment and row
capacities, in track and row order. <code>status.count</code> is the number of retained segments, and
<code>segmentOffsets[status.count]</code> is the number of retained rows, including zero for an empty prefix.
Use that terminal offset as the exclusive end of <code>rowIds</code> and the optional copied geometry.
<code>status.requiredCount</code> reports the segment count before truncation. <code>status.overflow</code> is 1 if
either capacity prevents retaining all segments. For three two-row segments, capacities of two
segments and six rows give live offsets <code>[0, 2, 4]</code>. Capacities of three segments and three rows
give <code>[0, 2]</code>. Both report <code>requiredCount = 3</code> and <code>overflow = 1</code>.</p>
<p>{/* lens:GPUTrajectorySplit */}</p>
<p>{/* parameters: GPUTrajectorySplit generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputrajectorysplit-parameters"><code>GPUTrajectorySplit</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTrajectorySplit</code>.</p>
<ul>
<li>Packer: <code>getGPUTrajectorySplitParameterValues(settings)</code>, writes <code>GPU_TRAJECTORY_SPLIT_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTrajectorySplitParameterValues</code>:</p>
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
<td><code>maximumGap</code></td>
<td><code>number</code></td>
<td>Mode <code>'gap'</code>: a step strictly longer than this float32 threshold splits. 0 means no limit.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputrajectorythinning"><code>GPUTrajectoryThinning</code></h3>
<p>Minimum-distance and minimum-time generalization (<code>MinDistanceGeneralizer</code>,
<code>MinTimeDeltaGeneralizer</code>): the first and last row of a track are kept, and each kept row is followed
by the first later row at or beyond the tolerance. As with staypoints, the sequential rule is a
bounded forward search plus pointer doubling. The GPU checks up to <code>maximumSearchRows</code> rows per
anchor, default 4,096 and at most 16,777,216. Supply the required one-row uint32
<code>output.status.candidateOverflow</code> to detect searches that hit the cap.</p>
<p>{/* lens:GPUTrajectoryThinning */}</p>
<p>{/* parameters: GPUTrajectoryThinning generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h4 id="gputrajectorythinning-parameters"><code>GPUTrajectoryThinning</code> parameters</h4>
<p>Import from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>: <code>GPUTrajectoryThinning</code>.</p>
<ul>
<li>Packer: <code>getGPUTrajectoryThinningParameterValues(settings)</code>, writes <code>GPU_TRAJECTORY_THINNING_PARAMETER_LENGTH</code> (4) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPUTrajectoryThinningParameterValues</code>:</p>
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
<td><code>tolerance</code></td>
<td><code>number</code></td>
<td>Minimum distance (context length unit) or time (timestamps' unit) between consecutive kept rows.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h3 id="gputrajectorytrackrelativetimes"><code>GPUTrajectoryTrackRelativeTimes</code></h3>
<p>Convert packed signed Int64 word timestamps to float32 ticks after each track's first row.
The contributor subtracts the timestamps on the words before converting. Offsets through
2^24 ticks are exact. On longer spans, nearby timestamps can round to the same float32 tick.
Supply nondecreasing <code>trackOffsets</code> with one terminal entry. Each row finds its track by binary
search, skipping empty tracks. Offsets beyond the input are clamped to the row count, and rows
outside the track ranges stay untouched. Feed the output to a trajectory operation that expects
relative float32 times. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#time-ratio-timestamps">TD-TR</a> also accepts the word
view directly and adds the conversion to its own graph.</p>
<p>{/* lens:GPUTrajectoryTrackRelativeTimes */}</p>
<h3 id="operation-forms-cleaning">Operation forms: cleaning</h3>
<p><code>GPUTrajectorySplitOperation</code> / <code>CPUTrajectorySplitOperation</code> accept logical positions,
timestamps, track offsets, optional parameters, staypoint IDs and value columns according to
<code>mode</code>. Declare <code>rowCount</code>, <code>segmentCapacity</code> and <code>rowCapacity</code>. Outputs include segment offsets,
segment tracks, row IDs, optional compact positions/timestamps, and <code>status.count</code>,
<code>status.overflow</code>, and optional <code>status.requiredCount</code>. In stop mode, forward both available
staypoint loss flags via <code>staypointStatus</code> and provide <code>output.status.candidateOverflow</code> for
their combined value.</p>
<p><code>GPUTrajectoryThinningOperation</code> / <code>CPUTrajectoryThinningOperation</code> accept logical positions,
timestamps, track offsets and parameters; declare row/track counts and output-row <code>capacity</code>.
Outputs include <code>sourceRows</code>, track offsets, optional
<code>sourceSelectionMask</code>, compact columns, required count/overflow/candidateOverflow status values and optional
requiredCount. The GPU's <code>maximumSearchRows</code> bounds sequential
search. Its CPU reference walk is uncapped only when <code>maximumSearchRows</code> is omitted; an
explicit cap can split the retained chain and sets <code>candidateOverflow</code>. Both operation pairs support relative float32 or
signed Int64 word timestamps through <code>timestampFormat</code> and matching temporal metadata.
The graph compiler lowers the GPU forms directly.</p>
<h3 id="operation-forms-stays-triplegs-and-locations">Operation forms: stays, triplegs and locations</h3>
<p><code>GPUTrajectoryStaypointsOperation</code> / <code>CPUTrajectoryStaypointsOperation</code> take logical positions,
timestamps, track offsets and parameters with row count and stay capacity. Outputs are stay
IDs, optional start/end/finish rows, centroids, durations, row-to-stay IDs and draw count;
count, overflow and candidateOverflow are required, and requiredCount is optional.</p>
<p><code>GPUTrajectorySegmentsOperation</code> / <code>CPUTrajectorySegmentsOperation</code> take logical positions,
timestamps, track offsets, row-to-stay IDs and parameters, with optional counted stay table.
Declare row count, tripleg capacity and optional trip capacity. Triplegs and optional trips
each retain their own count/overflow and optional requiredCount/candidateOverflow views.
Forward supplied stay-table loss views when creating trips. These two trajectory operations
support relative float32 or signed Int64 word timestamps through <code>timestampFormat</code>.</p>
<p><code>GPUTrajectoryLocationsOperation</code> / <code>CPUTrajectoryLocationsOperation</code> consume logical stay
centroids, tracks, count and parameters with explicit table <code>capacity</code>. Outputs are location
IDs, optional centers, location count, a required <code>iterationLimitReached</code> word and optional
<code>converged</code>.
Pass <code>staypointStatus.overflow</code> and <code>staypointStatus.candidateOverflow</code> from the source Staypoints
contributor. Independently supplied tables can omit <code>staypointStatus</code>. To distinguish source loss
from solver exhaustion,
request <code>output.status.complete</code> to determine whether the location result is whole. Source loss
suppresses all location labels/counts even when <code>converged=1</code> and <code>iterationLimitReached=0</code>:
convergence alone does not certify complete input. Keep this separate from the location-iteration
handoff to mobility indicators described above.
Explicit CPU iteration budgets use bounded hook/compress rounds too. An omitted CPU budget uses
complete connected components only when <code>output.status.iterationCount</code> is not requested; requesting
iterationCount selects bounded rounds with default budget 32. Use completeness and solver evidence
together. The graph compiler lowers the GPU forms directly.</p>
<h3 id="row-domains-and-gathers">Row domains and gathers</h3>
<p>Thinning <code>sourceRows</code> maps the stored compact prefix to original fix rows. Optional
<code>sourceSelectionMask</code> selects rows in the original input-row domain. The mask is computed before compact capacity clamping, so it
can select more rows than fit in <code>[0, output.status.count)</code>. Gather positions and timestamps using
only the stored <code>sourceRows</code> prefix; Int64 timestamps require both words. Do not count selected
source rows as successfully stored output rows.
Split row IDs may repeat at value-change boundaries. Do not use an input-row mask as a compact
output mask. Construct the compact stop-table mask as <code>stopRow &#x3C; stops.status.count</code>; use stop start/end
row gathers to recover times from the original fix column, not from stop-table row numbers.
Staypoint inputs support a per-fix <code>mask</code> and <code>missingFixPolicy: 'break'</code>; a zero mask or
nonfinite position breaks the stay chain, including at the first or final fix. Missing fixes do
not extend duration or add a centroid coordinate. <code>output.status.missingFixCount</code> counts the
missing fixes owned by live tracks, excluding unowned resident capacity rows; it is separate
from capacity loss and search truncation.
Missing/nonfinite fixes break usable movement evidence; a missing mode or location key is a
separate categorical absence. Forward producer loss flags before interpreting downstream counts:
each <code>overflow</code> and <code>candidateOverflow</code> input is a one-word <code>uint32</code> scalar, not a per-fix mask.
Locations accept them as <code>staypointStatus.overflow</code> / <code>staypointStatus.candidateOverflow</code>;
mobility accepts <code>staypoints.status</code> / <code>triplegs.status</code> flags (flattened beside each table's
<code>count</code> in the pure CPU input).</p>
<p><code>gyrationCenter</code> defaults to <code>'spherical-mean'</code> for great-circle <code>radiusOfGyration</code> in every form:
it normalizes the mean unit direction. Planar contexts default to <code>'coordinate-mean'</code>.
Explicit <code>'coordinate-mean'</code> retains the scikit-mobility arithmetic longitude/latitude convention;
explicit <code>'spherical-mean'</code> requires a great-circle spatial context.
Both choices return RMS distance in context length units. If the mean direction has magnitude
at most <code>1e-6</code> per row (for example balanced antipodal fixes), the spherical center is undefined
and gyration is NaN. Two equally weighted equatorial stays at <code>[-1,1]</code> or <code>[179,-179]</code> both have
default gyration <code>R * pi/180</code>, half their two-degree equatorial jump length. Explicit arithmetic
centering on <code>[179,-179]</code> instead gives <code>R * 179*pi/180</code>.
The GPU spherical center uses compensated unit-vector sums so repeated directions do not drift
with track length or hide cancellation. Identical staypoint positions retain their stored center
and give exactly zero gyration in every form.</p>
<p><code>modeSpeedUpperBoundsFloat32</code> gives exclusive class upper bounds in length per timestamp unit.
Bounds must remain strictly ascending after float32 encoding. The existing convention remains: internal bounds are exclusive,
and the last class is unbounded even with a finite last entry. Use <code>Infinity</code> for that last
entry to state the intent. Convert every cutoff to length per timestamp unit before passing it
(e.g. metres per millisecond for epoch-ms input).</p>
<p>Each encoded step length is added in trajectory row order with binary32 rounding at every step.
Classification uses the strict comparison <code>length &#x3C; duration * encodedBound</code>, with the exact
product of the binary32 operands. For <code>length=5</code>, <code>duration=25</code> and
<code>encodedBound=f32(0.2)=0.20000000298023224</code>, the product is <code>5.000000074505806</code>, so the result is
bin zero. Dividing and rounding <code>5/25</code> first would lose that distinction. As a multistep control,
fifteen steps of <code>0.277777761220932</code> accumulated in binary32 give <code>4.166666030883789</code> in one time
unit, below the encoded 15 km/h bound <code>f32(15/3.6)=4.166666507720947</code> metres per second: bin zero.</p>
<p>Use <code>modes</code> for caller-assigned classes, or speed bounds for predicted classes; omit <code>modes</code>
when predicting from speed. <code>unknownModePolicy: 'last-bin'</code> retains the legacy treatment of
out-of-range IDs; <code>'exclude'</code> drops them. The missing key <code>0xffffffff</code> is excluded under both
policies. If <code>modes</code> is supplied, a requested <code>predictedModes</code> receives <code>0xffffffff</code> in every
capacity row, including the inactive tail; those sentinels describe the absence of a prediction.</p>
<p><a id="stops-to-a-cell-period-cube"></a></p>
<h3 id="addstopvaluecuberecipe"><code>addStopValueCubeRecipe</code></h3>
<p><code>addStopValueCubeRecipe</code> gathers signed Int64 timestamps through compact stop <code>startRows</code> or
<code>finishRows</code> (<code>time: 'start' | 'finish'</code>), then masks rows beyond <code>stops.status.count</code>. The original
timestamp unit and <code>temporalContext</code> must agree with the fixed periods. Cell keys join to one
fixed dictionary; <code>GPUKeyLookup.output.rightRows</code> feeds <code>GPUValueCube.cells</code>, and values of one
produce <code>GPUValueCube.output.validCount</code> in <code>cell * periodCount + period</code> order. The recipe
returns that view as <code>outputs.validCount</code>. Dictionary order
must also match the spatial weights' row order. Allocate at least one row each for
<code>stops.centroids</code>, <code>stops.startRows</code> and <code>stops.finishRows</code>, even when <code>stops.status.count</code>
is zero: zero-capacity stop inputs are currently rejected during declaration. A zero live
count with those allocated rows represents no observed stops. Empty observed bins are zero. Forward stop
<code>overflow</code>/<code>candidateOverflow</code>, per-slice loss and weights loss: incomplete cubes suppress to
zero with status evidence, so a zero alone cannot establish an observed empty bin.</p>
<p>For pre-existing per-slice tables, align every slice to that dictionary, zero-fill absent keys,
and transpose slice-major rows into cell-major cube storage before downstream analysis.</p>`};export{e as default};