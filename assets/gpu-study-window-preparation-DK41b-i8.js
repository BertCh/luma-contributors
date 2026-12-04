import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,n as r,r as i,t as a}from"./prepared-geometry-snapshot-kR92l970.js";import{c as o,d as s,n as c}from"./construction-snapshot-DoJVhTks.js";import{t as l}from"./gpu-scan-DYqXBYCv.js";import{b as u,s as d}from"./spatial-context-DmS4L1rK.js";import{i as f,t as p}from"./polygon-rasterization-parameters-CjfCVhIk.js";import{t as ee}from"./gpu-polygon-rasterization-DFOO54oP.js";import{C as te,D as ne,_ as m,j as h,m as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as re}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as ie}from"./polygon-edge-slabs-9tNOwXgl.js";import{i as v,r as ae,t as oe}from"./study-window-wgsl-b-lhXA3-.js";import{t as y}from"./compensated-sum-wgsl-BN0GHFR_.js";import{r as b,u as x}from"./wgsl-common-BKrfDSni.js";import{s as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as se}from"./exact-geometry-wgsl-CRlROAfp.js";import{n as C}from"./exact-orientation-wgsl-Dp1z44NC.js";function ce(e,t){let{id:n,operation:r,rings:i,ringStride:a,summary:o}=t,c=i.length/a,l=Math.ceil(c/2),u={name:`partials`,view:s(e,`${n}-summary-partials`,`float32`,11*l),type:`f32`,access:`read_write`},d=[S(e,{id:`${n}-summary-partials`,operation:r,variant:`summary-partials`,invocationCount:l,declarations:y,bindings:[{name:`rings`,view:i,type:`f32`,access:`read`},u],body:`let ring = 2u * index;
  let source = ringsOffset + ${a}u * ring;
  let base = partialsOffset + 11u * index;
  let accepted = rings[source + 9u] != 0.0;
  ${[0,1,2].map(e=>`partials[base + ${2*e}u] = select(0.0, rings[source + ${e}u], accepted);
  partials[base + ${2*e+1}u] = 0.0;`).join(`
  `)}
  let hasBounds = accepted && rings[source + 2u] > 0.0;
  partials[base + 6u] = select(3.402823466e38, rings[source + 4u], hasBounds);
  partials[base + 7u] = select(3.402823466e38, rings[source + 5u], hasBounds);
  partials[base + 8u] = select(-3.402823466e38, rings[source + 6u], hasBounds);
  partials[base + 9u] = select(-3.402823466e38, rings[source + 7u], hasBounds);
  partials[base + 10u] = select(0.0, rings[source + 3u], accepted);
  if (ring + 1u < ${c}u) {
    let partner = source + ${a}u;
    let partnerAccepted = rings[partner + 9u] != 0.0;
    ${[0,1,2].map(e=>`let total${e} = addCompensatedValue(vec2f(partials[base + ${2*e}u], 0.0), select(0.0, rings[partner + ${e}u], partnerAccepted));
    partials[base + ${2*e}u] = total${e}.x;
    partials[base + ${2*e+1}u] = total${e}.y;`).join(`
    `)}
    if (partnerAccepted) {
      partials[base + 10u] = f32(u32(partials[base + 10u]) | u32(rings[partner + 3u]));
      if (rings[partner + 2u] > 0.0) {
        partials[base + 6u] = min(partials[base + 6u], rings[partner + 4u]);
        partials[base + 7u] = min(partials[base + 7u], rings[partner + 5u]);
        partials[base + 8u] = max(partials[base + 8u], rings[partner + 6u]);
        partials[base + 9u] = max(partials[base + 9u], rings[partner + 7u]);
      }
    }
  }`})];for(let t=1;t<l;t*=2)d.push(S(e,{id:`${n}-summary-reduce-${t}`,operation:r,variant:`summary-reduce`,invocationCount:Math.ceil(l/(2*t)),bindings:[u],declarations:`${y}
  override SUMMARY_DISTANCE: u32;
  override SUMMARY_PARTIAL_COUNT: u32;`,constants:{SUMMARY_DISTANCE:t,SUMMARY_PARTIAL_COUNT:l},body:`let left = index * (2u * SUMMARY_DISTANCE);
  let right = left + SUMMARY_DISTANCE;
  if (right >= SUMMARY_PARTIAL_COUNT) { return; }
  let base = partialsOffset + 11u * left;
  let partner = partialsOffset + 11u * right;
  ${[0,2,4].map(e=>`let total${e} = addCompensatedValue(addCompensatedValue(
    vec2f(partials[base + ${e}u], partials[base + ${e+1}u]), partials[partner + ${e}u]), partials[partner + ${e+1}u]);
  partials[base + ${e}u] = total${e}.x;
  partials[base + ${e+1}u] = total${e}.y;`).join(`
  `)}
  partials[base + 6u] = min(partials[base + 6u], partials[partner + 6u]);
  partials[base + 7u] = min(partials[base + 7u], partials[partner + 7u]);
  partials[base + 8u] = max(partials[base + 8u], partials[partner + 8u]);
  partials[base + 9u] = max(partials[base + 9u], partials[partner + 9u]);
  partials[base + 10u] = f32(u32(partials[base + 10u]) | u32(partials[partner + 10u]));`}));return d.push(S(e,{id:`${n}-summarize`,operation:r,variant:`summarize`,invocationCount:1,bindings:[{...u,access:`read`},{name:`summary`,view:o,type:`f32`,access:`read_write`}],declarations:`${b}${x}`,body:`let area = partials[partialsOffset] + partials[partialsOffset + 1u];
  var flags = u32(partials[partialsOffset + 10u]);
  if (!isFiniteBits(area) || area <= 0.0) { flags |= 2u; }
  var minimum = vec2f(partials[partialsOffset + 6u], partials[partialsOffset + 7u]);
  var maximum = vec2f(partials[partialsOffset + 8u], partials[partialsOffset + 9u]);
  if (any(minimum > maximum)) { minimum = vec2f(getNaN()); maximum = minimum; }
  summary[summaryOffset] = minimum.x;
  summary[summaryOffset + 1u] = minimum.y;
  summary[summaryOffset + 2u] = maximum.x;
  summary[summaryOffset + 3u] = maximum.y;
  summary[summaryOffset + 4u] = area;
  summary[summaryOffset + 5u] = partials[partialsOffset + 2u] + partials[partialsOffset + 3u];
  summary[summaryOffset + 6u] = partials[partialsOffset + 4u] + partials[partialsOffset + 5u];
  summary[summaryOffset + 7u] = f32(flags);`})),d}var w=`GPUStudyWindowPreparation`,T=10,E=1048576,D=4294967294,O=1024,k=4,A=4,j=256,le=16,M=class{kind=`polygon`;id;spatialContext;vertexCount;props;sampleGrid;encodedBuildCount=0;graph;views;ownedBuffers=[];failedDeclaration=!1;retryViews;rebuildGeneration=new Uint32Array([1,0]);encodingRequestPending=!0;constructor(e){let t=c(e,[`id`,`spatialContext`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`samplingGrid`,`crossingCapacity`,`slabEntryCapacity`,`rebuildWhen`,`output`]),n=Object.freeze([...t.samplingGrid??[256,256]]),r=Object.freeze({...t,samplingGrid:n,...t.spatialContext?{spatialContext:o(t.spatialContext)}:{},...t.output?{output:c(t.output,[`summary`])}:{}});this.id=r.id??`study-window`,this.spatialContext=u(this.id,r.spatialContext,d),this.props=r,this.vertexCount=r.positions.length,this.sampleGrid=n;let{id:i,sampleGrid:a}=this;h(r.positions,[`float32x2`],`${i} positions`);for(let e of[`featureOffsets`,`polygonOffsets`,`ringOffsets`])h(r[e],[`uint32`],`${i} ${e}`);if(r.featureOffsets.length!==2)throw Error(`${i} study window needs exactly one feature (featureOffsets of length 2)`);if(this.vertexCount<3||r.ringOffsets.length<2||r.polygonOffsets.length<2)throw Error(`${i} study window needs at least one ring of 3 or more vertices`);if(a.length!==2||!a.every(e=>Number.isInteger(e)&&e>0)||a[0]*a[1]>E)throw Error(`${i} samplingGrid must be two positive integers with a product of at most 1048576`);if(m(i,`crossingCapacity`,r.crossingCapacity??4*a[1]*(r.ringOffsets.length-1),2,D),r.slabEntryCapacity!==void 0&&m(i,`slabEntryCapacity`,r.slabEntryCapacity,1,D),r.output?.summary&&(h(r.output.summary,[`float32`],`${i} output.summary`),r.output.summary.length!==8))throw Error(`${i} output.summary must contain 8 float32 values`);_(i,[r.output?.summary],[r.positions,r.featureOffsets,r.polygonOffsets,r.ringOffsets])}getViews(e){let t=this.views;if(!this.isDeclaredIn(e)||!t)throw Error(`${this.id} study window needs graph.add before its consumers`);return t}isDeclaredIn(e){return this.graph!==void 0&&this.graph===e}recoverFailedDeclaration(){this.destroy(),this.failedDeclaration=!0}setRetryViews(e,r){t(this.id,this.failedDeclaration&&!this.graph,`setRetryViews requires a failed declaration and a fresh graph before graph.add`);let i=c(r,[`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`output`]),a=Object.freeze({...i,...i.output?{output:c(i.output,[`summary`])}:{}});for(let r of[`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`])t(this.id,!!a[r],`retry ${r} must supply the original view`),n(e,this.id,r,this.props[r],a[r]);this.props.output?.summary&&(t(this.id,!!a.output?.summary,`retry output.summary must supply the original caller-owned view`),n(e,this.id,`output.summary`,this.props.output.summary,a.output.summary)),this.retryViews={graph:e,inputs:a}}invalidate(){a(this.rebuildGeneration),this.encodingRequestPending=!0}destroy(){for(let e of this.ownedBuffers)e.destroy();this.views=void 0,this.ownedBuffers=[],this.graph=void 0,this.retryViews=void 0,this.rebuildGeneration.set([1,0]),this.encodingRequestPending=!0}createPersistentView(t,n,r,i){let a=t.device.createBuffer({id:`${this.id}-${n}`,byteLength:Math.max(i,1)*(r===`uint32x2`?8:4),usage:e.STORAGE|e.COPY_SRC|e.COPY_DST});return this.ownedBuffers.push(a),g(t,`${this.id}-${n}`,a,r,i)}getCommandNodes(e){if(this.graph)throw Error(`${this.id} is already added to a graph`);try{t(this.id,!this.retryViews||this.retryViews.graph===e,`retry views must belong to the target graph selected by setRetryViews`);let n=this.createCommandNodes(e);return this.graph=e,this.failedDeclaration=!1,this.retryViews=void 0,n}catch(e){throw this.destroy(),this.failedDeclaration=!0,e}}createCommandNodes(e){let{id:t,vertexCount:n,sampleGrid:o}=this,u=this.failedDeclaration?i(e,this.id,this.props,this.retryViews?.inputs):this.props;if(this.failedDeclaration&&u.output&&(u={...u,output:i(e,`${this.id}-output`,u.output,this.retryViews?.inputs.output)}),this.graph)throw Error(`${t} is already added to a graph`);let d=u.ringOffsets.length-1,m=o[0]*o[1];ne(t,e,[u.positions,u.featureOffsets,u.polygonOffsets,u.ringOffsets,u.output?.summary]),re(e,t,{positions:u.positions,featureOffsets:u.featureOffsets,polygonOffsets:u.polygonOffsets,ringOffsets:u.ringOffsets,summary:u.output?.summary});let h=Math.floor(n/A)+1,g=Math.min(Math.max(0,Math.floor(e.device.limits.maxStorageBufferBindingSize/8)-n),u.slabEntryCapacity??Math.max(k*n,O)),_=ae({vertexCount:n,slabOffsetCount:h+1,slabEntryCount:n+g,sampleCellCapacity:m}),y=u.crossingCapacity??4*o[1]*d;for(let[r,i]of[[`ring terms`,9*n*4],[`edges`,4*n*4],[`rings`,T*d*4],[`ring summary partials`,11*Math.ceil(d/2)*4],[`sample scan`,(m+1)*4],[`slab entries`,(n+g)*8],[`slab offsets`,(h+1)*4],[`slab parameters`,24],[`packed window`,_.length*4],[`raster crossings`,y*4],[`raster sort histogram`,Math.ceil(y/j)*le*4]])te(e.device,t,r,i,`reduce vertices, samplingGrid or capacities`);let E=r(e,{id:t,views:{positions:u.positions,featureOffsets:u.featureOffsets,polygonOffsets:u.polygonOffsets,ringOffsets:u.ringOffsets},generation:this.rebuildGeneration,ownedBuffers:this.ownedBuffers,recordEncoding:e=>{this.encodingRequestPending?this.encodedBuildCount++:this.props.rebuildWhen?.(e)&&(a(this.rebuildGeneration),this.encodedBuildCount++),this.encodingRequestPending=!1}});u={...c(u,[`id`,`spatialContext`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`samplingGrid`,`crossingCapacity`,`slabEntryCapacity`,`rebuildWhen`,`output`]),...E.views};let D=this.createPersistentView(e,`edges`,`float32`,4*n),M=this.createPersistentView(e,`summary`,`float32`,8),N=s(e,`${t}-terms`,`float32`,9*n),P=s(e,`${t}-rings`,`float32`,T*d),F=this.createPersistentView(e,`sample-cells`,`uint32`,m),I=this.createPersistentView(e,`sample-cell-count`,`uint32`,1),L={name:`positions`,view:u.positions,type:`f32`,access:`read`},R={name:`ringOffsets`,view:u.ringOffsets,type:`u32`,access:`read`},z={name:`rings`,view:P,type:`f32`,access:`read`},B={name:`summary`,view:M,type:`f32`,access:`read`},V=f(`findRing`,`ringOffsets`,d),H=`fn readVertex(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + 2u * vertex], positions[positionsOffset + 2u * vertex + 1u]);
}`,U=[S(e,{id:`${t}-ring-terms`,operation:w,variant:`ring-terms`,bindings:[L,R,{name:`terms`,view:N,type:`f32`,access:`read_write`}],invocationCount:n,declarations:`${V}${H}${C}${b}`,body:`let base = termsOffset + 9u * index;
  for (var slot = 0u; slot < 4u; slot++) { terms[base + slot] = 0.0; }
  terms[base + 4u] = 3.402823466e38;
  terms[base + 5u] = 3.402823466e38;
  terms[base + 6u] = -3.402823466e38;
  terms[base + 7u] = -3.402823466e38;
  terms[base + 8u] = 0.0;
  let ring = findRing(index);
  if (ring == 0xffffffffu) { return; }
  let first = ringOffsets[ringOffsetsOffset + ring];
  let end = ringOffsets[ringOffsetsOffset + ring + 1u];
  let next = select(index + 1u, first, index + 1u == end);
  let startPosition = readVertex(index);
  let endPosition = readVertex(next);
  let origin = readVertex(first);
  // One exact predicate call site; uncertified orientations must not discard a ring.
  terms[base + 8u] = select(0.0, 1.0, orientSign(origin, startPosition, endPosition) != 0);
  let relativeStart = startPosition - origin;
  let relativeEnd = endPosition - origin;
  let forward = relativeStart.x * relativeEnd.y;
  let backward = relativeStart.y * relativeEnd.x;
  var determinant = forward - backward;
  if (!isFiniteBits(startPosition.x) || !isFiniteBits(startPosition.y) ||
      !isFiniteBits(endPosition.x) || !isFiniteBits(endPosition.y)) { determinant = getNaN(); }
  terms[base] = determinant;
  terms[base + 1u] = abs(forward) + abs(backward);
  terms[base + 2u] = distance(startPosition, endPosition);
  terms[base + 3u] = 1.0;
  if (isFiniteBits(startPosition.x) && isFiniteBits(startPosition.y)) {
    terms[base + 4u] = startPosition.x;
    terms[base + 5u] = startPosition.y;
    terms[base + 6u] = startPosition.x;
    terms[base + 7u] = startPosition.y;
  }`})];for(let r=1;r<n;r*=2)U.push(S(e,{id:`${t}-ring-reduce-${r}`,operation:w,variant:`ring-reduce`,bindings:[R,{name:`terms`,view:N,type:`f32`,access:`read_write`}],invocationCount:n,declarations:`${V}\noverride TREE_STRIDE: u32;`,constants:{TREE_STRIDE:r},body:`let ring = findRing(index);
  if (ring == 0xffffffffu) { return; }
  let first = ringOffsets[ringOffsetsOffset + ring];
  let end = ringOffsets[ringOffsetsOffset + ring + 1u];
  if ((index - first) % (2u * TREE_STRIDE) != 0u || index + TREE_STRIDE >= end) { return; }
  let base = termsOffset + 9u * index;
  let partner = termsOffset + 9u * (index + TREE_STRIDE);
  for (var slot = 0u; slot < 4u; slot++) { terms[base + slot] += terms[partner + slot]; }
  for (var slot = 4u; slot < 6u; slot++) { terms[base + slot] = min(terms[base + slot], terms[partner + slot]); }
  for (var slot = 6u; slot < 8u; slot++) { terms[base + slot] = max(terms[base + slot], terms[partner + slot]); }
  terms[base + 8u] += terms[partner + 8u];`}));U.push(S(e,{id:`${t}-ring-orientation`,operation:w,variant:`ring-orientation`,bindings:[R,{name:`polygonOffsets`,view:u.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:u.featureOffsets,type:`u32`,access:`read`},{name:`terms`,view:N,type:`f32`,access:`read`},{...z,access:`read_write`}],invocationCount:d,declarations:`${x}${f(`findPolygon`,`polygonOffsets`,u.polygonOffsets.length-1)}`,body:`let base = ringsOffset + ${T}u * index;
  for (var slot = 0u; slot < ${T}u; slot++) { rings[base + slot] = 0.0; }
  let polygon = findPolygon(index);
  if (polygon == 0xffffffffu || polygon < featureOffsets[featureOffsetsOffset] ||
      polygon >= featureOffsets[featureOffsetsOffset + 1u]) { return; }
  let first = ringOffsets[ringOffsetsOffset + index];
  let end = ringOffsets[ringOffsetsOffset + index + 1u];
  if (end - first < 3u) { return; }
  let source = termsOffset + 9u * first;
  if (terms[source + 8u] == 0.0) { return; }
  rings[base + 9u] = 1.0;
  let doubledArea = terms[source];
  let role = select(-1.0, 1.0, index == polygonOffsets[polygonOffsetsOffset + polygon]);
  rings[base] = select(0.0, abs(doubledArea) * 0.5 * role, end - first >= 3u);
  rings[base + 1u] = terms[source + 2u];
  rings[base + 2u] = terms[source + 3u];
  let errorBound = ${8*2**-23*(1+Math.ceil(Math.log2(n)))} * terms[source + 1u];
  if (!isFiniteBits(doubledArea) || abs(doubledArea) <= errorBound) {
    rings[base + 3u] = 1.0;
  }
  for (var slot = 4u; slot < 8u; slot++) { rings[base + slot] = terms[source + slot]; }
  rings[base + 8u] = sign(doubledArea) * role;`}),S(e,{id:`${t}-orient-edges`,operation:w,variant:`orient-edges`,bindings:[L,R,z,{name:`edges`,view:D,type:`f32`,access:`read_write`}],invocationCount:n,declarations:`${V}${H}${b}`,body:`let base = edgesOffset + 4u * index;
  for (var slot = 0u; slot < 4u; slot++) { edges[base + slot] = getNaN(); }
  let ring = findRing(index);
  if (ring == 0xffffffffu) { return; }
  let ringBase = ringsOffset + ${T}u * ring;
  if (rings[ringBase + 9u] == 0.0) { return; }
  let first = ringOffsets[ringOffsetsOffset + ring];
  let end = ringOffsets[ringOffsetsOffset + ring + 1u];
  let next = select(index + 1u, first, index + 1u == end);
  let reverse = rings[ringBase + 8u] < 0.0;
  let startPosition = readVertex(select(index, next, reverse));
  let endPosition = readVertex(select(next, index, reverse));
  edges[base] = startPosition.x;
  edges[base + 1u] = startPosition.y;
  edges[base + 2u] = endPosition.x;
  edges[base + 3u] = endPosition.y;`}),...ce(e,{id:t,operation:w,rings:P,ringStride:T,summary:M}));let{nodes:ue,slabs:W}=ie(e,{id:t,operation:w,owner:`feature`,positions:u.positions,featureOffsets:u.featureOffsets,polygonOffsets:u.polygonOffsets,ringOffsets:u.ringOffsets,entryCapacity:u.slabEntryCapacity});U.push(...ue);let G={...W,params:this.createPersistentView(e,`edge-slab-params`,`uint32`,W.params.length),slabOffsets:this.createPersistentView(e,`edge-slab-offsets`,`uint32`,W.slabOffsets.length),slabEntries:this.createPersistentView(e,`edge-slab-entries`,`uint32x2`,W.slabEntries.length)};for(let n of[`params`,`slabOffsets`,`slabEntries`]){let r=W[n].length*(n===`slabEntries`?2:1);U.push(S(e,{id:`${t}-edges-copy-${n}`,operation:w,variant:`copy-words`,bindings:[{name:`source`,view:W[n],type:`u32`,access:`read`},{name:`destination`,view:G[n],type:`u32`,access:`read_write`}],invocationCount:Math.max(r,1),declarations:`const WORD_COUNT: u32 = ${r}u;`,body:`if (index >= WORD_COUNT) { return; }
  destination[destinationOffset + index] = source[sourceOffset + index];`}))}let K=s(e,`${t}-sample-parameters`,`float32`,4),q=s(e,`${t}-sample-zones`,`uint32`,m),J=s(e,`${t}-sample-boundary`,`uint32`,m),Y=s(e,`${t}-sample-overflow`,`uint32`,1);U.push(S(e,{id:`${t}-sample-parameters`,operation:w,variant:`sample-parameters`,bindings:[B,{name:`parameters`,view:K,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`fn readSummary(slot: u32) -> f32 { return summary[summaryOffset + slot]; }
${v(o,`readSummary`)}`,body:`let cell = getStudyWindowSampleCell(0u);
  parameters[parametersOffset] = cell.x;
  parameters[parametersOffset + 1u] = cell.y;
  parameters[parametersOffset + 2u] = cell.z;
  parameters[parametersOffset + 3u] = cell.w;`}),...new ee({id:`${t}-raster`,spatialContext:this.spatialContext,grid:{width:o[0],height:o[1],affine:[1,0,0,0,1,0],pixelInterpretation:`area`},parameters:K,positions:u.positions,featureOffsets:u.featureOffsets,polygonOffsets:u.polygonOffsets,ringOffsets:u.ringOffsets,crossingCapacity:u.crossingCapacity??4*o[1]*d,output:{zones:q,boundary:J,status:{overflow:Y}}}).getCommandNodes(e)),U.push(S(e,{id:`${t}-sample-overflow-recovery`,operation:w,variant:`sample-overflow-recovery`,bindings:[B,{name:`edges`,view:D,type:`f32`,access:`read`},{name:`overflow`,view:Y,type:`u32`,access:`read`},{name:`zones`,view:q,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`${C}${se}
fn readSummary(slot: u32) -> f32 { return summary[summaryOffset + slot]; }
${v(o,`readSummary`)}`,body:`if (overflow[overflowOffset] == 0u) { return; }
  let cell = getStudyWindowSampleCell(index);
  let center = cell.xy + 0.5 * cell.zw;
  let probe = ExactProbe(center, center, center, EXACT_PROBE_POINT);
  var winding = 0;
  for (var vertex = 0u; vertex < ${n}u; vertex++) {
    let base = edgesOffset + 4u * vertex;
    let startPosition = vec2f(edges[base], edges[base + 1u]);
    let endPosition = vec2f(edges[base + 2u], edges[base + 3u]);
    if (!isFiniteBits(startPosition.x) || !isFiniteBits(startPosition.y) ||
        !isFiniteBits(endPosition.x) || !isFiniteBits(endPosition.y)) { continue; }
    winding += exactProbeCrossing(probe, startPosition, endPosition).x;
  }
  zones[zonesOffset + index] = select(${p}u, 0u, (winding & 1) != 0);`}));let X=s(e,`${t}-sample-counts`,`uint32`,m+1),Z=s(e,`${t}-sample-offsets`,`uint32`,m+1);U.push(S(e,{id:`${t}-sample-count`,operation:w,variant:`sample-count`,bindings:[{name:`zones`,view:q,type:`u32`,access:`read`},{name:`boundary`,view:J,type:`u32`,access:`read`},{name:`counts`,view:X,type:`u32`,access:`read_write`}],invocationCount:m+1,body:`var count = 0u;
  if (index < ${m}u) {
    count = select(0u, 1u, zones[zonesOffset + index] != ${p}u || boundary[boundaryOffset + index] != 0u);
  }
  counts[countsOffset + index] = count;`}),...new l({id:`${t}-sample-scan`,input:X,output:Z,mode:`exclusive`}).getCommandNodes(e),S(e,{id:`${t}-sample-compact`,operation:w,variant:`sample-compact`,bindings:[{name:`counts`,view:X,type:`u32`,access:`read`},{name:`offsets`,view:Z,type:`u32`,access:`read`},{name:`boundary`,view:J,type:`u32`,access:`read`},{name:`sampleCells`,view:F,type:`u32`,access:`read_write`},{name:`sampleCellCount`,view:I,type:`u32`,access:`read_write`}],invocationCount:m+1,body:`let count = offsets[offsetsOffset + ${m}u];
  if (index == ${m}u) { sampleCellCount[sampleCellCountOffset] = count; return; }
  if (index >= count) { sampleCells[sampleCellsOffset + index] = 0u; }
  if (counts[countsOffset + index] != 0u) {
    sampleCells[sampleCellsOffset + offsets[offsetsOffset + index]] = index |
      select(0u, ${oe}u, boundary[boundaryOffset + index] != 0u);
  }`}));let Q=_,$=this.createPersistentView(e,`packed`,`uint32`,Q.length);for(let[n,r,i]of[[`summary`,M,M.length],[`edges`,D,D.length],[`slabParams`,G.params,G.params.length],[`slabOffsets`,G.slabOffsets,G.slabOffsets.length],[`slabEntries`,G.slabEntries,2*G.slabEntries.length],[`sampleCellCount`,I,1],[`sampleCells`,F,m]])U.push(S(e,{id:`${t}-pack-${n}`,operation:w,variant:`pack`,bindings:[{name:`source`,view:r,type:`u32`,access:`read`},{name:`packed`,view:$,type:`u32`,access:`read_write`}],invocationCount:i,declarations:`override DESTINATION_OFFSET: u32;`,constants:{DESTINATION_OFFSET:Q[n]},body:`packed[packedOffset + DESTINATION_OFFSET + index] = source[sourceOffset + index];`}));return u.output?.summary&&U.push(S(e,{id:`${t}-copy-summary`,operation:w,variant:`copy-summary`,bindings:[B,{name:`destination`,view:u.output.summary,type:`f32`,access:`read_write`}],invocationCount:8,body:`destination[destinationOffset + index] = summary[summaryOffset + index];`})),this.views={edges:D,summary:M,slabs:G,sampleCells:F,sampleCellCount:I,sampleGrid:o,packed:$},[...E.nodes,...U,E.commit(U)]}};export{M as t};