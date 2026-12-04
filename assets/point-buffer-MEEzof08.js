import{o as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,n as r,t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as a,m as o,n as s,y as c}from"./construction-snapshot-DoJVhTks.js";import{b as l,g as u}from"./spatial-context-DmS4L1rK.js";import{n as d}from"./earth-DODowzP2.js";import{s as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as p}from"./wgsl-common-BKrfDSni.js";import{_ as m,j as h,u as g,v as _,w as v,x as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as b,i as x,n as S,o as C,r as w,t as T}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as E}from"./define-run-CmSjKmXo.js";import{d as D,o as O,s as k}from"./pointer-overlay-BrluZLp7.js";import{t as A}from"./lightning-C0gvbE9a.js";import{Th as j}from"./entry-preview-BpX85BBF.js";var M=256,N=16777216,P=1e4,F=d;function I(e,n=new Float32Array(2)){y(`GPUPointBuffer`,`radius`,e),t(`GPUPointBuffer`,e>0,`radius must be positive`);let r=Math.fround(e);return t(`GPUPointBuffer`,Number.isFinite(r)&&r>0,`radius after float32 conversion must be finite and positive; received ${e}, encoded ${r}`),t(`GPUPointBuffer`,n.length>=2,`target.length received ${n.length}; must be at least GPU_POINT_BUFFER_PARAMETER_LENGTH (2)`),n[0]=r,n[1]=0,n}var L=class{id;estimatedCommandNodeCount;chunkPlan;props;coordinateSystem;constructor(e){let n=s(e,[`id`,`points`,`parameters`,`offsets`,`verticesPerRing`,`spatialContext`]);this.id=n.id??`point-buffer`;let{spatialContext:r}=n;t(this.id,r!=null,r===null?`spatialContext received null; supply a context object`:`spatialContext is required; supply a context object`);let i=l(this.id,r,{coordinateSpaces:[`planar`,`longitude-latitude`],metricsByCoordinateSpace:{planar:[`native`],"longitude-latitude":[`great-circle`]},measure:`distance`}),a=Object.freeze({...n,spatialContext:i});this.props=a,this.coordinateSystem=i.coordinateSpace===`planar`?`planar`:`geographic`;let o=u(i);t(this.id,this.coordinateSystem===`planar`?o===`native`||o===`meters`:o===`meters`&&(i.sphereRadius===void 0||i.sphereRadius===F),`spatialContext received units ${i.units} and sphereRadius ${i.sphereRadius}; use native planar units or great-circle meters on sphereRadius ${F}`),this.chunkPlan=w(this.id,{points:a.points});for(let[e,t]of[[`points`,a.points],[`offsets`,a.offsets]])for(let n of g(t))c(n,[`float32x2`],`${this.id} ${e}`);m(this.id,`verticesPerRing`,a.verticesPerRing,3);let d=g(a.offsets);t(this.id,d.length===this.chunkPlan.chunks.length,`offsets must match points chunk count with whole rings per chunk`);let f=BigInt(a.points.length)*BigInt(a.verticesPerRing);t(this.id,f<=BigInt(T),`points.length * verticesPerRing (${f}) must not exceed GRAPH_CHUNK_MAXIMUM_ROW_COUNT (${T})`),t(this.id,a.offsets.length===a.points.length*a.verticesPerRing,`offsets must have verticesPerRing rows per point`);for(let e of this.chunkPlan.chunks)t(this.id,d[e.chunkIndex].length===e.length*a.verticesPerRing,`offsets chunk ${e.chunkIndex} must have verticesPerRing rows per points chunk row`);x(this.id,{offsets:a.offsets}),v(this.id,[a.offsets],[a.points,a.parameters]),this.estimatedCommandNodeCount=1+this.chunkPlan.nonemptyChunkCount,_(this.id,this.estimatedCommandNodeCount),h(a.parameters,[`float32`],`${this.id} parameters`),t(this.id,a.parameters.length>=2,`parameters must have at least 2 rows`)}getCommandNodes(t){let{points:r,parameters:s,offsets:c,verticesPerRing:l}=this.props,u=this.coordinateSystem;if(C(t,this.id,this.chunkPlan),b(t,this.id,{parameters:s,offsets:c}),this.chunkPlan.nonemptyChunkCount===0)return[];let d=`let clampedLatitude = clamp(centerLatitude, -90.0, 90.0);
  let phi = clampedLatitude * DEGREES_TO_RADIANS;
  let delta = radius / EARTH_RADIUS_METERS;
  let sinDelta = sin(delta);
  let cosDelta = cos(delta);
  let halfSine = sin(delta * 0.5);
  let versine = 2.0 * halfSine * halfSine;
  let nearPole = abs(clampedLatitude) > 45.0;
  let coLatitude = (90.0 - abs(clampedLatitude)) * DEGREES_TO_RADIANS;
  let sinPhi = select(sin(phi), sign(clampedLatitude) * cos(coLatitude), nearPole);
  let cosPhi = select(cos(phi), sin(coLatitude), nearPole);
  let cosTheta = cos(bearing);
  let sinTheta = sin(bearing);
  var latitudeOffset: f32;
  if (radius > ${P}.0) {
    let northward = sinDelta * cosTheta;
    let eastward = sinDelta * sinTheta;
    let meridianComponent = cosPhi * cosDelta - sinPhi * northward;
    let horizontalLength = length(vec2f(meridianComponent, eastward));
    // Flatten the horizontal projection into the center's meridian plane. Rationalize the
    // correction when the two terms can nearly cancel, as they do for small eastward steps.
    var horizontalCorrection = horizontalLength - meridianComponent;
    if (meridianComponent > 0.0) {
      horizontalCorrection = eastward * eastward / (horizontalLength + meridianComponent);
    }
    // In the center's radial/north basis these are cos and sin of the latitude offset.
    latitudeOffset = atan2(
      northward - sinPhi * horizontalCorrection,
      cosDelta + cosPhi * horizontalCorrection
    );
  } else if (cosPhi < 0.05) {
    // Absolute destination: sin(latitude') and cos(latitude') times the longitude difference.
    let sineTarget = sinPhi * cosDelta + cosPhi * sinDelta * cosTheta;
    let northTerm = cosPhi * cosDelta - sinPhi * sinDelta * cosTheta;
    let targetLatitude = atan2(sineTarget, length(vec2f(northTerm, sinTheta * sinDelta)));
    latitudeOffset = targetLatitude - phi;
  } else {
    // sin(latitude') - sin(phi), without the cancellation of cos(delta) - 1.
    let sineDifference = -sinPhi * versine + cosPhi * sinDelta * cosTheta;
    latitudeOffset = sineDifference / cosPhi;
    for (var iteration = 0u; iteration < 2u; iteration++) {
      let cosMean = max(cos(phi + 0.5 * latitudeOffset), 1e-6);
      latitudeOffset = 2.0 * asin(clamp(sineDifference / (2.0 * cosMean), -1.0, 1.0));
    }
  }
  // The common cosPhi factor of the standard atan2 arguments is divided out, so the longitude
  // stays defined (and finite) at the poles, where cosPhi is exactly zero.
  let longitudeOffset = guardedAtan2(
    sinTheta * sinDelta,
    cosPhi * (1.0 - versine) - sinPhi * sinDelta * cosTheta
  );
  // Clamp only when the ring reaches past a pole, so small offsets keep their precision.
  let rawLatitudeOffset = latitudeOffset * RADIANS_TO_DEGREES;
  let latitudeOffsetDegrees = select(
    rawLatitudeOffset,
    clamp(clampedLatitude + rawLatitudeOffset, -90.0, 90.0) - clampedLatitude,
    abs(clampedLatitude + rawLatitudeOffset) > 90.0
  );
  offsetValues[offsetValuesOffset + 2u * index] = longitudeOffset * RADIANS_TO_DEGREES;
  offsetValues[offsetValuesOffset + 2u * index + 1u] = latitudeOffsetDegrees;`,m={id:`${this.id}-offsets`,operation:`GPUPointBuffer`,variant:u,bindings:[{name:`pointValues`,view:g(r)[0],type:`f32`,access:`read`},{name:`settings`,view:s,type:`f32`,access:`read`},{name:`offsetValues`,view:g(c)[0],type:`f32`,access:`read_write`}],invocationCount:c.length,declarations:`const VERTICES_PER_RING: u32 = ${l}u;
const EARTH_RADIUS_METERS: f32 = ${F};
const TAU: f32 = 6.283185307179586;
const DEGREES_TO_RADIANS: f32 = 0.017453292519943295;
const RADIANS_TO_DEGREES: f32 = 57.29577951308232;
${p}`,body:`let pointIndex = index / VERTICES_PER_RING;
  let vertexIndex = index % VERTICES_PER_RING;
  let bearing = TAU * f32(vertexIndex) / f32(VERTICES_PER_RING);
  let radius = settings[settingsOffset];
  let centerLongitude = pointValues[pointValuesOffset + 2u * pointIndex];
  let centerLatitude = pointValues[pointValuesOffset + 2u * pointIndex + 1u];
  ${u===`geographic`?d:`offsetValues[offsetValuesOffset + 2u * index] = radius * sin(bearing);
  offsetValues[offsetValuesOffset + 2u * index + 1u] = radius * cos(bearing);`}`};if(`buffer`in r&&`buffer`in c)return[f(t,m)];let h=g(c),_=h.map(e=>i(this.id,e.length,M,t.device.limits.maxComputeWorkgroupsPerDimension)),v=`
@group(0) @binding(0) var<storage, read> chunkParameters: array<u32>;
@group(0) @binding(1) var<storage, read> pointValues: array<f32>;
@group(0) @binding(2) var<storage, read> settings: array<f32>;
@group(0) @binding(3) var<storage, read_write> offsetValues: array<f32>;
const settingsOffset: u32 = ${a(s)}u;
${m.declarations}
@compute @workgroup_size(${M})
fn main(@builtin(workgroup_id) workgroupId: vec3u,
        @builtin(num_workgroups) workgroupCount: vec3u,
        @builtin(local_invocation_index) localInvocationIndex: u32) {
  _ = &pointValues;
  _ = &settings;
  _ = &offsetValues;
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= ${N}u) { return; }
  let index = workgroupIndex * ${M}u + localInvocationIndex;
  let vertexCount = chunkParameters[1] * VERTICES_PER_RING;
  if (index >= vertexCount) { return; }
  let pointValuesOffset = arrayLength(&pointValues) - 2u * chunkParameters[1];
  let offsetValuesOffset = arrayLength(&offsetValues) - 2u * vertexCount;
  ${m.body}
}`,y=Object.freeze({entryPoint:`main`,workgroupSize:Object.freeze([M,1,1]),bindings:Object.freeze([Object.freeze({name:`chunkParameters`,group:0,location:0,type:`read-only-storage`}),Object.freeze({name:`pointValues`,group:0,location:1,type:`read-only-storage`}),Object.freeze({name:`settings`,group:0,location:2,type:`read-only-storage`}),Object.freeze({name:`offsetValues`,group:0,location:3,type:`storage`})]),source:v}),{slots:x,nodes:w}=S(t,{id:`${this.id}-chunks`,plan:this.chunkPlan});return[...w,...this.chunkPlan.chunks.filter(e=>e.length>0).map(t=>{let r=x[t.chunkIndex],i=t.views.points,a=h[t.chunkIndex];return e({id:`${this.id}-offsets-${t.chunkIndex}`,kernel:y,workload:{operation:`GPUPointBuffer`,variant:u,commandCount:1,maximumInvocationCount:a.length,maximumWorkgroupCount:_[t.chunkIndex].x*_[t.chunkIndex].y*_[t.chunkIndex].z},resources:[{buffer:r,usage:`storage-read`},{buffer:i,usage:`storage-read`},{buffer:s,usage:`storage-read`},{buffer:a,usage:`storage-read-write`}],compile:({device:e})=>{let c=new n(e,{id:`point-buffer-chunk`,source:y.source,shaderLayout:{bindings:[...y.bindings]}});return{encode:({computePass:e,getBuffer:n})=>c.dispatch(e,{bindings:{chunkParameters:o(r,n),pointValues:o(i,n),settings:o(s,n),offsetValues:o(a,n)},..._[t.chunkIndex]}),destroy:()=>c.destroy()}}})})]}},R=64,z=class{id;centers;offsets;segments;ringSize;constructor(e,t,n,r,i){this.id=e,this.centers=t,this.offsets=n,this.segments=r,this.ringSize=i}getCommandNodes(t){let{id:s,centers:c,offsets:l,segments:u,ringSize:d}=this,f=i(s,u.length,R,t.device.limits.maxComputeWorkgroupsPerDimension),p=`
const centersOffset: u32 = ${a(c)}u;
const offsetsOffset: u32 = ${a(l)}u;
const segmentsOffset: u32 = ${a(u)}u;
@group(0) @binding(0) var<storage, read> centers: array<f32>;
@group(0) @binding(1) var<storage, read> offsets: array<f32>;
@group(0) @binding(2) var<storage, read_write> segments: array<f32>;
@compute @workgroup_size(${R})
fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${r(f,R)}
  if (index >= ${u.length}u) { return; }
  let ring = index / ${d}u;
  let vertex = index % ${d}u;
  let next = (vertex + 1u) % ${d}u;
  let center = vec2f(centers[centersOffset + ring * 2u], centers[centersOffset + ring * 2u + 1u]);
  let first = ring * ${d}u + vertex;
  let second = ring * ${d}u + next;
  let start = center + vec2f(offsets[offsetsOffset + first * 2u], offsets[offsetsOffset + first * 2u + 1u]);
  let end = center + vec2f(offsets[offsetsOffset + second * 2u], offsets[offsetsOffset + second * 2u + 1u]);
  segments[segmentsOffset + index * 4u] = start.x;
  segments[segmentsOffset + index * 4u + 1u] = start.y;
  segments[segmentsOffset + index * 4u + 2u] = end.x;
  segments[segmentsOffset + index * 4u + 3u] = end.y;
}`;return[e({id:s,resources:[{buffer:c,usage:`storage-read`},{buffer:l,usage:`storage-read`},{buffer:u,usage:`storage-read-write`}],workload:{operation:`RingSegments`,variant:`ring`,commandCount:1,maximumWorkgroupCount:f.x*f.y*f.z,maximumInvocationCount:f.x*f.y*f.z*R,readByteLength:u.length*16,writeByteLength:u.length*16},compile:({device:e})=>{let t=new n(e,{id:s,source:p,shaderLayout:{bindings:[`centers`,`offsets`,`segments`].map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:n})=>{let r={centers:o(c,n),offsets:o(l,n),segments:o(u,n)};t.dispatch(e,{bindings:r,...f})},destroy:()=>t.destroy()}}})]}};function B(e,t,n,r,i){let a=e.allocate(t,`float32x4`,r.length);return e.graph.add(new z(`${t}-ring`,n.view,r.view,a.view,i)),a}var V=24;function H(e,t,n,r){let i=0,a=1/0;for(let o=0;o<t;o++){let t=Math.hypot(e[o*2]-n,e[o*2+1]-r);t<a&&(i=o,a=t)}return{index:i,distance:a}}var U=E({parameters:j,caption:`Fixed-radius buffers around measured Midwest lightning flashes.`,createInputs:({world:e})=>({centers:A(e,V).positions}),build(e,t,n){let r=n.pointCount,i=e.upload(`centers`,`float32x2`,t.centers.slice(0,r*2)),a=e.allocate(`parameters`,`float32`,2),o=e.allocate(`offsets`,`float32x2`,r*n.verticesPerRing);return e.graph.add(new L({points:i.view,parameters:a.view,offsets:o.view,verticesPerRing:n.verticesPerRing,spatialContext:{coordinateSpace:`planar`,metric:`native`}})),{outputs:{centers:i,rings:B(e,`rings`,i,o,n.verticesPerRing)},update:e=>a.write(I(e.radius))}},rebuildOn:[`verticesPerRing`,`pointCount`],interaction:{kind:`reach`,hint:`pull a ring out`,rest:({inputs:e,values:t,toUnit:n})=>{let r=k(j,`radius`).default,i=[.5,.5],a=-1;for(let o=0;o<t.pointCount;o++){let s=e.centers[o*2],c=e.centers[o*2+1];for(let l of[0,Math.PI,Math.PI/2,-Math.PI/2]){let u=[s+Math.cos(l)*r,c+Math.sin(l)*r],d=H(e.centers,t.pointCount,u[0],u[1]),[f,p]=n(u);if(d.index===o&&f>.03&&f<.97&&p>.03&&p<.97){let e=Math.min(f,1-f,p,1-p);e>a&&(a=e,i=[f,p])}}}return i},resolve(e,{inputs:t,values:n}){let r=H(t.centers,n.pointCount,e.x,e.y),i=k(j,`radius`),a=D(i,O(r.distance,i.min,i.max)),o=[t.centers[r.index*2],t.centers[r.index*2+1]];return{values:{radius:a},glyphs:[{shape:`line`,from:o,to:[e.x,e.y],dashed:!0},{shape:`dot`,at:[e.x,e.y]}],readout:`radius ${a.toFixed(3)} · ${n.verticesPerRing} vertices per ring`}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.centers,color:[.9,.9,1,.9],radius:3},{layer:`lines`,segments:e.rings,color:[.3,.75,1,1],radius:1.8}]});export{U as default};