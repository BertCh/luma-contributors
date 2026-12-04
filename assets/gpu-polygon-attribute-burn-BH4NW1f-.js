import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-raster-DyQ7IG51.js";import{b as n,n as r}from"./spatial-context-DmS4L1rK.js";import{d as i,n as a,r as o}from"./construction-snapshot-DoJVhTks.js";import{D as s,N as c,O as l,P as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as g,t as _}from"./gpu-polygon-rasterization-DFOO54oP.js";import{a as v,n as y}from"./raster-grid-metadata-DO6MhI3g.js";import{r as b}from"./raster-storage-preflight-7PdhsIKy.js";import{i as x,n as S,t as C}from"./polygon-rasterization-parameters-CjfCVhIk.js";import{t as w}from"./gpu-gather-B0Pk5qPs.js";import{t as T}from"./gpu-scan-DYqXBYCv.js";import{t as E}from"./gpu-sort-DJW-ayr2.js";import{t as D}from"./gpu-uint32-gather-BYA6opaB.js";import{d as O,s as k,t as A}from"./wgsl-kernel-nodes-fscJqtt3.js";import{f as j}from"./wgsl-common-BKrfDSni.js";var M=2147483648,N=1431655765,P=`
${j}
fn getPriority(word: u32, included: bool) -> u32 {
  if (!included || !isFiniteValueBits(word)) { return 0xffffffffu; }
  // Ascending unsigned keys order negative floats after positive floats, with larger
  // values first in either sign. Give both signed zeros the same priority.
  let canonical = select(word, 0u, (word & 0x7fffffffu) == 0u);
  return select(canonical ^ 0x7fffffffu, canonical, (canonical & 0x80000000u) != 0u);
}
`,F=`GPUPolygonAttributeBurn`,I=`${C}u`;function L(e,t,n,r,a,o){let{positions:s,featureOffsets:c,polygonOffsets:l,ringOffsets:u}=o.polygons,d=l.length-1,f=u.length-1,p=s.length,m=(n,r)=>i(e,`${t}-${n}`,`uint32`,r),h=O,g=m(`invalid-geometry`,1),v=`
const POLYGON_COUNT: u32 = ${d}u;
const RING_COUNT: u32 = ${f}u;
const VERTEX_COUNT: u32 = ${p}u;`,y=[A(e,{id:`${t}-reset-geometry-status`,operation:F,view:g,type:`u32`,value:`0u`}),k(e,{id:`${t}-check-geometry`,operation:F,invocationCount:Math.max(c.length,l.length,u.length,p),bindings:[h(`featureOffsets`,c),h(`polygonOffsets`,l),h(`ringOffsets`,u),...p>0?[{name:`positionWords`,view:s,type:`u32`,access:`read`}]:[],h(`invalidGeometry`,g,`atomic`)],declarations:`
${v}
${p>0?j:``}
const FEATURE_COUNT: u32 = ${r.length}u;`,body:`
var bad = false;
if (index < FEATURE_COUNT) {
  bad = bad || featureOffsets[featureOffsetsOffset + index] > featureOffsets[featureOffsetsOffset + index + 1u];
}
if (index < POLYGON_COUNT) {
  bad = bad || polygonOffsets[polygonOffsetsOffset + index] > polygonOffsets[polygonOffsetsOffset + index + 1u];
}
if (index < RING_COUNT) {
  bad = bad || ringOffsets[ringOffsetsOffset + index] > ringOffsets[ringOffsetsOffset + index + 1u];
}
${p>0?`if (index < VERTEX_COUNT) {
  let address = positionWordsOffset + 2u * index;
  bad = bad || !isFiniteValueBits(positionWords[address]) || !isFiniteValueBits(positionWords[address + 1u]);
}`:``}
if (index == 0u) {
  bad = bad || featureOffsets[featureOffsetsOffset] != 0u ||
    featureOffsets[featureOffsetsOffset + FEATURE_COUNT] != POLYGON_COUNT ||
    polygonOffsets[polygonOffsetsOffset] != 0u ||
    polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT] != RING_COUNT ||
    ringOffsets[ringOffsetsOffset] != 0u ||
    ringOffsets[ringOffsetsOffset + RING_COUNT] != VERTEX_COUNT;
}
if (bad) { atomicOr(&invalidGeometry[invalidGeometryOffset], 1u); }`})];if(p===0)return{nodes:y,invalidGeometry:g};let b=n.width*n.height,S=m(`priority-keys`,d),w=m(`polygon-rows`,d),M=m(`feature-rows`,d),N=m(`ranked-keys`,d),L=m(`ranked-polygon-rows`,d),R=m(`ranked-feature-rows`,d),z=m(`polygon-ranks`,d),B=m(`ring-counts`,d+1),V=m(`vertex-counts`,d+1),H=m(`ranked-polygon-offsets`,d+1),U=m(`vertex-starts`,d+1),W=m(`ranked-feature-offsets`,d+1),G=m(`ranked-ring-offsets`,f+1),K=i(e,`${t}-ranked-positions`,`float32x2`,p),q=m(`ranked-zones`,b),J=m(`feature-zones`,b),Y=m(`crossing-overflow`,1),X=x(`findPolygon`,`polygonOffsets`,d);return{nodes:[...y,k(e,{id:`${t}-rank-keys`,operation:F,invocationCount:d,bindings:[h(`featureOffsets`,c),{name:`attributeWords`,view:r,type:`u32`,access:`read`},h(`invalidGeometry`,g),h(`keys`,S,`read_write`),h(`polygonRows`,w,`read_write`),h(`featureRows`,M,`read_write`),...a?[h(`maskRows`,a)]:[]],declarations:`
${x(`findFeature`,`featureOffsets`,r.length)}
${P}`,body:`
var featureRow = ${I};
var priority = ${I};
if (invalidGeometry[invalidGeometryOffset] == 0u) {
  featureRow = findFeature(index);
  priority = getPriority(attributeWords[attributeWordsOffset + featureRow],
    ${a?`maskRows[maskRowsOffset + featureRow] != 0u`:`true`});
}
keys[keysOffset + index] = priority;
polygonRows[polygonRowsOffset + index] = index;
featureRows[featureRowsOffset + index] = featureRow;`}),...new E({id:`${t}-sort-priority`,algorithm:`radix`,keys:S,values:w,outputKeys:N,outputValues:L}).getCommandNodes(e),...new D({id:`${t}-gather-ranked-feature-rows`,source:M,indices:L,output:R,invalidValue:C}).getCommandNodes(e),k(e,{id:`${t}-size-ranked-polygons`,operation:F,invocationCount:d+1,bindings:[h(`rankedPolygonRows`,L),h(`polygonOffsets`,l),h(`ringOffsets`,u),h(`invalidGeometry`,g),h(`polygonRanks`,z,`read_write`),h(`ringCounts`,B,`read_write`),h(`vertexCounts`,V,`read_write`),h(`rankedFeatureOffsets`,W,`read_write`)],declarations:v,body:`
var ringCount = 0u;
var vertexCount = 0u;
if (index < POLYGON_COUNT && invalidGeometry[invalidGeometryOffset] == 0u) {
  let polygonRow = rankedPolygonRows[rankedPolygonRowsOffset + index];
  let firstRing = polygonOffsets[polygonOffsetsOffset + polygonRow];
  let nextRing = polygonOffsets[polygonOffsetsOffset + polygonRow + 1u];
  ringCount = nextRing - firstRing;
  vertexCount = ringOffsets[ringOffsetsOffset + nextRing] - ringOffsets[ringOffsetsOffset + firstRing];
  polygonRanks[polygonRanksOffset + polygonRow] = index;
}
ringCounts[ringCountsOffset + index] = ringCount;
vertexCounts[vertexCountsOffset + index] = vertexCount;
rankedFeatureOffsets[rankedFeatureOffsetsOffset + index] = index;`}),...new T({id:`${t}-scan-ring-counts`,input:B,output:H}).getCommandNodes(e),...new T({id:`${t}-scan-vertex-counts`,input:V,output:U}).getCommandNodes(e),k(e,{id:`${t}-place-rings`,operation:F,invocationCount:f+1,bindings:[h(`polygonOffsets`,l),h(`ringOffsets`,u),h(`invalidGeometry`,g),h(`polygonRanks`,z),h(`rankedPolygonOffsets`,H),h(`vertexStarts`,U),h(`rankedRingOffsets`,G,`read_write`)],declarations:`${v}\n${X}`,body:`
if (invalidGeometry[invalidGeometryOffset] != 0u) {
  rankedRingOffsets[rankedRingOffsetsOffset + index] = 0u;
  return;
}
if (index == RING_COUNT) {
  rankedRingOffsets[rankedRingOffsetsOffset + index] = VERTEX_COUNT;
  return;
}
let polygonRow = findPolygon(index);
let firstRing = polygonOffsets[polygonOffsetsOffset + polygonRow];
let rank = polygonRanks[polygonRanksOffset + polygonRow];
let destination = rankedPolygonOffsets[rankedPolygonOffsetsOffset + rank] + (index - firstRing);
let localStart = ringOffsets[ringOffsetsOffset + index] - ringOffsets[ringOffsetsOffset + firstRing];
rankedRingOffsets[rankedRingOffsetsOffset + destination] = vertexStarts[vertexStartsOffset + rank] + localStart;`}),k(e,{id:`${t}-place-vertices`,operation:F,invocationCount:p,bindings:[h(`polygonOffsets`,l),h(`ringOffsets`,u),h(`invalidGeometry`,g),h(`polygonRanks`,z),h(`vertexStarts`,U),{name:`positionWords`,view:s,type:`u32`,access:`read`},{name:`rankedPositionWords`,view:K,type:`u32`,access:`read_write`}],declarations:`
${X}
${x(`findRing`,`ringOffsets`,f)}`,body:`
if (invalidGeometry[invalidGeometryOffset] != 0u) { return; }
let polygonRow = findPolygon(findRing(index));
let firstRing = polygonOffsets[polygonOffsetsOffset + polygonRow];
let rank = polygonRanks[polygonRanksOffset + polygonRow];
let localVertex = index - ringOffsets[ringOffsetsOffset + firstRing];
let destination = 2u * (vertexStarts[vertexStartsOffset + rank] + localVertex);
rankedPositionWords[rankedPositionWordsOffset + destination] = positionWords[positionWordsOffset + 2u * index];
rankedPositionWords[rankedPositionWordsOffset + destination + 1u] = positionWords[positionWordsOffset + 2u * index + 1u];`}),...new _({id:`${t}-rasterize`,grid:n,intersectionCoordinates:`raster-local`,parameters:o.parameters,spatialContext:o.spatialContext,crossingCapacity:o.crossingCapacity,positions:K,featureOffsets:W,polygonOffsets:H,ringOffsets:G,output:{zones:q,status:{overflow:Y}}}).getCommandNodes(e),...new D({id:`${t}-gather-zone-feature-rows`,source:R,indices:q,output:J,invalidValue:C}).getCommandNodes(e)],rows:J,overflow:Y,invalidGeometry:g}}function R(e,t,n,r,a,o,s,c){let{rows:l,overflow:u,invalidGeometry:d,upstreamComplete:f,checkZoneRows:p}=s,{values:m,validity:h,status:g}=o,_=O,v=a?.length?a:void 0,y=[],b;l&&p&&(b=i(e,`${t}-invalid-zone-rows`,`uint32`,1),y.push(A(e,{id:`${t}-reset-zone-status`,operation:F,view:b,type:`u32`,value:`0u`}),k(e,{id:`${t}-check-zone-rows`,operation:F,invocationCount:l.length,bindings:[_(`zoneRows`,l),_(`invalidZoneRows`,b,`atomic`)],body:`
let featureRow = zoneRows[zoneRowsOffset + index];
if (featureRow != ${I} && featureRow >= ${r.length}u) {
  atomicOr(&invalidZoneRows[invalidZoneRowsOffset], 1u);
}`})));let x=l?new w({id:`${t}-gather-attributes`,source:r,indices:l,output:m}).getCommandNodes(e):[];return[...y,...x,k(e,{id:`${t}-publish-status`,operation:F,invocationCount:1,bindings:[...u?[_(`crossingOverflow`,u)]:[],_(`candidateOverflow`,g.candidateOverflow,`read_write`),_(`complete`,g.complete,`read_write`),...c?[_(`extent`,c)]:[],...d?[_(`invalidGeometry`,d)]:[],...f?[_(`upstreamComplete`,f)]:[],...b?[_(`invalidZoneRows`,b)]:[]],declarations:c?`const HEIGHT: u32 = ${n}u;\n${S}`:``,body:`
let overflowed = ${u?`crossingOverflow[crossingOverflowOffset] != 0u`:`false`};
candidateOverflow[candidateOverflowOffset] = select(0u, 1u, overflowed);
complete[completeOffset] = select(0u, 1u, !overflowed
  ${c?`&& getRasterExtent().valid`:``}
  ${f?`&& upstreamComplete[upstreamCompleteOffset] == 1u`:``}
  ${b?`&& invalidZoneRows[invalidZoneRowsOffset] == 0u`:``}
  ${d?`&& invalidGeometry[invalidGeometryOffset] == 0u`:``});`}),k(e,{id:`${t}-publish-band`,operation:F,invocationCount:m.length,bindings:[...l?[_(`zoneRows`,l),_(`complete`,g.complete)]:[],{name:`valueWords`,view:m,type:`u32`,access:`read_write`},_(`validity`,h,`read_write`),...l&&v?[_(`maskRows`,v)]:[]],declarations:l?j:``,body:l?`
let featureRow = zoneRows[zoneRowsOffset + index];
let address = valueWordsOffset + index;
let word = valueWords[address];
let valid = complete[completeOffset] != 0u && featureRow < ${r.length}u &&
  isFiniteValueBits(word)${v?` && maskRows[maskRowsOffset + featureRow] != 0u`:``};
valueWords[address] = select(0u, word, valid);
validity[validityOffset + index] = select(0u, 1u, valid);`:`
valueWords[valueWordsOffset + index] = 0u;
validity[validityOffset + index] = 0u;`})]}var z=[`complete`,`candidateOverflow`],B=1024,V=class{id;grid;output;band;estimatedCommandNodeCount;attributes;mask;source;inputViews;constructor(i){let s=a(i,[`id`,`grid`,`attributes`,`mask`,`source`,`output`]),d=s.id??`polygon-attribute-burn`;e(d,s.grid!==null&&typeof s.grid==`object`,`grid must specify dimensions and an affine`);let g=a(s.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(d,Array.isArray(g.affine),`grid.affine must be six finite values`);let _=y(g),b=v(d,_),{attributes:x,mask:S}=s;f(x,[`float32`],`${d} attributes`),l(d,`attributes rows`,x.length,C),S!==void 0&&(f(S,[`uint32`],`${d} mask`),c(d,`mask`,S,x.length));let{source:w}=s;e(d,typeof w==`object`&&!!w,`source must declare an overlapPolicy`);let T=w.overlapPolicy;e(d,T===`lowest-feature-row`||T===`maximum`,`source.overlapPolicy must be lowest-feature-row or maximum`);let E={attributes:x,mask:S};if(T===`lowest-feature-row`){let t=w.rasterization;e(d,typeof t==`object`&&!!t,`source.rasterization must provide zones and status`);let n=a(t,[`zones`,`status`]);e(d,n.status!==null&&typeof n.status==`object`,`source.rasterization.status must provide overflow`);let{overflow:r,complete:i}=a(n.status,[`overflow`,`complete`]);f(n.zones,[`uint32`],`${d} source.rasterization.zones`),c(d,`source.rasterization.zones`,n.zones,b),f(r,[`uint32`],`${d} source.rasterization.status.overflow`),c(d,`source.rasterization.status.overflow`,r,1),i!==void 0&&(f(i,[`uint32`],`${d} source.rasterization.status.complete`),c(d,`source.rasterization.status.complete`,i,1)),E[`source.rasterization.zones`]=n.zones,E[`source.rasterization.status.overflow`]=r,E[`source.rasterization.status.complete`]=i,this.source=Object.freeze({overlapPolicy:T,rasterization:Object.freeze({zones:n.zones,status:Object.freeze({overflow:r,complete:i})})})}else{let t=a(w,[`polygons`,`parameters`,`crossingCapacity`,`spatialContext`]);e(d,t.polygons!==null&&typeof t.polygons==`object`,`source.polygons must provide packed positions and offsets`);let i=a(t.polygons,[`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`]);U(d,_,t,i,x.length),E[`source.parameters`]=t.parameters,E[`source.polygons.positions`]=i.positions,E[`source.polygons.featureOffsets`]=i.featureOffsets,E[`source.polygons.polygonOffsets`]=i.polygonOffsets,E[`source.polygons.ringOffsets`]=i.ringOffsets,this.source=Object.freeze({...t,polygons:i,overlapPolicy:T,spatialContext:n(d,t.spatialContext,{coordinateSpaces:[`planar`,`longitude-latitude`],metrics:[`none`,`native`],edgeModels:r})})}e(d,s.output!==null&&typeof s.output==`object`,`output must provide values, validity and status`);let D=a(s.output,[`values`,`validity`,`status`]);e(d,D.status!==null&&typeof D.status==`object`,`output.status must provide complete and candidateOverflow`);let O=o(d,D.status,z),k=Object.freeze({...D,status:O});f(k.values,[`float32`],`${d} output.values`),c(d,`output.values`,k.values,b),f(k.validity,[`uint32`],`${d} output.validity`),c(d,`output.validity`,k.validity,b);for(let e of z){let t=`output.status.${e}`;f(O[e],[`uint32`],`${d} ${t}`),c(d,t,O[e],1)}let A=H(k);m(d,A,E),h(d,A,{strictAlignedBindings:!0}),u(d,{"output.values":k.values,"output.validity":k.validity},{"output.status.complete":k.status.complete}),this.id=d,this.output=k,this.attributes=x,this.mask=S,this.inputViews=Object.freeze(E),this.estimatedCommandNodeCount=T===`maximum`?B:5,p(d,this.estimatedCommandNodeCount),this.band=Object.freeze({id:d,format:`float32`,storage:Object.freeze({kind:`buffer`,values:k.values}),validity:k.validity}),this.grid=new t({id:`${d} grid`,metadata:_,bands:[this.band]}).metadata}getCommandNodes(e){let{id:t,grid:n,output:r,source:i,attributes:a,mask:o}=this,c=[...Object.values(this.inputViews),...Object.values(H(r))];s(t,e,c);let l={};if(i.overlapPolicy===`maximum`&&i.polygons.positions.length>0){let{polygons:e,crossingCapacity:t,spatialContext:n}=i;l[`ranked polygon offsets`]=e.polygonOffsets.length*4,l[`ranked ring offsets`]=e.ringOffsets.length*4,l[`ranked positions`]=e.positions.length*8,l[`crossing and sort planes`]=t*4,l[`edge planes`]=e.positions.length*(n?.coordinateSpace===`longitude-latitude`?3:1)*4}b(e,t,c,l);let u=`${t}-internal`,d=i.overlapPolicy===`maximum`?L(e,u,n,a,o,i):{nodes:[],rows:i.rasterization.zones,overflow:i.rasterization.status.overflow,upstreamComplete:i.rasterization.status.complete,checkZoneRows:!0};return[...d.nodes,...R(e,u,n.height,a,o,r,d,i.overlapPolicy===`maximum`?i.parameters:void 0)]}};function H(e){return{"output.values":e.values,"output.validity":e.validity,"output.status.complete":e.status.complete,"output.status.candidateOverflow":e.status.candidateOverflow}}function U(t,n,r,i,a){let[o,s,,u,p]=n.affine;e(t,s===0&&u===0&&o>0&&p!==0,`grid.affine must be axis-aligned with positive x step and nonzero y step for maximum`),g(t,n),l(t,`grid height * (width + 1)`,n.height*(n.width+1),4294967295),d(t,`source.crossingCapacity`,r.crossingCapacity,2,M),f(r.parameters,[`float32`],`${t} source.parameters`),e(t,r.parameters.length>=4,`source.parameters must have at least 4 rows`),f(i.positions,[`float32x2`],`${t} source.polygons.positions`),d(t,`source.polygons.positions rows`,i.positions.length,0,N),l(t,`attributes rows`,a,M),f(i.featureOffsets,[`uint32`],`${t} source.polygons.featureOffsets`),c(t,`source.polygons.featureOffsets`,i.featureOffsets,a+1);for(let e of[`polygonOffsets`,`ringOffsets`]){let n=`source.polygons.${e}`,r=i[e];f(r,[`uint32`],`${t} ${n}`),d(t,`${n} rows`,r.length,1,M+1)}e(t,i.polygonOffsets.length===1||a>0,`attributes must contain at least one row when source.polygons contains polygons`),e(t,i.ringOffsets.length===1||i.polygonOffsets.length>1,`source.polygons.polygonOffsets must contain at least two rows when rings exist`),e(t,i.positions.length===0||i.ringOffsets.length>1,`source.polygons.ringOffsets must contain at least two rows when vertices exist`)}export{V as t};