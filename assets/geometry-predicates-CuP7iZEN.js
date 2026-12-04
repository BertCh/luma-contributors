import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{t as a}from"./gpu-sort-DJW-ayr2.js";import{s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{O as s,_ as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as d,t as f}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{t as p}from"./segment-pair-nodes-D3tYf2Xw.js";import{a as m}from"./ports-ZYNG_8nR.js";import{t as h}from"./validate-outline-output-passes-BsmPd4Rg.js";import{t as g}from"./geometry-equality-distance-wgsl-BbX3jsuH.js";import{a as _,l as v,s as y,t as b}from"./spatial-relate-wgsl-DFulyTA_.js";import{r as x}from"./spatial-predicate-wgsl-RSZ9wQS2.js";import{t as S}from"./spatial-join-construction-snapshot-BOK9K7uS.js";import{b as C,y as w}from"./spatial-context-DmS4L1rK.js";import{a as T}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as E,t as D}from"./geometry-storage-validation-B30NLr5Y.js";import{n as O}from"./segment-storage-validation--BHhSzUa.js";import{M as k,N as A,j}from"./pointer-overlay-BrluZLp7.js";import{n as M}from"./define-run-CmSjKmXo.js";import{l as N,o as P,s as F}from"./polygon-set-DMrGwuDH.js";import{o as I}from"./pointer-support-0C5G28pV.js";import{a as L}from"./shape-segments-C12eHnty.js";import{if as R}from"./entry-preview-BpX85BBF.js";function z(e){let{prefix:t,kind:n,partCount:r,vertexCount:i}=e;return`fn ${t}AlignedLayout(feature: u32) -> u32 {
    ${r===void 0?``:`let firstPart = ${t}FeatureOffsets[${t}FeatureOffsetsOffset + feature];
    let endPart = ${t}FeatureOffsets[${t}FeatureOffsetsOffset + feature + 1u];
    if (firstPart > endPart || endPart > ${r}u) { return 0u; }`}
    let first = ${t}RingStart(feature);
    let last = ${t}RingEnd(feature);
    // Polygon flattening emits a reversed range for an invalid feature.
    if (first > last) { return 0u; }
    var nonempty = false;
    for (var part = first; part < last; part++) {
      let start = ${t}RingVertexStart(part);
      let end = ${n===`points`?`part + 1u`:`${t}RingOffsets[${t}RingOffsetsOffset + part + 1u]`};
      if (start > end || end > ${i}u) { return 0u; }
      if (start == end) { continue; }
      if (end - start < ${x(n)}u) { return 0u; }
      nonempty = true;
    }
    return select(1u, 2u, nonempty);
  }`}function B(e){let{prefix:t,kind:n}=e;return`fn ${t}AlignedDimensions(feature: u32, featureLayout: u32) -> vec3u {
    if (featureLayout == 1u) { return vec3u(1u, 0u, 0u); }
    if (${t}First(feature).z == 0.0) { return vec3u(0u); }
    var boundary = ${n===`polygons`?`2u`:`0u`};
    ${n===`lines`?`for (var part = ${t}RingStart(feature); part < ${t}RingEnd(feature); part++) {
      let start = ${t}RingVertexStart(part);
      let end = ${t}RingVertexEnd(part);
      if (start < end && (${t}IsBoundary(${t}Vertex(start), feature) ||
                          ${t}IsBoundary(${t}Vertex(end - 1u), feature))) {
        boundary = 1u;
        break;
      }
    }`:``}
    return vec3u(1u, ${v(n)+1}u, boundary);
  }`}function V(e,t,r,i){let a=[],s=[],c=(r,c)=>{let l=c.positions.length?c.positions:n(e,`${t}-${r}-empty-positions`,`float32x2`,1);if(s.push({name:`${r}Positions`,view:l,type:`f32`,access:`read`}),c.kind===`lines`&&s.push({name:`${r}RingOffsets`,view:c.lineOffsets,type:`u32`,access:`read`}),c.kind===`polygons`){let l=n(e,`${t}-${r}-feature-rings`,`uint32`,i*2);a.push(o(e,{id:`${t}-${r}-feature-rings`,operation:`GPUGeometryPredicates`,invocationCount:i,bindings:[{name:`features`,view:c.featureOffsets,type:`u32`,access:`read`},{name:`polygons`,view:c.polygonOffsets,type:`u32`,access:`read`},{name:`output`,view:l,type:`u32`,access:`read_write`}],body:`let destination = outputOffset + index * 2u;
          // Start with an invalid range so even a malformed empty feature is distinguishable.
          output[destination] = 1u;
          output[destination + 1u] = 0u;
          let first = features[featuresOffset + index];
          let last = features[featuresOffset + index + 1u];
          if (first > last || last >= ${c.polygonOffsets.length}u) { return; }
          let firstRing = polygons[polygonsOffset + first];
          if (firstRing >= ${c.ringOffsets.length}u) { return; }
          var previousRing = firstRing;
          for (var polygon = first; polygon < last; polygon++) {
            let nextRing = polygons[polygonsOffset + polygon + 1u];
            if (previousRing > nextRing || nextRing >= ${c.ringOffsets.length}u) { return; }
            previousRing = nextRing;
          }
          output[destination] = firstRing;
          output[destination + 1u] = previousRing;`})),s.push({name:`${r}FeatureRings`,view:l,type:`u32`,access:`read`},{name:`${r}RingOffsets`,view:c.ringOffsets,type:`u32`,access:`read`})}else c.featureOffsets&&s.push({name:`${r}FeatureOffsets`,view:c.featureOffsets,type:`u32`,access:`read`});return{prefix:r,kind:c.kind,vertexCount:c.positions.length,...c.kind!==`polygons`&&c.featureOffsets?{partCount:c.kind===`points`?c.positions.length:c.lineOffsets.length-1}:{}}},l=c(`left`,r.geometry),u=c(`right`,r.other),d=r.output.relate??n(e,`${t}-aligned-matrix`,`uint32`,i);a.push(o(e,{id:`${t}-aligned-relate`,operation:`GPUGeometryPredicates`,invocationCount:i,bindings:[...s,{name:`output`,view:d,type:`u32`,access:`read_write`}],declarations:`${b(l,u)}
${z(l)}
${z(u)}
${B(l)}
${B(u)}`,body:`let leftLayout = leftAlignedLayout(index);
      let rightLayout = rightAlignedLayout(index);
      var matrix = 0u;
      if (leftLayout == 2u && rightLayout == 2u) {
        matrix = pairRelate(index, index);
      } else if (leftLayout != 0u && rightLayout != 0u) {
        let leftDimensions = leftAlignedDimensions(index, leftLayout);
        let rightDimensions = rightAlignedDimensions(index, rightLayout);
        if (leftDimensions.x != 0u && rightDimensions.x != 0u) {
          // EE has dimension 2. IE/BE and EI/EB inherit the nonempty operand's dimensions.
          matrix = 196608u | (leftDimensions.y << 4u) | (leftDimensions.z << 10u) | (rightDimensions.y << 12u) | (rightDimensions.z << 14u);
        }
      }
      output[outputOffset + index] = matrix;`}));for(let[n,s]of Object.entries(r.output.topological??{}))s&&a.push(o(e,{id:`${t}-aligned-${n}`,operation:`GPUGeometryPredicates`,invocationCount:i,bindings:[{name:`matrix`,view:d,type:`u32`,access:`read`},{name:`output`,view:s,type:`u32`,access:`read_write`}],declarations:y(_(n,v(l.kind),v(u.kind))),body:`let value=matrix[matrixOffset+index];output[outputOffset+index]=select(0u,1u,value!=0u && (value & 0x80000000u)==0u && (relateMatches(value)${n===`equals`?` || value==196608u`:``}));`}));return a}function H(e){return e.kind===`points`?[e.positions,...e.featureOffsets?[e.featureOffsets]:[]]:e.kind===`lines`?[e.positions,e.lineOffsets,...e.featureOffsets?[e.featureOffsets]:[]]:[e.positions,e.featureOffsets,e.polygonOffsets,e.ringOffsets]}function U(e){return e.kind!==`polygons`&&e.featureOffsets?e.featureOffsets.length-1:e.kind===`points`?e.positions.length:e.kind===`lines`?e.lineOffsets.length-1:e.featureOffsets.length-1}function W(e,t,n=!0){let r=n&&t.positions.length>0?[{name:`${e}Positions`,view:t.positions,type:`f32`,access:`read`}]:[];return t.kind!==`polygons`&&t.featureOffsets&&r.push({name:`${e}FeatureOffsets`,view:t.featureOffsets,type:`u32`,access:`read`}),t.kind===`lines`?r.push({name:`${e}LineOffsets`,view:t.lineOffsets,type:`u32`,access:`read`}):t.kind===`polygons`&&r.push({name:`${e}FeatureOffsets`,view:t.featureOffsets,type:`u32`,access:`read`},{name:`${e}PolygonOffsets`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`${e}RingOffsets`,view:t.ringOffsets,type:`u32`,access:`read`}),r}function G(e,t){return`fn ${e}(count: u32, value: u32) -> u32 {
  if (count == 0u || ${t}[${t}Offset] > value) { return 0u; }
  var low = 0u;
  var high = count;
  while (high - low > 1u) {
    let middle = (low + high) / 2u;
    if (${t}[${t}Offset + middle] <= value) { low = middle; } else { high = middle; }
  }
  return low;
}`}function K(e,t,n=!0){let r=t.positions.length,i=`const ${e}_FEATURE_COUNT: u32 = ${U(t)}u;
const ${e}_VERTEX_COUNT: u32 = ${r}u;
${n?t.positions.length===0?`fn ${e}Vertex(vertex: u32) -> vec2f { return vec2f(0.0); }`:`fn ${e}Vertex(vertex: u32) -> vec2f {
  return vec2f(${e}Positions[${e}PositionsOffset + vertex * 2u], ${e}Positions[${e}PositionsOffset + vertex * 2u + 1u]);
}`:``}`;return t.kind===`points`?t.featureOffsets?`${i}
fn ${e}VertexStart(feature: u32) -> u32 { return min(${e}FeatureOffsets[${e}FeatureOffsetsOffset + feature], ${e}_VERTEX_COUNT); }
${G(`${e}LastFeature`,`${e}FeatureOffsets`)}
fn ${e}FeatureOfVertex(vertex: u32) -> u32 { return ${e}LastFeature(${e}_FEATURE_COUNT, vertex); }`:`${i}
fn ${e}VertexStart(feature: u32) -> u32 { return min(feature, ${e}_VERTEX_COUNT); }
fn ${e}FeatureOfVertex(vertex: u32) -> u32 { return vertex; }`:t.kind===`lines`?`${i}
fn ${e}VertexStart(feature: u32) -> u32 {
  return min(${e}LineOffsets[${e}LineOffsetsOffset + ${t.featureOffsets?`${e}FeatureOffsets[${e}FeatureOffsetsOffset + feature]`:`feature`}], ${e}_VERTEX_COUNT);
}
${G(`${e}LastLine`,`${e}LineOffsets`)}
${t.featureOffsets?G(`${e}LastFeature`,`${e}FeatureOffsets`):``}
fn ${e}FeatureOfVertex(vertex: u32) -> u32 {
  let line = ${e}LastLine(${t.lineOffsets.length-1}u, vertex);
  return ${t.featureOffsets?`${e}LastFeature(${e}_FEATURE_COUNT, line)`:`line`};
}`:`${i}
const ${e}_POLYGON_COUNT: u32 = ${t.polygonOffsets.length-1}u;
const ${e}_RING_COUNT: u32 = ${t.ringOffsets.length-1}u;
fn ${e}VertexStart(feature: u32) -> u32 {
  let polygon = ${e}FeatureOffsets[${e}FeatureOffsetsOffset + feature];
  let ring = ${e}PolygonOffsets[${e}PolygonOffsetsOffset + polygon];
  return min(${e}RingOffsets[${e}RingOffsetsOffset + ring], ${e}_VERTEX_COUNT);
}
${G(`${e}LastRing`,`${e}RingOffsets`)}
${G(`${e}LastPolygon`,`${e}PolygonOffsets`)}
${G(`${e}LastFeature`,`${e}FeatureOffsets`)}
fn ${e}FeatureOfVertex(vertex: u32) -> u32 {
  let ring = ${e}LastRing(${e}_RING_COUNT, vertex);
  let polygon = ${e}LastPolygon(${e}_POLYGON_COUNT, ring);
  return ${e}LastFeature(${e}_FEATURE_COUNT, polygon);
}`}var q=`GPUGeometryPredicates`,J=4294967295;function Y(n){let i=r(n,[`id`,`spatialContext`,`otherSpatialContext`]);for(let t of[`spatialContext`,`otherSpatialContext`]){let n=i[t];e(i.id??`geometry-predicates`,n===void 0||typeof n==`object`&&!!n&&!Array.isArray(n),`${t} must be an object descriptor; received ${typeof n==`string`?n:typeof n}`)}let a=C(i.id??`geometry-predicates`,i.spatialContext),o=Object.freeze({...r(n,[`geometry`,`other`,`intersectionCapacity`,`leafCapacity`,`parameters`,`output`]),...i,spatialContext:a,otherSpatialContext:i.otherSpatialContext!==void 0&&i.otherSpatialContext===i.spatialContext?a:i.otherSpatialContext}),s=r(o.output,[`isSimple`,`isRing`,`isClosed`,`isCcw`,`numPoints`,`numCoordinates`,`numInteriorRings`,`numGeometries`,`equalsExact`,`equalsIdentical`,`relate`,`topological`,`uniquePositions`,`uniqueOffsets`,`status`]),c=o.spatialContext&&t(o.spatialContext),l=o.otherSpatialContext===o.spatialContext?c:o.otherSpatialContext&&t(o.otherSpatialContext),u=S(o.geometry);return{props:Object.freeze({...o,spatialContext:c,otherSpatialContext:l,geometry:u,other:o.other===o.geometry?u:o.other&&S(o.other),output:Object.freeze({...s,topological:s.topological&&r(s.topological,[`equals`,`intersects`,`contains`,`within`,`covers`,`coveredBy`,`touches`,`crosses`,`overlaps`,`containsProperly`]),status:s.status&&r(s.status,[`overflow`,`intersectionCount`])})}),resolvedPrimaryContext:a}}var X=class{id;props;spatialContext;featureCount;vertexCount;constructor(t){let{props:n,resolvedPrimaryContext:r}=Y(t);if(this.id=n.id??`geometry-predicates`,this.spatialContext=r,n.otherSpatialContext!==void 0&&!n.other)throw Error(`${this.id} otherSpatialContext needs other`);let i=w(this.id,`other`,n.otherSpatialContext,this.spatialContext),a=Object.freeze({...n,spatialContext:this.spatialContext,...n.otherSpatialContext===void 0?{}:{otherSpatialContext:i}});this.props=a;let{id:o}=this,{topological:s,status:d,...f}=a.output,p=Object.entries({...f,...Object.fromEntries(Object.entries(s??{}).map(([e,t])=>[`output.topological.${e}`,t])),...Object.fromEntries(Object.entries(d??{}).map(([e,t])=>[`output.status.${e}`,t]))}),m=a.geometry.kind!==`points`&&a.geometry.positions.length>0;h(o,Object.fromEntries(p),[[`equalsExact`,`equalsIdentical`],...m?[[`output.status.overflow`,`output.status.intersectionCount`]]:[]]),u(o,{isRing:a.geometry.kind===`points`?void 0:a.output.isRing},{isSimple:a.output.isSimple}),u(o,{isSimple:a.output.isSimple},{overflow:m?d?.overflow:void 0,uniqueOffsets:a.geometry.kind===`points`&&a.geometry.featureOffsets?a.output.uniqueOffsets:void 0}),u(o,s??{},{relate:a.output.relate});let{geometry:g}=a;if(this.featureCount=U(g),this.vertexCount=g.positions.length,this.validateGeometry(`geometry`,g),this.featureCount<1)throw Error(`${o} geometry must contain at least one feature`);for(let[e,t]of[[`isSimple`,a.output.isSimple],[`isRing`,a.output.isRing],[`isClosed`,a.output.isClosed],[`isCcw`,a.output.isCcw],[`numPoints`,a.output.numPoints],[`numCoordinates`,a.output.numCoordinates],[`numInteriorRings`,a.output.numInteriorRings],[`numGeometries`,a.output.numGeometries],[`equalsExact`,a.output.equalsExact],[`equalsIdentical`,a.output.equalsIdentical]])if(t&&(l(t,[`uint32`],`${o} ${e}`),t.length!==this.featureCount))throw Error(`${o} ${e} length must equal the feature count`);if((a.output.isSimple||a.output.isRing)&&!a.output.status?.overflow)throw Error(`${o} isSimple and isRing require status.overflow and intersectionCapacity`);this.requiresIntersections()&&a.geometry.kind!==`points`&&e(o,a.leafCapacity===void 0||a.leafCapacity>=this.vertexCount||!!a.output.status?.overflow,`leafCapacity ${String(a.leafCapacity)} below the right segment slot count ${this.vertexCount} requires output.status.overflow; use a complete tree for an intersectionCount-only request`),this.requiresIntersections()&&c(o,`intersectionCapacity`,a.intersectionCapacity);for(let[e,t]of[[`overflow`,a.output.status?.overflow],[`intersectionCount`,a.output.status?.intersectionCount]])if(t&&(l(t,[`uint32`],`${o} ${e}`),t.length<1))throw Error(`${o} ${e} must contain one uint32 row`);if(a.output.equalsExact||a.output.equalsIdentical){let{other:e}=a;if(!e)throw Error(`${o} equalsExact and equalsIdentical require other`);if(this.validateGeometry(`other`,e),e.kind!==g.kind||U(e)!==this.featureCount)throw Error(`${o} other must have the kind and feature count of geometry`)}if(a.output.relate||Object.values(a.output.topological??{}).some(Boolean)){if(!a.other)throw Error(`${o} output.relate and output.topological require other`);if(this.validateGeometry(`other`,a.other),u(o,[a.output.relate,...Object.values(a.output.topological??{})],[...H(a.geometry),...H(a.other)]),U(a.other)!==this.featureCount)throw Error(`${o} other must have the same feature count for aligned topology`);for(let[e,t]of Object.entries({relate:a.output.relate,...a.output.topological}))if(t&&(l(t,[`uint32`],`${o} output.${e}`),t.length!==this.featureCount))throw Error(`${o} output.${e} length must equal feature count`)}if(a.output.equalsExact){if(!a.parameters)throw Error(`${o} equalsExact requires parameters`);if(l(a.parameters,[`float32`],`${o} parameters`),a.parameters.length<4)throw Error(`${o} parameters must hold 4 elements`)}if(a.output.uniquePositions||a.output.uniqueOffsets){if(!a.output.uniquePositions||!a.output.uniqueOffsets)throw Error(`${o} uniquePositions and uniqueOffsets must be given together`);if(l(a.output.uniquePositions,[`float32x2`],`${o} uniquePositions`),l(a.output.uniqueOffsets,[`uint32`],`${o} uniqueOffsets`),a.output.uniquePositions.length<this.vertexCount)throw Error(`${o} uniquePositions must hold at least the vertex count`);if(a.output.uniqueOffsets.length!==this.featureCount+1)throw Error(`${o} uniqueOffsets must have featureCount + 1 rows`)}}validateGeometry(e,t){let{id:n}=this;l(t.positions,[`float32x2`],`${n} ${e}.positions`),t.kind!==`polygons`&&t.featureOffsets&&m(n,t);for(let r of H(t).slice(1))if(l(r,[`uint32`],`${n} ${e} offsets`),r.length<1)throw Error(`${n} ${e} offsets require a terminal entry`)}requiresIntersections(){let{output:e}=this.props;return!!(e.isSimple||e.isRing||e.status?.intersectionCount||e.status?.overflow)}getViews(){let{props:e}=this;return[...H(e.geometry),...(e.output.equalsExact||e.output.equalsIdentical||e.output.relate||e.output.topological)&&e.other?H(e.other):[],e.output.isSimple,e.output.isRing,e.output.isClosed,e.output.isCcw,e.output.numPoints,e.output.numCoordinates,e.output.numInteriorRings,e.output.numGeometries,e.output.status?.overflow,e.output.status?.intersectionCount,e.output.equalsExact?e.parameters:void 0,e.output.equalsExact,e.output.equalsIdentical,e.output.relate,...Object.values(e.output.topological??{}),e.output.uniquePositions,e.output.uniqueOffsets]}getCommandNodes(e){let{id:t,props:r,featureCount:i}=this;T(e,t,Object.fromEntries(this.getViews().map((e,t)=>[String(t),e]))),this.requiresIntersections()&&r.geometry.kind!==`points`&&s(t,`geometry.positions rows`,this.vertexCount,d(e.device)),this.vertexCount>0&&this.requiresIntersections()&&r.geometry.kind!==`points`&&O(e,t,this.vertexCount,this.vertexCount,r.intersectionCapacity,r.leafCapacity),E(e,t,{featureColumns:i*(r.output.equalsExact||r.output.equalsIdentical?12:4),...r.output.relate||r.output.topological?{alignedMatrices:i*4,...r.geometry.kind===`polygons`||r.other?.kind===`polygons`?{alignedPolygonRanges:i*8}:{}}:{},...r.output.uniquePositions||r.geometry.kind===`points`&&r.geometry.featureOffsets&&r.output.isSimple?D(this.vertexCount):{}});let{geometry:a}=r,c=[],l=W(`g`,a),u=`${Z}\n${K(`g`,a)}`,p=a.kind===`lines`,m=p&&!!a.featureOffsets,h=(n,r,a,s={})=>{c.push(o(e,{id:`${t}-${n}`,operation:q,variant:n,bindings:[...l,...s.bindings??[],{name:`output`,view:r,type:`u32`,access:`read_write`}],invocationCount:i,declarations:`${u}\n${s.declarations??``}`,body:a}))},g=`let start = gVertexStart(index);
  let end = gVertexStart(index + 1u);`,_=e=>`output[outputOffset + index] = ${e};`;if(r.output.isClosed&&h(`is-closed`,r.output.isClosed,m?`let first = gFeatureOffsets[gFeatureOffsetsOffset + index];
  let last = gFeatureOffsets[gFeatureOffsetsOffset + index + 1u];
  var closed = first < last;
  for (var line = first; line < last; line++) {
    let start = gLineOffsets[gLineOffsetsOffset + line];
    let end = gLineOffsets[gLineOffsetsOffset + line + 1u];
    if (${Q} == 0u) { closed = false; }
  }
  ${_(`select(0u, 1u, closed)`)}`:p?`${g}\n  ${_(Q)}`:_(`0u`)),r.output.numPoints&&h(`num-points`,r.output.numPoints,p&&!m?`${g}\n  ${_(`end - start`)}`:_(`0u`)),r.output.numCoordinates&&h(`num-coordinates`,r.output.numCoordinates,`${g}\n  ${_(`end - start`)}`),r.output.numInteriorRings&&h(`num-interior-rings`,r.output.numInteriorRings,a.kind===`polygons`?`let firstPolygon = gFeatureOffsets[gFeatureOffsetsOffset + index];
  let polygonCount = gFeatureOffsets[gFeatureOffsetsOffset + index + 1u] - firstPolygon;
  var holes = 0u;
  if (polygonCount == 1u) {
    let ringCount = gPolygonOffsets[gPolygonOffsetsOffset + firstPolygon + 1u] - gPolygonOffsets[gPolygonOffsetsOffset + firstPolygon];
    holes = select(0u, ringCount - 1u, ringCount > 0u);
  }
  ${_(`holes`)}`:_(`0u`)),r.output.numGeometries&&h(`num-geometries`,r.output.numGeometries,a.featureOffsets?_(`gFeatureOffsets[gFeatureOffsetsOffset + index + 1u] - gFeatureOffsets[gFeatureOffsetsOffset + index]`):_(`1u`)),r.output.isCcw&&h(`is-ccw`,r.output.isCcw,p&&!m?`${g}\n  ${_(`getLineIsCcw(start, end - start)`)}`:_(`0u`),{declarations:`${f}\n${ee}`}),this.requiresIntersections()&&a.kind!==`points`){let o=r.output.isSimple??n(e,`${t}-simple`,`uint32`,i);c.push(...this.getSimplicityNodes(e,a,o)),r.output.isRing&&h(`is-ring`,r.output.isRing,p&&!m?`${g}\n  ${_(`select(0u, simple[simpleOffset + index], ${Q} == 1u)`)}`:_(`0u`),{bindings:[{name:`simple`,view:o,type:`u32`,access:`read`}]})}else if(r.output.isSimple&&!a.featureOffsets&&h(`is-simple`,r.output.isSimple,_(`1u`)),r.output.isRing&&h(`is-ring`,r.output.isRing,_(`0u`)),this.requiresIntersections())for(let[n,i]of Object.entries(r.output.status??{}))i&&c.push(o(e,{id:`${t}-${n}-clear`,operation:q,bindings:[{name:`output`,view:i,type:`u32`,access:`read_write`}],invocationCount:1,body:`output[outputOffset] = 0u;`}));(r.output.equalsExact||r.output.equalsIdentical)&&c.push(...this.getPairNodes(e)),(r.output.relate||Object.values(r.output.topological??{}).some(Boolean))&&c.push(...V(e,t,r,i));let v=a.kind===`points`&&!!a.featureOffsets&&!!r.output.isSimple;if(r.output.uniquePositions||v){let a=r.output.uniquePositions??n(e,`${t}-unique-positions`,`float32x2`,this.vertexCount),o=r.output.uniqueOffsets??n(e,`${t}-unique-offsets`,`uint32`,i+1);c.push(...this.getUniquePointNodes(e,l,u,a,o)),v&&r.output.isSimple&&h(`is-simple`,r.output.isSimple,`${g}\n  ${_(`select(0u, 1u, uniqueOffsets[uniqueOffsetsOffset + index + 1u] - uniqueOffsets[uniqueOffsetsOffset + index] == end - start)`)}`,{bindings:[{name:`uniqueOffsets`,view:o,type:`u32`,access:`read`}]})}return c}getSimplicityNodes(e,t,r){let{id:i,props:a,featureCount:s}=this,c=a.intersectionCapacity,l=[];if(l.push(o(e,{id:`${i}-simple-clear`,operation:q,variant:`simple-clear`,bindings:[{name:`output`,view:r,type:`u32`,access:`read_write`}],invocationCount:s,body:`output[outputOffset + index] = 1u;`})),this.vertexCount===0){for(let[t,n]of Object.entries(a.output.status??{}))n&&l.push(o(e,{id:`${i}-${t}-empty`,operation:q,invocationCount:1,bindings:[{name:`output`,view:n,type:`u32`,access:`read_write`}],body:`output[outputOffset]=0u;`}));return l}let u=a.output.status?.overflow??n(e,`${i}-overflow`,`uint32`,1),d=n(e,`${i}-pair-left`,`uint32`,c),m=n(e,`${i}-pair-right`,`uint32`,c),h=n(e,`${i}-pair-count`,`uint32`,1),g=n(e,`${i}-left-features`,`uint32`,c),_=n(e,`${i}-left-rings`,`uint32`,c),v=n(e,`${i}-right-rings`,`uint32`,c);return l.push(...p(e,{id:`${i}-intersection`,left:t,sameFeatureOnly:!0,leafCapacity:a.leafCapacity,output:{pairs:{leftRows:d,rightRows:m,status:{count:h,overflow:u,requiredCount:a.output.status?.intersectionCount}},leftFeatures:g,leftRings:_,rightRings:v}})),l.push(o(e,{id:`${i}-simple-fold`,operation:q,variant:`simple-fold`,bindings:t.kind===`lines`&&t.featureOffsets?[...W(`g`,t),{name:`pairCount`,view:h,type:`u32`,access:`read`},{name:`pairLeft`,view:d,type:`u32`,access:`read`},{name:`pairRight`,view:m,type:`u32`,access:`read`},{name:`simple`,view:r,type:`atomic<u32>`,access:`read_write`}]:[{name:`pairCount`,view:h,type:`u32`,access:`read`},{name:`leftFeatures`,view:g,type:`u32`,access:`read`},{name:`leftRings`,view:_,type:`u32`,access:`read`},{name:`rightRings`,view:v,type:`u32`,access:`read`},{name:`simple`,view:r,type:`atomic<u32>`,access:`read_write`}],invocationCount:c,declarations:t.kind===`lines`&&t.featureOffsets?`${Z}\n${f}\n${K(`g`,t)}
fn isOpenPartEndpoint(line: u32, point: vec2f) -> bool {
  let start = gLineOffsets[gLineOffsetsOffset + line];
  let end = gLineOffsets[gLineOffsetsOffset + line + 1u];
  if (end - start < 2u) { return false; }
  let first = gVertex(start);
  let last = gVertex(end - 1u);
  return !samePoint(first, last) && (samePoint(point, first) || samePoint(point, last));
}`:`const SAME_RING_ONLY: bool = ${t.kind===`polygons`};`,body:t.kind===`lines`&&t.featureOffsets?`if (index >= pairCount[pairCountOffset]) { return; }
  let left = pairLeft[pairLeftOffset + index];
  let right = pairRight[pairRightOffset + index];
  let leftLine = gLastLine(${t.lineOffsets.length-1}u, left);
  let rightLine = gLastLine(${t.lineOffsets.length-1}u, right);
  if (leftLine != rightLine) {
    let hit = classifySegments(gVertex(left), gVertex(left + 1u), gVertex(right), gVertex(right + 1u), false);
    if ((hit.kind == KIND_TOUCH || hit.kind == KIND_COLLINEAR_TOUCH) &&
        isOpenPartEndpoint(leftLine, hit.point) && isOpenPartEndpoint(rightLine, hit.point)) { return; }
  }
  atomicAnd(&simple[simpleOffset + gFeatureOfVertex(left)], 0u);`:`if (index >= pairCount[pairCountOffset]) { return; }
  if (SAME_RING_ONLY && leftRings[leftRingsOffset + index] != rightRings[rightRingsOffset + index]) { return; }
  atomicAnd(&simple[simpleOffset + leftFeatures[leftFeaturesOffset + index]], 0u);`})),l.push(o(e,{id:`${i}-simple-complete`,operation:q,variant:`simple-complete`,bindings:[{name:`overflow`,view:u,type:`u32`,access:`read`},{name:`simple`,view:r,type:`u32`,access:`read_write`}],invocationCount:s,body:`if (overflow[overflowOffset] != 0u) { simple[simpleOffset + index] = 0u; }`})),l}getPairNodes(e){let{id:t,props:r,featureCount:i}=this,a=r.geometry,s=r.other,c=[],l=n(e,`${t}-pair-layout`,`uint32`,i*3),u=`${K(`a`,a,!1)}\n${K(`b`,s,!1)}`,d;if(a.kind===`polygons`)d=`let firstA = aFeatureOffsets[aFeatureOffsetsOffset + index];
  let lastA = aFeatureOffsets[aFeatureOffsetsOffset + index + 1u];
  let firstB = bFeatureOffsets[bFeatureOffsetsOffset + index];
  let lastB = bFeatureOffsets[bFeatureOffsetsOffset + index + 1u];
  var matches = (lastA - firstA) == (lastB - firstB);
  for (var k = 0u; matches && k < lastA - firstA; k++) {
    let ringsStartA = aPolygonOffsets[aPolygonOffsetsOffset + firstA + k];
    let ringsEndA = aPolygonOffsets[aPolygonOffsetsOffset + firstA + k + 1u];
    let ringsStartB = bPolygonOffsets[bPolygonOffsetsOffset + firstB + k];
    let ringsEndB = bPolygonOffsets[bPolygonOffsetsOffset + firstB + k + 1u];
    if (ringsEndA - ringsStartA != ringsEndB - ringsStartB) { matches = false; break; }
    for (var r = 0u; r < ringsEndA - ringsStartA; r++) {
      let countA = aRingOffsets[aRingOffsetsOffset + ringsStartA + r + 1u] - aRingOffsets[aRingOffsetsOffset + ringsStartA + r];
      let countB = bRingOffsets[bRingOffsetsOffset + ringsStartB + r + 1u] - bRingOffsets[bRingOffsetsOffset + ringsStartB + r];
      if (countA != countB) { matches = false; break; }
    }
  }`;else if(a.kind===`lines`&&s.kind===`lines`&&(a.featureOffsets||s.featureOffsets)){let e=(e,t)=>t?`${e}FeatureOffsets[${e}FeatureOffsetsOffset + index]`:`index`,t=(e,t)=>t?`${e}FeatureOffsets[${e}FeatureOffsetsOffset + index + 1u]`:`index + 1u`;d=`let firstA = ${e(`a`,!!a.featureOffsets)};
  let firstB = ${e(`b`,!!s.featureOffsets)};
  let lastA = ${t(`a`,!!a.featureOffsets)};
  let lastB = ${t(`b`,!!s.featureOffsets)};
  var matches = ${!!a.featureOffsets==!!s.featureOffsets} && lastA - firstA == lastB - firstB;
  for (var part = 0u; matches && part < lastA - firstA; part++) {
    let countA = aLineOffsets[aLineOffsetsOffset + firstA + part + 1u] - aLineOffsets[aLineOffsetsOffset + firstA + part];
    let countB = bLineOffsets[bLineOffsetsOffset + firstB + part + 1u] - bLineOffsets[bLineOffsetsOffset + firstB + part];
    if (countA != countB) { matches = false; }
  }`}else d=`let matches = ${!!a.featureOffsets==!!s.featureOffsets} && (aVertexStart(index + 1u) - aVertexStart(index)) == (bVertexStart(index + 1u) - bVertexStart(index));`;c.push(o(e,{id:`${t}-pair-structure`,operation:q,variant:`pair-structure`,bindings:[...W(`a`,a,!1),...W(`b`,s,!1),{name:`pairLayout`,view:l,type:`u32`,access:`read_write`}],invocationCount:i,declarations:`${u}\nconst STRUCTURE_MISMATCH: u32 = ${J}u;`,body:`${d}
  let startA = aVertexStart(index);
  let startB = bVertexStart(index);
  pairLayout[pairLayoutOffset + index * 3u] = startA;
  pairLayout[pairLayoutOffset + index * 3u + 1u] = startB;
  pairLayout[pairLayoutOffset + index * 3u + 2u] = select(STRUCTURE_MISMATCH, aVertexStart(index + 1u) - startA, matches);`}));let{parameters:f}=r,{equalsExact:p,equalsIdentical:m}=r.output,h=[...a.positions.length?[{name:`aPositions`,view:a.positions,type:`f32`,access:`read`}]:[],...s.positions.length?[{name:`bPositions`,view:s.positions,type:`f32`,access:`read`}]:[],{name:`pairLayout`,view:l,type:`u32`,access:`read`}];return p&&f&&h.push({name:`parameters`,view:f,type:`f32`,access:`read`},{name:`exactOutput`,view:p,type:`u32`,access:`read_write`}),m&&h.push({name:`identicalOutput`,view:m,type:`u32`,access:`read_write`}),c.push(o(e,{id:`${t}-pair-compare`,operation:q,variant:`pair-compare`,bindings:h,invocationCount:i,declarations:`${Z}
const STRUCTURE_MISMATCH: u32 = ${J}u;
const WRITE_EXACT: bool = ${!!p};
const WRITE_IDENTICAL: bool = ${!!m};
fn readA(vertex: u32) -> vec2f { return ${a.positions.length?`vec2f(aPositions[aPositionsOffset + vertex * 2u], aPositions[aPositionsOffset + vertex * 2u + 1u])`:`vec2f(0.0)`}; }
fn readB(vertex: u32) -> vec2f { return ${s.positions.length?`vec2f(bPositions[bPositionsOffset + vertex * 2u], bPositions[bPositionsOffset + vertex * 2u + 1u])`:`vec2f(0.0)`}; }`,body:`let count = pairLayout[pairLayoutOffset + index * 3u + 2u];
  var exactMatch = count != STRUCTURE_MISMATCH;
  var identicalMatch = exactMatch;
  if (exactMatch) {
    let startA = pairLayout[pairLayoutOffset + index * 3u];
    let startB = pairLayout[pairLayoutOffset + index * 3u + 1u];
    ${p?`let tolerance = parameters[parametersOffset];`:``}
    for (var k = 0u; k < count; k++) {
      let a = readA(startA + k);
      let b = readB(startB + k);
      ${p?`if (exactMatch && !withinTolerance(a, b, tolerance)) { exactMatch = false; }`:``}
      ${m?`if (identicalMatch && !identicalPosition(a, b)) { identicalMatch = false; }`:``}
      if ((!WRITE_EXACT || !exactMatch) && (!WRITE_IDENTICAL || !identicalMatch)) { break; }
    }
  }
  ${p?`exactOutput[exactOutputOffset + index] = select(0u, 1u, exactMatch);`:``}
  ${m?`identicalOutput[identicalOutputOffset + index] = select(0u, 1u, identicalMatch);`:``}`})),c}getUniquePointNodes(e,t,r,s,c){let{id:l,featureCount:u,vertexCount:d}=this,f=[];if(d===0)return[o(e,{id:`${l}-unique-empty-offsets`,operation:q,invocationCount:u+1,bindings:[{name:`output`,view:c,type:`u32`,access:`read_write`}],body:`output[outputOffset+index]=0u;`})];let p=t=>n(e,`${l}-${t}`,`uint32`,d),m=p(`keys-y`),h=p(`identity`),g=p(`sorted-y`),_=p(`order-y`),v=p(`keys-x`),y=p(`sorted-x`),b=p(`order-x`),x=p(`keys-feature`),S=p(`sorted-feature`),C=p(`order`),w=p(`first-flags`),T=p(`first-starts`),E=(n,i,a,s=d)=>{f.push(o(e,{id:`${l}-unique-${n}`,operation:q,variant:`unique-${n}`,bindings:[...t,...i],invocationCount:s,declarations:`${r}\n${$}`,body:a}))},D=(e,t)=>({name:e,view:t,type:`u32`,access:`read`}),O=(e,t)=>({name:e,view:t,type:`u32`,access:`read_write`}),k=(t,n,r,i,o,s=32)=>f.push(...new a({id:`${l}-unique-sort-${t}`,keys:n,values:r,outputKeys:i,outputValues:o,keyBits:s}).getCommandNodes(e));return E(`keys-y`,[O(`keysOut`,m),O(`idsOut`,h)],`keysOut[keysOutOffset + index] = getOrderKey(gVertex(index).y);
  idsOut[idsOutOffset + index] = index;`),k(`y`,m,h,g,_),E(`keys-x`,[D(`orderIn`,_),O(`keysOut`,v)],`keysOut[keysOutOffset + index] = getOrderKey(gVertex(orderIn[orderInOffset + index]).x);`),k(`x`,v,_,y,b),E(`keys-feature`,[D(`orderIn`,b),O(`keysOut`,x)],`keysOut[keysOutOffset + index] = min(gFeatureOfVertex(orderIn[orderInOffset + index]), g_FEATURE_COUNT);`),k(`feature`,x,b,S,C,Math.max(1,Math.ceil(Math.log2(u+1)))),E(`mark`,[D(`sortedFeature`,S),D(`order`,C),O(`flags`,w)],`let vertex = order[orderOffset + index];
  var first = index == 0u;
  if (!first) {
    let previous = order[orderOffset + index - 1u];
    first = sortedFeature[sortedFeatureOffset + index - 1u] != sortedFeature[sortedFeatureOffset + index]
      || !samePoint(gVertex(vertex), gVertex(previous));
  }
  flags[flagsOffset + vertex] = select(0u, 1u, first);`),f.push(...new i({id:`${l}-unique-scan`,input:w,output:T,mode:`exclusive`}).getCommandNodes(e)),E(`emit`,[D(`flags`,w),D(`starts`,T),{name:`uniquePositions`,view:s,type:`f32`,access:`read_write`}],`if (flags[flagsOffset + index] == 1u) {
    let point = gVertex(index);
    let slot = starts[startsOffset + index];
    uniquePositions[uniquePositionsOffset + slot * 2u] = point.x;
    uniquePositions[uniquePositionsOffset + slot * 2u + 1u] = point.y;
  }`),E(`offsets`,[D(`flags`,w),D(`starts`,T),O(`uniqueOffsets`,c)],`let vertex = gVertexStart(index);
  var prefix = 0u;
  if (vertex >= g_VERTEX_COUNT) {
    prefix = starts[startsOffset + g_VERTEX_COUNT - 1u] + flags[flagsOffset + g_VERTEX_COUNT - 1u];
  } else {
    prefix = starts[startsOffset + vertex];
  }
  uniqueOffsets[uniqueOffsetsOffset + index] = prefix;`,u+1),f}},Z=`
fn isNaNBits(value: f32) -> bool { return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u; }
fn canonicalBits(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}
fn samePoint(first: vec2f, second: vec2f) -> bool {
  return canonicalBits(first.x) == canonicalBits(second.x) && canonicalBits(first.y) == canonicalBits(second.y);
}
fn identicalValue(first: f32, second: f32) -> bool {
  return canonicalBits(first) == canonicalBits(second) || (isNaNBits(first) && isNaNBits(second));
}
fn identicalPosition(first: vec2f, second: vec2f) -> bool {
  return identicalValue(first.x, second.x) && identicalValue(first.y, second.y);
}
${g}
fn withinTolerance(first:vec2f,second:vec2f,tolerance:f32)->bool {
 return geometryWithinTolerance(first,second,tolerance);
}
`,Q=`select(0u, 1u, end >= start + 2u && samePoint(gVertex(start), gVertex(end - 1u)))`,$=`
fn getOrderKey(value: f32) -> u32 {
  var bits = bitcast<u32>(value);
  if ((bits & 0x7fffffffu) == 0u) { bits = 0u; }
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
`,ee=`
fn getLineIsCcw(start: u32, size: u32) -> u32 {
  if (size < 4u) { return 0u; }
  let pointCount = size - 1u;
  var upHigh = gVertex(start);
  var upLow = upHigh;
  var previousY = upHigh.y;
  var upHighIndex = 0u;
  for (var i = 1u; i <= pointCount; i++) {
    let point = gVertex(start + i);
    if (point.y > previousY && point.y >= upHigh.y) {
      upHigh = point;
      upHighIndex = i;
      upLow = gVertex(start + i - 1u);
    }
    previousY = point.y;
  }
  if (upHighIndex == 0u) { return 0u; }
  var downLowIndex = upHighIndex;
  for (var step = 0u; step < size; step++) {
    downLowIndex = (downLowIndex + 1u) % pointCount;
    if (!(downLowIndex != upHighIndex && gVertex(start + downLowIndex).y == upHigh.y)) { break; }
  }
  let downLow = gVertex(start + downLowIndex);
  let downHigh = gVertex(start + select(pointCount - 1u, downLowIndex - 1u, downLowIndex > 0u));
  if (samePoint(upHigh, downHigh)) {
    if (samePoint(upLow, upHigh) || samePoint(downLow, upHigh) || samePoint(upLow, downLow)) { return 0u; }
    return select(0u, 1u, orientSign(upLow, upHigh, downLow) == 1);
  }
  return select(0u, 1u, downHigh.x < upHigh.x);
}
`;function te(e,t){let n=F(e,t,{rows:3,columns:5,vertexCount:8,irregularity:.2}),r=[],i=[0];for(let e=0;e<n.count;e++){let t=n.ringOffsets[e],a=[];for(let e=0;e<8;e++)a.push([n.positions[(t+e)*2],n.positions[(t+e)*2+1]]);let o=e%4;o===1&&a.reverse(),o===2&&([a[2],a[3]]=[a[3],a[2]]),o!==3&&a.push(a[0]);for(let[e,t]of a)r.push(e,t);i.push(r.length/2)}let a=Float32Array.from({length:n.count*2},(e,t)=>{let n=0;for(let e=i[t>>1];e<i[(t>>1)+1];e++)n+=r[e*2+(t&1)];return n/(i[(t>>1)+1]-i[t>>1])});return{count:n.count,positions:Float32Array.from(r),lineOffsets:Uint32Array.from(i),lineCenters:a,index:A(a),focus:{line:-1}}}var ne=M({parameters:R,caption:`Per-line flags: simple, ring, closed and counter-clockwise.`,createInputs:({seed:e,world:t})=>te(j(e),t),build(e,t){let n=e.upload(`positions`,`float32x2`,t.positions),r=e.upload(`line-offsets`,`uint32`,t.lineOffsets),i={isSimple:e.allocate(`is-simple`,`uint32`,t.count),isRing:e.allocate(`is-ring`,`uint32`,t.count),isClosed:e.allocate(`is-closed`,`uint32`,t.count),isCcw:e.allocate(`is-ccw`,`uint32`,t.count)};e.graph.add(new X({geometry:{kind:`lines`,positions:n.view,lineOffsets:r.view},intersectionCapacity:4096,output:{isSimple:i.isSimple.view,isRing:i.isRing.view,isClosed:i.isClosed.view,isCcw:i.isCcw.view,status:{overflow:e.allocate(`overflow`,`uint32`,1).view}}}));let a=e.upload(`line-of-vertex`,`uint32`,N(t.lineOffsets));return{update:()=>void 0,outputs:{columns:i,positions:n,edges:e.upload(`edges`,`uint32x2`,P(t.lineOffsets)),flags:[L(e,`simple`,i.isSimple,a),L(e,`ring`,i.isRing,a),L(e,`closed`,i.isClosed,a),L(e,`ccw`,i.isCcw,a)]}}},interaction:{kind:`probe`,hint:`hover a line`,rest:({inputs:e,toUnit:t})=>t([e.lineCenters[4],e.lineCenters[5]]),resolve(e,{inputs:t,outputs:n,peek:r}){let i=k(t.index,e.x,e.y,t.focus.line);if(t.focus.line=i,i<0)return{};let a=t.lineOffsets[i],o=t.lineOffsets[i+1],s=[[`isSimple`,r(n.columns.isSimple)],[`isRing`,r(n.columns.isRing)],[`isClosed`,r(n.columns.isClosed)],[`isCcw`,r(n.columns.isCcw)]],c=I(t.positions,a,o-a-1);return{focus:i,glyphs:[{shape:`polyline`,points:t.positions.subarray(a*2,o*2)},...s[0][1]?.[i]===0?c.map(e=>({shape:`dot`,at:e})):[]],readout:s.map(([e,t])=>`${e} ${t?t[i]===1:`...`}`).join(` · `)}}},draw:({outputs:e,values:t})=>[{layer:`segments`,nodes:e.positions,edges:e.edges,values:e.flags[t.output],radius:2.8}]});export{ne as default};