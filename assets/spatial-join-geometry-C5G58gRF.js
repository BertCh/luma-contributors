import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t}from"./ports-ZYNG_8nR.js";import{F as n,j as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as a,r as o}from"./spatial-join-passes-vQPcJvPO.js";var s=`GPUSpatialPredicateJoin`;function c(e){return(e.kind===`points`||e.kind===`lines`)&&`featureOffsets`in e&&e.featureOffsets!==void 0}function l(t,n,r){(r.kind===`points`||r.kind===`lines`)&&e(t,!(`featureOffsets`in r)||r.featureOffsets===void 0,`${n}.featureOffsets multipart ${r.kind} are unsupported; use explicit part rows with an owner map or a feature-level CPU join`)}function u(e){if(c(e))return e.featureOffsets.length-1;switch(e.kind){case`points`:return e.positions.length;case`lines`:return e.lineOffsets.length-1;case`polygons`:return e.featureOffsets.length-1}}function d(e){return e.kind===`lines`?[e.positions,e.lineOffsets,...c(e)?[e.featureOffsets]:[]]:e.kind===`polygons`?[e.positions,e.featureOffsets,e.polygonOffsets,e.ringOffsets]:[e.positions,...c(e)?[e.featureOffsets]:[]]}function f(e,n,i,a={}){a.allowMultipart||l(e,n,i);for(let t of[...d(i),i.sourceIds])t&&r(t,[`float32x2`,`uint32`],`${e} ${n}`);if(t(`${e} ${n}`,i),!a.allowEmpty&&u(i)<1)throw Error(`${e} ${n} needs at least one feature`)}function p(e,t){for(let[n,i]of Object.entries(t))if(i&&(r(i,[`uint32`],`${e} output.status.${n}`),i.length<1))throw Error(`${e} output.status.${n} needs one row`)}function m(e,t){if(e.kind!==t.kind)return!1;let r=d(e),i=d(t);return r.length===i.length&&r.every((e,t)=>{let r=i[t];return(e.buffer.defaultBuffer?n(e.buffer.defaultBuffer):e.buffer)===(r.buffer.defaultBuffer?n(r.buffer.defaultBuffer):r.buffer)&&e.format===r.format&&e.length===r.length&&e.byteOffset===r.byteOffset&&e.byteStride===r.byteStride})}function h(e,t,n){let{geometry:r}=n;return i(e,{id:t,operation:s,variant:`feature-rings`,bindings:[{name:`featureOffsets`,view:r.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:r.polygonOffsets,type:`u32`,access:`read`},{name:`featureRings`,view:n.featureRings,type:`u32`,access:`read_write`}],invocationCount:n.featureCount,declarations:`const POLYGON_COUNT: u32 = ${r.polygonOffsets.length-1}u;
const RING_COUNT: u32 = ${r.ringOffsets.length-1}u;`,body:`let polygonStart = featureOffsets[featureOffsetsOffset + index];
  let polygonEnd = featureOffsets[featureOffsetsOffset + index + 1u];
  var ringStart = 0u;
  var ringEnd = 0u;
  if (polygonStart <= polygonEnd && polygonEnd <= POLYGON_COUNT) {
    let first = polygonOffsets[polygonOffsetsOffset + polygonStart];
    let last = polygonOffsets[polygonOffsetsOffset + polygonEnd];
    if (first <= last && last <= RING_COUNT) { ringStart = first; ringEnd = last; }
  }
  featureRings[featureRingsOffset + index * 2u] = ringStart;
  featureRings[featureRingsOffset + index * 2u + 1u] = ringEnd;`})}function g(e,t,n){let{geometry:r}=n;if(r.kind===`points`&&!c(r))return a(e,{id:t,operation:n.operation??s,featureCount:n.featureCount,source:{kind:`points`,positions:r.positions},minima:n.minima,maxima:n.maxima});let l=[{name:`positions`,view:r.positions,type:`f32`,access:`read`}],u;if(c(r)){l.push({name:`featureOffsets`,view:r.featureOffsets,type:`u32`,access:`read`});let e=r.kind===`points`?r.positions.length:r.lineOffsets.length-1;r.kind===`lines`&&l.push({name:`lineOffsets`,view:r.lineOffsets,type:`u32`,access:`read`}),u=`let partStart = featureOffsets[featureOffsetsOffset + index];
  let partEnd = featureOffsets[featureOffsetsOffset + index + 1u];
  var vertexStart = 0u;
  var vertexEnd = 0u;
  if (partStart < partEnd && partEnd <= ${e}u) {
    vertexStart = ${r.kind===`points`?`partStart`:`lineOffsets[lineOffsetsOffset + partStart]`};
    vertexEnd = min(${r.kind===`points`?`partEnd`:`lineOffsets[lineOffsetsOffset + partEnd]`}, VERTEX_COUNT);
  }`}else r.kind===`lines`?(l.push({name:`lineOffsets`,view:r.lineOffsets,type:`u32`,access:`read`}),u=`let vertexStart = lineOffsets[lineOffsetsOffset + index];
  let vertexEnd = min(lineOffsets[lineOffsetsOffset + index + 1u], VERTEX_COUNT);`):r.kind===`polygons`?(l.push({name:`featureRings`,view:n.featureRings,type:`u32`,access:`read`},{name:`ringOffsets`,view:r.ringOffsets,type:`u32`,access:`read`}),u=`let ringStart = featureRings[featureRingsOffset + index * 2u];
  let ringEnd = featureRings[featureRingsOffset + index * 2u + 1u];
  var vertexStart = 0u;
  var vertexEnd = 0u;
  if (ringStart < ringEnd) {
    vertexStart = ringOffsets[ringOffsetsOffset + ringStart];
    vertexEnd = min(ringOffsets[ringOffsetsOffset + ringEnd], VERTEX_COUNT);
  }`):u=`let vertexStart = index; let vertexEnd = index + 1u;`;return l.push({name:`featureMinima`,view:n.minima,type:`f32`,access:`read_write`},{name:`featureMaxima`,view:n.maxima,type:`f32`,access:`read_write`}),i(e,{id:t,operation:n.operation??s,variant:`bounds-${r.kind}`,bindings:l,invocationCount:n.featureCount,declarations:`${o}
const VERTEX_COUNT: u32 = ${r.positions.length}u;`,body:`${u}
  var minimum = vec2f(FLOAT32_MAXIMUM);
  var maximum = vec2f(-FLOAT32_MAXIMUM);
  ${n.rejectNonFiniteFeature?`var invalid = false;`:``}
  for (var vertex = vertexStart; vertex < vertexEnd; vertex++) {
    let position = vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
    if (isFiniteValue(position.x) && isFiniteValue(position.y)) {
      minimum = min(minimum, position);
      maximum = max(maximum, position);
    } ${n.rejectNonFiniteFeature?`else { invalid = true; }`:``}
  }
  ${n.rejectNonFiniteFeature?`if (invalid) { minimum = vec2f(FLOAT32_MAXIMUM); maximum = vec2f(-FLOAT32_MAXIMUM); }`:``}
  featureMinima[featureMinimaOffset + index * 2u] = minimum.x;
  featureMinima[featureMinimaOffset + index * 2u + 1u] = minimum.y;
  featureMaxima[featureMaximaOffset + index * 2u] = maximum.x;
  featureMaxima[featureMaximaOffset + index * 2u + 1u] = maximum.y;`})}export{c as a,p as c,d as i,h as n,m as o,u as r,f as s,g as t};