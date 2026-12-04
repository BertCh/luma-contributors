import{i as e,t}from"./line-feature-provenance-KIOyDmdZ.js";import{d as n,n as r,v as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-scan-DYqXBYCv.js";import{s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{A as s,D as c,O as l,_ as u,j as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as f,r as p,t as m}from"./gpu-line-split-C52eXeSM.js";import{n as h}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{r as g,s as _}from"./topology-status-Bc1c6AYr.js";import{b as v}from"./spatial-context-DmS4L1rK.js";var y=`GPULineNoding`;function b(e,t,n,r,i){l(e,`lines.positions rows`,n,h(t)),l(e,`lines + 4 x intersectionCapacity`,r+4*i,p(t))}var x=class{id;props;spatialContext;constructor(t){this.id=t.id??`line-noding`,this.spatialContext=v(this.id,t.spatialContext);let n=r(t,[`id`,`spatialContext`,`lines`,`intersectionCapacity`,`output`,`spatialSort`,`leafCapacity`]),a=r(n.output,[`endpoints`,`sourceFeatureIds`,`sourceRingIds`,`sourceEdgeIds`,`sourceStartParameters`,`sourceEndParameters`,`status`]);g(this.id,a.status,`output.status`);let o=Object.freeze({...n,lines:e(this.id,n.lines),output:Object.freeze({...a,status:r(a.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`uncertainCount`])})});this.props=o;let{id:c}=this,{lines:l,output:f}=o;if(l.kind!==`lines`)throw Error(`${c} lines must be linestring geometry`);if(d(l.positions,[`float32x2`],`${c} lines.positions`),i(l.lineOffsets,`${c} lines.lineOffsets`),l.lineOffsets.length<2||l.positions.length<1)throw Error(`${c} lines require at least one line and one vertex`);u(c,`intersectionCapacity`,o.intersectionCapacity),o.leafCapacity!==void 0&&s(c,`leafCapacity`,o.leafCapacity);let p=f.endpoints.length;d(f.endpoints,[`float32x4`],`${c} output.endpoints`);for(let[e,t]of[[`sourceFeatureIds`,f.sourceFeatureIds],[`sourceRingIds`,f.sourceRingIds],[`sourceEdgeIds`,f.sourceEdgeIds]])if(i(t,`${c} output.${e}`),t.length!==p)throw Error(`${c} output.${e} length must equal output.endpoints length`);for(let[e,t]of[[`sourceStartParameters`,f.sourceStartParameters],[`sourceEndParameters`,f.sourceEndParameters]])if(d(t,[`float32`],`${c} output.${e}`),t.length!==p)throw Error(`${c} output.${e} length must equal output.endpoints length`);for(let[e,t]of Object.entries(f.status))if(t&&(i(t,`${c} output.status.${e}`),t.length<1))throw Error(`${c} output.status.${e} must contain one row`);if(!f.status.requiredCount||!f.status.candidateOverflow)throw Error(`${c} output.status requires requiredCount and candidateOverflow`)}getCommandNodes(e){let{id:r,props:i}=this,{lines:s,output:l}=i;c(r,e,[s.positions,s.lineOffsets,s.sourceIds,s.featureOffsets,l.endpoints,l.sourceFeatureIds,l.sourceRingIds,l.sourceEdgeIds,l.sourceStartParameters,l.sourceEndParameters,...Object.values(l.status)]),b(r,e.device,s.positions.length,s.lineOffsets.length-1,i.intersectionCapacity);let u=i.intersectionCapacity,d=s.lineOffsets.length-1+u*4,p=s.positions.length+u*8,h=(t,i,a)=>n(e,`${r}-${t}`,i,a),g=h(`piece-positions`,`float32x2`,p),v=h(`piece-offsets`,`uint32`,d+1),x=h(`piece-sources`,`uint32`,d),S=h(`piece-count`,`uint32`,1),C=h(`piece-required-count`,`uint32`,1),w=h(`piece-vertex-count`,`uint32`,1),T=h(`piece-required-vertex-count`,`uint32`,1),E=h(`piece-source-edges`,`uint32`,p),D=h(`split-incomplete`,`uint32`,1),O=[];O.push(...new m({id:`${r}-split`,lines:{kind:`lines`,positions:s.positions,lineOffsets:s.lineOffsets},intersectionCapacity:u,spatialSort:i.spatialSort,leafCapacity:i.leafCapacity,output:{status:{uncertainCount:l.status.uncertainCount},pieces:{geometry:{kind:`lines`,positions:g,lineOffsets:v},sourceFeatureRows:n(e,`${r}-piece-identities`,`uint32`,d),sourcePartRows:x,status:{count:S,requiredCount:C,overflow:D,candidateOverflow:l.status.candidateOverflow,vertexCount:w,requiredVertexCount:T},vertexSourceEdges:E}}}).getCommandNodes(e));let k=h(`segment-flags`,`uint32`,p),A=h(`segment-scan`,`uint32`,p),j=[{name:`pieceOffsets`,view:v,type:`u32`,access:`read`},{name:`pieceCount`,view:S,type:`u32`,access:`read`},{name:`pieceVertexCount`,view:w,type:`u32`,access:`read`}],M=`
fn pieceOfVertex(vertex: u32) -> u32 {
  let count = pieceCount[pieceCountOffset];
  var low = 0u;
  var high = count;
  while (low + 1u < high) {
    let middle = (low + high) / 2u;
    if (pieceOffsets[pieceOffsetsOffset + middle] <= vertex) { low = middle; } else { high = middle; }
  }
  return low;
}`;O.push(o(e,{id:`${r}-segment-flags`,operation:y,variant:`segment-flags`,bindings:[...j,{name:`piecePositions`,view:g,type:`f32`,access:`read`},{name:`flags`,view:k,type:`u32`,access:`read_write`}],invocationCount:p,declarations:M,body:`var valid = false;
  if (index < pieceVertexCount[pieceVertexCountOffset] && pieceCount[pieceCountOffset] > 0u) {
    let piece = pieceOfVertex(index);
    valid = index + 1u < pieceOffsets[pieceOffsetsOffset + piece + 1u];
    if (valid) {
      let base = piecePositionsOffset + index * 2u;
      valid = piecePositions[base] != piecePositions[base + 2u] || piecePositions[base + 1u] != piecePositions[base + 3u];
    }
  }
  flags[flagsOffset + index] = select(0u, 1u, valid);`}),...new a({id:`${r}-segment-scan`,input:k,output:A,mode:`inclusive`}).getCommandNodes(e));let N=l.endpoints.length,P=s.sourceIds&&!s.featureOffsets?[{name:`inputSourceIds`,view:s.sourceIds,type:`u32`,access:`read`}]:[];return O.push(o(e,{id:`${r}-initialize`,operation:y,variant:`initialize`,bindings:[{name:`endpoints`,view:l.endpoints,type:`f32`,access:`read_write`},{name:`sourceFeatureIds`,view:l.sourceFeatureIds,type:`u32`,access:`read_write`},{name:`sourceRingIds`,view:l.sourceRingIds,type:`u32`,access:`read_write`},{name:`sourceEdgeIds`,view:l.sourceEdgeIds,type:`u32`,access:`read_write`},{name:`startParameters`,view:l.sourceStartParameters,type:`f32`,access:`read_write`},{name:`endParameters`,view:l.sourceEndParameters,type:`f32`,access:`read_write`}],invocationCount:N,body:`let endpoint = endpointsOffset + index * 4u;
  endpoints[endpoint] = 0.0; endpoints[endpoint + 1u] = 0.0;
  endpoints[endpoint + 2u] = 0.0; endpoints[endpoint + 3u] = 0.0;
  sourceFeatureIds[sourceFeatureIdsOffset + index] = ${_}u;
  sourceRingIds[sourceRingIdsOffset + index] = ${_}u;
  sourceEdgeIds[sourceEdgeIdsOffset + index] = ${_}u;
  startParameters[startParametersOffset + index] = 0.0;
  endParameters[endParametersOffset + index] = 0.0;`}),o(e,{id:`${r}-write-geometry`,operation:y,variant:`write-geometry`,bindings:[{name:`flags`,view:k,type:`u32`,access:`read`},{name:`scan`,view:A,type:`u32`,access:`read`},{name:`piecePositions`,view:g,type:`f32`,access:`read`},{name:`endpoints`,view:l.endpoints,type:`f32`,access:`read_write`}],invocationCount:p,declarations:`const OUTPUT_CAPACITY: u32 = ${N}u;
fn piecePoint(vertex: u32) -> vec2f {
  return vec2f(piecePositions[piecePositionsOffset + vertex * 2u], piecePositions[piecePositionsOffset + vertex * 2u + 1u]);
}`,body:`if (flags[flagsOffset + index] == 0u) { return; }
  let outputRow = scan[scanOffset + index] - 1u;
  if (outputRow >= OUTPUT_CAPACITY) { return; }
  let a = piecePoint(index);
  let b = piecePoint(index + 1u);
  let endpoint = endpointsOffset + outputRow * 4u;
  endpoints[endpoint] = a.x; endpoints[endpoint + 1u] = a.y;
  endpoints[endpoint + 2u] = b.x; endpoints[endpoint + 3u] = b.y;`}),o(e,{id:`${r}-write-owners`,operation:y,variant:`write-owners`,bindings:[{name:`pieceOffsets`,view:v,type:`u32`,access:`read`},{name:`pieceCount`,view:S,type:`u32`,access:`read`},{name:`flags`,view:k,type:`u32`,access:`read`},{name:`scan`,view:A,type:`u32`,access:`read`},{name:`pieceSources`,view:x,type:`u32`,access:`read`},...P,{name:`sourceFeatureIds`,view:l.sourceFeatureIds,type:`u32`,access:`read_write`},{name:`sourceRingIds`,view:l.sourceRingIds,type:`u32`,access:`read_write`}],invocationCount:p,declarations:`${M}
const OUTPUT_CAPACITY: u32 = ${N}u;`,body:`if (flags[flagsOffset + index] == 0u) { return; }
  let outputRow = scan[scanOffset + index] - 1u;
  if (outputRow >= OUTPUT_CAPACITY) { return; }
  let piece = pieceOfVertex(index);
  let line = pieceSources[pieceSourcesOffset + piece];
  sourceFeatureIds[sourceFeatureIdsOffset + outputRow] = ${s.sourceIds&&!s.featureOffsets?`inputSourceIds[inputSourceIdsOffset + line]`:`line`};
  sourceRingIds[sourceRingIdsOffset + outputRow] = line;`}),o(e,{id:`${r}-write-edge-provenance`,operation:y,variant:`write-edge-provenance`,bindings:[{name:`flags`,view:k,type:`u32`,access:`read`},{name:`scan`,view:A,type:`u32`,access:`read`},{name:`pieceSourceEdges`,view:E,type:`u32`,access:`read`},{name:`sourceEdgeIds`,view:l.sourceEdgeIds,type:`u32`,access:`read_write`}],invocationCount:p,body:`if (flags[flagsOffset + index] == 0u) { return; }
  let outputRow = scan[scanOffset + index] - 1u;
  if (outputRow >= ${N}u) { return; }
  sourceEdgeIds[sourceEdgeIdsOffset + outputRow] = pieceSourceEdges[pieceSourceEdgesOffset + index] & ~${f}u;`}),o(e,{id:`${r}-write-parameters`,operation:y,variant:`write-parameters`,bindings:[{name:`flags`,view:k,type:`u32`,access:`read`},{name:`scan`,view:A,type:`u32`,access:`read`},{name:`piecePositions`,view:g,type:`f32`,access:`read`},{name:`inputPositions`,view:s.positions,type:`f32`,access:`read`},{name:`sourceEdgeIds`,view:l.sourceEdgeIds,type:`u32`,access:`read`},{name:`startParameters`,view:l.sourceStartParameters,type:`f32`,access:`read_write`},{name:`endParameters`,view:l.sourceEndParameters,type:`f32`,access:`read_write`}],invocationCount:p,declarations:`const OUTPUT_CAPACITY: u32 = ${N}u;
fn inputPoint(vertex: u32) -> vec2f {
  return vec2f(inputPositions[inputPositionsOffset + vertex * 2u], inputPositions[inputPositionsOffset + vertex * 2u + 1u]);
}
fn piecePoint(vertex: u32) -> vec2f {
  return vec2f(piecePositions[piecePositionsOffset + vertex * 2u], piecePositions[piecePositionsOffset + vertex * 2u + 1u]);
}
fn differenceExponent(delta: vec2f) -> u32 {
  return max(bitcast<u32>(delta.x) & 0x7fffffffu, bitcast<u32>(delta.y) & 0x7fffffffu) >> 23u;
}
fn scaleDifference(value: vec2f, power: i32) -> vec2f {
  return vec2f(ldexp(value.x, power), ldexp(value.y, power));
}
fn magnitudePower(magnitude: u32) -> i32 {
  let exponent = magnitude >> 23u;
  if (exponent != 0u) { return i32(exponent) - 127i; }
  return i32(firstLeadingBit(magnitude)) - 149i;
}
const ZERO_PRODUCT_POWER: i32 = -512i;
fn productPower(first: f32, second: f32) -> i32 {
  let firstMagnitude = bitcast<u32>(first) & 0x7fffffffu;
  let secondMagnitude = bitcast<u32>(second) & 0x7fffffffu;
  if (firstMagnitude == 0u || secondMagnitude == 0u) { return ZERO_PRODUCT_POWER; }
  return magnitudePower(firstMagnitude) + magnitudePower(secondMagnitude);
}
fn numeratorNeedsScaling(difference: vec2f, delta: vec2f) -> bool {
  let power = max(productPower(difference.x, delta.x), productPower(difference.y, delta.y));
  // A zero numerator is valid. Otherwise a dominant product whose exponent
  // lower bound is below -126 can round to a subnormal or flush to zero.
  return power != ZERO_PRODUCT_POWER && power < -126i;
}
fn dotMayLeaveNormalRange(first: vec2f, second: vec2f) -> bool {
  if (max(differenceExponent(first), differenceExponent(second)) == 255u) { return true; }
  let firstPower = productPower(first.x, second.x);
  let secondPower = productPower(first.y, second.y);
  let dominantPower = max(firstPower, secondPower);
  // Each product is below 2^(power+2). Reserve one more bit when two
  // nonzero products can add, and leave exact zeros on the original route.
  let upperPower = select(126i, 125i, min(firstPower, secondPower) != ZERO_PRODUCT_POWER);
  return dominantPower != ZERO_PRODUCT_POWER && (dominantPower < -126i || dominantPower > upperPower);
}
fn scaledProjection(difference: vec2f, delta: vec2f) -> f32 {
  if (all(difference == delta)) { return 1.0; }
  let power = 127i - i32(clamp(differenceExponent(delta), 1u, 253u));
  let direction = scaleDifference(delta, power);
  let offset = scaleDifference(difference, power);
  if (direction.y == 0.0) { return clamp(offset.x / direction.x, 0.0, 1.0); }
  if (direction.x == 0.0) { return clamp(offset.y / direction.y, 0.0, 1.0); }
  return clamp(dot(offset, direction) / dot(direction, direction), 0.0, 1.0);
}`,body:`if (flags[flagsOffset + index] == 0u) { return; }
  let outputRow = scan[scanOffset + index] - 1u;
  if (outputRow >= OUTPUT_CAPACITY) { return; }
  let a = piecePoint(index);
  let b = piecePoint(index + 1u);
  let bestEdge = sourceEdgeIds[sourceEdgeIdsOffset + outputRow];
  if (bestEdge != ${_}u) {
    let p = inputPoint(bestEdge);
    let q = inputPoint(bestEdge + 1u);
    var delta = q - p;
    var firstDifference = a - p;
    var secondDifference = b - p;
    // Keep the pre-stream dot products and division within their original
    // power-of-two bounds. Those bounds protect the denominator and guard
    // against overflow, but a small split can still underflow its numerator.
    let maximumDelta = max(abs(delta.x),abs(delta.y));
    if (maximumDelta >= 1.0842021724855044e-19 && maximumDelta <= 9223372036854775808.0 &&
        all(abs(firstDifference) <= vec2f(9223372036854775808.0)) &&
        all(abs(secondDifference) <= vec2f(9223372036854775808.0))) {
      let scaleFirst = numeratorNeedsScaling(firstDifference, delta);
      let scaleSecond = numeratorNeedsScaling(secondDifference, delta);
      let originalDenominator = dot(delta,delta);
      if (!scaleFirst && !scaleSecond) {
        let originalFirstNumerator = dot(firstDifference,delta);
        let originalSecondNumerator = dot(secondDifference,delta);
        startParameters[startParametersOffset + outputRow] = clamp(originalFirstNumerator / originalDenominator,0.0,1.0);
        endParameters[endParametersOffset + outputRow] = clamp(originalSecondNumerator / originalDenominator,0.0,1.0);
        return;
      }
      // A tiny split on one end does not change the arithmetic for the other.
      if (scaleFirst) {
        startParameters[startParametersOffset + outputRow] = scaledProjection(firstDifference, delta);
      } else {
        startParameters[startParametersOffset + outputRow] = clamp(dot(firstDifference,delta) / originalDenominator,0.0,1.0);
      }
      if (scaleSecond) {
        endParameters[endParametersOffset + outputRow] = scaledProjection(secondDifference, delta);
      } else {
        endParameters[endParametersOffset + outputRow] = clamp(dot(secondDifference,delta) / originalDenominator,0.0,1.0);
      }
      return;
    }
    // The pre-stream bounds can select their normalized fallback even when
    // the dot products fit. Keep that fallback's arithmetic in this overlap.
    if (!dotMayLeaveNormalRange(delta, delta) &&
        !dotMayLeaveNormalRange(firstDifference, delta) &&
        !dotMayLeaveNormalRange(secondDifference, delta)) {
      let scale = max(abs(delta.x), abs(delta.y));
      let direction = delta / scale;
      let denominator = dot(direction, direction);
      startParameters[startParametersOffset + outputRow] = clamp(dot(firstDifference / scale, direction) / denominator, 0.0, 1.0);
      endParameters[endParametersOffset + outputRow] = clamp(dot(secondDifference / scale, direction) / denominator, 0.0, 1.0);
      return;
    }
    // Opposite finite endpoints can have an unrepresentable difference.
    if (differenceExponent(delta) == 255u) {
      let scaledStart = scaleDifference(p, -2);
      delta = scaleDifference(q, -2) - scaledStart;
      firstDifference = scaleDifference(a, -2) - scaledStart;
      secondDifference = scaleDifference(b, -2) - scaledStart;
    }
    startParameters[startParametersOffset + outputRow] = scaledProjection(firstDifference, delta);
    endParameters[endParametersOffset + outputRow] = scaledProjection(secondDifference, delta);
  }`})),O.push(o(e,{id:`${r}-status`,operation:y,variant:`status`,bindings:[{name:`scan`,view:A,type:`u32`,access:`read`},{name:`candidateOverflow`,view:l.status.candidateOverflow,type:`u32`,access:`read_write`},{name:`splitIncomplete`,view:D,type:`u32`,access:`read`},{name:`count`,view:l.status.count,type:`u32`,access:`read_write`},{name:`requiredCount`,view:l.status.requiredCount,type:`u32`,access:`read_write`},{name:`overflow`,view:l.status.overflow,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const OUTPUT_CAPACITY: u32 = ${N}u;`,body:`let required = scan[scanOffset + ${p-1}u];
  candidateOverflow[candidateOverflowOffset] |= splitIncomplete[splitIncompleteOffset];
  requiredCount[requiredCountOffset] = required;
  count[countOffset] = min(required, OUTPUT_CAPACITY);
  overflow[overflowOffset] = select(0u, 1u, required > OUTPUT_CAPACITY);`})),s.featureOffsets&&O.push(t(e,{id:`${r}-feature-provenance`,geometry:s,partRows:l.sourceRingIds,featureIds:l.sourceFeatureIds,count:l.status.count})),O}};export{b as n,x as t};