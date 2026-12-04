import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,o as r}from"./dot-density-sampling-BYf1ZEDB.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-scan-DYqXBYCv.js";import{r as s,s as c,t as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as u,j as d,w as f,y as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as m,s as h}from"./spatial-context-DmS4L1rK.js";import{n as g,t as _}from"./philox-random-CF1QEW4n.js";import{d as v,u as y}from"./wgsl-common-BKrfDSni.js";import{i as b}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{a as x,i as S}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as C}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{n as w}from"./weights-construction-snapshot-BSTQgOz3.js";import{n as T}from"./define-run-CmSjKmXo.js";import{F as E}from"./pointer-overlay-BrluZLp7.js";import{Yp as D}from"./entry-preview-BpX85BBF.js";import{t as O}from"./geometry-BfcyBcN8.js";var k=`GPURandomPointsOnLine`,A=`0xffffffffu`,j=[`count`,`overflow`,`candidateOverflow`,`requiredCount`],M=Object.freeze({...h,measure:`distance`}),N=_.randomPointsOnLine.id,P=class{id;props;spatialContext;lineCount;constructor(t){let i=a(t,[`id`,`positions`,`lineOffsets`,`counts`,`parameters`,`spatialContext`,`output`]),o=i.id??`random-points-on-line`,s=a(i.output,[`positions`,`points`,`fractions`]),c=s.points!==null&&typeof s.points==`object`,l=c?a(s.points,[`ids`,`status`]):s.points,u=l?.status,h=u&&typeof u==`object`;if(h)for(let t of w(u))j.some(e=>e===t)||e(o,u[t]===void 0,`output.points.status.${String(t)} is unsupported; use count, overflow, candidateOverflow or requiredCount`);t={...i,output:Object.freeze({...s,points:c?Object.freeze({...l,status:h?a(u,j):u}):l})},this.id=o,this.spatialContext=m(o,t.spatialContext,M),this.props=Object.freeze({...t,spatialContext:t.spatialContext&&this.spatialContext});let{output:g}=t;if(d(t.positions,[`float32x2`],`${o} positions`),d(t.lineOffsets,[`uint32`],`${o} lineOffsets`),d(t.counts,[`uint32`],`${o} counts`),d(t.parameters,[`uint32`],`${o} parameters`),t.lineOffsets.length<2)throw Error(`${o} lineOffsets needs at least one line`);if(this.lineCount=t.lineOffsets.length-1,t.counts.length!==this.lineCount)throw Error(`${o} counts must have one row per line`);if(t.parameters.length<8)throw Error(`${o} parameters must contain 8 uint32 rows`);d(g.positions,[`float32x2`],`${o} output.positions`),p(o,g.points,`output.points`);let _=g.positions.length;if(e(o,r(this.lineCount,_)>_||!!g.points.status.candidateOverflow,`output.points.status.candidateOverflow is required when the per-line limit can hide loss below final capacity`),_<1||g.points.ids.length!==_)throw Error(`${o} output.positions and output.points.ids must share a positive capacity`);if(g.fractions&&(d(g.fractions,[`float32`],`${o} output.fractions`),g.fractions.length!==_))throw Error(`${o} output.fractions must have capacity rows`);n(o,Object.fromEntries(I(t).map((e,t)=>[`output ${t}`,e]))),S(o,{positions:g.positions,fractions:g.fractions}),S(o,{count:g.points.status.count,overflow:g.points.status.overflow,candidateOverflow:g.points.status.candidateOverflow,requiredCount:g.points.status.requiredCount}),f(o,I(t),F(t))}getCommandNodes(e){let{id:t,props:n,lineCount:a}=this,{output:d}=n;x(e,t,Object.fromEntries([...F(n).map((e,t)=>[`input ${t}`,e]),...I(n).map((e,t)=>[`output ${t}`,e])]));for(let[r,i]of[[`line prefix scratch`,Math.max(n.positions.length,1)*8],[`point slot scratch`,d.positions.length*8]])u(e.device,t,r,i,`reduce line rows or output capacity`);let f=d.positions.length,p=r(a,f),m=i(e,`${t}-arc-lengths`,`float32x2`,Math.max(n.positions.length,1)),h=i(e,`${t}-line-counts`,`uint32`,a),_=i(e,`${t}-line-offsets`,`uint32`,a),S=i(e,`${t}-clamped`,`uint32`,1),w=i(e,`${t}-total`,`uint32`,1),T=i(e,`${t}-point-slots`,`uint32`,f*2),E=`
${b(`readVertex`,`positions`)}
${y}
${C}

// This exponent is outside the range of a nonzero distance between float32 vertices.
const RAW_LINE_EXPONENT: i32 = -256;
// A frexp significand of 0.5 at exponent -125 is the smallest normal float32.
const MINIMUM_NORMAL_LINE_EXPONENT: i32 = -125;

fn rawLineDistance(value: f32) -> PlanarDistanceValue {
  return PlanarDistanceValue(value, RAW_LINE_EXPONENT);
}

fn normalizeLineDistance(value: PlanarDistanceValue) -> PlanarDistanceValue {
  if (value.exponent == RAW_LINE_EXPONENT) {
    return getPlanarDistanceValue(value.significand, 0);
  }
  return value;
}

fn segmentDistance(vertex: u32) -> PlanarDistanceValue {
  let start = readVertex(vertex);
  let end = readVertex(vertex + 1u);
  let delta = end - start;
  let exponent = (bitcast<u32>(max(abs(delta.x), abs(delta.y))) >> 23u) & 0xffu;
  // Fast path with headroom for the sum of two squares (largest component in [2^-62, 2^63)).
  if (exponent >= 65u && exponent < 190u && isFiniteBits(delta.x) && isFiniteBits(delta.y)) {
    return rawLineDistance(sqrt(delta.x * delta.x + delta.y * delta.y));
  }
  if (!isFiniteBits(start.x) || !isFiniteBits(start.y) || !isFiniteBits(end.x) || !isFiniteBits(end.y)) {
    return rawLineDistance(sqrt(delta.x * delta.x + delta.y * delta.y));
  }
  if (bitcast<u32>(start.x) == bitcast<u32>(end.x) &&
      bitcast<u32>(start.y) == bitcast<u32>(end.y)) {
    return rawLineDistance(0.0);
  }
  // Read the endpoints again in scaled form. The direct difference may have flushed to zero.
  let distance = getPlanarDistanceVectorLength(getPlanarDistanceVector(end, start));
  if (distance.exponent < MINIMUM_NORMAL_LINE_EXPONENT) {
    return distance;
  }
  return rawLineDistance(convertPlanarDistanceValue(distance));
}`;return[c(e,{id:`${t}-lengths`,operation:k,variant:`lengths`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`inputLineOffsets`,view:n.lineOffsets,type:`u32`,access:`read`},{name:`arcLengths`,view:m,type:`f32`,access:`read_write`}],invocationCount:a,declarations:`${E}
fn writeArcLength(vertex: u32, distance: PlanarDistanceValue) {
  let base = arcLengthsOffset + 2u * vertex;
  arcLengths[base] = distance.significand;
  arcLengths[base + 1u] = f32(distance.exponent);
}`,body:`let first = inputLineOffsets[inputLineOffsetsOffset + index];
  let last = inputLineOffsets[inputLineOffsetsOffset + index + 1u];
  if (last <= first) { return; }
  var total = rawLineDistance(0.0);
  for (var vertex = first; vertex + 1u < last; vertex = vertex + 1u) {
    writeArcLength(vertex, total);
    let distance = segmentDistance(vertex);
    if (!isFiniteBits(distance.significand)) {
      total = distance;
      break;
    }
    if (total.exponent == RAW_LINE_EXPONENT && distance.exponent == RAW_LINE_EXPONENT) {
      total.significand += distance.significand;
      if (!isFiniteBits(total.significand)) { break; }
    } else {
      total = addPlanarDistanceValues(normalizeLineDistance(total), normalizeLineDistance(distance));
    }
  }
  writeArcLength(last - 1u, total);`}),l(e,{id:`${t}-clear-clamped`,operation:k,view:S,type:`u32`,value:`0u`}),c(e,{id:`${t}-counts`,operation:k,variant:`counts`,bindings:[{name:`sourceCounts`,view:n.counts,type:`u32`,access:`read`},{name:`inputLineOffsets`,view:n.lineOffsets,type:`u32`,access:`read`},{name:`arcLengths`,view:m,type:`f32`,access:`read`},{name:`lineCounts`,view:h,type:`u32`,access:`read_write`},{name:`clampFlag`,view:S,type:`atomic<u32>`,access:`read_write`}],invocationCount:a,declarations:`const LINE_LIMIT: u32 = ${p}u;
${v}`,body:`let first = inputLineOffsets[inputLineOffsetsOffset + index];
  let last = inputLineOffsets[inputLineOffsetsOffset + index + 1u];
  var count = 0u;
  if (last > first) {
    let base = arcLengthsOffset + 2u * (last - 1u);
    let lineLength = arcLengths[base];
    let finiteLength = isFiniteFloat(lineLength) && arcLengths[base + 1u] <= 128.0;
    count = select(0u, sourceCounts[sourceCountsOffset + index], finiteLength && lineLength > 0.0);
  }
  if (count > LINE_LIMIT) {
    count = LINE_LIMIT;
    atomicStore(&clampFlag[clampFlagOffset], 1u);
  }
  lineCounts[lineCountsOffset + index] = count;`}),...new o({id:`${t}-line-scan`,input:h,output:_,mode:`exclusive`}).getCommandNodes(e),c(e,{id:`${t}-total`,operation:k,variant:`total`,bindings:[{name:`lineCounts`,view:h,type:`u32`,access:`read`},{name:`lineOffsets`,view:_,type:`u32`,access:`read`},{name:`totalOut`,view:w,type:`u32`,access:`read_write`}],invocationCount:1,body:`let last = ${a-1}u;
  totalOut[totalOutOffset] = lineOffsets[lineOffsetsOffset + last] + lineCounts[lineCountsOffset + last];`}),c(e,{id:`${t}-locate`,operation:k,variant:`locate`,bindings:[{name:`lineCounts`,view:h,type:`u32`,access:`read`},{name:`lineOffsets`,view:_,type:`u32`,access:`read`},{name:`total`,view:w,type:`u32`,access:`read`},{name:`pointSlots`,view:T,type:`u32`,access:`read_write`},{name:`lineIds`,view:d.points.ids,type:`u32`,access:`read_write`}],invocationCount:f,declarations:`const LINE_COUNT: u32 = ${a}u;`,body:`let count = min(total[totalOffset], ${f}u);
  if (index >= count) {
    pointSlots[pointSlotsOffset + 2u * index] = ${A};
    pointSlots[pointSlotsOffset + 2u * index + 1u] = 0u;
    lineIds[lineIdsOffset + index] = ${A};
    return;
  }
  var low = 0u;
  var high = LINE_COUNT - 1u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (lineOffsets[lineOffsetsOffset + middle] + lineCounts[lineCountsOffset + middle] > index) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  pointSlots[pointSlotsOffset + 2u * index] = low;
  pointSlots[pointSlotsOffset + 2u * index + 1u] = index - lineOffsets[lineOffsetsOffset + low];
  lineIds[lineIdsOffset + index] = low;`}),c(e,{id:`${t}-sample`,operation:k,variant:d.fractions?`sample-fractions`:`sample`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`inputLineOffsets`,view:n.lineOffsets,type:`u32`,access:`read`},{name:`arcLengths`,view:m,type:`f32`,access:`read`},{name:`pointSlots`,view:T,type:`u32`,access:`read`},{name:`parameters`,view:n.parameters,type:`u32`,access:`read`},{name:`pointsOut`,view:d.positions,type:`f32`,access:`read_write`},...d.fractions?[{name:`fractionsOut`,view:d.fractions,type:`f32`,access:`read_write`}]:[]],invocationCount:f,declarations:`${g}${E}

fn readArcLength(vertex: u32) -> PlanarDistanceValue {
  let base = arcLengthsOffset + 2u * vertex;
  return PlanarDistanceValue(arcLengths[base], i32(arcLengths[base + 1u]));
}

fn getRemainingArcLength(arcTarget: PlanarDistanceValue, prefix: PlanarDistanceValue) -> PlanarDistanceValue {
  return addPlanarDistanceValues(arcTarget, negatePlanarDistanceValue(normalizeLineDistance(prefix)));
}

fn arcLengthExceeds(prefix: PlanarDistanceValue, arcTarget: PlanarDistanceValue) -> bool {
  if (arcTarget.exponent == RAW_LINE_EXPONENT) { return prefix.significand > arcTarget.significand; }
  return getRemainingArcLength(arcTarget, prefix).significand < 0.0;
}

fn interpolateLineCoordinate(start: f32, end: f32, fraction: PlanarDistanceValue) -> f32 {
  let offset = multiplyPlanarDistanceValues(getPlanarDistanceDifference(end, start), fraction);
  return convertPlanarDistanceValue(addPlanarDistanceValues(getPlanarDistanceValue(start, 0), offset));
}`,body:`var nanBits = 0x7fc00000u;
  var point = vec2<f32>(bitcast<f32>(nanBits));
  var fraction = bitcast<f32>(nanBits);
  let line = pointSlots[pointSlotsOffset + 2u * index];
  if (line != ${A}) {
    let rank = pointSlots[pointSlotsOffset + 2u * index + 1u];
    let random = philox4x32(vec4<u32>(line, rank, 0u, 0u), vec2<u32>(parameters[parametersOffset], ${N}u));
    fraction = philoxUnitFloat(random.x);
    let first = inputLineOffsets[inputLineOffsetsOffset + line];
    let last = inputLineOffsets[inputLineOffsetsOffset + line + 1u];
    let lineLength = readArcLength(last - 1u);
    var arcTarget = rawLineDistance(0.0);
    if (lineLength.exponent == RAW_LINE_EXPONENT) {
      arcTarget = rawLineDistance(fraction * lineLength.significand);
    } else {
      arcTarget = multiplyPlanarDistanceValues(getPlanarDistanceValue(fraction, 0), lineLength);
    }
    // First segment whose cumulative end exceeds the target (arc lengths are non-decreasing); zero
    // length segments never qualify. No such segment means rounding put the target at or past the
    // summed length, so the point clamps to the final vertex.
    var low = first;
    var high = last - 1u;
    while (low < high) {
      let middle = (low + high) / 2u;
      if (arcLengthExceeds(readArcLength(middle + 1u), arcTarget)) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    if (low + 1u < last && arcLengthExceeds(readArcLength(low + 1u), arcTarget)) {
      let travelled = readArcLength(low);
      let distance = segmentDistance(low);
      if (arcTarget.exponent == RAW_LINE_EXPONENT) {
        let segmentFraction = (arcTarget.significand - travelled.significand) / distance.significand;
        point = mix(readVertex(low), readVertex(low + 1u), segmentFraction);
      } else {
        let remaining = getRemainingArcLength(arcTarget, travelled);
        let segment = normalizeLineDistance(distance);
        let segmentFraction = getPlanarDistanceValue(remaining.significand / segment.significand,
          remaining.exponent - segment.exponent);
        let start = readVertex(low);
        let end = readVertex(low + 1u);
        point = vec2f(interpolateLineCoordinate(start.x, end.x, segmentFraction),
          interpolateLineCoordinate(start.y, end.y, segmentFraction));
      }
    } else {
      point = readVertex(last - 1u);
    }
  }
  pointsOut[pointsOutOffset + 2u * index] = point.x;
  pointsOut[pointsOutOffset + 2u * index + 1u] = point.y;
  ${d.fractions?`fractionsOut[fractionsOutOffset + index] = fraction;`:``}`}),s(e,{id:`${t}-publish`,operation:k,requiredCount:w,output:d.points,candidateOverflowSources:d.points.status.candidateOverflow?[S]:[]})]}};function F(e){return[e.positions,e.lineOffsets,e.counts,e.parameters]}function I(e){let{output:t}=e;return[t.positions,t.points.ids,t.points.status.count,t.points.status.overflow,t.points.status.candidateOverflow,t.points.status.requiredCount,t.fractions]}var L=2400,R=12,z=3,B=T({parameters:D,caption:`Points uniform by length along each line (the hovered line asks for three times as many); color is the fraction along the line.`,createInputs:({random:e,world:t})=>({...O(e,t,R,14),focus:{row:Math.floor(R/2)}}),build(e,n,r){let{focus:i}=n,a=n.offsets.length-1,o=e.allocate(`counts`,`uint32`,a),s=e.allocate(`parameters`,`uint32`,8),c=e.allocate(`samples`,`float32x2`,L),l=e.allocate(`fractions`,`float32`,L),u=e.allocate(`ids`,`uint32`,L),d=e.allocate(`count`,`uint32`,1),f=e.allocate(`overflow`,`uint32`,1);return e.graph.add(new P({positions:e.upload(`positions`,`float32x2`,n.vertices).view,lineOffsets:e.upload(`line-offsets`,`uint32`,n.offsets).view,counts:o.view,parameters:s.view,output:{positions:c.view,fractions:l.view,points:{ids:u.view,status:{count:d.view,overflow:f.view}}}})),{outputs:{samples:c,fractions:l,segments:e.upload(`segments`,`float32x4`,n.segments)},update:e=>{o.write(new Uint32Array(a).map((t,n)=>n===i.row?e.pointsPerLine*z:e.pointsPerLine)),s.write(t({seed:e.seed}))}}},interaction:{kind:`probe`,hint:`hover a line`,rest:({inputs:e,toUnit:t})=>{let n=e.offsets[e.focus.row],r=n+(e.offsets[e.focus.row+1]-n>>1);return t([e.vertices[r*2],e.vertices[r*2+1]])},resolve(e,{inputs:t,values:n}){let r=-1,i=1/0;for(let n=0;n<t.offsets.length-1;n++){let a=t.offsets[n],o=E(t.vertices,e.x,e.y,a,t.offsets[n+1]-a);o&&o.distance<i&&(i=o.distance,r=n)}let a=r!==t.focus.row;if(t.focus.row=r,r<0)return{rerun:a};let o=t.offsets[r];return{rerun:a,glyphs:[{shape:`polyline`,points:t.vertices.subarray(o*2,t.offsets[r+1]*2)}],readout:`line ${r} · counts ${n.pointsPerLine*z} · others ${n.pointsPerLine}`}}},draw:({inputs:e,outputs:t})=>[{layer:`lines`,context:!0,segments:t.segments,count:e.segmentCount},{layer:`dots`,positions:t.samples,values:t.fractions,range:[0,1],radius:4}]});export{B as default};