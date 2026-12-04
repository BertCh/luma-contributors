import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{a as r,b as i,h as a,n as o,y as s}from"./spatial-context-DmS4L1rK.js";import{D as c,O as l,_ as u,f as d,j as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as m}from"./sorted-segment-sums-CXGMYNg_.js";import{s as h,t as g,u as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as v,t as y}from"./ports-ZYNG_8nR.js";import{m as b}from"./wgsl-common-BKrfDSni.js";import{t as x}from"./exact-geometry-wgsl-CRlROAfp.js";import{n as S}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as C}from"./geodesic-wgsl-BfTTZBab.js";import{t as w}from"./line-segmentize-kernels-D9Xa50ky.js";import{t as T}from"./gpu-spatial-join-candidates-ByWd2-e6.js";import{n as E}from"./spatial-join-geometry-C5G58gRF.js";import{n as D,r as O}from"./lon-lat-ring-wgsl-Dipgc8Pt.js";import{n as k}from"./define-run-CmSjKmXo.js";import{u as A}from"./inputs-whB07slW.js";import{um as j}from"./entry-preview-BpX85BBF.js";import{c as M,o as N,s as P}from"./geometry-BfcyBcN8.js";var F=`GPULineLengthPerPolygon`,I=Object.freeze({...r,edgeModels:o,measure:`distance`});function L(e){return d(e,16)}function R(e){return d(e,8)}function z(t){let r=n(t,[`id`,`positions`,`lineOffsets`,`featureOffsets`,`lineWeights`,`polygons`,`spatialContext`,`polygonsSpatialContext`,`pairCapacity`,`maximumCrossingCount`,`output`]),i=r.id??`line-length-per-polygon`,a=n(r.output,[`clippedLengths`,`weightedLengths`,`segmentCounts`,`status`]);return e(i,!!a.clippedLengths,`output.clippedLengths is required`),{id:i,props:Object.freeze({...r,polygons:n(r.polygons,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`]),output:Object.freeze({...a,status:n(a.status,[`overflow`,`candidateOverflow`,`antimeridianUncertainCount`,`poleUncertainCount`])})})}}var B=class{id;props;polygonCount;spatialContext;coordinateSystem;radius;pairCapacity;maximumCrossingCount;constructor(e){let{id:t,props:n}=z(e);this.id=t,this.props=n,this.spatialContext=i(t,n.spatialContext,I),s(t,`polygons`,n.polygonsSpatialContext,this.spatialContext,I.edgeModels);let r=this.spatialContext.coordinateSpace===`longitude-latitude`;if(this.coordinateSystem=r?`spherical`:`planar`,this.radius=a(this.spatialContext)??1,this.pairCapacity=n.pairCapacity??Math.max(1024,8*n.positions.length),this.maximumCrossingCount=n.maximumCrossingCount??64,u(t,`pairCapacity`,this.pairCapacity),u(t,`maximumCrossingCount`,this.maximumCrossingCount,1,1024),f(n.positions,[`float32x2`],`${t} positions`),n.positions.length<2&&!n.featureOffsets)throw Error(`${t} needs at least two positions`);if(f(n.lineOffsets,[`uint32`],`${t} lineOffsets`),n.lineOffsets.length<(n.featureOffsets?1:2))throw Error(`${t} lineOffsets needs two rows`);if(n.lineWeights&&(f(n.lineWeights,[`float32`],`${t} lineWeights`),n.lineWeights.length!==(n.featureOffsets?.length??n.lineOffsets.length)-1))throw Error(`${t} lineWeights must hold one row per ${n.featureOffsets?`multipart feature`:`line`}`);if(n.featureOffsets&&v(t,{kind:`lines`,positions:n.positions,lineOffsets:n.lineOffsets,featureOffsets:n.featureOffsets}),n.polygons.kind!==`polygons`)throw Error(`${t} polygons must have kind 'polygons'`);for(let[e,r]of[[`featureOffsets`,n.polygons.featureOffsets],[`polygonOffsets`,n.polygons.polygonOffsets],[`ringOffsets`,n.polygons.ringOffsets]])f(r,[`uint32`],`${t} polygons.${e}`);if(f(n.polygons.positions,[`float32x2`],`${t} polygons.positions`),this.polygonCount=n.polygons.featureOffsets.length-1,this.polygonCount<1)throw Error(`${t} polygons must contain at least one feature`);let{clippedLengths:o,weightedLengths:c,segmentCounts:l,status:d}=n.output,{overflow:m}=d;if(f(o,[`float32`],`${t} output.clippedLengths`),o.length!==this.polygonCount)throw Error(`${t} output.clippedLengths must hold ${this.polygonCount} rows`);if(c){if(!n.lineWeights)throw Error(`${t} output.weightedLengths requires lineWeights`);if(f(c,[`float32`],`${t} output.weightedLengths`),c.length!==this.polygonCount)throw Error(`${t} output.weightedLengths must hold ${this.polygonCount} rows`)}if(l&&(f(l,[`uint32`],`${t} output.segmentCounts`),l.length!==this.polygonCount))throw Error(`${t} output.segmentCounts must hold ${this.polygonCount} rows`);if(f(m,[`uint32`],`${t} output.status.overflow`),m.length<1)throw Error(`${t} output.status.overflow must contain one uint32 row`);for(let e of[`antimeridianUncertainCount`,`poleUncertainCount`,`candidateOverflow`]){let n=d[e];if(n&&(f(n,[`uint32`],`${t} output.status.${e}`),n.length<1))throw Error(`${t} output.status.${e} must contain one uint32 row`)}p(t,[o,c,l,m,d.candidateOverflow,d.antimeridianUncertainCount,d.poleUncertainCount],[n.positions,n.lineOffsets,n.featureOffsets,n.lineWeights,n.polygons.positions,n.polygons.featureOffsets,n.polygons.polygonOffsets,n.polygons.ringOffsets])}getCommandNodes(e){let{props:n,id:r,polygonCount:i,maximumCrossingCount:a}=this,{polygons:o,output:s}=n;c(r,e,[n.positions,n.lineOffsets,n.featureOffsets,n.lineWeights,o.positions,o.featureOffsets,o.polygonOffsets,o.ringOffsets,s.clippedLengths,s.weightedLengths,s.segmentCounts,s.status.overflow,s.status.candidateOverflow,s.status.antimeridianUncertainCount,s.status.poleUncertainCount]),l(r,`positions rows`,n.positions.length,L(e.device));let d=R(e.device),f=n.pairCapacity??Math.min(this.pairCapacity,d);u(r,`pairCapacity`,f,1,d);let p=this.coordinateSystem===`spherical`,v=n.positions.length,k=n.lineOffsets.length-1,A=[];if(n.featureOffsets&&(v<2||k===0)){for(let t of[s.clippedLengths,s.weightedLengths,s.segmentCounts,s.status.overflow,s.status.candidateOverflow,...this.spatialContext.coordinateSpace===`longitude-latitude`?[s.status.antimeridianUncertainCount,s.status.poleUncertainCount]:[]])t&&A.push(g(e,{id:`${r}-empty-${A.length}`,operation:F,view:t,type:t.format===`float32`?`f32`:`u32`,value:t.format===`float32`?`0.0`:`0u`}));return A}let j=n.featureOffsets?t(e,`${r}-line-owners`,`uint32`,k):void 0;if(j&&A.push(y(e,`${r}-line-owners`,{kind:`lines`,positions:n.positions,lineOffsets:n.lineOffsets,featureOffsets:n.featureOffsets},j)),this.spatialContext.coordinateSpace===`longitude-latitude`&&O(s.status)){let t=s.status;for(let n of[`antimeridianUncertainCount`,`poleUncertainCount`]){let i=t[n];i&&A.push(g(e,{id:`${r}-clear-${n}`,operation:F,view:i,type:`u32`,value:`0u`,componentCount:1}))}A.push(D(e,{id:`${r}-lon-lat-polygon-check-0`,operation:F,positions:o.positions,ringOffsets:o.ringOffsets,status:t}))}let M=t(e,`${r}-segment-positions`,`float32x2`,2*v),N=t(e,`${r}-segment-offsets`,`uint32`,v+1),P=t(e,`${r}-segment-weights`,`float32`,v);A.push(h(e,{id:`${r}-build-segments`,operation:F,variant:`build-segments`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:n.lineOffsets,type:`u32`,access:`read`},...j?[{name:`lineOwners`,view:j,type:`u32`,access:`read`}]:[],{name:`lineWeights`,view:n.lineWeights??s.clippedLengths,type:`f32`,access:`read`},{name:`segmentPositions`,view:M,type:`f32`,access:`read_write`},{name:`segmentOffsets`,view:N,type:`u32`,access:`read_write`},{name:`segmentWeights`,view:P,type:`f32`,access:`read_write`}],invocationCount:v+1,declarations:`const LINE_COUNT: u32 = ${k}u;
const ROW_COUNT: u32 = ${v}u;
const HAS_WEIGHTS: bool = ${n.lineWeights?`true`:`false`};
${w}
fn isFinite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }`,body:`segmentOffsets[segmentOffsetsOffset + index] = 2u * index;
  if (index < ROW_COUNT) {
    let line = findLine(index);
    var valid = line != NO_LINE;
    var weight = 1.0;
    if (valid) {
      valid = index + 1u < min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT);
      ${j?`let owner = lineOwners[lineOwnersOffset + line];
      valid = valid && owner < ${n.featureOffsets.length-1}u;
      if (HAS_WEIGHTS && valid) { weight = lineWeights[lineWeightsOffset + owner]; }`:`if (HAS_WEIGHTS) { weight = lineWeights[lineWeightsOffset + line]; }`}
    }
    var nanBits = 0x7fc00000u;
    let nan = bitcast<f32>(nanBits);
    var a = vec2f(nan);
    var b = vec2f(nan);
    if (valid) {
      a = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
      b = vec2f(positions[positionsOffset + 2u * index + 2u], positions[positionsOffset + 2u * index + 3u]);
      if (!isFinite(a.x) || !isFinite(a.y) || !isFinite(b.x) || !isFinite(b.y)) { a = vec2f(nan); b = vec2f(nan); valid = false; }
    }
    segmentPositions[segmentPositionsOffset + 4u * index] = a.x;
    segmentPositions[segmentPositionsOffset + 4u * index + 1u] = a.y;
    segmentPositions[segmentPositionsOffset + 4u * index + 2u] = b.x;
    segmentPositions[segmentPositionsOffset + 4u * index + 3u] = b.y;
    segmentWeights[segmentWeightsOffset + index] = select(0.0, weight, valid);
  }`}));let I={leftRows:t(e,`${r}-pair-left`,`uint32`,f),rightRows:t(e,`${r}-pair-right`,`uint32`,f),status:{count:t(e,`${r}-pair-count`,`uint32`,1),overflow:t(e,`${r}-pair-overflow`,`uint32`,1)}};A.push(...new T({id:`${r}-candidates`,left:{kind:`lines`,positions:M,lineOffsets:N},right:o,output:I}).getCommandNodes(e));let z=t(e,`${r}-feature-rings`,`uint32x2`,i);A.push(E(e,`${r}-polygon-rings`,{featureCount:i,geometry:o,featureRings:z}));let B=t(e,`${r}-crossing-overflow`,`uint32`,1),V=t(e,`${r}-inside-lengths`,`float32`,f);A.push(g(e,{id:`${r}-fill-crossing-overflow`,operation:F,view:B,type:`u32`,value:`0u`}),h(e,{id:`${r}-clip`,operation:F,variant:p?`clip-spherical`:`clip-planar`,bindings:[{name:`leftRows`,view:I.leftRows,type:`u32`,access:`read`},{name:`rightRows`,view:I.rightRows,type:`u32`,access:`read`},{name:`segmentPositions`,view:M,type:`f32`,access:`read`},{name:`featureRings`,view:z,type:`u32`,access:`read`},{name:`ringOffsets`,view:o.ringOffsets,type:`u32`,access:`read`},{name:`polygonPositions`,view:o.positions,type:`f32`,access:`read`},{name:`insideLengths`,view:V,type:`f32`,access:`read_write`},{name:`crossingOverflow`,view:B,type:`atomic<u32>`,access:`read_write`}],invocationCount:f,declarations:`const NO_FEATURE: u32 = 0xffffffffu;
const VERTEX_COUNT: u32 = ${o.positions.length}u;
const MAXIMUM_CROSSINGS: u32 = ${a}u;
const RADIUS: f32 = ${_(this.radius)};
const EDGE_TOLERANCE: f32 = 1.0e-6;
${p?C:``}
${b}
${S}
${x}

fn getVertex(row: u32) -> vec2f {
  return vec2f(polygonPositions[polygonPositionsOffset + 2u * row], polygonPositions[polygonPositionsOffset + 2u * row + 1u]);
}

var<private> segmentOrigin: vec2f;

fn cross2(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
`,body:`var inside = 0.0;
  let segment = leftRows[leftRowsOffset + index];
  let feature = rightRows[rightRowsOffset + index];
  if (segment != NO_FEATURE && feature != NO_FEATURE) {
    var a = vec2f(segmentPositions[segmentPositionsOffset + 4u * segment], segmentPositions[segmentPositionsOffset + 4u * segment + 1u]);
    var b = vec2f(segmentPositions[segmentPositionsOffset + 4u * segment + 2u], segmentPositions[segmentPositionsOffset + 4u * segment + 3u]);
    let ringStart = featureRings[featureRingsOffset + 2u * feature];
    let ringEnd = featureRings[featureRingsOffset + 2u * feature + 1u];
    // Anchor coordinates in the polygon, preserving a narrow cut even with two distant endpoints.
    segmentOrigin = a;
    if (ringStart < ringEnd) { segmentOrigin = getVertex(ringOffsets[ringOffsetsOffset + ringStart]); }
    let delta = b - a;
    let relativeA = a - segmentOrigin;
    let relativeB = b - segmentOrigin;
    let horizontal = abs(delta.x) >= abs(delta.y);
    let firstCoordinate = select(relativeA.y, relativeA.x, horizontal);
    let lastCoordinate = select(relativeB.y, relativeB.x, horizontal);
    let slope = select(delta.x / delta.y, delta.y / delta.x, horizontal);
    let intercept = select(relativeA.x - relativeA.y * slope, relativeA.y - relativeA.x * slope, horizontal);
    if (!isNanBits(a.x) && !isNanBits(a.y) && !isNanBits(b.x) && !isNanBits(b.y) && (delta.x != 0.0 || delta.y != 0.0)) {
      var crossings = array<f32, ${a}>();
      var crossingCount = 0u;
      var truncated = false;
      var start = min(firstCoordinate, lastCoordinate);
      // Visit zero collects breakpoints; later visits classify their intervals. Both phases
      // batch their orientation operands at the same call site, so the exact fallback is
      // inlined once. The first visit grows crossingCount before the remaining visits run.
      for (var visit = 0u; visit <= crossingCount + 1u; visit++) {
        let collecting = visit == 0u;
        let piece = select(visit - 1u, 0u, collecting);
        let end = select(max(firstCoordinate, lastCoordinate), crossings[min(piece, MAXIMUM_CROSSINGS - 1u)], piece < crossingCount);
        if (!collecting && end <= start) { continue; }
        // Preserve local midpoint reconstruction: adding the world origin can round a
        // genuine interior midpoint onto a hole edge.
        let middle = 0.5 * start + 0.5 * end;
        let localMiddle = select(vec2f(intercept + middle * slope, middle), vec2f(middle, intercept + middle * slope), horizontal);
        var winding = 0;
        var boundary = false;
        for (var ring = ringStart; ring < ringEnd; ring++) {
          let first = ringOffsets[ringOffsetsOffset + ring];
          let last = min(ringOffsets[ringOffsetsOffset + ring + 1u], VERTEX_COUNT);
          if (last < first + 3u) { continue; }
          var previous = getVertex(last - 1u);
          for (var row = first; row < last; row++) {
            let current = getVertex(row);
            let localPrevious = previous - segmentOrigin;
            let localCurrent = current - segmentOrigin;
            var orientationStarts = array<vec2f, 4>(localPrevious, localPrevious, localPrevious, localPrevious);
            var orientationEnds = array<vec2f, 4>(localCurrent, localCurrent, localCurrent, localCurrent);
            var orientationPoints = array<vec2f, 4>(localMiddle, localMiddle, localMiddle, localMiddle);
            if (collecting) {
              orientationStarts = array<vec2f, 4>(a, a, a, a);
              orientationEnds = array<vec2f, 4>(b, b, b, b);
              orientationPoints = array<vec2f, 4>(previous, current, previous, current);
            }
            var orientationSigns = vec4i(0);
            for (var orientationIndex = 0u; orientationIndex < select(1u, 2u, collecting); orientationIndex++) {
              var orientationSign = orientSign(orientationStarts[orientationIndex], orientationEnds[orientationIndex], orientationPoints[orientationIndex]);
              // Membership retains exactOrientSigns' uncertain-sign fallback. Endpoint snaps
              // retain the former raw orientSign rule: an uncertified sign never snaps.
              if (!collecting && orientationSign == 2) {
                let direction = orientationEnds[orientationIndex] - orientationStarts[orientationIndex];
                let offset = orientationPoints[orientationIndex] - orientationStarts[orientationIndex];
                orientationSign = i32(sign(cross2(direction, offset)));
              }
              orientationSigns[orientationIndex] = orientationSign;
            }
            if (collecting) {
              let edge = current - previous;
              let denominator = cross2(delta, edge);
              if (denominator != 0.0) {
                let offset = previous - a;
                let edgeFraction = cross2(offset, delta) / denominator;
                var crossing = previous - segmentOrigin + edgeFraction * edge;
                if (orientationSigns.x == 0) { crossing = previous - segmentOrigin; }
                else if (orientationSigns.y == 0) { crossing = current - segmentOrigin; }
                let crossingCoordinate = select(crossing.y, crossing.x, horizontal);
                // Extra breakpoints are harmless: each interval is tested by its midpoint.
                if (crossingCoordinate > min(firstCoordinate, lastCoordinate) && crossingCoordinate < max(firstCoordinate, lastCoordinate) && edgeFraction >= -EDGE_TOLERANCE && edgeFraction <= 1.0 + EDGE_TOLERANCE) {
                  if (crossingCount < MAXIMUM_CROSSINGS) {
                    var slot = crossingCount;
                    crossingCount++;
                    loop {
                      if (slot == 0u || crossings[slot - 1u] <= crossingCoordinate) { break; }
                      crossings[slot] = crossings[slot - 1u];
                      slot--;
                    }
                    crossings[slot] = crossingCoordinate;
                  } else { truncated = true; }
                }
              }
            } else if (isFiniteBits(localPrevious.x) && isFiniteBits(localPrevious.y) && isFiniteBits(localCurrent.x) && isFiniteBits(localCurrent.y)) {
              let inBox = all(localMiddle >= min(localPrevious, localCurrent)) && all(localMiddle <= max(localPrevious, localCurrent));
              boundary = boundary || (inBox && orientationSigns.x == 0);
              if ((localPrevious.y >= localMiddle.y) != (localCurrent.y >= localMiddle.y)) {
                let side = sosPointSide(orientationSigns.x, localPrevious, localCurrent);
                if (localCurrent.y > localPrevious.y && side > 0) { winding++; }
                if (localCurrent.y <= localPrevious.y && side < 0) { winding--; }
              }
            }
            previous = current;
          }
        }
        if (!collecting) {
          if (boundary || (winding & 1) != 0) {
            ${p?`let first = segmentOrigin + select(vec2f(intercept + start * slope, start), vec2f(start, intercept + start * slope), horizontal);
            let last = segmentOrigin + select(vec2f(intercept + end * slope, end), vec2f(end, intercept + end * slope), horizontal);
            inside += geodesicCentralAngle(first, last) * RADIUS;`:`inside += (end - start) * length(vec2f(1.0, slope));`}
          }
          start = end;
        }
      }
      if (truncated) { atomicStore(&crossingOverflow[crossingOverflowOffset], 1u); }
    }
  }
  insideLengths[insideLengthsOffset + index] = inside;`}));let H=s.segmentCounts,U=t(e,`${r}-keys`,`uint32`,f),W=t(e,`${r}-weighted`,`float32`,f);return H&&A.push(g(e,{id:`${r}-fill-counts`,operation:F,view:H,type:`u32`,value:`0u`})),A.push(h(e,{id:`${r}-finish-pairs`,operation:F,variant:`finish-pairs`,bindings:[{name:`leftRows`,view:I.leftRows,type:`u32`,access:`read`},{name:`rightRows`,view:I.rightRows,type:`u32`,access:`read`},{name:`insideLengths`,view:V,type:`f32`,access:`read`},{name:`segmentWeights`,view:P,type:`f32`,access:`read`},{name:`keys`,view:U,type:`u32`,access:`read_write`},{name:`weighted`,view:W,type:`f32`,access:`read_write`},...H?[{name:`counts`,view:H,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:f,declarations:`const NO_FEATURE: u32 = 0xffffffffu;
const POLYGON_COUNT: u32 = ${i}u;`,body:`let segment = leftRows[leftRowsOffset + index];
  let feature = rightRows[rightRowsOffset + index];
  let inside = insideLengths[insideLengthsOffset + index];
  var key = POLYGON_COUNT;
  var contribution = 0.0;
  if (segment != NO_FEATURE && feature < POLYGON_COUNT && inside > 0.0) {
    key = feature;
    contribution = inside * segmentWeights[segmentWeightsOffset + segment];
    ${H?`atomicAdd(&counts[countsOffset + feature], 1u);`:``}
  }
  keys[keysOffset + index] = key;
  weighted[weightedOffset + index] = contribution;`}),...m(e,{id:`${r}-sum`,operation:F,segmentCount:i,segmentKeys:U,sumContributions:V,sums:s.clippedLengths,reductions:s.weightedLengths?[{name:`weighted`,contributions:W,output:s.weightedLengths}]:[]}),h(e,{id:`${r}-publish`,operation:F,variant:`publish`,bindings:[{name:`pairOverflow`,view:I.status.overflow,type:`u32`,access:`read`},{name:`crossingOverflow`,view:B,type:`u32`,access:`read`},{name:`overflow`,view:s.status.overflow,type:`u32`,access:`read_write`},...s.status.candidateOverflow?[{name:`candidateOverflow`,view:s.status.candidateOverflow,type:`u32`,access:`read_write`}]:[]],invocationCount:1,body:`overflow[overflowOffset] = select(0u, 1u, pairOverflow[pairOverflowOffset] != 0u || crossingOverflow[crossingOverflowOffset] != 0u);${s.status.candidateOverflow?`
  candidateOverflow[candidateOverflowOffset] = select(0u, 1u, pairOverflow[pairOverflowOffset] != 0u);`:``}`})),A}},V=[[43,35,2033],[3,35,1279],[39,35,1247],[80,35,1245],[20,35,1176],[78,35,1063],[83,35,1042],[16,35,954],[58,35,905],[109,35,801],[9,35,795],[126,35,791],[91,35,739],[116,35,663],[73,35,662],[63,35,658],[90,35,631],[31,35,619],[139,35,614],[65,35,594],[45,35,538],[92,35,529],[57,35,516],[123,35,509],[119,35,492],[75,35,446],[87,35,439],[108,35,429],[47,35,426],[98,35,420],[121,35,413],[96,35,410],[93,35,402],[71,35,399],[46,35,399],[29,35,391],[133,35,390],[106,35,388],[143,35,361],[83,94,353],[48,35,330],[76,35,315],[104,35,301],[25,35,275],[43,57,272],[51,35,269],[30,35,267],[78,57,266],[21,35,256],[54,35,250],[43,58,245],[56,35,238],[62,35,227],[61,35,223],[43,20,212],[18,35,210],[19,35,203],[20,57,198],[14,35,197],[80,57,196],[39,57,191],[3,16,189],[23,35,183],[49,35,183],[52,35,181],[11,35,179],[10,35,175],[24,35,175],[3,57,173],[1,35,169],[16,20,168],[43,16,164],[28,35,164],[20,16,157],[3,20,155],[2,35,147],[3,0,134],[33,35,134],[39,16,132],[3,9,130],[35,20,128],[8,35,122],[37,35,121],[9,16,118],[13,35,115],[35,16,112],[12,35,112],[31,16,108],[3,29,107],[17,35,105],[0,35,105],[20,9,86],[15,35,85],[5,35,83],[9,20,80],[20,0,62],[9,0,57],[16,9,55],[16,0,51],[11,0,44],[21,9,41],[8,0,39],[16,3,37],[2,0,32],[19,9,31],[21,20,31],[18,9,30],[9,3,29],[23,9,26],[1,16,25],[18,16,24],[19,20,24],[13,0,24],[21,0,23],[19,16,23],[23,16,23],[10,9,23],[12,9,21],[21,16,21],[23,20,20],[11,16,20],[17,16,19],[0,16,19],[11,5,19],[14,0,19],[24,16,19],[1,0,18],[7,0,18],[14,5,16],[6,0,16],[11,9,16],[12,0,16],[3,5,15],[10,0,15],[2,5,14],[15,0,14],[8,3,13],[2,9,13],[8,5,12],[4,0,12],[0,9,11],[10,3,11],[11,3,10],[1,9,10],[13,5,9],[11,8,9],[3,6,9],[8,9,9],[10,5,8],[13,9,8],[14,9,8],[3,10,8],[11,2,7],[2,8,7]],H=7,U=35,W=k({parameters:j,caption:`Length of straight home-to-work flow lines inside each Chicago tract.`,createInputs:({world:e})=>({world:e,destination:{x:0,y:0,isMoved:!1},defaultTracts:A(()=>.5,e,H)}),build(e,{world:t,destination:n},r){let i=A(()=>.5,t,r.tractRows),a=V.filter(([e,t])=>e<i.count&&t<i.count).slice(0,r.lineCount),o=Float32Array.from(a.flatMap(([e,t])=>[i.centers[e*2],i.centers[e*2+1],i.centers[t*2],i.centers[t*2+1]])),s=e.upload(`positions`,`float32x2`,o),c=e.upload(`segments`,`float32x4`,o),l=Uint32Array.from({length:a.length+1},(e,t)=>t*2),u=e.allocate(`lengths`,`float32`,i.count),d=e.allocate(`overflow`,`uint32`,1);return e.graph.add(new B({positions:s.view,lineOffsets:e.upload(`line-offsets`,`uint32`,l).view,polygons:{kind:`polygons`,...P(e,N(i))},output:{clippedLengths:u.view,status:{overflow:d.view}}})),{outputs:{lengths:u,...M(e,i),segments:c,segmentCount:a.length,triangleCount:i.triangleCount,outlineCount:i.outlineCount},update:()=>{let e=Float32Array.from(o);a.forEach(([,t],r)=>{t===U&&n.isMoved&&(e[r*4+2]=n.x,e[r*4+3]=n.y)}),s.write(e),c.write(e)}}},rebuildOn:[`lineCount`,`tractRows`],interaction:{kind:`drag`,hint:`move the workplace`,rest:({inputs:e,toUnit:t})=>t([e.defaultTracts.centers[70],e.defaultTracts.centers[71]]),resolve(e,{inputs:t,outputs:n,peek:r}){t.destination.x=e.x,t.destination.y=e.y,t.destination.isMoved=!0;let i=r(n.lengths);return{rerun:!0,glyphs:[{shape:`crosshair`,at:[e.x,e.y],size:8}],readout:i?`${n.segmentCount} flows · longest in one tract ${Math.max(...i).toFixed(2)}`:`${n.segmentCount} flows`}}},draw:({outputs:e})=>[{layer:`polygons`,positions:e.vertices,indices:e.indices,owners:e.owners,values:e.lengths,triangleCount:e.triangleCount},{layer:`lines`,context:!0,segments:e.outline,count:e.outlineCount,alpha:.5},{layer:`lines`,context:!0,color:[1,1,1,1],segments:e.segments,count:e.segmentCount}]});export{W as default};