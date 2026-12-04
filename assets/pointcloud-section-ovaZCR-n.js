import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,M as r,N as i,O as a,_ as o,d as s,j as c,v as l,w as u,x as d,y as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as p,n as m,r as h}from"./construction-snapshot-DoJVhTks.js";import{t as g}from"./gpu-scan-DYqXBYCv.js";import{b as _}from"./spatial-context-DmS4L1rK.js";import{a as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as y}from"./graph-chunk-groups-Dy8Uitqd.js";import{d as b,s as x,t as S,u as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{s as w}from"./line-segmentize-kernels-D9Xa50ky.js";import{b as T,i as E,p as ee}from"./spatial-join-passes-vQPcJvPO.js";import{p as D}from"./wgsl-common-BKrfDSni.js";import{n as O}from"./nearest-wgsl-Dd67ywLE.js";import{n as k}from"./define-run-CmSjKmXo.js";import{a as A}from"./pointer-overlay-BrluZLp7.js";import{n as j,o as M}from"./text-fVlFSh6m.js";import{sh as N}from"./entry-preview-BpX85BBF.js";var P=`pointcloud-section`,F=2**20,I=4096,L=2**23,R=2**40,z=2**-63,B=2**62;function V(e){let{halfWidth:t}=e;return d(P,`halfWidth`,t,0,B),Float32Array.of(t)}var H=`GPUPointCloudSection`,U=`
${D}
const MAXIMUM_COORDINATE: f32 = ${C(R)};
fn isUsableCoordinate(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= MAXIMUM_COORDINATE;
}
`;function W(e,t,n,r){return x(e,{id:`${t}-check-alignment`,operation:H,variant:`check-alignment`,invocationCount:n.length,bindings:[b(`alignment`,n),b(`invalidAlignment`,r,`atomic`)],declarations:`
${U}
const VERTEX_COUNT: u32 = ${n.length}u;
const MINIMUM_SEGMENT_STEP: f32 = ${C(z)};
fn sectionCoordinateWord(value: f32) -> u32 {
  let word = bitcast<u32>(value);
  return select(word, 0u, (word & 0x7fffffffu) == 0u);
}`,body:`let vertexBase = alignmentOffset + 2u * index;
  if (!isUsableCoordinate(alignment[vertexBase]) || !isUsableCoordinate(alignment[vertexBase + 1u])) {
    atomicStore(&invalidAlignment[invalidAlignmentOffset], 1u);
    return;
  }
  if (index + 1u < VERTEX_COUNT) {
    let first = vec2f(alignment[vertexBase], alignment[vertexBase + 1u]);
    let second = vec2f(alignment[vertexBase + 2u], alignment[vertexBase + 3u]);
    let step = abs(second - first);
    let different = sectionCoordinateWord(first.x) != sectionCoordinateWord(second.x) ||
      sectionCoordinateWord(first.y) != sectionCoordinateWord(second.y);
    // Zero-length legs are allowed. A nonzero leg must have a normal squared length for
    // the shared chainage prefix, rather than collapsing into a zero-length leg.
    if (different && max(step.x, step.y) < MINIMUM_SEGMENT_STEP) {
      atomicStore(&invalidAlignment[invalidAlignmentOffset], 1u);
    }
  }`})}function G(e,t,n,r,i,a,o){return x(e,{id:`${t}-prepare-alignment`,operation:H,variant:`prepare-alignment`,invocationCount:1,bindings:[b(`parameters`,r),b(`invalidAlignment`,i),b(`radius`,a,`read_write`),...o?[b(`lineOffsets`,o,`read_write`)]:[]],declarations:`
${D}
const MAXIMUM_HALF_WIDTH: f32 = ${C(B)};`,body:`let halfWidth = parameters[parametersOffset];
  let usable = invalidAlignment[invalidAlignmentOffset] == 0u &&
    isFiniteValue(halfWidth) && halfWidth >= 0.0 && halfWidth <= MAXIMUM_HALF_WIDTH;
  // A negative search radius yields no candidates in the planar nearest-feature join.
  radius[radiusOffset] = select(-1.0, halfWidth, usable);
  ${o?`lineOffsets[lineOffsetsOffset] = 0u;
  lineOffsets[lineOffsetsOffset + 1u] = ${n}u;`:``}`})}function K(e,t,n,r,i){return x(e,{id:`${t}-query-positions`,operation:H,variant:`query-positions`,invocationCount:n.length,bindings:[b(`positions`,n),...r?[b(`mask`,r)]:[],b(`queryPositions`,i,`read_write`)],declarations:U,body:`let pointBase = positionsOffset + 3u * index;
  let horizontalX = positions[pointBase];
  let horizontalY = positions[pointBase + 1u];
  let elevation = positions[pointBase + 2u];
  let queryBase = queryPositionsOffset + 2u * index;
  if (${r?`mask[maskOffset + index] != 0u && `:``}
      isUsableCoordinate(horizontalX) && isUsableCoordinate(horizontalY) && isFiniteValue(elevation)) {
    queryPositions[queryBase] = horizontalX;
    queryPositions[queryBase + 1u] = horizontalY;
    return;
  }
  // Ineligible points never generate nearest-feature candidates. Keep their source row slots.
  let missing = bitcast<f32>(0x7fc00000u | (index & 0u));
  queryPositions[queryBase] = missing;
  queryPositions[queryBase + 1u] = missing;`})}function q(e,t,n,r){let{status:i}=n;return x(e,{id:`${t}-cardinality`,operation:H,variant:`cardinality`,invocationCount:1,bindings:[b(`outputCount`,i.count,`read_write`),b(`requiredCount`,i.requiredCount,`read_write`),b(`overflow`,i.overflow,`read_write`),...r?[b(`flags`,r.flags),b(`offsets`,r.offsets)]:[b(`candidateOverflow`,i.candidateOverflow,`read_write`)]],declarations:`const OUTPUT_CAPACITY: u32 = ${n.ids.length}u;`,body:`
  ${r?`let lastRow = ${r.flags.length-1}u;
  let needed = offsets[offsetsOffset + lastRow] + flags[flagsOffset + lastRow];`:`let needed = 0u;
  candidateOverflow[candidateOverflowOffset] = 0u;`}
  outputCount[outputCountOffset] = min(needed, OUTPUT_CAPACITY);
  requiredCount[requiredCountOffset] = needed;
  overflow[overflowOffset] = select(0u, 1u, needed > OUTPUT_CAPACITY);`})}function J(e,t,n,{flags:r,offsets:i}){return x(e,{id:`${t}-scatter`,operation:H,variant:`scatter`,invocationCount:r.length,bindings:[b(`flags`,r),b(`offsets`,i),b(`ids`,n,`read_write`)],declarations:`const OUTPUT_CAPACITY: u32 = ${n.length}u;`,body:`let row = offsets[offsetsOffset + index];
  if (flags[flagsOffset + index] == 0u || row >= OUTPUT_CAPACITY) { return; }
  ids[idsOffset + row] = index;`})}function te(e,t,n,r){return x(e,{id:`${t}-gather`,operation:H,variant:`gather`,invocationCount:n.ids.length,bindings:[b(`ids`,n.ids),b(`outputCount`,n.status.count),b(`positions`,r.positions),b(`profile`,r.profile),b(`chainage`,n.chainage,`read_write`),b(`signedOffsets`,n.signedOffsets,`read_write`),b(`elevations`,n.elevations,`read_write`)],body:`if (index >= outputCount[outputCountOffset]) { return; }
  let sourceRow = ids[idsOffset + index];
  let profileRow = profileOffset + 2u * sourceRow;
  chainage[chainageOffset + index] = profile[profileRow];
  signedOffsets[signedOffsetsOffset + index] = profile[profileRow + 1u];
  elevations[elevationsOffset + index] = positions[positionsOffset + 3u * sourceRow + 2u];`})}function ne(e,t,n,{status:r,validity:i}){return x(e,{id:`${t}-completeness`,operation:H,variant:`completeness`,invocationCount:1,bindings:[b(`radius`,n),b(`overflow`,r.overflow),b(`candidateOverflow`,r.candidateOverflow),b(`validity`,i,`read_write`),b(`complete`,r.complete,`read_write`)],body:`let usable = radius[radiusOffset] >= 0.0;
  let loss = overflow[overflowOffset] | candidateOverflow[candidateOverflowOffset];
  validity[validityOffset] = select(0u, 1u, usable);
  complete[completeOffset] = select(0u, 1u, usable && loss == 0u);`})}var re=`
struct SectionSegment { start: vec2f, end: vec2f }

fn sectionSegment(segmentRow: u32) -> SectionSegment {
  let first = alignmentOffset + segmentRow * 2u;
  return SectionSegment(
    vec2f(alignment[first], alignment[first + 1u]),
    vec2f(alignment[first + 2u], alignment[first + 3u]));
}

fn sectionCoordinateScale(edge: SectionSegment) -> f32 {
  let magnitude = max(abs(edge.start), abs(edge.end));
  return max(magnitude.x, magnitude.y);
}

// Coordinates are exact integers in units of 2^-149. With |XY| <= 2^40, each coordinate
// difference is <= 2^190 in those units. A dot product or determinant is <= 2^381.
// Comparing two fractions by cross multiplication needs at most 1144 bits, within the
// shared 36-word SpatialInteger.
fn sectionDistanceOrder(point: vec2f, first: SectionSegment, second: SectionSegment) -> i32 {
  let firstDistance = exactPointSegmentSquaredDistance(point, first.start, first.end);
  let secondDistance = exactPointSegmentSquaredDistance(point, second.start, second.end);
  return spatialCompareMagnitude(
    spatialMultiply(firstDistance.numerator, secondDistance.denominator),
    spatialMultiply(secondDistance.numerator, firstDistance.denominator));
}

fn sectionProjection(point: vec2f, edge: SectionSegment, segmentRow: u32) -> vec2f {
  let direction = getPlanarDistanceVector(edge.end, edge.start);
  let lengthValue = getPlanarDistanceVectorLength(direction);
  let distanceFromStart = nearestPointSegmentProjection(point, edge.start, edge.end, direction);
  let reverseDirection = getPlanarDistanceVector(edge.start, edge.end);
  let distanceFromEnd = nearestPointSegmentProjection(point, edge.end, edge.start, reverseDirection);
  var chainage = vertexMeasures[vertexMeasuresOffset + segmentRow];
  var magnitude = 0.0;
  if (lengthValue.significand == 0.0) {
    return vec2f(chainage, 0.0);
  }
  if (all(point == edge.start) || distanceFromStart.significand <= 0.0) {
    magnitude = convertPlanarDistanceValue(getPlanarDistanceVectorLength(getPlanarDistanceVector(point, edge.start)));
  } else if (all(point == edge.end) || distanceFromEnd.significand <= 0.0) {
    chainage = vertexMeasures[vertexMeasuresOffset + segmentRow + 1u];
    magnitude = convertPlanarDistanceValue(getPlanarDistanceVectorLength(getPlanarDistanceVector(point, edge.end)));
  } else {
    chainage += convertPlanarDistanceValue(getPlanarDistanceValue(
      distanceFromStart.significand / lengthValue.significand, distanceFromStart.exponent - lengthValue.exponent));
    let determinant = nearestPointSegmentCross(point, edge.start, edge.end, getPlanarDistanceVector(point, edge.start), direction);
    magnitude = convertPlanarDistanceValue(getPlanarDistanceValue(
      abs(determinant.significand) / lengthValue.significand, determinant.exponent - lengthValue.exponent));
  }
  var side = orientSign(edge.start, edge.end, point);
  if (side == 2i) {
    side = spatialSign(spatialCross(
      spatialSubtract(spatialInteger(edge.end.x), spatialInteger(edge.start.x)),
      spatialSubtract(spatialInteger(edge.end.y), spatialInteger(edge.start.y)),
      spatialSubtract(spatialInteger(point.x), spatialInteger(edge.start.x)),
      spatialSubtract(spatialInteger(point.y), spatialInteger(edge.start.y))));
  }
  return vec2f(chainage, select(0.0, f32(side) * magnitude, side != 0i));
}
`;function ie(e,t,n){return x(e,{id:`${t}-project`,operation:H,variant:`project`,invocationCount:n.flags.length,bindings:[b(`alignment`,n.alignment),b(`vertexMeasures`,n.vertexMeasures),b(`radius`,n.radius),b(`candidates`,n.candidates),b(`candidateCounts`,n.candidateCounts),b(`candidateOffsets`,n.candidateOffsets),b(`flags`,n.flags,`read_write`),b(`profile`,n.profile,`read_write`)],declarations:`
${O}
const CANDIDATE_CAPACITY: u32 = ${n.candidateCapacity}u;
const CANDIDATE_WORD_COUNT: u32 = 4u;
// Each of the two rounded distances gets the same coordinate-scale envelope as the shared
// radius test. Compare exactly within their combined envelope.
const DISTANCE_ORDER_ERROR: f32 = 0x1p-17f;
${re}`,body:`flags[flagsOffset + index] = 0u;
  let halfWidth = radius[radiusOffset];
  let firstSlot = min(candidateOffsets[candidateOffsetsOffset + index], CANDIDATE_CAPACITY);
  let slotCount = min(candidateCounts[candidateCountsOffset + index], CANDIDATE_CAPACITY - firstSlot);
  if (halfWidth < 0.0 || slotCount == 0u) { return; }
  let firstBase = candidatesOffset + CANDIDATE_WORD_COUNT * firstSlot;
  let point = vec2f(bitcast<f32>(candidates[firstBase + 2u]), bitcast<f32>(candidates[firstBase + 3u]));
  let pointScale = max(abs(point.x), abs(point.y));
  var bestRow = NO_SEGMENT;
  var bestEdge: SectionSegment;
  var bestDistance = FLOAT32_MAXIMUM;
  // Indexed neighborhood: at most alignment.length - 1 candidates and only the retained span.
  for (var localSlot = 0u; localSlot < slotCount; localSlot++) {
    let candidateBase = candidatesOffset + CANDIDATE_WORD_COUNT * (firstSlot + localSlot);
    let segmentRow = candidates[candidateBase + 1u];
    let edge = sectionSegment(segmentRow);
    if (!pointWithinSegmentDistance(point, edge.start, edge.end, halfWidth)) { continue; }
    let distance = decodeNearestDistance(pointSegmentDistanceSq(point, edge.start, edge.end));
    if (bestRow != NO_SEGMENT) {
      let coordinateScale = max(pointScale, max(sectionCoordinateScale(edge), sectionCoordinateScale(bestEdge)));
      var order = select(1i, -1i, distance < bestDistance);
      if (abs(distance - bestDistance) <= coordinateScale * DISTANCE_ORDER_ERROR) {
        order = sectionDistanceOrder(point, edge, bestEdge);
      }
      if (order > 0i || (order == 0i && segmentRow >= bestRow)) { continue; }
    }
    bestRow = segmentRow;
    bestEdge = edge;
    bestDistance = distance;
  }
  if (bestRow == NO_SEGMENT) { return; }
  let result = sectionProjection(point, bestEdge, bestRow);
  let profileRow = profileOffset + 2u * index;
  profile[profileRow] = result.x;
  profile[profileRow + 1u] = result.y;
  flags[flagsOffset + index] = 1u;`})}var Y=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`],ae=[`ids`,`chainage`,`signedOffsets`,`elevations`,`validity`,`status`],oe=4096,se=8,ce=class{id;estimatedCommandNodeCount;spatialContext;props;views;constructor(t){let n=m(t,[`id`,`spatialContext`,`positions`,`alignment`,`mask`,`parameters`,`candidateCapacity`,`output`]),{positions:a,alignment:s,mask:d,parameters:p,candidateCapacity:g}=n,v=n.id??`pointcloud-section`,y={id:v,contributor:H};this.id=v,this.spatialContext=_(v,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),c(a,[`float32x3`],y,`positions`),o(v,`positions.length`,a.length,0,F),c(s,[`float32x2`],y,`alignment`),o(v,`alignment.length`,s.length,2,I),d!==void 0&&(c(d,[`uint32`],y,`mask`),i(v,`mask`,d,a.length)),c(p,[`float32`],y,`parameters`),i(v,`parameters`,p,1),o(v,`candidateCapacity`,g,1,L),e(v,n.output!=null&&typeof n.output==`object`,`output must contain packed destinations`);let b=m(n.output,ae);e(v,b.status!=null&&typeof b.status==`object`,`output.status must contain named one-row uint32 views`),r(v,b.status,Y,e=>`output.status.${String(e)} is unsupported; allowed fields are ${Y.join(`, `)}`);let x=h(y,b.status,Y),S={...b,status:x};f(y,S);let C=S.ids.length;o(v,`output.ids.length`,C,0,F);for(let e of[`chainage`,`signedOffsets`,`elevations`])c(S[e],[`float32`],y,`output.${e}`),i(v,`output.${e}`,S[e],C);for(let t of[`requiredCount`,`candidateOverflow`])e(v,x[t]!=null,`output.status.${t} must be a one-row uint32 view`);c(x.complete,[`uint32`],y,`output.status.complete`),i(v,`output.status.complete`,x.complete,1),c(S.validity,[`uint32`],y,`output.validity`),i(v,`output.validity`,S.validity,1);let w={positions:a,alignment:s,mask:d,parameters:p},T={"output.ids":S.ids,"output.chainage":S.chainage,"output.signedOffsets":S.signedOffsets,"output.elevations":S.elevations,"output.validity":S.validity,...Object.fromEntries(Y.map(e=>[`output.status.${e}`,x[e]]))};u(v,T,w);let E={};for(let[e,t]of Object.entries(T))u(v,{[e]:t},E),E[e]=t;this.props={...n,output:S},this.views={...w,...T},this.estimatedCommandNodeCount=a.length===0?5:9+(C>0?2:0)+oe+se,l(v,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r}=this,{positions:i,alignment:o,mask:c,parameters:l,candidateCapacity:u,output:d}=this.props,f=i.length;n(r,e,Object.values(this.views));let m=f>0&&d.ids.length>0;v(e,r,{...this.views,positions:f>0?i:void 0,mask:f>0?c:void 0,"output.ids":m?d.ids:void 0,"output.chainage":m?d.chainage:void 0,"output.signedOffsets":m?d.signedOffsets:void 0,"output.elevations":m?d.elevations:void 0});let h=o.length-1,_=s(h);if(f>0){y(e,r,8);for(let[n,i,o]of[[`candidateCapacity pair storage`,u*4*Uint32Array.BYTES_PER_ELEMENT,`reduce candidateCapacity`],[`positions.length XY scratch`,f*8,`reduce positions.length`],[`alignment.length BVH scratch`,(2*_-1)*8,`reduce alignment.length`]])t(e.device,r,n,i,o),a(r,`${n} byteLength`,i,e.device.limits.maxBufferSize)}let b=`${r}-internal`,x=p(e,`${b}-invalid-alignment`,`uint32`,1),C=p(e,`${b}-radius`,`float32`,1),D=f>0?p(e,`${b}-line-offsets`,`uint32`,2):void 0,O=[S(e,{id:`${r}-clear-alignment-check`,operation:H,view:x,type:`u32`,value:`0u`}),W(e,r,o,x),G(e,r,o.length,l,x,C,D)];if(D){let t=p(e,`${b}-query-positions`,`float32x2`,f),n=p(e,`${b}-vertex-measures`,`float32`,o.length),a=p(e,`${b}-profile`,`float32x2`,f),s=p(e,`${b}-flags`,`uint32`,f),l=p(e,`${b}-offsets`,`uint32`,f),v=p(e,`${b}-candidate-counts`,`uint32`,f),y=p(e,`${b}-candidate-offsets`,`uint32`,f),x=p(e,`${b}-candidate-total`,`uint32`,1),S=p(e,`${b}-candidates`,`uint32x2`,u*2),k=p(e,`${b}-segment-minima`,`float32x2`,h),A=p(e,`${b}-segment-maxima`,`float32x2`,h),j=e.createDataView(o.buffer,{format:`float32x2`,length:h,byteOffset:o.byteOffset}),M=e.createDataView(o.buffer,{format:`float32x2`,length:h,byteOffset:o.byteOffset+o.rowByteLength}),{bvh:N,nodes:P}=ee(e,b,k,A,_),F=new g({id:`${b}-scan`,input:s,output:l});O.push(K(e,r,i,c,t),w(e,{id:`${b}-vertex-measures`,operation:H,positions:o,lineOffsets:D,coordinateSystem:`planar`,radius:1,rowMeasures:n}),E(e,{id:`${b}-segment-bounds`,operation:H,featureCount:h,source:{kind:`segments`,starts:j,ends:M},minima:k,maxima:A}),...P,...T(e,{id:`${b}-probe`,operation:H,points:t,bvh:N,featureCount:h,candidateCapacity:u,state:x,candidatePairs:S,packedCandidates:!0,pointRowScale:1,pointRowOffset:0,radius:C,page:{firstSlot:0,length:u,initialize:!0,counts:v,offsets:y},candidateOverflow:d.status.candidateOverflow,bvhOverflow:N.overflow}),ie(e,r,{alignment:o,vertexMeasures:n,radius:C,candidates:S,candidateCapacity:u,candidateCounts:v,candidateOffsets:y,flags:s,profile:a}),...F.getCommandNodes(e),q(e,r,d,{flags:s,offsets:l})),m&&O.push(J(e,r,d.ids,{flags:s,offsets:l}),te(e,r,d,{positions:i,profile:a}))}else O.push(q(e,r,d));return O.push(ne(e,r,C,d)),O}},X=[.49,.29,.95,.86],Z=[0,8],Q=[-10,115];function $(e){let t=Math.min(.36*e.width,.65*e.height)/7;return{scale:t,originX:.2*e.width-2*t,originY:.52*e.height-2*t}}var le=k({parameters:N,caption:`Widen the slab around the bent alignment to add points to the elevation profile.`,createInputs({random:e,world:t}){let n=Float32Array.of(0,0,0,0,4,0,4,0,4,4),r=[[4.5,3,90],[3.25,.75,-3],[2,-1,42],[2,-1.125,99],[-.5,.25,4],[4,4.5,5],[4.375,-.5,60],[4.75,-.75,61],[4,0,3],[2,0,100],[4,2,104],[-1,0,106]].flat();for(let t=0;t<42;t++){let n=4*t/41,i=3*(e()-.5);r.push(n,i,18+10*n+10*i+6*e()),r.push(4+i,n,54+9*n+12*i+6*e())}let i=Float32Array.from(r),a=i.length/3,o=Uint32Array.from({length:a},(e,t)=>Number(t%3!=0)),s=new Uint32Array(a).fill(1),{scale:c,originX:l,originY:u}=$(t),d=new Float32Array(a*2);for(let e=0;e<a;e++)d[2*e]=l+c*i[3*e],d[2*e+1]=u+c*i[3*e+1];return{alignment:n,positions:i,pointCount:a,mask:o,unmasked:s,planPositions:d,planSegments:Float32Array.of(l,u,l+4*c,u,l+4*c,u,l+4*c,u+4*c)}},build(e,t){let n=e.upload(`positions`,`float32x3`,t.positions),r=e.upload(`alignment`,`float32x2`,t.alignment),i=e.allocate(`mask`,`uint32`,t.pointCount),a=e.allocate(`settings`,`float32`,1),o=e.allocate(`source-rows`,`uint32`,t.pointCount),s=e.allocate(`chainage`,`float32`,t.pointCount),c=e.allocate(`signed-offsets`,`float32`,t.pointCount),l=e.allocate(`elevations`,`float32`,t.pointCount),u=e.allocate(`count`,`uint32`,1),d=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new ce({positions:n.view,alignment:r.view,mask:i.view,parameters:a.view,candidateCapacity:t.pointCount*(r.length-1),output:{ids:o.view,chainage:s.view,signedOffsets:c.view,elevations:l.view,validity:d(`validity`),status:{count:u.view,requiredCount:d(`required-count`),overflow:d(`overflow`),candidateOverflow:d(`candidate-overflow`),complete:d(`complete`)}}})),{outputs:{ids:o,chainage:s,elevations:l,count:u,planPositions:e.upload(`plan-points`,`float32x2`,t.planPositions),planSegments:e.upload(`plan-alignment`,`float32x4`,t.planSegments)},update(e){a.write(V({halfWidth:e.halfWidth})),i.write(e.mask===1?t.mask:t.unmasked)}}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let[i,a,o,s]=await Promise.all([n(t.count),n(t.ids),n(t.chainage),n(t.elevations)]),c=new Uint32Array(i.buffer,i.byteOffset,1)[0];if(c===0)return null;let l=new Uint32Array(a.buffer,a.byteOffset,c),u=new Float32Array(c*2);for(let t=0;t<c;t++){let n=l[t];u[2*t]=e.planPositions[2*n],u[2*t+1]=e.planPositions[2*n+1]}let d=new Float32Array(o.buffer,o.byteOffset,c),f=new Float32Array(s.buffer,s.byteOffset,c);return{selected:r(`selected-plan-points`,`float32x2`,u),chainage:r(`section-chainage`,`float32`,d),elevations:r(`section-elevations`,`float32`,f)}},interaction:A(N,{kind:`reach`,hint:`widen the slab`,x:`halfWidth`,decorate({halfWidth:e},t,{world:n}){let{scale:r,originX:i,originY:a}=$(n),o=i+2*r;return{glyphs:[{shape:`line`,from:[o,a-e*r],to:[o,a+e*r]}]}}}),draw:({outputs:e,extra:t,world:n,theme:r})=>{let i=[...r.categories[0],1],a=j({rectangle:M(n,X),x:{range:Z,ticks:[0,4,8],title:`chainage (m)`},y:{range:Q,ticks:[0,50,100],title:`elevation (m)`}}),o=[{layer:`dots`,positions:e.planPositions,context:!0,radius:2},{layer:`lines`,segments:e.planSegments,context:!0},{layer:`text`,...a.grid}];return t&&o.push({layer:`dots`,positions:t.selected,color:i,radius:2.5},{layer:`chart`,kind:`scatter`,xValues:t.chainage,values:t.elevations,rectangle:X,xRange:Z,range:Q,color:i,radius:3}),o.push({layer:`text`,labels:a.labels,rules:a.rules}),o}});export{le as default};