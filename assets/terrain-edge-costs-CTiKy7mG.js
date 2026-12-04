import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{n}from"./raster-grid-metadata-DO6MhI3g.js";import{n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,N as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as f}from"./gpu-line-segmentize-1yKUg4Nj.js";import{n as p}from"./line-segmentize-parameters-ClVJtmjr.js";import{s as m,t as h}from"./raster-algebra-input-BHpCKD9G.js";import{l as g}from"./raster-algebra-utils-Dg4-pR1C.js";import{c as _}from"./raster-band-utils-CSuUYOxG.js";import{r as v}from"./raster-storage-preflight-7PdhsIKy.js";import{t as y}from"./gpu-raster-sampling-DfKpdOKo.js";import{n as b}from"./raster-sampling-parameters-B3LIgu1b.js";import{t as x}from"./reaction-diffusion-grid-B32UFWv_.js";import{b as S,d as C,s as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as T}from"./gpu-reduction-3lRYdrui.js";import{t as E}from"./gpu-segmented-reduction-CKOHljCl.js";import{a as D,p as O,r as k}from"./wgsl-common-BKrfDSni.js";import{c as A,d as j,t as M}from"./line-segmentize-kernels-D9Xa50ky.js";import{n as N}from"./walking-model-wgsl-B31klx9L.js";import{n as P}from"./define-run-CmSjKmXo.js";import{gu as F}from"./entry-preview-BpX85BBF.js";var I=`GPUTerrainEdgeCosts`,L=2**-20,R=`
fn getTerrainLegLength(first: f32, second: f32) -> f32 {
  let larger = max(abs(first), abs(second));
  if (larger == 0.0) { return 0.0; }
  let ratio = min(abs(first), abs(second)) / larger;
  return larger * sqrt(1.0 + ratio * ratio);
}`;function z(e){return`
const LINE_COUNT: u32 = ${e.output.lineOffsets.length-1}u;
const VERTEX_CAPACITY: u32 = ${e.output.positions.length}u;
const CLOSED_LINES: bool = ${e.closedLines===!0};
${M}
${R}

fn loadPosition(vertex: u32) -> vec2<f32> {
  let base = positionsOffset + 2u * vertex;
  return vec2<f32>(positions[base], positions[base + 1u]);
}

fn getNextProfileVertex(vertex: u32, part: u32) -> u32 {
  let first = lineOffsets[lineOffsetsOffset + part];
  let end = lineOffsets[lineOffsetsOffset + part + 1u];
  if (vertex + 1u < end) { return vertex + 1u; }
  if (CLOSED_LINES && end - first > 1u && (end < VERTEX_CAPACITY || overflow[overflowOffset] == 0u)) {
    return first;
  }
  return NO_LINE;
}`}function ee(e,t,n,r){let{output:i}=n,{status:a}=i,o=S(e,`${t}-internal-profile-counts`,`uint32`,n.positions.length),s=S(e,`${t}-internal-profile-starts`,`uint32`,n.positions.length);return[A(e,{id:`${t}-count-profile-pieces`,operation:I,positions:n.positions,lineOffsets:n.lineOffsets,parameters:n.segmentizeParameters,coordinateSystem:`planar`,radius:1,maximumPieceCount:r,closedLines:n.closedLines,approximation:a.approximation,counts:o}),w(e,{id:`${t}-find-profile-starts`,operation:I,variant:`find-profile-starts`,bindings:[C(`sourceRows`,i.sourceEdgeRows),C(`vertexCount`,a.vertexCount),C(`starts`,s,`read_write`)],invocationCount:i.positions.length,body:`if (index >= vertexCount[vertexCountOffset]) { return; }
  let sourceRow = sourceRows[sourceRowsOffset + index];
  if (index == 0u || sourceRows[sourceRowsOffset + index - 1u] != sourceRow) {
    starts[startsOffset + sourceRow] = index;
  }`}),w(e,{id:`${t}-canonicalize-profile-vertices`,operation:I,variant:`canonicalize-profile-vertices`,bindings:[C(`positions`,n.positions),...n.closedLines?[C(`lineOffsets`,n.lineOffsets)]:[],C(`sourceRows`,i.sourceEdgeRows),C(`starts`,s),C(`counts`,o),C(`vertexCount`,a.vertexCount),C(`profilePositions`,i.positions,`read_write`)],invocationCount:i.positions.length,declarations:`${j(`planar`,1)}
${D}
${n.closedLines?`const LINE_COUNT: u32 = ${n.lineOffsets.length-1}u;
${M}`:``}

fn precedes(first: vec2<f32>, second: vec2<f32>) -> bool {
  let firstEast = getOrderedKey(first.x);
  let secondEast = getOrderedKey(second.x);
  return firstEast < secondEast ||
    (firstEast == secondEast && getOrderedKey(first.y) <= getOrderedKey(second.y));
}`,body:`if (index >= vertexCount[vertexCountOffset]) { return; }
  let sourceRow = sourceRows[sourceRowsOffset + index];
  let piece = index - starts[startsOffset + sourceRow];
  if (piece == 0u) { return; }
  let pieces = counts[countsOffset + sourceRow];
  ${n.closedLines?`let part = findLine(sourceRow);
  let first = lineOffsets[lineOffsetsOffset + part];
  let end = lineOffsets[lineOffsetsOffset + part + 1u];
  let nextRow = select(sourceRow + 1u, first, sourceRow + 1u >= end);`:`let nextRow = sourceRow + 1u;`}
  let startPosition = getPosition(sourceRow);
  let endPosition = getPosition(nextRow);
  let followsCanonicalOrder = precedes(startPosition, endPosition);
  let canonicalStart = select(endPosition, startPosition, followsCanonicalOrder);
  let canonicalEnd = select(startPosition, endPosition, followsCanonicalOrder);
  let canonicalPiece = select(pieces - piece, piece, followsCanonicalOrder);
  let point = mix(canonicalStart, canonicalEnd, f32(canonicalPiece) / f32(pieces));
  let base = profilePositionsOffset + 2u * index;
  profilePositions[base] = point.x;
  profilePositions[base + 1u] = point.y;`}),w(e,{id:`${t}-check-profile-spacing`,operation:I,variant:`check-profile-spacing`,bindings:[C(`positions`,i.positions),C(`lineOffsets`,i.lineOffsets),C(`overflow`,a.overflow),C(`parameters`,n.segmentizeParameters),C(`approximation`,a.approximation,`atomic`)],invocationCount:i.positions.length,declarations:`${z(n)}
${O}
const SPACING_TOLERANCE: f32 = ${L};`,body:`let spacing = parameters[parametersOffset];
  if (!(spacing > 0.0) || !isFiniteValue(spacing)) { return; }
  let part = findLine(index);
  if (part == NO_LINE) { return; }
  let nextVertex = getNextProfileVertex(index, part);
  if (nextVertex == NO_LINE) { return; }
  let delta = loadPosition(nextVertex) - loadPosition(index);
  if (!isFiniteValue(delta.x) || !isFiniteValue(delta.y)) {
    atomicStore(&approximation[approximationOffset], 1u);
    return;
  }
  let run = getTerrainLegLength(delta.x, delta.y);
  if (!isFiniteValue(run) || (run > spacing && run - spacing > spacing * SPACING_TOLERANCE)) {
    atomicStore(&approximation[approximationOffset], 1u);
  }`})]}var B=`GPUTerrainEdgeCosts`,V=`${k}
${O}`,te=`
${N}
// Leave headroom below log(f32 max) for the log and exp implementations' rounding.
const MAXIMUM_LOG_SECONDS: f32 = 88.7227;
const MAXIMUM_DIRECT_PENALTY: f32 = 40.0;
const MAXIMUM_DIRECT_RUN: f32 = 1152921504606846976.0; // 2^60 metres

fn getGuardedWalkingSeconds(run: f32, grade: f32, limit: f32) -> f32 {
  // Even the smallest positive f32 run cannot yield a finite time above this grade.
  if (abs(grade) > 64.0) { return -1.0; }
  let penalty = getExponentialGradePenalty(grade, 3.5, -0.05);
  if (penalty <= MAXIMUM_DIRECT_PENALTY && run <= MAXIMUM_DIRECT_RUN) {
    // Up to 2^60 metres, the ordinary evaluation cannot overflow in this branch.
    let seconds = getToblerTransitionEnergy(run, grade);
    return select(-1.0, seconds, seconds <= limit);
  }
  // Use the existing Tobler log-space fallback before attempting a large exponential.
  if (bitcast<u32>(run) < 0x00800000u) { return -1.0; }
  let logSeconds = log(run) + (log(0.6) + penalty);
  if (logSeconds >= MAXIMUM_LOG_SECONDS) { return -1.0; }
  let seconds = exp(logSeconds);
  return select(-1.0, seconds, isFiniteValue(seconds) && seconds <= limit);
}

fn getWalkingLegLimit(legCount: u32) -> f32 {
  if (legCount <= 1u) { return 3.402823466e38; }
  // Pad the leg count to a power of two and allocate 2^127 seconds across those terms.
  // Even the reduction of all terms at the limit is representable, in any lane grouping.
  let power = 32u - countLeadingZeros(legCount - 1u);
  return ldexp(1.0, 127i - i32(power));
}`;function ne(e,t,n){let{output:r}=n,{status:i}=r,a=r.positions.length,o=r.lineOffsets.length-1,s=(n,r,i=a)=>S(e,`${t}-internal-${n}`,r,i),c=s(`leg-run`,`float32`),l=s(`leg-rise`,`float32`),u=s(`leg-length`,`float32`),d=s(`leg-ascent`,`float32`),f=s(`leg-descent`,`float32`),p=s(`leg-forward-cost`,`float32`),m=s(`leg-reverse-cost`,`float32`),h=s(`leg-geometry-failure`,`uint32`),g=s(`leg-forward-failure`,`uint32`),_=s(`leg-reverse-failure`,`uint32`),v=s(`geometry-failures`,`uint32`,o),y=s(`forward-failures`,`uint32`,o),b=s(`reverse-failures`,`uint32`,o),x=s(`part-unresolved`,`uint32`,o),D=(n,i,a)=>new E({id:`${t}-sum-${n}`,input:i,segmentOffsets:r.lineOffsets,output:a,operation:`sum`}).getCommandNodes(e);return[w(e,{id:`${t}-normalize-elevations`,operation:B,variant:`normalize-elevations`,bindings:[C(`elevations`,r.elevations,`read_write`),C(`validity`,r.validity,`read_write`)],invocationCount:a,declarations:V,body:`if (!isFiniteValue(elevations[elevationsOffset + index])) {
    elevations[elevationsOffset + index] = getNaN();
    validity[validityOffset + index] = 0u;
  }`}),w(e,{id:`${t}-measure-legs`,operation:B,variant:`measure-legs`,bindings:[C(`positions`,r.positions),C(`elevations`,r.elevations),C(`validity`,r.validity),C(`lineOffsets`,r.lineOffsets),C(`overflow`,i.overflow),C(`legRun`,c,`read_write`),C(`legRise`,l,`read_write`),C(`segmentGrades`,r.segmentGrades,`read_write`)],invocationCount:a,declarations:`${z(n)}
${V}`,body:`var run = -1.0;
  var rise = 0.0;
  var grade = getNaN();
  let part = findLine(index);
  if (part != NO_LINE && validity[validityOffset + index] != 0u) {
    let nextVertex = getNextProfileVertex(index, part);
    if (nextVertex == NO_LINE) {
      run = 0.0;
    } else if (validity[validityOffset + nextVertex] != 0u) {
      let delta = loadPosition(nextVertex) - loadPosition(index);
      let elevationChange = elevations[elevationsOffset + nextVertex] - elevations[elevationsOffset + index];
      if (isFiniteValue(delta.x) && isFiniteValue(delta.y) && isFiniteValue(elevationChange)) {
        let groundLength = getTerrainLegLength(delta.x, delta.y);
        if (isFiniteValue(groundLength)) {
          if (groundLength > 0.0) {
            let legGrade = elevationChange / groundLength;
            if (isFiniteValue(legGrade)) {
              run = groundLength;
              rise = elevationChange;
              grade = legGrade;
            }
          } else if (elevationChange == 0.0) {
            run = 0.0;
            grade = 0.0;
          }
        }
      }
    }
  }
  legRun[legRunOffset + index] = run;
  legRise[legRiseOffset + index] = rise;
  segmentGrades[segmentGradesOffset + index] = grade;`}),w(e,{id:`${t}-geometry-columns`,operation:B,variant:`geometry-columns`,bindings:[C(`legRun`,c),C(`legRise`,l),C(`legLength`,u,`read_write`),C(`legAscent`,d,`read_write`),C(`legDescent`,f,`read_write`),C(`legGeometryFailure`,h,`read_write`)],invocationCount:a,declarations:`${O}
${R}`,body:`let run = legRun[legRunOffset + index];
  let rise = legRise[legRiseOffset + index];
  let chord = getTerrainLegLength(max(run, 0.0), rise);
  let valid = run >= 0.0 && isFiniteValue(chord);
  legLength[legLengthOffset + index] = select(0.0, chord, valid);
  legAscent[legAscentOffset + index] = max(rise, 0.0);
  legDescent[legDescentOffset + index] = max(-rise, 0.0);
  legGeometryFailure[legGeometryFailureOffset + index] = select(1u, 0u, valid);`}),w(e,{id:`${t}-walking-columns`,operation:B,variant:`walking-columns`,bindings:[C(`legRun`,c),C(`segmentGrades`,r.segmentGrades),C(`lineOffsets`,r.lineOffsets),C(`legForwardCost`,p,`read_write`),C(`legReverseCost`,m,`read_write`),C(`legForwardFailure`,g,`read_write`),C(`legReverseFailure`,_,`read_write`)],invocationCount:a,declarations:`const LINE_COUNT: u32 = ${o}u;
const CLOSED_LINES: bool = ${n.closedLines===!0};
${M}
${O}
${te}`,body:`let run = legRun[legRunOffset + index];
  var forwardSeconds = 0.0;
  var reverseSeconds = 0.0;
  if (run > 0.0) {
    let part = findLine(index);
    let vertexCount = lineOffsets[lineOffsetsOffset + part + 1u] - lineOffsets[lineOffsetsOffset + part];
    let legCount = select(vertexCount - 1u, vertexCount, CLOSED_LINES);
    let limit = getWalkingLegLimit(legCount);
    let grade = segmentGrades[segmentGradesOffset + index];
    forwardSeconds = getGuardedWalkingSeconds(run, grade, limit);
    reverseSeconds = getGuardedWalkingSeconds(run, -grade, limit);
  }
  legForwardCost[legForwardCostOffset + index] = max(0.0, forwardSeconds);
  legReverseCost[legReverseCostOffset + index] = max(0.0, reverseSeconds);
  legForwardFailure[legForwardFailureOffset + index] = select(0u, 1u, forwardSeconds < 0.0);
  legReverseFailure[legReverseFailureOffset + index] = select(0u, 1u, reverseSeconds < 0.0);`}),...D(`run`,c,r.horizontalLength),...D(`length`,u,r.length3D),...D(`ascent`,d,r.ascent),...D(`descent`,f,r.descent),...D(`forward-cost`,p,r.forwardCosts),...D(`reverse-cost`,m,r.reverseCosts),...D(`geometry-failures`,h,v),...D(`forward-failures`,g,y),...D(`reverse-failures`,_,b),w(e,{id:`${t}-publish-geometry`,operation:B,variant:`publish-geometry`,bindings:[C(`lineOffsets`,r.lineOffsets),C(`overflow`,i.overflow),C(`geometryFailures`,v),C(`horizontalLength`,r.horizontalLength,`read_write`),C(`length3D`,r.length3D,`read_write`),C(`ascent`,r.ascent,`read_write`),C(`descent`,r.descent,`read_write`),C(`lineValidity`,r.lineValidity,`read_write`)],invocationCount:o,declarations:`const VERTEX_CAPACITY: u32 = ${a}u;
${V}`,body:`let first = lineOffsets[lineOffsetsOffset + index];
  let end = lineOffsets[lineOffsetsOffset + index + 1u];
  let valid = first < end && (end < VERTEX_CAPACITY || overflow[overflowOffset] == 0u) &&
    geometryFailures[geometryFailuresOffset + index] == 0u &&
    isFiniteValue(horizontalLength[horizontalLengthOffset + index]) &&
    isFiniteValue(length3D[length3DOffset + index]) &&
    isFiniteValue(ascent[ascentOffset + index]) && isFiniteValue(descent[descentOffset + index]);
  lineValidity[lineValidityOffset + index] = select(0u, 1u, valid);
  if (!valid) {
    horizontalLength[horizontalLengthOffset + index] = getNaN();
    length3D[length3DOffset + index] = getNaN();
    ascent[ascentOffset + index] = getNaN();
    descent[descentOffset + index] = getNaN();
  }`}),w(e,{id:`${t}-publish-grade`,operation:B,variant:`publish-grade`,bindings:[C(`lineOffsets`,r.lineOffsets),C(`lineValidity`,r.lineValidity),C(`elevations`,r.elevations),C(`horizontalLength`,r.horizontalLength),C(`lineGrade`,r.grade,`read_write`)],invocationCount:o,declarations:`const CLOSED_LINES: bool = ${n.closedLines===!0};
${V}`,body:`let valid = lineValidity[lineValidityOffset + index] != 0u;
  var grade = getNaN();
  if (valid) {
    grade = 0.0;
    let run = horizontalLength[horizontalLengthOffset + index];
    if (!CLOSED_LINES && run > 0.0) {
      let first = lineOffsets[lineOffsetsOffset + index];
      let last = lineOffsets[lineOffsetsOffset + index + 1u] - 1u;
      let startElevation = elevations[elevationsOffset + first];
      let endElevation = elevations[elevationsOffset + last];
      let rise = endElevation - startElevation;
      if (isFiniteValue(rise)) {
        grade = rise / run;
      } else {
        grade = endElevation / run - startElevation / run;
      }
    }
  }
  lineGrade[lineGradeOffset + index] = select(getNaN(), grade, isFiniteValue(grade));`}),w(e,{id:`${t}-publish-costs`,operation:B,variant:`publish-costs`,bindings:[C(`lineGrade`,r.grade),C(`forwardFailures`,y),C(`reverseFailures`,b),{...C(`forwardCosts`,r.forwardCosts,`read_write`),type:`u32`},{...C(`reverseCosts`,r.reverseCosts,`read_write`),type:`u32`}],invocationCount:o,declarations:O,body:`let hasGrade = isFiniteValue(lineGrade[lineGradeOffset + index]);
  let forwardBits = forwardCosts[forwardCostsOffset + index];
  let reverseBits = reverseCosts[reverseCostsOffset + index];
  let hasForwardCost = hasGrade && forwardFailures[forwardFailuresOffset + index] == 0u &&
    isFiniteValueBits(forwardBits);
  let hasReverseCost = hasGrade && reverseFailures[reverseFailuresOffset + index] == 0u &&
    isFiniteValueBits(reverseBits);
  forwardCosts[forwardCostsOffset + index] = select(0x7f800000u, forwardBits, hasForwardCost);
  reverseCosts[reverseCostsOffset + index] = select(0x7f800000u, reverseBits, hasReverseCost);`}),w(e,{id:`${t}-publish-feature-rows-and-part-status`,operation:B,variant:`publish-feature-rows-and-part-status`,bindings:[...n.sourceFeatureRows?[C(`featureRows`,n.sourceFeatureRows)]:[],C(`sourceFeatureRows`,r.sourceFeatureRows,`read_write`),C(`forwardCosts`,r.forwardCosts),C(`reverseCosts`,r.reverseCosts),C(`unresolved`,x,`read_write`)],invocationCount:o,declarations:O,body:`sourceFeatureRows[sourceFeatureRowsOffset + index] =
    ${n.sourceFeatureRows?`featureRows[featureRowsOffset + index]`:`index`};
  let hasBothCosts = isFiniteValue(forwardCosts[forwardCostsOffset + index]) &&
    isFiniteValue(reverseCosts[reverseCostsOffset + index]);
  unresolved[unresolvedOffset + index] = select(1u, 0u, hasBothCosts);`}),...new T({id:`${t}-internal-sum-unresolved`,input:x,output:i.unresolvedCount,operation:`sum`}).getCommandNodes(e),w(e,{id:`${t}-publish-complete`,operation:B,variant:`publish-complete`,bindings:[C(`overflow`,i.overflow),C(`approximation`,i.approximation),C(`unresolvedCount`,i.unresolvedCount),C(`segmentizeParameters`,n.segmentizeParameters),C(`complete`,i.complete,`read_write`)],invocationCount:1,declarations:O,body:`let spacing = segmentizeParameters[segmentizeParametersOffset];
  let profilesComplete = overflow[overflowOffset] == 0u && approximation[approximationOffset] == 0u &&
    unresolvedCount[unresolvedCountOffset] == 0u && isFiniteValue(spacing) && spacing >= 0.0;
  complete[completeOffset] = select(0u, 1u, profilesComplete);`})]}var H=[`count`,`requiredCount`,`vertexCount`,`requiredVertexCount`,`overflow`,`approximation`,`unresolvedCount`,`complete`],U=1073741823,re=2**24,ie=49,ae=class{id;props;spatialContext;estimatedCommandNodeCount=ie;segmentize;sampling;constructor(a){let o=r(a,[`id`,`positions`,`lineOffsets`,`sourceFeatureRows`,`edgeParts`,`spatialContext`,`grid`,`elevation`,`closedLines`,`maximumPieceCount`,`segmentizeParameters`,`samplingParameters`,`output`]),s=o.id??`terrain-edge-costs`,p={id:s,contributor:`GPUTerrainEdgeCosts`};this.id=s,e(s,!!o.output,`output must provide caller-owned views`);let m=r(o.output,[`positions`,`lineOffsets`,`elevations`,`validity`,`sourceEdgeRows`,`segmentGrades`,`sourcePartRows`,`sourceFeatureRows`,`horizontalLength`,`length3D`,`ascent`,`descent`,`grade`,`lineValidity`,`forwardCosts`,`reverseCosts`,`weights`,`status`]);e(s,!!m.status,`output.status must provide scalar views`);let v=i(s,m.status,H),b=Object.freeze({...m,status:v});e(s,!!o.elevation?.storage,`elevation must be a raster band`);let S=Object.freeze(_(o.elevation));e(s,!!o.grid?.affine,`grid must provide a raster affine`);let C=n(o.grid),[w,T,,E,D]=C.affine;e(s,T===0&&E===0&&Math.fround(w)>0&&Math.fround(D)!==0&&[w,D,1/Math.fround(w),1/Math.fround(D)].every(e=>Number.isFinite(Math.fround(e))),`grid.affine must be axis-aligned with a positive column step and a nonzero row step and finite float32 steps and reciprocals`),e(s,o.spatialContext===void 0||o.spatialContext?.units===`meters`,`spatialContext.units must be meters`),this.spatialContext=t(s,o.spatialContext??{coordinateSpace:`planar`,metric:`native`,units:`meters`},{coordinateSpaces:[`planar`],metrics:[`native`],units:[`meters`],measure:`distance`}),x(s,C.coordinateReferenceSystem,this.spatialContext),e(s,o.closedLines===void 0||typeof o.closedLines==`boolean`,`closedLines must be a boolean`),this.props=Object.freeze({...o,spatialContext:this.spatialContext,grid:C,elevation:S,output:b}),l(o.positions,[`float32x2`],p,`positions`),c(s,`positions.length`,o.positions.length,1,U),l(o.lineOffsets,[`uint32`],p,`lineOffsets`),c(s,`lineOffsets.length`,o.lineOffsets.length,2,1073741824);let O=o.lineOffsets.length-1;o.sourceFeatureRows!==void 0&&W(p,`sourceFeatureRows`,o.sourceFeatureRows,`uint32`,O);for(let[t,n,r]of[[`segmentizeParameters`,o.segmentizeParameters,4],[`samplingParameters`,o.samplingParameters,12]])l(n,[`float32`],p,t),e(s,n.length>=r,`${t} must hold at least ${r} float32 rows`);let k=o.maximumPieceCount??1024;c(s,`maximumPieceCount`,k,1,Math.min(re,Math.floor(4294967295/o.positions.length))),u(s,this.estimatedCommandNodeCount),l(b.positions,[`float32x2`],p,`output.positions`);let A=b.positions.length;c(s,`output.positions.length`,A,1,U),W(p,`output.lineOffsets`,b.lineOffsets,`uint32`,O+1);for(let e of[`elevations`,`segmentGrades`])W(p,`output.${e}`,b[e],`float32`,A);for(let e of[`validity`,`sourceEdgeRows`])W(p,`output.${e}`,b[e],`uint32`,A);for(let e of[`horizontalLength`,`length3D`,`ascent`,`descent`,`grade`,`forwardCosts`,`reverseCosts`])W(p,`output.${e}`,b[e],`float32`,O);for(let e of[`lineValidity`,`sourceFeatureRows`,`sourcePartRows`])W(p,`output.${e}`,b[e],`uint32`,O);for(let e of H)W(p,`output.status.${e}`,v[e],`uint32`,1);e(s,o.edgeParts===void 0==(b.weights===void 0),`edgeParts and output.weights must be supplied together`),o.edgeParts&&b.weights&&(l(o.edgeParts,[`uint32x2`],p,`edgeParts`),c(s,`edgeParts.length`,o.edgeParts.length,0,U),W(p,`output.weights`,b.weights,`float32`,o.edgeParts.length));let j=G(b);g(s,j),d(s,j,{...h(S,`elevation`),positions:o.positions,lineOffsets:o.lineOffsets,sourceFeatureRows:o.sourceFeatureRows,edgeParts:o.edgeParts,samplingParameters:o.samplingParameters,segmentizeParameters:o.segmentizeParameters});let{count:M,requiredCount:N,vertexCount:P,requiredVertexCount:F,overflow:I,approximation:L}=v;this.segmentize=new f({id:`${s}-internal-segmentize`,positions:o.positions,lineOffsets:o.lineOffsets,spatialContext:this.spatialContext,closedLines:o.closedLines,maximumPieceCount:k,parameters:o.segmentizeParameters,output:{positions:b.positions,lineOffsets:b.lineOffsets,sourceLineIndices:b.sourcePartRows,sourceRows:b.sourceEdgeRows,status:{count:M,requiredCount:N,vertexCount:P,requiredVertexCount:F,overflow:I,approximation:L}}}),this.sampling=new y({id:`${s}-internal-sampling`,grid:C,values:S,positions:b.positions,pointCount:v.vertexCount,parameters:o.samplingParameters,output:{values:b.elevations,validity:b.validity}})}getCommandNodes(e){let{id:t,props:n}=this;o(e.device,t,`largest scratch column`,Float32Array.BYTES_PER_ELEMENT*Math.max(n.positions.length,n.output.positions.length,n.lineOffsets.length-1,n.grid.width*n.grid.height),`reduce source vertices, output vertex capacity, part count, or grid dimensions`);let{edgeParts:r,output:i}=n;return a(e,t,{...G(i),positions:n.positions,lineOffsets:n.lineOffsets,sourceFeatureRows:n.sourceFeatureRows,edgeParts:r,segmentizeParameters:n.segmentizeParameters,samplingParameters:n.samplingParameters}),m(e,t,[n.elevation],n.grid),v(e,t,[i.positions,i.status.vertexCount,n.samplingParameters,i.elevations,i.validity]),[...this.segmentize.getCommandNodes(e),...ee(e,t,n,this.segmentize.maximumPieceCount),...this.sampling.getCommandNodes(e),...ne(e,t,n),...r&&r.length>0&&i.weights?[w(e,{id:`${t}-csr-weights`,operation:`GPUTerrainEdgeCosts`,invocationCount:r.length,bindings:[C(`edgeParts`,r),{name:`forwardCosts`,view:i.forwardCosts,type:`u32`,access:`read`},{name:`reverseCosts`,view:i.reverseCosts,type:`u32`,access:`read`},{name:`weights`,view:i.weights,type:`u32`,access:`read_write`}],declarations:`const PART_COUNT: u32 = ${i.forwardCosts.length}u;`,body:`
let part = edgeParts[edgePartsOffset + 2u * index];
let direction = edgeParts[edgePartsOffset + 2u * index + 1u];
// Copy packed float32 bits so the unavailable-cost infinity is never a WGSL float constant.
var cost = 0x7f800000u;
if (part < PART_COUNT && direction <= 1u) {
  cost = select(forwardCosts[forwardCostsOffset + part], reverseCosts[reverseCostsOffset + part], direction == 1u);
}
weights[weightsOffset + index] = cost;`})]:[]]}};function W(e,t,n,r,i){l(n,[r],e,t),s(e.id,t,n,i)}function G(e){let{status:t,weights:n,...r}=e;return{...n&&{"output.weights":n},...Object.fromEntries(Object.entries(r).map(([e,t])=>[`output.${e}`,t])),...Object.fromEntries(H.map(e=>[`output.status.${e}`,t[e]]))}}var K={width:12,height:8,affine:[1,0,0,0,-1,8],pixelInterpretation:`area`},q=[.06,.36,.94,.94],oe=[.1,.14,.9,.32],J=[0,4],Y=[1.5,1.5],X=[5.5,2.5],Z=[10.5,6.5];function Q(e,t){let[n,r,i,a]=q;return[(n+e[0]/K.width*(i-n))*t,r+e[1]/K.height*(a-r)]}function $(e,t){return Math.max(.5,Math.min(t-.5,Math.round(e*4)/4))}function se(e){return e===void 0?`…`:Number.isFinite(e)?`${e.toFixed(1)} s`:`blocked`}var ce=P({parameters:F,caption:`The chart plots sampled height over ground distance. Coral dots mark gaps in the synthetic ramp.`,createInputs:({world:e})=>{let t=K.width*K.height,n=Float32Array.from({length:t},(e,t)=>t%K.width/4+(K.height-1-Math.floor(t/K.width))/8),r=new Uint32Array(t).fill(1),i=5*K.width+7;r[i]=0;let a=n.slice();return a[i]=NaN,{world:e,elevations:n,validity:r,rasterDisplay:a,end:[...Z]}},build(e,t){let n=e.allocate(`line-positions`,`float32x2`,3),r=e.upload(`line-offsets`,`uint32`,Uint32Array.of(0,3)),i=e.allocate(`segmentize`,`float32`,4),a=e.allocate(`sampling`,`float32`,12),o=e.upload(`raster-display`,`float32`,t.rasterDisplay),s=e.allocate(`profile-positions`,`float32x2`,64),c=e.allocate(`profile-elevations`,`float32`,64),l=e.allocate(`forward-costs`,`float32`,1),u=e.allocate(`reverse-costs`,`float32`,1),d=e.allocate(`csr-weights`,`float32`,2),f=e.allocate(`vertex-count`,`uint32`,1),m=t=>e.allocate(t,`uint32`,1).view,h=t=>e.allocate(t,`float32`,1).view,g=new ae({positions:n.view,lineOffsets:r.view,edgeParts:e.upload(`csr-part-direction`,`uint32x2`,Uint32Array.of(0,0,0,1)).view,grid:K,elevation:{id:`ramp`,format:`float32`,storage:{kind:`buffer`,values:e.upload(`ramp`,`float32`,t.elevations).view},validity:e.upload(`ramp-validity`,`uint32`,t.validity).view},segmentizeParameters:i.view,samplingParameters:a.view,output:{positions:s.view,lineOffsets:e.allocate(`profile-offsets`,`uint32`,2).view,elevations:c.view,validity:e.allocate(`sample-validity`,`uint32`,64).view,sourceEdgeRows:e.allocate(`source-edge-rows`,`uint32`,64).view,segmentGrades:e.allocate(`leg-grades`,`float32`,64).view,sourcePartRows:m(`source-part-row`),sourceFeatureRows:m(`source-feature-row`),horizontalLength:h(`horizontal-length`),length3D:h(`length-3d`),ascent:h(`ascent`),descent:h(`descent`),grade:h(`grade`),lineValidity:m(`line-validity`),forwardCosts:l.view,reverseCosts:u.view,weights:d.view,status:{count:m(`count`),requiredCount:m(`required-count`),vertexCount:f.view,requiredVertexCount:m(`required-vertex-count`),overflow:m(`overflow`),approximation:m(`approximation`),unresolvedCount:m(`unresolved-count`),complete:m(`complete`)}}});return e.graph.add(g),{outputs:{rasterDisplay:o,profile:s,elevations:c,vertexCount:f,weights:d},update(e){n.write(Float32Array.of(...Y,...X,...t.end)),i.write(p({maximumSegmentLength:e.maximumSegmentLength})),a.write(b({method:e.method===1?`bilinear`:`nearest`},K))}}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let[i,a,o]=await Promise.all([n(t.vertexCount),n(t.profile),n(t.elevations)]),s=new Uint32Array(i.buffer,i.byteOffset,1)[0];if(s===0)return;let c=new Float32Array(a.buffer,a.byteOffset,2*s),l=new Float32Array(o.buffer,o.byteOffset,s),u=new Float32Array(s),d=new Float32Array(2*s),f=[];for(let t=0;t<s;t++){let n=c[2*t],r=c[2*t+1],i=Q([n,r],e.world.width);d.set(i,2*t),Number.isFinite(l[t])||f.push(...i),t>0&&(u[t]=u[t-1]+Math.hypot(n-c[2*t-2],r-c[2*t-1]))}return{positions:r(`map-samples`,`float32x2`,d),stations:r(`profile-stations`,`float32`,u),elevations:r(`profile-chart-elevations`,`float32`,l),missing:f.length?r(`missing-samples`,`float32x2`,Float32Array.from(f)):void 0}},interaction:{kind:`drag`,hint:`drag the endpoint`,rest:({world:e,toUnit:t})=>t(Q(Z,e.width)),resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let[a,o,s,c]=q,l=[$((e.x/r.width-a)/(s-a)*K.width,K.width),$((e.y-o)/(c-o)*K.height,K.height)],u=l[0]!==t.end[0]||l[1]!==t.end[1];t.end=l;let d=Q(l,r.width),f=i(n.weights)?.[0],p=i(n.weights)?.[1];return{rerun:u,glyphs:[{shape:`polyline`,points:[...Q(Y,r.width),...Q(X,r.width),...d]},{shape:`crosshair`,at:d}],readout:u?`Measuring walking times…`:`Forward ${se(f)} · reverse ${se(p)}`}}},draw:({outputs:e,extra:t,theme:n})=>{let r=[{layer:`raster`,context:!0,values:e.rasterDisplay,columns:K.width,rows:K.height,range:J,panel:q}];return t&&(r.push({layer:`dots`,positions:t.positions,values:t.elevations,range:J,radius:7},{layer:`chart`,kind:`scatter`,values:t.elevations,xValues:t.stations,xRange:[0,13],range:J,panel:oe,radius:6,color:[...n.categories[0],1]}),t.missing&&r.push({layer:`dots`,positions:t.missing,radius:7,color:[1,.36,.32,1]})),r}});export{ce as default};