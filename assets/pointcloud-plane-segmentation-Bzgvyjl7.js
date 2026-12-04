import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,s as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as i,c as a,i as o,l as s,n as c,o as l,r as u,s as d,t as f}from"./plane-segmentation-parameters-CyuZJLFO.js";import{b as p}from"./spatial-context-DmS4L1rK.js";import{d as m,n as h}from"./construction-snapshot-DoJVhTks.js";import{a as g,i as _,s as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as y,D as b,M as x,N as S,_ as C,j as w,v as T,w as E}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as D}from"./exact-float32-product-wgsl-xcsNQi7t.js";import{n as O}from"./philox-random-CF1QEW4n.js";import{n as k}from"./uint64-wgsl-j3I60ZlC.js";import{p as A,r as j}from"./wgsl-common-BKrfDSni.js";import{t as M}from"./gpu-reduction-3lRYdrui.js";import{t as N}from"./gpu-scan-DYqXBYCv.js";import{n as P}from"./define-run-CmSjKmXo.js";import{a as F}from"./pointer-overlay-BrluZLp7.js";import{fh as I}from"./entry-preview-BpX85BBF.js";var L=`
${A}
const MINIMUM_SCALE: f32 = ${r(i)};
const MAXIMUM_COORDINATE: f32 = ${r(o)};
const MAXIMUM_DISTANCE_THRESHOLD: f32 = ${r(f)};
const MISSING_PROPOSAL: u32 = 0xffffffffu;

fn readDistanceThreshold() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 1u]);
}

fn readNormalSineSquared() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 2u]);
}

fn parametersAreValid() -> bool {
  let distanceThreshold = readDistanceThreshold();
  let normalSineSquared = readNormalSineSquared();
  return isFiniteValue(distanceThreshold) && distanceThreshold >= MINIMUM_SCALE &&
    distanceThreshold <= MAXIMUM_DISTANCE_THRESHOLD && isFiniteValue(normalSineSquared) &&
    normalSineSquared >= 0.0 && normalSineSquared <= 1.0;
}
`;function R(e,t,n){return`
${L}

struct PlaneRow {
  position: vec3f,
  normal: vec3f,
  eligible: bool,
}

fn planeMaximumComponent(vector: vec3f) -> f32 {
  let magnitude = abs(vector);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn planeVectorIsFinite(vector: vec3f) -> bool {
  return isFiniteValue(vector.x) && isFiniteValue(vector.y) && isFiniteValue(vector.z);
}

${t?`
fn getPlaneDirectionRatios(vector: vec3f, scale: f32) -> vec3f {
  // The dominant component is exactly ±1, even if division uses a rounded reciprocal.
  return select(vector / scale, sign(vector), abs(vector) == vec3f(scale));
}
`:``}

fn readPlaneRow(row: u32) -> PlaneRow {
  var result: PlaneRow;
  ${e?`if (mask[maskOffset + row] == 0u) { return result; }`:``}
  ${n?`if (normalStatus[normalStatusOffset + row] != 0u) { return result; }`:``}
  let positionBase = positionsOffset + row * 3u;
  result.position = vec3f(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
  if (!planeVectorIsFinite(result.position) || planeMaximumComponent(result.position) > MAXIMUM_COORDINATE) {
    return result;
  }
  ${t?`
  let normalBase = normalsOffset + row * 3u;
  let suppliedNormal = vec3f(normals[normalBase], normals[normalBase + 1u], normals[normalBase + 2u]);
  if (!planeVectorIsFinite(suppliedNormal)) { return result; }
  let normalScale = planeMaximumComponent(suppliedNormal);
  if (normalScale < MINIMUM_SCALE || normalScale > MAXIMUM_COORDINATE) { return result; }
  result.normal = suppliedNormal;
  `:``}
  result.eligible = true;
  return result;
}
`}var z=`
struct PlaneProposal {
  normal: vec3f,
  anchor: vec3f,
  areaDirection: vec3f,
}

fn planeIsUsable(plane: PlaneProposal) -> bool {
  return any(plane.normal != vec3f(0.0));
}
`,B=`
${z}

fn readPlaneProposal(proposal: u32) -> PlaneProposal {
  let base = proposalsOffset + proposal * 9u;
  return PlaneProposal(
    vec3f(proposals[base], proposals[base + 1u], proposals[base + 2u]),
    vec3f(proposals[base + 3u], proposals[base + 4u], proposals[base + 5u]),
    vec3f(proposals[base + 6u], proposals[base + 7u], proposals[base + 8u])
  );
}
`,V=`
${O}
${z}

fn drawPlaneRows(proposal: u32) -> vec3u {
  let key = vec2u(parameters[parametersOffset], POINT_COUNT);
  let bounds = vec3u(POINT_COUNT, POINT_COUNT - 1u, POINT_COUNT - 2u);
  var ranks = bounds;
  // Retain the initial address and retry each rejected lane independently within this proposal.
  for (var retry = 0u; retry < 4u; retry++) {
    let randomWords = philox4x32(vec4u(proposal, 1u, retry, ${l}u), key);
    for (var lane = 0u; lane < 3u; lane++) {
      if (ranks[lane] == bounds[lane]) {
        ranks[lane] = philoxBelow(randomWords[lane], bounds[lane]);
      }
    }
    if (all(ranks < bounds)) { break; }
  }
  if (any(ranks >= bounds)) { return vec3u(POINT_COUNT); }
  let firstRow = ranks.x;
  let secondRank = ranks.y;
  let secondRow = secondRank + select(0u, 1u, secondRank >= firstRow);
  let lowerRow = min(firstRow, secondRow);
  let upperRow = max(firstRow, secondRow);
  let thirdRank = ranks.z;
  let afterLower = thirdRank + select(0u, 1u, thirdRank >= lowerRow);
  let thirdRow = afterLower + select(0u, 1u, afterLower >= upperRow);
  // Sort the distinct rows so a triangle's anchor and orientation do not depend on draw order.
  return vec3u(min(lowerRow, thirdRow), clamp(thirdRow, lowerRow, upperRow), max(upperRow, thirdRow));
}

fn generatePlaneProposal(proposal: u32) -> PlaneProposal {
  var result: PlaneProposal;
  if (!parametersAreValid()) { return result; }
  let rows = drawPlaneRows(proposal);
  if (rows.x == POINT_COUNT) { return result; }
  let firstRow = readPlaneRow(rows.x);
  let secondRow = readPlaneRow(rows.y);
  let thirdRow = readPlaneRow(rows.z);
  if (!firstRow.eligible || !secondRow.eligible || !thirdRow.eligible) { return result; }
  let firstEdge = secondRow.position - firstRow.position;
  let secondEdge = thirdRow.position - firstRow.position;
  let thirdEdge = thirdRow.position - secondRow.position;
  let edgeScale = max(
    planeMaximumComponent(firstEdge),
    max(planeMaximumComponent(secondEdge), planeMaximumComponent(thirdEdge))
  );
  if (edgeScale < MINIMUM_SCALE) { return result; }
  let areaVector = cross(firstEdge / edgeScale, secondEdge / edgeScale);
  let areaSquared = dot(areaVector, areaVector);
  // Twice the area must exceed 1e-6 times the square of the largest edge component.
  if (areaSquared <= 1e-12) { return result; }
  var normal = areaVector * inverseSqrt(areaSquared);
  let magnitude = abs(normal);
  var leadingComponent = normal.x;
  if (magnitude.y > magnitude.x && magnitude.y >= magnitude.z) {
    leadingComponent = normal.y;
  } else if (magnitude.z > max(magnitude.x, magnitude.y)) {
    leadingComponent = normal.z;
  }
  normal = select(normal, -normal, leadingComponent < 0.0);
  result.normal = normal;
  result.anchor = firstRow.position;
  result.areaDirection = areaVector;
  return result;
}
`;function H(e){return`
${e?`
${k}
${D(14)}

// Make the finite product's significand odd so equality ignores how the input powers of two
// were distributed. The exponent fits well below the bit reserved for the product sign.
fn getPlaneDirectionProduct(first: f32, second: f32) -> vec3u {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let firstSignificand = getExactFloat32Significand(firstBits);
  let secondSignificand = getExactFloat32Significand(secondBits);
  if (firstSignificand == 0u || secondSignificand == 0u) { return vec3u(0u); }
  let firstTrailingZeros = countTrailingZeros(firstSignificand);
  let secondTrailingZeros = countTrailingZeros(secondSignificand);
  let product = multiplyUint32Wide(
    firstSignificand >> firstTrailingZeros, secondSignificand >> secondTrailingZeros
  );
  let exponent = getExactFloat32Shift(firstBits) + getExactFloat32Shift(secondBits) +
    firstTrailingZeros + secondTrailingZeros;
  return vec3u(product, exponent | ((firstBits ^ secondBits) & 0x80000000u));
}

fn planeDirectionsAreParallel(area: vec3f, rowNormal: vec3f) -> bool {
  return all(getPlaneDirectionProduct(area.y, rowNormal.z) == getPlaneDirectionProduct(area.z, rowNormal.y)) &&
    all(getPlaneDirectionProduct(area.z, rowNormal.x) == getPlaneDirectionProduct(area.x, rowNormal.z)) &&
    all(getPlaneDirectionProduct(area.x, rowNormal.y) == getPlaneDirectionProduct(area.y, rowNormal.x));
}

fn planeNormalAgrees(plane: PlaneProposal, rowNormal: vec3f) -> bool {
  let sineSquared = readNormalSineSquared();
  if (sineSquared == 1.0) { return true; }
  if (sineSquared == 0.0) {
    return planeDirectionsAreParallel(plane.areaDirection, rowNormal);
  }
  let rowDirection = getPlaneDirectionRatios(rowNormal, planeMaximumComponent(rowNormal));
  let planeNormal = plane.normal;
  let crossDirection = cross(planeNormal, rowDirection);
  return dot(crossDirection, crossDirection) <=
    sineSquared * dot(planeNormal, planeNormal) * dot(rowDirection, rowDirection);
}
`:``}

fn getPlaneResidual(plane: PlaneProposal, row: PlaneRow) -> f32 {
  if (!row.eligible) { return -1.0; }
  let orthogonalDistance = abs(dot(plane.normal, row.position - plane.anchor));
  let distanceThreshold = readDistanceThreshold();
  if (orthogonalDistance > distanceThreshold) { return -1.0; }
  ${e?`if (!planeNormalAgrees(plane, row.normal)) { return -1.0; }`:``}
  return min(1.0, orthogonalDistance / distanceThreshold);
}
`}function U(e=!1){return`
const SCORE_GROUP_SIZE: u32 = 64u;
var<workgroup> tileSupport: array<u32, SCORE_GROUP_SIZE>;
var<workgroup> tileSquaredError: array<f32, SCORE_GROUP_SIZE>;
${e?`var<workgroup> tileMembership: array<vec2u, SCORE_GROUP_SIZE>;`:``}

fn reducePlaneTile(lane: u32, support: u32, squaredError: f32) {
  tileSupport[lane] = support;
  tileSquaredError[lane] = squaredError;
  ${e?`
  let memberBit = support << (lane % 32u);
  tileMembership[lane] = select(vec2u(0u, memberBit), vec2u(memberBit, 0u), lane < 32u);
  `:``}
  workgroupBarrier();
  for (var stride = SCORE_GROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      tileSupport[lane] += tileSupport[lane + stride];
      tileSquaredError[lane] += tileSquaredError[lane + stride];
      ${e?`tileMembership[lane] |= tileMembership[lane + stride];`:``}
    }
    workgroupBarrier();
  }
}

fn writePlaneTile(tile: u32) {
  let base = nextScoresOffset + tile * 2u;
  nextScores[base] = tileSupport[0];
  nextScores[base + 1u] = bitcast<u32>(tileSquaredError[0]);
  ${e?`
  let membershipBase = membershipsOffset + tile * 2u;
  memberships[membershipBase] = tileMembership[0].x;
  memberships[membershipBase + 1u] = tileMembership[0].y;
  `:``}
}
`}function W(e){return Math.ceil(e/64)}function G(e,r,i,a,o){let{positions:s,mask:c,normals:l,normalStatus:d,output:f}=i,{coefficients:p,anchor:h,rootMeanSquareError:g,sourceRows:_,validity:y,status:b}=f,x=s.length,S=x>=3,C=`${r}-internal`,w=[],T=m(e,`${C}-state`,`uint32`,2),E=t,D=(e,t)=>E(e,t,`read_write`),O=(t,i)=>{w.push(n(e,{...i,id:`${r}-${t}`,operation:r}))},k=[D(`state`,T),D(`coefficients`,p),D(`anchor`,h),D(`rootMeanSquareError`,g)],A=`
    let missing = getNaN();
    var planeCoefficients = vec4f(missing);
    var planeAnchor = vec3f(missing);
    var error = missing;
    var outcome = ${u.degenerate}u;
    var chosenProposal = 0xffffffffu;
  `,P=`
    state[stateOffset] = chosenProposal;
    state[stateOffset + 1u] = outcome;
    coefficients[coefficientsOffset] = planeCoefficients.x;
    coefficients[coefficientsOffset + 1u] = planeCoefficients.y;
    coefficients[coefficientsOffset + 2u] = planeCoefficients.z;
    coefficients[coefficientsOffset + 3u] = planeCoefficients.w;
    anchor[anchorOffset] = planeAnchor.x;
    anchor[anchorOffset + 1u] = planeAnchor.y;
    anchor[anchorOffset + 2u] = planeAnchor.z;
    rootMeanSquareError[rootMeanSquareErrorOffset] = error;
  `,F,I;if(!S)O(`empty-plane`,{invocationCount:1,bindings:k,declarations:j,body:`${A}\n${P}`});else{let t=v(e,`${C}-parameters`,o);w.push(...t.nodes);let n=E(`parameters`,t.parameters),r=[n,E(`positions`,s),...c?[E(`mask`,c)]:[],...l?[E(`normals`,l)]:[],...d?[E(`normalStatus`,d)]:[]],i=`
      const POINT_COUNT: u32 = ${x}u;
      ${R(!!c,!!l,!!d)}
    `,f=`
      ${i}
      ${B}
      ${H(!!l)}
    `,p=m(e,`${C}-proposals`,`float32`,a*9),h=E(`proposals`,p);O(`propose`,{invocationCount:a,bindings:[...r,D(`proposals`,p)],declarations:`${i}\n${V}`,body:`
        let proposal = generatePlaneProposal(index);
        let base = proposalsOffset + index * 9u;
        proposals[base] = proposal.normal.x;
        proposals[base + 1u] = proposal.normal.y;
        proposals[base + 2u] = proposal.normal.z;
        proposals[base + 3u] = proposal.anchor.x;
        proposals[base + 4u] = proposal.anchor.y;
        proposals[base + 5u] = proposal.anchor.z;
        proposals[base + 6u] = proposal.areaDirection.x;
        proposals[base + 7u] = proposal.areaDirection.y;
        proposals[base + 8u] = proposal.areaDirection.z;
      `});let g=W(x),y=g,b=t=>m(e,`${C}-scores-${t}`,`uint32`,a*t*2),S=b(y),z=a*y,G=m(e,`${C}-proposal-memberships`,`uint32`,z*2);for(O(`score`,{invocationCount:z*64,workgroupSize:64,guardIndex:!1,bindings:[...r,h,D(`nextScores`,S),D(`memberships`,G)],declarations:`${f}\n${U(!0)}`,body:`
        if (workgroupIndex >= ${z}u) { return; }
        let proposal = readPlaneProposal(workgroupIndex / ${y}u);
        let row = (workgroupIndex % ${y}u) * SCORE_GROUP_SIZE + localInvocationIndex;
        var residual = -1.0;
        if (row < POINT_COUNT && planeIsUsable(proposal)) {
          residual = getPlaneResidual(proposal, readPlaneRow(row));
        }
        let accepted = max(residual, 0.0);
        reducePlaneTile(localInvocationIndex, select(0u, 1u, residual >= 0.0), accepted * accepted);
        if (localInvocationIndex == 0u) { writePlaneTile(workgroupIndex); }
      `});y>1;){let e=W(y),t=b(e),n=a*e;O(`fold-${e}`,{invocationCount:n*64,workgroupSize:64,guardIndex:!1,bindings:[E(`previousScores`,S),D(`nextScores`,t)],declarations:U(),body:`
          if (workgroupIndex >= ${n}u) { return; }
          let proposal = workgroupIndex / ${e}u;
          let tile = (workgroupIndex % ${e}u) * SCORE_GROUP_SIZE + localInvocationIndex;
          var support = 0u;
          var squaredError = 0.0;
          if (tile < ${y}u) {
            let base = previousScoresOffset + (proposal * ${y}u + tile) * 2u;
            support = previousScores[base];
            squaredError = bitcast<f32>(previousScores[base + 1u]);
          }
          reducePlaneTile(localInvocationIndex, support, squaredError);
          if (localInvocationIndex == 0u) { writePlaneTile(workgroupIndex); }
        `}),S=t,y=e}let K=E(`scores`,S),q=m(e,`${C}-rank-keys`,`uint32`,a),J=(t,n)=>{let r=m(e,`${C}-${t}`,`uint32`,1);return w.push(...new M({id:`${C}-reduce-${t}`,input:q,operation:n,output:r}).getCommandNodes(e)),r};O(`rank-support`,{invocationCount:a,bindings:[K,h,D(`rankKeys`,q)],declarations:B,body:`
        let support = scores[scoresOffset + index * 2u];
        rankKeys[rankKeysOffset + index] = select(0u, support + 1u, planeIsUsable(readPlaneProposal(index)));
      `}),O(`rank-error`,{invocationCount:a,bindings:[K,E(`bestSupport`,J(`best-support`,`max`)),D(`rankKeys`,q)],body:`
        let key = rankKeys[rankKeysOffset + index];
        // Nonnegative finite float32 residual sums sort numerically as unsigned words.
        let errorWord = scores[scoresOffset + index * 2u + 1u];
        rankKeys[rankKeysOffset + index] = select(0xffffffffu, errorWord, key != 0u && key == bestSupport[bestSupportOffset]);
      `}),O(`rank-proposal`,{invocationCount:a,bindings:[E(`bestError`,J(`best-error`,`min`)),D(`rankKeys`,q)],body:`
        let key = rankKeys[rankKeysOffset + index];
        rankKeys[rankKeysOffset + index] = select(0xffffffffu, index, key != 0xffffffffu && key == bestError[bestErrorOffset]);
      `}),O(`publish-plane`,{invocationCount:1,bindings:[n,K,h,E(`winner`,J(`first-proposal`,`min`)),...k],declarations:`${j}\n${L}\n${B}`,body:`
        ${A}
        let bestProposal = winner[winnerOffset];
        if (!parametersAreValid()) {
          outcome = ${u.invalidParameters}u;
        } else if (bestProposal != MISSING_PROPOSAL) {
          let scoreBase = scoresOffset + bestProposal * 2u;
          let support = scores[scoreBase];
          outcome = ${u.insufficientSupport}u;
          if (support >= 3u) {
            let plane = readPlaneProposal(bestProposal);
            let errorSum = bitcast<f32>(scores[scoreBase + 1u]);
            planeAnchor = plane.anchor;
            planeCoefficients = vec4f(plane.normal, -dot(plane.normal, plane.anchor));
            error = sqrt(min(1.0, errorSum / f32(support))) * readDistanceThreshold();
            outcome = ${u.valid}u;
            chosenProposal = bestProposal;
          }
        }
        ${P}
      `}),F=m(e,`${C}-inlier-flags`,`uint32`,x),I=m(e,`${C}-inlier-prefixes`,`uint32`,x),O(`classify-inliers`,{invocationCount:x,bindings:[E(`memberships`,G),E(`state`,T),D(`flags`,F)],body:`
        let proposal = state[stateOffset];
        var accepted = 0u;
        if (proposal != 0xffffffffu) {
          let word = membershipsOffset +
            proposal * ${g*2}u + index / 32u;
          accepted = (memberships[word] >> (index % 32u)) & 1u;
        }
        flags[flagsOffset + index] = accepted;
      `}),w.push(...new N({id:`${C}-scan-inliers`,input:F,output:I,mode:`exclusive`}).getCommandNodes(e)),_.length>0&&O(`scatter-inliers`,{invocationCount:x,bindings:[E(`flags`,F),E(`prefixes`,I),D(`sourceRows`,_)],body:`
          let destination = prefixes[prefixesOffset + index];
          if (flags[flagsOffset + index] != 0u && destination < ${_.length}u) {
            sourceRows[sourceRowsOffset + destination] = index;
          }
        `})}return O(`publish-cardinality`,{invocationCount:1,bindings:[E(`state`,T),...F&&I?[E(`flags`,F),E(`prefixes`,I)]:[],D(`count`,b.count),D(`requiredCount`,b.requiredCount),D(`overflow`,b.overflow),D(`validity`,y)],body:`
      let support = ${S?`prefixes[prefixesOffset + ${x-1}u] + flags[flagsOffset + ${x-1}u]`:`0u`};
      count[countOffset] = min(support, ${_.length}u);
      requiredCount[requiredCountOffset] = support;
      overflow[overflowOffset] = select(0u, 1u, support > ${_.length}u);
      validity[validityOffset] = select(0u, 1u, state[stateOffset + 1u] == ${u.valid}u);
    `}),O(`publish-iteration-status`,{invocationCount:1,bindings:[E(`state`,T),D(`code`,b.code),D(`iterationCount`,b.iterationCount),D(`converged`,b.converged),D(`iterationLimitReached`,b.iterationLimitReached),D(`approximation`,b.approximation)],body:`
      let outcome = state[stateOffset + 1u];
      let attempted = ${S?`outcome != ${u.invalidParameters}u`:`false`};
      code[codeOffset] = outcome;
      iterationCount[iterationCountOffset] = select(0u, ${a}u, attempted);
      converged[convergedOffset] = 0u;
      iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, attempted);
      approximation[approximationOffset] = select(0u, 1u, attempted);
    `}),w}var K=[`count`,`requiredCount`,`overflow`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`code`],q=class{id;spatialContext;estimatedCommandNodeCount=32;props;inputViews;outputViews;maximumIterations;perFrameParameters;constructor(t){let n=h(t,[`id`,`positions`,`mask`,`normals`,`normalStatus`,`spatialContext`,`maximumIterations`,`seed`,`distanceThreshold`,`maximumNormalAngleDegrees`,`parameters`,`output`]),{positions:r,mask:i,normals:a,normalStatus:o,parameters:l}=n,u=n.id??`gpu-pointcloud-plane-segmentation`;this.id=u,this.spatialContext=p(u,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),e(u,n.output&&typeof n.output==`object`,`output must be a record of caller-owned views`);let f=h(n.output,[`sourceRows`,`coefficients`,`anchor`,`rootMeanSquareError`,`validity`,`status`]);e(u,f.status&&typeof f.status==`object`,`output.status must be a record of caller-owned uint32 scalar views`),x(u,f.status,K,e=>`output.status.${String(e)} is unsupported`);let m=h(f.status,K),g=Object.freeze({...f,status:m}),v={id:u,contributor:d};w(r,[`float32x3`],v,`positions`),C(u,`positions.length`,r.length,0,c,`GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS`),e(u,o===void 0||a!==void 0,`normalStatus requires normals`),e(u,n.maximumNormalAngleDegrees===void 0||a!==void 0,`maximumNormalAngleDegrees requires normals`),i!==void 0&&(w(i,[`uint32`],v,`mask`),S(u,`mask`,i,r.length)),a!==void 0&&(w(a,[`float32x3`],v,`normals`),S(u,`normals`,a,r.length)),o!==void 0&&(w(o,[`uint32`],v,`normalStatus`),S(u,`normalStatus`,o,r.length)),l!==void 0&&(w(l,[`uint32`],v,`parameters`),S(u,`parameters`,l,3)),w(g.sourceRows,[`uint32`],v,`output.sourceRows`),C(u,`output.sourceRows.length`,g.sourceRows.length,0,c,`GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS`),w(g.coefficients,[`float32x4`],v,`output.coefficients`),S(u,`output.coefficients`,g.coefficients,1),w(g.anchor,[`float32x3`],v,`output.anchor`),S(u,`output.anchor`,g.anchor,1),w(g.rootMeanSquareError,[`float32`],v,`output.rootMeanSquareError`),S(u,`output.rootMeanSquareError`,g.rootMeanSquareError,1),w(g.validity,[`uint32`],v,`output.validity`),S(u,`output.validity`,g.validity,1);let y={"output.sourceRows":g.sourceRows,"output.coefficients":g.coefficients,"output.anchor":g.anchor,"output.rootMeanSquareError":g.rootMeanSquareError,"output.validity":g.validity};for(let e of K){let t=`output.status.${e}`;w(m[e],[`uint32`],v,t),S(u,t,m[e],1),y[t]=m[e]}let b={positions:r,mask:i,normals:a,normalStatus:o,parameters:l};E(u,y,b),_(u,y,{separateDispatches:!0}),_(u,{"output.coefficients":g.coefficients,"output.anchor":g.anchor,"output.rootMeanSquareError":g.rootMeanSquareError}),_(u,{"output.status.count":m.count,"output.status.requiredCount":m.requiredCount,"output.status.overflow":m.overflow,"output.validity":g.validity}),_(u,{"output.status.code":m.code,"output.status.iterationCount":m.iterationCount,"output.status.converged":m.converged,"output.status.iterationLimitReached":m.iterationLimitReached,"output.status.approximation":m.approximation}),this.inputViews=Object.freeze(b),this.outputViews=Object.freeze(y),this.maximumIterations=n.maximumIterations??128,C(u,`maximumIterations`,this.maximumIterations,1,256,`GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS`),T(u,this.estimatedCommandNodeCount);let D=s(u,n);this.perFrameParameters=l??D,this.props=Object.freeze({positions:r,mask:i,normals:a,normalStatus:o,output:g})}getCommandNodes(e){let t=this.props.positions.length,n=t>=3,{sourceRows:r}=this.props.output;if(b(this.id,e,[...Object.values(this.inputViews),...Object.values(this.outputViews)]),g(e,this.id,{...this.outputViews,"output.sourceRows":n&&r.length>0?r:void 0,...n?this.inputViews:{}}),n){let n=Uint32Array.BYTES_PER_ELEMENT,r=this.maximumIterations*W(t),i={"proposal storage":this.maximumIterations*9*n,"score tiles":r*2*n,"proposal memberships":r*2*n,"inlier flags and scan prefixes (each)":t*n};for(let[t,n]of Object.entries(i))y(e.device,this.id,t,n,`reduce positions.length or maximumIterations`)}return G(e,this.id,this.props,this.maximumIterations,this.perFrameParameters)}},J=P({parameters:I,caption:`Highlighted inliers in a synthetic roof, wall and outlier cloud.`,createInputs({world:e}){let t=[],n=[],r=[],i=(i,a,o,s)=>{t.push(i,a,o),n.push(-Math.sin(s),0,Math.cos(s)),r.push(e.width*(.43+.105*i+.045*a),.28+.11*a+.11*o)};for(let e=0;e<6;e++)for(let t=0;t<7;t++){let n=-2.4+t*.8,r=-1.75+e*.7,a=((3*t+5*e)%13-6)*.036,o=((2*t+3*e)%9-4)*Math.PI/28,s=(e+t)%2==0?0:Math.PI;i(n,r,2+n/2+a,Math.atan(.5)+o+s)}for(let e=0;e<4;e++)for(let t=0;t<4;t++)i(3.2,-1.5+t,.1+e*.67,Math.PI/2);return i(-3,-1,.4,0),i(-2.5,1.7,3.4,0),i(.5,-2,.4,0),{positions:Float32Array.from(t),normals:Float32Array.from(n),projected:Float32Array.from(r)}},build(e,r){let i=r.positions.length/3,o=e.upload(`positions`,`float32x3`,r.positions),s=e.upload(`normals`,`float32x3`,r.normals),c=e.upload(`projected-positions`,`float32x2`,r.projected),l=e.allocate(`parameters`,`uint32`,3),u=e.allocate(`source-rows`,`uint32`,i),d=e.allocate(`count`,`uint32`,1),f=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new q({positions:o.view,normals:s.view,parameters:l.view,output:{sourceRows:u.view,coefficients:e.allocate(`coefficients`,`float32x4`,1).view,anchor:e.allocate(`anchor`,`float32x3`,1).view,rootMeanSquareError:e.allocate(`root-mean-square-error`,`float32`,1).view,validity:f(`validity`),status:{count:d.view,requiredCount:f(`required-count`),overflow:f(`overflow`),iterationCount:f(`iteration-count`),converged:f(`converged`),iterationLimitReached:f(`iteration-limit-reached`),approximation:f(`approximation`),code:f(`code`)}}}));let p=e.allocate(`inlier-positions`,`float32x2`,i);return e.graph.add({getCommandNodes:e=>[n(e,{id:`project-plane-inliers`,operation:`PointCloudPlaneSegmentationDisplay`,invocationCount:i,bindings:[t(`centers`,c.view),t(`rows`,u.view),t(`rowCount`,d.view),t(`inlierCenters`,p.view,`read_write`)],body:`
let destination = inlierCentersOffset + index * 2u;
var center = vec2f(-10.0);
if (index < rowCount[rowCountOffset]) {
  let centerWord = centersOffset + rows[rowsOffset + index] * 2u;
  center = vec2f(centers[centerWord], centers[centerWord + 1u]);
}
inlierCenters[destination] = center.x;
inlierCenters[destination + 1u] = center.y;`})]}),{outputs:{centers:c,inlierCenters:p},update:e=>l.write(a({distanceThreshold:e.distanceThreshold,maximumNormalAngleDegrees:e.maximumNormalAngleDegrees}))}},interaction:F(I,{kind:`pad`,hint:`adjust plane tolerances`,x:`distanceThreshold`,y:`maximumNormalAngleDegrees`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`${e.distanceThreshold.toFixed(2)} m · ${e.maximumNormalAngleDegrees}°`})}),draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.centers,radius:3},{layer:`dots`,positions:e.inlierCenters,radius:4.5}]});export{J as default};