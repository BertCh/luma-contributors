import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a,s as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,D as c,N as l,O as u,P as d,_ as f,j as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as g,n as _,r as v,t as y}from"./splat-scene-BBLMb_cA.js";import{a as b,c as x,i as S,l as C,n as w,o as T,r as E,t as D}from"./splat-collision-query-kernels-DD-zYPzX.js";import{t as O}from"./gpu-reduction-3lRYdrui.js";import{t as k}from"./gpu-segmented-reduction-CKOHljCl.js";import{d as A,s as j,t as M}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as N}from"./gpu-bvh-Wy3tTKzy.js";import{n as P}from"./define-run-CmSjKmXo.js";import{B as F,V as I}from"./pointer-overlay-BrluZLp7.js";import{r as L}from"./graph-k_NDdRny.js";import{ar as R}from"./entry-preview-BpX85BBF.js";var z=`
const INDEX_COORDINATE_LIMIT: f32 = 0x1p30f;
const INDEX_RADIUS_FLOOR: f32 = 0x1p-20f;
const INDEX_RADIUS_CEILING: f32 = 0x1p30f;

fn isIndexCentreSupported(words: vec3u) -> bool {
  return all((words & vec3u(0x7fffffffu)) <= vec3u(bitcast<u32>(INDEX_COORDINATE_LIMIT)));
}

fn isIndexRadiusRangeSupported(lower: f32, upper: f32) -> bool {
  return lower >= INDEX_RADIUS_FLOOR && upper <= INDEX_RADIUS_CEILING;
}
`,B=`
${w}
${z}
${E(`Splat`,`preparedScene`)}
`,V=`
let base = preparedSceneOffset + index * COLLISION_SHAPE_WORD_COUNT;
let centreWords = readSplatGroup(base);
let centreBase = index * 3u;
let radiusBase = index * 2u;
// An inverted box leaves no leaf in the published BVH. A zero radius lower bound instead
// marks eligible geometry that must be checked by the original narrow phase.
var centreMinimum = vec3f(INDEX_COORDINATE_LIMIT);
var centreMaximum = -centreMinimum;
var radiusMinimum = vec2f(1.0);
var radiusMaximum = vec2f(0.0);
if (centreWords.w != 0u) {
  let centre = clamp(bitcast<vec3f>(centreWords.xyz),
    vec3f(-INDEX_COORDINATE_LIMIT), vec3f(INDEX_COORDINATE_LIMIT));
  centreMinimum = centre;
  centreMaximum = centre;
  radiusMinimum = vec2f(0.0);
  radiusMaximum = vec2f(INDEX_RADIUS_CEILING, 0.0);
  let sigmaWord = parameters[parametersOffset];
  let radiusWords = readSplatShape(base).radiusWords;
  // Each normal significand is in [1, 2). The exponent sum bounds the product exponent
  // to within one, so the following f32 multiplication cannot overflow or underflow.
  let exponentSums = vec3i(radiusWords >> vec3u(23u)) + vec3i(i32(sigmaWord >> 23u) - 254);
  if (isCollisionParametersValid(sigmaWord, parameters[parametersOffset + 1u]) &&
      isIndexCentreSupported(centreWords.xyz) && all(radiusWords >= vec3u(0x00800000u)) &&
      all(exponentSums >= vec3i(-21)) && all(exponentSums <= vec3i(30))) {
    // Products from two normal inputs bound the exact dyadic products used by contact.
    // The guard is much larger than a multiplication and endpoint rounding, and the
    // certification below admits only padded values far from overflow and underflow.
    let radii = bitcast<vec3f>(radiusWords) * bitcast<f32>(sigmaWord);
    let lower = min(radii.x, min(radii.y, radii.z)) * (1.0 - 0x1p-10f);
    let upper = max(radii.x, max(radii.y, radii.z)) * (1.0 + 0x1p-10f);
    if (isIndexRadiusRangeSupported(lower, upper)) {
      radiusMinimum.x = lower;
      radiusMaximum.x = upper;
    }
  }
}
for (var axis = 0u; axis < 3u; axis++) {
  centreMinima[centreMinimaOffset + centreBase + axis] = centreMinimum[axis];
  centreMaxima[centreMaximaOffset + centreBase + axis] = centreMaximum[axis];
}
radiusMinima[radiusMinimaOffset + radiusBase] = radiusMinimum.x;
radiusMinima[radiusMinimaOffset + radiusBase + 1u] = radiusMinimum.y;
radiusMaxima[radiusMaximaOffset + radiusBase] = radiusMaximum.x;
radiusMaxima[radiusMaximaOffset + radiusBase + 1u] = radiusMaximum.y;
`,H=`
${D}
${z}
${E(`Splat`,`preparedScene`)}
${E(`Query`,`preparedQueries`)}
override SCENE_COUNT: u32;
override INTERNAL_NODE_COUNT: u32;
override SUBTREE_COUNT: u32;
override QUERY_COUNT: u32;

const MAXIMUM_SEED_DEPTH: u32 = ${Math.log2(T)}u;
const MAXIMUM_SUBTREE_VISITS: u32 = 63u;
const WALK_WORDS: u32 = 4u;

fn readIndexMinimum(node: u32) -> vec3f {
  let base = centreMinimaOffset + node * 3u;
  return vec3f(centreMinima[base], centreMinima[base + 1u], centreMinima[base + 2u]);
}

fn readIndexMaximum(node: u32) -> vec3f {
  let base = centreMaximaOffset + node * 3u;
  return vec3f(centreMaxima[base], centreMaxima[base + 1u], centreMaxima[base + 2u]);
}

fn getIndexCentreGap(node: u32, centre: vec3f) -> f32 {
  // L-infinity distance from the centre to the box is a lower bound on Euclidean separation.
  let gap = max(readIndexMinimum(node) - centre, centre - readIndexMaximum(node));
  return max(0.0, largestCollisionComponent(gap));
}

fn canPruneCollisionBranch(
  node: u32, centre: vec3f, queryRadii: vec2f, sceneRadii: vec2f, best: u32
) -> bool {
  let minimumRadius = min(queryRadii.x, sceneRadii.x);
  let maximumRadius = max(queryRadii.y, sceneRadii.y);
  if (best == NO_CONTACT_SCORE || !isIndexRadiusRangeSupported(minimumRadius, maximumRadius) ||
      maximumRadius > 4.0 * minimumRadius) {
    return false;
  }
  // With this radius ratio, the narrow phase has finite nonzero polynomial coefficients for
  // nonzero separation and passes its coefficient guards. Its initial sample at s≈0.382
  // is > distance²/(8*maximumRadius²) after rounding, and each round retains the best sample.
  // Use a looser floor to cover centre subtraction, rounding and the sphere special case.
  // At floor > 2, the narrow phase's lower error bound is also above the contact threshold.
  let separation = getIndexCentreGap(node, centre) / (8.0 * maximumRadius);
  let scoreFloor = separation * separation;
  return scoreFloor > 2.0 && bitcast<u32>(scoreFloor) > best;
}
`,U=`
_ = SUBTREE_COUNT;
_ = QUERY_COUNT;
let queryBase = preparedQueriesOffset + index * COLLISION_SHAPE_WORD_COUNT;
let queryCentre = readQueryGroup(queryBase);
let sigmaWord = parameters[parametersOffset];
var score = NO_CONTACT_SCORE;
if (queryCentre.w != 0u && isCollisionParametersValid(sigmaWord, parameters[parametersOffset + 1u])) {
  let centre = clamp(bitcast<vec3f>(queryCentre.xyz),
    vec3f(-INDEX_COORDINATE_LIMIT), vec3f(INDEX_COORDINATE_LIMIT));
  var node = 0u;
  for (var depth = 0u; depth < MAXIMUM_SEED_DEPTH && node < INTERNAL_NODE_COUNT; depth++) {
    let left = 2u * node + 1u;
    let right = left + 1u;
    node = select(left, right, getIndexCentreGap(right, centre) < getIndexCentreGap(left, centre));
  }
  let sceneRow = node - INTERNAL_NODE_COUNT;
  if (sceneRow < SCENE_COUNT) {
    let sceneBase = preparedSceneOffset + sceneRow * COLLISION_SHAPE_WORD_COUNT;
    let sceneCentre = readSplatGroup(sceneBase);
    if (sceneCentre.w != 0u) {
      score = getCollisionContactScore(readQueryShape(queryBase), readSplatShape(sceneBase),
        queryCentre.xyz, sceneCentre.xyz, sigmaWord);
    }
  }
}
walkResults[walkResultsOffset + index] = score;
`;function W(e){return`
let queryRow = index / SUBTREE_COUNT;
let queryBase = preparedQueriesOffset + queryRow * COLLISION_SHAPE_WORD_COUNT;
let queryCentre = readQueryGroup(queryBase);
let sigmaWord = parameters[parametersOffset];
let parametersValid = isCollisionParametersValid(sigmaWord, parameters[parametersOffset + 1u]);
var score = NO_CONTACT_SCORE;
var sourceRow = 0xffffffffu;
var hits = 0u;
var unresolved = 0u;
if (queryCentre.w != 0u) {
  let query = readQueryShape(queryBase);
  let radii = bitcast<vec3f>(query.radiusWords);
  let queryRadii = vec2f(smallestCollisionComponent(radii), largestCollisionComponent(radii));
  let centre = clamp(bitcast<vec3f>(queryCentre.xyz),
    vec3f(-INDEX_COORDINATE_LIMIT), vec3f(INDEX_COORDINATE_LIMIT));
  let canPrune = parametersValid && isIndexCentreSupported(queryCentre.xyz);
  let seed = ${e?`walkResults[walkResultsOffset + queryRow]`:`NO_CONTACT_SCORE`};
  // A 32-leaf complete subtree has 63 nodes and needs at most six pending entries.
  var pending: array<u32, ${Math.log2(32)+1}>;
  pending[0] = SUBTREE_COUNT - 1u + index % SUBTREE_COUNT;
  var pendingCount = 1u;
  for (var visit = 0u; visit < MAXIMUM_SUBTREE_VISITS; visit++) {
    if (pendingCount == 0u) { break; }
    pendingCount--;
    let node = pending[pendingCount];
    let sceneRadii = vec2f(radiusMinima[radiusMinimaOffset + node * 2u],
      radiusMaxima[radiusMaximaOffset + node * 2u]);
    if (sceneRadii.x > sceneRadii.y) { continue; }
    if (canPrune && canPruneCollisionBranch(node, centre, queryRadii, sceneRadii, min(seed, score))) {
      continue;
    }
    if (node < INTERNAL_NODE_COUNT) {
      let left = 2u * node + 1u;
      let right = left + 1u;
      let rightFirst = getIndexCentreGap(right, centre) < getIndexCentreGap(left, centre);
      pending[pendingCount] = select(right, left, rightFirst);
      pending[pendingCount + 1u] = select(left, right, rightFirst);
      pendingCount += 2u;
      continue;
    }
    let sceneRow = node - INTERNAL_NODE_COUNT;
    if (sceneRow >= SCENE_COUNT) { continue; }
    let sceneBase = preparedSceneOffset + sceneRow * COLLISION_SHAPE_WORD_COUNT;
    let sceneCentre = readSplatGroup(sceneBase);
    var pairScore = NO_CONTACT_SCORE;
    if (parametersValid) {
      pairScore = getCollisionContactScore(query, readSplatShape(sceneBase), queryCentre.xyz,
        sceneCentre.xyz, sigmaWord);
    }
    if (pairScore == NO_CONTACT_SCORE) {
      unresolved++;
      continue;
    }
    if (bitcast<f32>(pairScore) - 1.0 <= ${S}) {
      hits++;
    }
    if (pairScore < score || (pairScore == score && sceneRow < sourceRow)) {
      score = pairScore;
      sourceRow = sceneRow;
    }
  }
}
let base = walkResultsOffset + QUERY_COUNT + index * WALK_WORDS;
walkResults[base] = score;
walkResults[base + 1u] = hits;
walkResults[base + 2u] = unresolved;
walkResults[base + 3u] = sourceRow;
`}function G(e,t,r,i,a,o,s,c){let{leafCapacity:l,subtreeCount:u}=C(i),d=K(e,`${t}-centre-bvh`,`float32x3`,i,l),f=K(e,`${t}-radius-bvh`,`float32x2`,i,l),p=[j(e,{id:`${t}-index-bounds`,operation:t,invocationCount:i,bindings:[A(`preparedScene`,o),{name:`parameters`,view:s,type:`u32`,access:`read`},A(`centreMinima`,d.minima,`read_write`),A(`centreMaxima`,d.maxima,`read_write`),A(`radiusMinima`,f.minima,`read_write`),A(`radiusMaxima`,f.maxima,`read_write`)],declarations:B,body:V}),...d.getCommandNodes(e),...f.getCommandNodes(e)],m=r*u,h=n(e,`${t}-walk-results`,`uint32`,r+m*4),g=[A(`preparedQueries`,a),A(`preparedScene`,o),{name:`parameters`,view:s,type:`u32`,access:`read`},A(`centreMinima`,d.nodeMinima),A(`centreMaxima`,d.nodeMaxima),A(`radiusMinima`,f.nodeMinima),A(`radiusMaxima`,f.nodeMaxima),A(`walkResults`,h,`read_write`)],_={SCENE_COUNT:i,INTERNAL_NODE_COUNT:d.internalNodeCount,SUBTREE_COUNT:u,QUERY_COUNT:r},v=u>1;v&&p.push(j(e,{id:`${t}-index-seed`,operation:t,invocationCount:r,workgroupSize:64,bindings:g,constants:_,declarations:H,body:U}));let{scores:y,hits:b,unresolved:x,sourceRows:S}=c;return p.push(j(e,{id:`${t}-index-walk`,operation:t,invocationCount:m,workgroupSize:64,bindings:g,constants:_,declarations:H,body:W(v)}),j(e,{id:`${t}-index-unpack`,operation:t,invocationCount:m,bindings:[A(`walkResults`,h),A(`scores`,y,`read_write`),A(`hits`,b,`read_write`),A(`unresolved`,x,`read_write`),...S?[A(`sourceRows`,S,`read_write`)]:[]],constants:{QUERY_COUNT:r},declarations:`override QUERY_COUNT: u32;`,body:`
        let base = walkResultsOffset + QUERY_COUNT + index * 4u;
        scores[scoresOffset + index] = walkResults[base];
        hits[hitsOffset + index] = walkResults[base + 1u];
        unresolved[unresolvedOffset + index] = walkResults[base + 2u];
        ${S?`sourceRows[sourceRowsOffset + index] = walkResults[base + 3u];`:``}
      `})),p}function K(e,t,r,i,a){let o=2*a-1,s=(i,a)=>r===`float32x2`?n(e,`${t}-${i}`,`float32x2`,a):n(e,`${t}-${i}`,`float32x3`,a);return new N({id:t,minima:s(`input-minima`,i),maxima:s(`input-maxima`,i),leafCapacity:a,nodeMinima:s(`node-minima`,o),nodeMaxima:s(`node-maxima`,o),nodeChildren:n(e,`${t}-node-children`,`uint32x2`,o),leafIds:n(e,`${t}-leaf-ids`,`uint32`,a),count:n(e,`${t}-count`,`uint32`,1),overflow:n(e,`${t}-overflow`,`uint32`,1)})}var q=16;function J(e,t,r,i,a,s,c,l,u){let{sceneCount:d,queryCount:f}=r,{invalidCount:p,unresolvedCount:m,overflow:h}=s.status,g=[],_=f+d,v=n(e,`${t}-invalid-flags`,`uint32`,_),y=n(e,`${t}-prepared-scene`,`uint32`,d*q),b=n(e,`${t}-prepared-queries`,`uint32`,f*q);d>0&&g.push(Y(e,t,`scene`,{positions:i.positions,radii:i.scales,rotations:i.rotations,opacities:i.opacities,mask:i.mask},y,v,0)),f>0&&g.push(Y(e,t,`queries`,a,b,v,d));let x,S;if(f>0){let{parameters:r,nodes:i}=o(e,`${t}-parameters`,c);g.push(...i),d>0&&(x=X(e,t,g,f,d,b,y,r,l,!!s.nearestSourceIds),S=n(e,`${t}-overflow-flags`,`uint32`,f)),g.push(re(e,t,b,r,s,x),ie(e,t,r,s,x?.hits,S)),s.nearestSourceIds&&g.push(ne(e,t,s.nearestSourceIds,s.validity,x?.sourceRows,u))}let C=[[`invalid-count`,v,p,`sum`],[`unresolved-count`,x?.unresolved,m,`sum`],[`overflow`,S,h,`max`]];for(let[n,r,i,a]of C){let o=`${t}-${n}`;r&&r.length>0?g.push(...new O({id:o,input:r,output:i,operation:a}).getCommandNodes(e)):g.push(M(e,{id:o,operation:t,view:i,type:`u32`,value:`0u`}))}return g}function Y(e,t,n,r,i,a,o){let{positions:s,radii:c,rotations:l,opacities:u,mask:d}=r;return j(e,{id:`${t}-prepare-${n}`,operation:t,invocationCount:s.length,bindings:[{name:`positions`,view:s,type:`u32`,access:`read`},{name:`radii`,view:c,type:`u32`,access:`read`},A(`rotations`,l),...u?[A(`opacities`,u)]:[],...d?[A(`sceneMask`,d)]:[],A(`prepared`,i,`read_write`),A(`invalidFlags`,a,`read_write`)],declarations:g+w+`
      fn storeShapeWordGroup(base: u32, value: vec4u) {
        prepared[base] = value.x;
        prepared[base + 1u] = value.y;
        prepared[base + 2u] = value.z;
        prepared[base + 3u] = value.w;
      }
    `,body:`
      let preparedBase = preparedOffset + index * COLLISION_SHAPE_WORD_COUNT;
      let invalidRow = invalidFlagsOffset + ${o}u + index;
      ${d?`
      if (sceneMask[sceneMaskOffset + index] == 0u) {
        storeShapeWordGroup(preparedBase, vec4u(0u));
        invalidFlags[invalidRow] = 0u;
        return;
      }
      `:``}
      let positionBase = positionsOffset + 3u * index;
      let radiiBase = radiiOffset + 3u * index;
      let rotationBase = rotationsOffset + 4u * index;
      let position = vec3u(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
      let axisRadii = vec3u(radii[radiiBase], radii[radiiBase + 1u], radii[radiiBase + 2u]);
      let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
        rotations[rotationBase + 2u], rotations[rotationBase + 3u]);
      // Keep centre and radius encodings out of float arithmetic. The shared validator
      // still applies its quaternion and opacity rules to the remaining inputs.
      let valid = all((position & vec3u(0x7fffffffu)) < vec3u(0x7f800000u)) &&
        all(axisRadii > vec3u(0u)) && all(axisRadii < vec3u(0x7f800000u)) &&
        isSplatRowValid(vec3f(0.0), vec3f(1.0), rotation,
          ${u?`opacities[opacitiesOffset + index]`:`1.0`});
      invalidFlags[invalidRow] = select(1u, 0u, valid);
      if (!valid) {
        storeShapeWordGroup(preparedBase, vec4u(0u));
        return;
      }
      let axes = getSplatRotationMatrix(rotation);
      storeShapeWordGroup(preparedBase, vec4u(position, 1u));
      storeShapeWordGroup(preparedBase + 4u, vec4u(bitcast<vec3u>(axes[0]), axisRadii.x));
      storeShapeWordGroup(preparedBase + 8u, vec4u(bitcast<vec3u>(axes[1]), axisRadii.y));
      storeShapeWordGroup(preparedBase + 12u, vec4u(bitcast<vec3u>(axes[2]), axisRadii.z));
    `})}function X(e,t,r,i,a,o,s,c,l,u){let d=l===`indexed`,f=d?C(a).subtreeCount:a,p=i*f,m=n(e,`${t}-pair-scores`,`uint32`,p),h=n(e,`${t}-pair-hits`,`uint32`,p),g=n(e,`${t}-pair-unresolved`,`uint32`,p),_=n(e,`${t}-segment-offsets`,`uint32`,i+1),v=n(e,`${t}-query-scores`,`uint32`,i),y=n(e,`${t}-query-hits`,`uint32`,i),b=n(e,`${t}-query-unresolved`,`uint32`,i),x=d&&u?n(e,`${t}-subtree-source-rows`,`uint32`,p):void 0,S={scores:m,hits:h,unresolved:g};r.push(j(e,{id:`${t}-segments`,operation:t,invocationCount:i+1,bindings:[A(`segments`,_,`read_write`)],constants:{PARTS_PER_QUERY:f},declarations:`override PARTS_PER_QUERY: u32;`,body:`segments[segmentsOffset + index] = PARTS_PER_QUERY * index;`})),d?r.push(...G(e,t,i,a,o,s,c,{...S,sourceRows:x})):r.push(ee(e,t,p,a,o,s,c,S));for(let[n,i,a,o]of[[`score`,m,v,`min`],[`hit`,h,y,`sum`],[`unresolved`,g,b,`sum`]])r.push(...new k({id:`${t}-reduce-query-${n}`,input:i,output:a,segmentOffsets:_,operation:o}).getCommandNodes(e));return{scores:v,hits:y,unresolved:b,sourceRows:u?te(e,t,r,f,_,v,m,x):void 0}}function ee(e,t,n,r,i,a,o,s){let{scores:c,hits:l,unresolved:u}=s;return j(e,{id:`${t}-test-pairs`,operation:t,invocationCount:n,workgroupSize:64,bindings:[A(`preparedQueries`,i),A(`preparedScene`,a),{name:`parameters`,view:o,type:`u32`,access:`read`},A(`pairScores`,c,`read_write`),A(`pairHits`,l,`read_write`),A(`pairUnresolved`,u,`read_write`)],constants:{SCENE_COUNT:r},declarations:D+`
        override SCENE_COUNT: u32;
        ${E(`Query`,`preparedQueries`)}
        ${E(`Splat`,`preparedScene`)}
      `,body:`
        let queryBase = preparedQueriesOffset + (index / SCENE_COUNT) * COLLISION_SHAPE_WORD_COUNT;
        let sceneBase = preparedSceneOffset + (index % SCENE_COUNT) * COLLISION_SHAPE_WORD_COUNT;
        let queryCentre = readQueryGroup(queryBase);
        let sceneCentre = readSplatGroup(sceneBase);
        let eligible = queryCentre.w != 0u && sceneCentre.w != 0u;
        var score = NO_CONTACT_SCORE;
        if (eligible) {
          let sigmaWord = parameters[parametersOffset];
          if (isCollisionParametersValid(sigmaWord, parameters[parametersOffset + 1u])) {
            score = getCollisionContactScore(readQueryShape(queryBase), readSplatShape(sceneBase),
              queryCentre.xyz, sceneCentre.xyz, sigmaWord);
          }
        }
        let collides = score != NO_CONTACT_SCORE &&
          bitcast<f32>(score) - 1.0 <= ${S};
        pairScores[pairScoresOffset + index] = score;
        pairHits[pairHitsOffset + index] = select(0u, 1u, collides);
        pairUnresolved[pairUnresolvedOffset + index] = select(0u, 1u, eligible && score == NO_CONTACT_SCORE);
      `})}function te(e,t,r,i,a,o,s,c){let l=n(e,`${t}-matching-rows`,`uint32`,s.length),u=n(e,`${t}-query-source-rows`,`uint32`,o.length);return r.push(j(e,{id:`${t}-match-score-rows`,operation:t,invocationCount:s.length,bindings:[A(`scores`,o),A(`partScores`,s),...c?[A(`partRows`,c)]:[],A(`matchingRows`,l,`read_write`)],constants:{PARTS_PER_QUERY:i},declarations:`
        override PARTS_PER_QUERY: u32;
        ${w}
      `,body:`
        let score = partScores[partScoresOffset + index];
        let matchScore = score != NO_CONTACT_SCORE &&
          score == scores[scoresOffset + index / PARTS_PER_QUERY];
        let sourceRow = ${c?`partRows[partRowsOffset + index]`:`index % PARTS_PER_QUERY`};
        matchingRows[matchingRowsOffset + index] = select(0xffffffffu, sourceRow, matchScore);
      `}),...new k({id:`${t}-reduce-query-source-row`,input:l,output:u,segmentOffsets:a,operation:`min`}).getCommandNodes(e)),u}function ne(e,t,n,r,i,a){return i?j(e,{id:`${t}-publish-source-ids`,operation:t,invocationCount:n.length,bindings:[A(`validity`,r),A(`sourceRows`,i),...a?[A(`sourceIds`,a)]:[],A(`nearestSourceIds`,n,`read_write`)],body:`
      let row = sourceRows[sourceRowsOffset + index];
      var sourceId = 0xffffffffu;
      if (row != 0xffffffffu && validity[validityOffset + index] != 0u) {
        sourceId = ${a?`sourceIds[sourceIdsOffset + row]`:`row`};
      }
      nearestSourceIds[nearestSourceIdsOffset + index] = sourceId;
    `}):M(e,{id:`${t}-publish-source-ids`,operation:t,view:n,type:`u32`,value:`0xffffffffu`})}function re(e,t,n,r,i,a){return j(e,{id:`${t}-publish-margins`,operation:t,invocationCount:i.validity.length,bindings:[A(`preparedQueries`,n),{name:`parameters`,view:r,type:`u32`,access:`read`},...a?[A(`scores`,a.scores),A(`unresolved`,a.unresolved)]:[],A(`nearestMargin`,i.nearestMargin,`read_write`),A(`validity`,i.validity,`read_write`)],declarations:w,body:`
      let centreState = preparedQueries[preparedQueriesOffset + index * COLLISION_SHAPE_WORD_COUNT + 3u];
      let valid = centreState != 0u &&
        isCollisionParametersValid(parameters[parametersOffset], parameters[parametersOffset + 1u])
        ${a?`&& unresolved[unresolvedOffset + index] == 0u`:``};
      validity[validityOffset + index] = select(0u, 1u, valid);
      var marginWord = 0x7fc00000u;
      if (valid) {
        marginWord = 0x7f800000u;
        ${a?`
        let score = scores[scoresOffset + index];
        if (score != NO_CONTACT_SCORE) {
          marginWord = bitcast<u32>(bitcast<f32>(score) - 1.0);
        }
        `:``}
      }
      nearestMargin[nearestMarginOffset + index] = bitcast<f32>(marginWord);
    `})}function ie(e,t,n,r,i,a){return j(e,{id:`${t}-publish-counts`,operation:t,invocationCount:r.collides.length,bindings:[{name:`parameters`,view:n,type:`u32`,access:`read`},...i?[A(`hits`,i)]:[],...a?[A(`overflowFlags`,a,`read_write`)]:[],A(`collides`,r.collides,`read_write`),A(`collisionCount`,r.collisionCount,`read_write`)],declarations:w,body:`
      let capWord = parameters[parametersOffset + 1u];
      var countCap = 0u;
      if (isCollisionCapValid(capWord)) {
        countCap = u32(bitcast<f32>(capWord));
      }
      let resolvedCount = ${i?`hits[hitsOffset + index]`:`0u`};
      collides[collidesOffset + index] = select(0u, 1u, resolvedCount > 0u);
      collisionCount[collisionCountOffset + index] = min(resolvedCount, countCap);
      ${a?`overflowFlags[overflowFlagsOffset + index] = select(0u, 1u, resolvedCount > countCap);`:``}
    `})}var ae=1048576,Z=[`invalidCount`,`unresolvedCount`,`overflow`],oe=[`collides`,`collisionCount`,`nearestMargin`,`nearestSourceIds`,`validity`,`status`],se=22,ce=class{id;estimatedCommandNodeCount;spatialContext;shape;scene;queries;output;search;sourceIds;parameterValues;bindingViews;inactiveViews;constructor(n){let i=r(n,[`id`,`search`,`scene`,`queries`,`sourceIds`,`spatialContext`,`sigmaLevel`,`parameters`,`maximumCollisionCount`,`output`]),o=i.id??`gpu-splat-collision-query`;this.id=o;let{search:s,sourceIds:c}=i;e(o,s===`exhaustive`||s===`indexed`,`search must be 'exhaustive' or 'indexed'`),this.spatialContext=t(o,i.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),e(o,i.scene!=null,`scene must be given`);let u=y(i.scene),g=_(o,u);e(o,i.queries!=null,`queries must be given`);let S=r(i.queries,[`positions`,`radii`,`rotations`]);p(S.positions,[`float32x3`],`${o} queries.positions`,o);let w=S.positions.length,E=[[`queries.radii`,S.radii,`float32x3`],[`queries.rotations`,S.rotations,`float32x4`]];for(let[e,t,n]of E)p(t,[n],`${o} ${e}`,o),l(o,e,t,w);for(let[e,t]of[[`scene.positions.length`,g],[`queries.positions.length`,w]])f(o,e,t,0,T,`GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS`);let D=C(g);s===`exhaustive`?f(o,`queries.positions.length * scene.positions.length`,w*g,0,ae,`GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS`):f(o,`queries.positions.length * scene subtree count`,g>0?w*D.subtreeCount:0,0,b,`GPU_SPLAT_COLLISION_QUERY_MAXIMUM_INDEX_TASKS`),c!==void 0&&(p(c,[`uint32`],`${o} sourceIds`,o),l(o,`sourceIds`,c,g));let{parameters:O}=i,k=x(i,o);O!==void 0&&(p(O,[`float32`],`${o} parameters`,o),l(o,`parameters`,O,2)),this.parameterValues=O??k,e(o,i.output!=null,`output must be given`);let A=r(i.output,oe);v(o,A.status,Z);let j=r(A.status,Z),M=Object.freeze({...A,status:j}),N=[[`output.collides`,M.collides,`uint32`,w],[`output.collisionCount`,M.collisionCount,`uint32`,w],[`output.nearestMargin`,M.nearestMargin,`float32`,w],...M.nearestSourceIds===void 0?[]:[[`output.nearestSourceIds`,M.nearestSourceIds,`uint32`,w]],[`output.validity`,M.validity,`uint32`,w],...Z.map(e=>[`output.status.${e}`,j[e],`uint32`,1])];for(let[e,t,n,r]of N)p(t,[n],`${o} ${e}`,o),l(o,e,t,r);let P=Object.fromEntries(N.map(([e,t])=>[e,t])),F={"scene.positions":u.positions,"scene.scales":u.scales,"scene.rotations":u.rotations,"scene.opacities":u.opacities,"scene.mask":u.mask},I={"queries.positions":S.positions,"queries.radii":S.radii,"queries.rotations":S.rotations,parameters:O},L={...F,...I,sourceIds:c};h(o,P,{...L,"scene.colors":u.colors,"scene.semanticIds":u.semanticIds}),a(o,P,{separateDispatches:!0}),a(o,{"output.nearestMargin":M.nearestMargin,"output.validity":M.validity}),a(o,{"output.collides":M.collides,"output.collisionCount":M.collisionCount}),g>0&&w>0&&d(o,{"output.nearestSourceIds":M.nearestSourceIds},{"output.validity":M.validity}),this.bindingViews={...g>0?F:{},...w>0?I:{},...g>0&&w>0&&M.nearestSourceIds?{sourceIds:c}:{},...w>0?P:Object.fromEntries(Z.map(e=>[`output.status.${e}`,j[e]]))},this.inactiveViews=[u.colors,u.semanticIds,...Object.entries({...L,...P}).filter(([e])=>!Object.hasOwn(this.bindingViews,e)).map(([,e])=>e)],this.scene=u,this.queries=S,this.output=M,this.search=s,this.sourceIds=c,this.shape=Object.freeze({sceneCount:g,queryCount:w});let R=s===`indexed`&&g>0&&w>0?2*(D.depth+1)+4:0;this.estimatedCommandNodeCount=se+R+(M.nearestSourceIds?3:0),m(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{sceneCount:t,queryCount:n}=this.shape,r=this.id;i(e,r,this.bindingViews),c(r,e,this.inactiveViews);let a=this.search===`indexed`;a&&t>0&&n>0&&u(r,`indexed search storage bindings`,8,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let{leafCapacity:o,subtreeCount:l}=C(t),d=t>0?n*(a?l:t):0,f=[[`prepared scene`,t*64],[`prepared queries`,n*64],[`invalid row flags`,(t+n)*4],[a?`subtree reduction columns`:`pair reduction columns`,d*4],[`segment offsets`,d>0?(n+1)*4:0],...a&&d>0?[[`BVH source bounds`,t*12],[`BVH node bounds`,(2*o-1)*12],[`indexed walk results and seed`,(4*d+n)*4]]:[]];for(let[t,n]of f)n>0&&s(e.device,r,t,n,`use a smaller batch`);return J(e,r,this.shape,this.scene,this.queries,this.output,this.parameterValues,this.search,this.sourceIds)}},Q=28,$=.045,le=[[.24,.64],[.51,.33],[.78,.64]],ue=[[-.04,.04,.01,.051,.022,.6],[.04,.01,-.02,.049,.026,-.75],[.006,-.045,.035,.04,.024,.22]],de=P({parameters:R,caption:`Color shows the capped contact count at each sphere centre. Dots mark splat centres.`,createInputs({world:e}){let t=Math.max(12,Math.min(64,Math.round(Q*e.width))),n=[0,0,e.width,1],r=[],i=[],a=[],o=[];for(let[t,n]of le)for(let[s,c,l,u,d,f]of ue){let p=(t+s)*e.width,m=n+c;r.push(p,m),i.push(p,m,l),a.push(u,d,.028),o.push(Math.cos(f/2),0,0,Math.sin(f/2))}let s=t*Q,c=new Float32Array(3*s),l=new Float32Array(4*s);for(let e=0;e<s;e++){let[r,i]=I(t,Q,n,e%t,Math.floor(e/t));c.set([r,i,0],3*e),l[4*e]=1}return{columns:t,bounds:n,centers:Float32Array.from(r),positions:Float32Array.from(i),scales:Float32Array.from(a),rotations:Float32Array.from(o),opacities:new Float32Array(i.length/3).fill(1),posePositions:c,poseRadii:new Float32Array(3*s).fill($),poseRotations:l}},build(e,t){let n=t.posePositions.length/3,r=e.allocate(`parameters`,`float32`,2),i=e.upload(`centers`,`float32x2`,t.centers),a=e.allocate(`collision-count`,`uint32`,n),o=e.allocate(`nearest-margin`,`float32`,n),s=e.allocate(`validity`,`uint32`,n),c=L(e,`collision`,[`invalidCount`,`unresolvedCount`,`overflow`]);return e.graph.add(new ce({search:`exhaustive`,scene:{positions:e.upload(`splat-positions`,`float32x3`,t.positions).view,scales:e.upload(`splat-scales`,`float32x3`,t.scales).view,rotations:e.upload(`splat-rotations`,`float32x4`,t.rotations).view,opacities:e.upload(`splat-opacities`,`float32`,t.opacities).view},queries:{positions:e.upload(`pose-positions`,`float32x3`,t.posePositions).view,radii:e.upload(`pose-radii`,`float32x3`,t.poseRadii).view,rotations:e.upload(`pose-rotations`,`float32x4`,t.poseRotations).view},parameters:r.view,output:{collides:e.allocate(`collides`,`uint32`,n).view,collisionCount:a.view,nearestMargin:o.view,validity:s.view,status:c.views}})),{outputs:{centers:i,collisionCount:a,nearestMargin:o,validity:s},update:({sigmaLevel:e,maximumCollisionCount:t})=>r.write(x({sigmaLevel:e,maximumCollisionCount:t}))}},interaction:{kind:`probe`,hint:`probe a pose`,rest:[.24,.36],resolve(e,{inputs:{bounds:t,columns:n},outputs:r,peek:i}){let{column:a,row:o,index:s}=F(n,Q,t,e.x,e.y),c=i(r.collisionCount)?.[s],l=i(r.nearestMargin)?.[s],u=i(r.validity)?.[s];return{glyphs:[{shape:`ring`,at:I(n,Q,t,a,o),radius:$}],readout:u===0?`Unresolved pose`:u&&c!==void 0&&l!==void 0?`${c} contacts · margin ${l.toFixed(3)}`:`Reading contact count and margin…`}}},draw:({inputs:e,outputs:t})=>[{layer:`dots`,context:!0,positions:t.centers,radius:3.5},{layer:`raster`,values:t.collisionCount,columns:e.columns,rows:Q,ramp:`sequential`,range:[0,3],fade:!0,alpha:.78}]});export{de as default};