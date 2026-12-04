import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i,s as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,D as s,N as c,_ as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as m}from"./gpu-reduction-3lRYdrui.js";import{t as h}from"./gpu-scan-DYqXBYCv.js";import{C as g,d as _,o as v,s as y,t as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as x,n as ee,r as S,t as te}from"./splat-scene-BBLMb_cA.js";import{n as ne,t as C}from"./splat-overlap-coefficient-wgsl-Cu8pTFN3.js";import{t as re}from"./splat-overlap-neighbor-snapshot-B0nJmy_5.js";import{n as w}from"./define-run-CmSjKmXo.js";import{M as T,N as E}from"./pointer-overlay-BrluZLp7.js";import{r as ie}from"./display-DupAEhRQ.js";import{l as D,r as O}from"./graph-k_NDdRny.js";import{c as k,i as ae}from"./scene-B2czsKer.js";import{r as A,t as j}from"./splat-outlier-detection-support-6rPkHKBu.js";import{cr as M}from"./entry-preview-BpX85BBF.js";var N={invalid:1,masked:2,truncated:4,incompleteNeighborhood:8},P={position:`
fn readPosition(row: u32) -> vec3f {
  let base = positionsOffset + row * 3u;
  return vec3f(positions[base], positions[base + 1u], positions[base + 2u]);
}`,scale:`
fn readScale(row: u32) -> vec3f {
  let base = scalesOffset + row * 3u;
  return vec3f(scales[base], scales[base + 1u], scales[base + 2u]);
}`,rotation:`
fn readRotation(row: u32) -> vec4f {
  let base = rotationsOffset + row * 4u;
  return vec4f(rotations[base], rotations[base + 1u], rotations[base + 2u], rotations[base + 3u]);
}`},oe=`
fn largestComponent(value: vec3f) -> f32 {
  return max(value.x, max(value.y, value.z));
}
fn isFiniteVector(value: vec3f) -> bool {
  return isSplatFinite(value.x) && isSplatFinite(value.y) && isSplatFinite(value.z);
}
fn getClusteringScaleShift(extent: f32) -> i32 {
  // Scale a normal binary32 maximum into [0.5, 1.0). Use the smallest normal exponent
  // for a zero or subnormal maximum.
  let biasedExponent = max(bitcast<u32>(extent) >> 23u, 1u);
  return 126 - i32(biasedExponent);
}
fn isWithinDistance(difference: vec3f, maximumDistance: f32) -> bool {
  if (!isFiniteVector(difference)) { return false; }
  let extent = largestComponent(abs(difference));
  if (extent > maximumDistance) { return false; }
  if (extent == 0.0) { return true; }
  let shift = getClusteringScaleShift(extent);
  return length(ldexp(difference, vec3i(shift))) <= ldexp(maximumDistance, shift);
}
`,se=`
fn getClusteringSquaredCoordinateDifference(first: f32, second: f32, scale: vec2f) -> vec2f {
  let difference = mul_fp64(sub_fp64(vec2f(first, 0.0), vec2f(second, 0.0)), scale);
  return mul_fp64(difference, difference);
}

fn isWithinClusteringWideDistance(first: vec3f, second: vec3f, scale: vec2f, cutoff: vec2f) -> bool {
  let distance = sum_fp64(sum_fp64(
    getClusteringSquaredCoordinateDifference(first.x, second.x, scale),
    getClusteringSquaredCoordinateDifference(first.y, second.y, scale)),
    getClusteringSquaredCoordinateDifference(first.z, second.z, scale));
  let bound = mul_fp64(cutoff, cutoff);
  return distance.x < bound.x || (distance.x == bound.x && distance.y <= bound.y);
}

fn isWithinClusteringLinkDistance(first: vec3f, second: vec3f, maximumDistance: f32) -> bool {
  if (!isSplatFinite(maximumDistance) || maximumDistance < 0.0) { return false; }
  let difference = first - second;
  if (!isFiniteVector(difference)) { return false; }
  // An exact zero cutoff distinguishes different coordinate words even on devices that flush
  // subnormals. A sign bit on a zero coordinate does not change its value.
  if ((bitcast<u32>(maximumDistance) & 0x7fffffffu) == 0u) {
    let firstWords = bitcast<vec3u>(first);
    let secondWords = bitcast<vec3u>(second);
    let zero = vec3u(0u);
    let magnitude = vec3u(0x7fffffffu);
    return all(select(firstWords, zero, (firstWords & magnitude) == zero) ==
      select(secondWords, zero, (secondWords & magnitude) == zero));
  }
  let extent = max(largestComponent(abs(difference)), maximumDistance);
  let shift = getClusteringScaleShift(extent);
  let scaledDifference = ldexp(difference, vec3i(shift));
  let cutoff = ldexp(maximumDistance, shift);
  let distanceSquared = dot(scaledDifference, scaledDifference);
  let cutoffSquared = cutoff * cutoff;
  let distanceKey = bitcast<u32>(distanceSquared);
  let cutoffKey = bitcast<u32>(cutoffSquared);
  // Match the producer's conservative 64-key error interval for the rounded squared norms.
  if (min(distanceKey, cutoffKey) >= 0x00800000u &&
      max(distanceKey, cutoffKey) - min(distanceKey, cutoffKey) > 64u) {
    return distanceSquared < cutoffSquared;
  }
  // Keep the scale normal for the refinement even at the largest supported exponent.
  let scale = vec2f(ldexp(1.0, max(shift, -126)), 0.0);
  return isWithinClusteringWideDistance(
    first, second, scale, mul_fp64(vec2f(maximumDistance, 0.0), scale));
}

fn isWithinScaleAwareDistance(
  firstPosition: vec3f, secondPosition: vec3f, firstScale: vec3f, secondScale: vec3f, sigma: f32
) -> bool {
  let difference = firstPosition - secondPosition;
  if (!isFiniteVector(difference)) { return false; }
  let firstRadius = largestComponent(firstScale);
  let secondRadius = largestComponent(secondScale);
  let extent = max(largestComponent(abs(difference)), max(firstRadius, secondRadius));
  // This also keeps each scaled radius below 1, even when their sum in scene units overflows.
  let shift = getClusteringScaleShift(extent);
  let radius: f32 = ldexp(firstRadius, shift) + ldexp(secondRadius, shift);
  let distance = length(ldexp(difference, vec3i(shift)));
  let cutoff = radius * sigma;
  let distanceKey = bitcast<u32>(distance);
  let cutoffKey = bitcast<u32>(cutoff);
  // Keep the existing comparison when well separated, or when squaring a scaled length
  // could underflow the normal range. 64 keys cover the extra rounding of the radius sum
  // and sigma product as well as the scaled length.
  if (min(distanceKey, cutoffKey) < 0x20000000u ||
      max(distanceKey, cutoffKey) - min(distanceKey, cutoffKey) > 64u) {
    return distance <= cutoff;
  }
  let scale = vec2f(ldexp(1.0, max(shift, -126)), 0.0);
  let firstScaledRadius = mul_fp64(vec2f(firstRadius, 0.0), scale);
  let secondScaledRadius = mul_fp64(vec2f(secondRadius, 0.0), scale);
  let wideCutoff = mul_fp64(sum_fp64(firstScaledRadius, secondScaledRadius), vec2f(sigma, 0.0));
  return isWithinClusteringWideDistance(firstPosition, secondPosition, scale, wideCutoff);
}
`,F=6,I=4,L=8,R=`
const INVALID: u32 = ${N.invalid}u;
const MASKED: u32 = ${N.masked}u;
const TRUNCATED: u32 = ${N.truncated}u;
const INCOMPLETE_NEIGHBORHOOD: u32 = ${N.incompleteNeighborhood}u;`,z=`const NOISE: u32 = 0xffffffffu;`;function B(e,t,n){return e===0?F:11+t*I+12+(n?L:0)}function V(e,t,r,i,o){let{scene:s,neighbors:c,parameters:l,output:u}=i,{positions:d,scales:f,rotations:p,opacities:ee,mask:S}=s,{indices:te,counts:re,capacity:w,status:T}=c,{labels:E,clusterSizes:ie,denseLabels:D,rowStatus:O,status:k}=u;if(r===0)return Object.entries(k).map(([n,r])=>b(e,{id:`${t}-empty-${n}`,operation:t,view:r,type:`u32`,value:n===`converged`?`1u`:`0u`}));let ae=a(e,`${t}-settings`,l??o),A=_(`parameters`,ae.parameters),j=e=>`parameters[parametersOffset + ${e}u]`,M=n(e,`${t}-parent`,`uint32`,r),N=n(e,`${t}-next`,`uint32`,r),P=n(e,`${t}-edges`,`uint32`,r*w),F=n(e,`${t}-state`,`uint32`,2),I=n(e,`${t}-invalid-flags`,`uint32`,r),L=n(e,`${t}-incomplete-flags`,`uint32`,r),B=n(e,`${t}-label-populations`,`uint32`,r),V=n(e,`${t}-retained-label-flags`,`uint32`,r),H=_(`positions`,d),U=_(`scales`,f),W=_(`rotations`,p),G=_(`neighborCounts`,re),K=`
    ${z}
    // Scene row IDs fit below this bit. A marked row keeps the link and records coefficient loss.
    const UNRESOLVED_EDGE_BIT: u32 = 0x80000000u;
    const UNRESOLVED_EDGE: u32 = 0xfffffffeu;
    const NEIGHBOR_CAPACITY: u32 = ${w}u;`,le=y(e,{id:`${t}-classify`,operation:t,invocationCount:r,bindings:[H,U,W,_(`opacities`,ee),...S?[_(`mask`,S)]:[],G,...T?[_(`neighborStatus`,T)]:[],_(`rowStatus`,O,`read_write`)],declarations:`${K}
      ${R}
      ${x}
      ${ce(!0,!0,!0)}`,body:`
      var flags = select(0u, TRUNCATED, neighborCounts[neighborCountsOffset + index] > NEIGHBOR_CAPACITY);
      ${T?`
        let producerFlags = neighborStatus[neighborStatusOffset + index];
        flags |= select(0u, TRUNCATED, (producerFlags & 2u) != 0u);
        flags |= select(0u, INCOMPLETE_NEIGHBORHOOD, (producerFlags & 5u) != 0u);
      `:``}
      if (${S?`mask[maskOffset + index] == 0u`:`false`}) {
        flags |= MASKED;
      } else if (!isSplatRowValid(
        readPosition(index), readScale(index), readRotation(index), opacities[opacitiesOffset + index]
      )) {
        flags |= INVALID;
      }
      rowStatus[rowStatusOffset + index] = flags;`}),q=i.distanceMode===`scale-aware`,ue=y(e,{id:`${t}-distance-edges`,operation:t,invocationCount:r*w,modules:[g],bindings:[H,...q?[U]:[],G,_(`neighborRows`,te),_(`rowStatus`,O),A,_(`edges`,P,`read_write`)],declarations:`${K}
      ${R}
      ${x}
      ${oe}
      ${se}
      ${ce(!0,q,!1)}`,body:`
      let row = index / NEIGHBOR_CAPACITY;
      let slot = index % NEIGHBOR_CAPACITY;
      edges[edgesOffset + index] = NOISE;
      if (slot >= neighborCounts[neighborCountsOffset + row]) { return; }
      let other = neighborRows[neighborRowsOffset + index];
      if (other >= ${r}u || row == other) { return; }
      if (((rowStatus[rowStatusOffset + row] | rowStatus[rowStatusOffset + other]) &
        (INVALID | MASKED)) != 0u) { return; }
      let firstPosition = readPosition(row);
      let secondPosition = readPosition(other);
      if (${q?`isWithinScaleAwareDistance(firstPosition, secondPosition, readScale(row), readScale(other), ${j(1)})`:`isWithinClusteringLinkDistance(firstPosition, secondPosition, ${j(0)})`}) {
        edges[edgesOffset + index] = other;
      }`}),J=[...ae.nodes,le,ue],{useOverlap:Y,useColor:de,useSemanticIds:fe,useNormals:X,overlaps:Z}=i;if(Y||de||fe||X){let n=!(!Y||Z),i=n||!!X,a=[...n?[H]:[],...i?[U,W]:[],...Z?[_(`overlaps`,Z)]:[]],o=de?s.colors:void 0,c=o?.format===`unorm8x4`;o&&a.push({name:`colors`,view:o,type:c?`u32`:`f32`,access:`read`}),fe&&a.push(_(`semanticIds`,s.semanticIds));let l=o?c?`fn readColor(row: u32) -> vec3f { return unpack4x8unorm(colors[colorsOffset + row]).xyz; }`:`fn readColor(row: u32) -> vec3f {
          let base = colorsOffset + row * 4u;
          return vec3f(colors[base], colors[base + 1u], colors[base + 2u]);
        }`:``,u=Y?`
        if (linked) {
          ${Y?Z?`let coefficient = overlaps[overlapsOffset + index];`:`
        let firstScale = readScale(row);
        let firstRotation = readRotation(row);
        let secondScale = readScale(other);
        let secondRotation = readRotation(other);
        let coefficient = getSplatBhattacharyyaCoefficient(
          readPosition(row) - readPosition(other),
          firstScale, firstRotation, getSplatOverlapAxes(firstScale, firstRotation),
          secondScale, secondRotation, getSplatOverlapAxes(secondScale, secondRotation)
        );
        `:``}
          let minimumOverlap = ${j(2)};
          if (isSplatOverlapUnresolved(coefficient)) {
            // The producer's NaN means an unknown nonnegative coefficient. Either sign of
            // zero qualifies it, while infinities supplied by a caller still reject the link.
            let zeroCutoff = (bitcast<u32>(minimumOverlap) & 0x7fffffffu) == 0u;
            let missingCoefficient = (bitcast<u32>(coefficient) & 0x7fffffffu) > 0x7f800000u;
            edges[edgesOffset + index] = select(UNRESOLVED_EDGE, other | UNRESOLVED_EDGE_BIT,
              zeroCutoff && missingCoefficient);
            return;
          }
          linked = coefficient >= minimumOverlap && coefficient <= 1.0;
        }`:``;J.push(y(e,{id:`${t}-filter-edges`,operation:t,invocationCount:r*w,bindings:[_(`edges`,P,`read_write`),...a,A],declarations:`${K}
        ${x}
        ${o||X?oe:``}
        ${ce(n,i,i)}
        ${n?C:Z?ne:``}
        ${l}`,body:`
        let other = edges[edgesOffset + index];
        if (other == NOISE) { return; }
        let row = index / NEIGHBOR_CAPACITY;
        var linked = true;
        ${fe?`linked = semanticIds[semanticIdsOffset + row] == semanticIds[semanticIdsOffset + other];`:``}
        ${o?`linked = linked && isWithinDistance(readColor(row) - readColor(other), ${j(3)});`:``}
        ${X?`
          let firstNormal = getSplatShortestAxis(readScale(row), readRotation(row));
          let secondNormal = getSplatShortestAxis(readScale(other), readRotation(other));
          let alignedSecond = select(secondNormal, -secondNormal, dot(firstNormal, secondNormal) < 0.0);
          let maximumChord = ${j(4)};
          // sqrt(2) corresponds to 90 degrees and includes every unoriented axis pair.
          linked = linked && (maximumChord >= 1.41421356 ||
            isWithinDistance(firstNormal - alignedSecond, maximumChord));
        `:``}
        ${u}
        if (!linked) { edges[edgesOffset + index] = NOISE; }`}))}J.push(y(e,{id:`${t}-initialize-labels`,operation:t,invocationCount:r,bindings:[_(`rowStatus`,O),...Y?[_(`edges`,P)]:[],_(`parent`,M,`read_write`),_(`invalidFlags`,I,`read_write`),_(`incompleteFlags`,L,`read_write`)],declarations:K+R,body:`
        let flags = rowStatus[rowStatusOffset + index];
        parent[parentOffset + index] = select(index, NOISE, (flags & (MASKED | INVALID)) != 0u);
        invalidFlags[invalidFlagsOffset + index] = u32((flags & INVALID) != 0u);
        var incomplete = (flags & (TRUNCATED | INCOMPLETE_NEIGHBORHOOD)) != 0u;
        ${Y?`
              for (var slot = 0u; slot < NEIGHBOR_CAPACITY && !incomplete; slot++) {
                let edge = edges[edgesOffset + index * NEIGHBOR_CAPACITY + slot];
                incomplete = edge != NOISE && (edge & UNRESOLVED_EDGE_BIT) != 0u;
              }`:``}
        incompleteFlags[incompleteFlagsOffset + index] = u32(incomplete);`}),y(e,{id:`${t}-initialize-state`,operation:t,invocationCount:1,bindings:[_(`state`,F,`read_write`)],body:`
        state[stateOffset] = 1u;
        state[stateOffset + 1u] = 0u;`}));let Q=v(e,{id:`${t}-round-dispatch`,operation:t,shapes:[[r]]});for(let n=0;n<i.maximumIterations;n++)J.push(y(e,{id:`${t}-arm-${n}`,operation:t,invocationCount:1,bindings:[_(`state`,F,`read_write`),Q.binding],body:`
          if (state[stateOffset] == 0u) {
            ${Q.disarmWGSL}
          } else {
            state[stateOffset] = 0u;
            state[stateOffset + 1u]++;
            ${Q.armWGSL}
          }`}),y(e,{id:`${t}-jump-${n}`,operation:t,invocationCount:r,...Q.getGate(0),bindings:[_(`parent`,M),_(`nextParent`,N,`read_write`)],declarations:z,body:`
          let previous = parent[parentOffset + index];
          var label = previous;
          if (previous != NOISE) { label = parent[parentOffset + previous]; }
          nextParent[nextParentOffset + index] = label;`}),y(e,{id:`${t}-propagate-${n}`,operation:t,...Q.getGate(0),invocationCount:r,bindings:[_(`edges`,P),G,_(`parent`,M),_(`nextParent`,N,`atomic`)],declarations:K,body:`
          let sourceLabel = parent[parentOffset + index];
          if (sourceLabel == NOISE) { return; }
          let listed = min(neighborCounts[neighborCountsOffset + index], NEIGHBOR_CAPACITY);
          var smallestLabel = sourceLabel;
          for (var slot = 0u; slot < listed; slot++) {
            let other = edges[edgesOffset + index * NEIGHBOR_CAPACITY + slot] & ~UNRESOLVED_EDGE_BIT;
            if (other >= ${r}u) { continue; }
            let otherLabel = parent[parentOffset + other];
            smallestLabel = min(smallestLabel, otherLabel);
            // Hook the higher label so rows already pointing to that label
            // acquire the merger through the next grandparent jump.
            if (sourceLabel != otherLabel) {
              atomicMin(&nextParent[nextParentOffset + max(sourceLabel, otherLabel)],
                min(sourceLabel, otherLabel));
            }
            atomicMin(&nextParent[nextParentOffset + other], sourceLabel);
          }
          atomicMin(&nextParent[nextParentOffset + index], smallestLabel);`}),y(e,{id:`${t}-commit-${n}`,operation:t,invocationCount:r,...Q.getGate(0),bindings:[_(`parent`,M,`read_write`),_(`nextParent`,N),_(`state`,F,`atomic`)],body:`
          let label = nextParent[nextParentOffset + index];
          if (label != parent[parentOffset + index]) {
            parent[parentOffset + index] = label;
            atomicStore(&state[stateOffset], 1u);
          }`}));J.push(y(e,{id:`${t}-iteration-status`,operation:t,invocationCount:1,bindings:[_(`state`,F),_(`iterationCount`,k.iterationCount,`read_write`),_(`converged`,k.converged,`read_write`),_(`iterationLimitReached`,k.iterationLimitReached,`read_write`)],body:`
        let pending = state[stateOffset];
        iterationCount[iterationCountOffset] = state[stateOffset + 1u];
        converged[convergedOffset] = 1u - pending;
        iterationLimitReached[iterationLimitReachedOffset] = pending;`}),...new m({id:`${t}-invalid-count`,input:I,output:k.invalidCount,operation:`sum`}).getCommandNodes(e),...new m({id:`${t}-candidate-overflow`,input:L,output:k.candidateOverflow,operation:`max`}).getCommandNodes(e),b(e,{id:`${t}-clear-label-populations`,operation:t,view:B,type:`u32`,value:`0u`}),y(e,{id:`${t}-count-members`,operation:t,invocationCount:r,bindings:[_(`parent`,M),_(`sizes`,B,`atomic`)],declarations:z,body:`
        let label = parent[parentOffset + index];
        if (label != NOISE) { atomicAdd(&sizes[sizesOffset + label], 1u); }`}),y(e,{id:`${t}-keep-labels`,operation:t,invocationCount:r,bindings:[_(`sizes`,B),A,_(`kept`,V,`read_write`)],body:`
        kept[keptOffset + index] = u32(sizes[sizesOffset + index] >= u32(${j(5)}));`}),...new m({id:`${t}-count-clusters`,input:V,output:k.clusterCount,operation:`sum`}).getCommandNodes(e));let $=D?n(e,`${t}-compact-ranks`,`uint32`,r):void 0;return $&&J.push(...new h({id:`${t}-rank-labels`,input:V,output:$}).getCommandNodes(e)),J.push(y(e,{id:`${t}-publish`,operation:t,invocationCount:r,bindings:[_(`parent`,M),_(`sizes`,B),_(`kept`,V),_(`labels`,E,`read_write`),_(`clusterSizes`,ie,`read_write`),...$&&D?[_(`ranks`,$),_(`compactLabels`,D,`read_write`)]:[]],declarations:z,body:`
        var label = parent[parentOffset + index];
        var size = 0u;
        ${$?`var rank = NOISE;`:``}
        if (label != NOISE && kept[keptOffset + label] != 0u) {
          size = sizes[sizesOffset + label];
          ${$?`rank = ranks[ranksOffset + label];`:``}
        } else {
          label = NOISE;
        }
        labels[labelsOffset + index] = label;
        clusterSizes[clusterSizesOffset + index] = size;
        ${$?`compactLabels[compactLabelsOffset + index] = rank;`:``}`})),J}function ce(e,t,n){let r=P;return`
    ${e?r.position:``}
    ${t?r.scale:``}
    ${n?r.rotation:``}`}var H=`gpu-splat-clustering`,U=[`clusterCount`,`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`,`candidateOverflow`],W=[`linkDistance`,`linkSigma`,`minimumOverlap`,`maximumColorDistance`,`maximumNormalAngleDegrees`,`minimumClusterSize`],G=524288,K=4294967295;N.invalid,N.masked,N.truncated,N.incompleteNeighborhood;function le(e={}){return q(H,r(e,W))}function q(e,t){let{linkDistance:n=1,linkSigma:r=1,minimumOverlap:i=.5,maximumColorDistance:a=.1,maximumNormalAngleDegrees:o=30,minimumClusterSize:s=1}=t;return p(e,`linkDistance`,n,0),p(e,`linkSigma`,r,0),p(e,`minimumOverlap`,i,0,1),p(e,`maximumColorDistance`,a,0),p(e,`maximumNormalAngleDegrees`,o,0,90),l(e,`minimumClusterSize`,s,1,G,`GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS`),new Float32Array([n,r,i,a,2*Math.sin(Math.PI/360*Math.fround(o)),s])}var ue=class{id;estimatedCommandNodeCount;spatialContext;rowCount;props;literals;bindingViews;inactiveViews;constructor(n){let i=r(n,[`id`,`scene`,`neighbors`,`spatialContext`,`distanceMode`,`useOverlap`,`overlaps`,`useColor`,`useSemanticIds`,`useNormals`,`maximumIterations`,`parameters`,`output`,...W]),a=i.id??H;this.id=a,this.spatialContext=t(a,i.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]});let{useColor:o,useSemanticIds:s,overlaps:p,parameters:m}=i,h=i.useOverlap??p!==void 0,g=i.distanceMode??`absolute`;e(a,g===`absolute`||g===`scale-aware`,`distanceMode must be 'absolute' or 'scale-aware'`);for(let t of[`useColor`,`useSemanticIds`,`useNormals`,`useOverlap`])e(a,i[t]===void 0||typeof i[t]==`boolean`,`${t} must be boolean`);e(a,i.scene!=null,`scene must be given`);let _=te(i.scene),v=ee(a,_,{colors:o,semanticIds:s});l(a,`scene.positions.length`,v,0,G,`GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS`),this.rowCount=v;let y=re(a,i.neighbors,v,{scenePositions:_.positions});p!==void 0&&(e(a,h,`overlaps requires useOverlap`),u(p,[`float32`],`${a} overlaps`),c(a,`overlaps`,p,v*y.capacity)),m===void 0?this.literals=q(a,i):(u(m,[`float32`],`${a} parameters`),c(a,`parameters`,m,6));let b=i.maximumIterations??32;l(a,`maximumIterations`,b,0,64,`GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS`),e(a,i.output!=null,`output must be given`);let x=r(i.output,[`labels`,`clusterSizes`,`denseLabels`,`rowStatus`,`status`]);S(a,x.status,U);let ne=r(x.status,U),C={...x,status:ne},w={};for(let t of[`labels`,`clusterSizes`,`denseLabels`,`rowStatus`]){let n=C[t];(t!==`denseLabels`||n!==void 0)&&(e(a,n!==void 0,`output.${t} must be given`),u(n,[`uint32`],`${a} output.${t}`),c(a,`output.${t}`,n,v),w[`output.${t}`]=n)}for(let e of U){let t=ne[e];u(t,[`uint32`],`${a} output.status.${e}`),c(a,`output.status.${e}`,t,1),w[`output.status.${e}`]=t}let T={"scene.positions":_.positions,"scene.scales":_.scales,"scene.rotations":_.rotations,"scene.opacities":_.opacities,"scene.mask":_.mask,"scene.colors":_.colors,"scene.semanticIds":_.semanticIds,"neighbors.indices":y.indices,"neighbors.counts":y.counts,"neighbors.squaredDistances":y.squaredDistances,"neighbors.status":y.status,parameters:m,overlaps:p};f(a,w,T);let E={};for(let[e,t]of Object.entries(w))f(a,{[e]:t},E),E[e]=t;this.estimatedCommandNodeCount=B(v,b,!!C.denseLabels),d(a,this.estimatedCommandNodeCount),this.props={...i,scene:_,neighbors:y,output:C,distanceMode:g,useOverlap:h,maximumIterations:b},this.bindingViews={...T,"scene.colors":o?_.colors:void 0,"scene.semanticIds":s?_.semanticIds:void 0,"neighbors.squaredDistances":void 0,...w},this.inactiveViews=[o?void 0:_.colors,s?void 0:_.semanticIds,y.squaredDistances]}getCommandNodes(e){return s(this.id,e,this.inactiveViews),this.rowCount>0?(o(e.device,this.id,`filtered neighbor edges`,this.rowCount*this.props.neighbors.capacity*Uint32Array.BYTES_PER_ELEMENT,`reduce scene row count or neighbors.capacity`),i(e,this.id,this.bindingViews)):(s(this.id,e,Object.values(this.bindingViews)),i(e,this.id,this.props.output.status)),V(e,this.id,this.rowCount,this.props,this.literals)}},J=K,Y=24,de=w({parameters:M,caption:`Connected groups on a thinned synthetic mountain survey. Cluster colors repeat. Probe a nearby splat to see its group or noise label. Increase linkDistance to join groups.`,createInputs({aspect:e}){let t=A(ae(e)),n=new Float32Array(t.count*2);for(let e=0;e<t.count;e++)n.set(k(t,t.positions[e*3],t.positions[e*3+1]),e*2);return{data:t,index:E(n),selection:{row:-1,label:J,build:-1,labels:null,positions:new Float32Array(n.length)}}},build(e,{data:t}){let n=D(e,t),r=j(e,n.scene,t,Y,64),i=e.upload(`cluster-settings`,`float32`,le()),a=e.allocate(`labels`,`uint32`,t.count),o=e.allocate(`dense-labels`,`uint32`,t.count),s=e.allocate(`cluster-sizes`,`uint32`,t.count),c=e.allocate(`row-status`,`uint32`,t.count),l=O(e,`clustering`,[`clusterCount`,`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`,`candidateOverflow`]);e.graph.add(new ue({scene:n.scene,neighbors:r,parameters:i.view,output:{labels:a.view,denseLabels:o.view,clusterSizes:s.view,rowStatus:c.view,status:l.views}}));let u=ie(e,`survey`,t,n.positions),d=e.allocate(`cluster-highlight`,`float32x2`,t.count);return{outputs:{...u,denseLabels:o,clusterSizes:s,highlight:d,...l.buffers},update:e=>i.write(le(e))}},interaction:{kind:`probe`,hint:`probe a cluster`,rest({inputs:{data:e},toUnit:t}){return t(k(e,...e.forests[3]))},resolve(e,{inputs:t,outputs:n,build:r,pixelSize:i,peek:a}){let o=a(n.denseLabels),s=a(n.positions),c=a(n.clusterSizes),l=a(n.clusterCount)?.[0],u=`${a(n.candidateOverflow)?.[0]?` (candidate loss)`:``}${a(n.iterationLimitReached)?.[0]?` (round limit)`:``}`;if(!o||!s)return{spotlight:null,readout:`clusterCount ${l??`…`}${u}`};let{index:d,selection:f}=t,{x:p,y:m}=e,h=7*i,g={...d,nearest:(e,t)=>d.nearest(e,t,h)},_=f.row,v=_>=0&&d.distanceTo(_,p,m)<=h,y=T(g,p,m,v?_:-1);if(f.row=y,y<0)return{glyphs:[{shape:`crosshair`,at:[p,m]}],readout:`No nearby splat${u}`};let b=[{shape:`crosshair`,at:[s[y*2],s[y*2+1]]}],x=o[y];if(x===J)return{glyphs:b,readout:`noise · clusterSizes ${c?.[y]??`…`}${u}`};if(f.label!==x||f.labels!==o||f.build!==r){let e=0;for(let t=0;t<o.length;t++)o[t]===x&&(f.positions[e*2]=s[t*2],f.positions[e*2+1]=s[t*2+1],e++);f.positions.fill(-2,e*2),n.highlight.write(f.positions),Object.assign(f,{label:x,labels:o,build:r})}return{focus:x,glyphs:b,readout:`compact label ${x} · ${c?.[y]??`…`} splats${u}`}}},draw:({outputs:e,interaction:t,theme:n})=>[{layer:`dots`,positions:e.positions,radius:2.7,alpha:.65,context:!0},{layer:`dots`,positions:e.highlight,alpha:+(typeof t.focus==`number`),color:[...n.ink,.8],radius:6},{layer:`dots`,positions:e.positions,values:e.denseLabels,range:[0,15],fade:!0,radius:3.5}]});export{de as default};