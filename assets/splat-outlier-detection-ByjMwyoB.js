import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i,s as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,D as s,N as c,_ as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as m}from"./splat-overlap-neighbor-snapshot-B0nJmy_5.js";import{t as h}from"./gpu-reduction-3lRYdrui.js";import{d as g,s as _,t as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as y}from"./gpu-splat-density-BNWH0bvB.js";import{n as b}from"./gpu-splat-shape-statistics-numerics-C43e4R9A.js";import{i as x,n as S,r as C,t as w}from"./splat-scene-BBLMb_cA.js";import{r as T}from"./splat-density-wgsl-rKD1kaGt.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{r as O}from"./text-fVlFSh6m.js";import{n as k,r as A}from"./display-DupAEhRQ.js";import{l as j,r as M}from"./graph-k_NDdRny.js";import{i as N}from"./scene-B2czsKer.js";import{n as P,r as F,t as I}from"./splat-outlier-detection-support-6rPkHKBu.js";import{Vn as L}from"./entry-preview-BpX85BBF.js";var R=128,z=256,B=512,V=1024,H=4294967294,ee=y.INVALID|y.MASKED|y.TRUNCATED|y.INVALID_PARAMETERS|y.NEIGHBORHOOD_INCOMPLETE,te={minimumNeighbors:0,neighborCount:1,multiplier:2,minimumFieldDensity:3,maximumScale:4,scaleMultiplier:5,minimumOpacity:6,minimumAxisRatio:7},U=`
fn getPosition(row: u32) -> vec3f {
  let address = positionsOffset + row * 3u;
  return vec3f(positions[address], positions[address + 1u], positions[address + 2u]);
}
`,W=`
fn getScale(row: u32) -> vec3f {
  let address = scalesOffset + row * 3u;
  return vec3f(scales[address], scales[address + 1u], scales[address + 2u]);
}
fn getRotation(row: u32) -> vec4f {
  let address = rotationsOffset + row * 4u;
  return vec4f(rotations[address], rotations[address + 1u], rotations[address + 2u],
    rotations[address + 3u]);
}
`,G=`
fn getScaledSmallSquare(word: u32) -> f32 {
  if (word < 0x00800000u) { return f32(word) * 0x1p-125f; }
  return bitcast<f32>(word) * 0x1p24f;
}

fn getDistanceGap(distanceWord: u32, referenceWord: u32) -> f32 {
  if (distanceWord <= referenceWord) { return 0.0; }
  let divisor = getSplatDensityDistance(distanceWord) + getSplatDensityDistance(referenceWord);
  // Recover small gaps from the squares, even when both rounded roots are the same.
  // The larger square is positive, so its decoded root and both divisors are normal.
  if (distanceWord < 0x0d000000u) {
    return (getScaledSmallSquare(distanceWord) - getScaledSmallSquare(referenceWord)) /
      (divisor * 0x1p24f);
  }
  return (bitcast<f32>(distanceWord) - bitcast<f32>(referenceWord)) / divisor;
}
`;function K(e,t,r,i,s){let{scene:c,neighbors:l,output:u,criteria:d,parameters:f,fieldDensities:p,density:m,maximumOverlaps:y,overlapParameters:S}=r,C=c.positions.length;if(!C)return Object.entries(u.status).map(([n,r])=>v(e,{id:`${t}-clear-${n}`,operation:t,view:r,type:`u32`,value:`0u`}));o(e.device,t,`outlier row scratch`,C*8,`use a smaller packed scene`);let w=g,E=(e,t)=>w(e,t,`read_write`),D=(r,i,a=C)=>n(e,`${t}-${r}`,i,a),O=d.isolated||d.sparse||d.unsupported||d.oversized||d.faint||d.needle,k=Math.max(O?i?.byteLength??0:0,s?.byteLength??0);k&&o(e.device,t,`outlier parameters`,k,`provide a device with storage bindings for outlier parameters`);let A=O?a(e,`${t}-parameters`,f??i):void 0,j=d.noOverlap?a(e,`${t}-overlap-parameters`,S??s):void 0,M=A?.parameters,N=e=>`parameters[parametersOffset + ${te[e]}u]`,P=M?[w(`parameters`,M)]:[],F=D(`row-evidence`,`uint32`),I=D(`neighborhood`,`uint32x2`),L=D(`neighbor-evidence`,`uint32`),K=D(`invalid-flags`,`uint32`),q=D(`flagged`,`uint32`),J=D(`loss-flags`,`uint32`),Y=d.sparse||d.oversized?D(`distance-parts`,`uint32x2`):void 0,X=m?.fieldDensities??p,Z=d.unsupported?X??D(`density`,`float32`):void 0,Q=[w(`positions`,c.positions),w(`scales`,c.scales),w(`rotations`,c.rotations),w(`opacities`,c.opacities)],$=[...A?.nodes??[],...j?.nodes??[],_(e,{id:`${t}-scene-evidence`,operation:t,invocationCount:C,bindings:[...Q,...c.mask?[w(`mask`,c.mask)]:[],...d.oversized||d.faint||d.needle?P:[],E(`rowEvidence`,F),E(`invalidFlags`,K)],declarations:x+U+W+(d.needle?b:``),body:`
        rowEvidence[rowEvidenceOffset + index] = 0u;
        invalidFlags[invalidFlagsOffset + index] = 0u;
        ${c.mask?`if (mask[maskOffset + index] == 0u) { return; }`:``}
        let scale = getScale(index);
        let opacity = opacities[opacitiesOffset + index];
        if (!isSplatRowValid(getPosition(index), scale, getRotation(index), opacity)) {
          invalidFlags[invalidFlagsOffset + index] = 1u;
          return;
        }
        var evidence = ${R}u;
        ${d.needle||d.oversized?`
          let scaleWords = bitcast<vec3u>(scale);
          let largest = max(max(scaleWords.x, scaleWords.y), scaleWords.z);
        `:``}
        ${d.oversized?`
          let maximumScale = ${N(`maximumScale`)};
          if (bitcast<f32>(largest) > maximumScale) { evidence |= 8u; }
        `:``}
        ${d.faint?`
          // Compare the stored words to preserve subnormals and treat either signed zero as zero.
          let opacityWord = bitcast<u32>(opacity) & 0x7fffffffu;
          let minimumOpacityWord = bitcast<u32>(${N(`minimumOpacity`)}) & 0x7fffffffu;
          if (opacityWord < minimumOpacityWord) { evidence |= 16u; }
        `:``}
        ${d.needle?`
          let minimumAxisRatio = ${N(`minimumAxisRatio`)};
          let middle = max(min(scaleWords.x, scaleWords.y), min(max(scaleWords.x, scaleWords.y), scaleWords.z));
          if (isSplatNeedle(middle, largest, minimumAxisRatio)) { evidence |= 32u; }
        `:``}
        rowEvidence[rowEvidenceOffset + index] = evidence;
      `}),_(e,{id:`${t}-neighborhood-status`,operation:t,invocationCount:C,bindings:[w(`counts`,l.counts),...l.status?[w(`inputStatus`,l.status)]:[],E(`neighborhood`,I)],body:`
        let status = ${l.status?`inputStatus[inputStatusOffset + index]`:`0u`};
        let found = counts[countsOffset + index];
        let truncated = found > ${l.capacity}u ||
          (status & 2u) != 0u;
        let incomplete = (status & 5u) != 0u;
        let flags = select(0u, 1u, truncated) |
          select(0u, 2u, incomplete);
        let address = neighborhoodOffset + index * 2u;
        neighborhood[address] = found;
        neighborhood[address + 1u] = flags;
      `})];return d.isolated||Y?$.push(_(e,{id:`${t}-neighbor-evidence`,operation:t,invocationCount:C,bindings:[w(`rowEvidence`,F),w(`neighborhood`,I),w(`indices`,l.indices),...Y?[w(`squaredDistances`,l.squaredDistances),w(`positions`,c.positions)]:[],...P,E(`neighborEvidence`,L),...Y?[E(`distanceParts`,Y)]:[]],declarations:Y?x+T+G+U:``,body:`
        neighborEvidence[neighborEvidenceOffset + index] = 0u;
        ${Y?`
          let distanceAddress = distancePartsOffset + index * 2u;
          distanceParts[distanceAddress] = 0xffffffffu;
          distanceParts[distanceAddress + 1u] = 0u;
        `:``}
        if ((rowEvidence[rowEvidenceOffset + index] & ${R}u) == 0u) { return; }
        let address = neighborhoodOffset + index * 2u;
        let flags = neighborhood[address + 1u];
        if ((flags & 2u) != 0u) {
          ${Y?`distanceParts[distanceAddress] = ${H}u;`:``}
          return;
        }
        let found = neighborhood[address];
        let retained = min(found, ${l.capacity}u);
        let truncated = (flags & 1u) != 0u;
        ${d.isolated?`var eligibleCount = 0u;`:``}
        ${Y?`
          let nearestCount = max(1u, u32(${N(`neighborCount`)}));
          var usableCount = 0u;
          var reference = 0u;
          var offsetSum = 0.0;
          var unusableDistance = false;
          let queryCenter = getPosition(index);
        `:``}
        for (var slot = 0u; slot < retained${Y&&!d.isolated?` && usableCount < nearestCount`:``}; slot++) {
          let address = index * ${l.capacity}u + slot;
          let neighbor = indices[indicesOffset + address];
          if (neighbor >= ${C}u || neighbor == index) { continue; }
          if ((rowEvidence[rowEvidenceOffset + neighbor] & ${R}u) == 0u) { continue; }
          ${d.isolated?`eligibleCount += 1u;`:``}
          ${Y?`
            if (usableCount < nearestCount) {
              let distanceWord = bitcast<u32>(squaredDistances[squaredDistancesOffset + address]);
              if (distanceWord < 0x7f800000u || distanceWord == 0x80000000u) {
                let square = distanceWord & 0x7fffffffu;
                if (usableCount == 0u) {
                  reference = square;
                } else if (square < reference) {
                  // The refined ordering and the rounded squared-distance ordering can differ.
                  offsetSum += f32(usableCount) * getDistanceGap(reference, square);
                  reference = square;
                }
                offsetSum += getDistanceGap(square, reference);
                if (square == 0u) {
                  let center = getPosition(neighbor);
                  let distance = getSplatDensityNeighborDistance(square, queryCenter, center);
                  if (distance == 0.0 && !areSplatDensityCentersCoincident(queryCenter, center)) {
                    unusableDistance = true;
                  }
                  offsetSum += distance;
                }
                usableCount += 1u;
              } else {
                unusableDistance = true;
              }
            }
          `:``}
        }
        ${d.isolated?`
          let minimumNeighbors = ${N(`minimumNeighbors`)};
          let omittedCount = found - retained;
          // When only the producer truncation bit is available, the missing count is unknown.
          if ((!truncated || omittedCount > 0u) && eligibleCount + omittedCount < u32(minimumNeighbors)) {
            neighborEvidence[neighborEvidenceOffset + index] = 1u;
          }
        `:``}
        ${Y?`
          if (unusableDistance || (truncated && usableCount < nearestCount)) {
            distanceParts[distanceAddress] = ${H}u;
            if (unusableDistance) {
              neighborEvidence[neighborEvidenceOffset + index] |= ${z}u;
            }
          } else if (usableCount > 0u) {
            distanceParts[distanceAddress] = reference;
            distanceParts[distanceAddress + 1u] = bitcast<u32>(offsetSum / f32(usableCount));
          }
        `:``}
      `})):$.push(v(e,{id:`${t}-clear-neighbor-evidence`,operation:t,view:L,type:`u32`,value:`0u`})),Y&&d.oversized&&$.push(_(e,{id:`${t}-relative-scale`,operation:t,invocationCount:C,bindings:[w(`distanceParts`,Y),w(`scales`,c.scales),...P,E(`neighborEvidence`,L)],declarations:x+T,body:`
        let distanceAddress = distancePartsOffset + index * 2u;
        let reference = distanceParts[distanceAddress];
        if (reference >= ${H}u) { return; }
        let meanDistance = getSplatDensityDistance(reference) + bitcast<f32>(distanceParts[distanceAddress + 1u]);
        let scaleMultiplier = ${N(`scaleMultiplier`)};
        let address = scalesOffset + index * 3u;
        let largest = max(max(scales[address], scales[address + 1u]), scales[address + 2u]);
        let relativeLimit = scaleMultiplier * meanDistance;
        if (isSplatFinite(relativeLimit) && largest > relativeLimit) {
          neighborEvidence[neighborEvidenceOffset + index] |= 8u;
        }
      `})),Z&&!X&&$.push(_(e,{id:`${t}-surrounding-field`,operation:t,invocationCount:C,bindings:[...Q,w(`rowEvidence`,F),w(`indices`,l.indices),w(`counts`,l.counts),E(`density`,Z)],declarations:x+U+W+T,body:`
        density[densityOffset + index] = 0.0;
        if ((rowEvidence[rowEvidenceOffset + index] & ${R}u) == 0u) { return; }
        let position = getPosition(index);
        let retained = min(counts[countsOffset + index], ${l.capacity}u);
        var field = vec2f(0.0);
        for (var slot = 0u; slot < retained; slot++) {
          let neighbor = indices[indicesOffset + index * ${l.capacity}u + slot];
          if (neighbor >= ${C}u || neighbor == index) { continue; }
          if ((rowEvidence[rowEvidenceOffset + neighbor] & ${R}u) == 0u) { continue; }
          let squaredOffset = getSplatDensitySquaredOffset(
            position, getPosition(neighbor), getScale(neighbor), getRotation(neighbor));
          let contribution = opacities[opacitiesOffset + neighbor] * exp(-0.5 * squaredOffset);
          field = addSplatDensityWide(field, vec2f(contribution, 0.0));
        }
        density[densityOffset + index] = field.x + field.y;
      `})),Y&&d.sparse?$.push(...ne(e,{id:t,distanceParts:Y,neighborEvidence:L,scores:u.scores,parameters:M,multiplier:N(`multiplier`)})):$.push(v(e,{id:`${t}-clear-scores`,operation:t,view:u.scores,type:`f32`,value:`0.0`})),Z&&$.push(_(e,{id:`${t}-field-evidence`,operation:t,invocationCount:C,bindings:[w(`rowEvidence`,F),w(`neighborhood`,I),w(`density`,Z),...m?[w(`densityStatus`,m.rowStatus)]:[],...P,E(`neighborEvidence`,L)],declarations:x,body:`
          if ((rowEvidence[rowEvidenceOffset + index] & ${R}u) == 0u) { return; }
          let field = density[densityOffset + index];
          let unusableField = !isSplatFinite(field) || field < 0.0
            ${m?`|| (densityStatus[densityStatusOffset + index] & ${ee}u) != 0u`:``};
          if (unusableField) {
            neighborEvidence[neighborEvidenceOffset + index] |= ${B}u;
            return;
          }
          let minimumFieldDensity = ${N(`minimumFieldDensity`)};
          if (neighborhood[neighborhoodOffset + index * 2u + 1u] == 0u && field < minimumFieldDensity) {
            neighborEvidence[neighborEvidenceOffset + index] |= 4u;
          }
        `})),j&&y&&$.push(_(e,{id:`${t}-overlap-evidence`,operation:t,invocationCount:C,bindings:[w(`rowEvidence`,F),w(`neighborhood`,I),w(`maximumOverlaps`,y),w(`overlapParameters`,j.parameters),E(`neighborEvidence`,L)],declarations:x,body:`
        if ((rowEvidence[rowEvidenceOffset + index] & ${R}u) == 0u ||
            neighborhood[neighborhoodOffset + index * 2u + 1u] != 0u) { return; }
        let overlap = maximumOverlaps[maximumOverlapsOffset + index];
        let minimumOverlap = overlapParameters[overlapParametersOffset];
        if (!isSplatFinite(overlap) || overlap < 0.0 || overlap > 1.0) {
          neighborEvidence[neighborEvidenceOffset + index] |= ${V}u;
        } else if (overlap < minimumOverlap) {
          neighborEvidence[neighborEvidenceOffset + index] |= 64u;
        }
      `})),$.push(_(e,{id:`${t}-classify`,operation:t,invocationCount:C,bindings:[w(`rowEvidence`,F),w(`neighborEvidence`,L),w(`neighborhood`,I),E(`reasons`,u.reasons),E(`mask`,u.mask),E(`rowStatus`,u.rowStatus),E(`lossFlags`,J),E(`flagged`,q)],body:`
        let base = rowEvidence[rowEvidenceOffset + index];
        let nearby = neighborEvidence[neighborEvidenceOffset + index];
        let valid = (base & ${R}u) != 0u;
        let reason = (base | nearby) & 127u;
        let status = neighborhood[neighborhoodOffset + index * 2u + 1u] |
          select(0u, 4u, (nearby & ${B}u) != 0u) |
          select(0u, 8u, (nearby & ${z}u) != 0u) |
          select(0u, 16u, (nearby & ${V}u) != 0u);
        reasons[reasonsOffset + index] = reason;
        mask[maskOffset + index] = u32(valid && reason == 0u);
        flagged[flaggedOffset + index] = u32(reason != 0u);
        rowStatus[rowStatusOffset + index] = status;
        lossFlags[lossFlagsOffset + index] = u32(status != 0u);
      `}),...new h({id:`${t}-flagged-count`,input:q,output:u.status.flaggedCount,operation:`sum`}).getCommandNodes(e),...new h({id:`${t}-invalid-count`,input:K,output:u.status.invalidCount,operation:`sum`}).getCommandNodes(e),...new h({id:`${t}-candidate-overflow`,input:J,output:u.status.candidateOverflow,operation:`max`}).getCommandNodes(e)),$}function ne(e,{id:t,distanceParts:r,neighborEvidence:i,scores:a,parameters:o,multiplier:s}){let c=r.length,l=g,u=(e,t)=>l(e,t,`read_write`),d=n(e,`${t}-distance-origins`,`uint32`,c),f=n(e,`${t}-distance-origin`,`uint32`,1),p=n(e,`${t}-distance-loss-flags`,`uint32`,c),m=n(e,`${t}-distance-loss`,`uint32`,1),v=n(e,`${t}-distance-means`,`float32`,c),y=n(e,`${t}-valid-distances`,`uint32`,c),b=n(e,`${t}-distance-count`,`uint32`,1),S=n(e,`${t}-distance-extent`,`float32`,2),C=n(e,`${t}-moment-terms`,`float32`,c),w=n(e,`${t}-distance-mean`,`float32`,1),E=n(e,`${t}-distance-variance`,`float32`,1),D=(n,r)=>new h({id:`${t}-${n}`,input:C,output:r,operation:`sum`}).getCommandNodes(e),O=`
    let distance = meanDistances[meanDistancesOffset + index];
    let smallest = extent[extentOffset];
    let range = extent[extentOffset + 1u] - smallest;
    if (distance < 0.0 || !(range > 0.0)) { return; }
    let normalized = (distance - smallest) / range;
  `;return[_(e,{id:`${t}-distance-origins`,operation:t,invocationCount:c,bindings:[l(`distanceParts`,r),u(`originCandidates`,d),u(`distanceLossFlags`,p)],body:`
        let reference = distanceParts[distancePartsOffset + index * 2u];
        originCandidates[originCandidatesOffset + index] = reference;
        distanceLossFlags[distanceLossFlagsOffset + index] = u32(reference == ${H}u);
      `}),...new h({id:`${t}-distance-origin`,input:d,output:f,operation:`min`}).getCommandNodes(e),...new h({id:`${t}-distance-loss`,input:p,output:m,operation:`max`}).getCommandNodes(e),_(e,{id:`${t}-distance-means`,operation:t,invocationCount:c,bindings:[l(`distanceParts`,r),l(`origin`,f),u(`meanDistances`,v),u(`valid`,y)],declarations:x+T+G,body:`
        let address = distancePartsOffset + index * 2u;
        let reference = distanceParts[address];
        meanDistances[meanDistancesOffset + index] = -1.0;
        valid[validOffset + index] = u32(reference < ${H}u);
        if (reference < ${H}u) {
          let centeredReference = getDistanceGap(reference, origin[originOffset]);
          meanDistances[meanDistancesOffset + index] = centeredReference + bitcast<f32>(distanceParts[address + 1u]);
        }
      `}),...new h({id:`${t}-distance-support`,input:y,output:b,operation:`sum`}).getCommandNodes(e),...new h({id:`${t}-distance-range`,input:v,mask:y,output:S,operation:`extent`}).getCommandNodes(e),_(e,{id:`${t}-mean-terms`,operation:t,invocationCount:c,bindings:[l(`meanDistances`,v),l(`extent`,S),l(`count`,b),u(`terms`,C)],body:`
        terms[termsOffset + index] = 0.0;
        ${O}
        terms[termsOffset + index] = normalized / f32(max(count[countOffset], 1u));
      `}),...D(`mean`,w),_(e,{id:`${t}-variance-terms`,operation:t,invocationCount:c,bindings:[l(`meanDistances`,v),l(`extent`,S),l(`count`,b),l(`mean`,w),u(`terms`,C)],body:`
        terms[termsOffset + index] = 0.0;
        ${O}
        let difference = normalized - mean[meanOffset];
        terms[termsOffset + index] = (difference * difference) / f32(max(count[countOffset], 1u));
      `}),...D(`variance`,E),_(e,{id:`${t}-sparse-score`,operation:t,invocationCount:c,bindings:[l(`meanDistances`,v),l(`extent`,S),l(`mean`,w),l(`variance`,E),l(`distanceLoss`,m),...o?[l(`parameters`,o)]:[],u(`neighborEvidence`,i),u(`scores`,a)],body:`
        scores[scoresOffset + index] = 0.0;
        ${O}
        let deviation = sqrt(max(variance[varianceOffset], 0.0));
        if (!(deviation > 0.0)) { return; }
        let difference = normalized - mean[meanOffset];
        scores[scoresOffset + index] = difference / deviation;
        let multiplier = ${s};
        if (distanceLoss[distanceLossOffset] == 0u && difference > multiplier * deviation) {
          neighborEvidence[neighborEvidenceOffset + index] |= 2u;
        }
      `})]}var q=524288,J=`gpu-splat-outlier-detection`,Y=34028234663852886e22,X=[`isolated`,`sparse`,`unsupported`,`oversized`,`faint`,`needle`,`noOverlap`],Z=[`minimumNeighbors`,`neighborCount`,`multiplier`,`minimumFieldDensity`,`maximumScale`,`scaleMultiplier`,`minimumOpacity`,`minimumAxisRatio`],Q=[`flaggedCount`,`invalidCount`,`candidateOverflow`];function $(e={}){return ie(J,e)}function re(e,t=.01){return p(e,`minimumOverlap`,t,0,1),new Float32Array([t])}function ie(e,t){let{minimumNeighbors:n=1,neighborCount:r=4,multiplier:i=2,minimumFieldDensity:a=.01,maximumScale:o=Y,scaleMultiplier:s=8,minimumOpacity:c=.05,minimumAxisRatio:u=.1}=t;return l(e,`minimumNeighbors`,n,0,q,`GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS`),l(e,`neighborCount`,r,1,64,`GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY`),p(e,`multiplier`,i,0),p(e,`minimumFieldDensity`,a,0),p(e,`maximumScale`,o,0),p(e,`scaleMultiplier`,s,0),p(e,`minimumOpacity`,c,0,1),p(e,`minimumAxisRatio`,u,0,1),new Float32Array([n,r,i,a,o,s,c,u])}var ae=class{id;estimatedCommandNodeCount;spatialContext;configuration;literals;overlapDefaults;constructor(n){let i=r(n,[`id`,`scene`,`spatialContext`,`neighbors`,`criteria`,`fieldDensities`,`density`,`maximumOverlaps`,`minimumOverlap`,`overlapParameters`,`parameters`,`output`,...Z]),a=i.id??J;this.id=a,this.spatialContext=t(a,i.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(a,i.scene!=null,`scene must be given`),e(a,i.neighbors!=null,`neighbors must be given`),e(a,i.criteria!=null,`criteria must be given`),e(a,i.output!=null,`output must be given`);let o=w(i.scene),s=S(a,o);l(a,`scene.positions.length`,s,0,q,`GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS`);let p=r(i.criteria,X);for(let t of X)e(a,p[t]===void 0||typeof p[t]==`boolean`,`criteria.${t} must be boolean`);let h=m(a,i.neighbors,s,{scenePositions:o.positions,squaredDistances:p.sparse||p.oversized});e(a,i.density===void 0||i.density!=null&&i.fieldDensities===void 0,`density must be a field port supplied without fieldDensities`);let g=i.density&&r(i.density,[`fieldDensities`,`rowStatus`]),_=r(i.output,[`reasons`,`mask`,`scores`,`rowStatus`,`status`]);C(a,_.status,Q);let v=r(_.status,Q),y=Object.freeze({..._,status:v});this.configuration=Object.freeze({...i,scene:o,neighbors:h,criteria:p,density:g,output:y});let{parameters:b,fieldDensities:x,maximumOverlaps:T,overlapParameters:E}=i;b||(this.literals=ie(a,i)),p.noOverlap&&!E&&(this.overlapDefaults=re(a,i.minimumOverlap));let D={"output.reasons":y.reasons,"output.mask":y.mask,"output.scores":y.scores,"output.rowStatus":y.rowStatus,"output.status.flaggedCount":v.flaggedCount,"output.status.invalidCount":v.invalidCount,"output.status.candidateOverflow":v.candidateOverflow};for(let[t,n,r,i,o]of[[`parameters`,b,`float32`,8,!1],[`fieldDensities`,x,`float32`,s,!1],[`density.fieldDensities`,g?.fieldDensities,`float32`,s,!!g],[`density.rowStatus`,g?.rowStatus,`uint32`,s,!!g],[`maximumOverlaps`,T,`float32`,s,p.noOverlap],[`overlapParameters`,E,`float32`,1,!1],...Object.entries(D).map(([e,t])=>[e,t,e===`output.scores`?`float32`:`uint32`,e.startsWith(`output.status.`)?1:s,!0])])(o||n!==void 0)&&(e(a,n!=null,`${t} must be given`),u(n,[r],`${a} ${t}`),c(a,t,n,i));f(a,D,oe(this.configuration));let O={};for(let[e,t]of Object.entries(D))f(a,{[e]:t},O),O[e]=t;this.estimatedCommandNodeCount=s===0?3:16+Number(!!p.unsupported)+Number(!(!p.unsupported||x||g))+Number(!!p.noOverlap)+Number(!(!p.noOverlap||E))+Number(!b)+Number(!!p.oversized)+(p.sparse?29:1),d(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,configuration:n}=this,{scene:r,neighbors:a,criteria:o,output:c}=n,l=oe(n),u={"output.status.flaggedCount":c.status.flaggedCount,"output.status.invalidCount":c.status.invalidCount,"output.status.candidateOverflow":c.status.candidateOverflow},d={"output.reasons":c.reasons,"output.mask":c.mask,"output.scores":c.scores,"output.rowStatus":c.rowStatus};s(t,e,Object.values({...l,...d,...u}));let f=o.sparse||o.oversized,p=o.isolated||f||o.unsupported&&!l.fieldDensities;return i(e,t,r.positions.length?{...u,...d,"scene.positions":r.positions,"scene.scales":r.scales,"scene.rotations":r.rotations,"scene.opacities":r.opacities,"scene.mask":r.mask,"neighbors.counts":a.counts,"neighbors.status":a.status,"neighbors.indices":p?a.indices:void 0,"neighbors.squaredDistances":f?a.squaredDistances:void 0,parameters:f||o.isolated||o.unsupported||o.faint||o.needle?l.parameters:void 0,fieldDensities:o.unsupported?l.fieldDensities:void 0,"density.rowStatus":o.unsupported?l[`density.rowStatus`]:void 0,maximumOverlaps:o.noOverlap?l.maximumOverlaps:void 0,overlapParameters:o.noOverlap?l.overlapParameters:void 0}:u),K(e,t,n,this.literals,this.overlapDefaults)}};function oe({scene:e,neighbors:t,parameters:n,fieldDensities:r,density:i,maximumOverlaps:a,overlapParameters:o}){return{"scene.positions":e.positions,"scene.scales":e.scales,"scene.rotations":e.rotations,"scene.opacities":e.opacities,"scene.mask":e.mask,"scene.colors":e.colors,"scene.semanticIds":e.semanticIds,"neighbors.indices":t.indices,"neighbors.counts":t.counts,"neighbors.squaredDistances":t.squaredDistances,"neighbors.status":t.status,parameters:n,fieldDensities:i?.fieldDensities??r,"density.rowStatus":i?.rowStatus,maximumOverlaps:a,overlapParameters:o}}var se=[[.15,.58,.93],[.96,.4,.12],[.8,.32,.69],[.55,.74,.16]],ce=O({entries:[`Isolated`,`Oversized`,`Faint`,`Multiple reasons`].map((e,t)=>({label:e,swatch:se[t]}))}),le=E({parameters:L,caption:`Outlier reasons on a synthetic mountain survey thinned more finely along the rocky ridge. Of 36 added splats, some are oversized, some faint, and some float 100 m above the valley. At the default threshold, a splat is isolated if no sampled centre is within 26 m.`,createInputs:({aspect:e})=>P(F(N(e),{preserveRidge:!0})),build(e,t){let n=j(e,t),r=I(e,n.scene,t,26,64),i=e.upload(`outlier-settings`,`float32`,$()),a=e.allocate(`reasons`,`uint32`,t.count),o=e.allocate(`keep-mask`,`uint32`,t.count),s=e.allocate(`scores`,`float32`,t.count),c=e.allocate(`row-status`,`uint32`,t.count),l=M(e,`outlier`,[`flaggedCount`,`invalidCount`,`candidateOverflow`]);e.graph.add(new ae({scene:n.scene,neighbors:r,criteria:{isolated:!0,oversized:!0,faint:!0},parameters:i.view,output:{reasons:a.view,mask:o.view,scores:s.view,rowStatus:c.view,status:l.views}}));let u=A(e,`survey`,t,n.positions),d=e.allocate(`reason-classes`,`uint32`,t.count);k(e,{id:`classify-reason-display`,count:t.count,bindings:{reasons:{buffer:a,type:`u32`,access:`read`},classes:{buffer:d,type:`u32`,access:`read_write`}},body:`let reason = reasons[reasonsOffset + index];
var category = 3u;
switch reason {
  case 0u: { category = 0xffffffffu; }
  case 1u: { category = 0u; }
  case 8u: { category = 1u; }
  case 16u: { category = 2u; }
  default: {}
}
classes[classesOffset + index] = category;`});let f=e.allocate(`outlier-readback`,`float32`,i.length+2);return k(e,{id:`outlier-readback-display`,count:1,bindings:{settings:{buffer:i,type:`f32`,access:`read`},flaggedCount:{buffer:l.buffers.flaggedCount,type:`u32`,access:`read`},candidateOverflow:{buffer:l.buffers.candidateOverflow,type:`u32`,access:`read`},readback:{buffer:f,type:`f32`,access:`read_write`}},body:`readback[readbackOffset] = f32(flaggedCount[flaggedCountOffset]);
readback[readbackOffset + 1u] = f32(candidateOverflow[candidateOverflowOffset]);
for (var word = 0u; word < ${i.length}u; word++) {
  readback[readbackOffset + 2u + word] = settings[settingsOffset + word];
}`}),{outputs:{...u,classes:d,readback:f},update:e=>i.write($(e))}},interaction:D(L,{kind:`pad`,hint:`adjust outlier thresholds`,x:`maximumScale`,y:`minimumOpacity`,decorate(e,t,{outputs:n,peek:r}){let i=$(e),a=r(n.readback),o=a&&i.every((e,t)=>e===a[t+2]),s=o?a[0]:`…`,c=o&&a[1]?` (candidate loss)`:``;return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`flaggedCount ${s}${c} · maximumScale ${e.maximumScale} m · minimumOpacity ${e.minimumOpacity.toFixed(2)}`}}}),draw:({outputs:e})=>[{layer:`dots`,positions:e.positions,values:e.elevations,range:[-160,420],radius:3.1,alpha:.8,context:!0},{layer:`dots`,positions:e.positions,values:e.classes,range:[0,3],categories:se,fade:!0,radius:9.5},{layer:`text`,...ce}]});export{le as default};