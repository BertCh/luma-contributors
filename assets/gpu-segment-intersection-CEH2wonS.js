import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t}from"./ports-ZYNG_8nR.js";import{c as n,d as r,n as i,v as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-scan-DYqXBYCv.js";import{s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as c}from"./scan-total-B7xJNn_n.js";import{n as l,r as u,t as d}from"./spatial-join-construction-snapshot-BOK9K7uS.js";import{A as f,O as p,d as m,j as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as g,r as _,t as v}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{n as y}from"./segment-bvh-DZr3zTR3.js";import{n as b,t as x}from"./segment-table-Cc6dMpBi.js";import{g as S}from"./wgsl-common-BKrfDSni.js";import{b as C}from"./spatial-context-DmS4L1rK.js";import{a as w}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as T}from"./segment-storage-validation--BHhSzUa.js";var E=`GPUSegmentIntersection`,D=1024,O=class{id;props;spatialContext;isSelfMode;leftSlotCount;rightSlotCount;pairCapacity;leafCapacity;spatialSort;constructor(r){let o=i(r,[`id`,`spatialContext`]);this.id=o.id??`segment-intersection`;let s=o.spatialContext&&n(o.spatialContext);this.spatialContext=C(this.id,s);let c=i(r,[`left`,`right`,`sameFeatureOnly`,`spatialSort`,`leafCapacity`,`output`]),p=d(c.left),g=c.right&&d(c.right),_=i(c.output,[`pairs`,`status`,`kinds`,`points`,`endPoints`,`leftFeatures`,`rightFeatures`,`leftRings`,`rightRings`]),v=Object.freeze({...o,...c,spatialContext:s,left:d(p),...g?{right:d(g)}:{},output:Object.freeze({..._,pairs:l(_.pairs),..._.status?{status:u(_.status)}:{}})});this.props=v;let{id:y}=this;this.isSelfMode=!v.right;for(let[e,n]of[[`left`,v.left],[`right`,v.right]]){if(!n)continue;h(n.positions,[`float32x2`],`${y} ${e}.positions`),n.kind===`lines`&&n.featureOffsets&&(t(y,n),h(n.featureOffsets,[`uint32`],`${y} ${e}.featureOffsets`));let r=n.kind===`lines`?[[`lineOffsets`,n.lineOffsets]]:[[`featureOffsets`,n.featureOffsets],[`polygonOffsets`,n.polygonOffsets],[`ringOffsets`,n.ringOffsets]];for(let[t,n]of r)if(a(n,`${y} ${e}.${t}`),n.length<1)throw Error(`${y} ${e}.${t} requires a terminal entry`);if(n.positions.length<1)throw Error(`${y} ${e} must contain at least one vertex`)}if(v.sameFeatureOnly&&!this.isSelfMode)throw Error(`${y} sameFeatureOnly requires self mode (omit right)`);this.leftSlotCount=b(v.left),this.rightSlotCount=b(v.right??v.left),this.spatialSort=v.spatialSort??this.rightSlotCount>=D,this.leafCapacity=v.leafCapacity??m(this.rightSlotCount),f(y,`leafCapacity`,this.leafCapacity);let{pairs:x}=v.output;if(e(y,!!(x.leftRows&&x.rightRows),`pairs.leftRows and pairs.rightRows are required`),e(y,this.leafCapacity>=this.rightSlotCount||x.status.candidateOverflow!==void 0,`output.pairs.status.candidateOverflow is required when leafCapacity is below the right segment slot count`),a(x.leftRows,`${y} pairs.leftRows`),a(x.rightRows,`${y} pairs.rightRows`),this.pairCapacity=x.leftRows.length,this.pairCapacity<1||x.rightRows.length!==this.pairCapacity)throw Error(`${y} pairs.leftRows and pairs.rightRows must have equal nonzero length`);for(let[e,t]of[[`count`,x.status.count],[`overflow`,x.status.overflow],[`candidateOverflow`,x.status.candidateOverflow],[`requiredCount`,x.status.requiredCount],[`status.uncertainCount`,v.output.status?.uncertainCount]])if(t&&(a(t,`${y} ${e}`),t.length<1))throw Error(`${y} ${e} must contain one uint32 row`);for(let[e,t]of[[`kinds`,v.output.kinds],[`leftFeatures`,v.output.leftFeatures],[`rightFeatures`,v.output.rightFeatures],[`leftRings`,v.output.leftRings],[`rightRings`,v.output.rightRings]])if(t&&(a(t,`${y} ${e}`),t.length!==this.pairCapacity))throw Error(`${y} ${e} length must equal the pair capacity`);for(let[e,t]of[[`points`,v.output.points],[`endPoints`,v.output.endPoints]])if(t&&(h(t,[`float32x2`],`${y} ${e}`),t.length!==this.pairCapacity))throw Error(`${y} ${e} length must equal the pair capacity`)}getInputViews(){let e=[];for(let t of[this.props.left,this.props.right])t&&(e.push(t.positions),t.kind===`lines`?(e.push(t.lineOffsets),t.featureOffsets&&e.push(t.featureOffsets)):e.push(t.featureOffsets,t.polygonOffsets,t.ringOffsets));return e}getOutputViews(){let{pairs:e,status:t,...n}=this.props.output,r=t?.uncertainCount;return[e.leftRows,e.rightRows,e.status.count,e.status.overflow,e.status.candidateOverflow,e.status.requiredCount,r,n.kinds,n.points,n.endPoints,n.leftFeatures,n.rightFeatures,n.leftRings,n.rightRings]}getCommandNodes(e){let{id:t,props:n,isSelfMode:i,leftSlotCount:a,rightSlotCount:l,pairCapacity:u}=this,{pairs:d}=n.output;w(e,t,Object.fromEntries([...this.getInputViews(),...this.getOutputViews()].map((e,t)=>[String(t),e])));for(let[r,i]of[[`left`,n.left],[`right`,n.right]])i&&p(t,`${r}.positions rows`,i.positions.length,g(e.device));T(e,t,a,l,u,this.leafCapacity,this.spatialSort);let f=[],m=n.right??n.left,h=r(e,`${t}-right-table`,`uint32`,l*8),b=r(e,`${t}-bounds-minima`,`float32x2`,l),C=r(e,`${t}-bounds-maxima`,`float32x2`,l);f.push(x(e,{id:`${t}-right-table`,operation:E,geometry:m,table:h,minima:b,maxima:C}));let D=h;i||(D=r(e,`${t}-left-table`,`uint32`,a*8),f.push(x(e,{id:`${t}-left-table`,operation:E,geometry:n.left,table:D})));let{bvh:O,nodes:k}=y(e,{id:t,operation:E,minima:b,maxima:C,leafCapacity:this.leafCapacity,spatialSort:this.spatialSort});f.push(...k);let A=r(e,`${t}-state`,`uint32`,4),j=r(e,`${t}-counts`,`uint32`,a),M=r(e,`${t}-offsets`,`uint32`,a);f.push(s(e,{id:`${t}-clear`,operation:E,variant:`clear`,bindings:[{name:`state`,view:A,type:`u32`,access:`read_write`}],invocationCount:4,body:`state[stateOffset + index] = 0u;`}));let N=`${v}
${_(`left`)}
${_(`right`)}
const SELF: bool = ${i};
const SAME_FEATURE: bool = ${!!n.sameFeatureOnly};
const RIGHT_COUNT: u32 = ${l}u;
const INTERNAL_NODE_COUNT: u32 = ${O.internalNodeCount}u;
const PAIR_CAPACITY: u32 = ${u}u;
fn pairHit(left: u32, right: u32, withGeometry: bool) -> SegmentHit {
  var none = SegmentHit(KIND_NONE, vec2f(0.0), vec2f(0.0), 0u);
  // The ID test needs no table read, so it goes first: half of all self-mode candidates fail it.
  if (SELF && right <= left) { return none; }
  if (!leftValid(left) || !rightValid(right)) { return none; }
  if (SAME_FEATURE && leftFeature(left) != rightFeature(right)) { return none; }
  var hit = classifySegments(leftStart(left), leftEnd(left), rightStart(right), rightEnd(right), withGeometry);
  if (SELF && (hit.kind == KIND_TOUCH || hit.kind == KIND_COLLINEAR_TOUCH) &&
      (leftSuccessor(left) == right || rightSuccessor(right) == left)) {
    hit.kind = KIND_NONE;
  }
  return hit;
}
${S}`,P=[{name:`leftTable`,view:D,type:`u32`,access:`read`},{name:`rightTable`,view:h,type:`u32`,access:`read`},{name:`nodeMinima`,view:O.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:O.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:O.leafIds,type:`u32`,access:`read`}],F=i&&this.spatialSort&&this.leafCapacity>=a,I=(e,t,n)=>`${F?`let leftRow = leafIds[leafIdsOffset + index];
  if (leftRow >= RIGHT_COUNT) {
    return;
  }`:`let leftRow = index;`}
  ${t}
  if (leftValid(leftRow)) {
    let start = leftStart(leftRow);
    let end = leftEnd(leftRow);
    let queryMinimum = min(start, end);
    let queryMaximum = max(start, end);
    var node = 0u;
    loop {
      if (nodeOverlaps(node, queryMinimum, queryMaximum)) {
        if (node < INTERNAL_NODE_COUNT) {
          node = node * 2u + 1u;
          continue;
        }
        let rightRow = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
        if (rightRow < RIGHT_COUNT) {
          let hit = pairHit(leftRow, rightRow, false);
          if (hit.kind != KIND_NONE) {
            ${e}
          }
        }
      }
      // Climb while the node is a right child, then step to the right sibling.
      loop {
        if (node == 0u || (node & 1u) == 1u) { break; }
        node = (node - 1u) / 2u;
      }
      if (node == 0u) { break; }
      node = node + 1u;
    }
  }
  ${n}`;f.push(s(e,{id:`${t}-count`,operation:E,variant:`count`,bindings:[...P,{name:`counts`,view:j,type:`u32`,access:`read_write`}],invocationCount:a,declarations:N,body:I(`found = found + 1u;`,`var found = 0u;`,`counts[countsOffset + leftRow] = found;`)})),f.push(...new o({id:`${t}-scan`,input:j,output:M,mode:`exclusive`}).getCommandNodes(e)),f.push(s(e,{id:`${t}-total`,operation:E,variant:`total`,bindings:[{name:`counts`,view:j,type:`u32`,access:`read`},{name:`offsets`,view:M,type:`u32`,access:`read`},{name:`state`,view:A,type:`u32`,access:`read_write`}],invocationCount:1,body:`state[stateOffset] = offsets[offsetsOffset + ${a-1}u] + counts[countsOffset + ${a-1}u];`})),f.push(c(e,{id:t,operation:E,counts:j,offsets:M,rowCount:a,total:A}));let{kinds:L,points:R,endPoints:z}=n.output,B=n.output.status?.uncertainCount,V=L||R||z||B?r(e,`${t}-hit-codes`,`uint32`,u):void 0,H=[...P,{name:`offsets`,view:M,type:`u32`,access:`read`},{name:`pairRight`,view:d.rightRows,type:`u32`,access:`read_write`}];if(V&&H.push({name:`hitCodes`,view:V,type:`u32`,access:`read_write`}),f.push(s(e,{id:`${t}-write`,operation:E,variant:`write`,bindings:H,invocationCount:a,declarations:N,body:I(`let slot = offsets[offsetsOffset + leftRow] + found;
            if (slot < PAIR_CAPACITY) {
              pairRight[pairRightOffset + slot] = rightRow;
              ${V?`hitCodes[hitCodesOffset + slot] = hit.kind | (hit.selector << 8u);`:``}
            }
            found = found + 1u;`,`var found = 0u;`,``)})),f.push(s(e,{id:`${t}-expand-left`,operation:E,variant:`expand-left`,bindings:[{name:`offsets`,view:M,type:`u32`,access:`read`},{name:`state`,view:A,type:`u32`,access:`read`},{name:`pairLeft`,view:d.leftRows,type:`u32`,access:`read_write`}],invocationCount:u,declarations:`const PAIR_CAPACITY: u32 = ${u}u;
const LEFT_COUNT: u32 = ${a}u;`,body:`if (index >= min(state[stateOffset], PAIR_CAPACITY)) { return; }
  var low = 0u;
  var high = LEFT_COUNT;
  loop {
    if (low >= high) { break; }
    let middle = (low + high) / 2u;
    if (offsets[offsetsOffset + middle] <= index) { low = middle + 1u; } else { high = middle; }
  }
  pairLeft[pairLeftOffset + index] = max(low, 1u) - 1u;`})),this.spatialSort){let n=[{name:`counts`,view:j,type:`u32`,access:`read`},{name:`offsets`,view:M,type:`u32`,access:`read`},{name:`pairRight`,view:d.rightRows,type:`u32`,access:`read_write`}];V&&n.push({name:`hitCodes`,view:V,type:`u32`,access:`read_write`}),f.push(s(e,{id:`${t}-sort-hits`,operation:E,variant:`sort-hits`,bindings:n,invocationCount:a,declarations:`const PAIR_CAPACITY: u32 = ${u}u;
const GAPS = array<u32, 8>(701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u);`,body:`let first = offsets[offsetsOffset + index];
  let last = min(first + counts[countsOffset + index], PAIR_CAPACITY);
  if (last <= first + 1u) { return; }
  // Shell sort with Ciura gaps; ranges are short unless one segment crosses very many others.
  for (var gapIndex = 0u; gapIndex < 8u; gapIndex++) {
    let gap = GAPS[gapIndex];
    for (var slot = first + gap; slot < last; slot++) {
      let value = pairRight[pairRightOffset + slot];
      ${V?`let valueCode = hitCodes[hitCodesOffset + slot];`:``}
      var hole = slot;
      loop {
        if (hole < first + gap) { break; }
        let earlier = pairRight[pairRightOffset + hole - gap];
        if (earlier <= value) { break; }
        pairRight[pairRightOffset + hole] = earlier;
        ${V?`hitCodes[hitCodesOffset + hole] = hitCodes[hitCodesOffset + hole - gap];`:``}
        hole = hole - gap;
      }
      pairRight[pairRightOffset + hole] = value;
      ${V?`hitCodes[hitCodesOffset + hole] = valueCode;`:``}
    }
  }`}))}if(V&&(L||B)){let n=[{name:`hitCodes`,view:V,type:`u32`,access:`read`},{name:`state`,view:A,type:`atomic<u32>`,access:`read_write`}];L&&n.push({name:`kinds`,view:L,type:`u32`,access:`read_write`}),f.push(s(e,{id:`${t}-kinds`,operation:E,variant:`kinds`,bindings:n,invocationCount:u,declarations:`${v}
const PAIR_CAPACITY: u32 = ${u}u;`,body:`if (index >= min(atomicLoad(&state[stateOffset]), PAIR_CAPACITY)) { return; }
  let kind = hitCodes[hitCodesOffset + index] & 0xffu;
  if (kind == KIND_UNCERTAIN) { atomicAdd(&state[stateOffset + 1u], 1u); }
  ${L?`kinds[kindsOffset + index] = kind;`:``}`}))}if(V&&(R||z)){let n=[{name:`pairLeft`,view:d.leftRows,type:`u32`,access:`read`},{name:`pairRight`,view:d.rightRows,type:`u32`,access:`read`},{name:`leftTable`,view:D,type:`u32`,access:`read`},{name:`rightTable`,view:h,type:`u32`,access:`read`},{name:`hitCodes`,view:V,type:`u32`,access:`read`},{name:`state`,view:A,type:`u32`,access:`read`}];R&&n.push({name:`points`,view:R,type:`f32`,access:`read_write`}),z&&n.push({name:`endPoints`,view:z,type:`f32`,access:`read_write`}),f.push(s(e,{id:`${t}-points`,operation:E,variant:`points`,bindings:n,invocationCount:u,declarations:`${v}
${_(`left`)}
${_(`right`)}
const PAIR_CAPACITY: u32 = ${u}u;`,body:`if (index >= min(state[stateOffset], PAIR_CAPACITY)) { return; }
  let code = hitCodes[hitCodesOffset + index];
  let left = pairLeft[pairLeftOffset + index];
  let right = pairRight[pairRightOffset + index];
  let hit = getSegmentHitGeometry(code & 0xffu, code >> 8u, leftStart(left), leftEnd(left), rightStart(right), rightEnd(right));
  ${R?`points[pointsOffset + index * 2u] = hit.point.x; points[pointsOffset + index * 2u + 1u] = hit.point.y;`:``}
  ${z?`endPoints[endPointsOffset + index * 2u] = hit.endPoint.x; endPoints[endPointsOffset + index * 2u + 1u] = hit.endPoint.y;`:``}`}))}for(let[r,i,a,o,c]of[[`left`,d.leftRows,D,n.output.leftFeatures,n.output.leftRings],[`right`,d.rightRows,h,n.output.rightFeatures,n.output.rightRings]]){if(!o&&!c)continue;let n=[{name:`ids`,view:i,type:`u32`,access:`read`},{name:`${r}Table`,view:a,type:`u32`,access:`read`},{name:`state`,view:A,type:`u32`,access:`read`}];o&&n.push({name:`featureColumn`,view:o,type:`u32`,access:`read_write`}),c&&n.push({name:`ringColumn`,view:c,type:`u32`,access:`read_write`}),f.push(s(e,{id:`${t}-${r}-columns`,operation:E,variant:`${r}-columns`,bindings:n,invocationCount:u,declarations:`const SEGMENT_NONE: u32 = 0xffffffffu;
const PAIR_CAPACITY: u32 = ${u}u;
${_(r)}`,body:`if (index >= min(state[stateOffset], PAIR_CAPACITY)) { return; }
  let row = ids[idsOffset + index];
  ${o?`featureColumn[featureColumnOffset + index] = ${r}Feature(row);`:``}
  ${c?`ringColumn[ringColumnOffset + index] = ${r}Ring(row);`:``}`}))}let U=[{name:`state`,view:A,type:`u32`,access:`read`}];d.status.candidateOverflow&&U.push({name:`bvhOverflow`,view:O.overflow,type:`u32`,access:`read`});let W=[[`count`,d.status.count],[`overflow`,d.status.overflow],[`candidateOverflow`,d.status.candidateOverflow],[`requiredCount`,d.status.requiredCount],[`uncertainCount`,B]];for(let[e,t]of W)t&&U.push({name:e,view:t,type:`u32`,access:`read_write`});let G=e=>W.some(([t,n])=>t===e&&n);return f.push(s(e,{id:`${t}-finalize`,operation:E,variant:`finalize`,bindings:U,invocationCount:1,declarations:`const PAIR_CAPACITY: u32 = ${u}u;`,body:`let total = state[stateOffset];
  let overflowed = total > PAIR_CAPACITY;
  ${G(`count`)?`count[countOffset] = min(total, PAIR_CAPACITY);`:``}
  ${G(`overflow`)?`overflow[overflowOffset] = select(0u, 1u, overflowed);`:``}
  ${G(`candidateOverflow`)?`candidateOverflow[candidateOverflowOffset] = select(0u, 1u, bvhOverflow[bvhOverflowOffset] != 0u);`:``}
  ${G(`requiredCount`)?`requiredCount[requiredCountOffset] = total;`:``}
  ${G(`uncertainCount`)?`uncertainCount[uncertainCountOffset] = state[stateOffset + 1u];`:``}`})),f}};export{O as t};