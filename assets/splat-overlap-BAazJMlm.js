import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a,s as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,D as c,N as l,_ as u,j as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as h}from"./gpu-reduction-3lRYdrui.js";import{d as g,s as _,t as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as y,n as b,r as x,t as S}from"./splat-scene-BBLMb_cA.js";import{n as C,t as w}from"./splat-overlap-coefficient-wgsl-Cu8pTFN3.js";import{t as T}from"./splat-overlap-neighbor-snapshot-B0nJmy_5.js";import{n as E}from"./define-run-CmSjKmXo.js";import{M as D,N as O}from"./pointer-overlay-BrluZLp7.js";import{n as k,r as A,t as j}from"./display-DupAEhRQ.js";import{l as M,r as N}from"./graph-k_NDdRny.js";import{c as P}from"./scene-B2czsKer.js";import{n as F,r as I,t as L}from"./splat-overlap-support-BZZcziH6.js";import{Bn as R}from"./entry-preview-BpX85BBF.js";var z={invalid:1,masked:2,truncated:4,incompleteNeighborhood:8},B=z.invalid|z.masked,V=z.truncated|z.incompleteNeighborhood,H=`
fn readPosition(row: u32) -> vec3f {
  let base = positionsOffset + 3u * row;
  return vec3f(positions[base], positions[base + 1u], positions[base + 2u]);
}
fn readScale(row: u32) -> vec3f {
  let base = scalesOffset + 3u * row;
  return vec3f(scales[base], scales[base + 1u], scales[base + 2u]);
}
fn readRotation(row: u32) -> vec4f {
  let base = rotationsOffset + 4u * row;
  return vec4f(rotations[base], rotations[base + 1u], rotations[base + 2u], rotations[base + 3u]);
}
`;function U(e,t,r,i,a){let{scene:s,neighbors:c,output:l}=i,{positions:u,scales:d,rotations:f,opacities:p,mask:m}=s,{indices:b,counts:x,capacity:S,status:T}=c,{overlaps:E,maximumOverlaps:D,maximumOverlapRows:O,overlapSums:k,overlapCounts:A,rowStatus:j,status:M}=l,{candidateOverflow:N,invalidCount:P}=M;if(r===0)return[N,P].map((n,r)=>v(e,{id:`${t}-empty-${r}`,operation:t,view:n,type:`u32`,value:`0u`}));let F=i.weightedBy===`opacity`,{parameters:I,nodes:L}=o(e,`${t}-parameters`,a),R=n(e,`${t}-incomplete-flags`,`uint32`,r),U=n(e,`${t}-invalid-flags`,`uint32`,r),W=[g(`positions`,u),g(`scales`,d),g(`rotations`,f)],G=g(`neighborCounts`,x),K=[g(`neighborIndices`,b),G,g(`rowStatus`,j)],q=`
const NEIGHBOR_CAPACITY: u32 = ${S}u;
const NO_ROW: u32 = 0xffffffffu;
fn isEligibleRow(row: u32) -> bool {
  return (rowStatus[rowStatusOffset + row] & ${B}u) == 0u;
}
fn getNeighborRow(row: u32, slot: u32) -> u32 {
  let neighbor = neighborIndices[neighborIndicesOffset + row * NEIGHBOR_CAPACITY + slot];
  if (neighbor >= INVOCATION_COUNT || neighbor == row) { return NO_ROW; }
  return select(NO_ROW, neighbor, isEligibleRow(neighbor));
}
`,J=_(e,{id:`${t}-classify`,operation:t,invocationCount:r,bindings:[...W,g(`opacities`,p),...m?[g(`mask`,m)]:[],G,...T?[g(`neighborStatus`,T)]:[],g(`rowStatus`,j,`read_write`)],declarations:y+H,body:`
      var flags = select(0u, ${z.truncated}u,
        neighborCounts[neighborCountsOffset + index] > ${S}u);
      ${T?`
        let producerFlags = neighborStatus[neighborStatusOffset + index];
        flags |= select(0u, ${z.truncated}u,
          (producerFlags & 2u) != 0u);
        flags |= select(0u, ${z.incompleteNeighborhood}u,
          (producerFlags & 5u) != 0u);`:``}
      ${m?`
        if (mask[maskOffset + index] == 0u) {
          rowStatus[rowStatusOffset + index] = flags | ${z.masked}u;
          return;
        }`:``}
      if (!isSplatRowValid(readPosition(index), readScale(index), readRotation(index),
          opacities[opacitiesOffset + index])) {
        flags |= ${z.invalid}u;
      }
      rowStatus[rowStatusOffset + index] = flags;`}),Y=_(e,{id:`${t}-pairs`,operation:t,invocationCount:r,bindings:[...W,...F?[g(`opacities`,p)]:[],...K,g(`overlaps`,E,`read_write`)],declarations:y+H+w+q,body:`
      let base = overlapsOffset + index * NEIGHBOR_CAPACITY;
      var listed = 0u;
      if (isEligibleRow(index)) {
        listed = min(neighborCounts[neighborCountsOffset + index], NEIGHBOR_CAPACITY);
      }
      if (listed > 0u) {
        let position = readPosition(index);
        let scale = readScale(index);
        let rotation = readRotation(index);
        let axes = getSplatOverlapAxes(scale, rotation);
        ${F?`let opacity = opacities[opacitiesOffset + index];`:``}
        for (var slot = 0u; slot < listed; slot++) {
          let neighbor = getNeighborRow(index, slot);
          var overlap = 0.0;
          if (neighbor != NO_ROW) {
            ${F?`
            let otherOpacity = opacities[opacitiesOffset + neighbor];
            // Test the operands so positive opacities that underflow in multiplication still
            // require a resolved coefficient. Mask off the sign bit to accept either zero.
            let opacityWords = bitcast<vec2u>(vec2f(opacity, otherOpacity)) & vec2u(0x7fffffffu);
            if (any(opacityWords == vec2u(0u))) {
              overlaps[base + slot] = 0.0;
              continue;
            }`:``}
            let otherScale = readScale(neighbor);
            let otherRotation = readRotation(neighbor);
            overlap = getSplatBhattacharyyaCoefficient(position - readPosition(neighbor),
              scale, rotation, axes, otherScale, otherRotation, getSplatOverlapAxes(otherScale, otherRotation));
            ${F?`if (!isSplatOverlapUnresolved(overlap)) { overlap *= (opacity * otherOpacity); }`:``}
          }
          overlaps[base + slot] = overlap;
        }
      }
      for (var slot = listed; slot < NEIGHBOR_CAPACITY; slot++) {
        overlaps[base + slot] = 0.0;
      }`}),X=_(e,{id:`${t}-row-summary`,operation:t,invocationCount:r,bindings:[...K,g(`overlaps`,E),g(`maximumOverlaps`,D,`read_write`),g(`maximumOverlapRows`,O,`read_write`),g(`overlapSums`,k,`read_write`)],declarations:q+C,body:`
      let base = overlapsOffset + index * NEIGHBOR_CAPACITY;
      var best = 0.0;
      var bestRow = NO_ROW;
      var total = 0.0;
      var unresolved = false;
      if (isEligibleRow(index)) {
        let listed = min(neighborCounts[neighborCountsOffset + index], NEIGHBOR_CAPACITY);
        for (var slot = 0u; slot < listed; slot++) {
          let neighbor = getNeighborRow(index, slot);
          if (neighbor == NO_ROW) { continue; }
          let value = overlaps[base + slot];
          if (isSplatOverlapUnresolved(value)) {
            unresolved = true;
            continue;
          }
          total += value;
          if (value > best || (value == best && neighbor < bestRow)) {
            best = value;
            bestRow = neighbor;
          }
        }
      }
      if (unresolved) {
        best = getUnresolvedSplatOverlap();
        bestRow = NO_ROW;
      }
      maximumOverlaps[maximumOverlapsOffset + index] = best;
      maximumOverlapRows[maximumOverlapRowsOffset + index] = bestRow;
      overlapSums[overlapSumsOffset + index] = total;`}),Z=_(e,{id:`${t}-threshold-and-flags`,operation:t,invocationCount:r,bindings:[...K,g(`overlaps`,E),g(`parameters`,I),g(`overlapCounts`,A,`read_write`),g(`incompleteFlags`,R,`read_write`),g(`invalidFlags`,U,`read_write`)],declarations:q+C,body:`
      let base = overlapsOffset + index * NEIGHBOR_CAPACITY;
      let minimumOverlap = parameters[parametersOffset];
      var count = 0u;
      var unresolved = false;
      if (isEligibleRow(index)) {
        let listed = min(neighborCounts[neighborCountsOffset + index], NEIGHBOR_CAPACITY);
        for (var slot = 0u; slot < listed; slot++) {
          if (getNeighborRow(index, slot) == NO_ROW) { continue; }
          let value = overlaps[base + slot];
          if (isSplatOverlapUnresolved(value)) {
            unresolved = true;
            continue;
          }
          if (value >= minimumOverlap) { count++; }
        }
      }
      overlapCounts[overlapCountsOffset + index] = count;
      let flags = rowStatus[rowStatusOffset + index];
      incompleteFlags[incompleteFlagsOffset + index] = u32(unresolved || (flags & ${V}u) != 0u);
      invalidFlags[invalidFlagsOffset + index] = u32((flags & ${z.invalid}u) != 0u);`});return[...L,J,Y,X,Z,...new h({id:`${t}-candidate-overflow`,input:R,output:N,operation:`max`}).getCommandNodes(e),...new h({id:`${t}-invalid-count`,input:U,output:P,operation:`sum`}).getCommandNodes(e)]}var W=`gpu-splat-overlap`,G=[`candidateOverflow`,`invalidCount`],K=524288;z.invalid,z.masked,z.truncated,z.incompleteNeighborhood;function q(e={}){return new Float32Array([J(W,e)])}function J(e,t){let n=t.minimumOverlap??.5;return m(e,`minimumOverlap`,n,0,1),Math.fround(n)}var Y=[`overlaps`,`maximumOverlaps`,`maximumOverlapRows`,`overlapSums`,`overlapCounts`,`rowStatus`],X=class{id;estimatedCommandNodeCount;spatialContext;rowCount;settings;bindingViews;inactiveViews;parameterValues;constructor(n){let i=r(n,[`id`,`scene`,`neighbors`,`spatialContext`,`parameters`,`minimumOverlap`,`weightedBy`,`output`]),o=i.id??W;this.id=o,this.spatialContext=t(o,i.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(o,i.scene!=null,`scene must be given`);let s=S(i.scene),c=b(o,s);this.rowCount=c,u(o,`scene.positions.length`,c,0,K,`GPU_SPLAT_OVERLAP_MAXIMUM_ROWS`);let m=T(o,i.neighbors,c,{scenePositions:s.positions}),{parameters:h}=i;h!==void 0&&(d(h,[`float32`],`${o} parameters`),l(o,`parameters`,h,1)),this.parameterValues=h??new Float32Array([J(o,i)]);let g=i.weightedBy??`none`;e(o,g===`none`||g===`opacity`,`weightedBy must be 'none' or 'opacity'`),e(o,i.output!=null,`output must be given`);let _=i.output.status;x(o,_,G);let v=r(i.output,Y),y=r(_,G),C=Object.freeze({...v,status:y}),w=[[`output.overlaps`,C.overlaps,`float32`,c*m.capacity],[`output.maximumOverlaps`,C.maximumOverlaps,`float32`,c],[`output.maximumOverlapRows`,C.maximumOverlapRows,`uint32`,c],[`output.overlapSums`,C.overlapSums,`float32`,c],[`output.overlapCounts`,C.overlapCounts,`uint32`,c],[`output.rowStatus`,C.rowStatus,`uint32`,c],[`output.status.candidateOverflow`,y.candidateOverflow,`uint32`,1],[`output.status.invalidCount`,y.invalidCount,`uint32`,1]];for(let[e,t,n,r]of w)d(t,[n],`${o} ${e}`),l(o,e,t,r);let E=Object.fromEntries(w.map(([e,t])=>[e,t])),D={"scene.positions":s.positions,"scene.scales":s.scales,"scene.rotations":s.rotations,"scene.opacities":s.opacities,"scene.mask":s.mask,"neighbors.indices":m.indices,"neighbors.counts":m.counts,"neighbors.status":m.status,parameters:h};if(p(o,E,{...D,"scene.colors":s.colors,"scene.semanticIds":s.semanticIds,"neighbors.squaredDistances":m.squaredDistances}),a(o,E,{separateDispatches:!0}),c>0){p(o,{"output.overlaps":C.overlaps},{"output.rowStatus":C.rowStatus});let e={"output.maximumOverlaps":C.maximumOverlaps,"output.maximumOverlapRows":C.maximumOverlapRows,"output.overlapSums":C.overlapSums};a(o,e),p(o,{...e,"output.overlapCounts":C.overlapCounts},{"output.rowStatus":C.rowStatus,"output.overlaps":C.overlaps})}this.bindingViews={...D,...E},this.inactiveViews=[s.colors,s.semanticIds,m.squaredDistances],this.settings=Object.freeze({id:o,scene:s,neighbors:m,weightedBy:g,output:C}),this.estimatedCommandNodeCount=c===0?2:4+Number(!h)+8,f(o,this.estimatedCommandNodeCount)}getCommandNodes(e){return c(this.id,e,this.inactiveViews),this.rowCount===0?(c(this.id,e,Object.values(this.bindingViews)),i(e,this.id,this.settings.output.status)):(i(e,this.id,this.bindingViews),s(e.device,this.id,`status flag scratch`,this.rowCount*4,`use a smaller packed scene`)),U(e,this.id,this.rowCount,this.settings,this.parameterValues)}},Z=24,Q=12,$=4294967295,ee=E({parameters:R,caption:`Each retained splat in this thinned synthetic survey is compared only with other retained splats within 24 m. Color shows maximum overlap and halo size shows pairs reaching minimumOverlap, with the largest halo for ${Q}+ pairs. The highest splat represents stacked centres on the map.`,createInputs:({aspect:e})=>{let t=F(e),n=new Float32Array(t.count*2),r=new Map;for(let e=0;e<t.count;e++){let[i,a]=t.positions.subarray(e*3,e*3+2);n.set(P(t,i,a),e*2);let o=`${n[e*2]},${n[e*2+1]}`,s=r.get(o);(s===void 0||t.positions[e*3+2]>t.positions[s*3+2])&&r.set(o,e)}let i=new Uint32Array(t.count);for(let e of r.values())i[e]=1;let a=Float32Array.from(n,(e,t)=>i[Math.floor(t/2)]?e:NaN),o=I(t,-185,-100,i),s=[n[o*2],n[o*2+1]];return{data:t,map:n,visibility:i,pointIndex:O(a),pickedRow:-1,posterCentre:s}},build(e,{data:t,visibility:n},r){let i=M(e,t),{neighbors:a}=L(e,i.positions,t,Z),o=e.upload(`overlap-settings`,`float32`,q()),s=e.allocate(`maximum-overlaps`,`float32`,t.count),c=e.allocate(`maximum-overlap-rows`,`uint32`,t.count),l=e.allocate(`overlap-counts`,`uint32`,t.count),u=N(e,`overlap`,[`candidateOverflow`,`invalidCount`]);e.graph.add(new X({scene:i.scene,neighbors:a,parameters:o.view,weightedBy:r.weightedBy===1?`opacity`:`none`,output:{overlaps:e.allocate(`overlaps`,`float32`,t.count*a.capacity).view,maximumOverlaps:s.view,maximumOverlapRows:c.view,overlapSums:e.allocate(`overlap-sums`,`float32`,t.count).view,overlapCounts:l.view,rowStatus:e.allocate(`overlap-row-status`,`uint32`,t.count).view,status:u.views}}));let d=e.upload(`overlap-map-visibility`,`uint32`,n),{positions:f}=A(e,`overlap-map`,t,i.positions,d),p=e.allocate(`overlap-halos`,`float32`,t.count),m=e.allocate(`overlap-halo-positions`,`float32x2`,t.count);return k(e,{id:`overlap-halo-display`,count:t.count,bindings:{counts:{buffer:l,type:`u32`,access:`read`},positions:{buffer:f,type:`f32`,access:`read`},halo:{buffer:p,type:`f32`,access:`read_write`},haloPositions:{buffer:m,type:`f32`,access:`read_write`}},body:`let count = counts[countsOffset + index];
let word = index * 2u;
let place = vec2f(positions[positionsOffset + word], positions[positionsOffset + word + 1u]);
let haloCentre = select(vec2f(${j}), place, count > 0u);
haloPositions[haloPositionsOffset + word] = haloCentre.x;
haloPositions[haloPositionsOffset + word + 1u] = haloCentre.y;
halo[haloOffset + index] = f32(count);`}),{outputs:{positions:f,maximum:s,maximumRows:c,counts:l,halo:p,haloPositions:m,...u.buffers},update:e=>o.write(q({minimumOverlap:e.minimumOverlap}))}},rebuildOn:[`weightedBy`],interaction:{kind:`probe`,hint:`probe a splat`,rest:({inputs:e,toUnit:t})=>t(e.posterCentre),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=D(t.pointIndex,e.x,e.y,t.pickedRow);t.pickedRow=a;let o=e=>[t.map[e*2],t.map[e*2+1]],s=o(a),c=[{shape:`crosshair`,at:s}],l=i(n.maximumRows)?.[a];if(l!==void 0&&l<t.data.count){let e=o(l);(e[0]!==s[0]||e[1]!==s[1])&&c.push({shape:`line`,from:s,to:e})}let u=i(n.maximum)?.[a],d=i(n.counts)?.[a],f=i(n.candidateOverflow)?.[0],p=i(n.invalidCount)?.[0],m=`maximumOverlaps …`;u!==void 0&&l!==void 0&&(m=Number.isFinite(u)?l===$?`No eligible neighbor`:`maximumOverlaps ${u.toFixed(2)}`:`Overlap unresolved`);let h=f?` (overflow)`:``,g=p?` · ${p} invalid`:``;return{glyphs:c,readout:`${m}${h} · ${d??`…`} ${d===1?`pair`:`pairs`} at minimumOverlap ${r.minimumOverlap.toFixed(2)}${g}`}}},draw:({outputs:e,theme:t})=>[{layer:`dots`,positions:e.haloPositions,values:e.halo,color:[...t.muted,1],radius:8,range:[0,Q],sizeByValue:!0,alpha:.68},{layer:`dots`,positions:e.positions,values:e.maximum,radius:2.4,range:[0,1]}]});export{ee as default};