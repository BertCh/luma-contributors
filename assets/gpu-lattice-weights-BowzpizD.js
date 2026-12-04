import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as r}from"./spatial-weights-count-BVvMxTeV.js";import{t as i}from"./spatial-statistics-bindings-Du05cp3H.js";import{r as a}from"./scan-total-B7xJNn_n.js";import{d as o}from"./construction-snapshot-DoJVhTks.js";import{s,u as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{s as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as u}from"./wgsl-common-BKrfDSni.js";import{t as d}from"./spatial-weights-parameters-9JVKl6hV.js";import{D as f,_ as p,h as m,j as h,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as v,i as y,l as b,n as x,t as S}from"./spatial-weights-PUAK1p6Y.js";var C=2,w=2**-149,T=`GPULatticeWeights`,E=`
${u}
fn latticeDistance(columnDelta: i32, rowDelta: i32, cellWidth: f32, cellHeight: f32) -> f32 {
  let horizontal = abs(f32(columnDelta) * cellWidth);
  let vertical = abs(f32(rowDelta) * cellHeight);
  let scale = max(horizontal, vertical);
  // Leave headroom for both squares at the upper end and for devices that flush small squares
  // at the lower end. Preserve the multiplication order in the ordinary range.
  if (scale >= ${c(2**-50)} && scale <= ${c(2**63)}) {
    return sqrt(f32(columnDelta * columnDelta) * cellWidth * cellWidth +
                f32(rowDelta * rowDelta) * cellHeight * cellHeight);
  }
  let shorter = min(horizontal, vertical);
  if (shorter == 0.0 || !isFiniteValue(scale)) {
    return scale;
  }
  let ratio = shorter / scale;
  return scale * sqrt(1.0 + ratio * ratio);
}`,D=class{id;props;outputWeights;cellSizeParameters;constructor(r){r=t(r,[`id`,`width`,`height`,`criterion`,`radius`,`mask`,`cellSize`,`output`]),r={...r,output:n(r.output),cellSize:Array.isArray(r.cellSize)?[...r.cellSize]:r.cellSize};let i=r.id??`lattice-weights`;if(this.id=i,this.props=r,r.criterion!==`rook`&&r.criterion!==`queen`)throw Error(`${i} criterion must be 'rook' or 'queen'`);p(i,`width`,r.width),p(i,`height`,r.height),p(i,`width * height`,r.width*r.height,1,2**31-1);let a=r.radius??1;if(p(i,`radius`,a,1,32),m(r.cellSize))h(r.cellSize,[`float32`],`${i} cellSize`),p(i,`cellSize.length`,r.cellSize.length,2),this.cellSizeParameters=r.cellSize;else{let t=r.cellSize??[1,1];e(i,t.length===2,`cellSize must have exactly 2 elements`),_(i,`cellSize[0]`,t[0],w),_(i,`cellSize[1]`,t[1],w),this.cellSizeParameters=d({cellSize:t})}let o=r.width*r.height;if(r.mask&&(h(r.mask,[`uint32`],`${i} mask`),r.mask.length!==o))throw Error(`${i} mask length must equal width * height`);let s=O(r.output);if(b(i,s,[[`offsets`,`overflow`,`requiredCount`],[`neighbors`,`weights`,`distances`]],!0)!==o)throw Error(`${i} output rows must equal width * height`);g(i,[r.output.neighbors,r.output.weights,r.output.distances],[r.output.offsets]),this.outputWeights=S(r.output,{information:{rowCount:o,transform:`binary`,symmetric:!0,hasSelfWeights:!1,provenance:{source:T,criterion:r.criterion,order:a}},status:r.output.status}),g(i,[...v(r.output),...y(s,!0)],[r.mask,m(r.cellSize)?r.cellSize:void 0])}getCapacityPlan(e={}){let t=this.props.width*this.props.height,n=this.props.output.distances&&this.cellSizeParameters instanceof Float32Array?this.cellSizeParameters.byteLength:0,r=x({rowCount:t,capacity:this.props.output.neighbors.length,requiredCount:e.requiredCount,distances:!!this.props.output.distances});return{slots:r,estimatedWorkItems:t+r.capacity,estimatedOutputBytes:r.estimatedOutputBytes,estimatedPeakTransientBytes:C*t*Uint32Array.BYTES_PER_ELEMENT+n}}getCommandNodes(e){return[...this.getWeightsCommandNodes(e),...r(e,this.id,this.props.output)]}getWeightsCommandNodes(e){i(e,this.id,{...this.props,output:O(this.props.output)},{"row scratch":this.props.width*this.props.height*4});let{id:t,props:n}=this,{width:r,height:c,mask:u}=n,d=n.output,{overflow:p,requiredCount:h}=d.status;f(t,e,[u,m(n.cellSize)?n.cellSize:void 0,...v(d),...y(O(d),!0)]);let g=r*c,_=d.neighbors.length,b=n.radius??1,x=d.distances?l(e,`${t}-parameters`,this.cellSizeParameters):void 0,S=o(e,`${t}-counts`,`uint32`,g),C=o(e,`${t}-starts`,`uint32`,g),w=u?[{name:`mask`,view:u,type:`u32`,access:`read`}]:[],D=`const WIDTH: i32 = ${r};
const HEIGHT: i32 = ${c};
const RADIUS: i32 = ${b};
const QUEEN: bool = ${n.criterion===`queen`};`,k=e=>`let cellX = i32(index) % WIDTH;
  let cellY = i32(index) / WIDTH;
  if (${u?`mask[maskOffset + index] != 0u`:`true`}) {
    for (var dy = -RADIUS; dy <= RADIUS; dy++) {
      let y = cellY + dy;
      if (y < 0 || y >= HEIGHT) {
        continue;
      }
      for (var dx = -RADIUS; dx <= RADIUS; dx++) {
        let x = cellX + dx;
        if (x < 0 || x >= WIDTH || (dx == 0 && dy == 0)) {
          continue;
        }
        if (!QUEEN && abs(dx) + abs(dy) > RADIUS) {
          continue;
        }
        let neighbor = u32(y * WIDTH + x);
        if (${u?`mask[maskOffset + neighbor] != 0u`:`true`}) {
          ${e}
        }
      }
    }
  }`,A=o(e,`${t}-scan-total`,`uint32`,1);return[...d.status.candidateOverflow?[s(e,{id:`${t}-candidate-status`,operation:T,invocationCount:1,bindings:[{name:`candidateOverflow`,view:d.status.candidateOverflow,type:`u32`,access:`read_write`}],body:`candidateOverflow[candidateOverflowOffset] = 0u;`})]:[],...x?.nodes??[],s(e,{id:`${t}-counts`,operation:T,variant:`counts`,bindings:[...w,{name:`counts`,view:S,type:`u32`,access:`read_write`}],invocationCount:g,declarations:D,body:`var count = 0u;
  ${k(`count++;`)}
  counts[countsOffset + index] = count;`}),...a(e,{id:`${t}-scan`,operation:T,counts:S,offsets:C,rowCount:g,total:A}),s(e,{id:`${t}-offsets`,operation:T,variant:`offsets`,bindings:[{name:`scanTotal`,view:A,type:`u32`,access:`read`},{name:`starts`,view:C,type:`u32`,access:`read`},{name:`offsets`,view:d.offsets,type:`u32`,access:`read_write`},{name:`overflow`,view:p,type:`u32`,access:`read_write`},...h?[{name:`requiredCount`,view:h,type:`u32`,access:`read_write`}]:[]],invocationCount:g+1,declarations:`const ROWS: u32 = ${g}u;
const CAPACITY: u32 = ${_}u;`,body:`if (index < ROWS) {
    offsets[offsetsOffset + index] = min(starts[startsOffset + index], CAPACITY);
  } else {
    let total = scanTotal[scanTotalOffset];
    offsets[offsetsOffset + ROWS] = min(total, CAPACITY);
    overflow[overflowOffset] = select(0u, 1u, total > CAPACITY);
    ${h?`requiredCount[requiredCountOffset] = total;`:``}
  }`}),s(e,{id:`${t}-emit`,operation:T,variant:`emit`,bindings:[...x?[{name:`parameters`,view:x.parameters,type:`f32`,access:`read`}]:[],...w,{name:`offsets`,view:d.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:d.neighbors,type:`u32`,access:`read_write`},{name:`weights`,view:d.weights,type:`f32`,access:`read_write`},...d.distances?[{name:`distances`,view:d.distances,type:`f32`,access:`read_write`}]:[]],invocationCount:g,declarations:d.distances?`${D}\n${E}`:D,body:`var next = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  ${k(`if (next < end) {
            neighbors[neighborsOffset + next] = neighbor;
            weights[weightsOffset + next] = 1.0;
            ${d.distances?`distances[distancesOffset + next] = latticeDistance(dx, dy, parameters[parametersOffset], parameters[parametersOffset + 1u]);`:``}
            next++;
          }`)}`})]}};function O(e){return{...e,status:e.status}}export{D as t};