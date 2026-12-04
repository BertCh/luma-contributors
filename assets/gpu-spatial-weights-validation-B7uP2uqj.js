import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-statistics-bindings-Du05cp3H.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{t as i}from"./spatial-statistics-row-dispatch-Dz7Fnm-0.js";import{i as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as o,_ as s,j as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as u}from"./wgsl-common-BKrfDSni.js";import{t as d}from"./spatial-weights-PUAK1p6Y.js";import{a as f,i as p,o as m}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as h}from"./spatial-weights-aliases-KVlzJVdO.js";import{a as g,c as _,o as v,t as y}from"./gpu-chunked-spatial-weights-CffV9fvY.js";function b(t,n,r){let i=r.columnCount??n,a=r.diagonal??`forbid`;return s(t,`columnCount`,i,0),e(t,[`forbid`,`allow`,`require-unit`].includes(a),`diagonal must be one of forbid, allow, require-unit; received ${String(a)}`),e(t,a!==`require-unit`||i>=n,`columnCount must be >= rowCount (${n}) for diagonal require-unit; received ${i}; use diagonal allow for a matrix without every target diagonal`),Object.freeze({columnCount:i,diagonal:a})}var x=`GPUSpatialWeightsValidation`,S=`GPUChunkedSpatialWeightsValidation`,C={offsets:1,neighborRange:2,order:4,self:8,weight:16},w=class{id;props;outputWeights;bindingProps;constructor(t){t=f(t,[`id`,`weights`,`output`,`columnCount`,`diagonal`]);let n=p(t.weights),r=f(t.output,[`flags`,`status`]);t=Object.freeze({...t,weights:n,output:Object.freeze({...r,status:f(r.status,[`invalidCount`])})});let i=t.id??(v(t.weights)?`chunked-spatial-weights-validation`:`spatial-weights-validation`);this.id=i,this.props=t;let o=_(i,t.weights),s=b(i,o,t),u=n;if(this.bindingProps=Object.freeze({...t,...s,weights:m(u)}),c(t.output.status.invalidCount,[`uint32`],`${i} invalidCount`),e(i,t.output.status.invalidCount.length===1,`output.status.invalidCount must hold exactly one uint32 row; use a one-word view`),t.output.flags&&(c(t.output.flags,[`uint32`],`${i} flags`),t.output.flags.length!==o))throw Error(`${i} flags length must equal the weights row count`);a(i,{flags:t.output.flags,invalidCount:t.output.status.invalidCount}),l(i,[t.output.status.invalidCount,t.output.flags],y(t.weights).flatMap(e=>[e.weights.offsets,e.weights.neighbors,e.weights.weights]));let x=[t.weights.status,...y(t.weights).map(e=>e.weights.status)];h(i,{flags:t.output.flags,invalidCount:t.output.status.invalidCount},Object.fromEntries([...g(t.weights,!0).map((e,t)=>[`input view ${t}`,e]),...x.flatMap((e,t)=>Object.entries(e??{}).map(([e,n])=>[`input status ${t}.${e}`,n]))]));let S=t.weights.information??{rowCount:o,transform:`unknown`,symmetric:`unknown`},C=t.weights;this.outputWeights=v(t.weights)?{...C,information:S,status:{...t.weights.status,invalidCount:t.output.status.invalidCount}}:d(t.weights,{information:S,status:{invalidCount:t.output.status.invalidCount}})}getCommandNodes(e){t(e,this.id,this.bindingProps,{"row scratch":y(this.bindingProps.weights).reduce((e,t)=>e+t.rowCount,0)*4});let{id:a}=this,s=this.bindingProps,{weights:c}=s;o(a,e,[...g(c,!0),s.output.status.invalidCount,s.output.flags]);let l=y(c),d=l.reduce((e,t)=>e+t.rowCount,0),{columnCount:f,diagonal:p}=b(a,d,s),m=n(e,`${a}-violated`,`uint32`,d),h=s.output.flags??n(e,`${a}-flags`,`uint32`,d),_=C,w=v(c)?S:x,T=l.map(t=>i(e,{rowBase:t.rowStart,id:`${a}-rows${t.isWhole?``:t.idSuffix}`,operation:w,variant:`rows`,bindings:[{name:`offsets`,view:t.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:t.weights.weights,type:`f32`,access:`read`},{name:`flags`,view:h,type:`u32`,access:`read_write`},{name:`violated`,view:m,type:`u32`,access:`read_write`}],invocationCount:t.rowCount,declarations:`${u}
const COLUMNS: u32 = ${f}u;
`,body:`let row = index; let localRow = index - WEIGHTS_ROW_START;
  let begin = offsets[offsetsOffset + localRow];
  let end = offsets[offsetsOffset + localRow + 1u];
  var rowFlags = 0u;
  if ((localRow == 0u && begin != 0u) || begin > end || (localRow + 2u == arrayLength(&offsets) - offsetsOffset && end > CAPACITY)) {
    rowFlags |= ${_.offsets}u;
  }
  var previous = 0u;
  var hasUnitDiagonal = false;
  for (var slot = begin; slot < min(end, CAPACITY); slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let weight = weights[weightsOffset + slot];
    if (neighbor >= COLUMNS) {
      rowFlags |= ${_.neighborRange}u;
    }
    if (neighbor == row) {
      ${p===`forbid`?`rowFlags |= ${_.self}u;`:``}
      ${p===`require-unit`?`if (weight != 1.0) { rowFlags |= ${_.self}u; }`:``}
      hasUnitDiagonal = hasUnitDiagonal || weight == 1.0;
    }
    if (slot > begin && neighbor <= previous) {
      rowFlags |= ${_.order}u;
    }
    if (!isFiniteFloat(weight) || weight < 0.0) {
      rowFlags |= ${_.weight}u;
    }
    previous = neighbor;
  }
  ${p===`require-unit`?`if (!hasUnitDiagonal) { rowFlags |= ${_.self}u; }`:``}
  flags[flagsOffset + row] = rowFlags;
  violated[violatedOffset + row] = select(0u, 1u, rowFlags != 0u);`}));return T.push(...new r({id:`${a}-count`,input:m,output:s.output.status.invalidCount,operation:`sum`}).getCommandNodes(e)),T}};export{w as t};