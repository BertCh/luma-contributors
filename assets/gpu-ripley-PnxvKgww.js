import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t}from"./graph-chunk-dispatch-DLy3DHz3.js";import{v as n}from"./construction-snapshot-DoJVhTks.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,_ as a,j as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as c,n as l}from"./pair-histogram-BBoOYX8Q.js";import{c as u,i as d,l as f,t as p,u as m}from"./pair-statistics-grid-CQCoViRy.js";import{n as h}from"./pair-statistics-parameters-DcwX4ITx.js";import{b as g}from"./spatial-context-DmS4L1rK.js";import{n as _}from"./study-window-BV5H7ru0.js";import{n as v}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as y}from"./exact-geometry-wgsl-CRlROAfp.js";import{a as b,n as x,o as S}from"./study-window-wgsl-b-lhXA3-.js";import{t as C}from"./pair-statistics-preflight-CnjLdCbY.js";import{t as w}from"./rectangle-isotropic-weight-wgsl-C63KTtUP.js";var T={none:0,border:1,isotropic:2};function E(e,t=new Float32Array(8)){if(t.length<8)throw Error(`GPURipley target must hold 8 elements`);h(`GPURipley`,e.bounds,e.maximumDistance);let n=e.edgeCorrection??`isotropic`;if(!Object.prototype.hasOwnProperty.call(T,n))throw Error(`GPURipley edgeCorrection must be 'none', 'border' or 'isotropic'`);let r=e.seed??0;if(!Number.isInteger(r)||r<0||r>4294967295)throw Error(`GPURipley seed must be a uint32`);return t.set([...e.bounds===`study-window`?[NaN,NaN,NaN,NaN]:e.bounds,e.maximumDistance,T[n],0,0]),new Uint32Array(t.buffer,t.byteOffset,8)[6]=r,t}var D=`GPURipley`,O=256,k=5,A=131072,j=class{id;props;spatialContext;studyWindow;constructor(r){this.id=r.id??`ripley`,this.props=r;let i=this.id;this.spatialContext=g(i,r.spatialContext),this.studyWindow=_(i,r.studyWindow,this.spatialContext),f(i,{...r,parameterLength:8});let{radiusCount:l,output:u}=r;a(i,`radiusCount`,l,1,O),c(i,l,k);for(let[t,n]of[[`output.k`,u.k],[`output.l`,u.l],[`output.lMinusR`,u.lMinusR],[`output.pairCorrelation`,u.pairCorrelation],[`output.radii`,u.radii]])n&&(o(n,[`float32`],`${i} ${t}`),e(i,n.length>=l,`${t} length ${n.length} must be at least radiusCount (${l})`));u.pairCounts&&(n(u.pairCounts,`${i} output.pairCounts`),e(i,u.pairCounts.length>=l,`output.pairCounts length ${u.pairCounts.length} must be at least radiusCount (${l})`)),t(i,u),s(i,[u.k,u.l,u.lMinusR,u.pairCorrelation,u.pairCounts,u.radii],[r.positions,r.parameters,r.mask])}getCommandNodes(e){let{id:t,props:n}=this,{positions:a,parameters:o,gridSize:s,radiusCount:c,output:f}=n;m(t,e.device,a.length),i(t,e,[a,o,n.mask,f.k,f.l,f.lMinusR,f.pairCorrelation,f.pairCounts,f.radii]);let h=this.studyWindow===`rectangle`?void 0:this.studyWindow.getViews(e);h&&i(t,e,[h.edges,h.summary,h.slabs.params,h.slabs.slabOffsets,h.slabs.slabEntries,h.sampleCells,h.sampleCellCount,h.packed]),C(e,t,{rows:a.length,gridSize:s,slots:c,channels:k,views:{positions:a,mask:n.mask,parameters:o,window:h?.packed,k:f.k,l:f.l,lMinusR:f.lMinusR,pairCorrelation:f.pairCorrelation,pairCounts:f.pairCounts,radii:f.radii}});let g=h?u(e,{id:t,operation:D,parameters:o,parameterLength:o.length,window:h}):void 0,_=g?.parameters??o,T=d(e,{id:t,operation:D,positions:a,parameters:_,gridSize:s,mask:n.mask,studyWindow:h}),E=[...g?.nodes??[],...T.nodes],O=`
const RADIUS_COUNT: u32 = ${c}u;
const ISOTROPIC_SCALE: f32 = ${A}.0;
const WEIGHT_CAP: f32 = 100.0;
// The raw per-annulus pair counts feed K only for the uncorrected estimator, so the other modes
// tally them only when the caller asked for pairCounts.
const RAW_PAIRS: bool = ${!!f.pairCounts};
const PI: f32 = 3.14159265358979;
const HALF_PI: f32 = 1.57079632679490;
`,j=h?`${v}
${y}
${b(S(h))}`:``,M=l(e,{id:`${t}-histogram`,operation:D,positions:a,parameters:_,gridSize:s,sortedRows:T.sortedRows,cellOffsets:T.cellOffsets,slotCount:c,channelCount:k,pairOrder:`ordered`,extraBindings:h?[x(h)]:void 0,declarations:`${O}${j}${w}`,focusPrologue:`let mode = u32(readParameter(5u) + 0.5);
    ${h?`var boundaryDistance = lattice.maximumDistance;
    if (mode == 1u || mode == 2u) {
      boundaryDistance = getStudyWindowBoundaryDistance(vec2f(x, y), lattice.maximumDistance);
    }`:`let left = x - lattice.minimumX;
    let bottom = y - lattice.minimumY;
    let right = lattice.maximumX - x;
    let top = lattice.maximumY - y;`}
    var borderCount = 0u;
    // Border estimator: pairs of this focus below its border count, tallied in a register and
    // added once per focus instead of once per pair (integer sums, so the result is identical).
    var borderPairs = 0u;
    if (mode == 1u) {
      let borderDistance = ${h?`min(boundaryDistance, lattice.maximumDistance)`:`min(min(left, right), min(bottom, top))`};
      borderCount = min(u32(floor(borderDistance / lattice.maximumDistance * f32(RADIUS_COUNT))), RADIUS_COUNT);
    }`,pairAction:`let scaled = pairDistance / lattice.maximumDistance * f32(RADIUS_COUNT);
            let annulus = min(u32(max(ceil(scaled) - 1.0, 0.0)), RADIUS_COUNT - 1u);
            if (RAW_PAIRS || mode == 0u) {
              accumulate(annulus, 3u, 1u);
            }
            if (mode == 1u) {
              if (annulus < borderCount) {
                accumulate(annulus, 0u, 1u);
                borderPairs++;
              }
            } else if (mode == 2u) {
              ${h?`var weight = 1.0;
              if (boundaryDistance < pairDistance) {
                weight = 1.0 / max(getStudyWindowCircleFraction(vec2f(x, y), pairDistance), 1.0 / WEIGHT_CAP);
              }
              accumulate(annulus, 4u, quantizePairAmount(weight * ISOTROPIC_SCALE));`:`accumulate(annulus, 4u, quantizePairAmount(getIsotropicWeight(left, bottom, right, top, pairDistance) * ISOTROPIC_SCALE));`}
            }`,focusEpilogue:`if (mode == 1u) {
      accumulate(borderCount, 1u, borderPairs);
      accumulate(borderCount, 2u, 1u);
    }`});E.push(...M.nodes);let N=[...h?[x(h)]:[],{name:`accumulators`,view:M.accumulators,type:`u32`,access:`read`},{name:`cellOffsets`,view:T.cellOffsets,type:`u32`,access:`read`},{name:`parameters`,view:_,type:`f32`,access:`read`},{name:`k`,view:f.k,type:`f32`,access:`read_write`}];f.pairCounts&&N.push({name:`pairCounts`,view:f.pairCounts,type:`u32`,access:`read_write`}),E.push(r(e,{id:`${t}-finish`,operation:D,variant:`finish`,bindings:N,invocationCount:c,declarations:`${p}${j}
${O}
const CELL_COUNT: u32 = ${s[0]*s[1]}u;

fn readAccumulator(slot: u32, channel: u32) -> vec2<u32> {
  let word = (slot * ${k}u + channel) * 2u;
  return vec2<u32>(accumulators[accumulatorsOffset + word], accumulators[accumulatorsOffset + word + 1u]);
}

fn add64(first: vec2<u32>, second: vec2<u32>) -> vec2<u32> {
  let low = first.x + second.x;
  return vec2<u32>(low, first.y + second.y + select(0u, 1u, low < first.x));
}

fn subtract64(first: vec2<u32>, second: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(first.x - second.x, first.y - second.y - select(0u, 1u, first.x < second.x));
}

fn toFloat64(value: vec2<u32>) -> f32 {
  return f32(value.y) * 4294967296.0 + f32(value.x);
}

// Exact 64-bit prefix sum of one channel over slots [0, last].
fn getPrefix(channel: u32, last: u32) -> vec2<u32> {
  var sum = vec2<u32>(0u, 0u);
  for (var slot = 0u; slot <= last; slot++) {
    sum = add64(sum, readAccumulator(slot, channel));
  }
  return sum;
}`,body:`let n = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  let area = ${h?`studyWindowSummaryValue(4u)`:`(parameters[parametersOffset + 2u] - parameters[parametersOffset]) *
    (parameters[parametersOffset + 3u] - parameters[parametersOffset + 1u])`};
  let mode = u32(parameters[parametersOffset + 5u] + 0.5);
  var kValue = getQuietNaN(index);
  if (n >= 2.0 && isFiniteValue(area) && area > 0.0) {
    if (mode == 1u) {
      let numerator = subtract64(getPrefix(0u, index), getPrefix(1u, index));
      let borderCount = n - toFloat64(getPrefix(2u, index));
      if (borderCount >= 1.0) {
        // spatstat Kest border: lambda = n / A.
        kValue = area * toFloat64(numerator) / (n * borderCount);
      }
    } else if (mode == 2u) {
      kValue = area / (n * (n - 1.0)) * (toFloat64(getPrefix(4u, index)) / ISOTROPIC_SCALE);
    } else {
      kValue = area / (n * (n - 1.0)) * toFloat64(getPrefix(3u, index));
    }
  }
  k[kOffset + index] = kValue;
  ${f.pairCounts?`let annulusCount = readAccumulator(index, 3u);
  pairCounts[pairCountsOffset + index] = select(annulusCount.x, 0xffffffffu, annulusCount.y != 0u);`:``}`}));let P=[{name:`parameters`,view:_,type:`f32`,access:`read`},{name:`k`,view:f.k,type:`f32`,access:`read`}];for(let[e,t]of[[`l`,f.l],[`lMinusR`,f.lMinusR],[`pairCorrelation`,f.pairCorrelation],[`radii`,f.radii]])t&&P.push({name:e,view:t,type:`f32`,access:`read_write`});return P.length>2&&E.push(r(e,{id:`${t}-derive`,operation:D,variant:`derive`,bindings:P,invocationCount:c,declarations:`${p}
${O}`,body:`let nan = getQuietNaN(index);
  let maximumDistance = parameters[parametersOffset + 4u];
  let radius = maximumDistance * f32(index + 1u) / f32(RADIUS_COUNT);
  let kValue = k[kOffset + index];
  let finite = isFiniteValue(kValue);
  let lValue = select(nan, sqrt(max(kValue, 0.0) / PI), finite);
  ${f.l?`l[lOffset + index] = lValue;`:``}
  ${f.lMinusR?`lMinusR[lMinusROffset + index] = select(nan, lValue - radius, finite);`:``}
  ${f.radii?`radii[radiiOffset + index] = radius;`:``}
  ${f.pairCorrelation?`var previousK = 0.0;
  var previousFinite = true;
  if (index > 0u) {
    previousK = k[kOffset + index - 1u];
    previousFinite = isFiniteValue(previousK);
  }
  let previousRadius = maximumDistance * f32(index) / f32(RADIUS_COUNT);
  let annulusArea = PI * (radius - previousRadius) * (radius + previousRadius);
  pairCorrelation[pairCorrelationOffset + index] =
    select(nan, (kValue - previousK) / annulusArea, finite && previousFinite);`:``}`})),E}};export{E as n,j as t};