import{i as e}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as t,n,r,v as i}from"./construction-snapshot-DoJVhTks.js";import{f as a,l as o}from"./analysis-validation-error-CvcPbFHS.js";import{l as s}from"./wgsl-common-BKrfDSni.js";import{s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as l,_ as u,j as d,u as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as m,n as h,r as g}from"./pair-histogram-BBoOYX8Q.js";import{c as _,i as v,l as y,s as b,t as x,u as S}from"./pair-statistics-grid-CQCoViRy.js";import{n as C,t as w}from"./pair-statistics-fixed-point-unit-NgH0Lkr_.js";import{n as T,t as E}from"./pair-statistics-parameters-DcwX4ITx.js";import{b as D,s as O}from"./spatial-context-DmS4L1rK.js";import{n as k}from"./status-MPS6789t.js";import{n as A}from"./study-window-BV5H7ru0.js";import{t as j}from"./pair-statistics-preflight-CnjLdCbY.js";function M(e,t=new Float32Array(8)){if(t.length<8)throw Error(`GPUVariogram target must hold 8 elements`);let n=e.sectorOffsetRadians??0;return T(`GPUVariogram`,e.bounds,e.maximumDistance),E(`GPUVariogram`,`sectorOffsetRadians`,n),t.set([...e.bounds===`study-window`?[NaN,NaN,NaN,NaN]:e.bounds,e.maximumDistance,n,0,0]),t}var N=`GPUVariogram`,P=Object.freeze({...O,measure:`distance`}),F=16777216,I=16777216,L=class{id;props;spatialContext;studyWindow;directionCount;constructor(t){let s=n(t,[`id`,`spatialContext`,`studyWindow`,`positions`,`values`,`parameters`,`gridSize`,`lagCount`,`directionCount`,`mask`,`output`]),c=s.id??`variogram`,l=n(s.output,[`semivariances`,`pairCounts`,`meanDistances`,`robustSemivariances`,`statistics`,`status`]),h={...s,gridSize:Object.freeze([...s.gridSize]),output:Object.freeze({...l,...l.status&&{status:r(c,l.status,[`overflow`])}})};this.id=c,this.spatialContext=D(c,h.spatialContext,P),this.props=Object.freeze({...h,...h.spatialContext?{spatialContext:this.spatialContext}:{}}),this.studyWindow=A(c,h.studyWindow,this.spatialContext),y(c,{...h,parameterLength:8});let{output:g}=h,_=h.directionCount??1;this.directionCount=_,u(c,`lagCount`,h.lagCount),u(c,`directionCount`,_);let v=h.lagCount*_;if(v>512)throw Error(`${c} lagCount * directionCount must be at most 512`);m(c,v,g.robustSemivariances?5:4),g.status?.overflow&&k(c,{overflow:g.status?.overflow});for(let[e,t]of[[`output.semivariances`,g.semivariances],[`output.meanDistances`,g.meanDistances],[`output.robustSemivariances`,g.robustSemivariances]])if(t&&(d(t,[`float32`],`${c} ${e}`),t.length<v))throw Error(`${c} ${e} must hold lagCount * directionCount rows`);if(g.pairCounts&&(i(g.pairCounts,`${c} output.pairCounts`),g.pairCounts.length<v))throw Error(`${c} output.pairCounts must hold lagCount * directionCount rows`);if(g.statistics&&(d(g.statistics,[`float32`],`${c} output.statistics`),g.statistics.length<5))throw Error(`${c} output.statistics must hold 5 rows`);{let t={semivariances:g.semivariances,pairCounts:g.pairCounts,meanDistances:g.meanDistances,robustSemivariances:g.robustSemivariances,statistics:g.statistics,overflow:g.status?.overflow},n=[[g.semivariances,g.pairCounts,g.meanDistances,g.robustSemivariances]],r=Object.values(t).flatMap(e=>e?f(e):[]).map(e=>new o(e.buffer,{format:`uint32`,length:e.length*e.rowByteLength/4,byteOffset:e.byteOffset,byteStride:4,rowByteLength:4})),i=r.reduce((e,t)=>e+t.length,0);e(c,{outputs:new a({id:`${c}-writable-ranges`,name:`outputs`,format:`uint32`,length:i,valueLength:i,stride:1,byteStride:4,rowByteLength:4,data:r})});for(let t of n)e(c,Object.fromEntries(t.map((e,t)=>[String(t),e])))}p(c,[g.semivariances,g.pairCounts,g.meanDistances,g.robustSemivariances,g.statistics,g.status?.overflow],[h.positions,h.values,h.parameters,h.mask])}getCommandNodes(e){let{id:n,props:r,directionCount:i}=this,{positions:a,parameters:o,gridSize:u,lagCount:d,output:f}=r;S(n,e.device,a.length),l(n,e,[a,r.values,o,r.mask,f.semivariances,f.pairCounts,f.meanDistances,f.robustSemivariances,f.statistics,f.status?.overflow]);let p=a.length,m=d*i,y=!!f.robustSemivariances,T=y?4:3,E=T+1,D=this.studyWindow===`rectangle`?void 0:this.studyWindow.getViews(e);D&&l(n,e,[D.edges,D.summary,D.slabs.params,D.slabs.slabOffsets,D.slabs.slabEntries,D.sampleCells,D.sampleCellCount,D.packed]),j(e,n,{rows:p,gridSize:u,slots:m,channels:E,moments:!0,unitVariance:!0,views:{positions:a,values:r.values,mask:r.mask,parameters:o,window:D?.packed,semivariances:f.semivariances,pairCounts:f.pairCounts,meanDistances:f.meanDistances,robustSemivariances:f.robustSemivariances,statistics:f.statistics,overflow:f.status?.overflow}});let O=D?_(e,{id:n,operation:N,parameters:o,parameterLength:o.length,window:D}):void 0,k=O?.parameters??o,A=v(e,{id:n,operation:N,positions:a,parameters:k,gridSize:u,values:r.values,statisticsScratch:{ownerId:n,recordedGraphId:n===`variogram`?`gpu-dataframe.variogram`:void 0},mask:r.mask,studyWindow:D}),M=A.statistics,P=[...O?.nodes??[],...A.nodes],L=C(e,{id:n,operation:N,values:r.values,mask:r.mask,population:{cellKeys:A.cellKeys,cellCount:u[0]*u[1]},statistics:M});P.push(...L.nodes);let R=L.unitVariance,z=`
${w}
const MOMENTS: u32 = ${p}u;
const LAG_COUNT: u32 = ${d}u;
const DIRECTION_COUNT: u32 = ${i}u;
const FIXED_POINT_SCALE: f32 = ${F}.0;
const SEMIVARIANCE_UNITS_PER_VARIANCE: f32 = ${I}.0;
const LARGE_TERM_UNIT: f32 = 4096.0;
const PI: f32 = 3.14159265358979;

struct VariogramScales {
  semivariance: f32,
  unitVariance: f32,
  unitPower: i32,
  robust: f32,
  distance: f32
}

fn getVariogramScales() -> VariogramScales {
  let valueRange = statistics[statisticsOffset + MOMENTS + 4u] - statistics[statisticsOffset + MOMENTS + 3u];
  var scales: VariogramScales;
  // The Matheron unit comes from the typical term (the robust variance), not from the value range.
  let unitVariance = unitVarianceView[unitVarianceViewOffset];
  scales.unitVariance = unitVariance;
  scales.unitPower = i32(unitVarianceView[unitVarianceViewOffset + 1u]);
  scales.semivariance = getPairStatisticsFixedPointScale(unitVariance, scales.unitPower);
  scales.robust = select(0.0, FIXED_POINT_SCALE / sqrt(valueRange), valueRange > 0.0);
  scales.distance = FIXED_POINT_SCALE / parameters[parametersOffset + 4u];
  return scales;
}`,B=h(e,{id:`${n}-histogram`,operation:N,positions:a,parameters:k,gridSize:u,sortedRows:A.sortedRows,cellOffsets:A.cellOffsets,slotCount:m,channelCount:E,pairOrder:`unordered`,extraBindings:[{name:`statistics`,view:M,type:`f32`,access:`read`},{name:`unitVarianceView`,view:R,type:`f32`,access:`read`}],declarations:`${z}\n${s}`,focusPrologue:`let scales = getVariogramScales();
    let focusValue = statistics[statisticsOffset + focus];
    let azimuthOffset = readParameter(5u);`,pairAction:`let lag = min(u32(pairDistance / lattice.maximumDistance * f32(LAG_COUNT)), LAG_COUNT - 1u);
            var sector = 0u;
            // A coincident pair has no direction and atan2(0, 0) is indeterminate in WGSL: it
            // stays in sector 0. Guard either sign of zero deltaX before reducing modulo pi.
            if (DIRECTION_COUNT > 1u && (deltaX != 0.0 || deltaY != 0.0)) {
              let angle = guardedAtan2(deltaY, deltaX) - azimuthOffset;
              let reduced = angle - floor(angle / PI) * PI;
              sector = min(u32(max(reduced, 0.0) / PI * f32(DIRECTION_COUNT)), DIRECTION_COUNT - 1u);
            }
            let bin = sector * LAG_COUNT + lag;
            let difference = statistics[statisticsOffset + neighbor] - focusValue;
            accumulate(bin, 0u, 1u);
            accumulateScaled(bin, 1u, ${T}u, scalePairStatisticsAmount(0.5 * difference * difference, scales.unitVariance, scales.unitPower, scales.semivariance));
            accumulate(bin, 2u, quantizePairAmount(pairDistance * scales.distance));
            ${y?`accumulate(bin, 3u, quantizePairAmount(sqrt(abs(difference)) * scales.robust));`:``}`});P.push(...B.nodes);let V=[{name:`accumulators`,view:B.accumulators,type:`u32`,access:`read`},{name:`statistics`,view:M,type:`f32`,access:`read`},{name:`unitVarianceView`,view:R,type:`f32`,access:`read`},{name:`parameters`,view:k,type:`f32`,access:`read`},{name:`semivariances`,view:f.semivariances,type:`f32`,access:`read_write`}];if(f.pairCounts&&V.push({name:`pairCounts`,view:f.pairCounts,type:`u32`,access:`read_write`}),f.meanDistances&&V.push({name:`meanDistances`,view:f.meanDistances,type:`f32`,access:`read_write`}),f.robustSemivariances&&V.push({name:`robustSemivariances`,view:f.robustSemivariances,type:`f32`,access:`read_write`}),P.push(c(e,{id:`${n}-finish`,operation:N,variant:`finish`,bindings:V,invocationCount:m,declarations:`${x}
${z}
${g(`accumulators`,E,``,m)}`,body:`let scales = getVariogramScales();
  let pairCount = readPairAccumulator(index, 0u);
  let hasPairs = pairCount > 0.0;
  let nan = getQuietNaN(index);
  // The large channel holds terms in units of LARGE_TERM_UNIT fixed-point units.
  let semivarianceSum = readPairAccumulator(index, 1u) + readPairAccumulator(index, ${T}u) * LARGE_TERM_UNIT;
  // A zero variance means every difference is 0 (scale 0, sum 0).
  let semivariance = decodePairStatisticsAmount(semivarianceSum, scales.unitVariance, scales.unitPower, scales.semivariance) / max(pairCount, 1.0);
  semivariances[semivariancesOffset + index] = select(nan, semivariance, hasPairs);
  ${f.pairCounts?`pairCounts[pairCountsOffset + index] = readPairCount(index, 0u);`:``}
  ${f.meanDistances?`meanDistances[meanDistancesOffset + index] =
    select(nan, readPairAccumulator(index, 2u) / scales.distance / pairCount, hasPairs);`:``}
  ${y?`let robustMean = select(0.0, readPairAccumulator(index, 3u) / scales.robust / pairCount, scales.robust > 0.0);
  let robustSquare = robustMean * robustMean;
  // Cressie and Hawkins (1980) bias correction, with the 1 / N^2 term that matters in sparse bins.
  let robustCorrection = 0.457 + 0.494 / pairCount + 0.045 / (pairCount * pairCount);
  let robustValue = robustSquare * robustSquare / (2.0 * robustCorrection);
  robustSemivariances[robustSemivariancesOffset + index] = select(nan, robustValue, hasPairs);`:``}`})),f.status?.overflow){let r=t(e,`${n}-overflow-terms`,`float32`,m),i=t(e,`${n}-overflow-total`,`float32`,1);P.push(c(e,{id:`${n}-overflow-terms`,operation:N,variant:`overflow-terms`,invocationCount:m,bindings:[{name:`accumulators`,view:B.accumulators,type:`u32`,access:`read`},{name:`overflowTerms`,view:r,type:`f32`,access:`read_write`}],declarations:g(`accumulators`,E,``,m),body:`overflowTerms[overflowTermsOffset + index] = select(0.0, 1.0, readPairCount(index, 0u) == 0xffffffffu);`}),...b(e,{id:`${n}-overflow-reduction`,operation:N,input:r,output:i}),c(e,{id:`${n}-overflow`,operation:N,variant:`overflow`,invocationCount:1,bindings:[{name:`accumulators`,view:B.accumulators,type:`u32`,access:`read`},{name:`overflowTotal`,view:i,type:`f32`,access:`read`},{name:`overflow`,view:f.status.overflow,type:`u32`,access:`read_write`}],declarations:g(`accumulators`,E,``,m),body:`let flagged = readPairOverflow() || overflowTotal[overflowTotalOffset] > 0.0;
  overflow[overflowOffset] = select(0u, 1u, flagged);`}))}return f.statistics&&P.push(c(e,{id:`${n}-statistics`,operation:N,variant:`statistics`,bindings:[{name:`statistics`,view:M,type:`f32`,access:`read`},{name:`statisticsOut`,view:f.statistics,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`const MOMENTS: u32 = ${p}u;`,body:`let count = statistics[statisticsOffset + MOMENTS];
  statisticsOut[statisticsOutOffset] = count;
  statisticsOut[statisticsOutOffset + 1u] = statistics[statisticsOffset + MOMENTS + 1u];
  statisticsOut[statisticsOutOffset + 2u] = statistics[statisticsOffset + MOMENTS + 2u] / count;
  statisticsOut[statisticsOutOffset + 3u] = statistics[statisticsOffset + MOMENTS + 3u];
  statisticsOut[statisticsOutOffset + 4u] = statistics[statisticsOffset + MOMENTS + 4u];`})),P}};export{M as n,L as t};