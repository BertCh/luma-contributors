import{g as e,h as t,p as n}from"./dixie-cube-BEZJ75_Q.js";import{p as r,r as i}from"./wgsl-common-BKrfDSni.js";import{s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as o,D as s,N as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";var p=`GPUPettittTest`,m=4294967295,h=class{id;props;constructor(e){let r=n(e),i=r.id??`pettitt-test`;t(i,r),this.id=i,this.props=r;let{values:a,cellCount:o,sliceCount:s,output:d}=r;l(a,[`float32`],`${i} values`),c(i,`values`,a,o*s),l(d.statistic,[`uint32`],`${i} statistic`),c(i,`statistic`,d.statistic,o),l(d.changeSlice,[`uint32`],`${i} changeSlice`),c(i,`changeSlice`,d.changeSlice,o),l(d.pValues,[`float32`],`${i} pValues`),c(i,`pValues`,d.pValues,o),f(i,d),u(i,[d.statistic,d.changeSlice,d.pValues],[a])}getCommandNodes(t){let{id:n,props:c}=this;d(t,n,c);let{values:l,layout:u,cellCount:f,sliceCount:h,output:g}=c;return s(n,t,[l,g.statistic,g.changeSlice,g.pValues]),o(t.device,n,`values`,f*h*4,`reduce cellCount * sliceCount`),[a(t,{id:`${n}-statistic`,operation:p,bindings:[{name:`values`,view:l,type:`f32`,access:`read`},{name:`statistic`,view:g.statistic,type:`u32`,access:`read_write`},{name:`changeSlice`,view:g.changeSlice,type:`u32`,access:`read_write`},{name:`pValues`,view:g.pValues,type:`f32`,access:`read_write`}],invocationCount:f,declarations:`${r}
${i}
const CELL_COUNT: u32 = ${f}u;
const SLICE_COUNT: u32 = ${h}u;
const NO_CHANGE_SLICE: u32 = ${m}u;
${e(u)}`,body:`var series: array<f32, SLICE_COUNT>;
  var position: array<u32, SLICE_COUNT>;
  var seriesLength = 0u;
  for (var slice = 0u; slice < SLICE_COUNT; slice++) {
    let value = readSeriesValue(index, slice);
    if (isFiniteValue(value)) {
      series[seriesLength] = value;
      position[seriesLength] = slice;
      seriesLength++;
    }
  }
  var running = 0;
  var largest = 0;
  var largestRow = 0u;
  if (seriesLength >= 2u) {
    for (var row = 0u; row + 1u < seriesLength; row++) {
      var columnSum = 0;
      for (var other = 0u; other < seriesLength; other++) {
        let difference = series[other] - series[row];
        columnSum += select(select(0, -1, difference < 0.0), 1, difference > 0.0);
      }
      running += columnSum;
      let magnitude = abs(running);
      if (magnitude > largest) {
        largest = magnitude;
        largestRow = row;
      }
    }
  }
  statistic[statisticOffset + index] = u32(largest);
  if (seriesLength >= 2u) {
    let lengthValue = f32(seriesLength);
    let statisticValue = f32(largest);
    changeSlice[changeSliceOffset + index] = position[largestRow + 1u];
    pValues[pValuesOffset + index] = min(1.0, 2.0 * exp(-6.0 * statisticValue * statisticValue / (lengthValue * lengthValue * lengthValue + lengthValue * lengthValue)));
  } else {
    changeSlice[changeSliceOffset + index] = NO_CHANGE_SLICE;
    pValues[pValuesOffset + index] = getNaN();
  }`})]}};export{h as t};