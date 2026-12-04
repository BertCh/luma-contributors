var e={linear:`sum`,relu:`max(sum, 0.0)`,sigmoid:`select(exponential, 1.0, sum >= 0.0) / (1.0 + exponential)`,tanh:`tanh(sum)`};function t(e,t,n,r){return{INPUT_WIDTH:t.width,INPUT_HEIGHT:t.height,INPUT_CHANNELS:e.inputChannels,OUTPUT_WIDTH:n.width,OUTPUT_CHANNELS:e.outputChannels,KERNEL_SIZE:e.kernelSize,STRIDE:e.stride,WEIGHT_START:r.tensors[`${e.name}.weight`].offset,BIAS_START:r.tensors[`${e.name}.bias`].offset}}var n=`
override INPUT_WIDTH: u32;
override INPUT_HEIGHT: u32;
override INPUT_CHANNELS: u32;
override OUTPUT_WIDTH: u32;
override OUTPUT_CHANNELS: u32;
override KERNEL_SIZE: u32;
override STRIDE: u32;
override WEIGHT_START: u32;
override BIAS_START: u32;
`;function r(t){return`
let outputChannel = index % OUTPUT_CHANNELS;
let outputPixel = index / OUTPUT_CHANNELS;
let padding = i32(KERNEL_SIZE / 2u);
let anchorX = i32(outputPixel % OUTPUT_WIDTH * STRIDE) - padding;
let anchorY = i32(outputPixel / OUTPUT_WIDTH * STRIDE) - padding;
let weightBase = weightsOffset + WEIGHT_START + outputChannel * INPUT_CHANNELS * KERNEL_SIZE * KERNEL_SIZE;
var sum = 0.0;
for (var kernelY = 0u; kernelY < KERNEL_SIZE; kernelY++) {
  let sourceY = anchorY + i32(kernelY);
  if (sourceY < 0 || sourceY >= i32(INPUT_HEIGHT)) { continue; }
  for (var kernelX = 0u; kernelX < KERNEL_SIZE; kernelX++) {
    let sourceX = anchorX + i32(kernelX);
    if (sourceX < 0 || sourceX >= i32(INPUT_WIDTH)) { continue; }
    let sourceBase = sourceOffset + (u32(sourceY) * INPUT_WIDTH + u32(sourceX)) * INPUT_CHANNELS;
    for (var inputChannel = 0u; inputChannel < INPUT_CHANNELS; inputChannel++) {
      let weightIndex = weightBase + (inputChannel * KERNEL_SIZE + kernelY) * KERNEL_SIZE + kernelX;
      sum += source[sourceBase + inputChannel] * weights[weightIndex];
    }
  }
}
sum += weights[weightsOffset + BIAS_START + outputChannel];
${t===`sigmoid`?`let exponential = exp(-abs(sum));`:``}
destination[destinationOffset + index] = ${e[t]};
`}export{r as n,t as r,n as t};