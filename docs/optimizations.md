# Optimization techniques

> [!NOTE]
> Items in this file never include absolute numbers. A result
> appears at most as a relative improvement (a percentage or a factor against
> the previous state). A design parameter appears only where the technique
> cannot be reproduced without it.

This file records the optimization techniques that have proven successful, and
the ones that were measured and rejected, so that optimizing a new model path
takes fewer development cycles. Start from what already worked, and skip what
already failed unless the new path removes the reason.

Relative gains describe the engine a technique was measured on. Read them as
the order of magnitude to expect, not as a promise. Tags name that engine:
**Qwen4**, **Flash-Next** and **27B** (the models on the discrete GPU, every
phase there), **GGUF** (quantized weights on the cores and a smaller discrete
GPU), **NPU** (the dense model on the NPU), **Flash** (the MoE model on the
NPU and iGPU for prefill, that GPU and the cores for decode), **Image** and
**H3** (the diffusion transformers and VAEs). The GGUF, NPU and Flash engines
and the image models' NPU and CPU backends are no longer run; their items stay for the technique, and where a gain
depended on their discrete GPU's speed or VRAM size it carries no figure.

See [Method](#method) · [CPU kernels](#cpu-kernels) ·
[GPU kernels](#gpu-kernels) · [NPU graphs](#npu-graphs) ·
[Low-precision accuracy](#low-precision-accuracy) ·
[Memory and data movement](#memory-and-data-movement) ·
[Splitting work across devices](#splitting-work-across-devices) ·
[Scheduling and pipelining](#scheduling-and-pipelining) ·
[Speculative decoding](#speculative-decoding) ·
[Serving and prefix cache](#serving-and-prefix-cache) ·
[Rejected](#rejected)

## Method

- **Read every element of a peak probe's results.** The compiler drops the half of a cooperative matrix product
  that nobody reads, and a probe that summed one element reported twice the card's rate. Kernels at three quarters
  of the real ceiling then looked as if they had room (Image).
- **Vary the number of workgroups from below the core count up.** The time's steps show how many run at once
  on a core, and whether they share or queue for something in it (Image).
- **Simulate a number format in the kernels there are before writing its own.** Rounding values onto the int8 grid and
  storing them as f16 again takes minutes and gives the accuracy of the real thing (Image).
- **Find the bound first.** Decode is bound by reading weights, from DRAM for
  every byte that lives in RAM, and prefill by compute. While a decode is
  DRAM-bound, a lever that does not cut DRAM bytes per token does not move it.
- **Choose the device by the end-to-end rate, then by energy.** Prefer the NPU
  and iGPU when they come within 10 % of the best solution with the discrete
  GPU, and record tokens per second and per joule of both.
- **Take the largest measured time share next.** Then ask what bounds the
  phase: a device's queue, its kernel, or the host waiting for either.
- **Test whether a phase is critical by injecting delay.** If added delay does
  not change the total, speeding that phase up will not either (Flash).
- **Do not trust a bound taken by removing work.** Dropping an operation can
  change the work downstream and overstate the possible gain (Flash).
- **Run interleaved A/B rounds, never one run against one run.** A host can
  have per-process performance states far apart, about 35 % on ours. One binary
  and one environment variable apart is the cleanest comparison.
- **Freeze adaptive splits during comparisons.** A refit changes the work split
  and with it the logits.
- **Make speedups bit-identical where possible** (same operations in the same
  order per output) and check by dumping logits or output checksums. Give lossy
  changes a KL gate against the full-precision reference.
- **Check attention with KL over many teacher-forced positions.** A
  single-token check does not exercise it, because a softmax over one score is
  trivially exact.
- **Check an exact-in-intent change to an MoE prefill at the changed op.**
  Tokens are coupled through the expert pass, so whole-model KL moves anyway.
- **Keep speed-neutral efficiency gains** and record what they save: CPU time,
  bytes moved, memory or energy. They free a resource for the next change.
- **Let work splits learn their device scale from their own timings.** Keep the
  cost shape in code, fit one factor per device, freeze it, and key it to the
  executable, so a rebuild needs no hand retuning.
- **Tune profiles per thinking mode and context depth on the target machine**,
  +3-10 % over code defaults (Flash).
- **Fit a decode product's time as a fixed cost plus its bytes at the read
  rate.** On the discrete GPU the products of one decoded token fall on one
  line from the smallest to the largest: the slope is the memory's rate, the
  intercept is a step's latency, ramp and tail. Intercepts and the steps that
  read no weights make up about half of the token. A kernel on that line is not slow by itself, and
  starting a product while the step ahead still runs does not remove the intercept either (Qwen4).
  Ternary products behind compute-to-compute barriers cost about 2.4 us a step
  plus the compute of their last pair of blocks; workgroups that load their
  first weights and then wait on the previous step's completion counter
  instead of a barrier were 5 % slower, and each workgroup reading part of the
  next matrix into the L2 cache when done was slower at every share (Loyal).
- **Sample the GPU's own counters across a decode call.** Memory read
  utilisation over time and the idle time between calls show whether the
  weights, a chain of small steps or the host bound it; timestamps per step
  need a drain after each step and so overstate small steps (Qwen4). A
  trace that times every dispatch overstates them too (it instruments each
  one and may lock the clocks to base): rank kernels with it, but judge a
  merge of steps by an untraced A/B.

## CPU kernels

Decode:
- **Keep weights in their stored quantization** and dequantize in registers.
  An f32 output head kept quantized is about 5x smaller and 4.7x faster (GGUF).
- **Use an integer dot product on quantized activations** (`maddubs`), about
  18x the float dequantization kernel (GGUF).
- **Never concatenate weights per token.** Removing a per-token matrix fusion
  gave about 8x, and two GEMVs also beat one fused GEMV (GGUF).
- **Enable every feature the intrinsics need.** Without `fma` in
  `#[target_feature]`, each `_mm256_fmadd_ps` was an out-of-line call, +53 %
  once fixed (GGUF).
- **Vectorize the activation quantizer and read CPU features once**, about 10x
  (GGUF).
- **Use a work-stealing pool on hybrid cores.** Equal stripes finish at E-core
  speed, while chunks stolen from a shared cursor do not (GGUF).
- **Run small-batch elementwise passes inline on the caller.** Pool barriers
  dominate them, -6 % on a verify step (GGUF).
- **Use fewer threads on DRAM-bound decode.** Two thirds of the threads decode
  as fast as all of them, with -32 % CPU time (GGUF).
- **Store the KV cache in f16** (F16C, round to nearest even), +12 % decode at
  depth, -47 % cache state, KL unchanged (GGUF).
- **Sample in one pass with a running top-k threshold**, about 150x on a large
  vocabulary, where it had been a large share of a speculative step (Flash).

Prefill GEMM, in the order the gains were found (GGUF):
- **Hoist the scale unpack out of the position loop**, 2.7-4.2x, bit-exact.
- **Tile the position dimension outside the row loop**, so activations are not
  re-read per output row, 2.2x.
- **Reduce horizontally in registers.** Store plus scalar sum was a
  store-forwarding stall, +15 %.
- **Keep per-position vector accumulators on block-major, 64-byte-aligned
  packed tiles**, +14-30 %. The alignment also removed a bimodality between
  processes.
- **Iterate block-outer over 8-row groups** so the tile's block slice stays in
  L1, +28-30 %, -15-19 % CPU time.
- **Use AVX-VNNI with two sub-blocks per scale multiply**, +4-8 %, -5-6 % CPU
  time.

Other prefill passes:
- **Tile causal attention and use an online softmax**, about 17x (GGUF).
- **Split a recurrent block into parallel, recurrence-only and parallel
  passes**, and scan per head and column block over all tokens, 4x,
  bit-identical (GGUF).
- **Watch for cache-set aliasing.** A power-of-two stride that mapped a state
  copy to a quarter of the L1 sets cost 36 % of the scan (GGUF).
- **Allocate nothing per row in parallel passes.** Small allocations serialize
  on the heap lock, about 7x on the norm pass (GGUF).
- **Fuse elementwise steps with quantization row by row**, so large float
  intermediates are never written (GGUF).
- **Do one cheap select instead of a full sort.** A histogram pass over
  order-preserving keys, then a select within the boundary bucket, replaced a
  score matrix and per-query vectors, -12 % CPU time (Flash).
- **Do not compute precision the output cannot show.** A cubic `2^f` is enough
  for 8-bit probabilities, about -4 % on the attention kernel (Image).
- **Use integer attention where the error budget allows** (keys less their mean,
  per-head rotation, per-key value scales, which keep the attention sinks),
  3.2x on AVX-VNNI (Image).

## GPU kernels

- **Lay out a cooperative matrix tile in one piece in shared memory.** Shared memory has banks of 16
  bytes, 128 bytes side by side. A tile whose rows lie 128 or 256 bytes apart has all of them in one bank, and
  its load takes eight times as long, whatever is computed with it. Rows next to each other, with a gap of one
  row between tiles so that the stores spread as well, made attention 2x and more as fast with the same
  arithmetic. The sign: variants with other number formats, tile sizes or without memory traffic all
  take the same time (Image, H3). It took a seventh off sparse attention, whose queries' rows were 512 bytes apart
  (Qwen4, Flash). Where weights are decoded or loaded beside it, and with rows 64 bytes apart, it gains only 0 to 5 %
  by itself (all chat models), but the best tile is another one afterwards: measure the sizes again (next item).
- **Give a product's tiles more positions and fewer rows.** The weights of a tile, loaded or decoded, serve all its
  positions; the sums that fit the registers bound rows x positions. From 64 rows x 64 positions a subgroup to
  32 x 128 took 10 to 15 % off int8 products with many rows, from 64 x 32 to 32 x 64 a sixth off ternary ones, which had
  been slower that way as long as their activations' rows were 256 bytes apart (Qwen4, Flash, Loyal). With f32 sums
  of f16 activations 16 x 64 is best (-14 to -17 %), and 16 rows let a matrix of 320 rows share its
  activations between four subgroups at all: -47 % (Flash). Few blocks want the smaller tiles, 16 x 128, then 16 x 64.
- **Give an expert tiles of 128 positions where it has them.** Gate and up of 16 rows each a subgroup x 128 positions
  in place of 32 x 64 take a third less time a position, down a quarter; an expert's other rows go into tiles of 64, 32 and 16.
  Half the rows a subgroup is faster for these too, by a seventh. A piece of 4096 positions gains 3 % (Qwen4).
- **Do not sum f16 products in f32 all the way.** The card multiplies f16 cooperative matrices into f32 sums at
  half the rate of f16 sums. Sums over 64 elements in f16 and those in f32 keep the error at the f16 inputs' own.
  That needs activations without outliers, as after a Hadamard transform (Image).
- **Take int8 on both sides where the accuracy allows it**: twice the rate of f16 sums, four times that of f32
  sums, exact, half the weights' and activations' traffic. With a scale a row on transformed weights and
  activations a transformer's products ran 3.3x as fast as f16 ones with f32 sums, at a tenth more velocity
  error (Image). Against f16 sums they gained 1.9x, but doubled the error of a model whose f16 products had
  half of it (H3): the float noise of whole images, not a step's error, says whether that is too much. A scale
  per 256 elements took a fifth off the added error and cost a quarter of the speed, in registers.
- **Let workgroups that read the same weights follow each other**, over as many positions as leave their
  activations in the L2 cache. Rows first, a product read the whole matrix from VRAM for every tile of positions.
  Runs of 2048 positions first made it 1.25x as fast with f32 sums and 2.2x with f16 ones, which memory
  had held back (Image). With pieces of 1024 positions the plain swap was a loss (see Rejected, 27B). It pays where
  the matrix does not fit the L2 cache: runs of 1024 positions took 11 to 25 % off a build's f16 products, with the
  same bits, and nothing off small matrices (27B).
- **Split a wide attention head's channels over the subgroups of a workgroup.** One head of 1152 channels has too many
  sums for a lane's registers. Eight subgroups with an eighth of the channels each add their parts of the scores
  through shared memory and keep their own values' sums: 11x a scalar f32 kernel (Image).
- **Time a kernel at the engine's exact sizes, and with cold weights.** Alone, a product with f16 partial sums and larger tiles
  was a quarter faster. The engine's 2560 rows in place of 2048 left the card's last round of workgroups half
  empty, and with the best tile for them 18 % became 3 %: run again and again, a benchmark finds its weights in the
  L2 cache (Flash).
- **Give a workgroup size from a specialization constant always.** Its default is one invocation, whatever the
  constant of the same number says elsewhere in the kernel: the results are wrong, not an error (Image).
- **Keep a softmax in registers.** Four neighbouring lanes hold the same rows of a 16 x 16 matrix, so a clustered
  maximum over them gives each query's largest score, and the weights go into the next product without a trip
  through shared memory. It rests on what the driver does; a test pins it (Image, H3).
- **Rescale running sums always, not only when the maximum grew.** The branch made the compiler copy all sums at its
  end and took 70 more registers than the multiplications it saved (Image).
- **Fuse what stands between two products**: a gated residual, a norm or SwiGLU, the transform and the
  rounding as one pass over a row, with the transform in three rounds of radix 16 whose last one works on
  neighbours. Half the time of the separate steps, which mostly moved f32 rows (Image).
- **Apply a convolution's norm and activation once, to a padded map.** Done while gathering the taps they are computed again
  for every tap and every group of output channels. With a border there are no bounds to check either.
  Together with the points above a VAE decoder's time on the card fell to a sixth (Image).
- **Coalesce memory access.** A team of lanes per output row that splits one
  contiguous super-block load speeds up a GEMV several times. One thread
  per row collapsed at high workgroup counts (GGUF).
- **Avoid emulated instructions on the target GPU.** Where 32-bit integer
  multiplies are emulated, converting nibbles through the float mantissa is
  faster than the integer form, and more accurate (GGUF). Check which
  instructions are native on each new card before keeping such a form.
- **Size a small GEMV's workgroups by its rows, not a fixed count of subgroups.**
  A decode product with a few hundred rows in workgroups of 8 subgroups ran on
  8 to 64 SMs and reached a third to a half of the memory's rate. Fewer
  subgroups a workgroup, enough for about 512 workgroups, fill the card with the
  same arithmetic per subgroup (the same bits): a decoded token -6 %; 256
  workgroups gave -3.5 %, more than 512 nothing further (Qwen4).
- **Split a few queries' sum over many blocks across workgroups**, partial sums
  added in a fixed order by a step after it. Attention values for one query over
  up to 513 blocks in 4 workgroups were a serial chain per subgroup; 32
  workgroups made a decoded token -2.6 %. Loading the next blocks ahead in
  each chain instead was slower (Qwen4).
- **Multiply ternary weights for 1 to 8 positions on int8 cooperative
  matrices, the weight fragments filled by the lanes from their own loads and
  the activations staged in shared memory, in the densest code.** On a ternary
  27B's matrices with int8 activations, 16 x 8 x 32 products (fewer positions
  padded with zeros) take the same time for 1 to 8 positions and reach 90 % of
  the memory's rate with five trits a byte (1.69 bits a weight with the block
  scales): at least as fast as packed dot products at one position, 2.8x
  faster at eight (Loyal). What it takes:
  - The weights are stored in the order of the driver's fragment layout (read
    once with a probe kernel): a lane loads its codes of a tile as one vector.
    The activations keep their order: a lane stores its bytes of a block into
    shared memory once with wide stores, and each product's activation matrix
    is loaded from there for all row tiles; filling it from registers instead
    was 3 % slower, the cooperative load straight from VRAM 1.5x slower (many
    narrow loads).
  - The compiler turns every element write of an 8-bit fragment into a byte
    extract and rebuilds each register byte by byte, about six instructions a
    register, even when the four bytes are one word in order; a load into a
    fragment does not. The weight fragments' fill is therefore the largest
    remaining cost. Staging them through shared memory too needs the fewest
    instructions but was 10-20 % slower: a store and a load per product cost
    more in shared-memory traffic and latency than the fill does in the ALU.
  - Five trits a byte decode four weights at a time with integer multiply-adds:
    the even and odd bytes sit in the 16-bit halves of two words that are
    multiplied by 3 for each trit, and the trit is the growth of each half's high
    byte (H(n) - 3 H(n - 1), below 2^16 through the fifth trit), so the integer
    ALU only selects bytes. Masking after each multiply instead was 6 % slower.
    The last two of every 32 four-weight words of a lane are 2-bit codes, which
    keeps a block in whole words.
  - With the activation tiles in one piece in shared memory a subgroup takes one tile of 16 rows: -7 % a token
    against two tiles, which had been better (-11 %) as long as a load of the activations was slow.
    The subgroups of a workgroup split the blocks of a row and add their sums in
    a fixed order. Loading the next block ahead cost registers and was slower.
  - All loads of a pair of blocks are issued at its start: both tiles' weights
    as whole vectors (the compiler had split them into 32-bit loads, each
    issued just before its use), both blocks' activations, scales and sums.
    -6 % in a chain of dependent steps, -3 % running free. Loading the next
    pair ahead as well was 6 % slower (more registers, and the activations
    still waited).
  - Every subgroup of a workgroup gets the same number of pairs: 10 pairs a
    row over 4 subgroups (3, 2, 3, 2) left a sixth of the warp slots idle, and
    5 subgroups for that width took the chain -6 %, the free-running products
    -5 %. Splitting single blocks instead of pairs balances every width with 4
    subgroups but needs 164 registers instead of 120-133: 2 % slower. Splitting
    a narrow matrix's blocks over several workgroups too, the last to finish
    adding the partial sums in a fixed order, gained 0.6 %: not worth its
    counters.
  - 2-bit codes in the same kernel reach 95 % of the memory's rate, but read 22 %
    more bytes and take 13 % longer. +1 / -1 bit planes cost more to expand.
  - Packed dot products, a lane per weight word that loads its activation words
    once for several rows, are memory-bound for one position (densest code 12 %
    ahead of 2-bit) and issue-bound for 8: fewer registers (positions in chunks,
    two words a lane) did not help; a lane per block that read its activations
    itself was 3x slower.
- **In a prefill product whose weights need decoding, let registers pick the
  tile.** Ternary products of a piece (int8 cooperative matrices, a float sum
  per 256 columns because each has a scale of its own) took the whole prefill
  from 0.6x to 1.1x of the same model's in a 4-bit trellis code (Loyal):
  - Row tiles that share one activation load count most while that load is slow: 2 tiles a
    subgroup in place of 1 gave +60 %. With the tiles in one piece in shared memory the positions per
    decoded weight count: 2 row tiles x 64 positions took a sixth off 4 x 32.
  - Decode a product's weights right before it and keep the integer sums of all
    tiles, not the decoded weights of a block: with a block decoded ahead the
    driver ran out of its 255 registers and spilled.
  - Four subgroups share the staged activations. The next block's activations are loaded
    at a block's start and stored to the other half of shared memory after five of its eight
    products, which frees their registers: storing them at once costs 3 to 8 %.
  - Loading the activation fragments straight from VRAM was 12 % slower.
- **Keep a K-quant head exact at the speed of its bytes.** An output head in
  3-bit blocks (16 parts with a 6-bit scale, a float scale for all) needs no
  other format: its input is int8 with a scale per block of 256, so a block's
  sum is an integer and the float scales multiply once a block. Low bits, high
  bits and part scales are stored apart in the order of the lanes, so that a
  weight word takes shifts, masks and an or. It reads at 97 % of the memory's
  rate for one position (Loyal).
- **Reorder a downloaded format on the card while loading.** A kernel
  turns the file's blocks into the order the products read, signs and row
  permutations included, one layer at a time through one scratch buffer: a
  model loads in seconds from the file as it was published, without a converted
  copy on disk (Loyal).
- **Read the driver's machine code before reasoning about a kernel's
  instruction mix.** With its shader disk cache pointed at an empty directory,
  the NVIDIA Vulkan driver writes each pipeline's compiled code (zstd-packed);
  the disassembler of the CUDA toolkit reads its code section. Timing ablations
  had put the ternary kernel's cost in the decode; the listing showed the
  fragment fills' byte repacking (Loyal).
- **Read each weight block once for all positions of a verify step** (GGUF).
- **Tile prefill GEMMs**, an order of magnitude over a GEMV per position (GGUF).
- **Use packed dot products** (`dotPacked4x8EXT`) with wide staging loads
  (GGUF).
- **Repack weights to a dword-aligned stride at upload**, for under 1 % more
  VRAM (GGUF).
- **When a kernel is bound by shared-memory loads, widen the loads.** Vector
  loads with several value columns per lane took a recurrence -38 %. Check
  register use, since a wider SIMD mode that spills is several times slower
  (Flash).
- **Reuse weights per thread tile**, -34 % on the hyper-connection call (Flash).
- **Use cooperative matrices for GEMMs where the card has them.** On the RTX 5070
  Ti the int8 form is 1.5-3x the best packed-dot-product kernel, at 1.7-4x the
  work per joule. The f16 form is 1.2-1.6x it and needs no
  rounding of the activation (kernels alone). Give a subgroup 4 x 4 blocks of
  16 x 16. Fewer blocks load operands too often, more do not fit the
  registers, and twice as many hung the card once.
- **Decode compressed weights once per layer when many positions follow.** A product
  that decodes its codes per tile repeats that for every tile. Decoding a layer to f16
  first, into one buffer all layers share, made a step of an image transformer 2.6x as
  fast; for prompts of a few hundred rows the direct kernel stays. The f16 product is
  then bound by reading weights, so few rows and many positions a subgroup win.
- **Stream a dense model's layers from RAM when a layer computes longer than its upload
  takes.** Two slots, a layer's upload beside the layer before. No time lost from a few
  thousand positions on, and the model holds no VRAM between jobs.
- **Size cooperative matrix tiles by the work there is.** Large tiles load operands
  less often, but a matrix with few rows or a piece with few tokens then makes too few
  subgroups to keep the card busy. Keep at least ~256 tiles, with smaller ones if need
  be, and split a wide matrix with few rows into partial sums over its columns that the next
  kernel adds up: 4x on an 8192 x 256 matrix, a quarter of the time of all dense layers.
- **Give decode products int8 activations and packed dot products where the accuracy allows.**
  On long rows of weights in VRAM every activation form reaches the memory's rate (f32 as fast as f16,
  with no partial sum that can overflow). In the small dependent steps of a decoded token the packed
  form is 15-20 % faster, on int4 rows of 256 bytes 25 %, and draws less power; 8 verified positions
  cost it 1.1x one position, float activations 1.3-1.9x (Qwen4). In the engine, int8 inputs for the dense
  int8 matrices too took a call of 8 positions -15 %, of 4 -5 %, of 1 -0.6 %: a quarter of the
  multiplications and of the activation bytes. One position is bound by the weights either way, so judge such a
  change on verify calls. The accuracy is that of the prefill, whose inputs were int8 before.
- **Issue a product's loads ahead only where the weights take long to expand.** Loading all weights
  of a row, or two turns of them, before the first multiplication helped ternary products (above). It made every
  product of a decoded token slower with the same bits: int8 rows by 2-4 % of the whole token, 4-bit trellis experts'
  gate and up by 3 %, down by 1.5 %. The machine code already had whole 128-bit loads and no byte repacking, so the
  only effect was more registers (Qwen4).
- **Bound a finer activation scale by the run without any rounding.** Float inputs in all dense products changed the
  KL by less than its spread against int8 inputs with one scale per row, so a scale per block of 1024 cannot gain
  anything that shows, and was not built (Qwen4).
- **Split int4 weights for cooperative matrices by parity.** Load the bytes as one
  matrix, split it elementwise into the even and the odd weights, and store the
  activation in that order. Split into matrices of the same component type and
  convert after that, because which element an index means depends on the type.
- **Record command buffers with `SIMULTANEOUS_USE` when they run cooperative
  matrices** (RTX 5070 Ti). Without it, command buffers
  recorded after others have run make those kernels many times slower for a third
  of all later submissions. Recording everything once up front avoids it too.
- **Let the kernel read a rare missing weight from host memory.** Whole experts
  arrive at the copy engine's rate, and the card never waits for the host to
  notice a miss, which in a decode step costs more than the read. Cooperative matrix
  tiles read in place at less than half of that rate, so prefill copies.
- **Find swappable weights through a table of buffer addresses.** The kernels follow
  an address per expert, in VRAM or in imported host memory, without a branch and without the
  size limit of a bound buffer. As fast as bound buffers, also for cooperative matrix loads.
- **Round a matrix' input to int8 in calls of every size, where the accuracy allows it.** The sums are integers then, so a
  position has the same bits alone as in a piece, whatever kernels compute the two, and one accuracy check covers both. With weights of few bits the rounding costs nothing measurable (27B).
- **Split a query's attention into parts that can be joined.** A workgroup takes a run of keys and leaves its sums together with its largest score; a second step scales
  the parts to the largest of all. Keys and values are read once, no score is stored, and there are workgroups enough for a single query.
- **Keep keys and values in int8 with a scale per row**, the products in f16 after converting the tile: the same accuracy as f16, half the bytes, twice the context in VRAM (27B).
- **Page keys and values that do not fit VRAM, and bring them ahead on the copy queue.** Pages of a fixed size in VRAM or RAM, reached through a table of addresses; a ring in VRAM that the
  transfer queue fills while the layers without attention compute, the page being written kept in VRAM too. Pages read by kernels between the attention's steps arrive at half the bus' rate and add
  their time; ahead, a token deep in RAM costs what the bus takes beyond the layers' time: 2.7x faster with all keys and values in RAM (27B).
- **Let the queries of a verify call share one read of the keys.** One workgroup scores a run of keys for all queries and heads that read them with cooperative matrices; a call of 8 deep in the
  context takes a third less time, a single token 5 % less (27B).
- **Count registers before tiling attention.** Nsight Graphics showed the matrix units a third active and 7 warps a core, waiting on loads: four subgroups with a quarter of the columns each, two heads
  sharing a key load, and each subgroup finishing one tile's scores took a quarter off prefill attention; three heads, or queries in shared memory, were slower (27B).
- **Scale attention to a running maximum.** One pass over the keys with sums that are rescaled whenever the largest score so far grows replaces a pass for the maximum and one for the sums:
  every key is read once, +1 % prefill at 8k tokens (27B).
- **Give one matrix tile more positions.** The weights of a tile are decoded once for all of its positions, so 128 positions a workgroup in place of 64 took 30 % off the matrix products of a dense prefill.
  256 were slower, for want of shared memory and registers (27B).
- **Write a separate kernel for a matrix of few rows.** One made for tall matrices starts too few workgroups for a projection of 48 rows and leaves the card idle. With a kernel of four rows a workgroup,
  and the residual's addition done by the norm that follows it, a decoded token took 15 % less (27B).
- **Let the kernels keep what they read from RAM.** A missing expert that is read in place
  and then copied for later tokens crosses the bus twice. Instead the host empties some slots before a
  call, the router's kernel hands them out, and the products store what they load. It halves the bus traffic:
  -16 % time a token with a seventh of the experts in VRAM, nothing with nearly all of them there (Flash-Next, Qwen4).
- **Replace the experts with the fewest uses, old uses fading by a few percent a token**, not simply the ones unused for longest: 8 to 12 %
  fewer misses with a seventh of a large MoE's experts in VRAM, the same with two thirds of a small one's. The best choice in
  hindsight would halve the misses again. A set that follows the text misses a quarter as often as one
  fixed by calibration counts. On a text that changes its subject it beats the best
  possible fixed set.
  It starts from the calibration's set or from what a prefill left. Giving it the experts the
  prompt used last before the first token delays that token and is no faster after 256.
- **Round activations to int8 only after a Hadamard transform** when one scale per row
  must do. It cut the KL of rounding by a quarter to a third for 1 % of the
  expert pass. f16 activations halve what is left, for half as much time again. Next to int4
  weights the difference between the two disappears.
- **Swap a layer's missing weights while the layer before it computes**, into two
  sets of slots. With a quarter of a small MoE's experts swapped, the expert passes
  lose 8 % at 4096 tokens a piece and 2 % at 16384. Computing them on the NPU and the
  iGPU instead costs more from 1024 tokens a piece on, even with a perfect split, because they
  are known only after the layer's router ran. Borrow the slots from the experts unused for
  longest, but not from a layer that then lacks more than the others: the fullest layer sets
  the size of both sets. With too few slots for a layer let it take several rounds through the two sets: without
  them the GPU reads what is missing in place, at a tenth of the speed and in jobs so long that the desktop stands still.
- **For short prompts let a kernel copy the missing experts the router chose** from host
  memory to the slots. The card knows them without the host, and few are missing: half the time of
  uploading all ahead at 64 tokens, the same at about 300, +25 to 40 % from 512 on.
  With most experts in RAM, upload the half of each layer that the calibration used most and let the kernel copy
  the chosen ones of the others: up to 25 % faster than either way alone from 200 to 1000 tokens (Flash-Next).
- **Build an MoE's lists on the card.** One workgroup counts, sums up and scatters a piece's
  routes in shared memory and writes the grids of the indirect dispatches that follow. No layer waits for
  the host, so a whole piece is sent ahead.
- **Pass a model's sizes to the kernels as specialization constants.** The driver makes the
  same code of them as of numbers in the source, at the same speed and with the same bits,
  with two exceptions. A check whether a lane still has data must be a constant `false`
  where all lanes do: the branch keeps the driver from fusing a multiplication with the addition
  behind it, which changes the output. And a loop whose number of turns is such a constant, around
  the loads of a small kernel, stayed slower even for one turn (3 % of a decode step): longer
  rows get a kernel of their own, compiled with a fixed number.
- **Give a subgroup the short rows of several matrices.** Rows shorter than a
  subgroup's load leave lanes idle. Taking one output row of all active experts
  at once fills the lanes and sums the experts in the same pass.
- **Stage a tile's activations in shared memory for the subgroups that share them**, loaded
  for the next step while this one computes. Cooperative matrix loads of the same activations
  from global memory by each subgroup were the limit of the routed experts beside the weights'
  decode (-7 to -12 % on gate and up) and of the dense int8 products: four subgroups on
  consecutive rows of one tile of positions took them -18 % at width 2048, -37 % at 4096, and
  tiles of 32 positions -44 %, prefill pieces +5 %. Two or eight subgroups, and sharing the
  weights between two tiles of positions as well, were no faster; prefetching into registers
  was slower (registers). A matrix with few rows and wide f16 activations (a hyper-connection's
  first, 256 rows) gains most, -45 %, as long as its tiles leave enough workgroups to fill the card: few rows
  a subgroup rather than few positions; prefill pieces another +3-4 % (Qwen4).
- **Pad an MoE's rows per expert to the tile that still decodes its weights for enough positions.**
  A tile of 16 positions decodes and loads all of the expert's weights, and takes nearly as long as one of 32; padding to 32 instead of 16 saved 6 % of gate and up at 4096 tokens a piece despite
  6 % more rows. With few positions per expert keep 16 (Qwen4).
- **Merge the activation function into the GEMM that feeds it.** A tile that
  holds the same gate and up rows writes their SwiGLU product, so neither is stored.
- **Store rows in the order the next product wants.** With gate and up rows permuted
  at build time, the down product's even / odd order costs nothing.
- **Keep a recurrence's state columns in registers and load the next position
  ahead**, -26 % against loading at the start of each step. Forms with more
  columns a subgroup, or a column a lane without subgroup sums, were slower.
  Such a step-by-step recurrence is bound by each step's own chain: loading
  4 or 8 positions ahead, sums over 4 to 16 lanes instead of 32, and the inputs
  of 16 or 32 positions staged in shared memory for 4 to 16 subgroups of a head
  took 1.0 to 2.9 times as long (Qwen4).
- **A chunked (WY) form of the recurrence in f32 SIMT code did not beat the step
  form**: chunks of 32 positions, a parallel kernel for the in-chunk inverse and
  products, a serial one through the chunks. The serial part took 0.8-1.0 times the
  step form and the parallel part another third, 7 % slower end to end in six layouts.
  It does three quarters of the step form's FMAs, and its matrix products are bound by
  shared-memory loads (four FMAs per 16-byte load), not by FMAs. It needs many
  FMAs per shared load, or matrix units with the precision of the state (Qwen4).
- **Split one query's attention into steps of many small workgroups**, less than
  half the time of the form that is fastest for many queries.
- **Let neighbouring queries of a sparse attention share a workgroup** over the
  union of their selected blocks, with a bit per query and block and an online
  softmax, so a key is loaded once for all of them. A query a workgroup is bound
  by its own key loads even when they hit the cache. Two queries: -47 to -57 % on
  the attention, +11 to +16 % on a prefill piece; four read too many blocks that
  are not their own once the context is several times the selection (Qwen4).
- **Cache selected attention blocks by recency of use, not of position.** With a
  block indexer, consecutive queries choose almost the same blocks, spread over the whole
  context. The card can keep the cache without the host: it reads a missing
  block from host memory in place, and beside the steps after the attention a single workgroup picks
  slots by a clock and a second kernel copies (Qwen4).
- **For a prefill, upload all keys and values of a layer, not the chosen blocks.** A
  thousand queries together choose nearly every block. The upload hides behind the
  layers without attention, and all layers share one buffer: -11 % speed from an empty context to 262144
  positions, -17 % to 524288 (Qwen4).
- **Split a large upload between the small ones that share its queue.** A copy queue works in order,
  so a layer's keys and values in one piece hold up the experts the next layers wait for. A third of them after each
  layer's experts saved 6 % of a piece's time at 524288 positions and 9 % at 1048576. After that the bus
  itself is the limit. Giving the shared buffer back right after the attention instead of after the
  layer gained nothing (Qwen4).
- **Give a top-k on the GPU a fixed order.** Lists filled through an atomic counter change
  their order from run to run, and with it the rounding of the sums over them. Prefix sums
  instead of the counter give ascending lists and the same tie every time, so
  that outputs can be compared bit by bit (Qwen4).
- **For a short prefill, let the GPU copy the experts its router chose, and upload only the likeliest
  ahead.** Uploading everything a layer lacks ahead of it costs the same whatever the prompt's
  length, more than the compute of a few hundred tokens. A kernel that copies what the router chose
  leaves no waits but copies at the rate the GPU reads host memory, half the copy engine's, and
  it is on the critical path. Between the two, upload a fixed number of the missing experts that
  calibration used most and copy the rest on demand: -6 to -9 % in the middle of the range. Below
  it the missing experts, the rarely used ones, are too rarely chosen for a ranking to pick them (Qwen4).
- **Upload beside the compute, in blocks of half a megabyte or more.** A copy
  queue at full rate costs a running kernel 2-7 %. Blocks of 64 KiB take
  almost twice as long per byte.
- **Resolve an indirection once for every kernel after it.** The routed
  experts' down products of a decoded token found each expert through its pick
  and then the expert table, two dependent loads before the weights. Gate and
  up load both anyway and now write the resolved address, number and weight;
  down reads that: -0.3 % a token, the same bits (Qwen4).
- **Look at the machine code for loads of single bytes.** The driver loads a cooperative matrix' tile of int8 in words
  only where the bytes that a lane owns lie side by side, which is along the inner dimension of the product; along the
  other one each byte is a load. Keys are read right as rows, values are not: stored in blocks of 64 rows, turned, they halved
  the attention's load instructions, with the same bits (ACE Music, 27B). By itself that gained little: see the next item.
- **Give a small attention as many workgroups as fill the card, and load all of a workgroup's keys and values first.**
  A few queries over some thousand keys in 32 workgroups waited for one load after the other. A quarter of the keys a
  workgroup, all its tiles loaded before the first product, took the step to a third and a token -10 % (ACE Music).
- **Let the number of workgroups divide well by the card's cores.** 512 on 70 cores are 7 on some and 8 on others, and all
  wait for those. At least 1024, of two rows if need be: -2 % a token (ACE Music), -1 % (27B). For calls of 8 positions
  it is a loss of 40 %, since every workgroup loads their inputs.
- **Issue every load that does not depend on the sum before the barrier.** A norm's weights loaded behind it cost one more
  way to memory: -1 % a token (ACE Music). So do the second half of a product's short rows, loaded with the first:
  -1 % (ACE Music).
- **Take a delta-net's recurrence in blocks of positions, as matrices.** In a block of 16 the updates are a triangular system
  that depends on keys, queries and rates alone: its inverse and four matrices made of it, for all blocks at once, turn
  the state's way through a block into 26 products of tiles instead of 16 steps that wait for each other. Recurrence and
  convolution of a whole sequence took -55 %, at the same error (ACE Music's transformer). The bits are others than those of
  single steps.
- **Multiply a pixel once with all taps of a convolution that has few outputs, and add the taps up afterwards.** A 7 x 7
  convolution to two channels loaded each of 128 inputs 49 times for tiles that were padded to 16 channels. As one dense
  product of 98 rows a pixel and a small kernel that sums over the neighbours it took a quarter of the time (ACE Music).
- **Write whole vectors.** Sixteen single values a lane, scattered over as many lines, were half of a kernel's time; through
  shared memory and in vectors they cost nothing to speak of (ACE Music).
- **Count the registers of large workgroups.** One of 1024 invocations has 64 for each. A sampler with two arrays of 36 spilled,
  and unrolling its loops made it slower still; writing the penalized logits back and reading them again is free (ACE Music).
- **Merge small dependent dispatches.** GEMVs of a few MB that wait for each other
  reach half to four fifths of the memory bandwidth that one long run reaches. Up to four matrices that read the same
  input, one dispatch whose workgroups find their matrix in the push constants, took a call of 8 positions -2.3 %
  with the same bits; one position, bound by the weights' bytes, stayed the same (Qwen4).
- **Keep shared-memory operands in the cheapest form.** An int8 mirror of pooled
  keys scored about 10x faster than an f32 form (Flash).
- **Give each position its own workgroups in a small kernel that is compiled per position count.** A
  hyper-connection's mix that took all positions of a verify call in one row of workgroups held their
  activations and sums in registers: 8 positions cost 4x one. One position per workgroup, the grid's second
  dimension over the positions, cut a call of 8 positions by 9 % and of 4 by 3 %, the same bits (Qwen4).
- **Run a transformer that sees its whole sequence layer by layer, with a text engine's kernels.** A diffusion
  transformer of delta-net and attention layers took a third of the time in int8 weights, activations and keys, made
  at load by the kernel that transforms the activations, with all rows of a layer in one dispatch. The causal kernels
  needed three switches: the recurrence's direction, the attention's mask, positions from the row's number. Its error in
  the sound is 1.7 times the one that the model's own bf16 makes (ACE Music).

## NPU graphs

- **Bind weights as graph inputs instead of constants.** It is as fast, lets
  layers share one compiled graph, and lifts the constant size limit (NPU).
- **Share weight buffers between graph sets**, -50 % peak RAM and -36 % load
  time (NPU).
- **Read weight inputs swizzled**, +17 % prefill and +10 % decode (NPU), up to
  -18 % per dense graph (Flash).
- **Fold scales and signs into neighboring weights**, and move ops the NPU does
  poorly to a neighbor, -17 % per block (Image).
- **Replace a serial op chain through DDR with one custom kernel.** Norms and
  activations in one SHAVE kernel took -17 % per graph (Flash) and -7 % (Image).
  Stock chains that already stay in CMX gain nothing.
- **Keep intermediates in CMX, group recurrences by head, and match the
  compiler's fused forms**, +67 % over a series of steps (NPU).
- **Drop passes another stage redoes.** A softmax without its normalize pass,
  when the host merge divides anyway, took -26 % per block (NPU).
- **Record command lists once and mutate their arguments.** Re-recording per
  chunk cost about 20 % (NPU).
- **Record lists on their own thread**, because an append waits while the NPU
  runs (Image).
- **Size job slots by fill.** Wide slots for full batches and narrow ones for
  short pieces took the expert pass -27 % (Flash).
- **Run VAE-style convolutions as halo tiles on the NPU**, with norms on the
  cores, 2.9x (Image).
- **Batch a ViT decoder's tiles into fixed-shape NPU graphs**, one graph per
  layer over several tiles with the attention inside, norms and residual
  scales folded into f16 weights: 2x over the cores, output within 0.5 % (Image, H3).
- **Order rows by modulation entry.** When rows of one sequence take
  different per-row modulation, group them by entry and pad each group to
  whole jobs; full attention ignores the keys' order (Image, H3).
- **Bound the executions recorded at once.** Too many appended graph
  executions exhaust the driver's descriptor memory; keep a window of
  lists alive (Image, H3).

## Low-precision accuracy

- **Rotate queries and keys before rounding them to int8.** A Hadamard transform of a head's channels leaves
  the scores as they are and spreads the few large channels: the error of int8 scores fell by a third, and the worst step's by
  more (Image).
- **Find which error dominates before raising precision.** Activation error,
  not int8 weights, was the KL, and rotating the activations cut it about 26x
  (NPU).
- **Rotate before quantizing.** Int4 per-row GPTQ on block-Hadamard-rotated
  weights is faster than the grouped export, with about half the KL (NPU).
- **Choose a weight format on the whole model, not on one layer.** Carry all candidates
  through the model together while calibrating, each with its own streams: one float pass serves
  all and nothing is written. In a MoE the order of one layer's errors held, but not their size: halving
  a layer's error energy took only a quarter off the final KL, since changed routes carry much of it.
- **An offset per group is worth more than a scale per group.** For int4 in groups of 32, scales
  alone lowered a small MoE's KL by a tenth to three tenths, scales with offsets by a quarter to four tenths. In a
  cooperative matrix GEMM they cost a sixth and a third of the expert pass. One scale per row
  stays the fastest, and GPTQ brings it near an uncalibrated `Q4_K` on text like the calibration's
  (code). On chat and other languages its KL is about one and a half times that of `Q4_K`.
- **Compare formats on every kind of text the model will see.** On code alone, formats of a small
  MoE looked close. On multilingual text the same build had five times the KL, and the order
  of calibrated and uncalibrated formats was reversed.
- **Damp GPTQ more where a matrix sees few samples.** A routed expert's down matrix, calibrated on
  its own tokens, lost a tenth of its error on held-out tokens with 50 times the usual damping, at no cost (MoE).
- **Follow GPTQ with a local search that stays close to the float weights.** One code at a
  time, if it lowers a quadratic error with a ridge of 1 to 3 times the mean diagonal: a fifth less squared
  error of an expert on held-out tokens, an eighth less KL on chat and multilingual text, the same on code, in an unchanged
  format. Rows are independent, so it is parallel and repeatable (MoE).
- **Reach more bits by coding what a code leaves over with the same code again.** Encoder and
  decoder stay as they are, the decoder adds two levels, and each matrix can have one code or
  both. Give every row its own scale in both, chosen by the error within the levels plus what is
  cut off at their ends: with one ratio for a matrix the few heavy-tailed rows kept most of the error.
- **With two codes, let the first scale reach the outliers.** Rows that are heavy-tailed in the basis they are stored in
  lose most at what the first scale cuts off, which the second code cannot bring back. Choosing the first scale for the error
  that the second one leaves, not for its own, made 8 bits in the trellis code better than int8; before that it was ten times worse (MoE).
- **Choose the bits per matrix by error per byte, then check the sum on the whole model.** Matrices of equal size differ by
  almost an order of magnitude in what 4 instead of 8 bits cost a layer: output projections most, attention queries least. Each
  saving looked small in its layer, all together they cost over a quarter of the whole model's KL; the two cheapest, a third
  of the bytes, cost nothing measurable. Keep the dense matrices of both precisions as files and merge them by name, so that a
  trial needs no new encoding of the experts (MoE).
- **Two codes a weight in place of int8 only where int8 loses accuracy.** On two MoE models whose dense matrices were good
  enough in int8, the same 8 bits in a trellis code left the KL unchanged and cost 3 to 16 % of the prefill and 4 to 30 % more time a token, the
  more the fewer experts cross the bus: decoding two codes a weight is more arithmetic than an int8 product, and the decoded levels need a place
  in VRAM. A smaller error of single layers did not show in the whole model. Measure int8 in the engine first (MoE).
- **Check the activations' rounding by input width when a model's widths are no powers of two.** A Hadamard transform in blocks
  leaves an outlier in its block, and one int8 scale per row is then too coarse for the other blocks. One input a layer, that of
  the mixers' output projection, had the whole loss; f16 for it alone repaired it, a scale per block only half. With int8 weights for both, that
  one product decided whether the model met its accuracy gate (MoE).
- **Weigh calibration positions by the residual they are added to.** A few tokens with activations a
  thousand times the others' otherwise decide the rounding alone, and their second moments cannot
  be factored in single precision.
- **Judge a quantized image model against the float noise.** Two float runs with the same seed that differ
  in rounding alone drift apart visibly, so a fixed limit on the distance to the reference says
  little; measure that drift first and read rendered text back.
- **Code weights along the row instead of one by one.** In a trellis code of 4 bits, a weight's level depends on its own bits
  and the 8 that follow. With GPTQ's feedback on every open path it took two thirds off an expert's error on held-out tokens,
  where a local search on int4 takes a fifth, and a fifth to two fifths off the whole model's KL, at the same size (MoE).
- **Let the code decide how the kernels load it.** What follows a weight should be a whole aligned load further on, so that a
  matrix load brings it. Chains may go on in another row that the same kernel computes: long chains hide the loss at their ends, which
  grows fast below a few hundred weights, and closing short ones on themselves loses even more (MoE).
- **Make the levels from shifts, XOR and one addition of two fields.** Four levels a word, straight into the packed int8 dot
  product, with int8 activations: calls of a few positions got faster than int4 converted to floats, and the extra time of prefill
  halved, for 14 % more weight error than levels from a polynomial and no measurable loss on code (MoE). Check such a
  function at the ends of chains too, where its terms may cancel.
- **Give a kernel enough subgroups.** With few large ones the card waits on latencies; halving the rows a subgroup takes
  made a kernel with much arithmetic clearly faster (MoE).
- **Compute such levels, do not look them up.** Two integer products and an odd polynomial were 5 to 8 times
  faster than a constant table in a shader (MoE).
- **Keep open paths of a Viterbi search as pointers, not copies.** One byte a state and step in shared memory, one thread a state:
  the code two weights on, from which the level and the state before follow. Feedback then follows the pointers, and only what is
  still undecided is looked up by path. About 20 times faster than copying every path's errors at each step (MoE, GPU).
- **Judge a quantized model's KL against its own spread.** Two equally good encodings of the same experts, with the same error
  in every layer on held-out text, gave whole-model KLs on code a fifth apart, and a damping changed by 2 % moved it back: a few
  of the text's first positions carry the difference. Compare per-layer errors and repeat with a small change before taking a
  whole-model difference of that size for a property of a method (MoE).
- **One random column order for all rows is enough for such a search.** It lets a GPU treat the rows alike, and the
  error on held-out tokens stays within a point of a separate order for each row (Qwen4).
- **Keep constant `powf` away from the compiler when bits are compared.** Whether it folds the call or leaves it to the C
  library depends on inlining, and the two can differ in the last bit. One rotary angle then made two programs from
  the same source quantize differently (Qwen4).
- **Judge a better rounding on held-out tokens.** With few tokens an expert, an optimizer took a quarter
  off the error it trained on and nothing off the rest (MoE).
- **Give GPTQ to small matrices with correlated inputs first.** The low-rank mixes of
  hyper-connections, int8 by plain rounding, changed more expert routes than all other dense matrices.
  Their narrow input makes the calibration almost free. Keep the router itself unquantized (MoE).
- **GPTQ pays for int8 weights too, in the free-running output.** On a
  diffusion transformer with static int8 activations it cut the block
  errors only 3-7 % and left the per-step error unchanged, but the
  free-running image moved about +2.6 dB closer to the reference and a
  large one +1.3 dB closer to the Q6_K backend's: the weight errors
  compound over the steps. The Hessians of all blocks' inputs are
  collected in one calibration pass as packed lower triangles (half the
  memory) (H3).
- **Use calibrated static int8 ranges** folded into norm weights and row scales,
  which removes per-token rescale passes, +43 % for +9 % KL (NPU).
- **Calibrate on frozen texts of several kinds, and judge on a long text.** Mixing
  code, prose and poetry in three languages instead of drawing on live source
  files makes builds reproducible. KL fell 5 % on a long text and rose 7-40 % on
  a short one, so a short text alone misjudges a calibration (Flash). Conversations
  in many languages, 60 % more tokens on top of code and prose, took a fifth off a small MoE's KL on chat and
  multilingual text and cost none on code. Use another source than the check texts'.
- **Calibrate a model of tokens that no text has on its own output.** For a language model that writes music tokens
  a first build, calibrated on one song, wrote 31 songs from descriptions made for it; calibrated on these the 4-bit
  build lost a fifth to a third less KL on music tokens and scores (ACE Music).
- **Bound every intermediate of an f16 computation.** A chunked (WY) gated delta
  rule with a blocked inverse keeps all intermediates in range, about 18x lower
  KL than a Neumann product whose partial products overflowed (NPU). Order the
  rescales of a per-row-quantized matmul by size: a text encoder whose early
  layers' folded row scales were ~60x a transformer's overflowed to inf until
  the row maximum was applied before the row scale (H3).
- **Guard f16 range on the NPU.** Floor epsilons, pre-scale l2 norms by max-abs,
  accumulate cumulative sums in fp32, and scale up subnormals the device flushes
  (NPU).
- **Scale an MLP's hidden state by a power of two where it exceeds f16**, and undo
  it where the product's result is added: an image transformer's SwiGLU state
  reaches several times f16's range, which turned every denoising step after the
  first into NaN; 1/256 on the card costs nothing
  (Image, H3).
- **Store a residual stream that exceeds f16 at a calibrated scale per
  block.** Fold `gate / c_l` into the projections' row scales and make the
  step between blocks one multiply; RMSNorms ignore the scale (Image, H3).
- **Keep several scales per group.** One scale per stream lost visible KL on the
  hyper-connections (Flash).
- **Center keys cheaply.** A softmax ignores per-channel key offsets, so the
  previous step's means work as well as the block's own (Image).
- **Dense models tolerate 4 bits better than experts do.** In a trellis code with one scale per row and calibrated feedback a dense 27B model
  kept a third of the KL that a mixture of experts with the same code has on code. Its matrices see every calibration token, an expert only its own.
  Raising any one kind of matrix to 8 bits gained less than the measure's noise: try 4 bits everywhere before searching for a mix. That held for the parts that draft too: a drafter with 4 bits had as many drafts accepted as the float one.
- **Every matrix in every format once, then any mix of them.** Encoding is the slow part of a format comparison. With a bank of encoded
  matrices a run of the whole model takes about a twentieth of the encoding time, and a dozen mixes share one pass over the layers.

- **Exchange a decoder's repeating noise for new noise.** A decoder that predicts spectra from a coarse latent places noise
  on the latent's grid: the same waveform comes again a row or more later and sounds like interference. Where the whitened
  spectrum is like itself whole rows before, over a wide band and with neither a partial nor an attack, noise of the same
  local power and channel covariance takes its place, which costs next to nothing (ACE Music). Take the partials out first:
  their phase moves on from row to row, that of a repeating line stands still. Without that the overtones suffer, and a
  song that had no audible noise sounds worse than before. Rejected for the same fault: leaving out the middles of the frames in the
  inverse transform, another window length, more sampler steps, rendering in overlapping windows.
- **Test every shared part once by itself.** A listening test of a port against its original says nothing about a fault that
  both have; a part that all variants share stays unsuspected (ACE Music's decoder).

## Memory and data movement

- **Keep a streamed model's decoded layers in VRAM for a job of several passes**, as many as fit at its start. Alone on
  the card a step needs no upload and no decoding: -10 % at a megapixel, a small image twice as fast. Next to
  a chat model the rest goes on streaming (Image, H3). Let them take the free memory only when everything else of the
  job has its own: a later stage's buffers otherwise push the card into paging, twice as slow or out of memory.
- **Reuse a decoder's buffers and upload its weights once per run.** An allocation, an upload and a
  submission per convolution took longer than the convolutions did (Image).
- **Compute the tiles of a tiled network together.** An encoder that went over an image tile by tile, a submission and
  a weight upload per convolution, kept the card at a quarter of its power. Sixteen tiles a batch in one submission, on
  the products above, took a thirtieth of the time (H3).
Binary:
- **Deflate large embedded data, inflate on first use.** SPIR-V, instruction
  tables, calibration texts and an embedded source corpus shrink 3-10x with
  the deflate the image decoders link anyway; read-only data falls by more
  than half and the shipped binary by about a sixth, at a one-time
  inflation per item when first used.
- **Enable only the Unicode tables a regex uses.** A pre-tokenizer needs
  general categories and Perl classes; the full table set is twice as large.

Host:
- **Load only the GPU's Vulkan driver.** The loader starts every installed
  driver when an instance is made, used or not; the integrated GPU's took four
  fifths of the device's start. Selecting the discrete GPU's driver first
  (`VK_LOADER_DRIVERS_SELECT`, all drivers if it finds no adapter) cuts the
  device's start 5x and a short CLI run by a fifth, start and exit together.
- **Read a tiled stage's weights once per run, not per tile**, 3.5x on a
  ViT VAE decoder on the cores (Image, H3).
- **Recycle large blocks.** The Windows heap returned every large buffer to the
  OS and each layer re-faulted it, +40 % prefill (GGUF).
- **Read large weight files unbuffered and in parallel.** The file cache pushed
  out pinned pages. A few readers saturate the NVMe, and both fewer and more were
  slower, about 4x on load (Flash).
- **Convert a table block by block while reading it.** Reading the whole file
  and converting it afterwards held the source twice beside the result. Reading
  in row blocks gives the same codes with about -3 % peak load memory and half
  the table's load time (Flash lm_head to int8).
- **Give parallel readers their own file handles.** Windows serializes
  synchronous reads on one handle, over 1000x on cold rows (Flash).
- **Map a table that is read in thousands of small pieces, and prefetch them in one
  call** (`PrefetchVirtualMemory`, from a few threads). Windows lets the cached reads of one file wait
  for each other even through separate handles, and copies from a mapping do not: about 60x
  faster for cached rows, 4x for cold ones. Without the prefetch cold rows are slower
  than plain reads (Qwen4's n-gram rows in prefill).
- **Write buffers once, where they are read.** Bind outputs at their consumer's
  slot and remove zero fills that the next write overwrites. Mostly speed
  neutral, with -7-11 % host wait on the NPU (Flash), -10 % on a decode step
  (Flash) and -4 % on the VAE (Image).
- **Keep only the host's share of a table another device also holds.** With
  the lm_head on the GPU, the host keeps just the rows it computes beside it and
  reads the rest back if the GPU is lost: about -0.5 % memory, speed and
  accuracy unchanged (Flash).
- **Load rarely used graphs on first use.** The vision tower's graphs (blobs
  and the driver's copies) loaded at startup for every chat; loaded with the
  first image they cost about -2.5 % peak memory of a text session and one
  short load on the first image (Flash).
- **Keep threads persistent** instead of spawning them per step (Flash).
- **Store long-lived state in immutable shared segments**, so a snapshot's size
  does not grow with the conversation (Flash).
- **Remember which segments the device already holds.** A weak reference per
  segment, dropped when its positions are written again, makes going back to a
  state of the same conversation 5 to 30 times faster than to another one's
  (Qwen4).
- **Keep the display and system awake while serving.** In display standby the
  iGPU stalled at random points, a 44-57 % higher prefill rate when kept awake
  (NPU).
- **Keep the iGPU out of its idle power state** during long NPU work, +41 %
  (Flash).

GPU:
- **Choose memory types deliberately.** Keep shader-read buffers device-local
  and readback buffers host-cached. Reuse the readback
  destination, since a fresh allocation is limited by page faults, about 6x
  (GGUF).
- **Pool per-call buffers**, 3.6x on allocation and about 9x on release (GGUF).
- **Sub-allocate small buffers from larger blocks.** Many small allocations next
  to large weights lost the device (GGUF). Place first fit across
  all blocks and size the last block to what is left: bump allocation in fixed
  blocks left each block's tail and most of the last block unused, about -6 %
  of the decode's VRAM (Flash).
- **Upload only what a split runs on the device.** When a table is split
  between a GPU and the cores, rows past the largest split never run there:
  about -3 % VRAM, speed and output unchanged (Flash lm_head).
- **Stream weights through reused VRAM slots for prefill**, because a chunk
  reads each weight once (GGUF).
- **Overlap uploads on the transfer queue with host work**, and prefetch the
  next matmul's rows (GGUF).
- **Import host memory as GPU memory** and write outputs in place (GGUF, Flash).
  Not a wide output of several rows: an output head of 4 to 8 positions writing a few floats per subgroup
  across the bus ran at a third of its rate. Written to VRAM and moved by one copy step in whole lines, a
  verify call of 4 positions took -12 %, of 8 -18 %. The writes of one position hide behind its weight reads;
  keep those direct (Qwen4).
- **Calibrate on the GPU layer by layer, with the activations in RAM.** They cross the bus once per use, which
  costs little beside the products. Run a MoE once for all texts, so that each expert is loaded once and not
  once per text. With GPTQ and a local search on the GPU too, a build took about a fourteenth of the time on the
  cores (Qwen4).
- **Record decode command buffers once and resubmit them**, +3 % (GGUF).
- **Let a missing expert be read from RAM in place, and cache it.** The
  kernels follow a table of addresses, so a job never waits for the host. The
  experts a token missed replace others: a third to two thirds of the misses of a fixed set, and up to -17 % time a token, with a quarter of the
  experts in VRAM. With nearly all of them there it gains 1 % (Qwen4).
- **Respect the VRAM budget.** Past it, WDDM silently demotes VRAM to system RAM
  and decode collapses, so plan from `VK_EXT_memory_budget` less a reserve
  (GGUF), and cap the process below the card's size so that other applications
  keep room. Read the budget again after allocating: under pressure from another
  application it falls only then. Keep what can be spared in separate allocations that
  can be freed one by one.
- **Count all devices against one residency limit.** What the NPU and GPUs keep
  resident shares one WDDM limit. Importing only part of the expert pool avoided
  device loss at full context, with speed within 1 % (Flash).
- **Recover from device loss in-process** by rebuilding and re-uploading (GGUF),
  and drop and re-upload when another application takes the VRAM (Flash).

## Splitting work across devices

- **Only bytes resident in another device's memory leave the DRAM bus.** The
  gain comes from where the bytes live, not from faster compute.
- **Split matmuls by rows.** Keep the first rows of every big matmul in VRAM and
  compute the rest on the CPU, with fewer VRAM bytes than whole-layer offload
  (GGUF). A card that holds the dense part and the experts used most needs no
  split: whole layers there, the other experts read from RAM (Qwen4, Flash-Next).
- **Add a streamed share for prefill**, resident, streamed and CPU rows with
  fractions from measured rates (GGUF).
- **Put a share of the attention on the GPU**, balanced by query rows
  (GGUF); on a discrete card beside an NPU and iGPU, K / V copied to VRAM
  once per block and the share from a frozen fit of both devices' rates (H3).
- **Keep decode MLPs on the cores plus VRAM rows when the NPU is slower there**
  (NPU).
- **Put the recurrence on the iGPU between NPU graphs**, with host buffers
  imported zero-copy, +26 % (NPU).
- **Move whatever bounds the NPU to the iGPU while the iGPU has slack**, until
  both are bound: hyper-connections +7-8 %, gated norm and rotation +4 %,
  attention -23 % on its layers, indexer scores +2-3 % at depth (Flash).
- **Split experts between devices by estimated time per device**, +9 % (Flash).
- **Split far attention into key blocks merged by log-sum-exp**, which reaches
  long contexts and lets a second device share the blocks, +9 % (NPU).
- **Add an iGPU share of the blocks**, spreading its chunks through each block,
  -15-18 % (Image); -9 % of the transformer where it then binds on the cores'
  attention, which slows next to the iGPU (H3). Size the share so the iGPU
  does not finish a block last: one chunk of 16 less took a further -7 %
  (H3).
- **Overlap NPU and iGPU jobs rather than alternating them** on shared DRAM:
  an NPU job overlapped by iGPU jobs ran only 2 % longer (H3); check a
  device's idle time first (ETW packets), a utilisation dip is usually a
  wait on the other device, not bandwidth.
- **Split independent tiles between the NPU and the iGPU**, whole tiles
  through every layer on each device, -20 % on a ViT VAE decoder (H3).
- **Run the vision tower's per-patch work on the NPU and its attention on the
  iGPU**, 3-4x over the cores (NPU). A discrete GPU with cooperative matrices is another
  19-38x faster and 5-8x more efficient, the more so the larger the image (Qwen4).
- **Stream the weights of a rarely used model part** from RAM through two slots, each uploaded while
  the block before computes, with slots and work buffers taken from the VRAM plan's reserve: no VRAM
  lost for the rest of the time, and only small inputs notice the upload (Qwen4's vision tower).
- **Compute attention scores twice instead of keeping them** when there are too many for shared memory: once
  for each query's maximum, once for the sums. A column of ones in the values gives the sum of the weights
  in the same product. Best with 32 queries a subgroup; 64, whose
  matrices probably no longer fit the registers, are about 5x slower (Qwen4's vision tower).
- **Use int8 prefix K / V only when they do not fit**, about -30 % memory with
  many references (Image).
- **Keep the cores and discrete GPU free in prefill when other work needs them**,
  by placing it on the NPU and iGPU only (Flash).
- **Otherwise put prefill on a discrete GPU with cooperative matrices, even with most experts in RAM.**
  Uploading the missing experts beside the compute, it prefilled a large MoE 10x as fast as NPU and iGPU
  at 2.6x the tokens per joule, and decoded 15 % faster at 1.7x with the cores idle (Flash-Next).

## Scheduling and pipelining

- **Look for denoising steps that a distilled schedule does not need.** Of steps 0.02-0.05 of sigma apart one can go,
  for less change than rounding makes; one added where the schedule jumps to 0 does more than any of them (Image).
- **Read the next stage's weights while this one computes**, from another thread (Image, H3, ACE Music). What the next stage
  computes of texts that are known early belongs there too: two text encoders beside the language model cost it nothing, and
  were a ninth of what followed (ACE Music).
- **Let the card draw the tokens where nothing is drafted.** A kernel that samples as the host does, with its random numbers,
  and writes the next token's embedding into the residual runs 32 tokens without the host, byte for byte the same text. It
  takes the host's reaction off each token (-2 %) and the work off its cores (ACE Music).
- **Choose the sampler's steps by the flow's own curvature.** The errors of a flow came from its first steps, where small ones grow,
  and from its last, where the velocity turns fastest. A second-order multistep method with the times of a cosine needs 14
  evaluations where the midpoint method at equal steps took 32, and is closer to the exact flow by latent and by sound.
  Order 3 and grids that are dense at one end alone were worse on some songs. Measure against a very fine solution on several
  inputs: on easy ones everything looks converged (ACE Music).
- **Overlap pieces by what their edges depend on, and reuse the memory of maps that are done.** A decoder's pieces shared a quarter
  of their rows where 20 rows suffice for the same bytes. Maps that share their room let the pieces be twice as long in
  less memory: together -20 % (ACE Music).
- **Look at what the host does in a row at both ends.** Opening counters, reading a tokenizer, a whole table of embeddings of which a
  song needs little, freeing a model, noise, loudness and checksums took 7 % of a song's time one after the other. Beside each other or
  beside the card's work they take next to none (ACE Music).
- **Read several layer files at once, and import them afterwards.** One file at a time leaves a fast drive or the system's
  cache half idle, even with several threads a file: four layers together, and the small matrices beside them, took a load
  from 4.5 s to 2 (Image).
- **Do not give a model's memory back at the end of the process.** Unpinning 14 GB of imported pages one by one took as long as
  two denoising steps; the system does it at the exit (Image, H3).
- **Order a chain of small dispatches with compute-to-compute barriers only.**
  A barrier that also names the host stage drains the card each time: a
  decoded token of ~900 dependent steps took 22 % less time without it, +31 %
  tokens/s. Keep the drain where large steps follow each other: prefill
  pieces lost 5 % when their steps overlapped (Qwen4).
- **Run the products that read the same input side by side in one step**
  (queries, keys, values and gates; the feed-forward's gate and up): 16 steps
  instead of 25 for four layers of ternary products took them -7 % (Loyal).
- **Recompute a small transform in every workgroup that reads it** when that
  drops a step and the workgroups' own loads can be issued first: a
  hyper-connection's inner transform (256 values) done by each of the mix's
  workgroups, its weights loaded before it, made a decoded token ~0.7 %
  faster with the same bits, although each workgroup redoes it (Qwen4).

- **Shrink the jobs at a pipeline barrier.** When every job of a stage must
  finish before the next stage starts (all keys before any attention), the
  other device idles during the first and last job: smaller jobs there cut
  that idle time about 3x (H3).
- **Reorder the outer loops around the costly shared pass.** Layer-major prefill
  with one expert pass per large piece gave +76 %, and larger pieces +11 % more
  (Flash).
- **Pipeline sub-chunks over two buffer banks**, +11 % (Flash).
- **Overlap one half's GPU work with the other half's CPU phases**, +4-5 %, and
  keep two batches in flight, +2-4 % (GGUF).
- **Defer work behind phases that already run**, +1.5-2 % (GGUF).
- **Overlap the NPU and the cores chunk by chunk**, -32 % (Image).
- **Run two waves per decode step**, half the positions a layer behind, so the
  GPU runs one wave's dense part while the cores run the other's experts, -13 %.
  Queuing each wave's next GPU run behind the other's gave a further -7 % (Flash).
- **Submit the critical kernel first.** The iGPU runs separate contexts in
  submission order, and queue priorities changed nothing, +3-6 % (Flash).
- **Do deferred work just before its consumer, while devices are busy.** Moving
  a gather and combine into the next layer took the MoE pass -12 %, +3-4 % overall
  (Flash).
- **Prepare inputs while the devices run.** Packing keys chunk by chunk cut an
  idle block boundary by 55 % (Image).
- **Spin through short device waits.** Blocking waits and parked workers wake too
  late for short gaps, +6 % decode (Flash).
- **Merge small steps into the neighboring dispatch**, and copy only the ranges
  the host reads, several percent each (Flash).
- **Read each row once for all positions** in a step's mixer and head, -29 %, and
  use one attention path for every query count, 2.6x (Flash).
- **Compute only what later rows need.** Speculative head rows before the last as
  key and value only took -19 %, and 2.6x on catch-up (Flash).
- **Route short pieces through a cheaper path** than a full prefill chunk, up to
  2.7x on very short pieces (Flash).
- **Do the expert pass in one dispatch**, with partials summed in slot order,
  +11 % and bit-identical (Flash).

## Speculative decoding

More tokens per weight read is the decode lever, because verifying several
positions costs about as much as decoding one.

- **Use the model's own next-token head (MTP)** where it exists, about 2x on code
  with greedy output byte-identical (GGUF).
- **Quantize the drafter harder than the model it drafts for.** Only the
  acceptance rate depends on a draft's precision. Int4 drafter experts in place
  of int8 halve their memory and the bytes a draft reads: about +1 % decode at
  0.5 % lower acceptance, output unchanged (Flash MTP).
- **Use a block drafter** that drafts from the target's features, +25 % over MTP
  on code (GGUF).
- **Choose the drafter by the VRAM it leaves.** The block drafter is 5 to 22 % faster than the MTP layer, but takes the keys and values of 20000 positions. Load it if the requested
  context fits beside it, else the MTP layer if that fits, else the block drafter again: with keys in RAM its drafts read none, and it is 15 % faster at 78000 tokens (27B).
- **Draft from context without a model** by copying what followed an earlier
  occurrence of the last tokens, 2.6-2.9x on edit-style output and neutral on
  prose (GGUF). Written scores repeat themselves too: 1.6x with matches of two tokens on (ACE Music).
- **Blend contexts of all lengths, and know the genre.** Counts of what followed the last one to six tokens in the text, and a
  tenth as heavy in a few dozen other scores, give a probability for each guess; guesses go on while that of all is worth a
  further position's time. -17 % a token against copying the longest match, in a simulation on other scores (ACE Music).
- **Choose draft length by expected value.** Learn acceptance per match length
  online and draft only when it beats the alternative, +2-12 % on agentic turns
  (GGUF).
- **Reduce the draft vocabulary** to frequent ids, specials and ids seen,
  2.5-3.2x per draft and lossless (GGUF, Flash).
- **Roll back by replay** with double-buffered recurrent state instead of
  per-token copies, -33 % per verified token (Flash).
- **Price drafts with a cost model** and stop a chain once no longer chain can
  win, +5-6 % (Flash).
- **Measure step costs at run time**, +1.6-2.5 % at shallow depth. It lost up to
  0.9 % at depth, so use it only where it wins (Flash).
- **Couple drafter and target sampling** with shared Gumbel noise, an exact
  sample with more accepted drafts at high temperature, +1.6-4.8 % (Flash).
- **Make a batched verify bit-identical to single steps** by spelling out the
  order of sums and fused multiply-adds (`precise`, `fma`) in the kernels that
  are compiled per batch size. The compiler otherwise picks another order in
  each. No cost in speed; then drafts cannot change the output, and a rollback can
  be tested bit by bit (Qwen4).
- **Let a rollback replay on the device.** The verify writes the recurrence's old
  state beside the new one and keeps its inputs; the positions that stay run
  again, all layers in one step. 3 % of a verify step (Qwen4).
- **Switch the draft vocabulary by the text.** The frequent ids are nearly all of
  source code but two thirds of multilingual text, so the full vocabulary
  comes back for a while after a rare id. Half the time a draft, +17 % decode on code (Qwen4). For a
  block of 7 drafts at once, whose head is a quarter of its time: +4 % (Loyal).
- **Fit the cost of a verify position to the last calls.** With weights
  outside VRAM, positions share next to nothing and fixed costs draft far too
  much: -20 % against plain decode, with the fit -3 % at worst. Anchor the fit with
  expected small calls scaled to the measured level, not with large ones, which
  outweigh the measurements (Qwen4).
- **Keep the host's share of a verify step small**, since the card waits for it. Hand the
  sampler the logits where the card wrote them instead of copies (two copies of rows of the
  vocabulary's size cost a quarter of a step's host time), apply penalties only to the tokens they
  concern, find the largest logit by block maxima, let a draft's choice read only the part of the
  vocabulary that was computed, and read the next call's n-gram rows from disk while the card runs the
  drafts. Together +11 % decode on code with drafts, +4 % without, the same output (Qwen4).
- **Let the card summarize the logits that a draft's choice reads.** For 7 rows of drafts the host
  looked for the best 16 tokens and summed e^(v - largest) over all near ones, which took 1 to 3 ms a
  step, the most on flat distributions. A kernel beside the copy to host memory gives the largest value
  and that sum of each block of 512, so the host reads only the blocks with the best tokens, and the
  sum is exact. With the rollback beside the drafter's own steps in one submission, in place of a round trip of its own:
  +8 % decode on code, +12 % on prose, +11 to 14 % sampled (Loyal).
- **Try a model's drafter on its derivatives.** The 27B's block drafter, trained on that model's hidden
  states, keeps 87 to 96 % of its accepted drafts on a ternary model made from it, at 3x the decode rate without
  drafts on code (Loyal).
- **Calibrate acceptance at the mode's own temperature.** Head confidence is badly
  overconfident at high temperature (Flash).
- **Defer rollback with low-rank factors** so verify starts from one state, +29 %
  (NPU).

## Serving and prefix cache

- **Restore the longest kept prefix and prefill only the rest**, about 15x on a
  follow-up turn (GGUF).
- **Share snapshots of common prefixes and persist them**, about 50x for a new
  session on a known preamble (GGUF).
- **Share KV pages between checkpoints by content**, so a checkpoint costs one
  recurrent state plus its new rows.
- **Evict by cost** (recency, hits, class and learned replay time per freed byte)
  instead of LRU, and gate disk writes by the prefill time they save.
- **Space checkpoints by prefill time, not by tokens.** What a fast engine reads
  in a few seconds is many times a slow one's spacing (Qwen4).
- **Drop checkpoints that would add a prefill piece**, -19 % on the turn that
  crosses one (Flash).
- **Continue live.** A prompt that extends the engine's tokens needs no reset,
  restore or re-prefill, -56 % to first content on agentic turns (Flash).
- **Key images by a pixel hash**, so an image no longer bypasses the cache, 3.5x
  (GGUF).
- **Avoid per-request deep copies and quadratic validation of large requests**
  under the engine lock.
- **Enforce tool calls structurally** by seeding the assistant turn with the
  call's opening tags, and take argument types from the schema.
- **Apply no repetition penalty to tool calls**, because the call format repeats
  tokens by construction.
- **Pick special tokens by token type, not by name shape.** Otherwise they are
  split by BPE and the model misbehaves.

- **Take VRAM back in small steps, with a pause that doubles.** Windows lowers a
  process's grant only after memory was taken, so free VRAM cannot be seen in advance.
  One block of expert slots every half second, left empty for the misses to
  fill, brings full speed back within half a minute of the other application leaving (Qwen4).
- **Replay instead of mirroring state for a lost device.** Keep the token ids and weak
  references to the prefix cache's states, load the model again, and feed what is
  missing. Costs nothing until it is needed (Qwen4).

## Rejected

Kernels and quantization:
- **NPU as a matmul offload.** It cannot consume int4, and the cores outrun it.
- **AVX-VNNI with one sub-block per scale multiply.** The saved scale step
  returns as a widen and multiply.
- **Register blocking of the GEMM accumulators**, -41 %, because the unpack hoist
  already uses the registers.
- **Tree reduction in the GEMM.** Within noise, and it loses precision.
- **Activation sparsity.** Few matrices tolerate it, and scattered reads are slower
  than sequential ones until sparsity is very high.
- **Entropy coding or lossless repacking of weights.** Quantized weights are
  already within 3-15 % of their entropy.
- **More registers, retiled iGPU attention, more slot kinds.** They spill or show
  no gain.

Device placement:
- **LRU weight cache for dense decode.** A dense model scans its weights
  cyclically, so the cache always evicts what comes next.
- **Large pages for shared expert buffers.** A real gain on the expert pass, but
  the NPU's allocations cannot use them, and a separate copy costs too much RAM.
- **The iGPU as the main compute device of a dense model.** It shares DRAM with
  the cores and is several times slower than a discrete GPU.
- **iGPU share of attention next to the cores.** It competes with them (Image).
- **Norms inside NPU convolution graphs**, 3-4x slower than on the cores.
- **Weight-side dequantization on SHAVE.** Far slower than DPU dequantization.
- **SwiGLU as a SHAVE kernel.** Stock elementwise chains already stay in CMX.

Discrete GPU kernels:
- **Positions before rows in a matrix product's grid**, so that neighbours share weights. -3 % (27B).
- **More columns a subgroup in the delta recurrence.** It waits for its chain of positions, not for arithmetic (27B).

Scheduling:
- **Longer spins, `UMWAIT`, or shorter spin windows.** `UMWAIT` lost 1.5-2.4 %,
  and windows short enough to save CPU pay the wake-up on most dispatches.
- **Host attention on a side pool beside the experts.** Oversubscription cost up
  to 45 %.
- **Preparing the next sub-chunk's attention early.** It delays the NPU's next
  job, 4-6 % slower.
- **Rebalancing or adding NPU attention jobs at depth.** Gathering the extra blocks
  on the host costs what the iGPU saves.
- **Queuing the next wave after experts are sent.** The GPU becomes the wait.
- **Compiler option sweeps.** Noise.
- **Recurrence reformulations** (unrolled loops, transpose-free inverse, other
  chunk sizes). Slower or less accurate.
- **Merging the small steps of a decode call.** Behind compute-to-compute
  barriers a step costs a fraction of a microsecond, so fewer steps alone save
  nothing. Folding an injection into the norm after it made a decoded token
  1.5 % slower, and still 0.5 % with the norm's weights loaded first: the
  injection then lies on the critical path of the norm's few workgroups.
  Spreading it over more workgroups does not help, since each needs the whole
  stream's sum before it can normalize (Qwen4).
- **Loading the next products' weights into L2 during the steps that read
  none** (norms, transforms, recurrence, attention of a decoded token), with a
  load-only kernel beside them. The product after such a step ran faster, but
  the step itself grew by as much: no budget per step gained anything, and
  one megabyte per microsecond of step cost 6 %. Beside the mix, which reads
  weights itself, it cost most (Qwen4).
- **Normalizing inside the product that reads the norm.** The f16 product of a
  hyper-connection can normalize its stream itself, in the norm's order of
  sums, to the same bits, which drops the norm's step. The product grew by
  about the step it saved, and the norm's other output (the injection
  logits) cost as much again in any step it was moved to (Qwen4).
- **Dispatching a decode product in the step before it, to load its weights
  while that step runs.** The product's workgroups load their weights into
  registers, then wait on a counter that the step's workgroups raise with
  release / acquire ordering at queue-family scope; the step's workgroups are
  dispatched first, so the wait cannot starve them. Tried on the delta layers'
  input projections: same bits, no hang, but a decoded token grew by 5 %, with one polling invocation per workgroup still by
  4 %. Without any wait (wrong output, timing only) the two dispatches in one
  step were no faster than in two: the overlap itself gains nothing, and the
  kernels with the counter and the weights held in registers cost about 2 % by
  themselves (Qwen4).
- **One dispatch for a step's products, or its dispatches sorted smallest
  first.** Up to four matrices on one activation in one dispatch, picked by
  workgroup range, gave the same bits and no change; so did the order. An
  extra empty dispatch costs a step a fraction of a microsecond in front of
  the others and about three times that behind them, but merging those of a
  step saves nothing (Qwen4).

- **F16 partial sums for a MoE's float products.** 0.2 to 0.5 % of a prefill piece for other output bits (Qwen4, Flash).
- **An expert's rest of rows as one tile instead of two.** The larger tile with its padding took as long as the two it replaced,
  at every piece size (Qwen4).

Speculation:
- **Tree drafting and sibling verification.** At most 1-3 %, about the cost of the
  extra position.
- **Drafters with fewer routed experts.** Acceptance falls more than step time.
- **Block verification of long copy runs.** Such runs are too rare in agentic output.
- **Retuning cost vectors from a single run.** Tune only with interleaved rounds in
  every mode.
- **EAGLE-3, T-MAC, FastMTP.** No drafter for this target, no gain at 4 bits on
  AVX2, or training required.

Accuracy shortcuts:
- **Static int8 activations in decode graphs.** Wrong tokens.
- **Skipping far blocks by softmax mass.** Attention is too diffuse at block
  granularity.
- **Int4 transformer weights.** No faster on the NPU, with 3-4x the error (Image).
- **Rounding learned by gradient** (Gumbel-softmax over neighbouring codes). At int4 no better than a local
  search on held-out tokens, at eight times the time on the cores (MoE).
- **Simulated annealing of the codes.** Nothing at a low temperature, overfitting at a higher one (MoE).
- **Three times the calibration text.** Within the noise on code and chat, a few percent on multilingual text, for three
  times the build time (MoE).
- **Int3 experts.** Twice the KL of int4 or more on every kind of text (MoE).
- **Int4 MLP weights in a dense text encoder.** Only short prompts (64-row
  jobs, bound by reading the weights) got faster, -17 %; long ones not at
  all, and the int8-only iGPU share is lost. The denoiser's velocity error
  doubled and the free-running image lost about 5 dB (H3). Dense matrices
  stay int8 as in a MoE whose experts alone are int4 (Flash).
- **Block cache across diffusion steps.** Visible changes on some prompts (Image).
- **Block-sparse attention for many references.** About 1.4x at best (Image).
- **Fewer denoising steps by extrapolating the velocity.** Two steps with a two-step method in place of the last three left
  whole images closer to the original than float rounding does by LPIPS, -12 % time, but letters of about ten pixels frayed and
  some became others. An image metric does not see that: judge schedules on small print (Image).
- **Int8 values in an attention that keeps its sums in registers.** The products took half the time, the conversion of
  their integer sums to floats more than that: 12 % slower than f16 values (Image).
- **Prefetching a product's weights across the barrier.** 5 % slower at the power limit: the loads were not what it waited
  for (Image).
- **A decoder's convolutions in fewer submissions**, once its buffers and weights are reused: 0 to 1 % (Image).
- **Resampled step schedules.** They redraw the image and look harsh (Image).
- **Int8 attention for a model with massive activations.** It doubled one
  step's velocity error, for 5 % of a job whose attention hides behind the
  NPU (Image, H3).
- **Per-row activations everywhere.** Per-row inputs of the out and gate /
  up projections raised the velocity error 1.8x over calibrated ranges,
  and per-row QKV gained nothing (Image, H3).
