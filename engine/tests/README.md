# Engine tests

`make test` runs everything here that needs no model and no graphics card. `make layouts` does the same for the graphics side:
`layouts/` builds small models with the types of every published Qwen4 file, runs them on a Vulkan driver of its own that
computes nothing, and compares the GPU programs they ask for with `layouts/layouts.txt` and `../src/vy_kernels.txt`.

## With a model

Compare two builds, or the graphics card with the processor. Each folder gets the last logits of the prompt and the
tokens written:

```bash
mkdir -p /tmp/cpu /tmp/gpu
build/cpu/veyra   job bench -m MODEL.gguf -p engine/tests/long_context_story_prompt.txt -s 32,512 -n 32 -logits /tmp/cpu
build/linux/veyra job bench -m MODEL.gguf -p engine/tests/long_context_story_prompt.txt -s 32,512 -n 32 -logits /tmp/gpu
python3 engine/tests/compare.py /tmp/cpu /tmp/gpu
```

`compare.py` looks at what a user would notice: the best token, the overlap of the best ones, and the KL divergence.
GCC's joined multiply-adds alone moved logits by 0.2 on average, so do not expect equal bits between compilers. Between
two builds with the same compiler and arithmetic, do.

`-nll` feeds the text's own tokens and gives the mean loss: use it when a change alters arithmetic.

On the PS5, the lab runs the same job: `python ps5/lab/lab.py HOST run bench …`.

## Against llama.cpp

`test-vectors/` has reference logits for Qwen3.6-35B-A3B and says how they were made. `ps5/reference/` runs llama.cpp in
the lab with the same prompts. On the processor, Quarkstar's authors matched llama.cpp 351025ec exactly at nine positions
for Qwen3.8-27B GSQ-RCO-IQ3_XXS and Qwen3.6-35B; that was before our changes, and we have not repeated it.

`qwen4_kernels.c` compares single Vulkan kernels with the processor and needs a graphics card. It is not part of `make`.

`muse_cache.c` checks Muse's cache without a model: memory that grows, equal bits from every `VEYRA_MUSE_CACHE`, the drafter
that gives way to a long text, and texts saved on the drive. It needs a Vulkan driver with sparse binding, for example Mesa's
lavapipe on a computer without a graphics card, and takes half a minute there. It is not part of `make` either:

```bash
make && cc -O2 -std=c99 -march=native -fno-finite-math-only -D_GNU_SOURCE -DVY_ENGINE -include engine/src/vy_port.h \
  -include engine/src/vy_vk.h -Iengine/src engine/tests/muse_cache.c build/linux/{q36_vulkan,vy_vk,q36_ssd,q36_image}.o \
  build/linux/{q36_distributed,q36_prompt_prefix,vy_port,vy_table,vy_experts,vy_files,vy_pack,vy_texts}.o -o build/muse_cache -lm -pthread -ldl
cd build/linux && ../muse_cache
```
