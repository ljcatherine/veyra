#!/usr/bin/env python3
"""Opens every published layout of Qwen4 35B A3B on a driver that computes nothing, and compares the kernels that
each one asks for with engine/src/vy_kernels.txt. Needs neither a model nor a graphics card.

    make layouts            the layouts that need all the kernels between them, and invented ones: a few minutes
    make layouts ALL=1      every layout of layouts.txt
    make layouts WRITE=1    every layout, and writes the list anew

A layout is the type of every weight. fake_model makes a model folder with real headers and holes for the weights,
fake_vk.c is the driver. SPDX-License-Identifier: GPL-3.0-or-later"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LIST = os.path.join(ROOT, "engine", "src", "vy_kernels.txt")

# type: weights and bytes of a block
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
         16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
         29: (256, 56), 30: (1, 2), 42: (256, 72)}

LAYERS = {
    "all": range(41),
    "delta": [i for i in range(40) if i % 4 != 3],
    "attention": [*range(3, 40, 4), 40],
    "table": [1],
    "draft": [40],
    "once": [-1],
}
WEIGHTS = {
    "all": {"ffn_gate_inp": (2048, 256), "ffn_gate_inp_shexp": (2048,), "hc_attn_down_inject": (8192, 260), "hc_attn_norm": (8192,),
            "hc_ffn_down_inject": (8192, 260), "hc_ffn_norm": (8192,), "hc_attn_up": (256, 8192), "hc_ffn_up": (256, 8192),
            "ffn_gate_exps": (2048, 512, 256), "ffn_up_exps": (2048, 512, 256), "ffn_down_exps": (512, 2048, 256),
            "ffn_gate_shexp": (2048, 512), "ffn_up_shexp": (2048, 512), "ffn_down_shexp": (512, 2048)},
    "delta": {"attn_qkv_gate": (2048, 12288), "ssm_a": (32,), "ssm_beta_alpha": (2048, 64), "ssm_conv1d": (4, 8192),
              "ssm_dt.bias": (32,), "ssm_norm": (128,), "ssm_out": (4096, 2048)},
    "attention": {"attn_k": (2048, 512), "attn_k_norm": (256,), "attn_output": (4096, 2048), "attn_q": (2048, 8192), "attn_q_norm": (256,),
                  "attn_v": (2048, 512), "indexer.k_norm": (128,), "indexer.k_proj": (2048, 128), "indexer.q_norm": (128,),
                  "indexer.q_proj": (2048, 512)},
    "table": {"ple_conv1d": (4, 8192), "ple_key": (2048, 8192), "ple_norm_conv": (8192,), "ple_norm_key": (8192,),
              "ple_norm_query": (8192,), "ple_value": (2048, 2048)},
    "draft": {"nextn.eh_proj": (4096, 2048), "nextn.enorm": (2048,), "nextn.hc_head_down": (8192, 256), "nextn.hc_head_norm": (8192,),
              "nextn.hc_head_up": (256, 8192), "nextn.hnorm": (8192,)},
    "once": {"output": (2048, 248320), "output_hc_down": (8192, 256), "output_hc_norm": (8192,), "output_hc_up": (256, 8192),
             "token_embd": (2048, 248320)},
}
# Of layouts.txt, those that need all the kernels between them (make layouts ALL=1 says which).
ENOUGH = (71, 6, 89, 57, 19, 0, 58, 38, 40, 54, 82, 87)
PLACE = {weight: place for place, weights in WEIGHTS.items() for weight in weights}
EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


class Layout:
    def __init__(self, name, blocks, types):
        self.name, self.blocks, self.types = name, blocks, types  # types: weight -> one for each of its layers

    def tensors(self):
        for weight, place in PLACE.items():
            layers = [i for i in LAYERS[place] if i < self.blocks]
            types = self.types.get(weight, [0] * len(layers))
            assert len(types) == len(layers), f"{self.name}: {weight} has {len(types)} types for {len(layers)} layers"
            for layer, kind in zip(layers, types):
                full = weight if weight.endswith(".bias") or weight == "ssm_a" else weight + ".weight"
                yield full if layer < 0 else f"blk.{layer}.{full}", WEIGHTS[place][weight], kind


def published():
    out = []
    for line in open(os.path.join(HERE, "layouts.txt"), encoding="utf-8"):
        if line.startswith("layout "):
            _, files, blocks, name = line.split()
            out.append(Layout(f"{name} (x{files})", int(blocks), {}))
        elif line.startswith("  "):
            runs, *weights = line.split()
            types = []
            for run in runs.split(","):
                kind, _, times = run.partition("*")
                types += [int(kind)] * int(times or 1)
            out[-1].types.update(dict.fromkeys(weights, types))
    return out


def invented():
    """Layouts nobody has published: every type in turn over the layers of every weight, so that the list has what a file of
    tomorrow asks for."""
    experts = [t for t in BLOCK if t not in (0, 1, 2, 8, 20, 30)]  # Q4_0 and Q8_0 only in the draft layer, where they become Q6_K
    several = [w for w in PLACE if "norm" not in w and w not in ("ffn_gate_inp", "ffn_gate_inp_shexp", "ssm_a", "ssm_conv1d", "ssm_dt.bias")]
    dense = [t for t in BLOCK if t != 42]
    out = []
    for turn in range(len(dense)):
        types = {}
        for weight in several:
            kinds = experts if weight in EXPERTS else (1, 30) if weight == "ple_conv1d" else dense
            # gate and up are read as one, down moves against them
            step = turn if weight in EXPERTS[:2] else -turn if weight in EXPERTS else turn * 5
            types[weight] = [kinds[(i + step) % len(kinds)] for i in range(len(LAYERS[PLACE[weight]]))]
        out.append(Layout(f"invented {turn}", 41, types))
    return out


def text(s):
    return struct.pack("<Q", len(s.encode())) + s.encode()


def keys(blocks):
    """The keys of a real file, with words of our own."""
    u32, f32, flag, word, i32, i64 = 4, 6, 7, 8, 5, 11
    form = {u32: "<I", f32: "<f", flag: "<?", i32: "<i", i64: "<q"}
    layers = range(blocks)
    letters = [*range(33, 127), *range(161, 173), *range(174, 256)]
    words = [chr(c) for c in letters] + [chr(256 + i) for i in range(256 - len(letters))]
    words += [f"[w{i}]" for i in range(len(words), 248320)]
    for i, name in enumerate(("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
                              "<|video_pad|>", "<think>", "</think>", "<tool_call>", "</tool_call>")):
        words[248044 + i] = name
    kinds = [3 if i >= 248044 else 1 for i in range(len(words))]
    q = "qwen4exp."
    plain = {
        "general.architecture": (word, "qwen4exp"), q + "block_count": (u32, blocks), q + "context_length": (u32, 1 << 20),
        q + "embedding_length": (u32, 2048), q + "attention.head_count": (u32, 16), q + "attention.head_count_kv": (u32, 2),
        q + "rope.freq_base": (f32, 1e7), q + "attention.layer_norm_rms_epsilon": (f32, 1e-6), q + "expert_count": (u32, 256),
        q + "expert_used_count": (u32, 8), q + "attention.key_length": (u32, 256), q + "attention.value_length": (u32, 256),
        q + "expert_feed_forward_length": (u32, 512), q + "expert_shared_feed_forward_length": (u32, 512),
        q + "ssm.conv_kernel": (u32, 4), q + "ssm.state_size": (u32, 128), q + "ssm.group_count": (u32, 16),
        q + "ssm.time_step_rank": (u32, 32), q + "ssm.inner_size": (u32, 4096), q + "full_attention_interval": (u32, 4),
        q + "rope.dimension_count": (u32, 64), q + "hyper_connection.count": (u32, 4), q + "hyper_connection.low_rank": (u32, 256),
        q + "attention.indexer.head_count": (u32, 4), q + "attention.indexer.key_length": (u32, 128),
        q + "attention.indexer.top_k": (u32, 2048), q + "ple.ngram_size": (u32, 3), q + "ple.heads_per_ngram": (u32, 8),
        q + "ple.conv_kernel": (u32, 4), q + "ple.eos_token_id": (u32, 248044), q + "ple.image_token_id": (u32, 248049),
        q + "embedding_length_per_layer_input": (u32, 128), "tokenizer.ggml.model": (word, "gpt2"), "tokenizer.ggml.pre": (word, "qwen4"),
        "tokenizer.ggml.eos_token_id": (u32, 248046), "tokenizer.ggml.padding_token_id": (u32, 248044),
        "tokenizer.ggml.add_bos_token": (flag, False), "tokenizer.ggml.add_eos_token": (flag, False),
        "tokenizer.chat_template": (word, "Qwen4"),
    }
    if blocks == 41:
        plain[q + "nextn_predict_layers"] = (u32, 1)
    several = {
        q + "rope.dimension_sections": (i32, (11, 11, 10, 0)),
        q + "attention.recurrent_layers": (flag, [i % 4 != 3 and i < 40 for i in layers]),
        q + "attention.compress_ratios": (i32, [0 if i % 4 != 3 and i < 40 else 4 for i in layers]),
        q + "ple.layers": (i32, (1,)),
        q + "ple.layer_multipliers": (10, (23703573157769, 20109073645365, 8052911324071)),
        q + "ple.head_offsets": (10, (0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183,
                                      100001412, 110001659, 120001912, 130002173, 140002444, 150002747)),
        q + "ple.head_vocab_sizes": (10, (10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223,
                                          10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339)),
        "tokenizer.ggml.token_type": (i32, kinds),
        "tokenizer.ggml.tokens": (word, words),
        "tokenizer.ggml.merges": (word, ["w o", "r d"]),
    }
    form[10] = "<Q"
    out = [text(k) + struct.pack("<I", t) + (text(v) if t == word else struct.pack(form[t], v)) for k, (t, v) in plain.items()]
    for k, (t, values) in several.items():
        body = b"".join(map(text, values)) if t == word else struct.pack(f"<{len(values)}{form[t][1]}", *values)
        out.append(text(k) + struct.pack("<IIQ", 9, t, len(values)) + body)
    return len(out), b"".join(out)


KEYS = {blocks: keys(blocks) for blocks in (40, 41)}


def header(layout):
    """The header, and how long a file with all the weights would be."""
    number, body = KEYS[layout.blocks]
    out, at, count = [], 0, 0
    for name, shape, kind in layout.tensors():
        weights = 1
        for n in shape:
            weights *= n
        out.append(text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, at))
        block, size = BLOCK[kind]
        at = (at + weights // block * size + 31) // 32 * 32
        count += 1
    head = struct.pack("<IIQQ", 0x46554747, 3, count, number) + body + b"".join(out)
    head += bytes(-len(head) % 32)
    return head, len(head) + at


# A prompt is read in pieces of 1024 tokens; what is left, in a multiple of 8 and fewer than 16 more. So these prompts have
# every number of rows there is: the kernels depend on it. Together with the long prompts and the drafts that turn out
# wrong they find every kernel that 42 other kinds of runs found, for a published layout and an invented one.
PIECES = ",".join(["1-64", *map(str, range(72, 1025, 8))])


def runs(sizes, drafts):
    if not drafts:
        return (["-c", "1200", "-s", sizes, "-n", "3"], {}), (["-s", "40,2100,16500", "-n", "3"], {})
    return ((["-c", "1240", "-s", sizes, "-n", "7", "-mtp", "4"], {}),
            (["-s", "40,2100,16500", "-n", "24", "-r", "8", "-mtp", "8"], {"VEYRA_ORACLE": "1"}))


class Runner:
    def __init__(self, build, work, sizes=PIECES):
        self.build, self.work, self.sizes = os.path.abspath(build), work, sizes
        self.table, self.prompt = os.path.join(work, "table.gguf"), os.path.join(work, "prompt.txt")
        subprocess.run([self.tool("model"), "-table", self.table], check=True)
        with open(self.prompt, "w") as f:
            f.write(" ".join(f"word{i}" for i in range(12000)))

    def tool(self, name):
        return os.path.join(self.build, name)

    def engine(self, folder, options, more, log):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("VEYRA_", "Q36_", "MESA_"))}
        env.update(VEYRA_SHADER_ROOT=os.path.join(self.build, "root"), VEYRA_EXPERTS=folder, Q36_QWEN4_ENGRAM=self.table,
                   VEYRA_EXPERT_THREADS="1", FAKE_LOG=log)
        env.update(more)
        command = [self.tool("engine"), "job", "bench", "-m", os.path.join(folder, "model.gguf"), "-p", self.prompt, "-t", "2", "-c", "17500"]
        done = subprocess.run(command + options, capture_output=True, text=True, errors="replace", env=env, timeout=1800)
        if not os.path.exists(log):
            return done, set()
        with open(log) as f:
            return done, set(f.read().splitlines())

    def folder(self, layout, name):
        folder = os.path.join(self.work, name)
        head, size = header(layout)
        with open(folder + ".gguf", "wb") as f:
            f.write(head)
        made = subprocess.run([self.tool("model"), folder + ".gguf", str(size), folder], capture_output=True, text=True)
        os.remove(folder + ".gguf")
        return folder, made.stdout.strip() if made.returncode else ""

    def kernels(self, job):
        """The kernels a layout asks for, or why it does not run."""
        number, layout = job
        folder, why = self.folder(layout, str(number))
        found = set()
        for k, (options, more) in enumerate(() if why else runs(self.sizes, layout.blocks == 41)):
            done, some = self.engine(folder, options, more, f"{folder}-{k}.log")
            found |= some
            if done.returncode:
                why = f"ends with {done.returncode}: {(done.stderr + done.stdout)[-400:]}"
                break
        shutil.rmtree(folder, ignore_errors=True)
        return layout, found, why


def listed(name=LIST):
    with open(name, encoding="utf-8") as f:
        return {line.strip() for line in f if not line.startswith("#")}


def enough(asked):
    """Few layouts that ask for everything which all of them ask for."""
    left, out = set().union(*asked), []
    while left:
        out.append(max(range(len(asked)), key=lambda i: len(asked[i] & left)))
        left -= asked[out[-1]]
    return out


def check_notes(run, layout, complete):
    """A list that lacks a kernel: the engine notes it, and makes it with the others from the next start on."""
    folder, why = run.folder(layout, "notes")
    assert not why, why
    cache, root = os.path.join(run.work, "cache"), os.path.join(run.work, "root")
    os.makedirs(os.path.join(cache, "mesa_shader_cache_db"))
    os.makedirs(os.path.join(root, "vulkan"))
    for name in os.listdir(run.tool("root/vulkan")):
        if name.endswith(".spv"):
            os.symlink(run.tool("root/vulkan/" + name), os.path.join(root, "vulkan", name))
    more = {"MESA_SHADER_CACHE_DIR": cache, "VEYRA_SHADER_ROOT": root}
    where, notes = os.path.join(root, "vulkan", "vy_kernels.txt"), os.path.join(cache, "mesa_shader_cache_db", "veyra-more-kernels")
    options = ["-s", "40", "-n", "2"]

    def start(lines):
        with open(where, "w") as f:
            f.write("\n".join(lines) + "\n")
        done, _ = run.engine(folder, options, more, os.path.join(run.work, "notes.log"))
        assert not done.returncode, done.stderr[-400:]
        made = [line for line in done.stderr.splitlines() if "kernels made with" in line]
        return int(made[0].split()[1]) if made else 0, done.stderr.count("vy_kernels.txt lacks")

    all_of_them = sorted(complete)
    assert start(all_of_them) == (len(all_of_them), 0) and not os.path.exists(notes)
    needed = next(k for k in all_of_them if "quant_matvec_vy" in k and start([o for o in all_of_them if o != k])[1])
    fewer = [k for k in all_of_them if k != needed]
    assert open(notes).read().split() == needed.replace(" - ", " 0 ").split(), open(notes).read()
    assert start(fewer) == (len(all_of_them), 0)
    with open(notes, "a") as f:
        f.write("vulkan/of_another_build.spv 3 28 0 32\nnot a kernel\n")
    assert start(fewer)[1] == 0 and not os.path.exists(notes)
    shutil.rmtree(folder)
    print("notes: a kernel that the list lacks is made with the others from the next start on")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", help="the folder with engine, model and root/vulkan, made by make")
    parser.add_argument("--all", action="store_true", help="every published layout")
    parser.add_argument("--write", action="store_true", help="every published layout, and write the list")
    parser.add_argument("--sizes", default=PIECES, help="lengths of the prompts, such as 1-1024: all that PIECES leaves out finds nothing more")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    options = parser.parse_args()
    known = published()
    made_up = invented()
    few = [one for i, one in enumerate(known) if i in ENOUGH]
    todo = [*(known if options.all or options.write else few), *made_up]
    asked, sets, bad, begin = {}, [], 0, time.time()
    with tempfile.TemporaryDirectory(prefix="work-", dir=options.build) as work:
        run = Runner(options.build, work, options.sizes)
        with ThreadPoolExecutor(options.jobs) as pool:
            for layout, kernels, why in pool.map(run.kernels, enumerate(todo)):
                if why:
                    bad += 1
                    print(f"FAIL {layout.name}: {why}", flush=True)
                sets.append(kernels)
                for kernel in kernels:
                    asked.setdefault(kernel, layout.name)
        if options.write and not bad:
            with open(LIST, "w", encoding="utf-8", newline="\n") as f:
                f.write("# Every kernel that a layout of Qwen4 35B A3B asks for: path, bindings, push constants, constant 0, wave size.\n"
                        "# Made by engine/tests/layouts from the engine itself: make layouts WRITE=1\n")
                f.write("\n".join(sorted(asked)) + "\n")
        have = listed()
        for kernel in sorted(set(asked) - have):
            bad += 1
            print(f"FAIL the list lacks {kernel}, for {asked[kernel]}")
        if (options.all or options.write) and have - set(asked):
            print(f"nobody asks for {len(have - set(asked))} kernels of the list:", *sorted(have - set(asked)), sep="\n  ")
        if len(todo) > len(known):
            print("enough of the published ones:", enough(sets[:len(known)]))
        if not bad:
            check_notes(run, made_up[0], have)
    print(f"{len(todo)} layouts, {len(asked)} kernels, {len(have)} in the list, {time.time() - begin:.0f} s: {'FAIL' if bad else 'ok'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
