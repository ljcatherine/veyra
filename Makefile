# Veyra on a computer: Linux, and Windows programs made on Linux.
#
#   make             build/linux/veyra and veyrad, with the Vulkan backend
#   make cpu         build/cpu/veyra, the reference that runs on the processor alone
#   make windows     build/windows/veyra.exe and veyrad.exe (WINDOWS_CC, by default llvm-mingw)
#   make test        all tests that need no model and no graphics card
#   make windows-tests  build/windows/tests/*.exe, to be run on Windows together with tests/test_cli.py
#   make layouts     whether every published layout of Qwen4 opens, on a driver that computes nothing (Linux)
#   make install     into PREFIX (/usr/local); DESTDIR for packages
#   make dist        build/veyra-VERSION-PLATFORM.tar.gz (or .zip) for this version
#   make ps5-dist    build/veyra-VERSION-ps5.zip with both titles, after ps5/app/build.sh
#   make sums        build/SHA256SUMS of the three downloads
#   make ps5-lab     the engine as a headless PS5 title (see ps5/README.md)
#
# Needs a C compiler, GNU make, the Vulkan headers and glslc (from shaderc). ARCH=x86-64-v3 builds for other computers than this one.
# SPDX-License-Identifier: GPL-3.0-or-later
CC ?= cc
GLSLC ?= glslc
WINDOWS_CC ?= x86_64-w64-mingw32-clang
ARCH ?= native
PREFIX ?= /usr/local
OPT ?= -O3
VERSION := $(shell sed -n 's/^.define VEYRA_VERSION "\(.*\)"/\1/p' engine/src/veyra_version.h)

PLATFORM ?= linux
B := build/$(PLATFORM)
EXE :=
S := engine/src
ENGINE := q36 q36_ssd q36_image q36_distributed q36_prompt_prefix vy_port vy_table vy_experts vy_files vy_pack vy_texts
PROGRAMS := q36_cli q36_server q36_bench vy_engine rax linenoise
CLI := main client system

# Without -ffast-math and with C99: GCC joins multiplications and additions otherwise, which changes the logits.
CFLAGS_ALL = $(OPT) -std=c99 -fno-finite-math-only -D_GNU_SOURCE -DVY_ENGINE -include $(S)/vy_port.h -I$(S) $(CFLAGS)
MACHINE := -march=$(ARCH)
LIBS := -lm -pthread -ldl

ifeq ($(PLATFORM),cpu)
CFLAGS_ALL += -DQ36_NO_GPU
else
ENGINE += q36_vulkan vy_vk
VULKAN := -include $(S)/vy_vk.h
endif
ifeq ($(PLATFORM),windows)
CC := $(WINDOWS_CC)
EXE := .exe
MACHINE := -march=$(if $(filter native,$(ARCH)),x86-64-v3,$(ARCH))
CFLAGS_ALL := -D_FILE_OFFSET_BITS=64 -D_WIN32_WINNT=0x0A00 -include engine/windows/vy_windows.h -Iengine/windows -Iengine/windows/include $(CFLAGS_ALL)
PROGRAMS := $(filter-out linenoise,$(PROGRAMS))
ENGINE += vy_windows
LIBS := -static -lws2_32 -lwinpthread -ladvapi32 -Wl,--stack,8388608
endif

OBJECTS := $(ENGINE:%=$(B)/%.o) $(PROGRAMS:%=$(B)/%.o) $(CLI:%=$(B)/cli_%.o)
WARN := -Wall -Wextra

.PHONY: all cpu windows kernels test windows-tests layouts install dist ps5-dist sums clean ps5-lab
all: $(B)/veyra$(EXE) $(B)/veyrad$(EXE) $(if $(VULKAN),$(B)/vulkan/.made)

cpu windows:
	$(MAKE) PLATFORM=$@ all

$(B)/veyra$(EXE): $(OBJECTS)
	$(CC) $(MACHINE) -o $@ $^ $(LIBS)
$(B)/veyrad$(EXE): $(B)/veyra$(EXE)
	cp $< $@

# The engine's programs become commands of one.
$(B)/q36_cli.o: RENAME := -Dmain=veyra_run_main
$(B)/q36_server.o: RENAME := -Dmain=veyra_serve_main
$(B)/q36_bench.o: RENAME := -Dmain=veyra_bench_main
$(B)/vy_engine.o: RENAME := -Dvy_q36_bench_main=veyra_bench_main

$(B)/%.o: $(S)/%.c Makefile | $(B)
	$(CC) $(CFLAGS_ALL) $(VULKAN) $(MACHINE) $(WARN) $(RENAME) -MMD -c $< -o $@
$(B)/vy_windows.o: engine/windows/vy_windows.c Makefile | $(B)
	$(CC) $(CFLAGS_ALL) $(MACHINE) $(WARN) -MMD -c $< -o $@
$(B)/vy_windows.o $(B)/vy_port.o $(B)/vy_table.o $(B)/vy_experts.o $(B)/vy_files.o $(B)/vy_pack.o $(B)/vy_texts.o: CFLAGS_ALL := $(filter-out -std=c99 -DVY_ENGINE,$(CFLAGS_ALL)) -std=gnu11
$(B)/cli_%.o: cli/%.c cli/cli.h Makefile | $(B)
	$(CC) $(filter-out -std=c99 -DVY_ENGINE,$(CFLAGS_ALL)) -std=gnu11 $(MACHINE) $(WARN) -MMD -c $< -o $@
$(B):
	mkdir -p $@
-include $(wildcard $(B)/*.d)

# The kernels are the same for every platform.
kernels:
	$(MAKE) -C engine -f shaders.mk GLSLC=$(GLSLC) kernels
$(B)/vulkan/.made: kernels | $(B)
	mkdir -p $(B)/vulkan && cp -u engine/vulkan/*.spv $(B)/vulkan/ && touch $@

# ---------------------------------------------------------------- tests
# None of these needs a model or a graphics card. engine/tests/README.md lists those that do.
T := build/test
TEST_FLAGS = $(OPT) $(CFLAGS) $(MACHINE) -D_GNU_SOURCE -DQ36_NO_GPU -include $(S)/vy_port.h -I$(S) -Wall -Wextra -Wno-unused-function
C := build/cpu
CPU := $(C)/q36_ssd.o $(C)/q36_image.o $(C)/q36_distributed.o $(C)/q36_prompt_prefix.o $(C)/vy_port.o $(C)/vy_table.o $(C)/vy_experts.o $(C)/vy_files.o $(C)/vy_pack.o $(C)/vy_texts.o
SOURCES := $(wildcard $(S)/*.c $(S)/*.h $(S)/*.inc)

# Tests that take a source of the engine into themselves get the objects of the others.
$(T)/prompt_prefix: USES := $(C)/q36_prompt_prefix.o
$(T)/sampling: USES := $(S)/q36.c $(CPU)
$(T)/sampling: DEFINES := -DQ36_TEST_HOOKS
$(T)/ssd_prefetch: USES := $(C)/q36.o $(filter-out %/q36_ssd.o,$(CPU))
$(T)/distributed: USES :=
$(T)/qwen4: USES := $(CPU)
$(T)/unit: USES := $(C)/q36.o $(C)/rax.o $(CPU)
$(T)/port: USES := $(C)/vy_port.o
$(T)/table: USES := $(C)/vy_table.o $(C)/vy_port.o
$(T)/experts: USES := $(C)/vy_experts.o $(C)/vy_port.o
$(T)/pack: USES := $(C)/q36.o $(filter-out %/vy_pack.o,$(CPU))
$(T)/texts: USES := $(C)/vy_files.o $(C)/vy_port.o

$(T)/port $(T)/table $(T)/experts $(T)/pack $(T)/texts: $(T)/%: engine/tests/test_%.c $(SOURCES) | cpu
	mkdir -p $(T) && $(CC) $(TEST_FLAGS) -std=gnu11 $< $(USES) -o $@ -lm -pthread
$(T)/unit: engine/tests/q36_test.c $(SOURCES) | cpu
	mkdir -p $(T) && $(CC) $(TEST_FLAGS) -std=c99 -DVY_ENGINE $< $(USES) -o $@ -lm -pthread
$(T)/%: engine/tests/test_%.c $(SOURCES) | cpu
	mkdir -p $(T) && $(CC) $(TEST_FLAGS) -std=c99 -DVY_ENGINE $(DEFINES) $< $(USES) -o $@ -lm -pthread

test: $(T)/prompt_prefix $(T)/sampling $(T)/ssd_prefetch $(T)/distributed $(T)/qwen4 $(T)/unit $(T)/port $(T)/table $(T)/experts $(T)/pack $(T)/texts
	$(T)/prompt_prefix
	$(T)/sampling
	$(T)/ssd_prefetch
	$(T)/distributed
	$(T)/qwen4
	$(T)/pack
	$(T)/texts
	cd engine && ../$(T)/unit --mtp-lookup --quant-primitives --muse-image --routed-q4-quants --ssd-cache-shrink --qwen-tool-call-format --vector-fixtures --server
	python3 -m unittest discover -s tests -p "test_*.py"

# What differs most between the systems is files, threads and memory.
windows-tests:
	$(MAKE) PLATFORM=windows $(patsubst %,build/windows/tests/%.exe,port table experts pack texts)
build/windows/tests/%.exe: engine/tests/test_%.c $(OBJECTS)
	mkdir -p $(@D) && $(CC) $(filter-out -std=c99 -DVY_ENGINE,$(CFLAGS_ALL)) -std=gnu11 $(MACHINE) $(WARN) -Wno-unused-function $< \
		$(filter-out $(if $(filter pack texts,$*),%/vy_$*.o),$(ENGINE:%=$(B)/%.o)) -o $@ $(LIBS)

# The engine with a Vulkan driver that computes nothing: engine/tests/layouts/layouts.py.
L := build/layouts
WRAPPED := fopen pread pread64 preadv2 vy_free_memory vy_pager_ask vy_pager_behind
layouts: $(L)/engine $(L)/model $(L)/root/vulkan/vy_kernels.txt
	python3 engine/tests/layouts/layouts.py $(L) $(if $(ALL),--all) $(if $(WRITE),--write)
$(L)/engine: all engine/tests/layouts/fake_vk.c
	mkdir -p $(L) && $(CC) $(OPT) $(CFLAGS) -std=gnu11 -D_GNU_SOURCE -I$(S) $(WARN) -c engine/tests/layouts/fake_vk.c -o $(L)/fake_vk.o
	$(CC) $(OPT) $(CFLAGS) -std=gnu11 -D_GNU_SOURCE -D__PROSPERO__ -I$(S) -c $(S)/vy_vk.c -o $(L)/vy_vk.o
	$(CC) -no-pie -rdynamic $(filter-out %/vy_vk.o,$(OBJECTS)) $(L)/fake_vk.o $(L)/vy_vk.o $(WRAPPED:%=-Wl,--wrap=%) -o $@ $(LIBS)
$(L)/model: engine/tests/layouts/fake_model.c $(SOURCES) | cpu
	mkdir -p $(L) && $(CC) $(TEST_FLAGS) -std=gnu11 $< $(C)/q36.o $(CPU) -o $@ -lm -pthread
$(L)/root/vulkan/vy_kernels.txt: all $(S)/vy_kernels.txt
	mkdir -p $(L)/root/vulkan && cp -u $(B)/vulkan/*.spv $(S)/vy_kernels.txt $(L)/root/vulkan/

# ---------------------------------------------------------------- packages
install: all
	install -d "$(DESTDIR)$(PREFIX)/bin" "$(DESTDIR)$(PREFIX)/share/veyra/vulkan" "$(DESTDIR)$(PREFIX)/share/doc/veyra"
	install -m 755 $(B)/veyra "$(DESTDIR)$(PREFIX)/bin/veyra"
	ln -sf veyra "$(DESTDIR)$(PREFIX)/bin/veyrad"
	$(if $(VULKAN),install -m 644 $(B)/vulkan/*.spv "$(DESTDIR)$(PREFIX)/share/veyra/vulkan/")
	install -m 644 LICENSE THIRD_PARTY.md docs/veyra.conf.example "$(DESTDIR)$(PREFIX)/share/doc/veyra/"

dist: all
	rm -rf build/veyra-$(VERSION)-$(PLATFORM) && mkdir -p build/veyra-$(VERSION)-$(PLATFORM)
	cp -r $(B)/veyra$(EXE) $(B)/veyrad$(EXE) $(B)/vulkan LICENSE THIRD_PARTY.md README.md docs/veyra.conf.example build/veyra-$(VERSION)-$(PLATFORM)/
	rm -f build/veyra-$(VERSION)-$(PLATFORM)/vulkan/.made
	mkdir build/veyra-$(VERSION)-$(PLATFORM)/licenses && cp engine/LICENSE.quarkstar build/veyra-$(VERSION)-$(PLATFORM)/licenses/quarkstar.txt
	cp engine/src/third_party/iris/LICENSE build/veyra-$(VERSION)-$(PLATFORM)/licenses/iris.txt
	for f in rax linenoise; do sed '/\*\//q' $(S)/$$f.c > build/veyra-$(VERSION)-$(PLATFORM)/licenses/$$f.txt; done
	cd build && $(if $(EXE),python3 -m zipfile -c veyra-$(VERSION)-$(PLATFORM).zip veyra-$(VERSION)-$(PLATFORM)/,tar czf veyra-$(VERSION)-$(PLATFORM).tar.gz veyra-$(VERSION)-$(PLATFORM))

# The titles that ps5/app/build.sh has made, their launchers, and the tool that installs them.
P := veyra-$(VERSION)-ps5
TITLES := PPSA99748 PPSA99749
ps5-dist: $(TITLES:%=build/app-ps5/title/%/eboot.bin) $(TITLES:%=build/app-ps5/launch-%.elf)
	grep -aqF "$(VERSION)" build/app-ps5/title/PPSA99748/eboot.bin
	rm -rf build/$(P) build/$(P).zip && mkdir -p build/$(P)/title
	cp -r $(TITLES:%=build/app-ps5/title/%) build/$(P)/title/
	cp $(TITLES:%=build/app-ps5/launch-%.elf) ps5/tools/veyra_ps5.py ps5/README.md LICENSE THIRD_PARTY.md build/$(P)/
	cd build && python3 -m zipfile -c $(P).zip $(P)/

sums:
	cd build && sha256sum veyra-$(VERSION)-ps5.zip veyra-$(VERSION)-windows.zip veyra-$(VERSION)-linux.tar.gz > SHA256SUMS

ps5-lab:
	bash ps5/lab/build-engine.sh title

clean:
	rm -rf build/linux build/cpu build/windows build/test build/layouts
