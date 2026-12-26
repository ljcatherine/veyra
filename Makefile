# Veyra on a computer: Linux, and Windows programs made on Linux.
#
#   make             build/linux/veyra and veyrad, with the Vulkan backend
#   make cpu         build/cpu/veyra, the reference that runs on the processor alone
#   make windows     build/windows/veyra.exe and veyrad.exe (WINDOWS_CC, by default llvm-mingw)
#   make test        all tests that need no model and no graphics card
#   make install     into PREFIX (/usr/local); DESTDIR for packages
#   make dist        build/veyra-VERSION-PLATFORM.tar.gz (or .zip) for this version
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
ENGINE := q36 q36_ssd q36_image q36_distributed q36_prompt_prefix vy_port vy_table vy_experts vy_experts_pack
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
CFLAGS_ALL += -Iengine/windows/include
ENGINE += vy_windows
LIBS := -static -lws2_32 -lwinpthread
endif

OBJECTS := $(ENGINE:%=$(B)/%.o) $(PROGRAMS:%=$(B)/%.o) $(CLI:%=$(B)/cli_%.o)
WARN := -Wall -Wextra

.PHONY: all cpu windows kernels test install dist clean ps5-lab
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
$(B)/vy_port.o $(B)/vy_table.o $(B)/vy_experts.o $(B)/vy_experts_pack.o: CFLAGS_ALL := $(filter-out -std=c99 -DVY_ENGINE,$(CFLAGS_ALL)) -std=gnu11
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
T := build/test
TEST_FLAGS = $(OPT) -std=gnu11 -march=$(ARCH) -D_GNU_SOURCE -Wall -Wextra -Wno-unused-function -I$(S)
test: cpu
	mkdir -p $(T)
	$(CC) $(TEST_FLAGS) engine/tests/test_mtp.c -o $(T)/mtp -lm && $(T)/mtp
	$(CC) $(TEST_FLAGS) engine/tests/test_prompt_prefix.c $(S)/q36_prompt_prefix.c -o $(T)/prompt_prefix -lm && $(T)/prompt_prefix
	$(CC) $(filter-out -march=%,$(TEST_FLAGS)) -march=$(ARCH) -DQ36_NO_GPU -DVY_ENGINE -include $(S)/vy_port.h -DQ36_SERVER_TEST $(S)/q36_server.c \
		$(filter-out build/cpu/q36_server.o build/cpu/q36_cli.o build/cpu/q36_bench.o build/cpu/vy_engine.o build/cpu/linenoise.o build/cpu/cli_%.o,$(wildcard build/cpu/*.o)) \
		-o $(T)/server -lm -pthread && $(T)/server
	python3 -m unittest discover -s tests -p "test_*.py"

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
	cd build && $(if $(EXE),python3 -m zipfile -c veyra-$(VERSION)-$(PLATFORM).zip veyra-$(VERSION)-$(PLATFORM)/,tar czf veyra-$(VERSION)-$(PLATFORM).tar.gz veyra-$(VERSION)-$(PLATFORM))

ps5-lab:
	bash ps5/lab/build-engine.sh title

clean:
	rm -rf build/linux build/cpu build/windows build/test
