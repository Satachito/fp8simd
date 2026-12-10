CC      ?= gcc
CFLAGS  ?= -O2 -g -std=c11 -Wall -Wextra -Wno-unused-parameter
ARCH    := $(shell uname -m)
# Apple clang has no OpenMP by default: tests then run single-threaded
# (use TEST_STRIDE=N for a quicker sampled run, or `make OMP="-Xpreprocessor -fopenmp -lomp"`)
ifeq ($(shell uname -s),Darwin)
OMP     ?=
else
OMP     ?= -fopenmp
endif

ifeq ($(ARCH),x86_64)
LIBOBJ = build/fp8_scalar.o build/fp8_x86.o build/fp8_avx2.o build/fp8_avx512.o
DEFS   = -DFP8_HAVE_X86
else
LIBOBJ = build/fp8_scalar.o build/fp8_neon.o build/fp8_neon_bf16.o
DEFS   = -DFP8_HAVE_NEON
endif

all: build/test_fp8 build/bench_fp8

build:
	mkdir -p build
build/fp8_scalar.o: src/fp8_scalar.c src/fp8.h | build
	$(CC) $(CFLAGS) $(DEFS) -c $< -o $@
build/fp8_x86.o: src/fp8_x86.c src/fp8.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/fp8_avx2.o: src/fp8_avx2.c src/fp8.h | build
	$(CC) $(CFLAGS) -mavx2 -mfma -mf16c -c $< -o $@
build/fp8_avx512.o: src/fp8_avx512.c src/fp8.h | build
	$(CC) $(CFLAGS) -mavx512f -mavx512bw -mavx512vl -mavx512vbmi -mavx512bf16 -c $< -o $@
build/fp8_neon.o: src/fp8_neon.c src/fp8.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/fp8_neon_bf16.o: src/fp8_neon_bf16.c src/fp8_neon.c src/fp8.h | build
	$(CC) $(CFLAGS) -march=armv8.2-a+bf16+fp16fml -c $< -o $@
build/libfp8.a: $(LIBOBJ)
	ar rcs $@ $^
build/test_fp8: tests/test_fp8.c build/libfp8.a
	$(CC) $(CFLAGS) $(OMP) $< build/libfp8.a -lm -pthread -o $@
build/bench_fp8: tests/bench_fp8.c build/libfp8.a
	$(CC) $(CFLAGS) $< build/libfp8.a -lm -pthread -o $@
test: build/test_fp8
	./build/test_fp8
bench: build/bench_fp8
	./build/bench_fp8
clean:
	rm -rf build
# リリースタグ: VERSION の値で HEAD に v<VERSION> を付けて push（既にあれば何もしない）
VERSION_STR := $(shell cat VERSION)
tag:
	@if git rev-parse -q --verify "refs/tags/v$(VERSION_STR)" >/dev/null; then \
	  echo "tag v$(VERSION_STR) already exists (skip)"; \
	else \
	  git tag "v$(VERSION_STR)" && git push origin "v$(VERSION_STR)"; \
	fi
.PHONY: all test bench clean tag
