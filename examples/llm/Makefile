# examples/llm: minimal FP8 LLM inference engine on top of fp8simd
CC     ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter
ROOT   := ../..
LIB    := $(ROOT)/build/libfp8.a

all: fp8llm

$(LIB):
	$(MAKE) -C $(ROOT) build/libfp8.a

fp8llm: fp8llm.c $(ROOT)/src/fp8.h $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) -lm -pthread -o $@

clean:
	rm -f fp8llm
.PHONY: all clean $(LIB)
