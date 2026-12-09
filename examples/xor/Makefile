CC ?= cc
CFLAGS = -Wall -Wextra -Werror -O3 -pthread -I../..
SRCS = $(wildcard ../../src/*.c)

xor: main.c $(SRCS) ../../brain.h ../../src/brain_internal.h
	$(CC) $(CFLAGS) main.c $(SRCS) -lm -o $@

run: xor
	./xor

clean:
	rm -f xor xor.brain

.PHONY: run clean
