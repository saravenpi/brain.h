CC ?= cc
CFLAGS ?= -O3 -g
LDLIBS ?= -lm -pthread
ROOT = ../..
WARNINGS = -std=c11 -Wall -Wextra -Wpedantic -Wshadow -Werror

xor: main.c $(ROOT)/brain.h
	$(CC) $(WARNINGS) -I$(ROOT) $(CPPFLAGS) $(CFLAGS) main.c $(LDLIBS) -o $@

run: xor
	./xor

clean:
	rm -rf xor xor.brain xor.log xor.dSYM

.PHONY: run clean
