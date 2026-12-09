CC ?= cc
CFLAGS ?= -O3 -g
LDLIBS ?= -lm -pthread
ROOT = ../..
WARNINGS = -std=c11 -Wall -Wextra -Wpedantic -Wshadow -Werror

sine: main.c $(ROOT)/brain.h
	$(CC) $(WARNINGS) -D_DEFAULT_SOURCE -I$(ROOT) $(CPPFLAGS) $(CFLAGS) main.c $(LDLIBS) -o $@

run: sine
	./sine

clean:
	rm -rf sine sine.brain sine.log sine.dSYM

.PHONY: run clean
