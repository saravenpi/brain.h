CC ?= cc
CFLAGS = -Wall -Wextra -Werror -O3 -pthread -I../..
SRCS = $(wildcard ../../src/*.c)

sine: main.c $(SRCS) ../../brain.h ../../src/brain_internal.h
	$(CC) $(CFLAGS) main.c $(SRCS) -lm -o $@

run: sine
	./sine

clean:
	rm -f sine sine.log

.PHONY: run clean
