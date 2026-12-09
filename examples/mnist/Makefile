CC ?= cc
CFLAGS ?= -O3 -g
LDLIBS ?= -lm -pthread
ROOT = ../..
WARNINGS = -std=c11 -Wall -Wextra -Wpedantic -Wshadow -Werror
MIRROR = https://ossci-datasets.s3.amazonaws.com/mnist
FILES = train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte
DATA = $(addprefix data/,$(FILES))

mnist: main.c $(ROOT)/brain.h
	$(CC) $(WARNINGS) -D_DEFAULT_SOURCE -I$(ROOT) $(CPPFLAGS) $(CFLAGS) main.c $(LDLIBS) -o $@

data: $(DATA)

data/%:
	@mkdir -p data
	curl -fsSL $(MIRROR)/$*.gz -o $@.gz
	gunzip -f $@.gz

run: mnist data
	./mnist

clean:
	rm -rf mnist mnist.brain mnist.log mnist.dSYM

distclean: clean
	rm -rf data

.PHONY: data run clean distclean
