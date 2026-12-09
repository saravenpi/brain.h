CC ?= cc
CFLAGS ?= -O3 -g
LDLIBS ?= -lm -pthread
PREFIX ?= /usr/local
DESTDIR ?=
BUILD ?= build
SAN ?=
VERSION = 0.2.0

WARNINGS = -std=c11 -Wall -Wextra -Wpedantic -Wshadow -Werror
INCLUDES = -I.
SANITIZE_FLAGS = -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
THREAD_FLAGS = -fsanitize=thread

TEST_SRCS = $(wildcard tests/*.c)
TEST_BINS = $(patsubst tests/%.c,$(BUILD)/tests/%,$(TEST_SRCS))
BENCH_BIN = $(BUILD)/bench/bench
DEPS = $(TEST_BINS:=.d) $(BENCH_BIN).d

COMPILE = $(CC) $(WARNINGS) $(INCLUDES) $(CPPFLAGS) $(CFLAGS) $(SAN)

all: $(TEST_BINS) $(BENCH_BIN) examples

$(BUILD)/tests/%: tests/%.c tests/check.h brain.h
	@mkdir -p $(@D)
	$(COMPILE) -MMD -MP -MF $@.d $< $(LDLIBS) -o $@

$(BENCH_BIN): bench/bench.c brain.h
	@mkdir -p $(@D)
	$(COMPILE) -D_POSIX_C_SOURCE=200809L -march=native -MMD -MP -MF $@.d $< $(LDLIBS) -o $@

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do $$t || exit 1; done

check: test

sanitize:
	$(MAKE) BUILD=build/sanitize SAN="$(SANITIZE_FLAGS)" test

tsan:
	$(MAKE) BUILD=build/tsan SAN="$(THREAD_FLAGS)" test

valgrind:
	@command -v valgrind >/dev/null 2>&1 || { echo "valgrind not found in PATH" >&2; exit 1; }
	$(MAKE) $(TEST_BINS)
	@for t in $(TEST_BINS); do valgrind --error-exitcode=1 --leak-check=full --quiet $$t || exit 1; done

bench: $(BENCH_BIN)
	$(BENCH_BIN)

examples:
	$(MAKE) -C examples/xor
	$(MAKE) -C examples/sine
	$(MAKE) -C examples/mnist

examples-run: examples
	$(MAKE) -s -C examples/xor run
	$(MAKE) -s -C examples/sine run

install: brain.h
	install -d $(DESTDIR)$(PREFIX)/include $(DESTDIR)$(PREFIX)/lib/pkgconfig
	install -m 644 brain.h $(DESTDIR)$(PREFIX)/include/brain.h
	printf 'prefix=%s\nincludedir=$${prefix}/include\n\nName: brain\nDescription: Header-only C11 neural network library\nVersion: $(VERSION)\nCflags: -I$${includedir}\nLibs: -lm -pthread\n' '$(PREFIX)' > $(DESTDIR)$(PREFIX)/lib/pkgconfig/brain.pc

uninstall:
	rm -f $(DESTDIR)$(PREFIX)/include/brain.h $(DESTDIR)$(PREFIX)/lib/pkgconfig/brain.pc

clean:
	rm -rf $(BUILD)
	find . -name '*.dSYM' -type d -prune -exec rm -rf {} +
	$(MAKE) -C examples/xor clean
	$(MAKE) -C examples/sine clean
	$(MAKE) -C examples/mnist clean

help:
	@echo "make test        build and run every suite in tests/ (build/tests/)"
	@echo "make check       same as make test"
	@echo "make all         build the tests, the benchmark and the examples, run nothing"
	@echo "make sanitize    run the suites under AddressSanitizer and UBSan (build/sanitize/)"
	@echo "make tsan        run the suites under ThreadSanitizer (build/tsan/)"
	@echo "make valgrind    run the suites under valgrind (needs valgrind in PATH)"
	@echo "make bench       build and run the benchmark (-march=native)"
	@echo "make examples    build examples/xor, examples/sine and examples/mnist"
	@echo "make examples-run  build and run both examples, quietly"
	@echo "make install     copy brain.h and brain.pc under PREFIX (DESTDIR stages it)"
	@echo "make uninstall   remove the installed files"
	@echo "make clean       remove build/ and the example products"
	@echo ""
	@echo "Variables: CC, CFLAGS, LDLIBS, CPPFLAGS, PREFIX (/usr/local), DESTDIR, BUILD (build)"
	@echo "Example: CC=clang make sanitize"

-include $(DEPS)

.PHONY: all test check sanitize tsan valgrind bench examples examples-run install uninstall clean help
