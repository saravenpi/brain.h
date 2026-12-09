CC ?= cc
CFLAGS = -Wall -Wextra -Werror -O3 -pthread -I. -Isrc
PREFIX ?= /usr/local

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
	LIB_EXT = dylib
	LDFLAGS = -dynamiclib -install_name $(PREFIX)/lib/libbrain.dylib
else
	LIB_EXT = so
	LDFLAGS = -shared
endif

LIB_SRCS := src/backpropagate.c \
			src/brain.c \
			src/feedforward.c \
			src/file.c \
			src/train.c \
			src/utils.c

LIB_OBJS = $(LIB_SRCS:.c=.o)
LIB_NAME = libbrain.$(LIB_EXT)

all: $(LIB_NAME)

$(LIB_NAME): $(LIB_OBJS)
	$(CC) $(LDFLAGS) -pthread -o $@ $^ -lm

$(LIB_OBJS): brain.h src/brain_internal.h

%.o: %.c
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

TESTS = tests/xor tests/gradient tests/persistence tests/training

tests/%: tests/%.c tests/check.h $(LIB_SRCS) brain.h src/brain_internal.h
	$(CC) $(CFLAGS) $< $(LIB_SRCS) -lm -o $@

test: $(TESTS)
	@for t in $(TESTS); do ./$$t || exit 1; done

examples: $(LIB_SRCS) brain.h
	$(MAKE) -C examples/xor
	$(MAKE) -C examples/sine

install: $(LIB_NAME)
	mkdir -p $(PREFIX)/lib $(PREFIX)/include
	cp $(LIB_NAME) $(PREFIX)/lib/
	cp brain.h $(PREFIX)/include/

clean:
	rm -f $(LIB_OBJS) $(TESTS)
	$(MAKE) -C examples/xor clean
	$(MAKE) -C examples/sine clean

fclean: clean
	rm -f $(LIB_NAME)

re: fclean all

.PHONY: all test examples install clean fclean re
