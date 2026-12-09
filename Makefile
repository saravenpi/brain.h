CC ?= cc
CFLAGS = -Wall -Werror -I.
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
	$(CC) $(LDFLAGS) -o $@ $^ -lm

%.o: %.c
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

install: $(LIB_NAME)
	mkdir -p $(PREFIX)/lib $(PREFIX)/include
	cp $(LIB_NAME) $(PREFIX)/lib/
	cp brain.h $(PREFIX)/include/

clean:
	rm -f $(LIB_OBJS)

fclean: clean
	rm -f $(LIB_NAME)

re: fclean all

.PHONY: all install clean fclean re
