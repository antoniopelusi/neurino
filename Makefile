CC ?= clang
CFLAGS := -O3 -Wall -Wextra -std=c11 -Iinclude
LDFLAGS := -lm
HF_URL := https://huggingface.co/datasets/antoniopelusi

SRC := $(wildcard src/*.c)
OBJ := $(patsubst src/%.c, build/%.o, $(SRC))

.PHONY: all clean get_datasets
.SILENT: clean get_datasets

all: $(OBJ)

build:
	mkdir -p build

bin:
	mkdir -p bin

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@

bin/%: examples/%.c $(OBJ) | bin
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

%: examples/%.c $(OBJ) | bin
	$(CC) $(CFLAGS) $^ -o bin/$@ $(LDFLAGS)

get_datasets:
	echo "===========================| GetDatasets started..."
	mkdir -p datasets
	for d in mnist california cardio; do \
		for s in train test; do \
			[ -f datasets/$${d}_$${s}.csv ] || curl -fsSL -o datasets/$${d}_$${s}.csv $(HF_URL)/$$d/resolve/main/$${d}_$${s}.csv; \
		done; \
	done
	echo "===========================| GetDatasets completed."

clean:
	echo "===========================| Clean started..."
	rm -rf build bin
	echo "===========================| Clean completed."
