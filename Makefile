CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
HEADERS = src/model.hpp src/batcher.hpp
.PHONY: all test bench compare clean
all: build/bench build/check
build:
	mkdir -p build
build/bench: src/bench.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -pthread -Isrc $< -o $@
build/check: tests/check.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -pthread -Isrc $< -o $@
test: build/check
	./build/check
bench: build/bench
	./build/bench
compare: build/bench
	python3 scripts/compare.py
clean:
	rm -f build/bench build/check
