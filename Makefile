CXX := g++
CXXFLAGS := -O3 -march=native -fopenmp -fPIC
BUILD_DIR := build
TARGET_SO := $(BUILD_DIR)/libnzfpro.so
SRCS := $(filter-out $(BUILD_DIR)/nzf_mechanics.cpp, $(wildcard $(BUILD_DIR)/*.cpp))
OBJS := $(SRCS:.cpp=.o)

.PHONY: all build test clean
all: build test

build: $(TARGET_SO)
	@echo "[BUILD OK] $(TARGET_SO) compile avec -O3 -march=native -fopenmp (0% SciPy)"

$(BUILD_DIR)/%.o: $(BUILD_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET_SO): $(OBJS)
	$(CXX) $(CXXFLAGS) -shared $^ -o $@

test: $(TARGET_SO)
	python3 tests/test_production_suite.py

clean:
	rm -f $(BUILD_DIR)/*.o $(TARGET_SO) examples/c_native_demo
