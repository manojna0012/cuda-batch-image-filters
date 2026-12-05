NVCC      ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17 -I.
TARGET    := bin/batch_filter
SOURCES   := src/main.cu src/filters.cu src/image_io.cc
HEADERS   := src/filters.h src/image_io.h

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS)
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) -o $@ $(SOURCES)

run: $(TARGET)
	./run.sh

lint:
	cpplint --root=. src/*.h src/*.cc src/*.cu

clean:
	rm -rf bin

.PHONY: all run lint clean
