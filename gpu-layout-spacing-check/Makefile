# Self-contained build: nvcc only. See README for modules / CUDA version.
# L4 is Ada Lovelace -> sm_89. Override on the command line, e.g.  make ARCH=sm_80
NVCC    ?= nvcc
ARCH    ?= sm_89
STD     ?= c++17
OPT     ?= -O3
OMP     ?= -Xcompiler -fopenmp
NVFLAGS  = -arch=$(ARCH) -std=$(STD) $(OPT) $(OMP) -lineinfo -Isrc

SRC = src/main.cu src/kernels.cu src/gen.cpp src/cpu_ref.cpp src/verify.cpp

.PHONY: all clean buggy
all: drc

drc: $(SRC)
	$(NVCC) $(NVFLAGS) $(SRC) -o $@

# Correctness demo: same code with one injected bug (drops a neighbour column).
buggy: drc_buggy
drc_buggy: $(SRC)
	$(NVCC) $(NVFLAGS) -DINJECT_BUG $(SRC) -o $@

clean:
	rm -f drc drc_buggy
