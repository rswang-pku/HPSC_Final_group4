NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_86
CUDA_TARGET ?= laplace_cuda
CUDA_SRC = laplace_cuda.cu
MPI_CUDA_TARGET ?= laplace_mpi_cuda
MPI_CUDA_SRC = laplace_mpi_cuda.cu

.PHONY: all clean run bench baseline shared optimized methods bench-io experiments profile run-nvrtc methods-nvrtc multi-gpu

all: $(CUDA_TARGET)

$(CUDA_TARGET): $(CUDA_SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

$(MPI_CUDA_TARGET): $(MPI_CUDA_SRC)
	$(NVCC) $(NVCCFLAGS) -ccbin mpicxx -o $@ $<

run: $(CUDA_TARGET)
	./$(CUDA_TARGET) --nx 512 --ny 512 --method jacobi-shared --max-iters 5000 --tol 1e-8 --check-every 100

baseline: $(CUDA_TARGET)
	./$(CUDA_TARGET) --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --no-verify

shared: $(CUDA_TARGET)
	./$(CUDA_TARGET) --nx 1024 --ny 1024 --method jacobi-shared --max-iters 1000 --tol 0 --check-every 1000 --no-verify

optimized: $(CUDA_TARGET)
	./$(CUDA_TARGET) --nx 1024 --ny 1024 --method jacobi --block-x 32 --block-y 8 --max-iters 1000 --tol 0 --check-every 1000 --no-verify

methods: $(CUDA_TARGET)
	./$(CUDA_TARGET) --nx 256 --ny 256 --method jacobi-shared --max-iters 40000 --tol 1e-8 --check-every 200
	./$(CUDA_TARGET) --nx 256 --ny 256 --method rbgs --max-iters 40000 --tol 1e-8 --check-every 200
	./$(CUDA_TARGET) --nx 256 --ny 256 --method sor --omega 1.85 --max-iters 40000 --tol 1e-8 --check-every 200

bench: baseline shared optimized

bench-io: $(CUDA_TARGET)
	./$(CUDA_TARGET) --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --no-verify
	./$(CUDA_TARGET) --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --output field_final_1024.bin --io-threads 4 --no-verify
	./$(CUDA_TARGET) --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --output field_every250_1024.bin --output-every 250 --io-threads 4 --no-verify
	./$(CUDA_TARGET) --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --output field_every250_1thread.bin --output-every 250 --io-threads 1 --no-verify

experiments: $(CUDA_TARGET)
	python scripts/run_experiments.py

profile: $(CUDA_TARGET)
	powershell -ExecutionPolicy Bypass -File scripts/profile_cuda.ps1

multi-gpu: $(MPI_CUDA_TARGET)
	mpirun -np 4 --bind-to none ./$(MPI_CUDA_TARGET) --nx 4096 --ny 4096 --max-iters 500 --tol 0 --check-every 500 --no-verify

run-nvrtc:
	python laplace_cuda_nvrtc.py --nx 512 --ny 512 --method jacobi-shared --max-iters 5000 --tol 1e-8 --check-every 100

methods-nvrtc:
	python laplace_cuda_nvrtc.py --nx 128 --ny 128 --method jacobi --max-iters 40000 --tol 1e-8 --check-every 200
	python laplace_cuda_nvrtc.py --nx 128 --ny 128 --method rbgs --max-iters 40000 --tol 1e-8 --check-every 200
	python laplace_cuda_nvrtc.py --nx 128 --ny 128 --method sor --omega 1.85 --max-iters 40000 --tol 1e-8 --check-every 200

clean:
	rm -f $(CUDA_TARGET) $(CUDA_TARGET).exe $(MPI_CUDA_TARGET) $(MPI_CUDA_TARGET).exe
