CXX = mpicxx
MPI_HOME ?= /home/shliu/mpich3
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -I$(MPI_HOME)/include
LDFLAGS ?= -L$(MPI_HOME)/lib -Wl,-rpath,$(MPI_HOME)/lib
TARGET = laplace_mpi
SRC = laplace_mpi.cpp

.PHONY: all clean run run-gs run-sor run-io run-async bench-strong bench-weak

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

run: $(TARGET)
	mpirun -np 4 ./$(TARGET) --nx 128 --ny 128 --max-iters 5000 --tol 1e-8 --check-every 50

run-gs: $(TARGET)
	mpirun -np 4 ./$(TARGET) --nx 128 --ny 128 --max-iters 5000 --tol 1e-8 --check-every 50 --method gs

run-sor: $(TARGET)
	mpirun -np 4 ./$(TARGET) --nx 128 --ny 128 --max-iters 5000 --tol 1e-8 --check-every 50 --method sor

run-io: $(TARGET)
	mpirun -np 4 ./$(TARGET) --nx 128 --ny 128 --max-iters 5000 --tol 1e-8 --check-every 50 --output solution.bin

run-async: $(TARGET)
	mpirun -np 4 ./$(TARGET) --nx 128 --ny 128 --max-iters 5000 --tol 1e-8 --check-every 50 --output solution.bin --async-io

bench-strong: $(TARGET)
	mpirun -np 1 ./$(TARGET) --nx 800 --ny 800 --max-iters 1000 --tol 0 --check-every 1000
	mpirun -np 2 ./$(TARGET) --nx 800 --ny 800 --max-iters 1000 --tol 0 --check-every 1000
	mpirun -np 4 ./$(TARGET) --nx 800 --ny 800 --max-iters 1000 --tol 0 --check-every 1000

bench-weak: $(TARGET)
	mpirun -np 1 ./$(TARGET) --nx 602 --ny 602 --max-iters 1000 --tol 0 --check-every 1000
	mpirun -np 2 ./$(TARGET) --nx 850 --ny 850 --max-iters 1000 --tol 0 --check-every 1000
	mpirun -np 4 ./$(TARGET) --nx 1202 --ny 1202 --max-iters 1000 --tol 0 --check-every 1000

clean:
	rm -f $(TARGET) *.bin
