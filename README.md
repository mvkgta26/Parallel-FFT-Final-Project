# Parallel-Systems-Final-Project

## Project Title:
**Parallel Implementations of 1D and 2D FFT Algorithms**

## Authors:
- Venkata Krishna Mangapuram : vmangap@ncsu.edu  
- Ananya Patankar : apatank@ncsu.edu  


## Description
This project implements and benchmarks various parallel and sequential versions of the Fast Fourier Transform (FFT):

- **1D FFT (Sequential)**: Cooley-Tukey radix-2 in C.
- **1D FFT (OpenMP)**: Parallelized version using shared-memory multi-threading.
- **1D FFT (CUDA)**: GPU-accelerated FFT with kernel-level parallelization.
- **2D FFT (Sequential)**: Implemented via iterative 1D FFT on rows and columns.
- **2D FFT (CUDA)**: Parallelized using 4 CUDA kernels (row FFT, transpose, col FFT, final transpose).

The goal is to explore the performance benefits and trade-offs of each approach.

## Files

| Filename         | Description                            |
|------------------|----------------------------------------|
| `1D_seq.c`        | Sequential 1D FFT (CPU)                |
| `fft_omp.c`       | OpenMP parallel 1D FFT                 |
| `1Dfft.cu`        | CUDA GPU implementation of 1D FFT     |
| `2Dfft_seq.c`     | Sequential 2D FFT using row/column FFT |
| `2Dfft.cu`        | CUDA GPU implementation of 2D FFT     |
| `Makefile`        | Compile all targets                   |
| `README.md`       | This file                             |

## Compilation

### Prerequisites
- C compiler with OpenMP support (e.g., `gcc`)
- NVIDIA GPU with CUDA support
- CUDA Toolkit installed

### Compile with Makefile
```bash
make 
```

### Individual commands
```bash
gcc -o fft_seq 1D_seq.c -lm
gcc -o fft_omp fft_omp.c -fopenmp -lm
nvcc -o fft_cuda 1Dfft.cu
gcc -o fft2d_seq 2Dfft_seq.c -lm
nvcc -o fft2d_cuda 2Dfft.cu
```


## Usage

### Run with Makefile targets:
```bash
# 1D FFT (Sequential)
make run_seq_1d FILE=input_65536.txt

# 1D FFT (OpenMP with 16 threads)
make run_omp_1d FILE=input_65536.txt THREADS=16

# 1D FFT (CUDA)
make run_cuda_1d FILE=input_65536.txt

# 2D FFT (Sequential)
make run_seq_2d FILE=fft_input_65536.txt

# 2D FFT (CUDA)
make run_cuda_2d FILE=fft_input_65536.txt
```

### Supported Input Files

#### 1D FFT:
- Input format: one complex number per line → `<real> <imaginary>`
- Files:  
  - `input_65536.txt` (2¹⁶)  
  - `input_262144.txt` (2¹⁸)  
  - `input_1048576.txt` (2²⁰)  
  - `input_4194304.txt` (2²²)

#### 2D FFT:
- Input format: one complex number per line (stored as a 2D grid)
- Number of elements must form at square (e.g., 4096 = 64×64)
- Files:
  - `input_65536.txt`
  - `input_262144.txt`
  - `input_1048576.txt`
  - `input_4194304.txt`


## Results
Execution time and sample FFT outputs are printed to the console. CUDA is significantly faster than CPU versions. OpenMP improves over sequential.

## License
This project is for academic use only. Spring 2025.

---

## Makefile

```make
# Makefile for Parallel FFT Implementations

CC = gcc
NVCC = nvcc
CFLAGS = -O2 -lm
OMPFLAGS = -fopenmp -lm

all: fft_seq fft_omp fft_cuda fft2d_seq fft2d_cuda

fft_seq: 1D_seq.c
	$(CC) $(CFLAGS) -o fft_seq 1D_seq.c

fft_omp: fft_omp.c
	$(CC) $(OMPFLAGS) -o fft_omp fft_omp.c

fft_cuda: 1Dfft.cu
	$(NVCC) -o fft_cuda 1Dfft.cu

fft2d_seq: 2Dfft_seq.c
	$(CC) $(CFLAGS) -o fft2d_seq 2Dfft_seq.c

fft2d_cuda: 2Dfft.cu
	$(NVCC) -o fft2d_cuda 2Dfft.cu

clean:
	rm -f fft_seq fft_omp fft_cuda fft2d_seq fft2d_cuda
```
