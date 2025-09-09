#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <cuComplex.h>
#include <assert.h>

__device__ uint32_t reverse_bits_gpu(uint32_t x)
{
    x = ((x & 0xaaaaaaaa) >> 1) | ((x & 0x55555555) << 1);
    x = ((x & 0xcccccccc) >> 2) | ((x & 0x33333333) << 2);
    x = ((x & 0xf0f0f0f0) >> 4) | ((x & 0x0f0f0f0f) << 4);
    x = ((x & 0xff00ff00) >> 8) | ((x & 0x00ff00ff) << 8);
    return (x >> 16) | (x << 16);
}


#define TILE_DIM 16
#define BLOCK_ROWS 16

__global__ void transpose_kernel(cuFloatComplex* dst, const cuFloatComplex* src, int width, int height) {
    __shared__ cuFloatComplex tile[TILE_DIM][TILE_DIM + 1]; // +1 avoids bank conflicts

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // Read tile from global memory to shared memory
    if (x < width && y < height)
        tile[threadIdx.y][threadIdx.x] = src[y * width + x];

    __syncthreads();

    // Transpose coordinates
    x = blockIdx.y * TILE_DIM + threadIdx.x;  // transpose block offset
    y = blockIdx.x * TILE_DIM + threadIdx.y;

    // Write transposed tile to output
    if (x < height && y < width)
        dst[y * height + x] = tile[threadIdx.x][threadIdx.y];
}



__global__ void fft_kernel(const cuFloatComplex* x, cuFloatComplex* Y, uint32_t N, int logN)
{
    uint32_t row = blockIdx.y;
    uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;

    if (i >= N / 2) return;

    const cuFloatComplex* x_row = x + row * N;
    cuFloatComplex* Y_row = Y + row * N;

    if (2 * i + 1 >= N) return;

    // Bit reversal
    uint32_t rev;

    rev = reverse_bits_gpu(2 * i);
    rev = rev >> (32 - logN);
    Y_row[2 * i] = x_row[rev];

    rev = reverse_bits_gpu(2 * i + 1);
    rev = rev >> (32 - logN);
    Y_row[2 * i + 1] = x_row[rev];

    __syncthreads();

    // Cooley-Tukey butterfly computation
    for (int s = 1; s <= logN; s++) 
    {
        int mh = 1 << (s - 1);
        int k = threadIdx.x / mh * (1 << s);
        int j = threadIdx.x % mh;
        int kj = k + j;

        if (kj + mh >= N) continue;

        cuFloatComplex a = Y_row[kj];

        float tr, ti;
        sincosf(-(float)M_PI * j / mh, &ti, &tr);
        cuFloatComplex twiddle = make_cuFloatComplex(tr, ti);
        cuFloatComplex b = cuCmulf(twiddle, Y_row[kj + mh]);

        Y_row[kj] = cuCaddf(a, b);
        Y_row[kj + mh] = cuCsubf(a, b);

        __syncthreads();
    }
}

int count_lines(const char* filename) {
    FILE* fp = fopen(filename, "r");
    if (!fp) return -1;

    int count = 0;
    float re, im;
    while (fscanf(fp, "%f %f", &re, &im) == 2) count++;
    fclose(fp);
    return count;
}

int load_input_from_file(const char* filename, cuFloatComplex* arr, int N) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        perror("Failed to open input file");
        return -1;
    }

    float re, im;
    int count = 0;
    while (fscanf(fp, "%f %f", &re, &im) == 2 && count < N) {
        arr[count++] = make_cuFloatComplex(re, im);
    }

    fclose(fp);
    if (count != N) {
        fprintf(stderr, "Error: expected %d values, got %d\n", N, count);
        return -1;
    }
    return 0;
}



int main(int argc, char** argv)
{
    int N = 4, M = 4; // Default size: 4x4
    cuFloatComplex* x;
    
    cudaEvent_t start, stop;
    float elapsedTime;

    if (argc > 1) {
        // Parse input from file
        const char* filename = argv[1];

        // Count number of lines to determine N and M
        int total_points = count_lines(filename);
        if (total_points <= 0) {
            fprintf(stderr, "Error: Input file is empty or cannot be read.\n");
            return -1;
        }

        // Figure out M and N such that M*N = total_points
        // For now assume square matrices only
        int side = (int)sqrt((float)total_points);
        if (side * side != total_points) {
            fprintf(stderr, "Error: Input size (%d) is not a perfect square.\n", total_points);
            return -1;
        }

        M = side;
        N = side;
        printf("Parsed Input: Matrix Size %d x %d\n", M, N);

        x = (cuFloatComplex*)malloc(sizeof(cuFloatComplex) * M * N);
        if (x == NULL) {
            fprintf(stderr, "Error: Memory allocation failed.\n");
            return -1;
        }

        // Load the file into x[]
        if (load_input_from_file(filename, x, M * N) != 0) {
            fprintf(stderr, "Error: Failed to load input from file.\n");
            free(x);
            return -1;
        }

    } else {
        // No file provided: use sample hardcoded input
        x = (cuFloatComplex*) malloc(sizeof(cuFloatComplex) * M * N);
        static const cuFloatComplex sample_input[] = {
            make_cuFloatComplex(1, 0), make_cuFloatComplex(2, 0), make_cuFloatComplex(3, 0), make_cuFloatComplex(4, 0),
            make_cuFloatComplex(5, 0), make_cuFloatComplex(6, 0), make_cuFloatComplex(7, 0), make_cuFloatComplex(8, 0),
            make_cuFloatComplex(9, 0), make_cuFloatComplex(10, 0), make_cuFloatComplex(11, 0), make_cuFloatComplex(12, 0),
            make_cuFloatComplex(13, 0), make_cuFloatComplex(14, 0), make_cuFloatComplex(15, 0), make_cuFloatComplex(16, 0)
        };
        for (int i = 0; i < M * N; i++) x[i] = sample_input[i];
    }

    int logN = (int) log2f((float) N);
    int logM = (int) log2f((float) M);

    assert((1 << logN) == N);  // Make sure N is power of 2
    assert((1 << logM) == M);  // Make sure M is power of 2

    cuFloatComplex *x_dev, *Y_dev, *T_dev;
    cudaMalloc((void**)&x_dev, sizeof(cuFloatComplex) * M * N);
    cudaMalloc((void**)&Y_dev, sizeof(cuFloatComplex) * M * N);
    cudaMalloc((void**)&T_dev, sizeof(cuFloatComplex) * M * N);
    cudaMemcpy(x_dev, x, sizeof(cuFloatComplex) * M * N, cudaMemcpyHostToDevice);


    // --- Start timing ---
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    // Row-wise FFT
    dim3 blockDim(256);
    dim3 gridDim((N / 2 + blockDim.x - 1) / blockDim.x, M);
    fft_kernel<<<gridDim, blockDim>>>(x_dev, Y_dev, N, logN);
    cudaDeviceSynchronize();


    // Transpose: Y_dev (M x N) → T_dev (N x M)
    dim3 tBlock(16, 16);
    dim3 tGrid((N + 15) / 16, (M + 15) / 16);
    transpose_kernel<<<tGrid, tBlock>>>(T_dev, Y_dev, N, M);
    cudaDeviceSynchronize();


    // Column-wise FFT (on transposed data)
    dim3 gridDim_col((M / 2 + blockDim.x - 1) / blockDim.x, N); 
    fft_kernel<<<gridDim_col, blockDim>>>(T_dev, Y_dev, M, logM);
    cudaDeviceSynchronize();

    // Transpose back: Y_dev (N x M) → T_dev (M x N)
    transpose_kernel<<<tGrid, tBlock>>>(T_dev, Y_dev, M, N);
    cudaDeviceSynchronize();

     // --- End timing ---
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsedTime, start, stop);

     printf("Total Execution Time (GPU): %.6f ms\n", elapsedTime);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    // Copy and print final result
    cuFloatComplex* result = (cuFloatComplex*) malloc(sizeof(cuFloatComplex) * M * N);
    cudaMemcpy(result, T_dev, sizeof(cuFloatComplex) * M * N, cudaMemcpyDeviceToHost);

    printf("2D FFT Result:\n");
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            printf("%.2f + %.2fi\t", cuCrealf(result[i*N+j]), cuCimagf(result[i*N+j]));
        }
        printf("\n");
    }

    free(x);
    free(result);
    cudaFree(x_dev);
    cudaFree(Y_dev);
    cudaFree(T_dev);
    return 0;
}


