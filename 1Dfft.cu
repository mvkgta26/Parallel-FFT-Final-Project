#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <cuComplex.h>

__device__ uint32_t reverse_bits_gpu(uint32_t x)
{
    x = ((x & 0xaaaaaaaa) >> 1) | ((x & 0x55555555) << 1);
    x = ((x & 0xcccccccc) >> 2) | ((x & 0x33333333) << 2);
    x = ((x & 0xf0f0f0f0) >> 4) | ((x & 0x0f0f0f0f) << 4);
    x = ((x & 0xff00ff00) >> 8) | ((x & 0x00ff00ff) << 8);
    return (x >> 16) | (x << 16);
}

__global__ void fft_kernel(const cuFloatComplex* x, cuFloatComplex* Y, uint32_t N, int logN)
{
    uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
    if (2 * i + 1 >= N) return;

    uint32_t rev;

    rev = reverse_bits_gpu(2 * i);
    rev = rev >> (32 - logN);
    Y[2 * i] = x[rev];

    rev = reverse_bits_gpu(2 * i + 1);
    rev = rev >> (32 - logN);
    Y[2 * i + 1] = x[rev];

    __syncthreads();

    for (int s = 1; s <= logN; s++) 
    {
        int mh = 1 << (s - 1);

        int k = threadIdx.x / mh * (1 << s);
        int j = threadIdx.x % mh;
        int kj = k + j;

        if (kj + mh >= N) continue;

        cuFloatComplex a = Y[kj];

        float tr, ti;
        sincosf(-(float)M_PI * j / mh, &ti, &tr);
        cuFloatComplex twiddle = make_cuFloatComplex(tr, ti);

        cuFloatComplex b = cuCmulf(twiddle, Y[kj + mh]);

        Y[kj] = cuCaddf(a, b);
        Y[kj + mh] = cuCsubf(a, b);

        __syncthreads();
    }
}

int main()
{
    int N = 8;
    int logN = (int) log2f((float) N);

    // fixed: use cuFloatComplex instead of C99 complex types
    static const cuFloatComplex sample_input[] = { 
        make_cuFloatComplex(2.7909f, 1.8127f),
        make_cuFloatComplex(2.5609f, 5.1008f),
        make_cuFloatComplex(-7.1675f, 1.1656f),
        make_cuFloatComplex(-0.2898f, -2.2352f),
        make_cuFloatComplex(4.3677f, 1.5491f),
        make_cuFloatComplex(-9.3141f, -0.3539f),
        make_cuFloatComplex(3.9689f, -8.8763f),
        make_cuFloatComplex(-2.012f, -3.7152f),
    };


    cuFloatComplex x[N];
    for (int i = 0; i < N; i++) {
        x[i] = sample_input[i];
    }

    cuFloatComplex* x_dev;      
    cuFloatComplex* Y_dev;
    cudaMalloc((void**)&x_dev, sizeof(cuFloatComplex) * N);
    cudaMalloc((void**)&Y_dev, sizeof(cuFloatComplex) * N);

    cudaMemcpy(x_dev, x, sizeof(cuFloatComplex) * N, cudaMemcpyHostToDevice);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    int size = N >> 1;
    int block_size = min(size, prop.maxThreadsPerBlock);
    dim3 block(block_size, 1);
    dim3 grid((size + block_size - 1) / block_size, 1);

    fft_kernel <<< grid, block >>> (x_dev, Y_dev, N, logN);
    cudaDeviceSynchronize();

    cuFloatComplex result[N];
    cudaMemcpy(result, Y_dev, sizeof(cuFloatComplex) * N, cudaMemcpyDeviceToHost);

    printf("Output after bit reversal and FFT:\n");
    for (int i = 0; i < N; i++) {
        printf("Y[%d] = %.4f + %.4fi\n", i, cuCrealf(result[i]), cuCimagf(result[i]));
    }

    cudaFree(x_dev);
    cudaFree(Y_dev);
    return 0;
}
