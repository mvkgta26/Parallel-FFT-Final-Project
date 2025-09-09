#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include <time.h>
#include <assert.h>

void bit_reverse(double complex* data, int n, int logn) {
    for (int i = 0; i < n; i++) {
        int j = 0;
        for (int k = 0; k < logn; k++) {
            j = (j << 1) | ((i >> k) & 1);
        }
        if (j > i) {
            double complex tmp = data[i];
            data[i] = data[j];
            data[j] = tmp;
        }
    }
}

void fft_1d(double complex* data, int n) {
    int logn = 0;
    for (int temp = n; temp > 1; temp >>= 1) logn++;

    bit_reverse(data, n, logn);

    for (int s = 1; s <= logn; s++) {
        int m = 1 << s;
        int m2 = m >> 1;
        double complex wm = cexp(-I * M_PI / m2);
        for (int k = 0; k < n; k += m) {
            double complex w = 1.0 + 0.0 * I;
            for (int j = 0; j < m2; j++) {
                double complex t = w * data[k + j + m2];
                double complex u = data[k + j];
                data[k + j] = u + t;
                data[k + j + m2] = u - t;
                w *= wm;
            }
        }
    }
}

void transpose(double complex* mat, double complex* trans, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            trans[j * rows + i] = mat[i * cols + j];
}

void fft_2d(double complex* data, int M, int N) {
    double complex* temp = (double complex*) malloc(sizeof(double complex) * M * N);
    assert(temp);

    // Row-wise FFT
    for (int i = 0; i < M; i++) {
        fft_1d(&data[i * N], N);
    }

    // Transpose
    transpose(data, temp, M, N);

    // Column-wise FFT (on transposed matrix)
    for (int i = 0; i < N; i++) {
        fft_1d(&temp[i * M], M);
    }

    // Transpose back
    transpose(temp, data, N, M);

    free(temp);
}

int count_lines(const char* filename) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        perror("Failed to open input file");
        return -1;
    }

    int count = 0;
    float re, im;
    while (fscanf(fp, "%f %f", &re, &im) == 2) count++;
    fclose(fp);
    return count;
}

int load_input_from_file(const char* filename, double complex* arr, int N) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        perror("Failed to open input file");
        return -1;
    }

    float re, im;
    int count = 0;
    while (fscanf(fp, "%f %f", &re, &im) == 2 && count < N) {
        arr[count++] = re + im * I;
    }

    fclose(fp);
    if (count != N) {
        fprintf(stderr, "Error: expected %d values, got %d\n", N, count);
        return -1;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s input_file.txt\n", argv[0]);
        return 1;
    }

    const char* filename = argv[1];

    int total_points = count_lines(filename);
    if (total_points <= 0) {
        fprintf(stderr, "Error: Input file is empty or cannot be read.\n");
        return -1;
    }

    int side = (int)sqrt((float)total_points);
    if (side * side != total_points) {
        fprintf(stderr, "Error: Input size (%d) is not a perfect square.\n", total_points);
        return -1;
    }

    int M = side, N = side;
    printf("Parsed Input: Matrix Size %d x %d\n", M, N);

    double complex* data = (double complex*) malloc(sizeof(double complex) * M * N);
    if (!data) {
        fprintf(stderr, "Memory allocation failed.\n");
        return -1;
    }

    if (load_input_from_file(filename, data, M * N) != 0) {
        free(data);
        return -1;
    }

    clock_t start = clock();

    fft_2d(data, M, N);

    clock_t end = clock();
    double time_taken_ms = ((double)(end - start)) * 1000.0 / CLOCKS_PER_SEC;

    printf("Total Execution Time (Sequential CPU): %.6f ms\n", time_taken_ms);

    printf("2D FFT Result:\n");
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            printf("%.2f + %.2fi\t", creal(data[i*N+j]), cimag(data[i*N+j]));
        }
        printf("\n");
    }

    free(data);
    return 0;
}
