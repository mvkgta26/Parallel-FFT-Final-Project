#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include <string.h>
#include <time.h>

// Function declarations
int is_power_of_two(int n);
int count_lines(const char* filename);

// Function to reverse bits of a given index
unsigned int bit_reverse(unsigned int x, int log2n) {
    unsigned int result = 0;
    for (int i = 0; i < log2n; i++) {
        result = (result << 1) | (x & 1);
        x >>= 1;
    }
    return result;
}

// Iterative implementation of Cooley-Tukey FFT algorithm
void iterative_fft(double complex* x, int n) {
    int log2n = 0;
    for (int temp = n; temp > 1; temp >>= 1) {
        log2n++;
    }

    for (int i = 0; i < n; i++) {
        int j = bit_reverse(i, log2n);
        if (j > i) {
            double complex temp = x[i];
            x[i] = x[j];
            x[j] = temp;
        }
    }

    for (int stage = 1; stage <= log2n; stage++) {
        int m = 1 << stage;
        int half_m = m >> 1;
        double complex wm = cexp(-2.0 * M_PI * I / m);

        for (int k = 0; k < n; k += m) {
            double complex w = 1.0;
            for (int j = 0; j < half_m; j++) {
                double complex t = w * x[k + j + half_m];
                double complex u = x[k + j];
                x[k + j] = u + t;
                x[k + j + half_m] = u - t;
                w *= wm;
            }
        }
    }
}

// Print complex array
// void print_complex_array(double complex* arr, int n) {
//     for (int i = 0; i < n; i++) {
//         if (cimag(arr[i]) >= 0)
//             //printf("Y[%d] = %.4f + %.4fi\n", i, creal(arr[i]), cimag(arr[i]));
//         else
//            // printf("Y[%d] = %.4f - %.4fi\n", i, creal(arr[i]), -cimag(arr[i]));
//     }
// }

// Utility to check power of 2
int is_power_of_two(int n) {
    return (n & (n - 1)) == 0;
}

// Count lines in input file
int count_lines(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (!file) return -1;

    int lines = 0;
    char buffer[256];
    while (fgets(buffer, sizeof(buffer), file)) {
        lines++;
    }
    fclose(file);
    return lines;
}

int main(int argc, char* argv[]) {
    double complex* signal = NULL;
    int n = 0;

    if (argc == 2) {
        const char* filename = argv[1];
        n = count_lines(filename);
        printf("Size of the file %d\n", n);
        if (n <= 0) {
            printf("Error: Input file is empty or invalid.\n");
            return 1;
        }

        signal = (double complex*)malloc(n * sizeof(double complex));
        if (!signal) {
            perror("malloc");
            return 1;
        }

        FILE* file = fopen(filename, "r");
        if (!file) {
            perror("fopen");
            free(signal);
            return 1;
        }

        for (int i = 0; i < n; i++) {
            double re, im;
            if (fscanf(file, "%lf %lf", &re, &im) != 2) {
                printf("Error reading line %d in file.\n", i);
                fclose(file);
                free(signal);
                return 1;
            }
            signal[i] = re + im * I;
        }
        fclose(file);
       // printf("Loaded input from: %s\n", filename);
    } else {
        // Default hardcoded values for n = 8
        // n = 8;
        // signal = (double complex*)malloc(n * sizeof(double complex));
        // signal[0] = 3.6 + 2.6*I;
        // signal[1] = 2.9 + 6.3*I;
        // signal[2] = 5.6 + 4.0*I;
        // signal[3] = 4.8 + 9.1*I;
        // signal[4] = 3.3 + 0.4*I;
        // signal[5] = 5.9 + 4.8*I;
        // signal[6] = 5.0 + 2.6*I;
        // signal[7] = 4.3 + 4.1*I;
        // printf("Using hardcoded default test case (n = 8)\n");
    }

    //printf("Original signal:\n");
    //print_complex_array(signal, n);

    if (!is_power_of_two(n)) {
        printf("\nWarning: Input size %d is not a power of 2. Skipping FFT (Cooley-Tukey only works for powers of 2).\n", n);
    } else {
        clock_t start = clock();
        iterative_fft(signal, n);
        clock_t end = clock();

        printf("\nFFT result:\n");
        //print_complex_array(signal, n);
        printf("\nExecution time: %.6f seconds\n", (double)(end - start) / CLOCKS_PER_SEC);
    }

    printf("First 10 FFT output values:\n");
    for (int i = 0; i < 10; i++) {
        printf("signal[%d] = %.6f + %.6fi\n", i, creal(signal[i]), cimag(signal[i]));
    }
    free(signal);
    return 0;
}
