#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include <omp.h>

// Function declarations
int is_power_of_two(int n);
int count_lines(const char* filename);

// Bit reversal function
unsigned int bit_reverse(unsigned int x, int log2n) {
    unsigned int result = 0;
    for (int i = 0; i < log2n; i++) {
        result = (result << 1) | (x & 1);
        x >>= 1;
    }
    return result;
}


void iterative_fft(double complex* x, int n) {
    int log2n = 0;
    for (int temp = n; temp > 1; temp >>= 1) {
        log2n++;
    }

    // Bit-reversal permutation
    #pragma omp parallel for shared(x)
    for (int i = 0; i < n; i++) {
        int j = bit_reverse(i, log2n);
        if (j > i) {

            double complex temp = x[i];

            // #pragma omp critical
            // {
                x[i] = x[j];
                x[j] = temp;
            // }
        }
    }

	// Butterfly computation stages
	//#pragma omp parallel shared(x)
	for (int stage = 1; stage <= log2n; stage++) 
	{
		int m = 1 << stage;                    // Size of current FFT group
		int half_m = m >> 1;                   // Half size of current FFT group
		double complex wm = cexp(-2.0 * M_PI * I / m);  // Principal nth root of unity
		
		// Process each group of butterflies with same twiddle factor
		int j;
        double complex t;
        double complex u;
        #pragma omp parallel for private(j, u, t)
		for (int k = 0; k < n; k += m) 
		{
			double complex w = 1.0;  // Start with w = 1
			
			// Process butterflies within the group
			for (int j = 0; j < half_m; j++) 
			{
				double complex t = w * x[k + j + half_m]; // scaled odd part
				double complex u = x[k + j]; // scaled even part
				
				// Butterfly operation
				x[k + j] = u + t;
				x[k + j + half_m] = u - t;
				
				// Update twiddle factor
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

int main(int argc, char* argv[])  {
   double complex* signal = NULL;
    int n = 0;

    if (argc == 2) {
        const char* filename = argv[1];
        n = count_lines(filename);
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
       //printf("Loaded input from: %s\n", filename);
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
   // print_complex_array(signal, n);
    if (!is_power_of_two(n)) {
        printf("\nWarning: Input size %d is not a power of 2. Skipping FFT (Cooley-Tukey only works for powers of 2).\n", n);
    } else {

    double start_time = omp_get_wtime();
    iterative_fft(signal, n);
    double end_time = omp_get_wtime();

    printf("FFT completed for N = %d in %.6f seconds\n", n, end_time - start_time);

    printf("First 10 FFT output values:\n");
    for (int i = 0; i < 10; i++) {
        printf("signal[%d] = %.6f + %.6fi\n", i, creal(signal[i]), cimag(signal[i]));
    }
    }
    free(signal);
    return 0;
}
