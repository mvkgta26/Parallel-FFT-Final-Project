# Compilation rules
$(SEQ_1D): $(SRC_SEQ_1D)
        $(CC) $(CFLAGS) -o $@ $<

$(OMP_1D): $(SRC_OMP_1D)
        $(CC) $(OMPFLAGS) -o $@ $<

$(CUDA_1D): $(SRC_CUDA_1D)
        $(NVCC) -O2 -o $@ $<

$(SEQ_2D): $(SRC_SEQ_2D)
        $(CC) $(CFLAGS) -o $@ $<

$(CUDA_2D): $(SRC_CUDA_2D)
        $(NVCC) -O2 -o $@ $<

# Run commands with input files
# Use `make run_seq_1d FILE=input_65536.txt` to run
run_seq_1d:
        ./$(SEQ_1D) $(FILE)

run_omp_1d:
        OMP_NUM_THREADS=$(THREADS) ./$(OMP_1D) $(FILE)

run_cuda_1d:
        ./$(CUDA_1D) $(FILE)

run_seq_2d:
        ./$(SEQ_2D) $(FILE)

run_cuda_2d:
        ./$(CUDA_2D) $(FILE)

# Clean
clean:
        rm -f $(SEQ_1D) $(OMP_1D) $(CUDA_1D) $(SEQ_2D) $(CUDA_2D)