#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>


void InputDims(int *n, int *m, int my_rank) {
    if (my_rank == 0) {
        scanf("%d %d", n, m);
    }
    MPI_Bcast(n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(m, 1, MPI_INT, 0, MPI_COMM_WORLD);
}


void BuildSize(int total, int blocks, int *sizes) {
    for (int i = 0; i < blocks; i++) {
        sizes[i] = total / blocks;
        if (i < total % blocks)
            sizes[i]++;
    }
}


void BuildDisplacements(int blocks, int *displs, int *sizes) {
    displs[0] = 0;
    for (int i = 1; i < blocks; i++) {
        displs[i] = displs[i - 1] + sizes[i - 1];
    }
}


void BuildCoordinates(int comm_sz, int blocks_cols, int *row_displs, int *col_displs, int *row_start, int *col_start) {
    for (int p = 0; p < comm_sz; p++) {
        int r = p / blocks_cols;
        int c = p % blocks_cols;
        row_start[p] = row_displs[r];
        col_start[p] = col_displs[c];
    }
}


void InputVector(int *v, int m, int my_rank) {
    if (my_rank == 0) {
        printf("\n");
        for (int i = 0; i < m; i++) {
            v[i] = rand() % 10;
            printf("%d ", v[i]);
        }
        printf("\n");
    }
    MPI_Bcast(v, m, MPI_INT, 0, MPI_COMM_WORLD);
}


void InputMatrix(int *matrix, int n, int m, int my_rank) {
    if (my_rank == 0) {
        printf("\n");
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                matrix[i * m + j] = rand() % 10;
                printf("%d ", matrix[i * m + j]);
            }
            printf("\n");
        }
    }
    MPI_Bcast(matrix, n * m, MPI_INT, 0, MPI_COMM_WORLD);
}


void Dot(int *v, int *matrix, int *local_ans, int m, int local_n, int local_m, int row_start, int col_start) {
    for (int i = 0; i < local_n; i++) {
        for (int j = 0; j < local_m; j++) {
            int row = row_start + i;
            int col = col_start + j;
            local_ans[row] += matrix[row * m + col] * v[col];
        }
    }
}


void PrintResult(int *local_ans, int n, int my_rank) {
    int* result = calloc(n, sizeof(int));
    MPI_Reduce(local_ans, result, n, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (my_rank == 0) {
        printf("\n");
        for (int i = 0; i < n; i++) {
            printf("%d ", result[i]);
        }
        printf("\n");
    }
    free(result);
}


int main() {
    int comm_sz;
    int my_rank;
    MPI_Init(NULL, NULL);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    int n;
	int m;
	double start = MPI_Wtime();
    InputDims(&n, &m, my_rank);

    int dims[2] = {0, 0};
    MPI_Dims_create(comm_sz, 2, dims);
    int block_row = dims[0];
    int block_col = dims[1];
    int p_row = my_rank / block_col;
    int p_col = my_rank % block_col;

    int *row_sizes = calloc(block_row, sizeof(int));
    int *col_sizes = calloc(block_col, sizeof(int));
    int *row_displs = calloc(block_row, sizeof(int));
    int *col_displs = calloc(block_col, sizeof(int));
    BuildSize(n, block_row, row_sizes);
    BuildDisplacements(block_row, row_displs, row_sizes);
    BuildSize(m, block_col, col_sizes);
    BuildDisplacements(block_col, col_displs, col_sizes);

    int *row_start = calloc(comm_sz, sizeof(int));
    int *col_start = calloc(comm_sz, sizeof(int));
    BuildCoordinates(comm_sz, block_col, row_displs, col_displs, row_start, col_start);
    int local_n = row_sizes[p_row];
    int local_m = col_sizes[p_col];

    int *matrix = calloc(n * m, sizeof(int));
    int *vec = calloc(m, sizeof(int));
    int *local_ans = calloc(n, sizeof(int));
    InputVector(vec, m, my_rank);
    InputMatrix(matrix, n, m, my_rank);

    Dot(vec, matrix, local_ans, m, local_n, local_m, row_start[my_rank], col_start[my_rank]);
	double finish = MPI_Wtime();
    PrintResult(local_ans, n, my_rank);
	if(my_rank == 0)
		printf("\ntime: %lf", finish - start);

    free(matrix);
    free(vec);
    free(local_ans);
    free(row_sizes);
    free(col_sizes);
    free(row_displs);
    free(col_displs);
    free(row_start);
    free(col_start);
    MPI_Finalize();
    return 0;
}


