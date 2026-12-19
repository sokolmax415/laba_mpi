#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

// Сдвигаем блок A влево, а блок B вверх.
void shift(int *A, int *B, int count, int q, int row, int col,
           int da, int db) {
    int left  = row*q + (col-da+q)%q;
    int right = row*q + (col+da)%q;
    int up    = ((row-db+q)%q)*q + col;
    int down  = ((row+db)%q)*q + col;

    MPI_Sendrecv_replace(A, count, MPI_INT, left, 0, right, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv_replace(B, count, MPI_INT, up, 1, down, 1,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

// Умножаем блоки и прибавляем результат к C.
void multiply(int *A, int *B, int *C, int b) {
    for (int i = 0; i < b; i++)
        for (int k = 0; k < b; k++)
            for (int j = 0; j < b; j++)
                C[i*b+j] += A[i*b+k] * B[k*b+j];
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int q = 1;
    while (q*q < p) q++;
    if (q*q != p) {
        if (rank == 0) printf("Use 1, 4, 9, ... processes.\n");
        MPI_Finalize();
        return 1;
    }

    int row = rank/q, col = rank%q;
    int sizes[] = {96, 192, 384, 768, 1152};

    for (int s = 0; s < 5; s++) {
        int n = sizes[s], b = n/q, count = b*b;
        if (n%q != 0) MPI_Abort(MPI_COMM_WORLD, 1);

        int *A = malloc(count * sizeof(int));
        int *B = malloc(count * sizeof(int));
        int *C = malloc(count * sizeof(int));
        if (!A || !B || !C) MPI_Abort(MPI_COMM_WORLD, 1);

        double sum = 0;
        for (int r = 0; r < 4; r++) {
            // Каждый процесс получает свой исходный блок.
            for (int i = 0; i < b; i++)
                for (int j = 0; j < b; j++) {
                    int x = row*b+i, y = col*b+j;
                    A[i*b+j] = (17*x + 11*y + x*y)%19 - 9;
                    B[i*b+j] = (7*x + 13*y + 2*x*y)%19 - 9;
                    C[i*b+j] = 0;
                }

            MPI_Barrier(MPI_COMM_WORLD);
            double start = MPI_Wtime();

            // Алгоритм Кэннона.
            if (q > 1) shift(A, B, count, q, row, col, row, col);
            for (int t = 0; t < q; t++) {
                multiply(A, B, C, b);
                if (t < q-1) shift(A, B, count, q, row, col, 1, 1);
            }

            // Время задачи определяется самым медленным процессом.
            double time = MPI_Wtime() - start, max_time;
            MPI_Reduce(&time, &max_time, 1, MPI_DOUBLE, MPI_MAX,
                       0, MPI_COMM_WORLD);
            if (rank == 0 && r > 0) sum += max_time; // r=0 — прогрев
        }

        // Сумма элементов результата для вывода (вне замера).
        double local = 0, checksum;
        for (int i = 0; i < count; i++) local += C[i];
        MPI_Reduce(&local, &checksum, 1, MPI_DOUBLE, MPI_SUM,
                   0, MPI_COMM_WORLD);
        if (rank == 0)
            printf("%d,%d,%.6f,%.0f\n", n, p, sum/3 * 1000, checksum);

        free(A);
        free(B);
        free(C);
    }

    MPI_Finalize();
    return 0;
}
