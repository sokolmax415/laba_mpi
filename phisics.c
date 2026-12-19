#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

long part = 1000;
double step;
double g;
long n;
double *m;
double **X;
double **Y;
double **U_X;
double **U_Y;
double ** F_X_local;
double ** F_Y_local;
double *F_X;
double *F_Y;

int thread_count;
int my_rank;

int *counts;
int *displs;


void f(int t_p, long start, long count, long my_rank){
    double fijx;
    double fijy;
    for (long i = 0; i < n; i++){
        F_X_local[my_rank][i] = 0;
        F_Y_local[my_rank][i] = 0;
    }

    for (long i = start; i < start + count; i++){
        for (long j = i + 1; j < n; j++){
            double r = sqrt(pow(X[t_p][j] - X[t_p][i], 2) + pow(Y[t_p][j] - Y[t_p][i], 2));
            if (r != 0){
                fijx = (g * m[i] * m[j] * (X[t_p][j] - X[t_p][i])) / pow(r, 3);
                fijy = (g * m[i] * m[j] * (Y[t_p][j] - Y[t_p][i])) / pow(r, 3);
                F_X_local[my_rank][i] += fijx;
                F_X_local[my_rank][j] -= fijx;
                F_Y_local[my_rank][i] += fijy;
                F_Y_local[my_rank][j] -= fijy;
            }
        }
    }
}


void routine(){
    long point = n / thread_count;
    long ost = n - thread_count * point;
    long start = my_rank * point + (my_rank < ost ? my_rank : ost);
    long count = point + (my_rank < ost ? 1 : 0);

    for (int t = 1; t < part + 1; t++){
        f(t - 1, start, count, my_rank);
        MPI_Allreduce(F_X_local[my_rank], F_X, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(F_Y_local[my_rank], F_Y, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        for (long i = start; i < start + count; i++){
            double f_x_j = F_X[i];
            double f_y_j = F_Y[i];
            X[t][i] = X[t-1][i] + U_X[t-1][i] * step;
            Y[t][i] = Y[t-1][i] + U_Y[t-1][i] * step;
            U_X[t][i] = U_X[t-1][i] + step * f_x_j / m[i];
            U_Y[t][i] = U_Y[t-1][i] + step * f_y_j / m[i];
            F_X[i] = 0;
            F_Y[i] = 0;
        }

        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, X[t], counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, Y[t], counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, U_X[t], counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, U_Y[t], counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
    }
}


int main(int argc, char** argv){
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &thread_count);
    g = 6.67430 * pow(10.0, -11.0);
    long t_end = 0;
    if (my_rank == 0){
        t_end = strtol(argv[1], NULL, 10);
    }
    MPI_Bcast(&t_end, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    step = (double)t_end / part;

    char* file_name = NULL;
    FILE* file = NULL;
    if (my_rank == 0){
        file_name = argv[2];
        file = fopen(file_name, "r");
        if (file == NULL){
            perror("Error with file");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fscanf(file, "%ld", &n);
    }
    MPI_Bcast(&n, 1, MPI_LONG, 0, MPI_COMM_WORLD);

    m = malloc(n * sizeof(double));
    F_X = calloc(n, sizeof(double));
    F_Y = calloc(n, sizeof(double));
    X = calloc(part + 1, sizeof(double*));
    Y = calloc(part + 1, sizeof(double*));
    U_X = calloc(part + 1, sizeof(double*));
    U_Y = calloc(part + 1, sizeof(double*));
    F_Y_local = calloc(thread_count, sizeof(double*));
    F_X_local = calloc(thread_count, sizeof(double*));
    counts = malloc(thread_count * sizeof(int));
    displs = malloc(thread_count * sizeof(int));

    long point = n / thread_count;
    long ost = n - thread_count * point;
    long current = 0;
    for (int p = 0; p < thread_count; p++){
        counts[p] = point + (p < ost ? 1 : 0);
        displs[p] = current;
        current += counts[p];
    }
    for (long t = 0; t < part + 1; t++) {
        X[t]   = calloc(n, sizeof(double));
        Y[t]   = calloc(n, sizeof(double));
        U_X[t] = calloc(n, sizeof(double));
        U_Y[t] = calloc(n, sizeof(double));
    }
    for (long t = 0; t < thread_count; t++) {
        F_X_local[t] = calloc(n, sizeof(double));
        F_Y_local[t] = calloc(n, sizeof(double));
    }

    if (my_rank == 0){
        for (long i = 0; i < n; i++){
            fscanf(file, "%lf %lf %lf %lf %lf", &m[i], &X[0][i], &Y[0][i], &U_X[0][i], &U_Y[0][i]);
        }
        fclose(file);
    }

    MPI_Bcast(m, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(X[0], n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(Y[0], n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(U_X[0], n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(U_Y[0], n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    routine();

    if (my_rank == 0){
        FILE *ans;
        ans = fopen("answer_task3.csv", "w");
        if (ans == NULL) {
            perror("Неудалось создать файл");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fprintf(ans, "t");
        for (long i = 0; i < n; i++){
            fprintf(ans, ",x%ld,y%ld", i+1, i+1);
        }
        for (int t = 0; t < part + 1; t++){
            fprintf(ans, "\n%lf,", t * step);
            for (long i = 0; i < n; i++){
                if (i != n-1)
                    fprintf(ans, "%lf,%lf,", X[t][i], Y[t][i]);
                else
                    fprintf(ans, "%lf,%lf", X[t][i], Y[t][i]);
            }
        }
        fclose(ans);
    }

    free(m);
    free(F_X);
    free(F_Y);
    for (long t = 0; t < part + 1; t++) {
        free(X[t]);
        free(Y[t]);
        free(U_X[t]);
        free(U_Y[t]);
    }
    for (long p = 0; p < thread_count; p++) {
        free(F_X_local[p]);
        free(F_Y_local[p]);
    }
    free(F_X_local);
    free(F_Y_local);
    free(X);
    free(Y);
    free(U_X);
    free(U_Y);
    free(counts);
    free(displs);
    MPI_Finalize();
    return 0;
}
