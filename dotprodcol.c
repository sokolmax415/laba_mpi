#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>


void InputDims(int *n, int *m, int my_rank){
	if (my_rank == 0){
		scanf("%d %d", n, m);
	}
	MPI_Bcast(n, 1, MPI_INT, 0, MPI_COMM_WORLD);
	MPI_Bcast(m, 1, MPI_INT, 0, MPI_COMM_WORLD);
}


void BuildSize(int n, int m, int comm_sz, int *sizes){
	for (int i = 0; i < comm_sz; i++){
		sizes[i] = (m / comm_sz) * n;
		if (i < m % comm_sz)
			sizes[i]+= n;
	}
}


void BuildDisplacements(int comm_sz, int *displs, int *sizes){
	displs[0] = 0;
	for (int i = 1; i < comm_sz; i++){
		displs[i] = displs[i - 1] + sizes[i - 1];
	}
}


void InputVector(int *v, int m, int n, int my_rank, int comm_sz, int *sizes, int *displs){
	int *row_sizes = calloc(comm_sz, sizeof(int));
	int *row_displs = calloc(comm_sz, sizeof(int));
	if (my_rank == 0){
		int *temp = calloc(m, sizeof(int));
		for (int i = 0; i < m; i++){
			temp[i] = rand() % 10;
		}
		for (int p = 0; p < comm_sz; p++){
			row_sizes[p] = (int)(sizes[p] / n);
			row_displs[p] = (int)(displs[p] / n);
		}
		printf("\n");
		for (int i = 0; i < m; i++)
		printf("%d ", temp[i]);
		printf("\n");

		MPI_Scatterv(temp, row_sizes, row_displs, MPI_INT, v, sizes[my_rank] / n, MPI_INT, 0, MPI_COMM_WORLD);
		free(temp);
	}
	else
		MPI_Scatterv(NULL, row_sizes, row_displs, MPI_INT, v, sizes[my_rank] / n, MPI_INT, 0, MPI_COMM_WORLD);
	free(row_sizes);
	free(row_displs);
}



void InputMatrix(int *matrix, int n, int m, int my_rank, int *sizes, int *displs){
	if (my_rank == 0){
		int *temp = calloc(n * m, sizeof(int));
		for (int i = 0; i < n * m; i++){
			if (i % m == 0)
				printf("\n");
			temp[i] = rand() % 10;
			printf("%d ", temp[i]);	
		}
		printf("\n");
		int *trans_temp = calloc(n * m, sizeof(int));
		for (int i = 0; i < n; i++){
			for (int j = 0; j < m; j++){
				trans_temp[j*n + i] = temp[i * m + j];
			}	
		}
		MPI_Scatterv(trans_temp, sizes, displs, MPI_INT, matrix, sizes[my_rank], MPI_INT, 0, MPI_COMM_WORLD);
		free(temp);
		free(trans_temp);
	}
	else
	MPI_Scatterv(NULL, sizes, displs, MPI_INT, matrix, sizes[my_rank], MPI_INT, 0, MPI_COMM_WORLD);
}



void Dot(int *v, int *matrix, int* local_ans, int n, int local_part){
	for (int i = 0; i < local_part / n; i++){
		for (int j = 0; j < n; j++){
			local_ans[j] += v[i] * matrix[i * n + j];
		}
	}

}


void PrintResult(int *local_ans, int n, int my_rank){
	int *temp = calloc(n, sizeof(int));
	MPI_Reduce(local_ans, temp, n, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
	if (my_rank == 0){
		printf("\n");
		for (int i = 0; i < n; i++){
			printf("%d ", temp[i]);
		}
		printf("\n");
	}
	free(temp);
}


int main(){
	int comm_sz;
	int my_rank;
	
	MPI_Init(NULL, NULL);
	
	MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	
	int n;
	int m;
	double start = MPI_Wtime();
	InputDims(&n, &m, my_rank);
	
	int *sizes = calloc(comm_sz, sizeof(int));
	int *displacements = calloc(comm_sz, sizeof(int));
	
	BuildSize(n, m, comm_sz, sizes);
	BuildDisplacements(comm_sz, displacements, sizes);
	
	int *vec;
	vec = calloc(sizes[my_rank]/n, sizeof(int));
	
	InputVector(vec, m, n, my_rank, comm_sz, sizes, displacements);

	int *matrix;
	matrix = calloc(sizes[my_rank], sizeof(int));

	InputMatrix(matrix, n,  m, my_rank, sizes, displacements);

	int *local_ans;
	local_ans = calloc(n, sizeof(int));

	Dot(vec, matrix, local_ans, n, sizes[my_rank]);
	double finish = MPI_Wtime();

	PrintResult(local_ans, n, my_rank);
	if(my_rank == 0)
		printf("\ntime: %lf", finish - start);

	free(vec);
	free(matrix);
	free(sizes);
	free(displacements);
	free(local_ans);
	
	MPI_Finalize();
	
}
