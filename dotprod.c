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
		sizes[i] = (n / comm_sz) * m;
		if (i < n % comm_sz)
			sizes[i]+= m;
	}
}


void BuildDisplacements(int comm_sz, int *displs, int *sizes){
	displs[0] = 0;
	for (int i = 1; i < comm_sz; i++){
		displs[i] = displs[i - 1] + sizes[i - 1];
	}
}


void InputVector(int *v, int m, int my_rank){
	if (my_rank == 0){
		for (int i = 0; i < m; i++){
			v[i] = rand() % 10;
		}
	}
	MPI_Bcast(v, m, MPI_INT, 0, MPI_COMM_WORLD);
}


void PrintVector(int *v, int m, int my_rank){
	if (my_rank == 0){
		for (int i = 0; i < m; i++)
		printf("%d ", v[i]);
		printf("\n");
	}
}


void InputMatrix(int *matrix, int n, int m, int my_rank, int *sizes, int *displs){
	if (my_rank == 0){
		int *temp = calloc(n * m, sizeof(int));
		for (int i = 0; i < n * m; i++){
			temp[i] = rand() % 10;	
		}
		MPI_Scatterv(temp, sizes, displs, MPI_INT, matrix, sizes[my_rank], MPI_INT, 0, MPI_COMM_WORLD);
		free(temp);
	}
	else
	MPI_Scatterv(NULL, sizes, displs, MPI_INT, matrix, sizes[my_rank], MPI_INT, 0, MPI_COMM_WORLD);
}


void PrintMatrix(int *matrix, int n, int m, int my_rank, int *sizes, int *displs){
	int *temp = calloc(n * m, sizeof(int));
	MPI_Gatherv(matrix, sizes[my_rank], MPI_INT, temp, sizes, displs, MPI_INT, 0, MPI_COMM_WORLD);
	if (my_rank == 0){
		printf("\n");
		for (int i = 0; i < m * n; i++){
			printf("%d ", temp[i]);
			if ((i + 1) % m == 0)
				printf("\n");
		}
		printf("\n");
	}
	free(temp);
}


void Dot(int *v, int *matrix, int* local_ans, int m, int local_part){
	int local_res = 0;
	int loc_i = 0;
	int count = 0;
	for (int i = 0; i < local_part; i++){
		if (i % m == 0 && i != 0){
			loc_i = 0;
			local_ans[count] = local_res;
			local_res = 0;
			count++;
		}
		local_res += v[loc_i] * matrix[i];
		loc_i++;
	}
	local_ans[count] = local_res;

}


void PrintResult(int *local_ans, int n, int m, int my_rank, int comm_sz, int *sizes, int *displs){
	int *temp = calloc(n, sizeof(int));
	int *row_sizes = calloc(comm_sz, sizeof(int));
	int *row_displs = calloc(comm_sz, sizeof(int));
	for (int p = 0; p < comm_sz; p++){
		row_sizes[p] = (int)(sizes[p] / m);
		row_displs[p] = (int)(displs[p] / m);
	}
	MPI_Gatherv(local_ans, (int)(sizes[my_rank] / m), MPI_INT, temp, row_sizes, row_displs, MPI_INT, 0, MPI_COMM_WORLD);
	if (my_rank == 0){
		printf("\n");
		for (int i = 0; i < n; i++){
			printf("%d ", temp[i]);
		}
		printf("\n");
	}
	free(temp);
	free(row_sizes);
	free(row_displs);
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
	vec = calloc(m, sizeof(int));
	
	InputVector(vec, m, my_rank);

	int *matrix;
	matrix = calloc(sizes[my_rank], sizeof(int));

	InputMatrix(matrix, n,  m, my_rank, sizes, displacements);
	PrintMatrix(matrix, n, m, my_rank, sizes, displacements);
	PrintVector(vec, m, my_rank);

	int *local_ans;
	local_ans = calloc((int)(sizes[my_rank] / m), sizeof(int));

	Dot(vec, matrix, local_ans, m, sizes[my_rank]);
	double finish = MPI_Wtime();

	PrintResult(local_ans, n, m, my_rank, comm_sz, sizes, displacements);
	if(my_rank == 0)
		printf("\ntime: %lf", finish - start);

	free(vec);
	free(matrix);
	free(sizes);
	free(displacements);
	free(local_ans);
	
	MPI_Finalize();
	
}
