#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
void InputDim(int *n, int my_rank)
{
    if (my_rank == 0)
    {
    scanf ("%d", n);
    }
    MPI_Bcast(n, 1, MPI_INT, 0, MPI_COMM_WORLD);
}
void InputVector(int *v, int n, int my_rank)
{
    if (my_rank == 0)
    {
        for (int i = 0; i < n; i++)
        {
            v[i] = rand() % 10;
        }
    }
    MPI_Bcast(v, n, MPI_INT, 0, MPI_COMM_WORLD);
}
void PrintDistributedVector(int *v, int n, int my_rank)
{
    int *temp = calloc(n, sizeof(int));
    MPI_Reduce(v, temp, n, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (my_rank == 0)
    {
        for (int i = 0; i < n; i++)
            printf("%d ", temp[i]);
        printf("\n");
        printf("\n");
    }
    free(temp);
}
void InputMatrix(int r, int c, int *mat, int my_rank, int *sizes, int comm_sz)
{
    if (my_rank == 0)
    {
        int offset=0;
        int pos=0;
        int *temp = calloc (r * c, sizeof(int));
        for (int i = 0; i < r * c; i++)
            temp[i] = rand() % 10;
        for(int i=1;i<comm_sz;i++){
            pos=0;
            offset+=sizes[i-1]/r;
            for(int j=offset;j<r*c;j+=c){
                for(int k=0;k<sizes[i]/r;k++){
                    mat[pos++]=temp[j+k];
                }
            }
            MPI_Send(mat,sizes[i],MPI_INT,i,0,MPI_COMM_WORLD);
        }
        pos=0;
        for(int j=0;j<r*c;j+=c){
            for(int k=0;k<sizes[0]/r;k++){
                mat[pos++]=temp[j+k];
            }
        }
        free(temp);
    }
    else
    {
        MPI_Recv(mat,sizes[my_rank],MPI_INT,0,0,MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
}
void PrintDistributedMatrix(int r, int c, int *local_mat, int my_rank, int *sizes, int comm_sz)
{
    if (my_rank == 0)
    {
        int* temp_mat = calloc(sizes[0],sizeof(int));
        for(int i=0;i<sizes[0];i++){
            temp_mat[i]=local_mat[i];
        }
        int pos =0;
        int offset=0;
        int *temp = calloc(r * c, sizeof(int));
        for(int j=offset;j<r*c;j+=c){
            for(int k=0;k<sizes[0]/r;k++){
                temp[j+k]=local_mat[pos++];
            }
        }
        for(int i=1;i<comm_sz;i++){
            MPI_Recv(local_mat,sizes[i],MPI_INT,i,0,MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            pos=0;
            offset+=sizes[i-1]/r;
            for(int j=offset;j<r*c;j+=c){
                for(int k=0;k<sizes[i]/r;k++){
                    temp[j+k]=local_mat[pos++];
                }
            }
        }
        for (int i = 0; i < r; i++)
        {
            for (int j = 0; j < c; j++)
                printf("%d ", temp[i * c + j]);
            printf("\n");
        }
        printf("\n");
        free(temp);
        for(int i=0;i<sizes[0];i++){
            local_mat[i]=temp_mat[i];
        }
        free(temp_mat);
    }
    else
        MPI_Send(local_mat,sizes[my_rank],MPI_INT,0,0,MPI_COMM_WORLD);
}
void PrintVector(int *v, int n, int my_rank)
{
    if(my_rank == 0)
    {
        for (int i = 0; i < n; i++)
            printf("%d ", v[i]);
        printf("\n");
        printf("\n");
    }
}
void MatVecMult(int *mat, int *vec, int *res, int local_c, int r, int c, int my_rank, int *sizes)
{
    int offset=0;
    for(int i=0;i<my_rank;i++){
        offset+=sizes[i]/r;
    }
    for (int j = 0; j < local_c; j++)
    {
        for (int i = 0; i < r; i++){
            res[i] += vec[offset+j]*mat[j+i*local_c];
        }
    }
}
void BuildSize(int r, int c, int comm_sz, int *sizes)
{
    for (int i = 0; i < comm_sz; i++)
    {
        sizes[i] = c / comm_sz;
        if (i < c % comm_sz)
            sizes[i]++;
        sizes[i] *= r;
    }
}
int main()
{
    int comm_sz;
    int my_rank;

    MPI_Init(NULL, NULL);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    int r, c;
    InputDim(&r, my_rank);
    InputDim(&c, my_rank);

    int *sizes_mat = calloc(comm_sz, sizeof(int));
    BuildSize(r, c, comm_sz, sizes_mat);


    int *mat = calloc(sizes_mat[my_rank], sizeof(int));
    int *vec = calloc(c, sizeof(int));
    InputVector(vec, c, my_rank);
    InputMatrix(r, c, mat, my_rank, sizes_mat, comm_sz);
    PrintVector(vec, c, my_rank);
    PrintDistributedMatrix(r, c, mat, my_rank, sizes_mat, comm_sz);
    int *res = calloc(r, sizeof(int));
    MatVecMult(mat, vec, res, sizes_mat[my_rank]/r, r,c, my_rank, sizes_mat);
    PrintDistributedVector(res, r, my_rank);

    free(sizes_mat);
    free(mat);
    free(vec);
    free(res);
    MPI_Finalize();
}