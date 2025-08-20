#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <math.h>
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
void InputMatrix(int r, int c, int *mat, int my_rank, int local_r,int local_c, int comm_sz)
{
    if (my_rank == 0)
    {
        int proc_per=(int)sqrt(comm_sz);
        int offset=0;
        int pos=0;
        int *temp = calloc (r * c, sizeof(int));
        for (int i = 0; i < r * c; i++)
            temp[i] = rand() % 10;
        for(int i=1;i<comm_sz;i++){
            pos=0;
            offset=(c*(i/proc_per)*local_r + (i%proc_per)*local_c);
            for(int j=0;j<local_r;j++){
                for(int k=0;k<local_c;k++){
                    if((i%proc_per)*local_c+k<c && (i/proc_per)*local_r+j<r){
                        mat[pos++]=temp[offset+j*c+k];
                    }
                    else{
                        mat[pos++]=0;
                    }
                }
            }
            MPI_Send(mat,local_r*local_c,MPI_INT,i,0,MPI_COMM_WORLD);
        }
        pos=0;
        for(int j=0;j<local_r;j++){
            for(int k=0;k<local_c;k++){
                if(k<c && j<r){
                    mat[pos++]=temp[j*c+k];
                }
                else{
                    mat[pos++]=0;
                }
            }
        }
        free(temp);
    }
    else
    {
        MPI_Recv(mat,local_r*local_c,MPI_INT,0,0,MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
}
void PrintDistributedMatrix(int r, int c, int *local_mat, int my_rank, int local_r, int local_c, int comm_sz)
{
    if (my_rank == 0)
    {
        int proc_per=(int)sqrt(comm_sz);
        int* temp_mat = calloc(local_r*local_c,sizeof(int));
        for(int i=0;i<local_r*local_c;i++){
            temp_mat[i]=local_mat[i];
        }
        int pos =0;
        int offset=0;
        int *temp = calloc(r * c, sizeof(int));
        for(int j=0;j<local_r;j++){
            for(int k=0;k<local_c;k++){
                if(k<c && j<r){
                    temp[j*c+k]=local_mat[pos++];
                }
                else{
                    pos++;
                }
            }
        }
        for(int i=1;i<comm_sz;i++){
            MPI_Recv(local_mat,local_r*local_c,MPI_INT,i,0,MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            pos=0;
            offset=(c*(i/proc_per)*local_r + (i%proc_per)*local_c);
            for(int j=0;j<local_r;j++){
                for(int k=0;k<local_c;k++){
                    if((i%proc_per)*local_c+k<c && (i/proc_per)*local_r+j<r){
                        temp[offset+j*c+k]=local_mat[pos++];
                    }
                    else{
                        pos++;
                    }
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
        for(int i=0;i<local_r*local_c;i++){
            local_mat[i]=temp_mat[i];
        }
        free(temp_mat);
    }
    else
        MPI_Send(local_mat,local_c*local_r,MPI_INT,0,0,MPI_COMM_WORLD);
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
void MatVecMult(int *mat, int *vec, int *res, int local_r,int local_c, int r, int c, int my_rank, int comm_sz)
{
    int proc_per=(int)sqrt(comm_sz);
    int offset=(my_rank%proc_per)*local_c;
    for (int i = 0; i < local_r; i++)
    {
        for (int j = 0; j < local_c; j++){
            if((my_rank%proc_per)*local_c+j<c && (my_rank/proc_per)*local_r+i<r){
                res[(my_rank/proc_per)*local_r+i]+=vec[offset+j]*mat[i*local_c+j];
            }
        }
    }
}
void BuildSize(int r, int c, int comm_sz, int* local_r, int* local_c)
{
    *local_r=r / (int)sqrt(comm_sz) + (r%(int)sqrt(comm_sz)!=0);
    *local_c=c / (int)sqrt(comm_sz) + (c%(int)sqrt(comm_sz)!=0);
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

    int local_r;
    int local_c;
    BuildSize(r, c, comm_sz, &local_r,&local_c);


    int *mat = calloc(local_r*local_c, sizeof(int));
    int *vec = calloc(c, sizeof(int));
    InputVector(vec, c, my_rank);
    InputMatrix(r, c, mat, my_rank, local_r,local_c, comm_sz);
    PrintVector(vec, c, my_rank);
    PrintDistributedMatrix(r, c, mat, my_rank, local_r,local_c, comm_sz);
    int *res = calloc(r, sizeof(int));
    MatVecMult(mat, vec, res, local_r,local_c, r,c, my_rank, comm_sz);
    PrintDistributedVector(res, r, my_rank);

    free(mat);
    free(vec);
    free(res);
    MPI_Finalize();
}