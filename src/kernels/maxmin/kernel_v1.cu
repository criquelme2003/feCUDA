#include <cstdio>
#include <cuda_fp16.h>
#include <float.h>

#define MIN_DIFF 0.01f

// ─────────────────────────────────────────────────────────────────────────────
// maxmin_threshold_kernel — producto max-min con threshold diferencial
//
// Calcula C_out[b,m,n] = max_k  min(A_mat[b,m,k], B_mat[b,k,n])
// y emite las aristas (b,m,k,n) donde la mejora sobre A_mat[b,m,n] supera thr.
//
// Threshold:  k_max - A_mat[b,m,n] > thr
//   • A_mat es C_prev en cada step iterativo.
//   • step 0: A_mat = A_orig → suprime pares con arista directa (semántica paper).
//   • step s>0: A_mat = C_s → suprime pares ya encontrados (unicidad de nivel).
//
// Parámetros nullable (pueden ser nullptr):
//   counter → si nullptr no se emiten aristas
//   argmax  → si nullptr no se guarda el k ganador
//
// Naive (estilo 1_naive.cuh de siboehm/SGEMM_CUDA): un hilo por celda de
// salida (m,n), sin shared memory, loop secuencial sobre k leyendo
// directamente de memoria global. Grid 2D de bloques 32×32; batch en
// blockIdx.z. No requiere buffers padeados (a diferencia de v2/v4): A/B se
// indexan como buffers densos [B,M,K]/[B,K,N].
// ─────────────────────────────────────────────────────────────────────────────
__global__ void maxmin_threshold_kernel(
    const __half *__restrict__ A_mat, // [B,M,K] factor izq. = C_prev
    const __half *__restrict__ B_mat, // [B,K,N] factor der. = B_orig
    __half *__restrict__ C_out,       // [B,M,N] siempre se escribe
    int *__restrict__ argmax,         // nullable — [B,M,N] k ganador
    int *__restrict__ counter,        // nullable — cuenta celdas con efecto > thr
    __half thr,
    int B,
    int M,
    int N,
    int K,
    int batch_id
) {
    const uint n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint m = blockIdx.y * blockDim.y + threadIdx.y;
    const int b = (batch_id >= 0) ? batch_id : (int)blockIdx.z;

    if (m >= (uint)M || n >= (uint)N)
        return;

    __half best_val = __float2half(-FLT_MAX);
    int best_k = 0;

    for (int k = 0; k < K; ++k) {
        __half mi = __hmin(A_mat[b * M * K + m * K + k], B_mat[b * K * N + k * N + n]);
        if (__hgt(mi, best_val)) {
            best_val = mi;
            best_k = k;
        }
    }

    const int out_id = b * M * N + m * N + n;
    C_out[out_id] = best_val;
    if (argmax)
        argmax[out_id] = best_k;
    if (counter && __hgt(__hsub(best_val, A_mat[out_id]), thr))
        atomicAdd(counter, 1);
}
