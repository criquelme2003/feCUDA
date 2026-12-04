#include "../../include/core/types.cuh"
#include "../../include/headers.cuh"
#include "../../include/kernels/maxmin_kernels.cuh"
#include "../../include/utils.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <vector>

bool g_verbose = true; // definición del global (extern en utils.cuh)

MaxminResult maxmin(
    TensorResult<__half> &tensor1,
    TensorResult<__half> &tensor2,
    __half thr,
    int order
) {

    if (tensor1.getK() != 1 || tensor2.getK() != 1) {
        printf("Error: maxmin solo acepta tensores 3D (K=1)\n");
        exit(0);
    }

    // GET NECESARY DIMENSIONS
    int B = tensor1.getBatch();
    int M = tensor1.getM();
    int K = tensor1.getN(); // N del tensor1 actúa como K en el kernel
    int N = tensor2.getN();
    int total_elems = B * M * N;
    // Este kernel indexa A/B como buffers densos [B,M,K]/[B,K,N] sin noción de
    // padding (a diferencia de v2/v4). move_to_device(1) copia a device sin
    // redondear M/N a ningún múltiplo, evitando leer offsets de relleno para
    // M no múltiplo de 32.
    tensor1.move_to_device(1);
    tensor2.move_to_device(1);
    __half *d_A = (__half *)tensor1.getData();
    __half *d_B = (__half *)tensor2.getData();
    
    // Configuración de lanzamiento: naive, un hilo por celda de salida (m,n),
    // bloques 32×32, sin shared memory (ver kernel_v1.cu).
    dim3 block(32, 32);

    // ─────────────────────────────────────────────────────────────────────────
    // ORDEN > 1: iterativo con el mismo kernel
    // ─────────────────────────────────────────────────────────────────────────

    LOG(std::cout << "[MAXMIN C++] M: " << M << "B: " << B << std::endl);
    LOG(std::cout << "[MAXMIN C++] ORDER-" << order << std::endl);

    // Buffers iterativos: C_dev_before (= C_prev) y C_dev_after (= C_next)
    __half *C_dev_before, *C_dev_after;
    int *argmax;
    {
        size_t __alloc_bytes = (size_t)total_elems * sizeof(__half);
        CHECK_ALLOC_SIZE_OR_EXIT(__alloc_bytes, "C_dev_before");
        CHECK_CUDA(cudaMalloc(&C_dev_before, __alloc_bytes));
    }
    {
        size_t __alloc_bytes = (size_t)total_elems * sizeof(__half);
        CHECK_ALLOC_SIZE_OR_EXIT(__alloc_bytes, "C_dev_after");
        CHECK_CUDA(cudaMalloc(&C_dev_after, __alloc_bytes));
    }

    {
        size_t __alloc_bytes = (size_t)total_elems * sizeof(int);
        CHECK_ALLOC_SIZE_OR_EXIT(__alloc_bytes, "C_dev_after");
        CHECK_CUDA(cudaMalloc(&argmax, __alloc_bytes));
        CHECK_CUDA(cudaMemset(argmax, -1, __alloc_bytes));
    }
    // C_dev_before arranca como copia de d_A
    CHECK_CUDA(
        cudaMemcpy(C_dev_before, d_A, total_elems * sizeof(__half), cudaMemcpyDeviceToDevice)
    );

    dim3 grid(CEIL_DIV(N, 32), CEIL_DIV(M, 32), B);
    // 0 = ningún paso encontró efectos nuevos (solo efectos directos).
    int effective_order = 0;

    int* d_counter;
    CHECK_CUDA(cudaMalloc(&d_counter, sizeof(int)));

    MaxminResult result;

    for (int s = 0; s < order; s++) {
        CHECK_CUDA(cudaMemset(d_counter, 0, sizeof(int)));

        maxmin_threshold_kernel<<<grid, block>>>(
            C_dev_before, d_B, C_dev_after, argmax, d_counter, thr, B, M, N, K, -1);
        CHECK_CUDA(cudaDeviceSynchronize());
        int h_counter = 0;
        CHECK_CUDA(cudaMemcpy(&h_counter, d_counter, sizeof(int), cudaMemcpyDeviceToHost));

        if (h_counter == 0) {
            LOG(std::cout << "[MAXMIN C++] Convergencia en step " << s + 1 << std::endl);
            break;
        }else{
          LOG(std::cout << "[MAXMIN C++] Efectos encontrados en orden "<< s +1 << " : " << h_counter<< std::endl);
        }

        // Registrar los efectos de este orden (1 entrada por orden con efectos).
        result.effects_per_order.push_back(h_counter);

        effective_order = s + 1;

        std::swap(C_dev_before, C_dev_after);
    }

    CHECK_CUDA(cudaFree(d_counter));
    CHECK_CUDA(cudaFree(C_dev_before));
    CHECK_CUDA(cudaFree(C_dev_after));
    CHECK_CUDA(cudaFree(argmax));

    result.effective_order = effective_order;
    return result;
}
