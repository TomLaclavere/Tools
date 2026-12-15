#include "hadamard.hpp"

#include <cstdio>
#include <starpu.h>

static void hadamard_cpu(void* buffers[], void* cl_arg)
{
    (void)cl_arg;
    const double* __restrict__ a = reinterpret_cast<double*>(STARPU_VECTOR_GET_PTR(buffers[0]));
    const double* __restrict__ b = reinterpret_cast<double*>(STARPU_VECTOR_GET_PTR(buffers[1]));
    double* __restrict__ c       = reinterpret_cast<double*>(STARPU_VECTOR_GET_PTR(buffers[2]));

    std::size_t nx = STARPU_VECTOR_GET_NX(buffers[0]);
#pragma GCC ivdep
    for (std::size_t idx = 0; idx < nx; ++idx)
        c[idx] = a[idx] * b[idx];
}

static starpu_codelet hadamard_cl;

#ifdef HADAMARD_STARPU_WITH_CUDA
// GPU implementation of the same codelet, in hadamard_starpu_cuda.cu
void hadamard_cuda(void* buffers[], void* cl_arg);

// Execution times measured by StarPU (saved in ~/.starpu), used by the dmda scheduler
// to predict on which unit (CPU core or GPU) each task finishes first
static starpu_perfmodel hadamard_model;
#endif

void hadamard_starpu(const double* a, const double* b, double* c, std::size_t n)
{

    starpu_data_handle_t ha, hb, hc;

    // Register
    starpu_vector_data_register(&ha, STARPU_MAIN_RAM, reinterpret_cast<uintptr_t>(const_cast<double*>(a)), n,
                                sizeof(double));
    starpu_vector_data_register(&hb, STARPU_MAIN_RAM, reinterpret_cast<uintptr_t>(const_cast<double*>(b)), n,
                                sizeof(double));
    starpu_vector_data_register(&hc, STARPU_MAIN_RAM, reinterpret_cast<uintptr_t>(c), n, sizeof(double));

    // Partition: one chunk per worker
    const unsigned     nb_chunks = starpu_worker_get_count();
    starpu_data_filter f {};
    f.filter_func = starpu_vector_filter_block;
    f.nchildren   = nb_chunks;

    starpu_data_partition(ha, &f);
    starpu_data_partition(hb, &f);
    starpu_data_partition(hc, &f);

    // One task per chunk: the parent handles cannot be used while partitioned
    for (unsigned i = 0; i < nb_chunks; ++i)
        starpu_task_insert(&hadamard_cl, STARPU_R, starpu_data_get_sub_data(ha, 1, i), STARPU_R,
                           starpu_data_get_sub_data(hb, 1, i), STARPU_W, starpu_data_get_sub_data(hc, 1, i),
                           0);

    // Wait for the tasks and gather the chunks back in main memory
    starpu_data_unpartition(ha, STARPU_MAIN_RAM);
    starpu_data_unpartition(hb, STARPU_MAIN_RAM);
    starpu_data_unpartition(hc, STARPU_MAIN_RAM);

    starpu_data_unregister(ha);
    starpu_data_unregister(hb);
    starpu_data_unregister(hc);
}

void hadamard_starpu_init()
{
    starpu_codelet_init(&hadamard_cl);
    hadamard_cl.cpu_funcs[0] = hadamard_cpu;
    hadamard_cl.nbuffers     = 3;
    hadamard_cl.modes[0]     = STARPU_R;
    hadamard_cl.modes[1]     = STARPU_R;
    hadamard_cl.modes[2]     = STARPU_W;
#ifdef HADAMARD_STARPU_WITH_CUDA
    hadamard_cl.cuda_funcs[0] = hadamard_cuda;
    hadamard_cl.cuda_flags[0] = STARPU_CUDA_ASYNC;
    hadamard_model.type       = STARPU_HISTORY_BASED;
    hadamard_model.symbol     = "hadamard";
    hadamard_cl.model         = &hadamard_model;
#endif

    auto ret = starpu_init(nullptr);
    STARPU_CHECK_RETURN_VALUE(ret, "starpu_init");
}

void hadamard_starpu_shutdown() { starpu_shutdown(); }
