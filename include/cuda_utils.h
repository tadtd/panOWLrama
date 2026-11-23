/**
 * @file cuda_utils.h
 * @brief CUDA helpers shared by every GPU version: error checks, event timer, device buffers,
 *        launch grids and the optional per-kernel profiler.
 *
 * Authors: Đỗ Tiến Đạt
 * References:
 *   - NVIDIA, "CUDA C++ Programming Guide" and "CUDA Runtime API" (cudaEvent timing, kernel launches).
 */

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

/** @brief Stops the program with a message if a CUDA call fails. */
#define CUDA_CHECK(call)                                                                       \
    do                                                                                         \
    {                                                                                          \
        const cudaError_t pan_err_ = (call);                                                   \
        if (pan_err_ != cudaSuccess)                                                           \
        {                                                                                      \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(pan_err_));                                        \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

namespace pan
{
    // Threads per block of the launches. They do not change results, only the launch shape.
    constexpr int BLOCK_1D = 256;
    constexpr int BLOCK_2D_X = 32;
    constexpr int BLOCK_2D_Y = 8;

    /**
     * @brief Computes the block grid that covers n work items.
     *
     * @param n  number of work items, at least 1
     * @return   grid of ceil(n / BLOCK_1D) blocks
     */
    inline dim3 grid_1d(int n)
    {
        return dim3((n + BLOCK_1D - 1) / BLOCK_1D);
    }

    /**
     * @brief Computes the block grid that covers a w x h image.
     *
     * @param w  image width in pixels, at least 1
     * @param h  image height in pixels, at least 1
     * @return   grid of blocks covering every pixel
     */
    inline dim3 grid_2d(int w, int h)
    {
        return dim3((w + BLOCK_2D_X - 1) / BLOCK_2D_X, (h + BLOCK_2D_Y - 1) / BLOCK_2D_Y);
    }

    /**
     * @brief Returns the work-item index of the calling thread in a 1D launch.
     *
     * @return global thread index
     */
    __device__ inline int thread_1d()
    {
        return blockIdx.x * blockDim.x + threadIdx.x;
    }

    /**
     * @brief Returns the pixel column of the calling thread in a 2D launch.
     *
     * @return global thread x, which can be past the image edge in the last blocks
     */
    __device__ inline int thread_x()
    {
        return blockIdx.x * blockDim.x + threadIdx.x;
    }

    /**
     * @brief Returns the pixel row of the calling thread in a 2D launch.
     *
     * @return global thread y, which can be past the image edge in the last blocks
     */
    __device__ inline int thread_y()
    {
        return blockIdx.y * blockDim.y + threadIdx.y;
    }

    /** @brief Stage timer on the default stream, using a pair of CUDA events. */
    class GpuTimer
    {
    public:
        /** @brief Creates the two events. Needs a working CUDA context. */
        GpuTimer()
        {
            CUDA_CHECK(cudaEventCreate(&start_));
            CUDA_CHECK(cudaEventCreate(&stop_));
        }

        /** @brief Destroys the events. */
        ~GpuTimer()
        {
            cudaEventDestroy(start_);
            cudaEventDestroy(stop_);
        }

        GpuTimer(const GpuTimer &) = delete;
        GpuTimer &operator=(const GpuTimer &) = delete;

        /** @brief Records the start of the measurement in the stream. */
        void start()
        {
            CUDA_CHECK(cudaEventRecord(start_));
        }

        /**
         * @brief Records the end of the measurement and waits until the stream reaches it.
         *
         * @return milliseconds between start() and this call
         */
        double stop()
        {
            CUDA_CHECK(cudaEventRecord(stop_));
            CUDA_CHECK(cudaEventSynchronize(stop_));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
            return ms;
        }

    private:
        cudaEvent_t start_;
        cudaEvent_t stop_;
    };

    /** @brief Device memory that only grows, so timed runs do not pay for allocation. */
    template <typename T>
    class DeviceBuffer
    {
    public:
        DeviceBuffer() = default;

        /** @brief Frees the memory. */
        ~DeviceBuffer()
        {
            if (ptr_)
                cudaFree(ptr_);
        }

        DeviceBuffer(const DeviceBuffer &) = delete;
        DeviceBuffer &operator=(const DeviceBuffer &) = delete;

        /**
         * @brief Makes room for n elements. Contents are lost if the buffer has to grow.
         *
         * @param n  number of elements needed
         */
        void reserve(size_t n)
        {
            if (n <= capacity_)
                return;
            if (ptr_)
                CUDA_CHECK(cudaFree(ptr_));
            CUDA_CHECK(cudaMalloc(&ptr_, n * sizeof(T)));
            capacity_ = n;
        }

        /**
         * @brief Returns the device pointer.
         *
         * @return pointer to the first element, null before the first reserve()
         */
        T *data() const
        {
            return ptr_;
        }

        /**
         * @brief Exchanges the memory of two buffers without copying.
         *
         * @param other  the buffer to exchange with
         */
        void swap(DeviceBuffer &other)
        {
            std::swap(ptr_, other.ptr_);
            std::swap(capacity_, other.capacity_);
        }

    private:
        T *ptr_ = nullptr;
        size_t capacity_ = 0;
    };

    /** @brief One row of the per-kernel profile. */
    struct KernelRow
    {
        std::string stage;
        std::string kernel;
        int calls = 0;
        double ms = 0.0;
        unsigned long long read_bytes = 0;
        unsigned long long write_bytes = 0;
    };

    /** @brief Per-kernel times for one profiling run, written by --kernel-times. */
    struct KernelProfiler
    {
        bool enabled = false;
        std::vector<KernelRow> rows;
        GpuTimer timer;

        /**
         * @brief Adds one call to the row of a kernel in a stage, creating the row on its first call.
         *
         * @param stage        pipeline stage name
         * @param kernel       kernel name
         * @param ms           duration of this call
         * @param read_bytes   bytes the call asks to read
         * @param write_bytes  bytes the call asks to write
         */
        void add(const char *stage, const char *kernel, double ms,
                 unsigned long long read_bytes, unsigned long long write_bytes)
        {
            for (auto &row : rows)
            {
                if (row.stage == stage && row.kernel == kernel)
                {
                    row.calls += 1;
                    row.ms += ms;
                    row.read_bytes += read_bytes;
                    row.write_bytes += write_bytes;
                    return;
                }
            }
            KernelRow row;
            row.stage = stage;
            row.kernel = kernel;
            row.calls = 1;
            row.ms = ms;
            row.read_bytes = read_bytes;
            row.write_bytes = write_bytes;
            rows.push_back(row);
        }
    };

    /**
     * @brief Returns the program's single profiler. It is never destroyed, so its events are
     *        not released after the CUDA runtime has shut down at exit.
     *
     * @return the profiler
     */
    inline KernelProfiler &kernel_profiler()
    {
        static KernelProfiler *profiler = new KernelProfiler();
        return *profiler;
    }

    /**
     * @brief Runs one kernel launch or Thrust call and checks for errors. In a profiling run it
     *        also synchronizes and records the time; otherwise it adds no synchronization.
     *
     * @param stage        pipeline stage name
     * @param kernel       kernel name, or thrust_<call> for a Thrust call
     * @param read_bytes   bytes the call asks to read, by formula
     * @param write_bytes  bytes the call asks to write, by formula
     * @param launch       callable that does the launch
     */
    template <typename F>
    inline void run_kernel(const char *stage, const char *kernel,
                           unsigned long long read_bytes, unsigned long long write_bytes, F launch)
    {
        KernelProfiler &profiler = kernel_profiler();
        if (!profiler.enabled)
        {
            launch();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        profiler.timer.start();
        launch();
        CUDA_CHECK(cudaGetLastError());
        profiler.add(stage, kernel, profiler.timer.stop(), read_bytes, write_bytes);
    }

    /**
     * @brief Copies n elements from a device buffer into a host vector.
     *
     * @param src  device memory
     * @param n    number of elements
     * @param dst  host vector, resized to n
     */
    template <typename T>
    inline void read_back(const T *src, int n, std::vector<T> &dst)
    {
        dst.resize(n);
        if (n > 0)
            CUDA_CHECK(cudaMemcpy(dst.data(), src, static_cast<size_t>(n) * sizeof(T), cudaMemcpyDeviceToHost));
    }

} // namespace pan
