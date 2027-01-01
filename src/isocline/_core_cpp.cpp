// Isocline native kernels: C ABI, C++17, OpenMP, 64-bit indexing. Every kernel gives the same bits for any number of threads.
//   sums over cells     accumulate_csr_chunk_c, csr_accum_disp_tile_*
//   scale of the input  umi_rows_c
//   cell states         csr_donor_moments_*, csr_scaled_* (chart); law_cloud_c, law_turn_c, law_nearby_c, law_pursue_c, law_gaps_c, law_sides_c, law_place_c, law_between_c, law_strays_c (cuts)
//   the test itself     the other law_*_c (described where they begin)
#if !defined(_WIN32) && !defined(_REENTRANT)
#define _REENTRANT 1
#endif
#include <cfloat>
#include <cmath>
#include <math.h>
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>
#include <memory>
#include <functional>
#include <mutex>
#include <type_traits>
#include <algorithm>
#include <atomic>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#include <sched.h>
#endif
#if !defined(_WIN32)
#include <cerrno>
#include <pthread.h>
#include <unistd.h>
#endif
#include <cstdio>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef _OPENMP
#include <thread>
#include <condition_variable>
#include <exception>
#endif

namespace iso_rt {
static std::atomic<int> g_thread_override{0};

static inline int detect_cpu_quota() {
    int limit = 256;
#if defined(__linux__)
    {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
            const int aff = CPU_COUNT(&mask);
            if (aff >= 1 && aff < limit) limit = aff;
        }
    }
    // Check cgroup v2 (`cpu.max`) for current cgroup path and root `/sys/fs/cgroup/cpu.max`.
    auto read_cgv2 = [](const char* path) -> int {
        FILE* f = std::fopen(path, "r");
        if (!f) return 0;
        char qbuf[64] = {};
        long long period = 0;
        int n = std::fscanf(f, "%63s %lld", qbuf, &period);
        std::fclose(f);
        if (n == 2 && std::strcmp(qbuf, "max") != 0 && period > 0) {
            char* end = nullptr;
            long long quota = std::strtoll(qbuf, &end, 10);
            if (end && end != qbuf && quota > 0) {
                return std::max(1, (int)((quota + period - 1) / period));
            }
        }
        return 0;
    };
    if (FILE* pf = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), pf)) {
            if (std::strncmp(line, "0::", 3) == 0) {
                size_t len = std::strlen(line);
                while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
                std::string p = std::string("/sys/fs/cgroup") + (line + 3) + "/cpu.max";
                const int cg = read_cgv2(p.c_str());
                if (cg >= 1 && cg < limit) limit = cg;
                break;
            }
        }
        std::fclose(pf);
    }
    {
        const int cg = read_cgv2("/sys/fs/cgroup/cpu.max");
        if (cg >= 1 && cg < limit) limit = cg;
    }
    // Check cgroup v1 (`cpu.cfs_quota_us` / `cpu.cfs_period_us`).
    {
        FILE* fq = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");
        FILE* fp = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
        if (fq && fp) {
            long long quota = -1, period = -1;
            if (std::fscanf(fq, "%lld", &quota) == 1 && std::fscanf(fp, "%lld", &period) == 1 && quota > 0 && period > 0) {
                const int cg = std::max(1, (int)((quota + period - 1) / period));
                if (cg < limit) limit = cg;
            }
        }
        if (fq) std::fclose(fq);
        if (fp) std::fclose(fp);
    }
#endif
#ifdef _OPENMP
    const int hw = omp_get_num_procs();
#else
    const int hw = (int)std::thread::hardware_concurrency();
#endif
    if (hw >= 1 && hw < limit) limit = hw;
    return limit >= 1 ? limit : 1;
}

static inline int env_omp_threads() {
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        char* end = nullptr;
        long v = std::strtol(env, &end, 10);
        if (end && end != env && v >= 1) return (int)std::min<long>(v, 256);
    }
    return 0;
}

// Threads for native calls made by one calling thread: where several fit side by side, each gets its share. No process-wide setting changes, and it ends with the caller.
static thread_local int t_thread_share = 0;

static inline int active_workers() {
    if (t_thread_share >= 1) return t_thread_share;
    const int ov = g_thread_override.load(std::memory_order_relaxed);
    if (ov >= 1) return std::min(ov, 256);
    const int quota = detect_cpu_quota();
    const int env_n = env_omp_threads();
    if (env_n >= 1) return std::min(env_n, quota);
#ifdef _OPENMP
    const int omp_m = omp_get_max_threads();
    return std::max(1, std::min(quota, omp_m >= 1 ? omp_m : quota));
#else
    return quota;
#endif
}

static inline void sync_openmp_default() {
#ifdef _OPENMP
    const int w = active_workers();
    if (omp_get_max_threads() != w) omp_set_num_threads(w);
#endif
}
}  // namespace iso_rt

#ifndef _OPENMP
namespace law_mt {
static inline int workers() { return iso_rt::active_workers(); }

// Persistent C++17 worker pool for non-OpenMP builds (macOS Apple Clang / Windows / POSIX):
// eliminates per-call OS thread spawn/join overhead, shuts down cleanly at process exit,
// guards against nested re-entrant dispatch and POSIX fork(), and propagates worker exceptions.
class PersistentPool {
    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> threads_;
    std::function<void(int)> task_;
    std::exception_ptr first_exc_;
    int active_nt_ = 1;
    uint64_t gen_ = 0;
    int pending_ = 0;
    bool stop_ = false;
#if !defined(_WIN32)
    pid_t owner_pid_ = getpid();
#endif

public:
    static bool& in_pool_flag() {
        static thread_local bool in_pool = false;
        return in_pool;
    }

#if !defined(_WIN32)
    bool is_owner_pid() const { return owner_pid_ == getpid(); }
    void lock_for_fork() {
        dispatch_mtx_.lock();
        mtx_.lock();
    }
    void unlock_after_fork() {
        mtx_.unlock();
        dispatch_mtx_.unlock();
    }
    bool try_lock_dispatch() { return dispatch_mtx_.try_lock(); }
    void unlock_dispatch() { dispatch_mtx_.unlock(); }
#endif

private:

    struct InPoolGuard {
        bool& flag;
        bool prev;
        explicit InPoolGuard(bool& f) : flag(f), prev(f) { flag = true; }
        ~InPoolGuard() { flag = prev; }
    };

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            std::function<void(int)> fn;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                if (tid < active_nt_) fn = task_;
            }
            if (fn) {
                struct DoneGuard {
                    PersistentPool* self;
                    ~DoneGuard() {
                        std::lock_guard<std::mutex> lk(self->mtx_);
                        if (--self->pending_ == 0) self->cv_done_.notify_one();
                    }
                } done_guard{this};
                InPoolGuard pool_guard(in_pool_flag());
                try {
                    fn(tid);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (!first_exc_) first_exc_ = std::current_exception();
                }
            }
        }
    }

public:
    ~PersistentPool() {
#if !defined(_WIN32)
        if (owner_pid_ != getpid()) return;
#endif
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    void run(int nt, std::function<void(int)> fn) {
        if (nt <= 1 || in_pool_flag()) {
            fn(0);
            return;
        }
        std::lock_guard<std::mutex> dlk(dispatch_mtx_);
        const int need_workers = nt - 1;
        while ((int)threads_.size() < need_workers) {
            const int tid = (int)threads_.size() + 1;
            threads_.emplace_back(&PersistentPool::worker_loop, this, tid);
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            task_ = fn;
            first_exc_ = nullptr;
            active_nt_ = nt;
            pending_ = need_workers;
            ++gen_;
        }
        cv_work_.notify_all();
        std::exception_ptr caller_exc;
        std::exception_ptr worker_exc;
        {
            struct WaitGuard {
                PersistentPool* self;
                std::exception_ptr* worker_exc_out;
                ~WaitGuard() {
                    std::unique_lock<std::mutex> lk(self->mtx_);
                    self->cv_done_.wait(lk, [&]() { return self->pending_ == 0; });
                    self->task_ = nullptr;
                    *worker_exc_out = self->first_exc_;
                    self->first_exc_ = nullptr;
                }
            } wait_guard{this, &worker_exc};
            InPoolGuard pool_guard(in_pool_flag());
            try {
                fn(0);
            } catch (...) {
                caller_exc = std::current_exception();
            }
        }
        if (caller_exc) std::rethrow_exception(caller_exc);
        if (worker_exc) std::rethrow_exception(worker_exc);
    }
};

#if !defined(_WIN32)
static pthread_mutex_t g_pool_init_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_pool_atfork_once = PTHREAD_ONCE_INIT;
static PersistentPool* g_pool = nullptr;

static void atfork_prepare() {
    pthread_mutex_lock(&g_pool_init_mtx);
    if (g_pool) g_pool->lock_for_fork();
}
static void atfork_parent() {
    if (g_pool) g_pool->unlock_after_fork();
    pthread_mutex_unlock(&g_pool_init_mtx);
}
static void atfork_child() {
    g_pool = nullptr;
    PersistentPool::in_pool_flag() = false;
    pthread_mutex_unlock(&g_pool_init_mtx);
}
static void atexit_teardown() {
    pthread_mutex_lock(&g_pool_init_mtx);
    PersistentPool* p = g_pool;
    if (p && p->is_owner_pid()) {
        if (p->try_lock_dispatch()) {
            g_pool = nullptr;
            p->unlock_dispatch();
            pthread_mutex_unlock(&g_pool_init_mtx);
            delete p;
            return;
        }
    }
    pthread_mutex_unlock(&g_pool_init_mtx);
}
static void register_pool_hooks() {
    pthread_atfork(atfork_prepare, atfork_parent, atfork_child);
    std::atexit(atexit_teardown);
}
static inline PersistentPool& global_pool() {
    pthread_once(&g_pool_atfork_once, register_pool_hooks);
    pthread_mutex_lock(&g_pool_init_mtx);
    if (!g_pool || !g_pool->is_owner_pid()) {
        g_pool = new PersistentPool();
    }
    PersistentPool* p = g_pool;
    pthread_mutex_unlock(&g_pool_init_mtx);
    return *p;
}
#else
static inline PersistentPool& global_pool() {
    static PersistentPool pool;
    return pool;
}
#endif

template <typename WorkerFn>
static inline void run_chunks(int64_t total, int64_t grain, WorkerFn&& worker) {
    if (total <= 0) return;
    const int64_t g = grain > 0 ? grain : 1;
    const int nt = PersistentPool::in_pool_flag() ? 1 : (int)std::min<int64_t>((int64_t)workers(), (total + g - 1) / g);
    if (nt <= 1) { worker(0, total); return; }
    std::atomic<int64_t> cursor{0};
    global_pool().run(nt, [&](int) {
        for (;;) {
            const int64_t lo = cursor.fetch_add(g, std::memory_order_relaxed);
            if (lo >= total) break;
            worker(lo, std::min(lo + g, total));
        }
    });
}
template <typename ThreadFn>
static inline void run_workers(int64_t total, int64_t grain, ThreadFn&& fn) {
    if (total <= 0) return;
    const int64_t g = grain > 0 ? grain : 1;
    const int nt = PersistentPool::in_pool_flag() ? 1 : (int)std::min<int64_t>((int64_t)workers(), (total + g - 1) / g);
    if (nt <= 1) {
        fn(0, 1, [&](auto&& body) { body(0, total); });
        return;
    }
    std::atomic<int64_t> cursor{0};
    global_pool().run(nt, [&](int tid) {
        fn(tid, nt, [&](auto&& body) {
            for (;;) {
                const int64_t lo = cursor.fetch_add(g, std::memory_order_relaxed);
                if (lo >= total) break;
                body(lo, std::min(lo + g, total));
            }
        });
    });
}
template <typename ThreadFn>
static inline void run_workers_static(int64_t total, ThreadFn&& fn) {
    if (total <= 0) return;
    const int nt = PersistentPool::in_pool_flag() ? 1 : (int)std::min<int64_t>((int64_t)workers(), total);
    if (nt <= 1) {
        fn(0, 1, [&](auto&& body) { body(0, total); });
        return;
    }
    global_pool().run(nt, [&](int tid) {
        const int64_t base = total / nt, rem = total % nt;
        const int64_t lo = (int64_t)tid * base + std::min<int64_t>(tid, rem);
        const int64_t hi = lo + base + (tid < rem ? 1 : 0);
        fn(tid, nt, [&](auto&& body) { if (lo < hi) body(lo, hi); });
    });
}
}  // namespace law_mt
#endif

#ifndef ISOCLINE_RESTRICT
#if defined(_MSC_VER)
#define ISOCLINE_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define ISOCLINE_RESTRICT __restrict__
#else
#define ISOCLINE_RESTRICT
#endif
#endif

#ifndef ISOCLINE_API
#ifdef _WIN32
#define ISOCLINE_API __declspec(dllexport)
#else
#define ISOCLINE_API
#endif
#endif

namespace {

inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}

template <typename TData, typename TIdx>
void accumulate_csr_chunk_impl(
    int64_t n_chunk, int K, int D, int64_t G,
    const TData* data, const TIdx* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum,
    double* C_out, double* L_out, double* S2_out, double* T3_out, int64_t* cnt_out,
    double* ell_chunk_out, int64_t* fractional_out,  // per cell: total, number of values that are not whole
    int64_t* bad_nonfinite_out, int64_t* bad_negative_out
) {
    int64_t KD = (int64_t)K * (int64_t)D;
    int64_t bad_nf = 0, bad_neg = 0;
    const double int_tol = (sizeof(TData) <= 4) ? 1e-4 : 1e-5;
    #pragma omp parallel for schedule(static) reduction(+:bad_nf,bad_neg) num_threads(iso_rt::active_workers())
    for (int64_t c = 0; c < n_chunk; ++c) {
        double ec = 0.0;
        int64_t part = 0;
        for (int64_t pos = indptr[c]; pos < indptr[c + 1]; ++pos) {
            const double v = (double)data[pos];
            if (!std::isfinite(v)) { bad_nf += 1; continue; }
            if (v < -1e-9) { bad_neg += 1; continue; }
            ec += v;
            part += std::abs(v - std::nearbyint(v)) > int_tol * std::max(1.0, v);
        }
        ell_chunk_out[c] = ec;
        fractional_out[c] = part;
    }
    *bad_nonfinite_out += bad_nf;
    *bad_negative_out += bad_neg;
    if (bad_nf > 0 || bad_neg > 0) return;

    // 2-pass CSR bucket sort (exact O(n_chunk + KD), zero vector doubling reallocations!)
    std::vector<int64_t> b_ptr((size_t)KD + 1, 0);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) b_ptr[(size_t)k * (size_t)D + (size_t)d + 1]++;
    }
    for (int64_t b = 0; b < KD; ++b) b_ptr[(size_t)b + 1] += b_ptr[(size_t)b];
    std::vector<int64_t> b_cells((size_t)b_ptr[(size_t)KD]);
    std::vector<int64_t> b_cur(b_ptr.begin(), b_ptr.begin() + (size_t)KD);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) {
            size_t b = (size_t)k * (size_t)D + (size_t)d;
            b_cells[(size_t)b_cur[b]++] = c;
        }
    }

    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int64_t b = 0; b < KD; ++b) {
        int64_t cs = b_ptr[(size_t)b], ce = b_ptr[(size_t)b + 1];
        if (cs == ce) continue;
        double Ld = 0.0, S2d = 0.0, T3d = 0.0;
        double* c_ptr = C_out + (size_t)b * (size_t)G;
        for (int64_t ii = cs; ii < ce; ++ii) {
            int64_t c = b_cells[(size_t)ii];
            double ec = ell_chunk_out[c];
            Ld += ec;
            S2d += ec * ec;
            T3d += ec * ec * ec;
            int64_t start = indptr[c], end = indptr[c + 1];
            for (int64_t pos = start; pos < end; ++pos) {
                int64_t g = (int64_t)indices[pos];
                if (g >= 0 && g < G) c_ptr[g] += (double)data[pos];
            }
        }
        L_out[b] += Ld;
        S2_out[b] += S2d;
        T3_out[b] += T3d;
        cnt_out[b] += (ce - cs);
    }
}

} // namespace



// =========================================================================
// Zero-copy float32/float64 CSR donor moments + scaled matvec + 64-block deterministic transpose
// (All accumulators strictly IEEE-754 double; zero full-CSR float64 copies; 1/4/8-thread bit-identical!)
// =========================================================================
template <typename TData, typename TIdx>
static inline void csr_donor_moments_impl(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const TIdx* indices, const TData* data,
    const int32_t* d_map_row,  // -1 if row excluded, else 0..D_act-1
    const double* inv_L,
    const double* w_row,
    const double* wt_row,
    double* mu_out,            // (D_act, n_cols) zero-initialized
    double* sq_w_out,          // (D_act, n_cols) zero-initialized
    double* sq_wt_out          // (D_act, n_cols) zero-initialized
) {
    // Fixed 64-block deterministic reduction -> thread-count invariant!
    // Even better: parallelize across donors d in 0..D_act-1? When D_act is small (6..24),
    // fixed 64 row-blocks is fast AND thread-invariant, or parallelize by donor when D_act >= 8!
    // To bound temp RAM strictly <= ~20 MB even for huge D_act, parallelize over D_act donors directly
    // (each donor owns disjoint rows of mu_out/sq_w_out/sq_wt_out -> ZERO temp buffer, 0.0 MB RAM, bit-exact across 1/4/8t!).
    std::vector<std::vector<int64_t>> d_rows(static_cast<size_t>(D_act));
    for (int64_t i = 0; i < n_rows; ++i) {
        int32_t dm = d_map_row[i];
        if (dm >= 0 && dm < D_act) d_rows[static_cast<size_t>(dm)].push_back(i);
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int64_t d = 0; d < D_act; ++d) {
        double* mu_d = mu_out + d * n_cols;
        double* sw_d = sq_w_out + d * n_cols;
        double* swt_d = sq_wt_out + d * n_cols;
        const auto& rows = d_rows[static_cast<size_t>(d)];
        for (int64_t i : rows) {
            const double inv = inv_L[i];
            const double wi = w_row[i];
            const double wti = wt_row[i];
            const int64_t a = indptr[i], b = indptr[i + 1];
            for (int64_t p = a; p < b; ++p) {
                const int64_t j = static_cast<int64_t>(indices[p]);
                const double v = static_cast<double>(data[p]) * inv;
                const double v2 = v * v;
                mu_d[j] += wi * v;
                sw_d[j] += wi * v2;
                swt_d[j] += wti * v2;
            }
        }
    }
#else
    law_mt::run_chunks(D_act, 1, [&](int64_t _mt_lo, int64_t _mt_hi) {
        for (int64_t d = _mt_lo; d < _mt_hi; ++d) {
            double* mu_d = mu_out + d * n_cols;
            double* sw_d = sq_w_out + d * n_cols;
            double* swt_d = sq_wt_out + d * n_cols;
            const auto& rows = d_rows[static_cast<size_t>(d)];
            for (int64_t i : rows) {
                const double inv = inv_L[i];
                const double wi = w_row[i];
                const double wti = wt_row[i];
                const int64_t a = indptr[i], b = indptr[i + 1];
                for (int64_t p = a; p < b; ++p) {
                    const int64_t j = static_cast<int64_t>(indices[p]);
                    const double v = static_cast<double>(data[p]) * inv;
                    const double v2 = v * v;
                    mu_d[j] += wi * v;
                    sw_d[j] += wi * v2;
                    swt_d[j] += wti * v2;
                }
            }
        }
    });
#endif
}

extern "C" {

// ---------------------------------------------------------------------------
// Sums over the cells of every donor and state: counts, sizes, their squares and cubes, number of cells
// dtype_data: 0=float64, 1=float32, 2=int32, 3=int64
// dtype_idx:  0=int32,   1=int64
// ---------------------------------------------------------------------------
ISOCLINE_API void accumulate_csr_chunk_c(
    int64_t n_chunk, int K, int D, int64_t G,
    int dtype_data, int dtype_idx,
    const void* data, const void* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum,
    double* C_out, double* L_out, double* S2_out, double* T3_out, int64_t* cnt_out,
    double* ell_chunk_out, int64_t* fractional_out,
    int64_t* bad_nonfinite_out, int64_t* bad_negative_out
) {
    #define DISPATCH_ACC(TD, TI) accumulate_csr_chunk_impl<TD, TI>( \
        n_chunk, K, D, G, (const TD*)data, (const TI*)indices, indptr, donor, stratum, \
        C_out, L_out, S2_out, T3_out, cnt_out, ell_chunk_out, fractional_out, bad_nonfinite_out, bad_negative_out)
    if (dtype_idx == 0) {
        if (dtype_data == 0) DISPATCH_ACC(double, int32_t);
        else if (dtype_data == 1) DISPATCH_ACC(float, int32_t);
        else if (dtype_data == 2) DISPATCH_ACC(int32_t, int32_t);
        else DISPATCH_ACC(int64_t, int32_t);
    } else {
        if (dtype_data == 0) DISPATCH_ACC(double, int64_t);
        else if (dtype_data == 1) DISPATCH_ACC(float, int64_t);
        else if (dtype_data == 2) DISPATCH_ACC(int32_t, int64_t);
        else DISPATCH_ACC(int64_t, int64_t);
    }
    #undef DISPATCH_ACC
}


// =========================================================================
// Kernels for cell states
// =========================================================================

ISOCLINE_API void csr_donor_moments_f32_i32_c(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const int32_t* indices, const float* data,
    const int32_t* d_map_row, const double* inv_L, const double* w_row, const double* wt_row,
    double* mu_out, double* sq_w_out, double* sq_wt_out
) {
    csr_donor_moments_impl<float, int32_t>(n_rows, n_cols, D_act, indptr, indices, data, d_map_row, inv_L, w_row, wt_row, mu_out, sq_w_out, sq_wt_out);
}
ISOCLINE_API void csr_donor_moments_f64_i32_c(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const int32_t* indices, const double* data,
    const int32_t* d_map_row, const double* inv_L, const double* w_row, const double* wt_row,
    double* mu_out, double* sq_w_out, double* sq_wt_out
) {
    csr_donor_moments_impl<double, int32_t>(n_rows, n_cols, D_act, indptr, indices, data, d_map_row, inv_L, w_row, wt_row, mu_out, sq_w_out, sq_wt_out);
}
ISOCLINE_API void csr_donor_moments_f32_i64_c(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const int64_t* indices, const float* data,
    const int32_t* d_map_row, const double* inv_L, const double* w_row, const double* wt_row,
    double* mu_out, double* sq_w_out, double* sq_wt_out
) {
    csr_donor_moments_impl<float, int64_t>(n_rows, n_cols, D_act, indptr, indices, data, d_map_row, inv_L, w_row, wt_row, mu_out, sq_w_out, sq_wt_out);
}

ISOCLINE_API void csr_donor_moments_f64_i64_c(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const int64_t* indices, const double* data,
    const int32_t* d_map_row, const double* inv_L, const double* w_row, const double* wt_row,
    double* mu_out, double* sq_w_out, double* sq_wt_out
) {
    csr_donor_moments_impl<double, int64_t>(n_rows, n_cols, D_act, indptr, indices, data, d_map_row, inv_L, w_row, wt_row, mu_out, sq_w_out, sq_wt_out);
}



}  // extern "C"

// ---------------------------------------------------------------------------
// Zero-copy donor-parallel OpenMP stratum-tiled dispersion moments accumulator:
// For cells with local_k[i] in [0, B_k), accumulates:
//   sum_y2_out[(lk * D + d) * G + g] += Y[i, g]^2
//   sum_ye_out[(lk * D + d) * G + g] += Y[i, g] * ell[i]
// Strictly donor-parallel via pre-bucketed CSR row lists -> ZERO thread-local (B_k, D, G) copies,
// 100% bit-exact 1t/4t/8t/16t parity, and bit-identical to fused Pass-2 accumulation!
// ---------------------------------------------------------------------------
template <typename TData, typename TIdx>
static void csr_accum_disp_tile_impl(
    int64_t N, int64_t G, int B_k, int D,
    const TData* ISOCLINE_RESTRICT data,
    const TIdx* ISOCLINE_RESTRICT indices,
    const int64_t* ISOCLINE_RESTRICT indptr,
    const int32_t* ISOCLINE_RESTRICT donor_idx,
    const int32_t* ISOCLINE_RESTRICT local_k,
    const double* ISOCLINE_RESTRICT ell,
    const uint8_t* ISOCLINE_RESTRICT valid_kd,
    double* ISOCLINE_RESTRICT sum_y2_out,
    double* ISOCLINE_RESTRICT sum_ye_out
) {
    std::vector<int64_t> d_ptr((size_t)D + 1, 0);
    for (int64_t i = 0; i < N; ++i) {
        int lk = (int)local_k[i];
        if (lk < 0 || lk >= B_k) continue;
        int d = (int)donor_idx[i];
        if (d >= 0 && d < D && valid_kd[(size_t)lk * (size_t)D + (size_t)d]) {
            d_ptr[(size_t)d + 1]++;
        }
    }
    for (int d = 0; d < D; ++d) d_ptr[(size_t)d + 1] += d_ptr[(size_t)d];
    std::vector<int64_t> d_rows((size_t)d_ptr[(size_t)D]);
    std::vector<int64_t> d_cur(d_ptr.begin(), d_ptr.begin() + (size_t)D);
    for (int64_t i = 0; i < N; ++i) {
        int lk = (int)local_k[i];
        if (lk < 0 || lk >= B_k) continue;
        int d = (int)donor_idx[i];
        if (d >= 0 && d < D && valid_kd[(size_t)lk * (size_t)D + (size_t)d]) {
            d_rows[(size_t)(d_cur[(size_t)d]++)] = i;
        }
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int d = 0; d < D; ++d) {
        int64_t r0 = d_ptr[(size_t)d], r1 = d_ptr[(size_t)d + 1];
        for (int64_t rr = r0; rr < r1; ++rr) {
            int64_t i = d_rows[(size_t)rr];
            int lk = (int)local_k[i];
            double ei = ell[i];
            size_t base = ((size_t)lk * (size_t)D + (size_t)d) * (size_t)G;
            double* y2_row = sum_y2_out + base;
            double* ye_row = sum_ye_out + base;
            int64_t p0 = indptr[i], p1 = indptr[i + 1];
            for (int64_t p = p0; p < p1; ++p) {
                int64_t g = (int64_t)indices[p];
                if (g >= 0 && g < G) {
                    double v = (double)data[p];
                    y2_row[g] += v * v;
                    ye_row[g] += v * ei;
                }
            }
        }
    }
}

extern "C" {
ISOCLINE_API void csr_accum_disp_tile_f32_i32_c(
    int64_t N, int64_t G, int B_k, int D,
    const float* data, const int32_t* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* local_k, const double* ell, const uint8_t* valid_kd,
    double* sum_y2_out, double* sum_ye_out
) { csr_accum_disp_tile_impl<float, int32_t>(N, G, B_k, D, data, indices, indptr, donor_idx, local_k, ell, valid_kd, sum_y2_out, sum_ye_out); }

ISOCLINE_API void csr_accum_disp_tile_f32_i64_c(
    int64_t N, int64_t G, int B_k, int D,
    const float* data, const int64_t* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* local_k, const double* ell, const uint8_t* valid_kd,
    double* sum_y2_out, double* sum_ye_out
) { csr_accum_disp_tile_impl<float, int64_t>(N, G, B_k, D, data, indices, indptr, donor_idx, local_k, ell, valid_kd, sum_y2_out, sum_ye_out); }

ISOCLINE_API void csr_accum_disp_tile_f64_i32_c(
    int64_t N, int64_t G, int B_k, int D,
    const double* data, const int32_t* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* local_k, const double* ell, const uint8_t* valid_kd,
    double* sum_y2_out, double* sum_ye_out
) { csr_accum_disp_tile_impl<double, int32_t>(N, G, B_k, D, data, indices, indptr, donor_idx, local_k, ell, valid_kd, sum_y2_out, sum_ye_out); }

ISOCLINE_API void csr_accum_disp_tile_f64_i64_c(
    int64_t N, int64_t G, int B_k, int D,
    const double* data, const int64_t* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* local_k, const double* ell, const uint8_t* valid_kd,
    double* sum_y2_out, double* sum_ye_out
) { csr_accum_disp_tile_impl<double, int64_t>(N, G, B_k, D, data, indices, indptr, donor_idx, local_k, ell, valid_kd, sum_y2_out, sum_ye_out); }
}

// The native row certificate and conditional score mirror NumPy operations
// with one rounding per product and add. Do not change contraction in the
// original likelihood kernels above, including on ARM where FMA is standard.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

// Each row owns a disjoint segment.  NumPy computes expm1 on the same float64
// data as the scalar reference.  Sorting the scratch copy never reorders CSR.
extern "C" ISOCLINE_API void umi_rows_c(
    int64_t n, const int64_t* ptr, const double* z, double* scratch,
    double* steps, double* fractions, float* counts,
    double gap_rel, double gap_floor, double cap, double atol, double rtol
) {
    if (n <= 0) return;
    const int64_t origin = ptr[0];
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t i = 0; i < n; ++i) {
        const int64_t a = ptr[i] - origin, b = ptr[i+1] - origin;
        if (a >= b) {
            if (scratch) steps[i] = 0.;
            if (fractions) fractions[i] = 0.;
            continue;
        }
        if (scratch) {
            double* v = scratch + a;
            // Multiplicity never changes a positive adjacent gap. Keep distinct
            // values while their linear lookup costs no more than a sort;
            // revert to sorting every value if the row is nearly continuous.
            int64_t logn = 0;
            for (int64_t w = b-a; w; w >>= 1) ++logn;
            int64_t len = 0;
            for (int64_t j = a; j < b; ++j) {
                if (std::find(v, v+len, z[j]) != v+len) continue;
                if (len >= logn) {
                    std::copy(z+a, z+b, v);
                    len = b-a;
                    break;
                }
                v[len++] = z[j];
            }
            std::sort(v, v+len);
            double s = v[0];
            if (s <= 0.) {
                steps[i] = 0.;
            } else {
                for (int64_t j = 1; j < len; ++j) {
                    double ds = v[j] - v[j-1];
                    if (ds > gap_rel * std::max(v[j-1], gap_floor)) s = std::min(s, ds);
                }
                steps[i] = s;
            }
        }
        const double step = steps[i];
        if (fractions) {
            int64_t ok = 0;
            if (step > 0.) {
                for (int64_t j = a; j < b; ++j) {
                    double q = z[j] / step;
                    const double rounded = std::nearbyint(q);
                    if (counts) counts[j] = (std::isfinite(rounded) && std::abs(rounded) <= static_cast<double>(FLT_MAX))
                        ? static_cast<float>(rounded) : (rounded < 0. ? -FLT_MAX : FLT_MAX);
                    ok += std::abs(q - rounded) < std::min(cap, atol + rtol*std::abs(q));
                }
            } else if (counts) {
                std::fill(counts+a, counts+b, 0.f);
            }
            fractions[i] = static_cast<double>(ok) / (b-a);
        } else if (counts) {
            for (int64_t j = a; j < b; ++j) {
                if (step > 0.) {
                    const double rounded = std::nearbyint(z[j]/step);
                    counts[j] = (std::isfinite(rounded) && std::abs(rounded) <= static_cast<double>(FLT_MAX))
                        ? static_cast<float>(rounded) : (rounded < 0. ? -FLT_MAX : FLT_MAX);
                } else {
                    counts[j] = 0.f;
                }
            }
        }
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif


// ===========================================================================
// Evidence core. A node is one cell state (or an average over states) seen in D donors and G genes; q coefficients are tested (last q columns).
//   law_grid_c      likelihood of every gene on a grid of donor variances, any design; Poisson counts, log-normal donors
//   law_at_c        the same fit at one donor variance per gene
//   law_em_c        two priors learned from all genes: effect size in donor standard deviations; donor variance given abundance
//   law_evidence_c  evidence (expected chi-square of a repeat of the experiment) and the null law of every gene's evidence
//   law_pool_c      null law of one evidence value, averaged over genes
//   law_sum_c       null law of evidence summed over nodes whose noise is correlated, averaged over genes
// Sums over genes are formed in fixed blocks and added in block order: results do not depend on the number of threads.
// ===========================================================================
namespace law {

constexpr int BLOCKS = 64;

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#endif
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
#define LAW_SIMD __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define LAW_SIMD
#endif

// Subnormal numbers (below 1e-308) make some processors a hundred times slower and never matter here: every thread rounds them to zero
// while one of the kernels below runs.
struct ThreadNoSubnormals {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int saved;
    ThreadNoSubnormals() : saved(_mm_getcsr()) { _mm_setcsr(saved | 0x8040u); }
    ~ThreadNoSubnormals() { _mm_setcsr(saved); }
#else
    ThreadNoSubnormals() {}
    ~ThreadNoSubnormals() {}
#endif
};

// exp that compilers vectorise: argument reduction by ln 2, degree-11 polynomial, exponent bits. For x <= 700 (callers see to that; a second bound would keep a branch in
// the loop); relative error below 1e-15.
static inline double vexp(double x) {
    x = x < -700.0 ? -700.0 : x;
    const double t = x * 1.4426950408889634074 + 6755399441055744.0, n = t - 6755399441055744.0;
    const double r = (x - n * 6.93147180369123816490e-01) - n * 1.90821492927058770002e-10;
    double p = 2.5052108385441718775e-8;
    p = p * r + 2.7557319223985890653e-7; p = p * r + 2.7557319223985892511e-6; p = p * r + 2.4801587301587301566e-5;
    p = p * r + 1.9841269841269841253e-4; p = p * r + 1.3888888888888889419e-3; p = p * r + 8.3333333333333332177e-3;
    p = p * r + 4.1666666666666664354e-2; p = p * r + 1.6666666666666665741e-1; p = p * r + 0.5; p = p * r + 1.0; p = p * r + 1.0;
    int64_t i; double y;
    std::memcpy(&i, &t, 8);
    i = (int64_t)((uint64_t)i << 52);
    std::memcpy(&y, &p, 8);
    int64_t j; std::memcpy(&j, &y, 8); j += i; std::memcpy(&y, &j, 8);
    return y;
}

// log for x > 0, also vectorised: exponent bits, and the series of atanh for the rest; relative error below 1e-13.
static inline double vlog(double x) {
    int64_t i; std::memcpy(&i, &x, 8);
    const int64_t k = i - 0x3fe6a09e667f3bcdLL;  // so that the rest lies between sqrt(1/2) and sqrt(2)
    const int64_t e = (int64_t)((uint64_t)k >> 52), n = e - ((e & 0x800) << 1), j = i - (int64_t)((uint64_t)n << 52);
    double y; std::memcpy(&y, &j, 8);
    const int64_t c = n + 0x4338000000000000LL; double d; std::memcpy(&d, &c, 8);  // the integer n as a double
    const double z = (y - 1.0) / (y + 1.0), q = z * z;
    double p = 1.0 / 17.0;
    p = p * q + 1.0 / 15.0; p = p * q + 1.0 / 13.0; p = p * q + 1.0 / 11.0; p = p * q + 1.0 / 9.0; p = p * q + 1.0 / 7.0; p = p * q + 0.2; p = p * q + 1.0 / 3.0; p = p * q + 1.0;
    return (d - 6755399441055744.0) * 6.93147180559945309417e-01 + 2.0 * z * p;
}

// ---------------------------------------------------------------------------
// Fits. Counts of one gene: Poisson, log rate = design + donor effect, donor effects normal with variance E + pc (a log-normal factor per donor; pc: what the donor's
// own cells add). The effects are integrated out by Laplace's method. Coefficients and donor effects u take joint Newton steps; with m = rate at the mode and
// v = 1 / (1 + (E + pc) m) the information of a donor about its log rate is m v. W genes are fitted at once: arrays run over donors, then genes. Each of them stops where
// it would stop alone, and what it gives is taken there: results do not depend on the genes that share its arrays.
// ---------------------------------------------------------------------------
constexpr int W = 8;

#if defined(__GNUC__) || defined(__clang__)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#endif
#define LAW_INLINE static inline __attribute__((always_inline))
#define LAW_MEMBER inline __attribute__((always_inline))
typedef double V __attribute__((vector_size(8 * W)));
typedef int64_t M __attribute__((vector_size(8 * W)));
typedef uint64_t U __attribute__((vector_size(8 * W)));
typedef float V4 __attribute__((vector_size(4 * W)));
typedef double H __attribute__((vector_size(32)));  // four numbers
[[maybe_unused]] LAW_INLINE V get(const float* p) { V4 v; std::memcpy(&v, p, sizeof(V4)); return __builtin_convertvector(v, V); }
LAW_INLINE V all(double a) { V v; for (int i = 0; i < W; ++i) v[i] = a; return v; }
LAW_INLINE M less(V a, V b) { return a < b; }
LAW_INLINE V pick(M m, V a, V b) { return m ? a : b; }
LAW_INLINE V vexp(V x) {  // as for one number
    x = pick(less(x, all(-700.0)), all(-700.0), x);
    const V t = x * 1.4426950408889634074 + 6755399441055744.0, n = t - 6755399441055744.0;
    const V r = (x - n * 6.93147180369123816490e-01) - n * 1.90821492927058770002e-10;
    V p = r * 2.5052108385441718775e-8 + 2.7557319223985890653e-7;
    p = p * r + 2.7557319223985892511e-6; p = p * r + 2.4801587301587301566e-5;
    p = p * r + 1.9841269841269841253e-4; p = p * r + 1.3888888888888889419e-3; p = p * r + 8.3333333333333332177e-3;
    p = p * r + 4.1666666666666664354e-2; p = p * r + 1.6666666666666665741e-1; p = p * r + 0.5; p = p * r + 1.0; p = p * r + 1.0;
    return (V)((U)p + ((U)t << 52));
}
LAW_INLINE V vlog(V x) {
    const M i = (M)x, e = (i - 0x3fe6a09e667f3bcdLL) >> 52, j = (M)((U)i - ((U)e << 52));
    const V y = (V)j, d = (V)(e + 0x4338000000000000LL), z = (y - 1.0) / (y + 1.0), q = z * z;
    V p = q * (1.0 / 17.0) + 1.0 / 15.0;
    p = p * q + 1.0 / 13.0; p = p * q + 1.0 / 11.0; p = p * q + 1.0 / 9.0; p = p * q + 1.0 / 7.0; p = p * q + 0.2; p = p * q + 1.0 / 3.0; p = p * q + 1.0;
    return (d - 6755399441055744.0) * 6.93147180559945309417e-01 + z * p * 2.0;
}
LAW_INLINE V vsqrt(V x) { V r{}; for (int i = 0; i < W; ++i) r[i] = std::sqrt(x[i]); return r; }
#else
#define LAW_INLINE static inline
#define LAW_MEMBER inline
struct V { double a[W]; double& operator[](int i) { return a[i]; } double operator[](int i) const { return a[i]; } };
struct M { bool a[W]; };
struct H { double a[4]; };
LAW_INLINE H operator+(H a, H b) { for (int i = 0; i < 4; ++i) a.a[i] += b.a[i]; return a; }
LAW_INLINE H operator*(double a, H b) { for (int i = 0; i < 4; ++i) b.a[i] *= a; return b; }
[[maybe_unused]] LAW_INLINE V get(const float* p) { V v; for (int i = 0; i < W; ++i) v.a[i] = p[i]; return v; }
LAW_INLINE V all(double a) { V v; for (int i = 0; i < W; ++i) v.a[i] = a; return v; }
#define LAW_OP(o) \
    LAW_INLINE V operator o(V a, V b) { for (int i = 0; i < W; ++i) a.a[i] = a.a[i] o b.a[i]; return a; } \
    LAW_INLINE V operator o(V a, double b) { for (int i = 0; i < W; ++i) a.a[i] = a.a[i] o b; return a; } \
    LAW_INLINE V operator o(double a, V b) { for (int i = 0; i < W; ++i) b.a[i] = a o b.a[i]; return b; }
LAW_OP(+) LAW_OP(-) LAW_OP(*) LAW_OP(/)
#undef LAW_OP
LAW_INLINE V& operator+=(V& a, V b) { return a = a + b; }
LAW_INLINE V& operator-=(V& a, V b) { return a = a - b; }
LAW_INLINE V& operator*=(V& a, V b) { return a = a * b; }
LAW_INLINE V operator-(V a) { return 0.0 - a; }
LAW_INLINE M less(V a, V b) { M m; for (int i = 0; i < W; ++i) m.a[i] = a.a[i] < b.a[i]; return m; }
LAW_INLINE V pick(M m, V a, V b) { for (int i = 0; i < W; ++i) if (m.a[i]) b.a[i] = a.a[i]; return b; }
LAW_INLINE V vexp(V x) { for (int i = 0; i < W; ++i) x.a[i] = vexp(x.a[i]); return x; }
LAW_INLINE V vlog(V x) { for (int i = 0; i < W; ++i) x.a[i] = vlog(x.a[i]); return x; }
LAW_INLINE V vsqrt(V x) { for (int i = 0; i < W; ++i) x.a[i] = std::sqrt(x.a[i]); return x; }
#endif
LAW_INLINE V get(const double* p) { V v; std::memcpy(&v, p, sizeof(V)); return v; }
LAW_INLINE void put(double* p, V v) { std::memcpy(p, &v, sizeof(V)); }
LAW_INLINE V lesser(V a, V b) { return pick(less(a, b), a, b); }
LAW_INLINE V larger(V a, V b) { return pick(less(a, b), b, a); }
LAW_INLINE V vabs(V a) { return larger(a, -a); }
LAW_INLINE V within(V a, double lo, double hi) { return lesser(larger(a, all(lo)), all(hi)); }
[[maybe_unused]] LAW_INLINE double top(V a) { double m = a[0]; for (int i = 1; i < W; ++i) m = m > a[i] ? m : a[i]; return m; }
LAW_INLINE double sum(V a) { double s = a[0]; for (int i = 1; i < W; ++i) s += a[i]; return s; }

struct Vec {  // vectors in plain memory, which need not be aligned
    std::vector<double> a;
    explicit Vec(size_t n) : a(n * W) {}
    LAW_MEMBER V operator[](size_t i) const { return get(&a[i * W]); }
    LAW_MEMBER void set(size_t i, V v) { put(&a[i * W], v); }
    double& at(size_t i, int k) { return a[i * W + k]; }
    double at(size_t i, int k) const { return a[i * W + k]; }
};

// A few vectors by themselves, which compilers keep in registers, or (N = 0) as many as there are in memory: one text for small designs and for any.
template <int N> struct Few {
    V v[N];
    LAW_MEMBER V operator[](size_t i) const { return v[i]; }
    LAW_MEMBER void set(size_t i, V x) { v[i] = x; }
};
template <int N, bool Reg = (N > 0 && N <= 21)> struct Hold {
    typedef Few<N> type;
    LAW_INLINE Few<N> of(const Vec& m) { Few<N> f; for (int i = 0; i < N; ++i) f.v[i] = m[i]; return f; }
    LAW_INLINE void keep(const Few<N>& f, Vec& m) { for (int i = 0; i < N; ++i) m.set(i, f.v[i]); }
};
template <int N> struct Hold<N, false> {
    typedef Vec& type;
    LAW_INLINE Vec& of(Vec& m) { return m; }
    LAW_INLINE void keep(const Vec&, Vec&) {}
};

struct ArenaSlot { void* ptr = nullptr; size_t bytes = 0; bool in_use = false; };
static std::mutex g_arena_mtx;
static ArenaSlot g_arena[8];
struct ArenaCleaner {
    ~ArenaCleaner() {
        std::lock_guard<std::mutex> lk(g_arena_mtx);
        for (int i = 0; i < 8; ++i) {
            if (g_arena[i].ptr && !g_arena[i].in_use) { std::free(g_arena[i].ptr); g_arena[i] = {}; }
        }
    }
};
static ArenaCleaner g_arena_cleaner;
static inline void arena_trim_internal() {
    std::lock_guard<std::mutex> lk(g_arena_mtx);
    for (int i = 0; i < 8; ++i) {
        if (!g_arena[i].in_use && g_arena[i].ptr) {
            std::free(g_arena[i].ptr); g_arena[i].ptr = nullptr; g_arena[i].bytes = 0;
        }
    }
}

static void* arena_acquire(size_t req_bytes) {
    if (req_bytes < ((size_t)16 << 20)) return nullptr;
    std::lock_guard<std::mutex> lk(g_arena_mtx);
    int best = -1;
    for (int i = 0; i < 8; ++i) {
        if (!g_arena[i].in_use && g_arena[i].ptr && g_arena[i].bytes >= req_bytes) {
            if (best < 0 || g_arena[i].bytes < g_arena[best].bytes) best = i;
        }
    }
    if (best >= 0) { g_arena[best].in_use = true; return g_arena[best].ptr; }
    int slot = -1;
    for (int i = 0; i < 8; ++i) {
        if (!g_arena[i].in_use) {
            if (g_arena[i].ptr) { std::free(g_arena[i].ptr); g_arena[i] = {}; }
            if (slot < 0) slot = i;
        }
    }
    if (slot < 0) return nullptr;
    void* a = nullptr;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const size_t page = (size_t)1 << 21, bytes = (req_bytes + page - 1) / page * page;
    if ((a = std::aligned_alloc(page, bytes)) != nullptr) {
        (void)madvise(a, bytes, MADV_HUGEPAGE);
        g_arena[slot] = {a, bytes, true};
        return a;
    }
#else
    if ((a = std::malloc(req_bytes)) != nullptr) {
        g_arena[slot] = {a, req_bytes, true};
        return a;
    }
#endif
    return nullptr;
}

static bool arena_release(void* a) {
    if (!a) return true;
    std::lock_guard<std::mutex> lk(g_arena_mtx);
    for (int i = 0; i < 8; ++i) {
        if (g_arena[i].ptr == a) { g_arena[i].in_use = false; return true; }
    }
    return false;
}

struct Free { void operator()(void* a) const { if (!arena_release(a)) std::free(a); } };
template <class T>
struct Raw {  // room for numbers that is not filled: the thread that works on a part touches it first
    std::unique_ptr<T[], Free> p;
    size_t n = 0;
    void make(size_t m) {
        const size_t req = std::max<size_t>(m, 1) * sizeof(T);
        void* a = arena_acquire(req);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (!a) {
            const size_t page = (size_t)1 << 21, bytes = (req + page - 1) / page * page;
            if (bytes > page && (a = std::aligned_alloc(page, bytes)) != nullptr) (void)madvise(a, bytes, MADV_HUGEPAGE);
        }
#endif
        if (!a) a = std::malloc(req);
        if (!a) throw std::bad_alloc();
        p.reset(static_cast<T*>(a)); n = m;
    }
    bool empty() const { return n == 0; }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};

// Digits that depend on how a number was computed are dropped: those beyond 2^-40, for counts relative to their size.
template<class T> LAW_INLINE T even(T a) { return (a + 6144.0) - 6144.0; }  // next to 6144 the last digit of a double is 2^-40
inline double even_count(double a) { int64_t i; std::memcpy(&i, &a, 8); i = (i + 4096) & ~(int64_t)8191; std::memcpy(&a, &i, 8); return a; }

// A missing exposure is not an observation of zero. Only positive-exposure
// pairs are stored, including those with zero observed pairs. Keep the raw
// log exposure and variance: the fitted and robust scores round differently.
struct PairData { double count, log_mean, cell; int donor; };
using PairColumn = std::vector<PairData>;
using PairTable = std::vector<PairColumn>;
struct PairView { const PairColumn* data; double* u; };  // warm starts owned by the node, not the table

// All genes of a node, W at a time, with the present state of their fits.
struct Look { double x, s, S, free, some, mean, sd; };

static constexpr int GW_NODES = 8;

static inline void sym_tridiag_ql(int M, double* d, double* e, double* Z) {
    for (int i = 0; i < M * M; ++i) Z[i] = 0.0;
    for (int i = 0; i < M; ++i) Z[i * M + i] = 1.0;
    if (M <= 1) return;
    e[M - 1] = 0.0;
    for (int l = 0; l < M; ++l) {
        int iter = 0;
        for (;;) {
            int m = l;
            for (; m < M - 1; ++m) {
                const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) <= 1e-15 * dd) break;
            }
            if (m == l) break;
            if (++iter > 60) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = std::hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            int i = m - 1;
            for (; i >= l; --i) {
                double f = s * e[i], b = c * e[i];
                r = std::hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < M; ++k) {
                    const double zk1 = Z[k * M + i + 1], zk0 = Z[k * M + i];
                    Z[k * M + i + 1] = s * zk0 + c * zk1;
                    Z[k * M + i]     = c * zk0 - s * zk1;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    for (int i = 0; i < M - 1; ++i) {
        int k = i;
        for (int j = i + 1; j < M; ++j) if (d[j] < d[k]) k = j;
        if (k != i) {
            std::swap(d[i], d[k]);
            for (int r = 0; r < M; ++r) std::swap(Z[r * M + i], Z[r * M + k]);
        }
    }
}

static inline int golub_welsch_1d(int m, const std::pair<double, double>* lp, double* work3m, double* out_l, double* out_pc, double* out_wt) {
    int M = GW_NODES;
    if (m <= M) {
        for (int i = 0; i < m; ++i) { out_l[i] = lp[i].first; out_pc[i] = lp[i].second; out_wt[i] = 1.0; }
        return m;
    }
    double mu0 = 0.0, pc_min = lp[0].second, pc_max = lp[0].second;
    for (int i = 0; i < m; ++i) {
        mu0 += lp[i].first;
        if (lp[i].second < pc_min) pc_min = lp[i].second;
        if (lp[i].second > pc_max) pc_max = lp[i].second;
    }
    mu0 /= (double)m;
    const bool same_pc = (pc_max - pc_min) <= 1e-15 * (1.0 + std::fabs(pc_max));
    double alpha[GW_NODES] = {}, beta[GW_NODES] = {};
    double *p_prev = work3m, *p_curr = work3m + m, *r_vec = work3m + 2 * m;
    std::fill_n(p_prev, m, 0.0);
    std::fill_n(p_curr, m, 1.0);
    double norm_curr = 1.0, norm_prev = 1.0;
    for (int k = 0; k < M; ++k) {
        double ak = 0.0;
        for (int i = 0; i < m; ++i) {
            const double x = lp[i].first - mu0, pc_i = p_curr[i];
            ak += (x * pc_i) * pc_i;
        }
        ak /= ((double)m * norm_curr);
        alpha[k] = ak;
        if (k == M - 1) break;
        const double b_ratio = (k == 0) ? 0.0 : (norm_curr / norm_prev);
        double nn = 0.0;
        for (int i = 0; i < m; ++i) {
            const double x = lp[i].first - mu0;
            const double rv = (x - ak) * p_curr[i] - b_ratio * p_prev[i];
            r_vec[i] = rv;
            nn += rv * rv;
        }
        nn /= (double)m;
        if (nn <= 1e-26) { M = k + 1; break; }
        beta[k] = std::sqrt(nn / norm_curr);
        std::swap(p_prev, p_curr); norm_prev = norm_curr;
        std::swap(p_curr, r_vec);  norm_curr = nn;
    }
    double Z[GW_NODES * GW_NODES];
    sym_tridiag_ql(M, alpha, beta, Z);
    double cum_w = 0.0;
    for (int j = 0; j < M; ++j) {
        const double z0 = Z[0 * M + j];
        const double wj = (double)m * (z0 * z0);
        out_wt[j] = wj;
        out_l[j]  = mu0 + alpha[j];
        if (same_pc || wj <= 1e-15) {
            out_pc[j] = pc_min;
        } else {
            const double lo_u = cum_w, hi_u = std::min((double)m, cum_w + wj);
            const int i_lo = std::min((int)std::floor(lo_u), m - 1);
            const int i_hi = std::min((int)std::floor(hi_u), m - 1);
            double acc_pc = 0.0;
            if (i_lo == i_hi) {
                acc_pc = (hi_u - lo_u) * lp[i_lo].second;
            } else {
                acc_pc += ((double)(i_lo + 1) - lo_u) * lp[i_lo].second;
                for (int ii = i_lo + 1; ii < i_hi; ++ii) acc_pc += lp[ii].second;
                if (hi_u > (double)i_hi) acc_pc += (hi_u - (double)i_hi) * lp[i_hi].second;
            }
            out_pc[j] = std::min(std::max(acc_pc / wj, pc_min), pc_max);
        }
        cum_w += wj;
    }
    return M;
}

struct GWRule {
    int M = 0;
    double l[GW_NODES] = {}, pc[GW_NODES] = {}, wt[GW_NODES] = {};
};
struct GWBlock {
    int n_rows = 0;
    int count[W]{};
    std::vector<int> donor, grp_rep;
    std::vector<double> c, l, wt, pc, x;
};

struct Node {
    std::vector<Look> look_cache;
    bool look_valid = false;
    double look_low = 0.0, look_high = 0.0;
    const int D, p, q;                // donors, columns of the design, tested columns (the last)
    const int64_t G, B;               // genes, groups of W (the last one filled up with its last gene)
    std::vector<double> X, XX, level, be, x;  // (D, p); log sizes (D, W); coefficients (B, p, W), log donor variance (B, W)
    Raw<double> c, u, off, wt, pc;    // (B, D, W): counts, donor effects (where the next fit starts); if there are any, log exposures relative to the sizes, weights, variance within donors
    const std::vector<double> one, none;
    std::vector<PairView> pairs;
    std::vector<std::vector<int>> gw_groups;
    std::vector<int> gw_singles, gw_group_of;
    std::vector<GWBlock> gw_blocks;
    std::vector<double> rho_d, psi_g, psi_b;
    std::vector<GWRule> gw_full_rules;
    bool gw_valid = false;
    Node(int D_, int64_t G_, int p_, int q_, const double* X_, bool paired = false) : D(D_), p(p_), q(q_), G(G_), B((G_ + W - 1) / W), X(X_, X_ + (size_t)D_ * p_), level((size_t)D * W), be((size_t)B * p * W), x((size_t)B * W), one((size_t)D * W, 1.0), none((size_t)D * W, 0.0) {
        if (!paired) { c.make(size()); u.make(size()); std::fill_n(&u[0], size(), 0.0); }
        const size_t tri = (size_t)p * (p + 1) / 2; XX.resize((size_t)D * tri); for (int d = 0; d < D; ++d) { const double* xd = X.data() + (size_t)d * p; double* xxd = XX.data() + (size_t)d * tri; size_t t = 0; for (int j = 0; j < p; ++j) for (int i = 0; i <= j; ++i, ++t) xxd[t] = xd[i] * xd[j]; }
        {
            std::vector<int> ord(D);
            for (int d = 0; d < D; ++d) ord[d] = d;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                for (int k = 0; k < p; ++k) {
                    const double xa = X[(size_t)a * p + k], xb = X[(size_t)b * p + k];
                    if (xa != xb) return xa < xb;
                }
                return a < b;
            });
            gw_group_of.assign((size_t)D, -1);
            int s = 0;
            while (s < D) {
                int e = s + 1;
                while (e < D) {
                    bool eq = true;
                    for (int k = 0; k < p; ++k) if (X[(size_t)ord[s] * p + k] != X[(size_t)ord[e] * p + k]) { eq = false; break; }
                    if (!eq) break;
                    ++e;
                }
                if (e - s > GW_NODES) {
                    const int gid = (int)gw_groups.size();
                    gw_groups.emplace_back(ord.begin() + s, ord.begin() + e);
                    for (int u = s; u < e; ++u) gw_group_of[(size_t)ord[u]] = gid;
                } else {
                    for (int u = s; u < e; ++u) gw_singles.push_back(ord[u]);
                }
                s = e;
            }
            if (gw_groups.empty()) { gw_singles.clear(); gw_group_of.clear(); }
        }
    }
    size_t size() const { return (size_t)B * D * W; }
    size_t at(int64_t b) const { return (size_t)b * D * W; }
    int filled(int64_t b) const { return (int)std::min<int64_t>(W, G - b * W); }
};

// The same ordered donor scan with a different row for each lane. Missing
// exposures have zero weight, not a measured count of zero. The kth entry of
// gene i is its kth strictly positive weight, in the input donor order.
static inline bool use_compact(int active_rows, int donors, int p) {
    if (active_rows <= 0 || active_rows >= donors) return false;
    const size_t tri = (size_t)p * (size_t)(p + 1) / 2;
    const size_t dense_d  = (size_t)donors      * (12 * (size_t)W + 3 * (size_t)p + 2 * tri);
    const size_t packed_d = (size_t)active_rows * (12 * (size_t)W + 4 * (size_t)p * (size_t)W);
    return packed_d < dense_d;
}

struct Observed {
    int count[W]{};
    std::vector<int> donor;
    std::vector<double> c, l, wt, pc, x;
    int arrange(int D, int p, const double* wt0, const double* c0, const double* l0, const double* pc0, const double* X) {
        std::fill_n(count, W, 0);
        if (donor.size() < (size_t)D * W) donor.resize((size_t)D * W);
        for (int d = 0; d < D; ++d)
            for (int i = 0; i < W; ++i)
                if (wt0[(size_t)d * W + i] > 0.0) donor[(size_t)count[i]++ * W + i] = d;
        const int n = *std::max_element(count, count + W);
        if (!use_compact(n, D, p)) return D;
        const size_t size = (size_t)n * W;
        c.resize(size); l.resize(size); wt.resize(size); pc.resize(size); x.resize(size * p);
        for (int d = 0; d < n; ++d) for (int i = 0; i < W; ++i) {
            const size_t t = (size_t)d * W + i;
            const bool in = d < count[i];
            const int j = in ? donor[t] : 0;
            const size_t s = (size_t)j * W + i;
            c[t] = in ? c0[s] : 0.0; l[t] = in ? l0[s] : 0.0;
            wt[t] = in ? wt0[s] : 0.0; pc[t] = in ? pc0[s] : 0.0;
            for (int k = 0; k < p; ++k) x[((size_t)d * p + k) * W + i] = in ? X[(size_t)j * p + k] : 0.0;
        }
        return n;
    }
    struct GWRow { int d_orig, rep_d; double c, l, wt, pc; const double* xrow; };
    std::vector<GWRow> lane_rows[W];
    std::vector<std::pair<double, double>> scratch_lp;
    std::vector<std::vector<int>> pair_grp_j;
    std::vector<double> gw_work;
    int pack_lane_rows(int D, int p, int n_max, std::vector<int>* out_rep) {
        if (!use_compact(n_max, D, p)) return D;
        const size_t sz = (size_t)n_max * W;
        donor.resize(sz); c.resize(sz); l.resize(sz); wt.resize(sz); pc.resize(sz); x.resize(sz * p);
        if (out_rep) out_rep->resize(sz);
        for (int d = 0; d < n_max; ++d) for (int i = 0; i < W; ++i) {
            const size_t t = (size_t)d * W + i;
            if (d < count[i]) {
                const GWRow& rw = lane_rows[i][(size_t)d];
                donor[t] = rw.d_orig; c[t] = rw.c; l[t] = rw.l; wt[t] = rw.wt; pc[t] = rw.pc;
                if (out_rep) (*out_rep)[t] = rw.rep_d;
                for (int k = 0; k < p; ++k) x[((size_t)d * p + k) * W + i] = rw.xrow[k];
            } else {
                donor[t] = -1; c[t] = l[t] = wt[t] = pc[t] = 0.0;
                if (out_rep) (*out_rep)[t] = -1;
                for (int k = 0; k < p; ++k) x[((size_t)d * p + k) * W + i] = 0.0;
            }
        }
        return n_max;
    }
    int arrange_gw(const Node& node, const double* c0, const double* l0, const double* pc0, std::vector<int>* out_rep = nullptr) {
        const int D = node.D, p = node.p;
        const int base_cap = (int)node.gw_singles.size() + (int)node.gw_groups.size() * GW_NODES;
        int max_est = 0;
        for (int i = 0; i < W; ++i) {
            int pos = 0;
            for (const auto& grp : node.gw_groups)
                for (int d : grp) if (c0[(size_t)d * W + i] > 0.0) ++pos;
            if (base_cap + pos > max_est) max_est = base_cap + pos;
        }
        if (!use_compact(max_est, D, p)) return D;
        if ((int)gw_work.size() < 3 * D) gw_work.resize((size_t)(3 * D));
        int n_max = 0;
        double gw_l[GW_NODES], gw_pc[GW_NODES], gw_wt[GW_NODES];
        for (int i = 0; i < W; ++i) {
            auto& lr = lane_rows[i];
            lr.clear();
            if ((int)lr.capacity() < max_est) lr.reserve((size_t)max_est);
            for (int d : node.gw_singles) {
                const size_t s = (size_t)d * W + i;
                lr.push_back({d, d, c0[s], l0[s], 1.0, pc0[s], node.X.data() + (size_t)d * p});
            }
            const bool can_full = node.pc.empty() && node.off.empty() && node.gw_full_rules.size() == node.gw_groups.size();
            for (size_t gi = 0; gi < node.gw_groups.size(); ++gi) {
                const auto& grp = node.gw_groups[gi];
                scratch_lp.clear();
                const int rep0 = grp[0];
                const double* x_grp = node.X.data() + (size_t)rep0 * p;
                for (int d : grp) {
                    const size_t s = (size_t)d * W + i;
                    if (c0[s] > 0.0) lr.push_back({d, d, c0[s], l0[s], 1.0, pc0[s], x_grp});
                    else scratch_lp.emplace_back(l0[s], pc0[s]);
                }
                if ((int)scratch_lp.size() <= GW_NODES) {
                    for (int d : grp) {
                        const size_t s = (size_t)d * W + i;
                        if (!(c0[s] > 0.0)) lr.push_back({d, d, 0.0, l0[s], 1.0, pc0[s], x_grp});
                    }
                } else if (can_full && scratch_lp.size() == grp.size() && node.gw_full_rules[gi].M > 0) {
                    const GWRule& fr = node.gw_full_rules[gi];
                    for (int m = 0; m < fr.M; ++m) lr.push_back({-1, rep0, 0.0, fr.l[m], fr.wt[m], fr.pc[m], x_grp});
                } else {
                    bool mono = true;
                    for (size_t u = 1; u < scratch_lp.size(); ++u) if (scratch_lp[u].first < scratch_lp[u - 1].first) { mono = false; break; }
                    if (!mono) std::stable_sort(scratch_lp.begin(), scratch_lp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                    const int M = golub_welsch_1d((int)scratch_lp.size(), scratch_lp.data(), gw_work.data(), gw_l, gw_pc, gw_wt);
                    for (int m = 0; m < M; ++m) lr.push_back({-1, rep0, 0.0, gw_l[m], gw_wt[m], gw_pc[m], x_grp});
                }
            }
            count[i] = (int)lr.size();
            if (count[i] > n_max) n_max = count[i];
        }
        return pack_lane_rows(D, p, n_max, out_rep);
    }
    int arrange_pairs_gw(const Node& node, const PairView* columns, std::vector<int>* out_rep = nullptr) {
        const int D = node.D, p = node.p, n_grps = (int)node.gw_groups.size();
        if (n_grps == 0) return D;
        if ((int)gw_work.size() < 3 * D) gw_work.resize((size_t)(3 * D));
        pair_grp_j.resize((size_t)n_grps);
        int n_max = 0;
        double gw_l[GW_NODES], gw_pc[GW_NODES], gw_wt[GW_NODES];
        for (int i = 0; i < W; ++i) {
            auto& lr = lane_rows[i];
            lr.clear();
            for (int g = 0; g < n_grps; ++g) pair_grp_j[(size_t)g].clear();
            const PairColumn& col = *columns[i].data;
            const int n_col = (int)col.size();
            for (int j = 0; j < n_col; ++j) {
                const PairData& pd = col[(size_t)j];
                const double cnt = even_count(pd.count);
                const int gid = node.gw_group_of[(size_t)pd.donor];
                if (cnt > 0.0 || gid < 0) {
                    lr.push_back({j, pd.donor, cnt, even(pd.log_mean), 1.0, even(pd.cell), node.X.data() + (size_t)pd.donor * p});
                } else {
                    pair_grp_j[(size_t)gid].push_back(j);
                }
            }
            for (int g = 0; g < n_grps; ++g) {
                const auto& jlist = pair_grp_j[(size_t)g];
                if (jlist.empty()) continue;
                const int rep0 = node.gw_groups[(size_t)g][0];
                const double* x_grp = node.X.data() + (size_t)rep0 * p;
                if ((int)jlist.size() <= GW_NODES) {
                    for (int j : jlist) {
                        const PairData& pd = col[(size_t)j];
                        lr.push_back({j, pd.donor, 0.0, even(pd.log_mean), 1.0, even(pd.cell), x_grp});
                    }
                } else {
                    scratch_lp.resize(jlist.size());
                    for (size_t u = 0; u < jlist.size(); ++u) {
                        const PairData& pd = col[(size_t)jlist[u]];
                        scratch_lp[u] = {even(pd.log_mean), even(pd.cell)};
                    }
                    std::stable_sort(scratch_lp.begin(), scratch_lp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                    const int M = golub_welsch_1d((int)scratch_lp.size(), scratch_lp.data(), gw_work.data(), gw_l, gw_pc, gw_wt);
                    for (int m = 0; m < M; ++m) lr.push_back({-1, rep0, 0.0, gw_l[m], gw_wt[m], gw_pc[m], x_grp});
                }
            }
            count[i] = (int)lr.size();
            if (count[i] > n_max) n_max = count[i];
        }
        return pack_lane_rows(D, p, n_max, out_rep);
    }
    int load_cached_block(const GWBlock& blk, int D_full, int p) {
        if (blk.n_rows <= 0) return D_full;
        const int n_max = blk.n_rows;
        const size_t sz = (size_t)n_max * W;
        std::copy_n(blk.count, W, count);
        donor.resize(sz); c.resize(sz); l.resize(sz); wt.resize(sz); pc.resize(sz); x.resize(sz * p);
        std::memcpy(donor.data(), blk.donor.data(), sz * sizeof(int));
        std::memcpy(c.data(),     blk.c.data(),     sz * sizeof(double));
        std::memcpy(l.data(),     blk.l.data(),     sz * sizeof(double));
        std::memcpy(wt.data(),    blk.wt.data(),    sz * sizeof(double));
        std::memcpy(pc.data(),    blk.pc.data(),    sz * sizeof(double));
        std::memcpy(x.data(),     blk.x.data(),     sz * p * sizeof(double));
        return n_max;
    }
};

struct Lanes {  // W genes at work
    int D;
    const int P, Q;
    Observed support;
    bool compact = false, gw_packed = false;
    int rows(int i) const { return compact ? support.count[i] : D; }
    int donor(int d, int i) const { return compact ? support.donor[(size_t)d * W + i] : d; }
    LAW_MEMBER V entry(int d, int j) const {
        const size_t t = (size_t)d * P + j;
        return compact ? get(support.x.data() + t * W) : all(X[t]);
    }
    struct LaneView {  // one array of a common buffer, each an odd number of cache lines from the next
        double* p = nullptr;
        double* data() { return p; }
        const double* data() const { return p; }
        double& operator[](size_t i) { return p[i]; }
        const double& operator[](size_t i) const { return p[i]; }
    };
    const double *X, *XX, *c, *l, *wt, *pc, *one;  // one: weights of a node that has none (wt == one: nothing to multiply by)
    std::vector<double> lane_arena_;
    std::vector<double> u;
    LaneView own, ph, ip, mu, iu, ww, sc, lev, du, pc_fac;  // (D, W)
    Vec be, back, g, A, F, T, Li, Mi;  // coefficients, last step, step, information (lower half, then its Cholesky factor with inverted diagonal), that factor where a gene stopped
    double gain[W], mx[W];
    Lanes(const Lanes&) = delete;  // the views point into this object's own buffer
    Lanes& operator=(const Lanes&) = delete;
    explicit Lanes(const Node& n) : D(n.D), P(n.p), Q(n.q), X(n.X.data()), XX(n.XX.data()), c(nullptr), l(nullptr), wt(nullptr), pc(nullptr), one(n.one.data()),
        lane_arena_(10 * (((size() + 7) & ~size_t(7)) | size_t(8)), 0.0), u(size()),
        be(P), back(P), g(P), A(low(P, 0)), F(low(P, 0)), T(P), Li(low(P, 0)), Mi(low(P, 0)) {
        const size_t st = ((size() + 7) & ~size_t(7)) | size_t(8);
        double* base = lane_arena_.data();
        own.p = base + 0 * st; ph.p  = base + 1 * st; ip.p     = base + 2 * st;
        mu.p  = base + 3 * st; iu.p  = base + 4 * st; ww.p     = base + 5 * st;
        sc.p  = base + 6 * st; lev.p = base + 7 * st; du.p     = base + 8 * st;
        pc_fac.p = base + 9 * st;
    }
    size_t size() const { return (size_t)D * W; }
    static size_t low(int i, int j) { return (size_t)i * (i + 1) / 2 + j; }  // place of an element in A
    // Dense retry: take these W canonical columns directly from the original
    // node.  begin() overwrites every starting random effect at the first
    // variance, so no warm-effect array has to be copied for a retry.
    LAW_SIMD void gather(const Node& n, const int64_t* id) {
        D=n.D;
        compact=false;
        support.c.resize(size()); support.l.resize(size()); support.pc.resize(size());
        c=support.c.data(); l=support.l.data(); pc=support.pc.data(); wt=n.one.data();
        for (int i=0;i<W;++i) {
            const int64_t g=id[i];
            for (int k=0;k<P;++k) be.at(k,i)=n.be[((size_t)(g/W)*P+k)*W+g%W];
            const size_t at=n.at(g/W)+g%W;
            for (int d=0;d<D;++d) {
                const size_t dest=(size_t)d*W+i,from=at+(size_t)d*W;
                support.c[dest]=n.c[from];
                support.pc[dest] = !n.pc.empty() ? n.pc[from] : (!n.psi_g.empty() ? even(vlog(1.0 + n.rho_d[(size_t)d] * n.psi_g[(size_t)id[i]])) : 0.0);
                support.l[dest]=n.off.empty()?n.level[dest]:n.level[dest]+n.off[from];
            }
        }
    }
    void from_pairs(const PairView* columns, int donors) {
        for (int i = 0; i < W; ++i) support.count[i] = (int)columns[i].data->size();
        const int active = *std::max_element(support.count, support.count + W);
        compact = use_compact(active, donors, P);
        D = compact ? active : donors;
        const size_t length = size();
        support.c.assign(length, 0.0); support.l.assign(length, 0.0);
        support.pc.assign(length, 0.0); support.wt.assign(length, 0.0);
        std::fill_n(u.data(), length, 0.0);
        if (compact) { support.donor.resize(length); support.x.assign(length * P, 0.0); }
        for (int i = 0; i < W; ++i) for (int j = 0; j < support.count[i]; ++j) {
            const auto& row = (*columns[i].data)[j];
            const size_t at = compact ? j : row.donor, o = at * W + i;
            if (compact) {
                support.donor[o] = row.donor;
                for (int k = 0; k < P; ++k) support.x[(at * P + k) * W + i] = X[(size_t)row.donor * P + k];
            }
            support.c[o] = even_count(row.count);
            support.l[o] = even(row.log_mean);
            support.pc[o] = even(row.cell);
            support.wt[o] = 1.0;
            u[o] = columns[i].u[j];
        }
        c = support.c.data(); l = support.l.data(); wt = support.wt.data(); pc = support.pc.data();
    }
    LAW_SIMD void data(const Node& n, int64_t b, bool allow_gw = false) {
        gw_packed = false;
        if (!n.pairs.empty()) {
            if (allow_gw && !n.gw_groups.empty()) {
                if (n.gw_valid && n.gw_blocks[(size_t)b].n_rows > 0) {
                    D = support.load_cached_block(n.gw_blocks[(size_t)b], n.D, P);
                    compact = true; gw_packed = true;
                    c = support.c.data(); l = support.l.data(); wt = support.wt.data(); pc = support.pc.data();
                    return;
                } else if (!n.gw_valid) {
                    D = support.arrange_pairs_gw(n, &n.pairs[b * W]);
                    if (D != n.D) {
                        compact = true; gw_packed = true;
                        c = support.c.data(); l = support.l.data(); wt = support.wt.data(); pc = support.pc.data();
                        return;
                    }
                }
            }
            from_pairs(&n.pairs[b * W], n.D);
            return;
        }
        D = n.D;
        const size_t o = n.at(b);
        c = &n.c[o]; l = n.level.data(); wt = n.wt.empty() ? n.one.data() : &n.wt[o];
        if (!n.pc.empty()) pc = &n.pc[o];
        else if (!n.psi_b.empty()) {
            const V ps = get(&n.psi_b[(size_t)b * W]);
            for (int d = 0; d < n.D; ++d) put(&pc_fac[(size_t)d * W], even(vlog(1.0 + n.rho_d[(size_t)d] * ps)));
            pc = pc_fac.data();
        } else pc = n.none.data();
        if (!n.off.empty() && !(allow_gw && n.gw_valid && n.gw_blocks[(size_t)b].n_rows > 0)) {
            for (size_t i = 0; i < size(); ++i) own[i] = n.level[i] + n.off[o + i];
            l = own.data();
        }
        if (!n.wt.empty()) D = support.arrange(n.D, P, wt, c, l, pc, X);
        else if (allow_gw && !n.gw_groups.empty()) {
            if (n.gw_valid) D = support.load_cached_block(n.gw_blocks[(size_t)b], n.D, P);
            else D = support.arrange_gw(n, c, l, pc);
            gw_packed = (D != n.D);
        }
        compact = D != n.D;
        if (compact) {
            c = support.c.data(); l = support.l.data(); wt = support.wt.data(); pc = support.pc.data();
        }
    }
    void coefficients(const Node& n, int64_t b, bool allow_gw = false) { data(n, b, allow_gw); std::copy_n(&n.be[(size_t)b * P * W], (size_t)P * W, be.a.data()); }
    void take(const Node& n, int64_t b, bool allow_gw = false) {
        coefficients(n, b, allow_gw);
        if (!n.pairs.empty()) {
            if (gw_packed) {
                for (int d = 0; d < D; ++d) for (int i = 0; i < W; ++i) {
                    const int j = d < rows(i) ? donor(d, i) : -1;
                    u[(size_t)d * W + i] = j >= 0 ? n.pairs[b * W + i].u[j] : 0.0;
                }
            }
            return;
        }
        const double* r = &n.u[n.at(b)];
        if (!compact) std::copy_n(r, size(), u.data());
        else for (int d = 0; d < D; ++d) for (int i = 0; i < W; ++i) {
            const int dn = d < rows(i) ? donor(d, i) : -1;
            u[(size_t)d * W + i] = dn >= 0 ? r[(size_t)dn * W + i] : 0.0;
        }
    }
    LAW_SIMD void polish_indiv(Node& n, int64_t b, int p, const double* e) {
        give(n, b);
        take(n, b, false);
        variance(e);
        if (!n.pairs.empty()) {
            for (int d = 0; d < D; ++d) {
                const size_t o_d = (size_t)d * W;
                const V cd = get(c + o_d), wd = get(wt + o_d);
                V e0 = get(l + o_d);
                for (int j = 0; j < p; ++j) e0 += entry(d, j) * be[j];
                const V fd = get(&ph[o_d]), m0 = vexp(lesser(e0, all(40.0)));
                V uz = -vlog(all(1.0) + fd * m0);
                for (int it_u = 0; it_u < 4; ++it_u) {
                    const V md = vexp(lesser(e0 + uz, all(40.0)));
                    uz -= (uz + fd * md) / (all(1.0) + fd * md);
                }
                const V uu = pick(less(all(0.0), wd), pick(less(all(0.0), cd), get(&u[o_d]), uz), all(0.0));
                put(&u[o_d], uu);
            }
            run(p, true, 100, 1e-6, nullptr);
            return;
        }
        for (int d = 0; d < D; ++d) {
            const size_t o_d = (size_t)d * W;
            const V cd = get(c + o_d), wd = get(wt + o_d);
            V e0 = get(l + o_d);
            for (int j = 0; j < p; ++j) e0 += all(X[(size_t)d * P + j]) * be[j];
            const V fd = get(&ph[o_d]), m0 = vexp(lesser(e0, all(40.0)));
            V uz = -vlog(all(1.0) + fd * m0);
            for (int it_u = 0; it_u < 4; ++it_u) {
                const V md = vexp(lesser(e0 + uz, all(40.0)));
                uz -= (uz + fd * md) / (all(1.0) + fd * md);
            }
            const V uu = pick(less(all(0.0), wd), pick(less(all(0.0), cd), get(&u[o_d]), uz), all(0.0));
            put(&u[o_d], uu);
        }
        run(p, true, 100, 1e-6, nullptr);
    }
    void give(Node& n, int64_t b) const {
        std::copy_n(be.a.data(), (size_t)P * W, &n.be[(size_t)b * P * W]);
        if (!n.pairs.empty()) {
            if (gw_packed) {
                for (int d = 0; d < D; ++d) for (int i = 0; i < n.filled(b); ++i) {
                    const int j = d < rows(i) ? donor(d, i) : -1;
                    if (j >= 0) n.pairs[b * W + i].u[j] = u[(size_t)d * W + i];
                }
                return;
            }
            for (int i = 0; i < n.filled(b); ++i) {
                const PairView& col = n.pairs[b * W + i];
                for (size_t j = 0; j < col.data->size(); ++j)
                    col.u[j] = u[(compact ? j : (size_t)(*col.data)[j].donor) * W + i];
            }
            return;
        }
        double* r = &n.u[n.at(b)];
        if (!compact) std::copy_n(u.data(), size(), r);
        else for (int d = 0; d < D; ++d) for (int i = 0; i < W; ++i) {
            const int dn = d < rows(i) ? donor(d, i) : -1;
            if (dn >= 0) r[(size_t)dn * W + i] = u[(size_t)d * W + i];
        }
    }
    LAW_SIMD void variance(const double* E);
    LAW_SIMD void begin(int p);  // donor effects near their mode, given the coefficients
    template <int N, bool packed> void newton(int p, bool firth, bool leverage);
    LAW_SIMD void sparse_step(int p, bool firth, bool leverage);
    LAW_SIMD void dense_step(int p, bool firth, bool leverage);
    void step(int p, bool firth, bool leverage) {
        if (compact) sparse_step(p, firth, leverage);
        else dense_step(p, firth, leverage);
    }
    LAW_SIMD void move(int p, const double* f);
    LAW_SIMD void advance(int p, const double* f);
    LAW_SIMD void loglik(int p, double* ll) const;
    void run(int p, bool firth, int maxit, double tol, double* ll);
    // of donor d in gene i, from the factor F: information that the others leave unexplained (0 if none), and the squared weight of its score in the tested columns, in units of their information. z: room for P numbers
    double leverage(int d, int i, double* z, double* own) const {
        double h = 0.0; *own = 0.0;
        for (int j = 0; j < P; ++j) {
            double s = X[(size_t)donor(d, i) * P + j];
            for (int k = 0; k < j; ++k) s -= F.at(low(j, k), i) * z[k];
            z[j] = s * F.at(low(j, j), i);
            h += z[j] * z[j]; if (j >= P - Q) *own += z[j] * z[j];
        }
        const double w = ww[(size_t)d * W + i], left = 1.0 - w * h;
        return left > 1e-6 ? w * left : 0.0;
    }
    LAW_SIMD void lone_dense(int p, int q, double wide, double* t_out) const {
        V t_max = all(0.0);
        std::vector<double> zv((size_t)p * W);
        for (int d = 0; d < D; ++d) {
            const double* xd = X + (size_t)d * P;
            V h_v = all(0.0), own_v = all(0.0);
            for (int j = 0; j < p; ++j) {
                V s_v = all(xd[j]);
                for (int k = 0; k < j; ++k) s_v -= F[low(j, k)] * get(&zv[(size_t)k * W]);
                const V zj = s_v * F[low(j, j)];
                put(&zv[(size_t)j * W], zj);
                const V z2 = zj * zj;
                h_v += z2;
                if (j >= p - q) own_v += z2;
            }
            const V w_v = get(&ww[(size_t)d * W]), left_v = 1.0 - w_v * h_v;
            const V seen_v = pick(less(all(1e-6), left_v), w_v * left_v, all(0.0));
            t_max = larger(t_max, w_v * w_v * own_v * wide / (1.0 + wide * seen_v));
        }
        put(t_out, t_max);
    }
    double half_logdet(int p, int i) const { double s = 0.0; for (int j = 0; j < p; ++j) s -= std::log(F.at(low(j, j), i)); return s; }
    double tested_var(int p, int t, int i) const { double s = 0.0; for (int j = p - t; j < p; ++j) s += std::log(F.at(low(j, j), i)); return std::exp(2.0 * s / t); }  // geometric mean of the variances of the last t coefficients given the others
};

LAW_SIMD void Lanes::variance(const double* E) { const V a = get(E); for (size_t o = 0; o < size(); o += W) { const V f = a + get(pc + o); put(&ph[o], f); put(&ip[o], 1.0 / f); } }

LAW_SIMD void Lanes::begin(int p) {
    for (int d = 0; d < D; ++d) {
        const size_t o = (size_t)d * W;
        V e = get(l + o);
        for (int j = 0; j < p; ++j) e += entry(d, j) * be[j];
        const V m = vexp(lesser(e, all(40.0))), a = get(&ph[o]) * m;
        put(&u[o], a / (1.0 + a) * vlog((get(c + o) + 0.5) / (m + 0.5)));
    }
}

// Newton step at the present state: g of the coefficients, du of the donor effects. Leaves the factor of the information in A; mx: largest change of a log rate; gain: what the step adds to
// twice the log likelihood. N: number of columns p, or 0 for any.
template <bool packed> LAW_INLINE auto design_item(const double* x, int j) {
    if constexpr (packed) return get(x + (size_t)j * W);
    else return x[j];
}

#if defined(__GNUC__) || defined(__clang__)
#define LAW_NOINLINE_SIMD __attribute__((noinline)) LAW_SIMD
#else
#define LAW_NOINLINE_SIMD
#endif
template <int N, bool packed> LAW_NOINLINE_SIMD void Lanes::newton(int p_, bool firth, bool leverage) {
    const int p = N ? N : p_, donors = D, wide = P;
    const size_t tri = low(p, 0), tri_wide = low(wide, 0);
    const double *const xs = X, *const xxs = XX, *const cs = c, *const ls = l, *const ws = wt, *const fs = ph.data(), *const is = ip.data(), *const us = u.data();
    double *const ms = mu.data(), *const vs = iu.data(), *const rs = ww.data(), *const ss = sc.data(), *const hs = lev.data(), *const ds = du.data();
    typename Hold<N * (N + 1) / 2>::type a = Hold<N * (N + 1) / 2>::of(A);
    typename Hold<N>::type b = Hold<N>::of(be), s = Hold<N>::of(g), z = Hold<N>::of(T);
    const bool need_lev = firth || leverage, even = wt == one;
    constexpr bool small_tri = (N > 0 && N <= 6);
    for (size_t j = 0; j < tri; ++j) a.set(j, all(0.0));
    for (int j = 0; j < p; ++j) s.set(j, all(0.0));
    if constexpr (!packed && !small_tri) {
        alignas(64) double r_tile[32 * W];
        for (int d0 = 0; d0 < donors; d0 += 32) {
            const int tile_len = std::min(32, donors - d0);
            int td = 0;
            for (; td + 2 <= tile_len; td += 2) {
                const int d0i = d0 + td, d1i = d0i + 1;
                const size_t o0 = (size_t)d0i * W, o1 = (size_t)d1i * W;
                const double *x0 = xs + (size_t)d0i * wide, *x1 = xs + (size_t)d1i * wide;
                const V f0 = get(fs + o0), uu0 = get(us + o0);
                const V f1 = get(fs + o1), uu1 = get(us + o1);
                V e0 = get(ls + o0) + uu0, e1 = get(ls + o1) + uu1;
                for (int j = 0; j < p; ++j) { const V bj = b[j]; e0 += x0[j] * bj; e1 += x1[j] * bj; }
                e0 = lesser(e0, all(40.0)); e1 = lesser(e1, all(40.0));
                const V m0 = vexp(e0), m1 = vexp(e1);
                const V h0 = f0 * m0, h1 = f1 * m1;
                const V v0 = 1.0 / (1.0 + h0), v1 = 1.0 / (1.0 + h1);
                const V wv0 = even ? v0 : get(ws + o0) * v0, wv1 = even ? v1 : get(ws + o1) * v1;
                const V r0 = wv0 * m0 * (1.0 + 0.5 * f0 * v0 * v0 * v0 * larger(1.0 - h0, all(0.0)));
                const V r1 = wv1 * m1 * (1.0 + 0.5 * f1 * v1 * v1 * v1 * larger(1.0 - h1, all(0.0)));
                const V scv0 = wv0 * (get(cs + o0) - m0 + m0 * uu0 - 0.5 * h0 * v0);
                const V scv1 = wv1 * (get(cs + o1) - m1 + m1 * uu1 - 0.5 * h1 * v1);
                put(ms + o0, m0); put(vs + o0, v0); put(rs + o0, r0); put(r_tile + (size_t)td * W, r0);
                put(ms + o1, m1); put(vs + o1, v1); put(rs + o1, r1); put(r_tile + (size_t)(td + 1) * W, r1);
                if (need_lev) { put(ss + o0, scv0); put(ss + o1, scv1); }
                else for (int j = 0; j < p; ++j) s.set(j, (s[j] + x0[j] * scv0) + x1[j] * scv1);
            }
            for (; td < tile_len; ++td) {
                const int d = d0 + td;
                const size_t o = (size_t)d * W;
                const double* x = xs + (size_t)d * wide;
                const V f = get(fs + o), w = get(ws + o), uu = get(us + o);
                V e = get(ls + o) + uu;
                for (int j = 0; j < p; ++j) e += x[j] * b[j];
                e = lesser(e, all(40.0));
                const V m = vexp(e), h = f * m, v = 1.0 / (1.0 + h), wv = w * v;
                const V r = wv * m * (1.0 + 0.5 * f * v * v * v * larger(1.0 - h, all(0.0)));
                const V scv = wv * (get(cs + o) - m + m * uu - 0.5 * h * v);
                put(ms + o, m); put(vs + o, v); put(rs + o, r);
                put(r_tile + (size_t)td * W, r);
                if (need_lev) put(ss + o, scv);
                else for (int j = 0; j < p; ++j) s.set(j, s[j] + x[j] * scv);
            }
            size_t t0 = 0;
            for (; t0 + 18 <= tri; t0 += 18) {
                V c0=a[t0+0], c1=a[t0+1], c2=a[t0+2], c3=a[t0+3], c4=a[t0+4], c5=a[t0+5], c6=a[t0+6], c7=a[t0+7], c8=a[t0+8];
                V c9=a[t0+9], c10=a[t0+10], c11=a[t0+11], c12=a[t0+12], c13=a[t0+13], c14=a[t0+14], c15=a[t0+15], c16=a[t0+16], c17=a[t0+17];
                for (int td = 0; td < tile_len; ++td) {
                    const V r = get(r_tile + (size_t)td * W);
                    const double* xx = xxs + (size_t)(d0 + td) * tri_wide + t0;
                    c0 += xx[0]*r; c1 += xx[1]*r; c2 += xx[2]*r; c3 += xx[3]*r; c4 += xx[4]*r; c5 += xx[5]*r;
                    c6 += xx[6]*r; c7 += xx[7]*r; c8 += xx[8]*r; c9 += xx[9]*r; c10 += xx[10]*r; c11 += xx[11]*r;
                    c12 += xx[12]*r; c13 += xx[13]*r; c14 += xx[14]*r; c15 += xx[15]*r; c16 += xx[16]*r; c17 += xx[17]*r;
                }
                a.set(t0+0,c0); a.set(t0+1,c1); a.set(t0+2,c2); a.set(t0+3,c3); a.set(t0+4,c4); a.set(t0+5,c5);
                a.set(t0+6,c6); a.set(t0+7,c7); a.set(t0+8,c8); a.set(t0+9,c9); a.set(t0+10,c10); a.set(t0+11,c11);
                a.set(t0+12,c12); a.set(t0+13,c13); a.set(t0+14,c14); a.set(t0+15,c15); a.set(t0+16,c16); a.set(t0+17,c17);
            }
            for (; t0 + 10 <= tri; t0 += 10) {
                V c0=a[t0+0], c1=a[t0+1], c2=a[t0+2], c3=a[t0+3], c4=a[t0+4], c5=a[t0+5], c6=a[t0+6], c7=a[t0+7], c8=a[t0+8], c9=a[t0+9];
                for (int td = 0; td < tile_len; ++td) {
                    const V r = get(r_tile + (size_t)td * W);
                    const double* xx = xxs + (size_t)(d0 + td) * tri_wide + t0;
                    c0 += xx[0]*r; c1 += xx[1]*r; c2 += xx[2]*r; c3 += xx[3]*r; c4 += xx[4]*r;
                    c5 += xx[5]*r; c6 += xx[6]*r; c7 += xx[7]*r; c8 += xx[8]*r; c9 += xx[9]*r;
                }
                a.set(t0+0,c0); a.set(t0+1,c1); a.set(t0+2,c2); a.set(t0+3,c3); a.set(t0+4,c4);
                a.set(t0+5,c5); a.set(t0+6,c6); a.set(t0+7,c7); a.set(t0+8,c8); a.set(t0+9,c9);
            }
            for (; t0 < tri; ++t0) {
                V c0 = a[t0];
                for (int td = 0; td < tile_len; ++td) c0 += xxs[(size_t)(d0 + td) * tri_wide + t0] * get(r_tile + (size_t)td * W);
                a.set(t0, c0);
            }
        }
    } else {
        for (int d = 0; d < donors; ++d) {
            const size_t o = (size_t)d * W; const double* x = (packed ? support.x.data() : xs) + (size_t)d * wide * (packed ? W : 1);
            const V f = get(fs + o), w = get(ws + o), uu = get(us + o);
            V e = get(ls + o) + uu;
            for (int j = 0; j < p; ++j) e += design_item<packed>(x, j) * b[j];
            e = lesser(e, all(40.0));
            const V m = vexp(e), h = f * m, v = 1.0 / (1.0 + h), wv = w * v;
            const V r = wv * m * (1.0 + 0.5 * f * v * v * v * larger(1.0 - h, all(0.0)));
            const V scv = wv * (get(cs + o) - m + m * uu - 0.5 * h * v);
            put(ms + o, m); put(vs + o, v); put(rs + o, r);
            if (need_lev) put(ss + o, scv);
            else for (int j = 0; j < p; ++j) s.set(j, s[j] + design_item<packed>(x, j) * scv);
            if constexpr (!packed && small_tri) {
                const double* xx = xxs + (size_t)d * tri_wide;
                for (size_t t = 0; t < tri; ++t) a.set(t, a[t] + xx[t] * r);
            } else if constexpr (packed && small_tri) {
                size_t t = 0;
                for (int j = 0; j < p; ++j) { const V xj = design_item<packed>(x, j); for (int i = 0; i <= j; ++i, ++t) a.set(t, a[t] + (design_item<packed>(x, i) * xj) * r); }
            }
        }
        if constexpr (packed && !small_tri) {
            for (int j = 0; j < p; ++j) {
                const size_t base_t = low(j, 0);
                if constexpr (N > 0) {
                    V row[N];
                    for (int i = 0; i <= j; ++i) row[i] = all(0.0);
                    for (int d = 0; d < donors; ++d) {
                        const double* x = support.x.data() + (size_t)d * wide * W;
                        const V xj = get(x + (size_t)j * W), r = get(rs + (size_t)d * W);
                        for (int i = 0; i <= j; ++i) row[i] += (get(x + (size_t)i * W) * xj) * r;
                    }
                    for (int i = 0; i <= j; ++i) a.set(base_t + (size_t)i, row[i]);
                } else {
                    for (int i = 0; i <= j; ++i) {
                        V acc = all(0.0);
                        for (int d = 0; d < donors; ++d) {
                            const double* x = support.x.data() + (size_t)d * wide * W;
                            acc += (get(x + (size_t)i * W) * get(x + (size_t)j * W)) * get(rs + (size_t)d * W);
                        }
                        a.set(base_t + (size_t)i, acc);
                    }
                }
            }
        }
    }
    for (int j = 0; j < p; ++j)
        for (int i = 0; i <= j; ++i) {
            V y = a[low(j, i)];
            if (i == j) y += larger(all(1e-10), 1e-12 * y);
            for (int h = 0; h < i; ++h) y -= a[low(j, h)] * a[low(i, h)];
            a.set(low(j, i), i == j ? 1.0 / pick(less(all(1e-12), y), vsqrt(y), all(1e-6)) : y * a[low(i, i)]);
        }
    if (need_lev) {
        if constexpr (!packed) {
            typename Hold<N * (N + 1) / 2>::type li = Hold<N * (N + 1) / 2>::of(Li);
            typename Hold<N * (N + 1) / 2>::type mi = Hold<N * (N + 1) / 2>::of(Mi);
            for (int j = 0; j < p; ++j) {
                li.set(low(j, j), a[low(j, j)]);
                for (int i = 0; i < j; ++i) {
                    V sum = all(0.0);
                    for (int k = i; k < j; ++k) sum += a[low(j, k)] * li[low(k, i)];
                    li.set(low(j, i), -sum * a[low(j, j)]);
                }
            }
            for (int j = 0; j < p; ++j) {
                for (int i = 0; i <= j; ++i) {
                    V sum = all(0.0);
                    for (int k = j; k < p; ++k) sum += li[low(k, j)] * li[low(k, i)];
                    mi.set(low(j, i), i == j ? sum : (sum + sum));
                }
            }
            int d = 0;
            for (; d + 16 <= donors; d += 16) {
                const double* xx0  = xxs + (size_t)(d +  0) * tri_wide; const double* xx1  = xxs + (size_t)(d +  1) * tri_wide;
                const double* xx2  = xxs + (size_t)(d +  2) * tri_wide; const double* xx3  = xxs + (size_t)(d +  3) * tri_wide;
                const double* xx4  = xxs + (size_t)(d +  4) * tri_wide; const double* xx5  = xxs + (size_t)(d +  5) * tri_wide;
                const double* xx6  = xxs + (size_t)(d +  6) * tri_wide; const double* xx7  = xxs + (size_t)(d +  7) * tri_wide;
                const double* xx8  = xxs + (size_t)(d +  8) * tri_wide; const double* xx9  = xxs + (size_t)(d +  9) * tri_wide;
                const double* xx10 = xxs + (size_t)(d + 10) * tri_wide; const double* xx11 = xxs + (size_t)(d + 11) * tri_wide;
                const double* xx12 = xxs + (size_t)(d + 12) * tri_wide; const double* xx13 = xxs + (size_t)(d + 13) * tri_wide;
                const double* xx14 = xxs + (size_t)(d + 14) * tri_wide; const double* xx15 = xxs + (size_t)(d + 15) * tri_wide;
                V h0 = all(0.0), h1 = h0, h2 = h0, h3 = h0, h4 = h0, h5 = h0, h6 = h0, h7 = h0;
                V h8 = h0, h9 = h0, h10 = h0, h11 = h0, h12 = h0, h13 = h0, h14 = h0, h15 = h0;
                for (size_t t = 0; t < tri; ++t) {
                    const V mt = mi[t];
                    h0  += xx0[t]  * mt; h1  += xx1[t]  * mt; h2  += xx2[t]  * mt; h3  += xx3[t]  * mt;
                    h4  += xx4[t]  * mt; h5  += xx5[t]  * mt; h6  += xx6[t]  * mt; h7  += xx7[t]  * mt;
                    h8  += xx8[t]  * mt; h9  += xx9[t]  * mt; h10 += xx10[t] * mt; h11 += xx11[t] * mt;
                    h12 += xx12[t] * mt; h13 += xx13[t] * mt; h14 += xx14[t] * mt; h15 += xx15[t] * mt;
                }
                const V hs16[16] = {h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15};
                for (int u = 0; u < 16; ++u) {
                    const size_t o = (size_t)(d + u) * W;
                    const double* x = xs + (size_t)(d + u) * wide;
                    const V h = hs16[u] * get(rs + o);
                    if (leverage) put(hs + o, h);
                    V y = get(ss + o);
                    if (firth) { const V v = get(vs + o); y += 0.5 * h * v * v; }
                    for (int j = 0; j < p; ++j) s.set(j, s[j] + x[j] * y);
                }
            }
            for (; d < donors; ++d) {
                const size_t o = (size_t)d * W;
                const double* x = xs + (size_t)d * wide;
                const double* xx = xxs + (size_t)d * tri_wide;
                V h = all(0.0);
                for (size_t t = 0; t < tri; ++t) h += xx[t] * mi[t];
                h *= get(rs + o);
                if (leverage) put(hs + o, h);
                V y = get(ss + o);
                if (firth) { const V v = get(vs + o); y += 0.5 * h * v * v; }
                for (int j = 0; j < p; ++j) s.set(j, s[j] + x[j] * y);
            }
        } else {
            typename Hold<N * (N + 1) / 2>::type li = Hold<N * (N + 1) / 2>::of(Li);
            typename Hold<N * (N + 1) / 2>::type mi = Hold<N * (N + 1) / 2>::of(Mi);
            for (int j = 0; j < p; ++j) {
                li.set(low(j, j), a[low(j, j)]);
                for (int i = 0; i < j; ++i) {
                    V sum = all(0.0);
                    for (int k = i; k < j; ++k) sum += a[low(j, k)] * li[low(k, i)];
                    li.set(low(j, i), -sum * a[low(j, j)]);
                }
            }
            for (int j = 0; j < p; ++j) {
                for (int i = 0; i <= j; ++i) {
                    V sum = all(0.0);
                    for (int k = j; k < p; ++k) sum += li[low(k, j)] * li[low(k, i)];
                    mi.set(low(j, i), i == j ? sum : (sum + sum));
                }
            }
            for (int d = 0; d < donors; ++d) {
                const size_t o = (size_t)d * W; const double* x = support.x.data() + (size_t)d * wide * W;
                for (int j = 0; j < p; ++j) z.set(j, get(x + (size_t)j * W));
                V h = all(0.0);
                for (int j = 0; j < p; ++j) {
                    const size_t row_off = low(j, 0);
                    const V zj = z[j];
                    for (int i = 0; i <= j; ++i) h += (z[i] * zj) * mi[row_off + (size_t)i];
                }
                h *= get(rs + o);
                if (leverage) put(hs + o, h);
                V y = get(ss + o);
                if (firth) { const V v = get(vs + o); y += 0.5 * h * v * v; }
                for (int j = 0; j < p; ++j) s.set(j, s[j] + z[j] * y);
            }
        }
    }
    for (int j = 0; j < p; ++j) { V y = s[j]; for (int i = 0; i < j; ++i) y -= a[low(j, i)] * s[i]; s.set(j, y * a[low(j, j)]); }
    for (int j = p - 1; j >= 0; --j) { V y = s[j]; for (int i = j + 1; i < p; ++i) y -= a[low(i, j)] * s[i]; s.set(j, y * a[low(j, j)]); }
    V most = all(0.0), more = most;
    for (int d = 0; d < donors; ++d) {
        const size_t o = (size_t)d * W; const double* x = (packed ? support.x.data() : xs) + (size_t)d * wide * (packed ? W : 1);
        const V m = get(ms + o);
        V t = all(0.0);
        for (int j = 0; j < p; ++j) t += design_item<packed>(x, j) * s[j];
        const V y = get(vs + o) * (get(fs + o) * (get(cs + o) - m - m * t) - get(us + o)), e = t + y;
        put(ds + o, y);
        const V far = larger(vabs(t), vabs(y));
        most = larger(most, even ? far : pick(less(all(0.0), get(ws + o)), far, all(0.0)));
        if (!firth) { const V add = y * y * get(is + o) + e * e * m; more += even ? add : get(ws + o) * add; }
    }
    put(mx, most); put(gain, more);
    Hold<N * (N + 1) / 2>::keep(a, A); Hold<N>::keep(s, g);
}

LAW_SIMD void Lanes::dense_step(int p, bool firth, bool leverage) {
    switch (p) {
        case 1: newton<1, false>(p, firth, leverage); break;
        case 2: newton<2, false>(p, firth, leverage); break;
        case 3: newton<3, false>(p, firth, leverage); break;
        case 4: newton<4, false>(p, firth, leverage); break;
        case 5: newton<5, false>(p, firth, leverage); break;
        case 6: newton<6, false>(p, firth, leverage); break;
        case 7: newton<7, false>(p, firth, leverage); break;
        case 8: newton<8, false>(p, firth, leverage); break;
        default: newton<0, false>(p, firth, leverage);
    }
}

LAW_SIMD void Lanes::sparse_step(int p, bool firth, bool leverage) {
    switch (p) {
        case 1: newton<1, true>(p, firth, leverage); break;
        case 2: newton<2, true>(p, firth, leverage); break;
        case 3: newton<3, true>(p, firth, leverage); break;
        case 4: newton<4, true>(p, firth, leverage); break;
        case 5: newton<5, true>(p, firth, leverage); break;
        case 6: newton<6, true>(p, firth, leverage); break;
        case 7: newton<7, true>(p, firth, leverage); break;
        case 8: newton<8, true>(p, firth, leverage); break;
        default: newton<0, true>(p, firth, leverage);
    }
}

LAW_SIMD void Lanes::move(int p, const double* f) {
    const V a = get(f);
    for (int j = 0; j < p; ++j) be.set(j, be[j] + a * g[j]);
    for (size_t o = 0; o < size(); o += W) put(&u[o], get(&u[o]) + a * get(&du[o]));
}

// Log likelihood (up to a term of the counts alone) where the last step leads: at the rates of the last score, and what the step adds to it, up to second order. Also counts what it does to the
// spread of the donor effects around their mode, which is of first order as long as they have not reached it.
// For likelihoods all lanes stop just before their final move. No trajectory
// reads another's inputs. A stopped lane therefore repeats precisely its
// terminal proposal while the others finish, including its donor shifts and
// factorization. Keep its inputs (and signed zeros), not a donor tape.
LAW_SIMD void Lanes::advance(int p, const double* f) {
    const V a = get(f);
    const M on = less(all(0.0), a);
    for (int j = 0; j < p; ++j) be.set(j, pick(on, be[j] + a * g[j], be[j]));
    for (size_t o = 0; o < size(); o += W) {
        const V r = get(&u[o]);
        put(&u[o], pick(on, r + a * get(&du[o]), r));
    }
}

// Log likelihood to second order, where that terminal step leads, including
// its first-order change to the spread of donor effects around their mode.
LAW_SIMD void Lanes::loglik(int p, double* ll) const {
    const bool even = wt == one, dense = !compact;
    V s = all(0.0);
    for (int d = 0; d < D; ++d) {
        const size_t o = (size_t)d * W;
        const V z = get(&du[o]);
        const V i = get(&ip[o]), m = get(&mu[o]), n = get(c + o), v = get(&iu[o]), uu = get(&u[o]);
        V h = z, e = get(l + o) + uu;
        if (dense) { const double* x = X + (size_t)d * P; for (int j = 0; j < p; ++j) { h += x[j] * g[j]; e += x[j] * be[j]; } }
        else for (int j = 0; j < p; ++j) { const V xj = entry(d, j); h += xj * g[j]; e += xj * be[j]; }
        e = lesser(e, all(40.0));
        const V part = n * e - m - 0.5 * (uu * uu * i - vlog(v)) + (n - m) * h - uu * z * i
                       - 0.5 * (z * z * i + m * h * h + (1.0 - v) * h * (1.0 + 0.5 * v * h));
        s += even ? part : get(wt + o) * part;
    }
    put(ll, s);
}

// The corrected fit (firth) stops when a step changes no log rate by tol, the likelihood fit when a step adds less than tol to twice the log likelihood.
void Lanes::run(int p, bool firth, int maxit, double tol, double* ll) {
    double was[W] = {}, f[W], final[W] = {};
    bool go[W];
    std::fill_n(go, W, true);
    std::fill(back.a.begin(), back.a.end(), 0.0);
    for (int it = 0; it < maxit; ++it) {
        step(p, firth, false);
        bool left = false;
        for (int i = 0; i < W; ++i) {
            if (!go[i]) { f[i] = 0.0; continue; }
            double turn = 0.0;
            for (int j = 0; j < p; ++j) { turn += back.at(j, i) * g.at(j, i); back.at(j, i) = g.at(j, i); }
            f[i] = (mx[i] <= 1.5 ? 1.0 : 1.5 / mx[i]) * (turn < 0.0 && 2.0 * mx[i] > was[i] ? 0.5 : 1.0);
            was[i] = mx[i];
            if ((firth ? mx[i] : gain[i]) < tol || it == maxit - 1) {
                go[i] = false;
                if (ll) { final[i] = f[i]; f[i] = 0.0; }
                else for (size_t j = 0; j < low(p, 0); ++j) F.at(j, i) = A.at(j, i);
            } else left = true;
        }
        // Residual callers (no ll) read the moments on the last block pass,
        // not on each lane's last pass. Keep moving those genes at once.
        if (!ll) move(p, f);
        else if (left) advance(p, f);
        else {
            loglik(p, ll);
            std::copy_n(A.a.data(), low(p, 0) * W, F.a.data());
            move(p, final);
        }
        if (!left) return;
    }
}

// Where a gene's donor variance E is likely to lie, and the coordinate in which its likelihood is smooth: y(E) = mean of log(E + s_j) over four values s_j that have the
// mean and the spread of the donors' log counting variances.


LAW_INLINE V coordinate(V E, const double* s, V* slope) {  // slope: dy / d log E
    const V a = E + get(s), b = E + get(s + W), c = E + get(s + 2 * W), d = E + get(s + 3 * W), ab = a * b, cd = c * d, q = ab * cd;
    *slope = 0.25 * E * ((a + b) * cd + (c + d) * ab) / q;
    return 0.25 * vlog(q);
}

// Most likely log donor variance x of W genes, by joint steps of coefficients, donor effects and x until none is larger than tol: score and information of the restricted likelihood,
// near enough to place the points of the exact one.
LAW_SIMD void locate(Lanes& f, int p, double lowest, double highest, double tol, double* xio, Look* out) {
    V x = get(xio), S1 = all(0.0), fr = S1, one = S1, live = all(1.0), cap = all(2.5), prev_s = all(0.0);
    const bool gw = f.gw_packed;
    double buf[W];
    for (int it = 0; it < 25; ++it) {
        const M on = less(all(0.0), live);
        const V E = vexp(x);
        put(buf, E); f.variance(buf);
        f.step(p, true, true);
        const V mx = get(f.mx);
        put(buf, live * pick(less(all(1.5), mx), 1.5 / larger(mx, all(1.5)), all(1.0)));
        f.move(p, buf);
        V I = all(0.0), a = I, b = I, c = I;
        for (int d = 0; d < f.D; ++d) {
            const size_t o = (size_t)d * W;
            const V v = get(&f.iu[o]), uu = get(&f.u[o]), w = get(f.wt + o), r = E * get(&f.mu[o]) * v;
            const V lev_raw = get(&f.lev[o]);
            const V k1 = gw ? lesser(lev_raw / larger(w, all(1e-30)), all(1.0)) : lesser(lev_raw, all(1.0));
            const V wk = gw ? (w * k1) : k1;
            const V q = 1.0 - k1, z = uu * get(&f.ip[o]), rq = r * q;
            a += w * (E * z * z - rq - r * v * uu) - wk * v * v * z * E;
            I += w * r * rq; b += w * rq; c += w * q;
        }
        S1 = pick(on, a, S1); fr = pick(on, b, fr); one = pick(on, c, one);
        const V raw = a / larger(I, all(1e-300));
        const V ap = vabs(prev_s);
        cap = pick(on, pick(less(raw * prev_s, all(0.0)), pick(less(ap * 0.5, vabs(raw)), lesser(cap, ap) * 0.5, cap), cap), cap);
        const V s = within(x + lesser(larger(raw, -cap), cap), lowest, highest) - x;
        prev_s = pick(on, s, prev_s);
        live = pick(less(larger(vabs(s), mx), all(tol)), all(0.0), live);
        if (sum(live) == 0.0 || it == 24) break;
        x += live * s;
    }
    V n = all(0.0), some = n, a = n, b = n, tot = n;
    for (int d = 0; d < f.D; ++d) {
        const size_t o = (size_t)d * W;
        V e = get(f.l + o) + get(&f.u[o]);
        for (int j = 0; j < p; ++j) e += f.entry(d, j) * f.be[j];
        const V w = get(f.wt + o), on = pick(less(all(0.0), w), all(1.0), all(0.0)), t = within(vlog(vexp(within(-e, -40.0, 690.0)) + get(f.pc + o)), lowest, highest + 1.0);
        n += gw ? w : on; some += pick(less(all(0.0), get(f.c + o)), gw ? w : on, all(0.0)); tot += w; a += w * t; b += w * t * t;
    }
    for (int i = 0; i < W; ++i) {
        const double free = std::max(n[i] - p, 1.0), q = std::min(std::max(fr[i] / std::max(one[i], 1e-300), 1e-12), 1.0 - 1e-9), E = std::exp(x[i]), s = E * (1.0 - q) / q;
        Look& r = out[i];
        xio[i] = r.x = x[i]; r.s = s; r.free = free; r.some = std::min(std::max(some[i] - p, 1.0), free);
        r.S = (E + s) * std::max(1.0 + S1[i] / (q * free), 1e-3);
        r.mean = a[i] / std::max(tot[i], 1e-300); r.sd = std::sqrt(std::max(b[i] / std::max(tot[i], 1e-300) - r.mean * r.mean, 0.0));
    }
}

// Ends of the range in which -(free / 2) (y + S exp(-y)), y = log(E + s), lies within `nats` of its top.
static inline void ends(const Look& r, double low, double high, double nats, double* lo, double* hi) {
    const double a = std::log(std::exp(low) + r.s), b = std::log(std::exp(high) + r.s), top = std::min(std::max(std::log(r.S), a), b), k = r.S * std::exp(-top);
    double z = 2.0 * nats / r.some + 1.0;  // to the right: z + k (exp(-z) - 1) = 2 nats / some
    for (int it = 0; it < 30; ++it) { const double e = std::exp(-z), s = (z + k * (e - 1.0) - 2.0 * nats / r.some) / std::max(1.0 - k * e, 1e-9); z -= s; if (std::fabs(s) < 1e-6) break; }
    *hi = top + z >= b ? high : std::log(std::max(std::exp(top + z) - r.s, std::exp(low)));
    if (top <= a) { *lo = low; return; }
    z = 1.0;  // to the left: k (exp(z) - 1) - z = 2 nats / free
    for (int it = 0; it < 60; ++it) { const double n = std::log((2.0 * nats / r.free + z) / k + 1.0), s = std::fabs(n - z); z = n; if (s < 1e-6) break; }
    *lo = top - z <= a ? low : std::log(std::max(std::exp(top - z) - r.s, std::exp(low)));
}

struct NodeFits {  // of W genes: at every node log variance, log likelihood, last coefficient, variance; at some: signed root of the likelihood ratio less that coefficient
    std::vector<double> x, ll, b, v, r, fu, du, nu, nu_;
    Vec fb, db, nb, nb_, c;
    double s[4 * W], mid[W], half[W];
    NodeFits(int D, int p, int N) : x((size_t)N * W), ll((size_t)N * W), b((size_t)N * W), v((size_t)N * W), r((size_t)N * W), fu((size_t)D * W), du((size_t)D * W), nu((size_t)D * W), nu_((size_t)D * W),
        fb(p), db(p), nb(p), nb_(p), c((size_t)4 * N) {}
};

// to + (to - from) * a, and `from` becomes `to`: the next start on the line through two fits
LAW_SIMD void ahead(size_t n, const double* a, double* to, double* from) { const V f = get(a); for (size_t o = 0; o < n; o += W) { const V t = get(to + o); put(to + o, t + f * (t - get(from + o))); put(from + o, t); } }
LAW_SIMD void add(size_t n, double* to, const double* a) { for (size_t o = 0; o < n; o += W) put(to + o, get(to + o) + get(a + o)); }
LAW_SIMD void difference(size_t n, const double* a, const double* b, double* to) { for (size_t o = 0; o < n; o += W) put(to + o, get(a + o) - get(b + o)); }

constexpr double PI = 3.14159265358979323846;

// N Chebyshev points between the log variances lo and hi of W genes.
LAW_SIMD void place(NodeFits& o, int N, const Look* const* look, const double* lo, const double* hi) {
    static const double Z[4] = {-1.3767, -0.3246, 0.3246, 1.3767};  // four equally likely values that stand for a normal distribution
    V slope;
    for (int j = 0; j < 4; ++j) for (int i = 0; i < W; ++i) o.s[j * W + i] = std::exp(look[i]->mean + Z[j] * look[i]->sd);
    const V a = coordinate(vexp(get(lo)), o.s, &slope), z = coordinate(vexp(get(hi)), o.s, &slope), mid = 0.5 * (a + z), half = 0.5 * (z - a);
    put(o.mid, mid); put(o.half, half);
    put(&o.x[(size_t)(N - 1) * W], get(hi)); put(&o.x[0], get(lo));
    for (int k = N - 2; k > 0; --k) {  // Newton, kept between bounds that close in
        const V goal = mid - std::cos(PI * k / (N - 1)) * half;
        V L = get(lo), H = get(&o.x[(size_t)(k + 1) * W]), x = 0.5 * (L + H), live = all(1.0);
        for (int it = 0; it < 60; ++it) {
            const V e = coordinate(vexp(x), o.s, &slope) - goal;
            const M up = less(all(0.0), e);
            H = pick(up, x, H); L = pick(up, L, x);
            V t = x - e / larger(slope, all(1e-12));
            t = pick(less(L, t), pick(less(t, H), t, 0.5 * (L + H)), 0.5 * (L + H));
            t = pick(less(all(0.0), live), t, x);
            live = pick(less(all(1e-9), vabs(t - x)), live, all(0.0));
            x = t;
            if (sum(live) == 0.0) break;
        }
        put(&o.x[(size_t)k * W], x);
    }
}

// The three fits of W genes at the nodes: corrected at all of them, likelihood fits with and without the tested columns at every `every`-th. Several tested columns have a joint
// likelihood ratio, but no coefficient or sign of their own: whatever basis they are given in, results are the same.
// A corrected path never reads a signed likelihood root.  Save just the
// points that can be asked for by the full and null fits below.
// Corrected and conditional fits share the corrected solution at each of H
// anchors. The corrected path does not read the conditional solution: only
// the latter needs these checkpoints. A tape lives for one vector of genes.
struct Tape {
    int p, cap, H;  // design columns, padded donors, anchors
    std::vector<double> y;
    Tape(int cols, int donors, int anchors) : p(cols), cap(donors), H(anchors), y((size_t(p) + cap) * H * W) {}
    double* point(int j) { return y.data() + (size_t(p) + cap) * W * j; }
    const double* point(int j) const { return y.data() + (size_t(p) + cap) * W * j; }
    void save(int j, const Lanes& f) {
        double* v = point(j);
        std::copy_n(f.be.a.data(), size_t(p) * W, v);
        std::copy_n(f.u.data(), f.size(), v + size_t(p) * W);
    }
};

// Distance beyond the last two fits, in units of their spacing.
static inline void extend(const double* x, int k, int step, double* a) {
    for (int i = 0; i < W; ++i) a[i] = k >= 2 * step ? std::min((x[i] - x[i - step * W]) / std::max(x[i - step * W] - x[i - 2 * step * W], 1e-9), 2.0) : 0.0;
}

static void corrected(Lanes& f, NodeFits& o, Tape& path, int p, int q, int N, int every) {
    const size_t n = f.size(), np = (size_t)p * W;
    double E[W], a[W];
    for (int k = 0; k < N; ++k) {
        const double* x = &o.x[(size_t)k * W];
        for (int i = 0; i < W; ++i) E[i] = std::exp(x[i]);
        f.variance(E);
        if (k == 0) { f.begin(p); o.fb = f.be; o.fu = f.u; }
        else { extend(x, k, 1, a); ahead(np, a, f.be.a.data(), o.fb.a.data()); ahead(n, a, f.u.data(), o.fu.data()); }
        double *l = &o.ll[(size_t)k * W], *v = &o.v[(size_t)k * W], *b = &o.b[(size_t)k * W];
        f.run(p, true, 60, 1e-2, l);
        for (int i = 0; i < W; ++i) { l[i] -= f.half_logdet(p, i); v[i] = f.tested_var(p, q, i); b[i] = q == 1 ? f.be.at(p - 1, i) : 0.0; }
        if (k % every == 0) path.save(k / every, f);
    }
}

// Without and with the tested columns at every saved start. The previous
// *difference* is continued as in the interleaved calculation. Lane i may
// now have a different neighbour but its own sums have the same order.
static void conditional(Lanes& f, NodeFits& o, const Tape& path, int p, int q, int N, int every) {
    const size_t n = f.size(), np = (size_t)p * W;
    double E[W], ll1[W], ll0[W], a[W], y[W];
    for (int k = 0; k < N; k += every) {
        const double* x = &o.x[(size_t)k * W];
        for (int i = 0; i < W; ++i) E[i] = std::exp(x[i]);
        f.variance(E);
        const double *cb = path.point(k / every), *cu = cb + np;
        const double *v = &o.v[(size_t)k * W], *b = &o.b[(size_t)k * W];
        std::copy_n(cb, np, f.be.a.data()); std::copy_n(cu, n, f.u.data());
        if (k) { add(np, f.be.a.data(), o.db.a.data()); add(n, f.u.data(), o.du.data()); }
        f.run(p, false, 60, 1e-3, ll1);
        for (int i = 0; i < W; ++i) { y[i] = q == 1 ? f.be.at(p - 1, i) : 0.0; ll0[i] = 0.0; }
        difference(np, f.be.a.data(), cb, o.db.a.data());
        difference(n, f.u.data(), cu, o.du.data());
        if (p > q) {
            std::copy_n(cb, np, f.be.a.data()); std::copy_n(cu, n, f.u.data());
            if (k) {
                extend(x, k, every, a);
                ahead(np, a, o.nb.a.data(), o.nb_.a.data()); ahead(n, a, o.nu.data(), o.nu_.data());
                add(np, f.be.a.data(), o.nb.a.data()); add(n, f.u.data(), o.nu.data());
            }
            f.run(p - q, false, 60, 1e-3, ll0);
            difference(np, f.be.a.data(), cb, o.nb.a.data());
            difference(n, f.u.data(), cu, o.nu.data());
            if (k == 0) { o.nb_ = o.nb; o.nu_ = o.nu; }
        }
        for (int i = 0; i < W; ++i) o.r[(size_t)(k / every) * W + i] = (y[i] < 0.0 ? -1.0 : 1.0) * std::sqrt(std::max(2.0 * (ll1[i] - ll0[i]), 0.0) * v[i]) - b[i];
    }
}

// The interpolation check takes a maximum with this discrepancy. When it
// alone rejects the grid, no likelihood ratio can change the retry.
LAW_SIMD static void last_values(const NodeFits& o, int N, const double* cn, double* left) {
    double a[W] = {}, b[W] = {};
    for (int k = 0; k < N; ++k) {
        const double* l = &o.ll[size_t(k) * W];
        const double x = cn[(N - 1) * N + k], y = cn[(N - 2) * N + k];
        for (int i = 0; i < W; ++i) { a[i] += x * l[i]; b[i] += y * l[i]; }
    }
    for (int i = 0; i < W; ++i) left[i] = std::fabs(a[i]) + std::fabs(b[i]);
}

// A second range or degree used to own a copy of every donor column in
// its work list. Gather just the W columns that a worker is about to fit.
struct Revisit {
    std::vector<double> c, w, a;
    LAW_SIMD void take(Lanes& f, const Node& n, const int64_t* id) {
        for (int i = 0; i < W; ++i) {
            const int64_t g = id[i];
            for (int k = 0; k < n.p; ++k) f.be.at(k, i) = n.be[((g / W) * n.p + k) * W + g % W];
        }
        f.gw_packed = false;
        if (n.gw_valid) {
            int n_max = 0;
            bool all_cached = true;
            for (int i = 0; i < W; ++i) {
                const GWBlock& blk = n.gw_blocks[(size_t)(id[i] / W)];
                if (blk.n_rows <= 0) { all_cached = false; break; }
                const int cnt = blk.count[id[i] % W];
                f.support.count[i] = cnt;
                if (cnt > n_max) n_max = cnt;
            }
            if (all_cached && use_compact(n_max, n.D, n.p)) {
                const size_t sz = (size_t)n_max * W;
                auto& s = f.support;
                s.donor.resize(sz); s.c.resize(sz); s.l.resize(sz); s.wt.resize(sz); s.pc.resize(sz); s.x.resize(sz * n.p);
                for (int i = 0; i < W; ++i) {
                    const GWBlock& blk = n.gw_blocks[(size_t)(id[i] / W)];
                    const int si = (int)(id[i] % W), cnt = blk.count[si];
                    for (int d = 0; d < n_max; ++d) {
                        const size_t dst = (size_t)d * W + i, src = (size_t)d * W + si;
                        if (d < cnt) {
                            s.donor[dst] = blk.donor[src]; s.c[dst] = blk.c[src]; s.l[dst] = blk.l[src]; s.wt[dst] = blk.wt[src]; s.pc[dst] = blk.pc[src];
                            for (int k = 0; k < n.p; ++k) s.x[((size_t)d * n.p + k) * W + i] = blk.x[((size_t)d * n.p + k) * W + si];
                        } else {
                            s.donor[dst] = -1; s.c[dst] = s.l[dst] = s.wt[dst] = s.pc[dst] = 0.0;
                            for (int k = 0; k < n.p; ++k) s.x[((size_t)d * n.p + k) * W + i] = 0.0;
                        }
                    }
                }
                f.D = n_max; f.compact = true; f.gw_packed = true;
                f.c = s.c.data(); f.l = s.l.data(); f.pc = s.pc.data(); f.wt = s.wt.data();
                return;
            }
        }
        if (!n.pairs.empty()) {
            PairView columns[W];
            for (int i = 0; i < W; ++i) columns[i] = n.pairs[id[i]];
            if (!n.gw_groups.empty()) {
                f.D = f.support.arrange_pairs_gw(n, columns);
                if (f.D != n.D) {
                    f.compact = true; f.gw_packed = true;
                    f.c = f.support.c.data(); f.l = f.support.l.data(); f.pc = f.support.pc.data(); f.wt = f.support.wt.data();
                    return;
                }
            }
            f.from_pairs(columns, n.D);
            return;
        }
        const bool off = !n.off.empty(), has_pc = !n.pc.empty() || !n.psi_g.empty(), weight = !n.wt.empty();
        const size_t size = size_t(n.D) * W;
        c.resize(size); if (has_pc) a.resize(size); if (weight) w.resize(size);
        size_t source[W]; double ps_id[W] = {};
        for (int i = 0; i < W; ++i) { source[i] = n.at(id[i] / W) + id[i] % W; if (!n.psi_g.empty()) ps_id[i] = n.psi_g[(size_t)id[i]]; }
        for (size_t d = 0; d < size; d += W) {
            if (!n.psi_g.empty() && n.pc.empty()) {
                const V ps_v = get(ps_id);
                put(&a[d], even(vlog(1.0 + n.rho_d[d / W] * ps_v)));
            }
            for (int i = 0; i < W; ++i) {
                const size_t src = source[i] + d, dest = d + i;
                c[dest] = n.c[src];
                if (!n.pc.empty()) a[dest] = n.pc[src];
                if (weight) w[dest] = n.wt[src];
                if (off) f.own[dest] = n.level[dest] + n.off[src];
            }
        }
        f.c = c.data(); f.l = off ? f.own.data() : n.level.data();
        f.pc = has_pc ? a.data() : n.none.data(); f.wt = weight ? w.data() : n.one.data();
        f.D = weight ? f.support.arrange(n.D, n.p, f.wt, f.c, f.l, f.pc, f.X) : n.D;
        f.compact = f.D != n.D;
        if (f.compact) {
            f.c = f.support.c.data(); f.l = f.support.l.data();
            f.pc = f.support.pc.data(); f.wt = f.support.wt.data();
        }
    }
};

struct Grid {
    Lanes f;
    NodeFits o;
    Tape path;
    int64_t slot[W], id[W];
    double lo[W], hi[W];
    Grid(const Node& n, int N, int H) : f(n), o(n.D, n.p, N), path(n.p, n.D, H) {}
};

// One partial vector. Repack an accepted column only when a neighbour was
// rejected. A transition between packed and unpacked products first flushes
// the vector: the two implementations have different reduction orders.
struct Pending : Grid {
    int filled = 0;
    Pending(const Node& n, int N, int H) : Grid(n, N, H) { f.D = 0; }
    void push(const Grid& g, int j, int N) {
        const int i = filled++, p = f.P, rows = g.f.rows(j);
        f.compact = g.f.compact; f.gw_packed = g.f.gw_packed;
        Observed& r = f.support;
        if (rows > f.D) {
            f.D = rows;
            const size_t size = f.size();
            r.c.resize(size); r.l.resize(size); r.pc.resize(size); r.wt.resize(size);
            if (f.compact) r.x.resize(size * p);
            f.c = r.c.data(); f.l = r.l.data(); f.pc = r.pc.data(); f.wt = r.wt.data();
        }
        r.count[i] = rows;
        slot[i] = g.slot[j]; id[i] = g.id[j]; lo[i] = g.lo[j]; hi[i] = g.hi[j];
        o.mid[i] = g.o.mid[j]; o.half[i] = g.o.half[j];
        for (int k = 0; k < 4; ++k) o.s[k * W + i] = g.o.s[k * W + j];
        for (int k = 0; k < N; ++k) {
            const int x = k * W + i, y = k * W + j;
            o.x[x] = g.o.x[y]; o.ll[x] = g.o.ll[y]; o.b[x] = g.o.b[y]; o.v[x] = g.o.v[y];
        }
        for (int k = 0; k < path.H; ++k) {
            double* a = path.point(k); const double* b = g.path.point(k);
            for (size_t d = 0; d < (size_t(p) + rows) * W; d += W) a[d + i] = b[d + j];
        }
        for (size_t d = 0; d < size_t(rows) * W; d += W) {
            const size_t a = d + i, b = d + j;
            r.c[a] = g.f.c[b]; r.l[a] = g.f.l[b]; r.pc[a] = g.f.pc[b]; r.wt[a] = g.f.wt[b];
        }
        if (f.compact) for (size_t k = 0; k < size_t(rows) * p * W; k += W) r.x[k + i] = g.f.support.x[k + j];
    }
    void seal(int N) {
        while (filled < W) push(*this, filled - 1, N);
        if (!f.compact) return;
        Observed& r = f.support;
        for (int i = 0; i < W; ++i) for (int d = r.count[i]; d < f.D; ++d) {
            const size_t a = size_t(d) * W + i;
            r.c[a] = r.l[a] = r.wt[a] = r.pc[a] = 0.;
            for (int j = 0; j < f.P; ++j) r.x[(size_t(d) * f.P + j) * W + i] = 0.;
            for (int k = 0; k < path.H; ++k) path.point(k)[(size_t(f.P) + d) * W + i] = 0.;
        }
    }
};

LAW_INLINE V polynomial(const double* c, int n, V t) {  // sum of c_m T_m(t), Clenshaw's way
    V a = all(0.0), b = a;
    for (int m = n - 1; m > 0; --m) { const V s = 2.0 * t * a - b + get(c + m * W); b = a; a = s; }
    return t * a - b + get(c);
}

// Values at K points, evenly spaced in coordinate / fine + log variance / flat, of the polynomials through the fits at the nodes: the first term follows a posterior, which is
// `fine` wide where donors make most of the variance and wider where counting hides them; the second the bells of the learned distribution. cn, ch: from values at the nodes
// to coefficients of Chebyshev polynomials. left (W): how much the last two terms still change: log likelihood, or root of the likelihood ratio in standard deviations at the top.
LAW_SIMD void interpolate(NodeFits& o, int N, int H, int K, const double* cn, const double* ch, double fine, double flat, const double* lo, const double* hi, const int64_t* id, const bool* skip,
                          double* xo, double* A, double* bt, double* co, double* va, double* left) {
    double *cl = o.c.a.data(), *cb = cl + (size_t)N * W, *cv = cb + (size_t)N * W, *cr = cv + (size_t)N * W, lv[W];
    const V mid = get(o.mid), half = get(o.half);
    V slope;
    std::fill(o.c.a.begin(), o.c.a.end(), 0.0);
    const auto more = [](double* to, double w, const double* v) { for (int i = 0; i < W; ++i) to[i] += w * v[i]; };
    for (int k = 0; k < N; ++k) {
        put(lv, vlog(get(&o.v[(size_t)k * W])) - (mid - std::cos(PI * k / (N - 1)) * half));  // log variance less the coordinate: nearly constant
        for (int m = 0; m < N; ++m) { const double w = cn[m * N + k]; more(cl + m * W, w, &o.ll[(size_t)k * W]); more(cb + m * W, w, &o.b[(size_t)k * W]); more(cv + m * W, w, lv); }
    }
    for (int k = 0; k < H; ++k) for (int m = 0; m < H; ++m) more(cr + m * W, ch[m * H + k], &o.r[(size_t)k * W]);
    for (int i = 0; i < W; ++i) {
        int top = 0;
        for (int k = 1; k < N; ++k) if (o.ll[(size_t)k * W + i] > o.ll[(size_t)top * W + i]) top = k;
        const auto last = [i](const double* c, int n) { return std::fabs(c[(size_t)(n - 1) * W + i]) + std::fabs(c[(size_t)(n - 2) * W + i]); };
        left[i] = std::max(last(cl, N), last(cr, H) / std::sqrt(o.v[(size_t)top * W + i]));
    }
    const V a = (mid - half) / fine + get(lo) / flat, z = (mid + half) / fine + get(hi) / flat, scale = 1.0 / larger(half, all(1e-300));
    V x = get(hi);
    for (int k = K - 1; k >= 0; --k) {
        if (k == 0) x = get(lo);
        V y = coordinate(vexp(x), o.s, &slope), live = all(1.0);
        if (k > 0 && k < K - 1)
            for (int it = 0; it < 60; ++it) {  // convex and rising: Newton's steps come down from the point above and cannot pass the goal
                const V s = live * (y / fine + x / flat - (a + (z - a) * ((double)k / (K - 1)))) / (slope / fine + 1.0 / flat);
                x -= s;
                y = coordinate(vexp(x), o.s, &slope);
                live = pick(less(all(1e-7), vabs(s)), live, all(0.0));
                if (sum(live) == 0.0) break;
            }
        const V t = within((y - mid) * scale, -1.0, 1.0);
        const V fl = polynomial(cl, N, t) - vlog(slope / fine + 1.0 / flat), fb = polynomial(cb, N, t), fv = vexp(polynomial(cv, N, t) + y), fr = polynomial(cr, H, t) + fb;
        for (int i = 0; i < W; ++i) if (!skip[i]) { const size_t w = (size_t)id[i] * K + k; xo[w] = x[i]; A[w] = fl[i]; co[w] = fb[i]; va[w] = fv[i]; bt[w] = fr[i]; }
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

// Log likelihood of a count c with log rate e plus a normal effect of variance f (integrated out by Laplace's method; constants left out). u: effect at the mode, start and result.
LAW_INLINE V marginal(V c, V e, V f, V& u) {
    const V m0 = vexp(within(e, -700.0, 40.0));
    V live = all(1.0);
    for (int it = 0; it < 40; ++it) {
        const V m = m0 * vexp(within(u, -40.0, 40.0)), s = live * within((u - f * (c - m)) / (1.0 + f * m), -3.0, 3.0);
        u -= s;
        live = pick(less(all(1e-2), vabs(s)), live, all(0.0));  // the next step would be a ten-thousandth
        if (sum(live) == 0.0) break;
    }
    const V m = m0 * vexp(within(u, -40.0, 40.0));
    return c * (e + u) - m - 0.5 * (u * u / f + vlog(1.0 + f * m));
}

// One donor's effect in one gene may, rarely, have variance sizes[j] (J) more than the gene's donors: adds to t (J, W) `part` times how much more likely that makes the donor's count, given the
// other donors: one where they say nothing about it.
LAW_SIMD static void others(const Lanes& f, int d, int J, const double* sizes, double part, double* t) {
    const size_t o = (size_t)d * W;
    const V w = get(&f.ww[o]), h = lesser(get(&f.lev[o]), all(1.0)), left = 1.0 - h, far = h / larger(left, all(1e-12)) / larger(w, all(1e-300)), c = get(f.c + o);  // far: variance of what the others predict
    V e = get(f.l + o);
    for (int j = 0; j < f.P; ++j) e += f.entry(d, j) * f.be[j];
    e -= within(far * get(f.wt + o) * (c - get(&f.mu[o])), -20.0, 20.0);
    const V see = pick(less(all(1e-6), left), pick(less(all(0.0), w), all(1.0), all(0.0)), all(0.0));
    const V base = get(&f.ph[o]) + far, m = vexp(within(e, -700.0, 40.0));
    V u = base * m / (1.0 + base * m) * vlog((c + 0.5) / (m + 0.5));
    const V l0 = marginal(c, e, base, u);
    for (int j = 0; j < J; ++j) put(t + (size_t)j * W, get(t + (size_t)j * W) + part * vexp(see * within(marginal(c, e, base + sizes[j], u) - l0, -300.0, 300.0)));
}


// Counts as they were added up: whole numbers of 1, 2 or 4 bytes, or doubles; `width` values per row.
struct Source {
    const void* at; int type; int64_t width;
    template <class F> void rows(F f) const {  // f(pointer of the right type)
        switch (type) {
            case 1: f(static_cast<const uint8_t*>(at)); break;
            case 2: f(static_cast<const uint16_t*>(at)); break;
            case 4: f(static_cast<const uint32_t*>(at)); break;
            default: f(static_cast<const double*>(at));
        }
    }
};
constexpr int64_t TILE = 512;  // genes at a time

LAW_SIMD int64_t products(const int8_t* a, const int8_t* b, int64_t n) {
    int64_t s = 0;
    for (int64_t k = 0; k < n; k += 4096) { int32_t t = 0; const int64_t z = std::min(k + 4096, n); for (int64_t i = k; i < z; ++i) t += (int32_t)a[i] * (int32_t)b[i]; s += t; }
    return s;
}

inline double phi0(double z) { return 0.39894228040143267794 * std::exp(-0.5 * z * z); }

// E[(|beta| - delta)^2 beyond the threshold] for beta ~ N(m, s^2)
inline double excess2(double m, double s2, double delta) {
    if (s2 <= 0.0) { const double a = std::max(std::fabs(m) - delta, 0.0); return a * a; }
    const double s = std::sqrt(s2), a = m - delta, b = -m - delta;
    return (a * a + s2) * norm_cdf(a / s) + a * s * phi0(a / s) + (b * b + s2) * norm_cdf(b / s) + b * s * phi0(b / s);
}

// P(|standard noise| > z) from a table on a uniform grid of z; 1 if z is no number.
struct Tail {
    const double* t; int nz; double inv; double zmax; double t_end; double slope;
    Tail(const double* t_, int nz_, double inv_) : t(t_), nz(nz_), inv(inv_), zmax((nz_ - 1) / inv_), t_end(t_[nz_ - 1]), slope(0.0) {
        if (t_end > 1e-295 && nz_ >= 3 && t_[nz_ - 2] > t_end)
            slope = std::log(t_[nz_ - 2] / t_end) / std::log((double)(nz_ - 1) / (double)(nz_ - 2));
    }
    double at(double z) const {
        if (z <= 0.0) return t[0];
        const double x = z * inv;
        if (x < (double)(nz - 1)) { const int i = (int)x; return t[i] + (x - i) * (t[i + 1] - t[i]); }
        if (slope > 0.0) return std::max(1e-300, t_end * std::pow(z / zmax, -slope));
        return t_end;
    }
    double inv_at(double pval) const {
        if (pval >= t[0]) return 0.0;
        if (pval <= t_end) {
            if (slope > 0.0) return zmax * std::pow(t_end / std::max(pval, 1e-300), 1.0 / slope);
            return zmax;
        }
        int lo = 0, hi = nz - 1;
        while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (t[mid] > pval) lo = mid; else hi = mid; }
        const double d = t[lo] - t[hi], frac = d > 0.0 ? (t[lo] - pval) / d : 0.0;
        return ((double)lo + frac) / inv;
    }
    static double signed_half(double z, double p) { return z >= 0.0 ? 0.5 * p : 1.0 - 0.5 * p; }
};

template <class T> LAW_INLINE V between(const T* t, V x, V last) {  // the values t at places x (first place if x is no number), on lines between whole numbers
    double at[W], lo[W], hi[W];
    put(at, lesser(last, larger(all(0.0), x)));
    for (int i = 0; i < W; ++i) { const int k = (int)at[i]; lo[i] = (double)t[k]; hi[i] = (double)t[k + 1]; at[i] -= k; }
    const V l = get(lo);
    return l + get(at) * (get(hi) - l);
}

// p (n) += w P(|standard noise| > x[j] a), n a multiple of W.
LAW_SIMD static void tails(int n, const double* x, double a, double w, const Tail& tail, double* p) {
    if (tail.slope <= 0.0) {
        const V most = all(tail.nz - 1.000001), f = all(a * tail.inv);
        for (int j = 0; j < n; j += W) put(p + j, get(p + j) + w * between(tail.t, get(x + j) * f, most));
    } else {
        for (int j = 0; j < n; ++j) p[j] += w * tail.at(x[j] * a);
    }
}

// Pairs of a donor variance and an effect size of one gene, W side by side: an observed effect z has the weight w exp(-h z^2) and the evidence a z^2 + b under one.
struct Pairs {
    int n = 0;  // filled up to a multiple of W with pairs of weight zero
    std::vector<double> w, h, a, b, z2, po;
    Vec t, u;
    Pairs(size_t most, int J) : w(most + W), h(most + W), a(most + W), b(most + W), z2(most + W), po(most + W), t((size_t)J), u((size_t)J) {}
    void clear() { n = 0; }
    // Of n pairs with squared effects z2: variance v of the estimate, variance s of the effect, shares p, q coefficients; l: how much of an estimate remains.
    LAW_SIMD void set(int n_, int q, const double* v, const double* s, const double* p, double* l) {
        n = (n_ + W - 1) / W * W;
        for (int i = 0; i < n; i += W) {
            const V vi = get(v + i), si = get(s + i), in = 1.0 / (vi + si), li = si * in;
            put(&w[i], get(p + i) * vexp(0.5 * q * vlog(in))); put(&h[i], 0.5 * in); put(&a[i], li * li / vi); put(&b[i], (double)q * li); put(l + i, li);
        }
    }
    // Weights po at squared effects z2 (one of every pair), relative to a common factor, their sum, and the sum of po (a z2 + b).
    LAW_SIMD void at(double* tot, double* s) {
        V least = all(std::numeric_limits<double>::infinity());
        for (int i = 0; i < n; i += W) least = lesser(least, pick(less(all(0.0), get(&w[i])), get(&h[i]) * get(&z2[i]), least));
        double mn = least[0];
        for (int i = 1; i < W; ++i) mn = std::min(mn, least[i]);
        if (!std::isfinite(mn)) mn = 0.0;
        V x = all(0.0), y = x;
        for (int i = 0; i < n; i += W) { const V z = get(&z2[i]), p = get(&w[i]) * vexp(mn - get(&h[i]) * z); put(&po[i], p); x += p; y += p * (get(&a[i]) * z + get(&b[i])); }
        *tot = sum(x); *s = sum(y);
    }
    // With weights po: the effect that remains of an estimate b, and the probability that it is negative. v, l: as in `set`.
    LAW_SIMD void sign(const double* b, const double* v, const double* l, const Tail& tail, double* kept, double* below) const {
        const V most = all(tail.nz - 1.000001);
        V x = all(0.0), y = x;
        for (int i = 0; i < n; i += W) {
            const V bi = get(b + i), li = get(l + i), p = get(&po[i]), half = 0.5 * between(tail.t, vabs(bi) * vsqrt(li / get(v + i)) * tail.inv, most);
            x += p * li * bi; y += p * pick(less(bi, all(0.0)), 1.0 - half, half);
        }
        *kept = sum(x); *below = sum(y);
    }
    // The same two sums at J effects common to all pairs: z[0], then `even` multiples of z[1], then one after the other larger by the factor 2^(1/4). Weights of evenly spaced effects
    // follow from each other by two products, those of a squared effect twice as large by one.
    LAW_MEMBER void take_pt(int j, V wi, V ai, V bi, V e, double zj) {
        const V p = wi * e; t.set(j, t[j] + p); u.set(j, u[j] + p * (ai * (zj * zj) + bi));
    }
    LAW_SIMD void along(int J, int even, const double* z, double* tot, double* s) {
        double least = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) if (w[i] > 0.0 && h[i] < least) least = h[i];
        std::fill(t.a.begin(), t.a.end(), 0.0); std::fill(u.a.begin(), u.a.end(), 0.0);
        for (int i = 0; i < n; i += W) {
            const V wi = get(&w[i]), hi = larger(get(&h[i]) - least, all(0.0)), ai = get(&a[i]), bi = get(&b[i]);
            if (J > 0) take_pt(0, wi, ai, bi, vexp(-(hi * (z[0] * z[0]))), z[0]);
            if (J > 1) {
                V e = vexp(-(hi * (z[1] * z[1])));
                const V g = e * e;
                V r = g * e;
                for (int j = 1; j <= even && j < J; ++j) { take_pt(j, wi, ai, bi, e, z[j]); e *= r; r *= g; }
                V f = even + 2 < J ? vexp(-(hi * (z[even + 2] * z[even + 2]))) : all(0.0);
                for (int j = even + 1; j < J; j += 2) { take_pt(j, wi, ai, bi, e, z[j]); if (j + 1 < J) take_pt(j + 1, wi, ai, bi, f, z[j + 1]); e *= e; f *= f; }
            }
        }
        for (int j = 0; j < J; ++j) { tot[j] = sum(t[j]); s[j] = sum(u[j]); }
    }
};

// Distributions of the log donor variance: J bells with evenly spaced centres and one width.
struct Bells {
    const int J; const double first, iw, d;
    Bells(int J_, double first_, double step, double width) : J(J_), first(first_), iw(1.0 / width), d(step / width) {}
    LAW_MEMBER V bell(V x, int j) const { const V u = iw * (x - first) - j * d; return vexp(-0.5 * (u * u)); }
    LAW_SIMD void sums(int K, const double* x, const double* a, double* r) const {  // over the K points, weighted by a
        for (int j = 0; j < J; ++j) r[j] = 0.0;
        for (int k = 0; k < K; k += W) {
            double v[W], w[W];
            for (int i = 0; i < W; ++i) { v[i] = x[k + i < K ? k + i : K - 1]; w[i] = k + i < K ? a[k + i] : 0.0; }
            for (int j = 0; j < J; ++j) r[j] += sum(get(w) * bell(get(v), j));
        }
    }
    LAW_SIMD void at(int K, const double* x, double* H) const {  // (J, K)
        for (int k = 0; k < K; k += W) {
            double v[W], h[W];
            const int m = std::min(W, K - k);
            for (int i = 0; i < W; ++i) v[i] = x[k + std::min(i, m - 1)];
            for (int j = 0; j < J; ++j) { put(h, bell(get(v), j)); for (int i = 0; i < m; ++i) H[(size_t)j * K + k + i] = h[i]; }
        }
    }
};

inline uint64_t mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
inline double unit64(uint64_t key) { return ((double)(mix64(key) >> 11) + 0.5) * (1.0 / 9007199254740992.0); }

// Likelihoods of G genes under n kinds, W genes side by side.
struct Kinds {
    const int64_t G; const int n;
    Raw<double> L;
    Kinds(int64_t G_, int n_) : G(G_), n(n_) {
        const int64_t groups = (G + W - 1) / W, one = (int64_t)n * W;
        L.make((size_t)(groups * one));
        #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
        for (int64_t i = 0; i < groups; ++i) std::fill_n(&L[(size_t)(i * one)], (size_t)one, 1.0);
    }
    double& at(int64_t g, int k) { return L[((size_t)(g / W) * n + k) * W + (size_t)(g % W)]; }
};

// Shares of the kinds under which genes are most likely.
struct Shares {
    static constexpr int N = 8;  // groups of genes at a time
    const int64_t G; const int n; const double* L;
    std::vector<double> y, t;
    explicit Shares(const Kinds& k) : G(k.G), n(k.n), L(&k.L[0]), y(k.n), t((size_t)k.n * N * W) {}
    // For genes a..b-1 and shares th: adds their posterior shares r to R and, if asked for, r r' to H (lower half; the rest is not touched); returns their log likelihood.
    LAW_SIMD double add(const double* th, int64_t a, int64_t b, double* R, double* H) {
        double ll = 0.0;
        for (int64_t i = a / W; i * W < b; i += N) {
            const int c = (int)std::min<int64_t>(N, (b + W - 1) / W - i);
            V lg = all(0.0);
            for (int j = 0; j < c; ++j) {
                const double* l = L + (size_t)(i + j) * n * W;
                double* r = &t[(size_t)j * W];
                V s = all(0.0), on = all(1.0);
                for (int k = 0; k < n; ++k) { const V x = th[k] * get(l + (size_t)k * W); put(r + (size_t)k * N * W, x); s += x; }
                const int64_t g = (i + j) * W;
                if (g < a || g + W > b) for (int m = 0; m < W; ++m) if (g + m < a || g + m >= b) on[m] = 0.0;
                lg += on * vlog(s);
                const V f = on / s;
                if (R) for (int k = 0; k < n; ++k) put(r + (size_t)k * N * W, get(r + (size_t)k * N * W) * f);
            }
            ll += sum(lg);
            if (!R) continue;
            for (int k = 0; k < n; ++k) {
                const double* x = &t[(size_t)k * N * W];
                V s = all(0.0);
                for (int j = 0; j < c; ++j) s += get(x + (size_t)j * W);
                R[k] += sum(s);
                for (int l = 0; H && l <= k; l += 4) {  // four products at a time
                    const double* z[4]; V q[4];
                    for (int m = 0; m < 4; ++m) { z[m] = &t[(size_t)std::min(l + m, k) * N * W]; q[m] = all(0.0); }
                    for (int j = 0; j < c; ++j) { const V p = get(x + (size_t)j * W); for (int m = 0; m < 4; ++m) q[m] += p * get(z[m] + (size_t)j * W); }
                    for (int m = 0; m < 4 && l + m <= k; ++m) H[k * n + l + m] += sum(q[m]);
                }
            }
        }
        return ll;
    }
    // One step of the shares, given R and H (overwritten) from genes of total weight w and `extra` more genes of every kind: EM, slow but sure (H null); or Newton for log th, no
    // share changing by more than a factor e^2 at once or falling below what the extra genes give it. Returns the log likelihood it should gain, infinite if the step was cut short.
    double step(double w, double extra, const double* R, double* H, double* th) {
        const double all = w + n * extra;
        if (!H) { for (int k = 0; k < n; ++k) th[k] = (R[k] + extra) / all; return std::numeric_limits<double>::infinity(); }
        for (int k = 0; k < n; ++k) {
            y[k] = R[k] + extra - all * th[k];
            H[k * n + k] += extra;
            for (int l = 0; l <= k; ++l) {
                double z = H[k * n + l];
                for (int i = 0; i < l; ++i) z -= H[k * n + i] * H[l * n + i];
                H[k * n + l] = k == l ? std::sqrt(std::max(z, 1e-300)) : z / H[l * n + l];
            }
        }
        double mx = 0.0, tot = 0.0, gain = 0.0;
        for (int k = 0; k < n; ++k) { for (int i = 0; i < k; ++i) y[k] -= H[k * n + i] * y[i]; y[k] /= H[k * n + k]; gain += y[k] * y[k]; }
        for (int k = n - 1; k >= 0; --k) { for (int i = k + 1; i < n; ++i) y[k] -= H[i * n + k] * y[i]; y[k] /= H[k * n + k]; mx = std::max(mx, std::fabs(y[k])); }
        const double f = mx > 2.0 ? 2.0 / mx : 1.0;
        for (int k = 0; k < n; ++k) { th[k] = std::max(th[k] * std::exp(f * y[k]), extra / all); tot += th[k]; }
        for (int k = 0; k < n; ++k) th[k] /= tot;
        return mx > 2.0 ? std::numeric_limits<double>::infinity() : 0.5 * gain;
    }
    // The shares under which all genes, and `extra` more of every kind, are most likely: a strictly concave problem with one solution. Newton steps from the shares th or, if
    // `fresh`, from even ones after five rounds of EM, until one should gain less than tol. Returns the log likelihood of the genes at the last shares looked at.
    double solve(double extra, double tol, bool fresh, double* th) {
        constexpr int64_t part = 1024;  // genes
        const int64_t parts = (G + part - 1) / part;
        const size_t size = (size_t)n * (n + 1);
        std::vector<double> sums((size_t)parts * size), lls((size_t)parts), all(size);
        if (fresh) std::fill(th, th + n, 1.0 / n);
        double ll = 0.0;
        for (int it = 0; it < 200; ++it) {
            const bool newton = !fresh || it >= 5;
#ifdef _OPENMP
            #pragma omp parallel num_threads(iso_rt::active_workers())
            {
                const ThreadNoSubnormals guard;
                Shares f(*this);
                #pragma omp for schedule(static)
                for (int64_t i = 0; i < parts; ++i) {
                    double* s = &sums[(size_t)i * size];
                    std::fill_n(s, size, 0.0);
                    lls[(size_t)i] = f.add(th, i * part, std::min((i + 1) * part, G), s, newton ? s + n : nullptr);
                }
            }
#else
            law_mt::run_workers_static(parts, [&](int, int, auto&& _mt_next) {
                const ThreadNoSubnormals guard;
                Shares f(*this);
                _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
                    for (int64_t i = _mt_lo; i < _mt_hi; ++i) {
                        double* s = &sums[(size_t)i * size];
                        std::fill_n(s, size, 0.0);
                        lls[(size_t)i] = f.add(th, i * part, std::min((i + 1) * part, G), s, newton ? s + n : nullptr);
                    }
                });
            });
#endif
            std::fill(all.begin(), all.end(), 0.0); ll = 0.0;
            for (int64_t i = 0; i < parts; ++i) { ll += lls[(size_t)i]; for (size_t j = 0; j < size; ++j) all[j] += sums[(size_t)i * size + j]; }
            if (step((double)G, extra, all.data(), newton ? all.data() + n : nullptr, th) < tol) break;
        }
        return ll;
    }
};

}  // namespace law

// Weighted median of n values with positive weights (value, weight), rearranged: the mean of the smallest value up to which half of the weight lies and the smallest with more than half. 0 if there are none.
namespace law {
static double median(std::pair<double, double>* a, int64_t n) {
    typedef std::pair<double, double> P;
    double tot = 0.0, below = 0.0, up = 0.0, at = 0.0;
    for (int64_t i = 0; i < n; ++i) tot += a[i].second;
    if (n == 0) return 0.0;
    const double half = 0.5 * tot * (1.0 - 1e-12);
    int64_t lo = 0, hi = n;
    for (;;) {  // the value lies in lo..hi-1; below: weight of smaller ones left out
        const double x = a[lo].first, y = a[lo + (hi - lo) / 2].first, z = a[hi - 1].first, m = std::max(std::min(x, y), std::min(std::max(x, y), z));
        double less = 0.0, same = 0.0;
        P* const first = std::partition(a + lo, a + hi, [&](const P& v) { return v.first < m; });
        for (P* i = a + lo; i < first; ++i) less += i->second;
        if (below + less >= half && first > a + lo) { hi = first - a; continue; }
        P* const last = std::partition(first, a + hi, [&](const P& v) { return v.first <= m; });
        for (P* i = first; i < last; ++i) same += i->second;
        up = below + less + same; at = m;
        if (up >= half || last == a + hi) break;
        below = up; lo = last - a;
    }
    if (up > 0.5 * tot * (1.0 + 1e-12)) return at;
    double next = std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < n; ++i) if (a[i].first > at) next = std::min(next, a[i].first);
    return std::isfinite(next) ? 0.5 * (at + next) : at;
}
}  // namespace law

// Weighted median of every row of Y (R, G); W: weights (R, G), or (G) for all rows if `one`. Values of weight 0 do not count; a row without weight gives 0.
extern "C" ISOCLINE_API void law_medians_c(int64_t R, int64_t G, const double* Y, const double* W, int one, double* out) {
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        std::vector<std::pair<double, double>> a;
        #pragma omp for schedule(dynamic, 1)
        for (int64_t r = 0; r < R; ++r) {
            a.clear();
            for (int64_t g = 0; g < G; ++g) { const double w = one ? W[g] : W[r * G + g]; if (w > 0.0) a.emplace_back(Y[r * G + g], w); }
            out[r] = law::median(a.data(), (int64_t)a.size());
        }
    }
}

// Per-donor low-mean Fano intercept k_d (OpenMP parallel across donors; exact match to Python `_begin`).
extern "C" ISOCLINE_API void law_per_donor_scan_c(
    int64_t D, int64_t G, const void* counts, int type, const int64_t* rows,
    const double* y2, const double* yl, const double* Z, double* out_k
) {
    law::Source{counts, type, G}.rows([&](auto data) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(iso_rt::active_workers())
        {
            const law::ThreadNoSubnormals guard;
            std::vector<double> Fv, xv, Bv;
            std::vector<std::pair<double, double>> buf;
            #pragma omp for schedule(dynamic, 1)
            for (int64_t d = 0; d < D; ++d) {
#else
        law_mt::run_chunks((int)D, 1, [&](int d_lo, int d_hi) {
            const law::ThreadNoSubnormals guard;
            std::vector<double> Fv, xv, Bv;
            std::vector<std::pair<double, double>> buf;
            for (int64_t d = d_lo; d < d_hi; ++d) {
#endif
                const size_t base = (size_t)rows[d] * (size_t)G;
                const double* z = Z + (size_t)d * 9;
                const double nd = z[1], h = z[7] / std::max(1.0 - z[8], 1e-300);
                double bmax = 0.0;
                Fv.clear(); xv.clear(); Bv.clear();
                for (int64_t g = 0; g < G; ++g) {
                    const size_t t = base + (size_t)g;
                    const double s = law::even_count((double)data[t]);
                    const double a = s / nd, u = z[2] * (z[0] * yl[t] - a);
                    const double b = (nd - 1.0 - z[5]) * a - z[6] * u;
                    if (b > bmax) bmax = b;
                    const double q = h * std::max(s * s - y2[t], 0.0);
                    if (b > 0.0 && q > 0.0) {
                        const double v = u - z[3] * a;
                        Fv.push_back(y2[t] - nd * (a * a + u * u - z[4] * (v * v)));
                        xv.push_back(q);
                        Bv.push_back(b);
                    }
                }
                const double thresh = 1e-9 * bmax;
                int64_t m = 0;
                for (size_t g = 0; g < Bv.size(); ++g) {
                    const double b = Bv[g], q = xv[g];
                    if (b > thresh && q > 0.0) {
                        Fv[m] = 1.0 + (Fv[g] - b) / b;
                        xv[m] = q / b;
                        Bv[m] = b;
                        ++m;
                    }
                }
                if (m < 3) { out_k[d] = std::numeric_limits<double>::quiet_NaN(); continue; }
                buf.clear(); buf.reserve((size_t)m);
                for (int64_t i = 0; i < m; ++i) {
                    const double w = std::sqrt(Bv[i]);
                    if (w > 0.0) buf.emplace_back(Fv[i], w);
                }
                double k = std::max(law::median(buf.data(), (int64_t)buf.size()), 1.0);
                double slope = 0.0;
                for (int it = 0; it < 200; ++it) {
                    const double lk = k, ls = slope;
                    buf.clear();
                    for (int64_t i = 0; i < m; ++i) {
                        const double noise = k * std::sqrt(k / Bv[i] + 2.0 / nd);
                        const double w = xv[i] / (noise + slope * xv[i]);
                        if (w > 0.0) buf.emplace_back((Fv[i] - k) / xv[i], w);
                    }
                    slope = std::max(law::median(buf.data(), (int64_t)buf.size()), 0.0);
                    buf.clear();
                    for (int64_t i = 0; i < m; ++i) {
                        const double noise = k * std::sqrt(k / Bv[i] + 2.0 / nd);
                        const double w = 1.0 / (noise + slope * xv[i]);
                        if (w > 0.0) buf.emplace_back(Fv[i] - slope * xv[i], w);
                    }
                    k = std::max(law::median(buf.data(), (int64_t)buf.size()), 1.0);
                    if (std::fabs(k - lk) <= 1e-7 * k && std::fabs(slope - ls) <= 1e-7 * slope) break;
                }
                out_k[d] = std::max(k, 1.0);
            }
#ifdef _OPENMP
        }
#else
        });
#endif
    });
}
namespace law {
template <class T, class F> static inline void gather(const T* from, F at, int64_t n, double* to) {  // n values, filled up to a multiple of W with the last one
    for (int64_t g = 0; g < n; ++g) to[g] = (double)from[at(g)];
    for (int64_t g = n; g % W; ++g) to[g] = to[n - 1];
}

// Donor d of the groups a..z-1 of a node, from the counts c of its genes and, unless null, log exposures, weights, and variance within the donor: pc or log(1 + rho psi). Q (p, D): see law_open_c.
LAW_SIMD static void enter(Node& n, int64_t a, int64_t z, int d, double per, double size, double rho, const double* Q, const double* c, const double* off, const double* wt, const double* pc, const double* psi) {
    for (int64_t b = a; b < z; ++b) {
        const size_t t = n.at(b) + (size_t)d * W, o = (size_t)(b - a) * W;
        double x[W];
        for (int i = 0; i < W; ++i) x[i] = even_count(c[o + i] / per);
        V l = all(size);
        std::memcpy(&n.c[t], x, sizeof(x));
        put(&n.u[t], all(0.0));
        if (off) { const V v = even(get(off + o)); put(&n.off[t], v); l += v; }
        if (wt) put(&n.wt[t], even(get(wt + o)));
        (void)rho; (void)psi; if (pc) put(&n.pc[t], even(get(pc + o)));
        const V y = vlog(get(x) + 0.5) - l;
        for (int j = 0; j < n.p; ++j) { double* be = &n.be[((size_t)b * n.p + j) * W]; put(be, get(be) + Q[(size_t)j * n.D + d] * y); }
    }
}
}  // namespace law

// A node: G genes, the columns order[g] < span of what is given: counts (rows `row` (D) and columns `col` (span) of a source, each row divided by per[row]), log sizes LL (D), design X (D, p; the
// last q columns tested) with pseudo-inverse Q (p, D), log exposures relative to the sizes off, weights wt, variance within donors pc ((D, span) or null) or, as log(1 + rho psi), of every
// donor and gene. Fits start from least squares of the log rates.
extern "C" ISOCLINE_API void* law_open_c(
    int64_t D, int64_t G, int p, int q, const void* C, int type, int64_t width, const int64_t* row, const int64_t* col, const double* per, int64_t span, const double* LL, const double* X, const double* Q,
    const double* off, const double* wt, const double* pc, const double* rho, const double* psi, const int64_t* order
) {
    std::unique_ptr<law::Node> n;
    try {
        n.reset(new law::Node((int)D, G, p, q, X));
        if (off) n->off.make(n->size());
        if (wt) n->wt.make(n->size());
        if (pc) n->pc.make(n->size());
        else if (psi) {
            n->rho_d.assign(rho, rho + D);
            n->psi_g.resize((size_t)G);
            n->psi_b.assign((size_t)n->B * law::W, 0.0);
            for (int64_t g = 0; g < G; ++g) {
                const double ps = psi[order[g]];
                n->psi_g[(size_t)g] = ps;
                n->psi_b[(size_t)(g / law::W) * law::W + (g % law::W)] = ps;
            }
            for (int64_t b = 0; b < n->B; ++b) {
                const int m_f = n->filled(b);
                for (int i = m_f; i < law::W; ++i) n->psi_b[(size_t)b * law::W + i] = n->psi_b[(size_t)b * law::W + m_f - 1];
            }
        }
    } catch (const std::bad_alloc&) { return nullptr; }
    for (int64_t d = 0; d < D; ++d) std::fill_n(&n->level[(size_t)d * law::W], law::W, LL[d]);
    law::Source{C, type, width}.rows([&](auto* counts) {
        #pragma omp parallel num_threads(iso_rt::active_workers())
        {
            std::vector<double> buf((size_t)5 * law::TILE);
            double *cb = buf.data(), *ob = cb + law::TILE, *wb = ob + law::TILE, *pb = wb + law::TILE, *sb = pb + law::TILE;
            #pragma omp for schedule(static)
            for (int64_t a = 0; a < n->B; a += law::TILE / law::W) {  // donor by donor for some groups at a time: rows of the source are read in order
                const int64_t z = std::min<int64_t>(a + law::TILE / law::W, n->B), from = a * law::W, many = std::min(z * law::W, G) - from;
                const int64_t* at = order + from;
                const auto own = [at](int64_t g) { return at[g]; };
                if (psi) law::gather(psi, own, many, sb);
                for (int64_t d = 0; d < D; ++d) {
                    law::gather(counts + row[d] * width, [at, col](int64_t g) { return col[at[g]]; }, many, cb);
                    if (off) law::gather(off + d * span, own, many, ob);
                    if (wt) law::gather(wt + d * span, own, many, wb);
                    if (pc) law::gather(pc + d * span, own, many, pb);
                    law::enter(*n, a, z, (int)d, per[d], LL[d], psi ? rho[d] : 0.0, Q, cb, off ? ob : nullptr, wt ? wb : nullptr, pc ? pb : nullptr, psi ? sb : nullptr);
                }
            }
        }
    });
    return n.release();
}

extern "C" ISOCLINE_API void law_close_c(void* node) { delete static_cast<law::Node*>(node); }

// Donors' sizes change by the factor exp(m) (D); zero (q) or null: what this takes from the tested coefficients.

LAW_SIMD static void fill_factored_pc(int D, const double* rho_d, const double* ps_b, double* out_pc) {
    using law::V; using law::get; using law::put; using law::even; using law::vlog;
    const V ps = get(ps_b);
    for (int d = 0; d < D; ++d) put(out_pc + (size_t)d * law::W, even(vlog(1.0 + rho_d[d] * ps)));
}

LAW_SIMD static void ensure_gw_cache(law::Node& n) {
    if (n.gw_valid || n.gw_groups.empty() || !n.wt.empty()) return;
    if (n.pairs.empty()) {
        for (auto& grp : n.gw_groups) {
            std::sort(grp.begin(), grp.end(), [&](int a, int b) {
                const double la = n.level[(size_t)a * law::W], lb = n.level[(size_t)b * law::W];
                return la != lb ? la < lb : a < b;
            });
        }
        if (n.pc.empty() && n.psi_b.empty() && n.off.empty()) {
            n.gw_full_rules.resize(n.gw_groups.size());
            std::vector<std::pair<double, double>> tmp_lp;
            std::vector<double> tmp_w((size_t)(3 * n.D));
            for (size_t gi = 0; gi < n.gw_groups.size(); ++gi) {
                const auto& grp = n.gw_groups[gi];
                tmp_lp.clear();
                tmp_lp.reserve(grp.size());
                for (int d : grp) tmp_lp.emplace_back(n.level[(size_t)d * law::W], 0.0);
                law::GWRule& fr = n.gw_full_rules[gi];
                fr.M = ((int)grp.size() > law::GW_NODES) ? law::golub_welsch_1d((int)tmp_lp.size(), tmp_lp.data(), tmp_w.data(), fr.l, fr.pc, fr.wt) : 0;
            }
        } else {
            n.gw_full_rules.clear();
        }
    }
    n.gw_blocks.resize((size_t)n.B);
    auto build_one = [&](law::Observed& obs, std::vector<double>& own_l, std::vector<double>& own_pc, int64_t b) {
        law::GWBlock& blk = n.gw_blocks[(size_t)b];
        int nr = n.D;
        if (!n.pairs.empty()) {
            nr = obs.arrange_pairs_gw(n, &n.pairs[b * law::W], &blk.grp_rep);
        } else {
            const size_t o = n.at(b);
            const double* c0 = &n.c[o];
            const double* pc0 = n.none.data();
            if (!n.pc.empty()) pc0 = &n.pc[o];
            else if (!n.psi_b.empty()) {
                fill_factored_pc(n.D, n.rho_d.data(), &n.psi_b[(size_t)b * law::W], own_pc.data());
                pc0 = own_pc.data();
            }
            const double* l0 = n.level.data();
            if (!n.off.empty()) {
                for (size_t i = 0; i < (size_t)n.D * law::W; ++i) own_l[i] = n.level[i] + n.off[o + i];
                l0 = own_l.data();
            }
            nr = obs.arrange_gw(n, c0, l0, pc0, &blk.grp_rep);
        }
        if (nr != n.D) {
            blk.n_rows = nr;
            std::copy_n(obs.count, law::W, blk.count);
            blk.donor.assign(obs.donor.begin(), obs.donor.end()); blk.c.assign(obs.c.begin(), obs.c.end()); blk.l.assign(obs.l.begin(), obs.l.end()); blk.wt.assign(obs.wt.begin(), obs.wt.end()); blk.pc.assign(obs.pc.begin(), obs.pc.end()); blk.x.assign(obs.x.begin(), obs.x.end());
        } else {
            blk.n_rows = 0;
        }
    };
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        law::Observed obs;
        std::vector<double> own_l(n.pairs.empty() ? (size_t)n.D * law::W : 0), own_pc(!n.psi_b.empty() && n.pc.empty() ? (size_t)n.D * law::W : 0);
        #pragma omp for schedule(dynamic, 8)
        for (int64_t b = 0; b < n.B; ++b) build_one(obs, own_l, own_pc, b);
    }
#else
    law_mt::run_workers((int64_t)n.B, 8, [&](int, int, auto&& _mt_next) {
        const law::ThreadNoSubnormals guard;
        law::Observed obs;
        std::vector<double> own_l(n.pairs.empty() ? (size_t)n.D * law::W : 0), own_pc(!n.psi_b.empty() && n.pc.empty() ? (size_t)n.D * law::W : 0);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t b = _mt_lo; b < _mt_hi; ++b) build_one(obs, own_l, own_pc, b);
        });
    });
#endif
    n.gw_valid = true;
}

extern "C" ISOCLINE_API void law_shift_c(void* node, const double* m, const double* zero) {
    law::Node& n = *static_cast<law::Node*>(node);
    for (int d = 0; d < n.D; ++d) for (int i = 0; i < law::W; ++i) n.level[(size_t)d * law::W + i] += m[d];
    if (!zero) n.look_valid = false;
    for (int64_t b = 0; zero && b < n.B; ++b) for (int j = 0; j < n.q; ++j) for (int i = 0; i < law::W; ++i) n.be[((size_t)b * n.p + n.p - n.q + j) * law::W + i] -= zero[j];
    if (n.gw_valid) {
        bool uniform_in_groups = true;
        for (const auto& grp : n.gw_groups) {
            const double m0 = m[grp[0]];
            for (int d : grp) if (m[d] != m0) { uniform_in_groups = false; break; }
            if (!uniform_in_groups) break;
        }
        if (uniform_in_groups) {
            for (int64_t b = 0; b < n.B; ++b) {
                law::GWBlock& blk = n.gw_blocks[(size_t)b];
                if (blk.n_rows <= 0) continue;
                const size_t sz = (size_t)blk.n_rows * law::W;
                for (size_t t = 0; t < sz; ++t) {
                    const int rd = blk.grp_rep[t];
                    if (rd >= 0) blk.l[t] += m[rd];
                }
            }
        } else {
            n.gw_valid = false;
        }
    }
}

// A first look: every gene's most likely log donor variance x, searched from `from`, and its log likelihood A (G, K) at the points `grid`, near enough to learn from all genes. Only every `every`-th
// eight genes are looked at; for the others fits get no more than a start.
extern "C" ISOCLINE_API void law_look_c(void* node, double from, double low, double high, int K, const double* grid, int64_t every, double* x, double* A) {
    law::Node& n = *static_cast<law::Node*>(node);
    ensure_gw_cache(n);
    std::vector<double> egrid((size_t)K);
    for (int k = 0; k < K; ++k) egrid[(size_t)k] = std::exp(grid[k]);
    if (every == 1) { n.look_cache.resize((size_t)n.G); n.look_valid = false; }
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        law::Look r[law::W];
        double E[law::W];
        #pragma omp for schedule(dynamic, 8)
        for (int64_t b = 0; b < n.B; ++b) {
            double* y = &n.x[(size_t)b * law::W];
            for (int i = 0; i < law::W; ++i) { y[i] = from; E[i] = std::exp(from); }
            f.coefficients(n, b, true); f.variance(E); f.begin(n.p);
            if (b % every == 0) law::locate(f, n.p, low, high, 0.1, y, r);
            f.give(n, b);
            for (int i = 0; b % every == 0 && i < n.filled(b); ++i) {
                const size_t g = (size_t)b * law::W + i;
                if (every == 1) n.look_cache[g] = r[i];
                x[g] = r[i].x;
                for (int k = 0; k < K; ++k) { const double t = egrid[(size_t)k] + r[i].s; A[g * K + k] = -0.5 * r[i].free * (std::log(t) + r[i].S / t); }
            }
        }
    }
#else
    law_mt::run_workers((int64_t)(n.B), 8, [&](int, int, auto&& _mt_next) {

        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        law::Look r[law::W];
        double E[law::W];
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t b = (int64_t)_mt_lo; b < (int64_t)_mt_hi; ++b) {

            double* y = &n.x[(size_t)b * law::W];
            for (int i = 0; i < law::W; ++i) { y[i] = from; E[i] = std::exp(from); }
            f.coefficients(n, b, true); f.variance(E); f.begin(n.p);
            if (b % every == 0) law::locate(f, n.p, low, high, 0.1, y, r);
            f.give(n, b);
            for (int i = 0; b % every == 0 && i < n.filled(b); ++i) {
                const size_t g = (size_t)b * law::W + i;
                if (every == 1) n.look_cache[g] = r[i];
                x[g] = r[i].x;
                for (int k = 0; k < K; ++k) { const double t = egrid[(size_t)k] + r[i].s; A[g * K + k] = -0.5 * r[i].free * (std::log(t) + r[i].S / t); }
            }
        
            }
        });

        });
#endif
    if (every == 1) { n.look_valid = true; n.look_low = low; n.look_high = high; }
}

// Fits at one donor variance E per gene. Results: coefficients (G, p), variance of the tested ones (G); if asked for, standardised donor effects R in steps of 1/16, for gene g and donor d
// in row order[g] and column unit[d] of S, and lone (G): the largest factor by which the variance of the contrast would grow if one donor's effect had variance `wide` more,
// as far as its residual could not show it.
extern "C" ISOCLINE_API void law_fit_c(void* node, const double* E, double* coef, double* var, int8_t* R, const int64_t* order, const int64_t* unit, int64_t S, double wide, double* lone, double tol) {
    law::Node& n = *static_cast<law::Node*>(node);
    ensure_gw_cache(n);
    using law::W;
    const int p = n.p, q = n.q;
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        double e[W], t[W];
        std::vector<double> z((size_t)p);
        #pragma omp for schedule(dynamic, 8)
        for (int64_t b = 0; b < n.B; ++b) {
            for (int i = 0; i < W; ++i) e[i] = E[std::min(b * W + i, n.G - 1)];
            const bool need_indiv = (R != nullptr || lone != nullptr);
            f.take(n, b, true); f.variance(e);
            if (f.gw_packed) f.begin(p);
            f.run(p, true, 100, tol > 0.0 ? tol : 1e-6, nullptr);
            if (need_indiv && f.gw_packed) f.polish_indiv(n, b, p, e);
            f.give(n, b);
            const int m = n.filled(b);
            for (int i = 0; i < m; ++i) {
                const size_t g = (size_t)b * W + i;
                var[g] = f.tested_var(p, q, i);
                for (int j = 0; j < p; ++j) coef[g * p + j] = f.be.at(j, i);
                if (R && f.compact) for (int d = 0; d < n.D; ++d) R[order[g] * S + unit[d]] = 0;
                if (R) for (int d = 0; d < f.rows(i); ++d) {
                    const size_t o = (size_t)d * W + i;
                    const double r = f.wt[o] > 0.0 ? f.u[o] * f.ip[o] / std::sqrt(std::max(f.mu[o] * f.iu[o], 1e-300)) : 0.0;
                    R[order[g] * S + unit[f.donor(d, i)]] = (int8_t)std::nearbyint(std::min(std::max(16.0 * r, -127.0), 127.0));
                }
                if (!lone) continue;
                if (!f.compact && i == 0) f.lone_dense(p, q, wide, t);
                else if (f.compact) {
                    t[i] = 0.0;
                    for (int d = 0; d < f.rows(i); ++d) {
                        double own; const double seen = f.leverage(d, i, z.data(), &own), w = f.ww[(size_t)d * W + i];
                        t[i] = std::max(t[i], w * w * own * wide / (1.0 + wide * seen));
                    }
                }
                lone[g] = t[i];
            }
        }
    }
#else
    law_mt::run_workers((int64_t)(n.B), 8, [&](int, int, auto&& _mt_next) {

        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        double e[W], t[W];
        std::vector<double> z((size_t)p);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t b = (int64_t)_mt_lo; b < (int64_t)_mt_hi; ++b) {

            for (int i = 0; i < W; ++i) e[i] = E[std::min(b * W + i, n.G - 1)];
            const bool need_indiv = (R != nullptr || lone != nullptr);
            f.take(n, b, true); f.variance(e);
            if (f.gw_packed) f.begin(p);
            f.run(p, true, 100, tol > 0.0 ? tol : 1e-6, nullptr);
            if (need_indiv && f.gw_packed) f.polish_indiv(n, b, p, e);
            f.give(n, b);
            const int m = n.filled(b);
            for (int i = 0; i < m; ++i) {
                const size_t g = (size_t)b * W + i;
                var[g] = f.tested_var(p, q, i);
                for (int j = 0; j < p; ++j) coef[g * p + j] = f.be.at(j, i);
                if (R && f.compact) for (int d = 0; d < n.D; ++d) R[order[g] * S + unit[d]] = 0;
                if (R) for (int d = 0; d < f.rows(i); ++d) {
                    const size_t o = (size_t)d * W + i;
                    const double r = f.wt[o] > 0.0 ? f.u[o] * f.ip[o] / std::sqrt(std::max(f.mu[o] * f.iu[o], 1e-300)) : 0.0;
                    R[order[g] * S + unit[f.donor(d, i)]] = (int8_t)std::nearbyint(std::min(std::max(16.0 * r, -127.0), 127.0));
                }
                if (!lone) continue;
                if (!f.compact && i == 0) f.lone_dense(p, q, wide, t);
                else if (f.compact) {
                    t[i] = 0.0;
                    for (int d = 0; d < f.rows(i); ++d) {
                        double own; const double seen = f.leverage(d, i, z.data(), &own), w = f.ww[(size_t)d * W + i];
                        t[i] = std::max(t[i], w * w * own * wide / (1.0 + wide * seen));
                    }
                }
                lone[g] = t[i];
            }
        
            }
        });

        });
#endif
}

// Where "no change" lies seen from every gene, at donor variances E. The tested coefficients are held at zero, the others and the donor effects at their best, then all take one step: what it does to
// the tested ones, b (G, q), is their score over its information. If nothing changes its mean is zero and its variance v (G), however few the molecules, while an estimate from counts of 0 and 1 has
// neither. How far (G) a gene is from the zero: twice the log likelihood that it costs; the square of a score would take one molecule where a tenth was expected for a large effect. top (G): log
// likelihood with the tested coefficients at their best, found if first (it does not depend on where the zero is), else given. The state of the fits is left as it was.
extern "C" ISOCLINE_API void law_scores_c(void* node, const double* E, int first, double* top, double* b, double* v, double* far) {
    law::Node& n = *static_cast<law::Node*>(node);
    ensure_gw_cache(n);
    using law::W;
    const int p = n.p, q = n.q;
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        double e[W], ll[W];
        #pragma omp for schedule(dynamic, 8)
        for (int64_t k = 0; k < n.B; ++k) {
            for (int i = 0; i < W; ++i) e[i] = E[std::min(k * W + i, n.G - 1)];
            if (first) {
                f.take(n, k, true); f.variance(e);
                if (f.gw_packed) f.begin(p);
                f.run(p, false, 100, 1e-6, ll);
                std::copy_n(ll, n.filled(k), top + k * W);
            }
            f.take(n, k, true); f.variance(e);
            for (int j = p - q; j < p; ++j) for (int i = 0; i < W; ++i) f.be.at(j, i) = 0.0;
            if (first || f.gw_packed) f.begin(p - q);
            f.run(p - q, false, 100, 1e-6, ll);
            f.step(p, false, false);
            f.F = f.A;
            for (int i = 0; i < n.filled(k); ++i) {
                const int64_t g = k * W + i;
                v[g] = f.tested_var(p, q, i);
                far[g] = std::max(2.0 * (top[g] - ll[i]), 0.0);
                for (int j = 0; j < q; ++j) b[g * q + j] = f.g.at(p - q + j, i);
            }
        }
    }
#else
    law_mt::run_workers((int64_t)(n.B), 8, [&](int, int, auto&& _mt_next) {

        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        double e[W], ll[W];
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t k = (int64_t)_mt_lo; k < (int64_t)_mt_hi; ++k) {

            for (int i = 0; i < W; ++i) e[i] = E[std::min(k * W + i, n.G - 1)];
            if (first) {
                f.take(n, k, true); f.variance(e);
                if (f.gw_packed) f.begin(p);
                f.run(p, false, 100, 1e-6, ll);
                std::copy_n(ll, n.filled(k), top + k * W);
            }
            f.take(n, k, true); f.variance(e);
            for (int j = p - q; j < p; ++j) for (int i = 0; i < W; ++i) f.be.at(j, i) = 0.0;
            if (first || f.gw_packed) f.begin(p - q);
            f.run(p - q, false, 100, 1e-6, ll);
            f.step(p, false, false);
            f.F = f.A;
            for (int i = 0; i < n.filled(k); ++i) {
                const int64_t g = k * W + i;
                v[g] = f.tested_var(p, q, i);
                far[g] = std::max(2.0 * (top[g] - ll[i]), 0.0);
                for (int j = 0; j < q; ++j) b[g * q + j] = f.g.at(p - q + j, i);
            }
        
            }
        });

        });
#endif
}

// Median over genes of what every donor's log count differs by from its rate without donor effect, weighted by information, at donor variances E.
namespace law {
LAW_SIMD static void offset(const Node& n, const double* E, int d, std::vector<std::pair<double, double>>& a, std::vector<int64_t>* idx = nullptr) {
    const double* x = &n.X[(size_t)d * n.p];
    double y[W], h[W], e[W];
    for (int64_t b = 0; b < n.B; ++b) {
        const size_t o = n.at(b) + (size_t)d * W;
        for (int i = 0; i < W; ++i) e[i] = E[std::min(b * W + i, n.G - 1)];
        const V c = get(&n.c[o]); if (sum(c) == 0.0) continue;
        const V pc_v = !n.pc.empty() ? get(&n.pc[o]) : (!n.psi_b.empty() ? even(vlog(1.0 + n.rho_d[(size_t)d] * get(&n.psi_b[(size_t)b * W]))) : all(0.0));
        const V w = n.wt.empty() ? all(1.0) : get(&n.wt[o]), f = get(e) + pc_v;
        V r = n.off.empty() ? all(n.level[(size_t)d * W]) : n.level[(size_t)d * W] + get(&n.off[o]);
        for (int j = 0; j < n.p; ++j) r += x[j] * get(&n.be[((size_t)b * n.p + j) * W]);
        r = lesser(r, all(40.0));
        const V m = vexp(r);
        put(y, vlog(larger(c, all(1e-300))) - r); put(h, pick(less(all(0.0), c), w * m / (1.0 + f * m), all(0.0)));
        for (int i = 0; i < n.filled(b); ++i) if (h[i] > 0.0) { a.emplace_back(y[i], h[i]); if (idx) idx->push_back(b * W + i); }
    }
}

// Adds what the design leaves of T (D, B * W) to the log exposures of the genes of group b that it moves by more than tol; fresh: there are none yet. r: room for (D, W).
LAW_SIMD static void rest(Node& n, int64_t b, const double* Q, const double* H, double tol, const double* T, bool fresh, double* r) {
    V most = all(0.0);
    for (int d = 0; d < n.D; ++d) put(r + (size_t)d * W, get(T + ((size_t)d * n.B + b) * W));
    for (int j = 0; j < n.p; ++j) {
        V a = all(0.0);
        for (int d = 0; d < n.D; ++d) a += H[(size_t)d * n.p + j] * get(r + (size_t)d * W);
        for (int d = 0; d < n.D; ++d) put(r + (size_t)d * W, get(r + (size_t)d * W) - Q[(size_t)d * n.p + j] * a);
    }
    for (int d = 0; d < n.D; ++d) most = larger(most, vabs(get(r + (size_t)d * W)));
    for (int d = 0; d < n.D; ++d) { double* o = &n.off[n.at(b) + (size_t)d * W]; put(o, (fresh ? all(0.0) : get(o)) + pick(less(all(tol), most), get(r + (size_t)d * W), all(0.0))); }
}
}  // namespace law

extern "C" ISOCLINE_API void law_offsets_c(void* node, const double* E, double* out) {
    const law::Node& n = *static_cast<law::Node*>(node);
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<std::pair<double, double>> a;
        #pragma omp for schedule(dynamic, 1)
        for (int d = 0; d < n.D; ++d) { a.clear(); a.reserve((size_t)n.G); law::offset(n, E, d, a); out[d] = law::median(a.data(), (int64_t)a.size()); }
    }
#else
    law_mt::run_workers((int64_t)n.D, 1, [&](int, int, auto&& _mt_next) {
        const law::ThreadNoSubnormals guard;
        std::vector<std::pair<double, double>> a;
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int d = (int)_mt_lo; d < (int)_mt_hi; ++d) { a.clear(); a.reserve((size_t)n.G); law::offset(n, E, d, a); out[d] = law::median(a.data(), (int64_t)a.size()); }
        });
    });
#endif
}

// A gene that holds much of the information of a donor sets the donor's size, and then looks steady. So every gene is measured against the sizes that the other genes give: what a median changes by
// without the gene, less what the design takes up (Q (D, p): columns of unit length at right angles that span it), is added to the gene's log exposures. Genes for which that is below `tol` in all
// donors are left as they are.
extern "C" ISOCLINE_API void law_apart_c(void* node, const double* E, const double* X, double tol) {
    law::Node& n = *static_cast<law::Node*>(node);
    using law::W;
    typedef std::pair<double, double> P;
    const int64_t G = n.G;
    const int D = n.D, p = n.p;
    // A gene moves the median by no more than tol if as much weight as half of its own lies within tol on both sides of it: those with weights up to `light` are left out.
    std::vector<double> mid((size_t)D), light((size_t)D), all((size_t)D, 0.0);
    bool any = false;
#ifdef _OPENMP
    #pragma omp parallel reduction(||:any) num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<P> a;
        #pragma omp for schedule(dynamic, 1)
        for (int d = 0; d < D; ++d) {
            a.clear(); a.reserve((size_t)G); law::offset(n, E, d, a);
            const double m = mid[d] = law::median(a.data(), (int64_t)a.size());
            double most = 0.0, below = 0.0, above = 0.0;
            for (const P& v : a) { all[d] += v.second; most = std::max(most, v.second); if (v.first >= m - tol && v.first < m) below += v.second; if (v.first > m && v.first <= m + tol) above += v.second; }
            light[d] = 2.0 * std::min(below, above);
            any = any || most > light[d];
        }
    }
#else
    {
        std::atomic<bool> any_atom{false};
        law_mt::run_workers((int64_t)D, 1, [&](int, int, auto&& _mt_next) {
            const law::ThreadNoSubnormals guard;
            std::vector<P> a;
            _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
                for (int d = (int)_mt_lo; d < (int)_mt_hi; ++d) {
                    a.clear(); a.reserve((size_t)G); law::offset(n, E, d, a);
                    const double m = mid[d] = law::median(a.data(), (int64_t)a.size());
                    double most = 0.0, below = 0.0, above = 0.0;
                    for (const P& v : a) { all[d] += v.second; most = std::max(most, v.second); if (v.first >= m - tol && v.first < m) below += v.second; if (v.first > m && v.first <= m + tol) above += v.second; }
                    light[d] = 2.0 * std::min(below, above);
                    if (most > light[d]) any_atom.store(true, std::memory_order_relaxed);
                }
            });
        });
        any = any_atom.load(std::memory_order_relaxed);
    }
#endif
    if (!any) return;
    n.look_valid = false;
    n.gw_valid = false;
    law::Raw<double> T;
    T.make((size_t)D * n.B * W);
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<P> a;
        std::vector<int64_t> idx;
        std::vector<std::pair<double, int64_t>> y;
        std::vector<double> w, c;
        #pragma omp for schedule(dynamic, 1)
        for (int d = 0; d < D; ++d) {
            double* t = &T[(size_t)d * n.B * W];
            std::fill_n(t, (size_t)n.B * W, 0.0);
            a.clear(); a.reserve((size_t)G); idx.clear(); idx.reserve((size_t)G); law::offset(n, E, d, a, &idx);
            if (std::none_of(a.begin(), a.end(), [&](const P& v) { return v.second > light[d]; })) continue;
            y.clear(); w.assign((size_t)G, 0.0);  // values, weights and genes in the order of the values
            for (size_t j = 0; j < a.size(); ++j) { const int64_t g = idx[j]; y.emplace_back(a[j].first, g); w[g] = a[j].second; }
            std::sort(y.begin(), y.end());
            const int64_t K = (int64_t)y.size();
            c.resize((size_t)K);
            double tot = 0.0;
            for (int64_t k = 0; k < K; ++k) c[k] = tot += w[y[k].second];
            for (int64_t k = 0; k < K; ++k) {
                const double own = w[y[k].second], half = 0.5 * (tot - own);
                if (half <= 0.0 || own <= light[d]) continue;
                const auto first = [&](double at, bool more) {  // the first value, this one left out, up to which the weight reaches `at` (or exceeds it)
                    const auto find = [&](double z) { return (more ? std::upper_bound(c.begin(), c.end(), z) : std::lower_bound(c.begin(), c.end(), z)) - c.begin(); };
                    int64_t i = find(at);
                    if (i >= k) i = std::max<int64_t>(find(at + own), k + 1);
                    if (i >= K) i = K - 1 > k ? K - 1 : K - 2;
                    return y[(size_t)i].first;
                };
                t[y[k].second] = 0.5 * (first(half * (1.0 - 1e-12), false) + first(half * (1.0 + 1e-12), true)) - mid[d];
            }
            for (int64_t g = G; g < n.B * W; ++g) t[g] = t[G - 1];  // the last group is filled up with the last gene
        }
    }
#else
    law_mt::run_workers((int64_t)D, 1, [&](int, int, auto&& _mt_next) {
        const law::ThreadNoSubnormals guard;
        std::vector<P> a;
        std::vector<int64_t> idx;
        std::vector<std::pair<double, int64_t>> y;
        std::vector<double> w, c;
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int d = (int)_mt_lo; d < (int)_mt_hi; ++d) {
                double* t = &T[(size_t)d * n.B * W];
                std::fill_n(t, (size_t)n.B * W, 0.0);
                a.clear(); a.reserve((size_t)G); idx.clear(); idx.reserve((size_t)G); law::offset(n, E, d, a, &idx);
                if (std::none_of(a.begin(), a.end(), [&](const P& v) { return v.second > light[d]; })) continue;
                y.clear(); w.assign((size_t)G, 0.0);  // values, weights and genes in the order of the values
                for (size_t j = 0; j < a.size(); ++j) { const int64_t g = idx[j]; y.emplace_back(a[j].first, g); w[g] = a[j].second; }
                std::sort(y.begin(), y.end());
                const int64_t K = (int64_t)y.size();
                c.resize((size_t)K);
                double tot = 0.0;
                for (int64_t k = 0; k < K; ++k) c[k] = tot += w[y[k].second];
                for (int64_t k = 0; k < K; ++k) {
                    const double own = w[y[k].second], half = 0.5 * (tot - own);
                    if (half <= 0.0 || own <= light[d]) continue;
                    const auto first = [&](double at, bool more) {  // the first value, this one left out, up to which the weight reaches `at` (or exceeds it)
                        const auto find = [&](double z) { return (more ? std::upper_bound(c.begin(), c.end(), z) : std::lower_bound(c.begin(), c.end(), z)) - c.begin(); };
                        int64_t i = find(at);
                        if (i >= k) i = std::max<int64_t>(find(at + own), k + 1);
                        if (i >= K) i = K - 1 > k ? K - 1 : K - 2;
                        return y[(size_t)i].first;
                    };
                    t[y[k].second] = 0.5 * (first(half * (1.0 - 1e-12), false) + first(half * (1.0 + 1e-12), true)) - mid[d];
                }
                for (int64_t g = G; g < n.B * W; ++g) t[g] = t[G - 1];  // the last group is filled up with the last gene
            }
        });
    });
#endif
    const bool first = n.off.empty();
    if (first) n.off.make(n.size());
    std::vector<double> Q(X, X + (size_t)D * p), H((size_t)D * p);
    for (int j = 0; j < p; ++j) for (int turn = 0; turn < 2; ++turn) {
        const auto dot = [&](int i) { double a = 0.0; for (int d = 0; d < D; ++d) a += H[(size_t)d * p + i] * Q[(size_t)d * p + j]; return a; };
        for (int i = 0; i < j; ++i) { const double a = dot(i); for (int d = 0; d < D; ++d) Q[(size_t)d * p + j] -= a * Q[(size_t)d * p + i]; }
        for (int d = 0; d < D; ++d) H[(size_t)d * p + j] = all[d] * Q[(size_t)d * p + j];
        const double s = dot(j), one = s > 0.0 ? 1.0 / std::sqrt(s) : 0.0;
        for (int d = 0; d < D; ++d) { Q[(size_t)d * p + j] *= one; H[(size_t)d * p + j] *= one; }
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        std::vector<double> r((size_t)D * W);
        #pragma omp for schedule(static)
        for (int64_t b = 0; b < n.B; ++b) law::rest(n, b, Q.data(), H.data(), tol, &T[0], first, r.data());
    }
#else
    law_mt::run_workers_static(n.B, [&](int, int, auto&& _mt_next) {
        std::vector<double> r((size_t)D * W);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t b = _mt_lo; b < _mt_hi; ++b) law::rest(n, b, Q.data(), H.data(), tol, &T[0], first, r.data());
        });
    });
#endif
}

// The marginal likelihood of every gene as a function of its donor variance, at K points over the range where it matters. It is computed at N Chebyshev points in a
// coordinate in which it is smooth and interpolated. Both are checked: a range is widened where the likelihood goes on, and cut where nothing is left of it; and a gene whose
// polynomial still changes by more than `rough` (log likelihood, or standard deviations of the coefficient) with its last terms gets twice as many points. Results (G, K): log variances x; log
// likelihood A, all coefficients integrated out, plus the log weight of a point in an integral over log variance; signed root bt of the likelihood ratio in units of the
// coefficient; last coefficient co; variance va of the tested ones. Returns the number of genes computed again.
extern "C" ISOCLINE_API int64_t law_table_c(void* node, int N, int every, int K, double low, double high, double fine, double flat, double rough, double* x, double* A, double* bt, double* co, double* va) {
    law::Node& n = *static_cast<law::Node*>(node);
    ensure_gw_cache(n);
    using law::W;
    const int p = n.p;
    std::vector<law::Look> look(n.G);
    std::vector<double> lo(n.G), hi(n.G);
    std::vector<int64_t> todo(n.G), coarse;
    for (int64_t g = 0; g < n.G; ++g) todo[g] = g;
    if (n.look_valid && n.look_low == low && n.look_high == high && (int64_t)n.look_cache.size() == n.G) {
        for (int64_t g = 0; g < n.G; ++g) { look[g] = n.look_cache[g]; law::ends(look[g], low, high, 22.0, &lo[g], &hi[g]); }
    } else {
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        law::Look r[W];
        #pragma omp for schedule(dynamic, 8)
        for (int64_t b = 0; b < n.B; ++b) {
            f.take(n, b, true);
            if (f.gw_packed) { double e0[W]; for (int i = 0; i < W; ++i) e0[i] = std::exp(n.x[(size_t)b * W + i]); f.variance(e0); f.begin(p); }
            law::locate(f, p, low, high, 0.25, &n.x[(size_t)b * W], r);
            f.give(n, b);
            for (int i = 0; i < n.filled(b); ++i) { const int64_t g = b * W + i; look[g] = r[i]; law::ends(r[i], low, high, 22.0, &lo[g], &hi[g]); }
        }
    }
#else
    law_mt::run_workers((int64_t)(n.B), 8, [&](int, int, auto&& _mt_next) {

        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        law::Look r[W];
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t b = (int64_t)_mt_lo; b < (int64_t)_mt_hi; ++b) {

            f.take(n, b, true);
            if (f.gw_packed) { double e0[W]; for (int i = 0; i < W; ++i) e0[i] = std::exp(n.x[(size_t)b * W + i]); f.variance(e0); f.begin(p); }
            law::locate(f, p, low, high, 0.25, &n.x[(size_t)b * W], r);
            f.give(n, b);
            for (int i = 0; i < n.filled(b); ++i) { const int64_t g = b * W + i; look[g] = r[i]; law::ends(r[i], low, high, 22.0, &lo[g], &hi[g]); }
        
            }
        });

        });
#endif
    }
    int64_t again = 0;
    for (int twice = 0; twice < 3 && !todo.empty(); ++twice, N = 2 * N - 1) {
        const int H = (N - 1) / every + 1;
        std::vector<double> cn((size_t)N * N), ch((size_t)H * H);
        for (int t = 0; t < 2; ++t) {  // from values at the Chebyshev points to coefficients
            const int m = t ? H : N; double* c = t ? ch.data() : cn.data();
            for (int j = 0; j < m; ++j) for (int k = 0; k < m; ++k)
                c[j * m + k] = (j % 2 ? -1.0 : 1.0) * std::cos(law::PI * j * k / (m - 1)) * 2.0 / (m - 1) * (k == 0 || k == m - 1 ? 0.5 : 1.0) * (j == 0 || j == m - 1 ? 0.5 : 1.0);
        }
        for (int round = 0; !todo.empty(); ++round) {
            const bool whole = round == 0 && twice == 0;
            std::vector<char> more(todo.size(), 0);  // 1: another range, 2: more points
            const int64_t count = (int64_t)todo.size(), blocks = (count + W - 1) / W;
            const auto run_block = [&](law::Grid& group, law::Revisit& gather, std::unique_ptr<law::Pending>& tail,
                                       auto&& submit, auto&& flush, int64_t b) {
                const int used = int(std::min<int64_t>(W, count - b * W));
                law::NodeFits& o = group.o;
                double* a = group.lo; double* z = group.hi; int64_t* id = group.id;
                const law::Look* r[W]; double left[W]; bool skip[W] = {};
                for (int i = 0; i < W; ++i) {
                    const int64_t t = group.slot[i] = std::min<int64_t>(b * W + i, count - 1);
                    const int64_t g = id[i] = todo[t];
                    r[i] = &look[g]; a[i] = lo[g]; z[i] = hi[g];
                }
                if (whole) group.f.coefficients(n, b, true); else gather.take(group.f, n, id);
                law::place(o, N, r, a, z);
                law::corrected(group.f, o, group.path, p, n.q, N, every);
                for (int i = 0; i < used && round != 9; ++i) {
                    const auto l = [&](int k) { return o.ll[(size_t)k * W + i]; };
                    const auto xk = [&](int k) { return o.x[(size_t)k * W + i]; };
                    double t = l(0), wide = std::max(0.5 * (z[i] - a[i]), 0.5);
                    for (int k = 1; k < N; ++k) t = std::max(t, l(k));
                    int from = 0, to = N - 1;
                    while (from + 1 < N && l(from) < t - 40.0 && l(from + 1) < t - 40.0) ++from;
                    while (to - 1 >= 0 && l(to) < t - 40.0 && l(to - 1) < t - 40.0) --to;
                    const double goal_ll = t - 36.0;
                    double cut_lo = a[i], cut_hi = z[i];
                    if (from > 0) {
                        const double l0 = l(from), l1 = l(from + 1), dl = l1 - l0;
                        const double fr = (l1 > goal_ll && dl > 1e-12) ? std::clamp((goal_ll - l0) / dl, 0.0, 1.0) : 0.0;
                        cut_lo = xk(from) + fr * (xk(from + 1) - xk(from));
                    }
                    if (to < N - 1) {
                        const double l0 = l(to), l1 = l(to - 1), dl = l1 - l0;
                        const double fr = (l1 > goal_ll && dl > 1e-12) ? std::clamp((goal_ll - l0) / dl, 0.0, 1.0) : 0.0;
                        cut_hi = xk(to) - fr * (xk(to) - xk(to - 1));
                    }
                    const double na = l(0) > t - 16.0 ? std::max(a[i] - wide, low) : from ? cut_lo : a[i];
                    const double nz = l(N - 1) > t - 16.0 ? std::min(z[i] + wide, high) : to < N - 1 ? cut_hi : z[i];
                    if (na == a[i] && nz == z[i]) continue;
                    lo[id[i]] = na; hi[id[i]] = nz; more[b * W + i] = 1; skip[i] = true;
                }
                if (twice < 2) {
                    law::last_values(o, N, cn.data(), left);
                    for (int i = 0; i < used; ++i) if (!skip[i] && left[i] > rough) {
                        more[b * W + i] = 2; skip[i] = true;
                    }
                }
                const int ready = used - (int)std::count(skip, skip + used, true);
                if (!ready) return;
                if (ready == used) { submit(group, ready); return; }
                if (!tail) tail.reset(new law::Pending(n, N, H));
                if (tail->filled && (tail->f.compact != group.f.compact || tail->f.gw_packed != group.f.gw_packed)) flush();
                for (int i = 0; i < used; ++i) if (!skip[i]) {
                    tail->push(group, i, N);
                    if (tail->filled == W) flush();
                }
            };
#ifdef _OPENMP
            #pragma omp parallel num_threads(iso_rt::active_workers())
            {
                const law::ThreadNoSubnormals guard;
                law::Grid group(n, N, H);
                law::Revisit gather;
                std::unique_ptr<law::Pending> tail;
                const auto submit = [&](law::Grid& batch, int ready) {
                    bool skip[W]; double left[W];
                    for (int i = 0; i < W; ++i) skip[i] = i >= ready;
                    law::conditional(batch.f, batch.o, batch.path, p, n.q, N, every);
                    law::interpolate(batch.o, N, H, K, cn.data(), ch.data(), fine, flat, batch.lo, batch.hi, batch.id, skip, x, A, bt, co, va, left);
                    for (int i = 0; i < ready; ++i) if (left[i] > rough) more[batch.slot[i]] = 2;
                };
                const auto flush = [&]() {
                    if (!tail || !tail->filled) return;
                    const int ready = tail->filled;
                    tail->seal(N); submit(*tail, ready);
                    tail->filled = 0; tail->f.D = 0;
                };
                #pragma omp for schedule(dynamic, 1) nowait
                for (int64_t b = 0; b < blocks; ++b) run_block(group, gather, tail, submit, flush, b);
                flush();
            }
#else
            law_mt::run_workers(blocks, 1, [&](int, int, auto&& _mt_next) {
                const law::ThreadNoSubnormals guard;
                law::Grid group(n, N, H);
                law::Revisit gather;
                std::unique_ptr<law::Pending> tail;
                const auto submit = [&](law::Grid& batch, int ready) {
                    bool skip[W]; double left[W];
                    for (int i = 0; i < W; ++i) skip[i] = i >= ready;
                    law::conditional(batch.f, batch.o, batch.path, p, n.q, N, every);
                    law::interpolate(batch.o, N, H, K, cn.data(), ch.data(), fine, flat, batch.lo, batch.hi, batch.id, skip, x, A, bt, co, va, left);
                    for (int i = 0; i < ready; ++i) if (left[i] > rough) more[batch.slot[i]] = 2;
                };
                const auto flush = [&]() {
                    if (!tail || !tail->filled) return;
                    const int ready = tail->filled;
                    tail->seal(N); submit(*tail, ready);
                    tail->filled = 0; tail->f.D = 0;
                };
                _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
                    for (int64_t b = _mt_lo; b < _mt_hi; ++b) run_block(group, gather, tail, submit, flush, b);
                });
                flush();
            });
#endif
            std::vector<int64_t> next;
            for (size_t t = 0; t < todo.size(); ++t) if (more[t]) (more[t] == 1 ? next : coarse).push_back(todo[t]);
            again += (int64_t)next.size();
            todo.swap(next);
        }
        todo.swap(coarse); coarse.clear();
        again += (int64_t)todo.size();
    }
    { std::vector<law::GWBlock>().swap(n.gw_blocks); n.gw_valid = false; }
    return again;
}

// How often single donors are far off, and by how much: the odds of the J sizes under which the counts of all donors in every `every`-th group of W genes are most likely, each given the other
// donors, with one more case of every size. E (T, G): donor variances to average over.
extern "C" ISOCLINE_API void law_odds_c(void* node, int T, const double* E, int J, const double* sizes, int64_t every, double tol, double* odds) {
    law::Node& n = *static_cast<law::Node*>(node);
    using law::W;
    law::Kinds L((n.B + every - 1) / every * n.D * W, J + 1);  // a donor of W genes side by side
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        std::vector<double> t((size_t)n.D * J * W);
        double e[W];
        #pragma omp for schedule(dynamic, 1)
        for (int64_t b = 0; b < n.B; b += every) {
            std::fill(t.begin(), t.end(), 0.0);
            for (int k = 0; k < T; ++k) {
                for (int i = 0; i < W; ++i) e[i] = E[(size_t)k * n.G + std::min(b * W + i, n.G - 1)];
                f.take(n, b); f.variance(e);
                f.run(n.p, true, 100, 1e-3, nullptr);
                f.step(n.p, true, true);
                for (int d = 0; d < f.D; ++d) law::others(f, d, J, sizes, 1.0 / T, &t[(size_t)d * J * W]);
            }
            double neutral = 0.0;
            if (f.compact) for (int k = 0; k < T; ++k) neutral += 1.0 / T;
            for (int i = 0; i < n.filled(b); ++i) {
                int next = 0;
                for (int d = 0; d < n.D; ++d) {
                    const bool present = next < f.rows(i) && f.donor(next, i) == d;
                    for (int j = 0; j < J; ++j) {
                        const double a = present ? t[((size_t)next * J + j) * W + i] : neutral;
                        L.at((b / every * n.D + d) * W + i, j + 1) = std::max(a, 1e-35);
                    }
                    next += present;
                }
            }
        }
    }
#else
    law_mt::run_workers((n.B + every - 1) / every, 1, [&](int, int, auto&& _mt_next) {
        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        std::vector<double> t((size_t)n.D * J * W);
        double e[W];
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t _mt_i = _mt_lo; _mt_i < _mt_hi; ++_mt_i) {
                const int64_t b = _mt_i * every;
                std::fill(t.begin(), t.end(), 0.0);
                for (int k = 0; k < T; ++k) {
                    for (int i = 0; i < W; ++i) e[i] = E[(size_t)k * n.G + std::min(b * W + i, n.G - 1)];
                    f.take(n, b); f.variance(e);
                    f.run(n.p, true, 100, 1e-3, nullptr);
                    f.step(n.p, true, true);
                    for (int d = 0; d < f.D; ++d) law::others(f, d, J, sizes, 1.0 / T, &t[(size_t)d * J * W]);
                }
                double neutral = 0.0;
                if (f.compact) for (int k = 0; k < T; ++k) neutral += 1.0 / T;
                for (int i = 0; i < n.filled(b); ++i) {
                    int next = 0;
                    for (int d = 0; d < n.D; ++d) {
                        const bool present = next < f.rows(i) && f.donor(next, i) == d;
                        for (int j = 0; j < J; ++j) {
                            const double a = present ? t[((size_t)next * J + j) * W + i] : neutral;
                            L.at((b / every * n.D + d) * W + i, j + 1) = std::max(a, 1e-35);
                        }
                        next += present;
                    }
                }
            }
        });
    });
#endif
    const law::ThreadNoSubnormals guard;
    std::vector<double> th((size_t)J + 1, 1e-4);
    th[0] = 1.0 - J * 1e-4;
    law::Shares f(L);
    f.solve(1.0, tol, false, th.data());
    std::copy(th.begin() + 1, th.end(), odds);
}

// Donors that may be off without showing it, at donor variances E: for every size, the learned odds (J) times how likely the residuals leave it, summed over donors (weight, (G, J)), and the
// largest factor by which it lets the variance of the contrast grow (grow, (G, J)). Donors that would less than double the variance do not count.
extern "C" ISOCLINE_API void law_lone_c(void* node, const double* E, int J, const double* sizes, const double* odds, double* weight, double* grow) {
    law::Node& n = *static_cast<law::Node*>(node);
    using law::W;
    const int p = n.p;
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        double e[W];
        std::vector<double> z((size_t)p);
        #pragma omp for schedule(dynamic, 8)
        for (int64_t b = 0; b < n.B; ++b) {
            for (int i = 0; i < W; ++i) e[i] = E[std::min(b * W + i, n.G - 1)];
            f.take(n, b); f.variance(e);
            f.run(p, true, 100, 1e-6, nullptr);
            for (int i = 0; i < n.filled(b); ++i) {
                double *w = weight + (b * W + i) * J, *g = grow + (b * W + i) * J;
                for (int j = 0; j < J; ++j) w[j] = g[j] = 0.0;
                for (int d = 0; d < f.rows(i); ++d) {
                    double own = 0.0; const size_t o = (size_t)d * W + i;
                    const double seen = f.leverage(d, i, z.data(), &own), in = f.ww[o], r = f.wt[o] * (f.c[o] - f.mu[o]);
                    for (int j = 0; j < J && in > 0.0; ++j) {
                        const double s = sizes[j], q = 1.0 + s * seen, by = in * in * own * s / q;
                        if (by <= 1.0) continue;
                        w[j] += odds[j] * (seen > 0.0 ? std::exp(std::min(0.5 * (r * r * s / q - std::log(q)), 0.0)) : 1.0);
                        g[j] = std::max(g[j], by);
                    }
                }
            }
        }
    }
#else
    law_mt::run_workers((int64_t)(n.B), 16, [&](int, int, auto&& _mt_next) {

        const law::ThreadNoSubnormals guard;
        law::Lanes f(n);
        double e[W];
        std::vector<double> z((size_t)p);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t b = (int64_t)_mt_lo; b < (int64_t)_mt_hi; ++b) {

            for (int i = 0; i < W; ++i) e[i] = E[std::min(b * W + i, n.G - 1)];
            f.take(n, b); f.variance(e);
            f.run(p, true, 100, 1e-6, nullptr);
            for (int i = 0; i < n.filled(b); ++i) {
                double *w = weight + (b * W + i) * J, *g = grow + (b * W + i) * J;
                for (int j = 0; j < J; ++j) w[j] = g[j] = 0.0;
                for (int d = 0; d < f.rows(i); ++d) {
                    double own = 0.0; const size_t o = (size_t)d * W + i;
                    const double seen = f.leverage(d, i, z.data(), &own), in = f.ww[o], r = f.wt[o] * (f.c[o] - f.mu[o]);
                    for (int j = 0; j < J && in > 0.0; ++j) {
                        const double s = sizes[j], q = 1.0 + s * seen, by = in * in * own * s / q;
                        if (by <= 1.0) continue;
                        w[j] += odds[j] * (seen > 0.0 ? std::exp(std::min(0.5 * (r * r * s / q - std::log(q)), 0.0)) : 1.0);
                        g[j] = std::max(g[j], by);
                    }
                }
            }
        
            }
        });

        });
#endif
}

namespace law {
// Newton steps (or, last, the outcome) of detection_counts for the W genes from g on; returns the largest step of a log rate. tab: at T evenly spaced log rates eta, for every donor in a row the
// logs of the expected detections, of their slope and of their variance (3, D, T). The steps see (C + half) part_of[d]. at: room.
LAW_SIMD static double detect(int64_t D, int64_t G, int64_t g, int p, const double* X, const double* C, double half, const double* part_of, int T, const double* eta, const double* tab, bool last, double* coef, double* count, double* off,
                              double* at) {
    const int m = (int)std::min<int64_t>(W, G - g), tri = p * (p + 1) / 2;
    const double lo = eta[0], hi = eta[T - 1], per = (T - 1) / (hi - lo);
    double *const be = at, *const s = be + (size_t)p * W, *const A = s + (size_t)p * W;
    for (int j = 0; j < p; ++j) for (int i = 0; i < W; ++i) be[(size_t)j * W + i] = coef[j * G + g + std::min(i, m - 1)];
    std::fill_n(s, (size_t)(p + tri) * W, 0.0);
    for (int64_t d = 0; d < D; ++d) {
        const double* x = X + d * p;
        V e = all(0.0);
        for (int j = 0; j < p; ++j) e += get(be + (size_t)j * W) * all(x[j]);
        e = within(e, lo, hi);
        double t[3][W], z[W], y[W];
        put(z, e);
        for (int i = 0; i < W; ++i) {
            y[i] = C[d * G + g + std::min(i, m - 1)];
            int k = std::min((int)((z[i] - lo) * per), T - 2);
            if (z[i] < eta[k]) --k; else if (k < T - 2 && z[i] >= eta[k + 1]) ++k;
            for (int j = 0; j < 3; ++j) { const double* f = tab + ((size_t)j * D + d) * T + k; t[j][i] = (f[1] - f[0]) / (eta[k + 1] - eta[k]) * (z[i] - eta[k]) + f[0]; }
        }
        const V mu = vexp(get(t[0])), slope = vexp(get(t[1])), w = slope / larger(vexp(get(t[2])), all(1e-300)), r = slope * w;
        if (last) {
            double c[W], o[W];
            put(c, larger(r + (get(y) - mu) * w, all(0.0)));
            put(o, vlog(larger(r, all(1e-300))) - e);
            std::copy_n(c, m, count + d * G + g);
            std::copy_n(o, m, off + d * G + g);
            continue;
        }
        const V u = ((get(y) + all(half)) * all(part_of[d]) - mu) * w;
        double* a = A;
        for (int i = 0; i < p; ++i) {
            put(s + (size_t)i * W, get(s + (size_t)i * W) + all(x[i]) * u);
            const V xr = all(x[i]) * r;
            for (int j = 0; j <= i; ++j, a += W) put(a, get(a) + xr * all(x[j]));
        }
    }
    if (last) return 0.0;
    // Cholesky; the ridge keeps the information of a gene that says nothing about a coefficient above zero
    const auto low = [&](int i, int j) { return A + (size_t)(i * (i + 1) / 2 + j) * W; };
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            V y = get(low(i, j)) + all(i == j ? 1e-12 : 0.0);
            for (int k = 0; k < j; ++k) y -= get(low(i, k)) * get(low(j, k));
            put(low(i, j), i == j ? 1.0 / vsqrt(larger(y, all(1e-12))) : y * get(low(j, j)));
        }
        V y = get(s + (size_t)i * W);
        for (int k = 0; k < i; ++k) y -= get(low(i, k)) * get(s + (size_t)k * W);
        put(s + (size_t)i * W, y * get(low(i, i)));
    }
    for (int i = p - 1; i >= 0; --i) {
        V y = get(s + (size_t)i * W);
        for (int k = i + 1; k < p; ++k) y -= get(low(k, i)) * get(s + (size_t)k * W);
        put(s + (size_t)i * W, y * get(low(i, i)));
    }
    V big = all(0.0);
    for (int64_t d = 0; d < D; ++d) {
        V e = all(0.0);
        for (int j = 0; j < p; ++j) e += get(s + (size_t)j * W) * all(X[d * p + j]);
        big = larger(big, vabs(e));
    }
    const V part = 1.0 / larger(big, all(1.0));  // no donor by more than one log unit at a time
    for (int j = 0; j < p; ++j) {
        double b[W];
        put(b, get(be + (size_t)j * W) + get(s + (size_t)j * W) * part);
        std::copy_n(b, m, coef + j * G + g);
    }
    return top(big);
}

// Sums over donors of X_i w X_j for the genes g0..g1, the donors in their order. F: (G, p, p).
LAW_SIMD static void gram(int64_t D, int64_t G, int64_t g0, int64_t g1, int p, const double* X, const double* w, double* F, double* room) {
    for (int64_t g = g0; g < g1; g += W) {
        const int m = (int)std::min<int64_t>(W, G - g);
        std::fill_n(room, (size_t)p * p * W, 0.0);
        for (int64_t d = 0; d < D; ++d) {
            double r[W];
            for (int i = 0; i < W; ++i) r[i] = w[d * G + g + std::min(i, m - 1)];
            const V v = get(r);
            double* a = room;
            for (int i = 0; i < p; ++i) { const V xw = all(X[d * p + i]) * v; for (int j = 0; j < p; ++j, a += W) put(a, get(a) + xw * all(X[d * p + j])); }
        }
        for (int i = 0; i < m; ++i) for (int k = 0; k < p * p; ++k) F[(g + i) * p * p + k] = room[(size_t)k * W + i];
    }
}
}  // namespace law

// The genes 0..G in pieces of `size`, each by one thread with its own room of `room` numbers.
template <typename Work> static void by_genes(int64_t G, int64_t size, size_t room, Work&& work) {
    const int64_t pieces = (G + size - 1) / size;
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<double> at(room);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t k = 0; k < pieces; ++k) work(k * size, std::min(G, k * size + size), at.data());
    }
#else
    law_mt::run_workers(pieces, 1, [&](int, int, auto&& next) {
        const law::ThreadNoSubnormals guard;
        std::vector<double> at(room);
        next([&](int64_t a, int64_t b) { for (int64_t k = a; k < b; ++k) work(k * size, std::min(G, k * size + size), at.data()); });
    });
#endif
}

// evidence.detection_counts from its first coefficients (p, G) on: the design's log rate of every donor and gene by Newton steps, until none moves a log rate by 1e-8; then the counts and log exposures (D, G).
extern "C" ISOCLINE_API void law_detect_c(int64_t D, int64_t G, int p, const double* X, const double* C, double half, const double* part_of, int T, const double* eta, const double* tab, double* coef, double* count, double* off) {
    const int64_t size = 8 * law::W;
    const size_t room = (size_t)(2 * p + p * (p + 1) / 2) * law::W;
    std::vector<double> most((size_t)((G + size - 1) / size));
    for (int step = 0; step <= 100; ++step) {
        const bool last = step == 100 || (step && *std::max_element(most.begin(), most.end()) < 1e-8);
        by_genes(G, size, room, [&](int64_t g0, int64_t g1, double* at) {
            double big = 0.0;
            for (int64_t g = g0; g < g1; g += law::W) big = std::max(big, law::detect(D, G, g, p, X, C, half, part_of, T, eta, tab, last, coef, count, off, at));
            most[(size_t)(g0 / size)] = big;
        });
        if (last) break;
    }
}

// F (G, p, p): information of every gene, the sum over donors of X_i w X_j. w: (D, G).
extern "C" ISOCLINE_API void law_gram_c(int64_t D, int64_t G, int p, const double* X, const double* w, double* F) {
    by_genes(G, 8 * law::W, (size_t)p * p * law::W, [&](int64_t g0, int64_t g1, double* at) { law::gram(D, G, g0, g1, p, X, w, F, at); });
}

// Sums over the given rows (D) of every column of a source, each row divided by per[row]: of the counts, of their squares, and weighted by sqrt(2), sqrt(3), ... in the order of the rows.
extern "C" ISOCLINE_API void law_totals_c(int64_t D, int64_t G, const void* C, int type, int64_t width, const int64_t* row, const int64_t* col, const double* per, double* one, double* two, double* mark) {
    law::Source{C, type, width}.rows([&](auto* c) {
        #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
        for (int64_t a = 0; a < G; a += law::TILE) {
            const int64_t z = std::min(a + law::TILE, G);
            for (int64_t g = a; g < z; ++g) one[g] = two[g] = mark[g] = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                const auto* r = c + row[d] * width; const double f = 1.0 / per[d], m = std::sqrt(2.0 + (double)d);
                for (int64_t g = a; g < z; ++g) { const double y = (double)r[col[g]] * f; one[g] += y; two[g] += y * y; mark[g] += m * y; }
            }
        }
    });
}

namespace law {
LAW_INLINE V some(const double* p, int64_t n) {  // the first W values of n, or as many as there are and then the last one
    if (n >= W) return get(p);
    double v[W];
    for (int i = 0; i < W; ++i) v[i] = p[std::min<int64_t>(i, n - 1)];
    return get(v);
}
LAW_INLINE void put_some(double* p, int64_t n, V v) { if (n >= W) { put(p, v); return; } double x[W]; put(x, v); for (int64_t i = 0; i < n; ++i) p[i] = x[i]; }
LAW_INLINE void add_some(double* p, V v) { put(p, get(p) + v); }

// The cells of one donor in a state, for a line through their sizes (see _cells): 1 / sum of the sizes, number of cells, 1 / coefficient of variation of the sizes (0 if all are alike), slope over the
// mean and whether it is held there, freedom that the slope takes, skewness of the sizes where the slope is free, sum of squared relative sizes as far as they are free, and all of it.
struct Cells {
    double il, n, ic, slope, held, less, skew, w, rho;
    // Of the counts of a gene (sums: s, of squares y2, of counts times size yl): squared residuals t from the line, and b, which copies per molecule turn into what they are without variation.
    LAW_MEMBER V of(V s, V y2, V yl, V* t, V* b) const {
        const V a = (1.0 / n) * s, u = ic * (il * yl - a), off = u - slope * a;
        *t = y2 - n * (a * a + u * u - held * (off * off)); *b = (n - 1.0 - less) * a - skew * u;
        return u;
    }
};
// Pairs of a donor's counts that share a cell, for n genes (n and its arrays filled up to a multiple of W), over k^2: their number o, what the fitted shares would give, x, and copies of one
// molecule, y; m: molecules; so, sx: sums over donors of o - y and x.
LAW_SIMD static void share_cells(int64_t n, const Cells& z, double k, const double* S, const double* y2, const double* yl, double* m, double* o, double* x, double* y, double* so, double* sx,
                                 double curvature, double* rho) {
    const double ik = 1.0 / k, half = 0.5 * ik * ik;
    for (int64_t g = 0; g < n; g += W) {
        V t, b;
        const V total = get(S + g), u = z.of(total, get(y2 + g), get(yl + g), &t, &b);
        V w = all(z.w);
        if (rho) {  // free line: sum the squared fitted shares, with and without residual leverage
            const V r = z.n * u / pick(less(all(0.0), total), total, all(1.0)), r2 = r * r;
            w = larger(all(z.n - 1.0 - z.less) - (2.0 * z.skew) * r + curvature * r2, all(0.0)) / (z.n * z.n);
            put(rho + g, (1.0 + r2) / z.n);
        }
        const V s = ik * total, e = larger(s * (s - 1.0), all(0.0)) * (0.5 * w);
        const M on = less(all(0.0), e);
        const V c = pick(on, larger(e + half * (t - b), all(0.0)), all(0.0)), own = pick(on, half * (k - 1.0) * b, all(0.0));
        put(m + g, s); put(x + g, e); put(o + g, c); put(y + g, own); add_some(so + g, c - own); add_some(sx + g, e);
    }
}
// The same as counts c with log exposures le: what they would be if the variation between cells, psi, were that of all donors together. pc: the variance they have within the donor; there psi is the
// donor's own or that of all together, whichever is larger.
LAW_SIMD static void share_model(int64_t n, const double* shares, const double* m, const double* o, const double* x, const double* y, const double* so, const double* sx, double* c, double* le, double* pc) {
    const V none = all(-std::numeric_limits<double>::infinity()), tiny = all(1e-300);
    for (int64_t g = 0; g < n; g += W) {
        const V rho = get(shares + g), e = get(x + g), k = get(o + g), b = get(y + g), together = larger(get(so + g) / larger(get(sx + g), tiny), all(0.0)), mean = e * together + b;
        const M on = less(all(0.0), mean);
        const V psi = larger(larger(pick(less(all(0.0), e), (k - b) / larger(e, tiny), all(1.0)), together) - 1.0, all(0.0)), here = e * (1.0 + psi), part = here / larger(here + b, tiny);
        put_some(c + g, n - g, pick(on, k, all(0.0))); put_some(le + g, n - g, pick(on, vlog(larger(mean, tiny)), none));
        put_some(pc + g, n - g, part * part * lesser(2.0 * psi * (psi + 2.0 / larger(rho * get(m + g), tiny)) * rho / (1.0 + psi), all(1e3)));
    }
}
// What the squared residuals of a donor's cells exceed their Poisson part b by (a), that part, and the sum of squared expected counts q, for which the products of counts in different cells speak:
// added up over donors, for n genes; and over genes, with weights w, less psi q, for one donor: o[0], and the weighted Poisson parts: o[1].
LAW_SIMD static void excess(int64_t n, const Cells& z, const double* S, const double* y2, const double* yl, double* A, double* B, double* Q) {
    const double h = z.w / std::max(1.0 - z.rho, 1e-300);
    for (int64_t g = 0; g < n; g += W) { const V s = get(S + g), y = get(y2 + g); V t, b; z.of(s, y, get(yl + g), &t, &b); add_some(A + g, t - b); add_some(B + g, b); add_some(Q + g, h * larger(s * s - y, all(0.0))); }
}
LAW_SIMD static void weighted_excess(int64_t n, const Cells& z, const double* S, const double* y2, const double* yl, const double* w, const double* psi, double* o) {
    const double h = z.w / std::max(1.0 - z.rho, 1e-300);
    V m = all(0.0), r = m;
    for (int64_t g = 0; g < n; g += W) { const V s = get(S + g), y = get(y2 + g); V t, b; z.of(s, y, get(yl + g), &t, &b); m += get(w + g) * (t - b - get(psi + g) * (h * larger(s * s - y, all(0.0)))); r += get(w + g) * b; }
    o[0] += sum(m); o[1] += sum(r);
}
// One donor's part of an average: weight w, its product with the observed over the expected count, and its square over the expected count.
LAW_SIMD static void average(int64_t n, double size, double per, const double* off, const double* rate, const double* share, const double* y, double* a, double* w, double* v) {
    for (int64_t g = 0; g < n; g += W) {
        const V e = off ? size * vexp(some(off + g, n - g)) : all(size), mu = larger(e * some(rate + g, n - g), all(1e-12)), s = pick(less(all(0.0), e), some(share + g, n - g), all(0.0));
        put(a + g, s * (get(y + g) / per / mu)); put(w + g, s); put(v + g, s * s / mu);
    }
}
}  // namespace law

// The variation between the cells of a donor as a count with an exposure (see _pairs): rows (D) of C, y2 and yl (sums of squared counts and of counts times size of cells, `width` wide),
// copies per molecule, cells Z (D, 9: see Cells). c, le, pc (D, G) or null: count, log exposure, variance added within donors; sc, se (G): sums of counts less copies, and of exposures.
extern "C" ISOCLINE_API void law_pairs_line_c(
    int64_t D, int64_t G, const void* C, int type, int64_t width, const int64_t* row, const int64_t* col, const double* per, const double* y2, const double* yl,
    const double* Z, const double* curvature, double* c, double* le, double* pc, double* sc, double* se
) {
    law::Source{C, type, width}.rows([&](auto* counts) {
        #pragma omp parallel num_threads(iso_rt::active_workers())
        {
            const law::ThreadNoSubnormals guard;
            const size_t t = law::TILE;
            std::vector<double> cd((size_t)D * t), ed((size_t)D * t), bd((size_t)D * t), mo((size_t)D * t), rho(c ? (size_t)D * t : 0), S(t), a2(t), al(t), so(t), sx(t);
            #pragma omp for schedule(static)
            for (int64_t a = 0; a < G; a += law::TILE) {
                const int64_t n = std::min(law::TILE, G - a), *at = col + a;
                const auto here = [at](int64_t g) { return at[g]; };
                std::fill(so.begin(), so.end(), 0.0); std::fill(sx.begin(), sx.end(), 0.0);
                for (int64_t d = 0; d < D; ++d) {
                    law::Cells z; std::memcpy(&z, Z + d * 9, sizeof(z));
                    law::gather(counts + row[d] * width, here, n, S.data()); law::gather(y2 + row[d] * width, here, n, a2.data()); law::gather(yl + row[d] * width, here, n, al.data());
                    law::share_cells(n, z, per[d], S.data(), a2.data(), al.data(), &mo[(size_t)d * t], &cd[(size_t)d * t], &ed[(size_t)d * t], &bd[(size_t)d * t], so.data(), sx.data(),
                                     curvature[d], c ? &rho[(size_t)d * t] : nullptr);
                }
                std::copy_n(so.begin(), n, sc + a); std::copy_n(sx.begin(), n, se + a);
                for (int64_t d = 0; c && d < D; ++d) law::share_model(n, &rho[(size_t)d * t], &mo[(size_t)d * t], &cd[(size_t)d * t], &ed[(size_t)d * t], &bd[(size_t)d * t], so.data(), sx.data(), c + d * G + a, le + d * G + a, pc + d * G + a);
            }
        }
    });
}

// What the squared residuals of the cells exceed their Poisson part by (see excess), arguments as above. Without w: of every gene, summed over the given donors: excess A, Poisson part B, squared
// expected counts Q (G). With weights w and variation psi (G): of every donor, summed over the genes: weighted excess less what psi explains (A) and weighted Poisson part (B) (D).
extern "C" ISOCLINE_API void law_excess_c(
    int64_t D, int64_t G, const void* C, int type, int64_t width, const int64_t* row, const int64_t* col, const double*, const double* y2, const double* yl, const double* Z,
    const double* w, const double* psi, double* A, double* B, double* Q
) {
    const size_t t = law::TILE;
    law::Source{C, type, width}.rows([&](auto* counts) {
        #pragma omp parallel num_threads(iso_rt::active_workers())
        {
            const law::ThreadNoSubnormals guard;
            std::vector<double> S(t), a2(t), al(t), u(t), v(t), q(t);
            const auto read = [&](int64_t d, int64_t a, int64_t n) {
                const int64_t* at = col + a;
                const auto here = [at](int64_t g) { return at[g]; };
                law::gather(counts + row[d] * width, here, n, S.data()); law::gather(y2 + row[d] * width, here, n, a2.data()); law::gather(yl + row[d] * width, here, n, al.data());
                law::Cells z; std::memcpy(&z, Z + d * 9, sizeof(z));
                return z;
            };
            if (!w) {
                #pragma omp for schedule(static)
                for (int64_t a = 0; a < G; a += law::TILE) {
                    const int64_t n = std::min(law::TILE, G - a);
                    std::fill(u.begin(), u.end(), 0.0); std::fill(v.begin(), v.end(), 0.0); std::fill(q.begin(), q.end(), 0.0);
                    for (int64_t d = 0; d < D; ++d) { const law::Cells z = read(d, a, n); law::excess(n, z, S.data(), a2.data(), al.data(), u.data(), v.data(), q.data()); }
                    std::copy_n(u.begin(), n, A + a); std::copy_n(v.begin(), n, B + a); std::copy_n(q.begin(), n, Q + a);
                }
            } else {
                #pragma omp for schedule(static)
                for (int64_t d = 0; d < D; ++d) {
                    double o[2] = {0.0, 0.0};
                    for (int64_t a = 0; a < G; a += law::TILE) {
                        const int64_t n = std::min(law::TILE, G - a);
                        std::fill(u.begin(), u.end(), 0.0); std::copy_n(w + a, n, u.begin()); std::copy_n(psi + a, n, v.begin());
                        const law::Cells z = read(d, a, n);
                        law::weighted_excess(n, z, S.data(), a2.data(), al.data(), u.data(), v.data(), o);
                    }
                    A[d] = o[0]; B[d] = o[1];
                }
            }
        }
    });
}

// One state's part of the average over states (see standard_average): adds to num, den, var (rows of `total` columns).
extern "C" ISOCLINE_API void law_average_c(
    int64_t D, int64_t G, const void* C, int type, int64_t width, const int64_t* row, const int64_t* col, const double* per, const double* size, const double* off,
    const double* rate, const double* share, const int64_t* unit, const int64_t* gene, int64_t total, double* num, double* den, double* var
) {
    law::Source{C, type, width}.rows([&](auto* counts) {
        #pragma omp parallel num_threads(iso_rt::active_workers())
        {
            const size_t t = law::TILE;
            std::vector<double> y(t), u(t), w(t), v(t);
            #pragma omp for schedule(static)
            for (int64_t d = 0; d < D; ++d)
                for (int64_t a = 0; a < G; a += law::TILE) {
                    const int64_t n = std::min(law::TILE, G - a), *at = col + a;
                    law::gather(counts + row[d] * width, [at](int64_t g) { return at[g]; }, n, y.data());
                    law::average(n, size[d], per[d], off ? off + d * G + a : nullptr, rate + a, share + a, y.data(), u.data(), w.data(), v.data());
                    double *nu = num + unit[d] * total, *de = den + unit[d] * total, *va = var + unit[d] * total;
                    for (int64_t g = 0; g < n; ++g) { const int64_t k = gene[a + g]; nu[k] += u[g]; de[k] += w[g]; va[k] += v[g]; }
                }
        }
    });
}

namespace law {
// A short gene tile with one scratch record per potential observation. In
// particular, the dispersion exposure of a donor depends on the same gene
// in all other donors, so its second pass must wait for both column sums.
struct PairTile {
    static constexpr int pitch = TILE / W;
    struct Pending { double m, c, e, own, rho; int gene; };
    std::vector<size_t> start;
    std::vector<Pending> pending;
    double s[pitch]{}, yy[pitch]{}, yl[pitch]{}, m[pitch]{}, c[pitch]{}, e[pitch]{}, own[pitch]{}, rho[pitch]{};
    double sc[pitch]{}, se[pitch]{}, out[pitch]{}, off[pitch]{}, pc[pitch]{};
    int slot[pitch];

    template<class T> void append(PairTable& table, int D, int64_t a, int64_t width, const T* counts,
                                  const int64_t* row, const int64_t* col, const double* per,
                                  const double* y2, const double* mixed, const double* Z, const double* curvature) {
        const int n = (int)std::min<int64_t>(pitch, (int64_t)table.size() - a);
        double total[pitch]{}, expected[pitch]{};
        start.resize((size_t)D + 1);
        pending.clear();
        for (int d = 0; d < D; ++d) {
            start[d] = pending.size();
            const double ik = 1.0 / per[d];
            int used = 0;
            for (int i = 0; i < n; ++i) {
                const size_t pos = (size_t)row[d] * width + col[a + i];
                const double value = (double)counts[pos];
                if (!(ik * value > 1.0)) continue;  // m(m-1) cannot give positive exposure
                slot[used] = i; s[used] = value; yy[used] = y2[pos]; yl[used] = mixed[pos]; ++used;
            }
            if (!used) continue;
            Cells z; std::memcpy(&z, Z + (size_t)d * 9, sizeof(z));
            std::fill_n(sc, pitch, 0.0); std::fill_n(se, pitch, 0.0);
            share_cells(used, z, per[d], s, yy, yl, m, c, e, own, sc, se, curvature[d], rho);
            for (int j = 0; j < used; ++j) if (e[j] > 0.0) {
                const int i = slot[j];
                total[i] += sc[j]; expected[i] += se[j];
                pending.push_back({m[j], c[j], e[j], own[j], rho[j], i});
            }
        }
        start[D] = pending.size();
        for (int d = 0; d < D; ++d) {
            const int used = (int)(start[d + 1] - start[d]);
            if (!used) continue;
            for (int j = 0; j < used; ++j) {
                const Pending& z = pending[start[d] + j];
                m[j] = z.m; c[j] = z.c; e[j] = z.e; own[j] = z.own; rho[j] = z.rho;
                slot[j] = z.gene; sc[j] = total[z.gene]; se[j] = expected[z.gene];
            }
            share_model(used, rho, m, c, e, own, sc, se, out, off, pc);
            for (int j = 0; j < used; ++j) if (std::isfinite(off[j]))
                table[a + slot[j]].push_back({out[j], off[j], pc[j], d});
        }
    }
};
}  // namespace law

// Compare a conservative sparse storage estimate with the three full matrices
// of counts, log exposures and within-donor variances. An indicated dense
// layout (entries == -1) is distinct from a failed allocation.
extern "C" ISOCLINE_API void* law_pair_table_c(int D, int64_t G, const void* C, int type, int64_t width,
    const int64_t* row, const int64_t* col, const double* per, const double* y2, const double* yl,
    const double* Z, const double* curvature, int64_t* entries) {
    law::arena_trim_internal();
    *entries = 0;
    std::unique_ptr<law::PairTable> table;
    try {
        std::vector<int> capacity(G);
        law::Source{C, type, width}.rows([&](auto* counts) {
            #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
            for (int64_t a = 0; a < G; a += law::TILE) {
                const int64_t z = std::min(a + law::TILE, G);
                for (int d = 0; d < D; ++d) {
                    const auto* v = counts + (size_t)row[d] * width;
                    const double ik = 1.0 / per[d];
                    for (int64_t g = a; g < z; ++g) capacity[g] += ik * (double)v[col[g]] > 1.0;
                }
            }
        });
        size_t upper = 0;
        for (int count : capacity) upper += count;
        const size_t bytes = upper * (sizeof(law::PairData) + sizeof(double)) + G * (sizeof(law::PairColumn) + sizeof(law::PairView));
        if (bytes >= (size_t)D * G * 3 * sizeof(double)) { *entries = -1; return nullptr; }
        table.reset(new law::PairTable(G));
        for (int64_t g = 0; g < G; ++g) (*table)[g].reserve(capacity[g]);
    } catch (const std::bad_alloc&) { return nullptr; }
    int failed = 0;
    law::Source{C, type, width}.rows([&](auto* counts) {
        int local_failed = 0;
        #pragma omp parallel reduction(+:local_failed) num_threads(iso_rt::active_workers())
        {
            const law::ThreadNoSubnormals guard;
            law::PairTile tile;
            #pragma omp for schedule(dynamic, 1)
            for (int64_t a = 0; a < G; a += law::PairTile::pitch) if (!local_failed) {
                try { tile.append(*table, D, a, width, counts, row, col, per, y2, yl, Z, curvature); }
                catch (const std::bad_alloc&) { local_failed = 1; }
            }
        }
        failed += local_failed;
    });
    if (failed) return nullptr;
    for (const auto& v : *table) *entries += (int64_t)v.size();
    return table.release();
}

extern "C" ISOCLINE_API void law_pair_free_c(void* table) { delete static_cast<law::PairTable*>(table); }

namespace law {
static int support_rank(const std::vector<double>& A, int p, int m) {  // Cholesky with the largest pivot first
    std::vector<double> S(A); int r = 0;
    for (; r < m; ++r) {
        int b = r;
        for (int j = r + 1; j < m; ++j) if (S[(size_t)j * p + j] > S[(size_t)b * p + b]) b = j;
        if (S[(size_t)b * p + b] <= 1e-9) break;
        for (int j = 0; j < m; ++j) std::swap(S[(size_t)r * p + j], S[(size_t)b * p + j]);
        for (int j = 0; j < m; ++j) std::swap(S[(size_t)j * p + r], S[(size_t)j * p + b]);
        for (int i = r + 1; i < m; ++i) { const double f = S[(size_t)i * p + r] / S[(size_t)r * p + r]; for (int j = r + 1; j < m; ++j) S[(size_t)i * p + j] -= f * S[(size_t)r * p + j]; }
    }
    return r;
}
}  // namespace law

// Establish eligibility in physical donor order, then sort every column
// once into the order used for moments, Newton steps and robust scores.
extern "C" ISOCLINE_API void law_pair_order_c(void* table, int D, int p, int q, const double* X,
    const int64_t* inverse, uint8_t* ok, double* moments) {
    auto& cols = *static_cast<law::PairTable*>(table);
    const int64_t G = (int64_t)cols.size();
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        std::vector<double> A((size_t)p * p);
        #pragma omp for schedule(dynamic, 64)
        for (int64_t g = 0; g < G; ++g) {
            auto& a = cols[g];
            if ((int)a.size() == D) ok[g] = 1;
            else {
                std::fill(A.begin(), A.end(), 0.0);
                for (const auto& x : a) {
                    const double* b = X + (size_t)x.donor * p;
                    for (int i = 0; i < p; ++i) for (int j = 0; j < p; ++j) A[(size_t)i * p + j] += b[i] * b[j];
                }
                const int full = law::support_rank(A, p, p), rest = law::support_rank(A, p, p - q);
                ok[g] = full - rest == q && (int)a.size() > full;
            }
            for (auto& row : a) row.donor = (int)inverse[row.donor];
            std::sort(a.begin(), a.end(), [](const law::PairData& x, const law::PairData& y) { return x.donor < y.donor; });
            double sum = 0.0, square = 0.0, mark = 0.0;
            for (const auto& x : a) {
                sum += x.count; square += x.count * x.count; mark += std::sqrt(2.0 + x.donor) * x.count;
            }
            moments[g] = sum; moments[G + g] = square; moments[2 * G + g] = mark;
            if (!(sum > 0.0)) ok[g] = 0;
        }
    }
}

namespace law {
// Coefficients start at the same least-squares fit as enter(). Every absent
// donor still contributes Q[:,d] * log(1/2), in its original summation order.
LAW_SIMD static void start_pairs(Node& n, int64_t b, const double* Q, double* sums, double* live, double* counts, int64_t span, const int64_t* at) {
    const int64_t first = b * W;
    const PairView* columns = n.pairs.data() + first;
    size_t k[W]{};
    const V empty = vlog(all(0.5));
    for (int d = 0; d < n.D; ++d) {
        double c[W]{}, off[W]{};
        bool any = false;
        for (int i = 0; i < W; ++i) {
            const PairColumn& a = *columns[i].data;
            if (k[i] >= a.size() || a[k[i]].donor != d) continue;
            const auto& r = a[k[i]++];
            any = true;
            c[i] = even_count(r.count); off[i] = r.log_mean;
            if (first + i >= n.G) continue;
            if (live) live[(size_t)d * span + at[first + i]] = 1.0;
            for (int j = 0; j < n.p; ++j) sums[(size_t)(first + i) * n.p + j] += n.X[(size_t)d * n.p + j];
        }
        const V y = any ? vlog(get(c) + 0.5) - even(get(off)) : empty;
        for (int j = 0; j < n.p; ++j) {
            double* be = &n.be[((size_t)b * n.p + j) * W];
            put(be, get(be) + Q[(size_t)j * n.D + d] * y);
        }
    }
    for (int i = 0; i < n.filled(b); ++i) counts[first + i] = (double)k[i];
}
}  // namespace law

extern "C" ISOCLINE_API void* law_pair_open_c(const void* table, int D, int64_t G, int p, int q,
    const int64_t* at, const double* X, const double* Q, double* sums, double* live, double* counts) {
    const auto& cols = *static_cast<const law::PairTable*>(table);
    std::unique_ptr<law::Node> n;
    try {
        n.reset(new law::Node(D, G, p, q, X, true));
        size_t count = 0;
        for (int64_t i = 0; i < G; ++i) count += cols[at[i]].size();
        n->u.make(count);
        std::fill_n(&n->u[0], count, 0.0);
        n->pairs.resize((size_t)n->B * law::W);
        size_t offset = 0;
        for (int64_t i = 0; i < G; ++i) {
            const auto& a = cols[at[i]];
            n->pairs[i] = {&a, &n->u[offset]};
            offset += a.size();
        }
        for (int64_t i = G; i < n->B * law::W; ++i) n->pairs[i] = n->pairs[G - 1];
    } catch (const std::bad_alloc&) { return nullptr; }
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t b = 0; b < n->B; ++b) law::start_pairs(*n, b, Q, sums, live, counts, (int64_t)cols.size(), at);
    return n.release();
}

// Of a design with columns X (D, p) of unit length, the last q tested: whether the samples with live[d, g] > 0 can estimate all q of a gene, with a residual left.
extern "C" ISOCLINE_API void law_estimable_c(int64_t D, int64_t G, int p, int q, const double* X, const double* live, uint8_t* ok) {
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        std::vector<double> A((size_t)p * p), n((size_t)law::TILE);
        #pragma omp for schedule(dynamic, 64)
        for (int64_t g = 0; g < G; ++g) {
            int64_t some = 0;
            for (int64_t d = 0; d < D; ++d) some += live[d * G + g] > 0.0;
            if (some == D) { ok[g] = 1; continue; }
            std::fill(A.begin(), A.end(), 0.0);
            for (int64_t d = 0; d < D; ++d) if (live[d * G + g] > 0.0) for (int i = 0; i < p; ++i) for (int j = 0; j < p; ++j) A[(size_t)i * p + j] += X[d * p + i] * X[d * p + j];
            const int full = law::support_rank(A, p, p), rest = law::support_rank(A, p, p - q);
            ok[g] = full - rest == q && some > full;
        }
    }
}

// For every pair of N nodes: products of the residuals of a gene, summed over samples and over the genes both see, each times sqrt(share share') (top), and share share' summed (low).
// Of node n: R[n] (genes x S) in steps of 1/16, place[n][g] row of gene g or -1, share[n] donor part of the variance of its genes.
extern "C" ISOCLINE_API void law_noise_c(int N, int64_t S, int64_t G, const int8_t* const* R, const int64_t* const* place, const double* const* share, double* top, double* low) {
    const int64_t blocks = (G + law::TILE - 1) / law::TILE;
    std::vector<double> part((size_t)blocks * N * N * 2, 0.0);  // added up in the order of the genes, whatever the threads
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        std::vector<int> on((size_t)N); std::vector<double> s((size_t)N); std::vector<const int8_t*> r((size_t)N);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t b = 0; b < blocks; ++b) {
            double *t = &part[(size_t)b * N * N * 2], *l = t + (size_t)N * N;
            for (int64_t g = b * law::TILE; g < std::min((b + 1) * law::TILE, G); ++g) {
                int n = 0;
                for (int i = 0; i < N; ++i) if (place[i][g] >= 0) { on[n] = i; r[n] = R[i] + place[i][g] * S; s[n++] = std::min(std::max(share[i][place[i][g]], 0.0), 1.0); }
                for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j) {
                    t[(size_t)on[i] * N + on[j]] += std::sqrt(s[i] * s[j]) * (double)law::products(r[i], r[j], S);
                    l[(size_t)on[i] * N + on[j]] += s[i] * s[j];
                }
            }
        }
    }
    std::fill(top, top + (size_t)N * N, 0.0); std::fill(low, low + (size_t)N * N, 0.0);
    for (int64_t b = 0; b < blocks; ++b) for (int i = 0; i < N; ++i) for (int j = 0; j < i; ++j) { top[i * N + j] += part[((size_t)b * 2 * N + i) * N + j] / 256.0; low[i * N + j] += part[((size_t)(b * 2 + 1) * N + i) * N + j]; }
    for (int i = 0; i < N; ++i) for (int j = 0; j < i; ++j) { top[j * N + i] = top[i * N + j]; low[j * N + i] = low[i * N + j]; }
}

// Distribution of the log donor variance of every gene: a mixture of J bells (centres evenly spaced, one width), learned from what donors of one arm differ by: A (G, K), log
// likelihood of every gene at its points x, all coefficients integrated out. order: genes sorted by likeness; bin: number of the g-th of them's bin (0..B-1, not falling); W (windows, B, B): weight of a
// gene of bin c for the shares of bin b, for every window; the first weighs all alike. Windows count by how well they predict every bin from the genes around it, its own left out: by the
// likelihood of all genes so predicted. rho (G, K): learned density at every gene's points; mean (G): expected log donor variance. Returns the window that counts most.
// Bins next to each other want nearly the same shares: sums over the genes of every bin, taken at one point, give the shares of one bin after the other by one Newton step from there.
// A step that gains g over genes of total weight t leaves about g^2 / t to gain: where that is more than `left`, the sums are taken anew where the step led.

// Exact parallel SIMD Bell-convolved two-sided Smyth Log-Linear Pooling (PoE) kernel for _shapes():
// Uses 8-wide SIMD law::vexp(V) for bell convolution, unique-trend lookup (<=120 vs 25,000 genes!),
// canonical-order reduction (bit-exact 1t==4t==16t==0.0!), and compiles cleanly on OpenMP, PersistentPool, & TRUE MSVC scalar!
LAW_SIMD static void smyth_poe_stage1(
    int64_t g0, int64_t g1, int K, int J, int U, double neg_half_iw2,
    const double* w_lik, const double* x_ev, const double* rho_np, const double* log_var,
    const int* inv_tr, const double* th_u, double* L_bell, double* L_np, double* ll_mat
) {
    using law::V;
    constexpr int W = law::W;
    double x_pad[136], w_pad[136];
    double lb[64];
    const int Kp = ((K + W - 1) / W) * W;
    const V nh_v = law::all(neg_half_iw2);
    for (int64_t g = g0; g < g1; ++g) {
        const double* wl = w_lik + (size_t)g * (size_t)K;
        const double* xv = x_ev + (size_t)g * (size_t)K;
        const double* rn = rho_np + (size_t)g * (size_t)K;
        double lnp = 0.0;
        for (int k = 0; k < K; ++k) { x_pad[k] = xv[k]; w_pad[k] = wl[k]; lnp += wl[k] * rn[k]; }
        for (int k = K; k < Kp; ++k) { x_pad[k] = 0.0; w_pad[k] = 0.0; }
        lnp = std::max(lnp, 1e-300);
        L_np[g] = lnp;
        for (int j = 0; j < J; ++j) {
            const V lv_v = law::all(log_var[j]);
            V acc_v = law::all(0.0);
            for (int k = 0; k < Kp; k += W) {
                const V d = law::get(x_pad + k) - lv_v;
                acc_v += law::get(w_pad + k) * law::vexp(law::larger(nh_v * d * d, law::all(-700.0)));
            }
            double ab[W];
            law::put(ab, acc_v);
            double acc = 0.0;
            for (int i = 0; i < W; ++i) acc += ab[i];
            lb[j] = std::max(acc, 1e-300);
            L_bell[(size_t)g * (size_t)J + (size_t)j] = lb[j];
        }
        const int ui = inv_tr[(size_t)g];
        for (int m = 0; m < J; ++m) {
            const double* th = &th_u[((size_t)m * (size_t)U + (size_t)ui) * (size_t)J];
            double ls = 0.0;
            for (int j = 0; j < J; ++j) ls += lb[j] * th[j];
            ls = std::max(ls, 1e-300);
            ll_mat[(size_t)g * (size_t)J + (size_t)m] = std::log(0.5 * (ls + lnp));
        }
    }
}

LAW_SIMD static void smyth_poe_stage3(
    int64_t g0, int64_t g1, int K, int J, double neg_half_iw2, double tau, double ch_opt, double inv_sig_s2,
    const double* x_ev, const double* rho_np, const double* log_var, const double* trend,
    const int* inv_tr, const double* th_opt_u, double* out_rho_mix
) {
    using law::V;
    constexpr int W = law::W;
    double x_pad[136], rsl[136], lpoe[128];
    const int Kp = ((K + W - 1) / W) * W;
    const V nh_v = law::all(neg_half_iw2);
    for (int64_t g = g0; g < g1; ++g) {
        const double* th = &th_opt_u[(size_t)inv_tr[(size_t)g] * (size_t)J];
        const double* xv = x_ev + (size_t)g * (size_t)K;
        const double* rn = rho_np + (size_t)g * (size_t)K;
        for (int k = 0; k < K; ++k) { x_pad[k] = xv[k]; rsl[k] = 0.0; }
        for (int k = K; k < Kp; ++k) { x_pad[k] = 0.0; rsl[k] = 0.0; }
        for (int j = 0; j < J; ++j) {
            const V th_v = law::all(th[j]);
            const V lv_v = law::all(log_var[j]);
            for (int k = 0; k < Kp; k += W) {
                const V d = law::get(x_pad + k) - lv_v;
                law::put(rsl + k, law::get(rsl + k) + th_v * law::vexp(law::larger(nh_v * d * d, law::all(-700.0))));
            }
        }
        double rsl_mx = 1e-300, rnp_mx = 1e-300;
        for (int k = 0; k < K; ++k) {
            if (rsl[k] > rsl_mx) rsl_mx = rsl[k];
            if (rn[k] > rnp_mx) rnp_mx = rn[k];
        }
        const double inv_rsl = 1.0 / rsl_mx, inv_rnp = 1.0 / rnp_mx;
        double lpmx = -1e300;
        for (int k = 0; k < K; ++k) {
            const double a = std::max(rsl[k] * inv_rsl, 1e-300);
            const double b = std::max(rn[k] * inv_rnp, 1e-300);
            const double lp = tau * std::log(a) + (1.0 - tau) * std::log(b);
            lpoe[k] = lp;
            if (lp > lpmx) lpmx = lp;
        }
        double* out_g = out_rho_mix + (size_t)g * (size_t)K;
        const double ctr = trend[g] + ch_opt;
        for (int k = 0; k < K; ++k) {
            const double rpoe = std::exp(std::max(lpoe[k] - lpmx, -700.0));
            const double rnp_n = std::max(rn[k] * inv_rnp, 1e-300);
            const double phi_r = 0.5 * std::erfc(-(xv[k] - ctr) * inv_sig_s2);
            const double phi2 = phi_r * phi_r;
            const double wg = (1.0 - tau) * (phi2 * phi2);
            out_g[k] = std::max(((1.0 - wg) * rpoe + wg * rnp_n) * rnp_mx, 1e-300);
        }
    }
}


extern "C" ISOCLINE_API void law_smyth_mod_prep_c(
    int64_t G, int K,
    const double* A, const double* bt, const double* v_cal, const double* x, const double* rho,
    double* out_zbar_sq, double* out_iqr_diff
) {
    auto work = [&](int64_t g0, int64_t g1) {
        const law::ThreadNoSubnormals guard;
        double wp[128];
        for (int64_t g = g0; g < g1; ++g) {
            const double* Ag = A + (size_t)g * K;
            const double* btg = bt + (size_t)g * K;
            const double* vg = v_cal + (size_t)g * K;
            const double* xg = x + (size_t)g * K;
            const double* rg = rho + (size_t)g * K;
            double amx = Ag[0], rsum = 0.0;
            for (int k = 1; k < K; ++k) if (Ag[k] > amx) amx = Ag[k];
            double wsum = 0.0;
            for (int k = 0; k < K; ++k) {
                const double wv = std::exp(std::max(Ag[k] - amx, -700.0)) * rg[k];
                wp[k] = wv; wsum += wv; rsum += rg[k];
            }
            const double inv_w = 1.0 / std::max(wsum, 1e-300);
            const double inv_r = 1.0 / std::max(rsum, 1e-300);
            double cs = 0.0, acc = 0.0;
            int idx25 = 0, idx75 = 0;
            for (int k = 0; k < K; ++k) {
                cs += rg[k] * inv_r;
                if (cs < 0.25) idx25 = k + 1;
                if (cs < 0.75) idx75 = k + 1;
                acc += (wp[k] * inv_w) * (btg[k] / std::sqrt(std::max(vg[k], 1e-300)));
            }
            if (idx25 >= K) idx25 = K - 1;
            if (idx75 >= K) idx75 = K - 1;
            out_iqr_diff[g] = xg[idx75] - xg[idx25];
            out_zbar_sq[g] = acc * acc;
        }
    };
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t g0 = 0; g0 < G; g0 += 256) work(g0, std::min<int64_t>(g0 + 256, G));
#else
    law_mt::run_chunks(G, 256, work);
#endif
}

extern "C" ISOCLINE_API void law_smyth_poe_c(
    int64_t G, int K, int J,
    const double* w_lik,
    const double* x_ev,
    const double* rho_np,
    const double* log_var,
    const double* trend,
    const int64_t* can_g,
    const double* lh_grid,
    const double* hv_grid,
    const double* ch_grid,
    double width,
    double* out_ll_grid,
    double* out_tau,
    double* out_lh_opt,
    double* out_h_opt,
    double* out_ch_opt,
    double* out_rho_mix
) {
    if (G <= 0 || K <= 0 || J <= 0 || J > 64 || K > 128) return;
    const double inv_w = 1.0 / width;
    const double neg_half_iw2 = -0.5 * inv_w * inv_w;

    std::vector<double> uniq_tr((size_t)G);
    for (int64_t g = 0; g < G; ++g) uniq_tr[(size_t)g] = trend[g];
    std::sort(uniq_tr.begin(), uniq_tr.end());
    uniq_tr.erase(std::unique(uniq_tr.begin(), uniq_tr.end()), uniq_tr.end());
    const int U = (int)uniq_tr.size();
    std::vector<int> inv_tr((size_t)G);
    for (int64_t g = 0; g < G; ++g) {
        inv_tr[(size_t)g] = (int)(std::lower_bound(uniq_tr.begin(), uniq_tr.end(), trend[g]) - uniq_tr.begin());
    }

    std::vector<double> th_u((size_t)J * (size_t)U * (size_t)J);
    for (int m = 0; m < J; ++m) {
        const double hv = hv_grid[m], ch = ch_grid[m], ech = std::exp(ch);
        for (int u = 0; u < U; ++u) {
            const double tr = uniq_tr[(size_t)u];
            double* dst = &th_u[((size_t)m * (size_t)U + (size_t)u) * (size_t)J];
            double mx = -1e300;
            for (int j = 0; j < J; ++j) {
                const double d = log_var[j] - tr;
                double nd = -d;
                if (nd < -60.0) nd = -60.0;
                else if (nd > 60.0) nd = 60.0;
                const double lt = -hv * ((d - ch) + ech * std::exp(nd));
                dst[j] = lt;
                if (lt > mx) mx = lt;
            }
            double sm = 0.0;
            for (int j = 0; j < J; ++j) { dst[j] = std::exp(std::max(dst[j] - mx, -700.0)); sm += dst[j]; }
            const double inv_sm = 1.0 / sm;
            for (int j = 0; j < J; ++j) dst[j] *= inv_sm;
        }
    }

    std::vector<double> L_bell((size_t)G * (size_t)J);
    std::vector<double> L_np((size_t)G);
    std::vector<double> ll_mat((size_t)G * (size_t)J);

    auto stage1 = [&](int64_t g0, int64_t g1) { smyth_poe_stage1(g0, g1, K, J, U, neg_half_iw2, w_lik, x_ev, rho_np, log_var, inv_tr.data(), th_u.data(), L_bell.data(), L_np.data(), ll_mat.data()); };
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t g0 = 0; g0 < G; g0 += 256) stage1(g0, std::min<int64_t>(g0 + 256, G));
#else
    law_mt::run_chunks(G, 256, stage1);
#endif

    double ll_max = -1e300;
    for (int m = 0; m < J; ++m) {
        double tot = 0.0;
        for (int64_t i = 0; i < G; ++i) tot += ll_mat[(size_t)can_g[i] * (size_t)J + (size_t)m];
        out_ll_grid[m] = tot;
        if (tot > ll_max) ll_max = tot;
    }
    double wh[64], wsm = 0.0;
    for (int m = 0; m < J; ++m) { wh[m] = std::exp(std::max(out_ll_grid[m] - ll_max, -700.0)); wsm += wh[m]; }
    double lh_opt = 0.0;
    for (int m = 0; m < J; ++m) lh_opt += (wh[m] / wsm) * lh_grid[m];
    const double h_opt = std::exp(lh_opt);
    auto digamma_exact = [](double x) {
        double r = 0.0;
        while (x < 8.0) { r -= 1.0 / x; x += 1.0; }
        const double inv = 1.0 / x, inv2 = inv * inv;
        return r + std::log(x) - 0.5 * inv - inv2 * (1.0/12.0 - inv2 * (1.0/120.0 - inv2 * (1.0/252.0 - inv2 * (1.0/240.0 - inv2 * (1.0/132.0)))));
    };
    auto trigamma_exact = [](double x) {
        double r = 0.0;
        while (x < 8.0) { r += 1.0 / (x * x); x += 1.0; }
        const double inv = 1.0 / x, inv2 = inv * inv;
        return r + inv + 0.5 * inv2 + inv2 * inv * (1.0/6.0 - inv2 * (1.0/30.0 - inv2 * (1.0/42.0 - inv2 * (1.0/30.0 - inv2 * (5.0/66.0)))));
    };
    const double ch_opt = digamma_exact(h_opt) - lh_opt;
    const double ech_opt = std::exp(ch_opt);
    const double sig_tot = std::sqrt(trigamma_exact(h_opt) + width * width);
    const double inv_sig_s2 = 1.0 / (sig_tot * std::sqrt(2.0));
    *out_lh_opt = lh_opt; *out_h_opt = h_opt; *out_ch_opt = ch_opt;

    std::vector<double> th_opt_u((size_t)U * (size_t)J);
    for (int u = 0; u < U; ++u) {
        const double tr = uniq_tr[(size_t)u];
        double* dst = &th_opt_u[(size_t)u * (size_t)J];
        double mx = -1e300;
        for (int j = 0; j < J; ++j) {
            const double d = log_var[j] - tr;
            double nd = -d;
            if (nd < -60.0) nd = -60.0;
            else if (nd > 60.0) nd = 60.0;
            const double lt = -h_opt * ((d - ch_opt) + ech_opt * std::exp(nd));
            dst[j] = lt;
            if (lt > mx) mx = lt;
        }
        double sm = 0.0;
        for (int j = 0; j < J; ++j) { dst[j] = std::exp(std::max(dst[j] - mx, -700.0)); sm += dst[j]; }
        const double inv_sm = 1.0 / sm;
        for (int j = 0; j < J; ++j) dst[j] *= inv_sm;
    }

    std::vector<double> tau_g((size_t)G);
    for (int64_t g = 0; g < G; ++g) {
        const double* th = &th_opt_u[(size_t)inv_tr[(size_t)g] * (size_t)J];
        const double* lb = &L_bell[(size_t)g * (size_t)J];
        double ls = 0.0;
        for (int j = 0; j < J; ++j) ls += lb[j] * th[j];
        ls = std::max(ls, 1e-300);
        tau_g[g] = ls / std::max(ls + L_np[g], 1e-300);
    }
    double tau_sum = 0.0;
    for (int64_t i = 0; i < G; ++i) tau_sum += tau_g[can_g[i]];
    const double tau = tau_sum / (double)G;
    *out_tau = tau;

    auto stage3 = [&](int64_t g0, int64_t g1) { smyth_poe_stage3(g0, g1, K, J, neg_half_iw2, tau, ch_opt, inv_sig_s2, x_ev, rho_np, log_var, trend, inv_tr.data(), th_opt_u.data(), out_rho_mix); };
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t g0 = 0; g0 < G; g0 += 256) stage3(g0, std::min<int64_t>(g0 + 256, G));
#else
    law_mt::run_chunks(G, 256, stage3);
#endif
}

extern "C" ISOCLINE_API int law_shapes_c(
    int64_t G, int K, int J, const double* A, const double* x, const int64_t* order, const double* centre, double width, int B, const int64_t* bin, int windows, const double* W, double tol,
    double* rho, double* mean
) {
    const law::Bells bells(J, centre[0], J > 1 ? centre[1] - centre[0] : 0.0, width);
    const double extra = 1.0 / J;
    law::Kinds L(G, J);
    std::vector<double> common(J), theta((size_t)B * J);
    std::vector<int64_t> first((size_t)B + 1, G);
    for (int64_t g = G - 1; g >= 0; --g) first[bin[g]] = g;
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<double> H((size_t)J * K), a(K);
        #pragma omp for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            const double *Ag = A + order[g] * K;
            double mx = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < K; ++k) mx = std::max(mx, Ag[k]);
            for (int k = 0; k < K; ++k) a[k] = law::vexp(Ag[k] - mx);
            bells.sums(K, x + order[g] * K, a.data(), H.data());
            for (int j = 0; j < J; ++j) L.at(g, j) = std::max(H[j], 1e-35);
        }
    }
#else
    law_mt::run_workers((int64_t)(G), 8, [&](int, int, auto&& _mt_next) {

        const law::ThreadNoSubnormals guard;
        std::vector<double> H((size_t)J * K), a(K);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t g = (int64_t)_mt_lo; g < (int64_t)_mt_hi; ++g) {

            const double *Ag = A + order[g] * K;
            double mx = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < K; ++k) mx = std::max(mx, Ag[k]);
            for (int k = 0; k < K; ++k) a[k] = law::vexp(Ag[k] - mx);
            bells.sums(K, x + order[g] * K, a.data(), H.data());
            for (int j = 0; j < J; ++j) L.at(g, j) = std::max(H[j], 1e-35);
        
            }
        });

        });
#endif
    { const law::ThreadNoSubnormals guard; law::Shares f(L); f.solve(extra, tol, true, common.data()); }
    for (int b = 0; b < B; ++b) std::copy(common.begin(), common.end(), theta.begin() + (size_t)b * J);
    int window = 0;
    if (windows > 1) {
        const int parts = (B + 7) / 8;  // eight bins to a part
        const size_t JJ = (size_t)J * J;
        std::vector<double> point((size_t)parts * J), points, score(B), total(windows), mixed((size_t)B * J, 0.0), R0((size_t)B * J, 0.0), H0((size_t)B * JJ, 0.0);
        const auto restart = [&]() { for (int part = 0; part < parts; ++part) std::copy(common.begin(), common.end(), point.begin() + (size_t)part * J); };
        restart();
#ifdef _OPENMP
        #pragma omp parallel num_threads(iso_rt::active_workers())
        {
            const law::ThreadNoSubnormals guard;
            law::Shares f(L);
            #pragma omp for schedule(dynamic, 1)
            for (int c = 0; c < B; ++c) f.add(common.data(), first[c], first[c + 1], &R0[(size_t)c * J], &H0[(size_t)c * JJ]);  // sums at the common shares, where the two widest windows start
        }
#else
        law_mt::run_workers((int64_t)B, 1, [&](int, int, auto&& _mt_next) {
            const law::ThreadNoSubnormals guard;
            law::Shares f(L);
            _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
                for (int c = (int)_mt_lo; c < (int)_mt_hi; ++c) f.add(common.data(), first[c], first[c + 1], &R0[(size_t)c * J], &H0[(size_t)c * JJ]);
            });
        });
#endif
        struct Walk { int b, end, tries; bool known; const double *R, *H; };  // over bins b..end-1; known: sums R and H over the genes of every bin at the point of the part that holds b
        std::vector<Walk> walks;
        std::vector<std::pair<int, int>> sums;  // walk, bin
        law::Raw<double> Rs, Hs;
        Rs.make((size_t)parts * B * J); Hs.make((size_t)parts * B * JJ);
        double all = 0.0;
        for (int w = 0; w < 2 * windows; ++w) {  // first every window without the bin's own genes, from the widest on; then, those that count, with them
            const bool own = w >= windows;
            const int v = own ? w - windows : w, chain = w == 1 ? 4 : 1;  // the widest window, whose shares are not known yet: four parts in a row, each from where the last one led
            const double weight = own ? std::exp(total[v] - total[window]) : 0.0, left = own ? 2e-7 : 2e-4;
            const double* V = W + (size_t)v * B * B;
            if (own && weight < 1e-3) continue;
            if (own) std::copy_n(&points[(size_t)v * parts * J], (size_t)parts * J, point.data());
            walks.clear();
            for (int part = 0; part < parts; part += chain) walks.push_back({part * 8, std::min((part + chain) * 8, B), 0, w < 2, R0.data(), H0.data()});
            bool more = true;
#ifdef _OPENMP
            #pragma omp parallel num_threads(iso_rt::active_workers())
            {
                const law::ThreadNoSubnormals guard;
                law::Shares f(L);
                std::vector<double> r(J), h(JJ);
                while (more) {
                    #pragma omp for schedule(dynamic, 1)
                    for (int k = 0; k < (int)walks.size(); ++k) {  // as far as the known sums lead
                        Walk& a = walks[k];
                        while (a.b < a.end && a.known) {
                            const double* u = V + (size_t)a.b * B;
                            double *m = &point[(size_t)(a.b / 8) * J], *to = &theta[(size_t)a.b * J], t = 0.0;
                            std::fill(r.begin(), r.end(), 0.0); std::fill(h.begin(), h.end(), 0.0);
                            for (int c = 0; c < B; ++c) {
                                if ((c == a.b && !own) || u[c] <= 0.0) continue;
                                t += u[c] * (double)(first[c + 1] - first[c]);
                                for (int j = 0; j < J; ++j) r[j] += u[c] * a.R[(size_t)c * J + j];
                                for (int k2 = 0; k2 < J; ++k2) { const double* s = a.H + (size_t)c * JJ + (size_t)k2 * J; double* to2 = &h[(size_t)k2 * J]; for (int j = 0; j <= k2; ++j) to2[j] += u[c] * s[j]; }  // lower half
                            }
                            std::copy_n(m, J, to);
                            const double g = t > 0.0 ? f.step(t, extra * t / (double)G, r.data(), h.data(), to) : 0.0;
                            if (g * g > left * t) {
                                std::copy_n(to, J, m); a.known = false;
                                if (++a.tries < 200) break;
                            }
                            if (!own) score[a.b] = f.add(to, first[a.b], first[a.b + 1], nullptr, nullptr);
                            a.tries = 0;
                            if (++a.b % 8 == 0 && a.b < a.end) { std::copy_n(m, J, m + J); a.known = false; }
                        }
                    }
                    #pragma omp single
                    {
                        sums.clear();
                        for (int k = 0; k < (int)walks.size(); ++k) {
                            Walk& a = walks[k];
                            if (a.b >= a.end) continue;
                            a.known = true; a.R = &Rs[(size_t)k * B * J]; a.H = &Hs[(size_t)k * B * JJ];
                            for (int c = 0; c < B; ++c) {
                                bool use = false;
                                for (int b = a.b; b < std::min(a.b / 8 * 8 + 8, B); ++b) use = use || V[(size_t)b * B + c] > 0.0;
                                if (use) sums.push_back({k, c});
                            }
                        }
                        more = !sums.empty();
                    }
                    #pragma omp for schedule(dynamic, 1)
                    for (int i = 0; i < (int)sums.size(); ++i) {
                        const int k = sums[i].first, c = sums[i].second;
                        double *R = &Rs[((size_t)k * B + c) * J], *H = &Hs[((size_t)k * B + c) * JJ];
                        std::fill_n(R, J, 0.0); std::fill_n(H, JJ, 0.0);
                        f.add(&point[(size_t)(walks[k].b / 8) * J], first[c], first[c + 1], R, H);
                    }
                }
            }
#else
            while (more) {
                law_mt::run_workers((int64_t)walks.size(), 1, [&](int, int, auto&& _mt_next) {
                    const law::ThreadNoSubnormals guard;
                    law::Shares f(L);
                    std::vector<double> r(J), h(JJ);
                    _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
                        for (int k = (int)_mt_lo; k < (int)_mt_hi; ++k) {
                            Walk& a = walks[k];
                            while (a.b < a.end && a.known) {
                                const double* u = V + (size_t)a.b * B;
                                double *m = &point[(size_t)(a.b / 8) * J], *to = &theta[(size_t)a.b * J], t = 0.0;
                                std::fill(r.begin(), r.end(), 0.0); std::fill(h.begin(), h.end(), 0.0);
                                for (int c = 0; c < B; ++c) {
                                    if ((c == a.b && !own) || u[c] <= 0.0) continue;
                                    t += u[c] * (double)(first[c + 1] - first[c]);
                                    for (int j = 0; j < J; ++j) r[j] += u[c] * a.R[(size_t)c * J + j];
                                    for (int k2 = 0; k2 < J; ++k2) { const double* s = a.H + (size_t)c * JJ + (size_t)k2 * J; double* to2 = &h[(size_t)k2 * J]; for (int j = 0; j <= k2; ++j) to2[j] += u[c] * s[j]; }
                                }
                                std::copy_n(m, J, to);
                                const double g = t > 0.0 ? f.step(t, extra * t / (double)G, r.data(), h.data(), to) : 0.0;
                                if (g * g > left * t) {
                                    std::copy_n(to, J, m); a.known = false;
                                    if (++a.tries < 200) break;
                                }
                                if (!own) score[a.b] = f.add(to, first[a.b], first[a.b + 1], nullptr, nullptr);
                                a.tries = 0;
                                if (++a.b % 8 == 0 && a.b < a.end) { std::copy_n(m, J, m + J); a.known = false; }
                            }
                        }
                    });
                });
                sums.clear();
                for (int k = 0; k < (int)walks.size(); ++k) {
                    Walk& a = walks[k];
                    if (a.b >= a.end) continue;
                    a.known = true; a.R = &Rs[(size_t)k * B * J]; a.H = &Hs[(size_t)k * B * JJ];
                    for (int c = 0; c < B; ++c) {
                        bool use = false;
                        for (int b = a.b; b < std::min(a.b / 8 * 8 + 8, B); ++b) use = use || V[(size_t)b * B + c] > 0.0;
                        if (use) sums.push_back({k, c});
                    }
                }
                more = !sums.empty();
                if (more) {
                    law_mt::run_workers((int64_t)sums.size(), 1, [&](int, int, auto&& _mt_next) {
                        const law::ThreadNoSubnormals guard;
                        law::Shares f(L);
                        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
                            for (int i = (int)_mt_lo; i < (int)_mt_hi; ++i) {
                                const int k = sums[i].first, c = sums[i].second;
                                double *R = &Rs[((size_t)k * B + c) * J], *H = &Hs[((size_t)k * B + c) * JJ];
                                std::fill_n(R, J, 0.0); std::fill_n(H, JJ, 0.0);
                                f.add(&point[(size_t)(walks[k].b / 8) * J], first[c], first[c + 1], R, H);
                            }
                        });
                    });
                }
            }
#endif
            if (own) { all += weight; for (size_t i = 0; i < theta.size(); ++i) mixed[i] += weight * theta[i]; continue; }
            total[v] = 0.0;
            for (double l : score) total[v] += l;
            if (total[v] > total[window]) window = v;
            points.insert(points.end(), point.begin(), point.end());
            if (v == 0) restart();
        }
        for (size_t i = 0; i < theta.size(); ++i) theta[i] = mixed[i] / all;
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<double> H((size_t)J * K);
        #pragma omp for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            const double *Ag = A + order[g] * K, *xg = x + order[g] * K, *th = &theta[(size_t)bin[g] * J];
            double *to = rho + order[g] * K, mx = -std::numeric_limits<double>::infinity(), s = 0.0, m = 0.0;
            bells.at(K, xg, H.data());
            std::fill_n(to, K, 0.0);
            for (int j = 0; j < J; ++j) for (int k = 0; k < K; ++k) to[k] += th[j] * H[(size_t)j * K + k];
            for (int k = 0; k < K; ++k) mx = std::max(mx, Ag[k]);
            for (int k = 0; k < K; ++k) { const double w = law::vexp(Ag[k] - mx) * to[k]; s += w; m += w * xg[k]; }
            mean[order[g]] = m / s;
        }
    }
#else
    law_mt::run_workers_static(G, [&](int, int, auto&& _mt_next) {
        const law::ThreadNoSubnormals guard;
        std::vector<double> H((size_t)J * K);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t g = _mt_lo; g < _mt_hi; ++g) {
                const double *Ag = A + order[g] * K, *xg = x + order[g] * K, *th = &theta[(size_t)bin[g] * J];
                double *to = rho + order[g] * K, mx = -std::numeric_limits<double>::infinity(), s = 0.0, m = 0.0;
                bells.at(K, xg, H.data());
                std::fill_n(to, K, 0.0);
                for (int j = 0; j < J; ++j) for (int k = 0; k < K; ++k) to[k] += th[j] * H[(size_t)j * K + k];
                for (int k = 0; k < K; ++k) mx = std::max(mx, Ag[k]);
                for (int k = 0; k < K; ++k) { const double w = law::vexp(Ag[k] - mx) * to[k]; s += w; m += w * xg[k]; }
                mean[order[g]] = m / s;
            }
        });
    });
#endif
    return window;
}

// Shares pi of the variances s2 (M) under which effects b are most likely around the centre c, no fewer than half of the genes at the smallest; likelihoods L, fit: log of the largest of every gene.
static void shares_around(int64_t G, int q, int M, const double* b, const double* var, const double* far, const double* E, const double* s2, const double* c, double tol, bool fresh, law::Kinds& L, double* pi, double* fit) {
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<double> e(M);
        #pragma omp for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            double r2 = far[g] * var[g], mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < q; ++j) r2 += c[j] * (c[j] - 2.0 * b[g * q + j]);
            r2 = std::max(r2, 0.0);
            for (int m = 0; m < M; ++m) { const double t = var[g] + s2[m] * E[g]; e[m] = -0.5 * (r2 / t + q * law::vlog(t)); mx = std::max(mx, e[m]); }
            for (int m = 0; m < M; ++m) L.at(g, m) = std::max(law::vexp(e[m] - mx), 1e-35);
            fit[g] = mx;
        }
    }
#else
    law_mt::run_workers_static(G, [&](int, int, auto&& _mt_next) {
        const law::ThreadNoSubnormals guard;
        std::vector<double> e(M);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t g = _mt_lo; g < _mt_hi; ++g) {
                double r2 = far[g] * var[g], mx = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < q; ++j) r2 += c[j] * (c[j] - 2.0 * b[g * q + j]);
                r2 = std::max(r2, 0.0);
                for (int m = 0; m < M; ++m) { const double t = var[g] + s2[m] * E[g]; e[m] = -0.5 * (r2 / t + q * law::vlog(t)); mx = std::max(mx, e[m]); }
                for (int m = 0; m < M; ++m) L.at(g, m) = std::max(law::vexp(e[m] - mx), 1e-35);
                fit[g] = mx;
            }
        });
    });
#endif
    { const law::ThreadNoSubnormals guard; law::Shares f(L); f.solve(1.0 / M, tol, fresh, pi); }
    if (M > 1 && pi[0] < 0.5) {
        double rest = 0.0; for (int m = 1; m < M; ++m) rest += pi[m];
        const double sc_r = rest > 0.0 ? 0.5 / rest : 0.5 / (M - 1);
        pi[0] = 0.5;
        for (int m = 1; m < M; ++m) pi[m] = rest > 0.0 ? pi[m] * sc_r : sc_r;
    }
}

// Zero of the contrast: the most likely centre c (q) of the effects b (G, q), var their variance, if effects are normal around it with variances s2 (M) in units of the donor
// variance E (G) and unknown shares. How far a gene is from the zero that b was measured at is given (far, G: twice the log likelihood it costs); from there distances change as those of normal
// numbers. Climbs from the centre given: shares, then a Newton step of the centre (at most ten times that of EM), half of it and again half where the likelihood falls, until steps are below 1e-4 of
// a typical standard error or a shortened one gains nothing.
extern "C" ISOCLINE_API void law_zero_c(int64_t G, int q, int M, const double* b, const double* var, const double* far, const double* E, const double* s2, double tol, double small, double* c) {
    law::Kinds L(G, M);
    std::vector<double> pi(M), gr((size_t)G * q), cu((size_t)G * q), in(G), fit(G), from(c, c + q), move((size_t)q, 0.0);
    double high = -std::numeric_limits<double>::infinity();
    bool cut = false;
    for (int it = 0; it < 200; ++it) {
        shares_around(G, q, M, b, var, far, E, s2, c, tol, it == 0, L, pi.data(), fit.data());
        #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
        for (int64_t g = 0; g < G; ++g) {
            double s = 0.0, one = 0.0, two = 0.0;
            for (int m = 0; m < M; ++m) { const double r = pi[m] * L.at(g, m), i = 1.0 / (var[g] + s2[m] * E[g]); s += r; one += r * i; two += r * i * i; }
            one /= s; two /= s; in[g] = one; fit[g] += law::vlog(s);
            for (int j = 0; j < q; ++j) { const double d = b[g * q + j] - c[j]; gr[g * q + j] = one * d; cu[g * q + j] = one - (two - one * one) * d * d; }
        }
        double w = 0.0, step = 0.0, now = 0.0;
        for (int64_t g = 0; g < G; ++g) { w += in[g]; now += fit[g]; }
        if (now < high - tol) {
            for (int j = 0; j < q; ++j) { move[j] *= 0.5; c[j] = from[j] + move[j]; step = std::max(step, std::fabs(move[j])); }
            if (step < small) { std::copy(from.begin(), from.end(), c); return; }
            cut = true;
            continue;
        }
        if (cut && now <= high + tol) { std::copy(from.begin(), from.end(), c); return; }  // down at first, then nothing to gain: this is the top
        high = now;
        cut = false;
        std::copy_n(c, q, from.begin());
        for (int j = 0; j < q; ++j) {
            double a = 0.0, h = 0.0;
            for (int64_t g = 0; g < G; ++g) { a += gr[g * q + j]; h += cu[g * q + j]; }
            a /= std::max(h, 0.1 * w); move[j] = a; c[j] += a; step = std::max(step, std::fabs(a));
        }
        if (step < small) return;
    }
}

// Log likelihood of the effects around the centre c (see law_zero_c).
extern "C" ISOCLINE_API double law_zero_fit_c(int64_t G, int q, int M, const double* b, const double* var, const double* far, const double* E, const double* s2, const double* c) {
    law::Kinds L(G, M);
    std::vector<double> pi(M), fit(G);
    shares_around(G, q, M, b, var, far, E, s2, c, 1e-2, true, L, pi.data(), fit.data());
    double sum = 0.0;
    for (int64_t g = 0; g < G; ++g) {
        double s = 0.0;
        for (int m = 0; m < M; ++m) s += pi[m] * L.at(g, m);
        sum += fit[g] + std::log(std::max(s, 1e-300));
    }
    return sum;
}

namespace law {
// Likelihood r (P, W) of effects b (K) of variance v (K) under true effects of variance s (P, W) e (K), averaged over k with weights a; less the largest log likelihood, which is returned.
LAW_SIMD static double densities(int K, int P, int q, const double* b, const double* v, const double* a, const double* e, const double* s, double* l, double* r) {
    V top = all(-1e300);
    for (int p = 0; p < P; ++p) for (int k = 0; k < K; ++k) {
        const V t = v[k] + get(s + (size_t)p * W) * e[k], x = -0.5 * (b[k] * b[k] / t + (double)q * vlog(t));
        put(l + ((size_t)p * K + k) * W, x);
        if (a[k] > 0.0) top = larger(top, x);
    }
    double most = -1e300;
    for (int i = 0; i < W; ++i) most = std::max(most, top[i]);
    if (most == -1e300) most = 0.0;
    for (int p = 0; p < P; ++p) {
        V t = all(0.0);
        for (int k = 0; k < K; ++k) t += a[k] * vexp(lesser(get(l + ((size_t)p * K + k) * W) - most, all(0.0)));
        put(r + (size_t)p * W, t);
    }
    return most;
}
}  // namespace law

// Shares pi of M effect sizes (variance s2 in units of the donor variance) under which all genes are most likely, given the density rho (G, K) of the log donor
// variance at every gene's points x. bt, v (G, K): observed effect and its variance there. ll: their log likelihood.
extern "C" ISOCLINE_API void law_effects_c(
    int64_t G, int K, int M, int q, const double* A, const double* bt, const double* v, const double* x, const double* s2, const double* rho, double tol, double* pi, double* ll
) {
    law::Kinds L(G, M);
    std::vector<double> shift(G);
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        const int P = (M + law::W - 1) / law::W;  // vectors of effect sizes
        std::vector<double> a(K), e(K), le((size_t)P * law::W * K), size((size_t)P * law::W, 0.0), r((size_t)P * law::W);
        std::copy(s2, s2 + M, size.begin());
        #pragma omp for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            const double *Ag = A + g * K, *bg = bt + g * K, *vg = v + g * K;
            double mx = -std::numeric_limits<double>::infinity(), lmx, top = 0.0;
            for (int k = 0; k < K; ++k) mx = std::max(mx, Ag[k]);
            for (int k = 0; k < K; ++k) { a[k] = law::vexp(Ag[k] - mx) * rho[g * K + k]; e[k] = law::vexp(x[g * K + k]); }
            lmx = law::densities(K, P, q, bg, vg, a.data(), e.data(), size.data(), le.data(), r.data());
            for (int m = 0; m < M; ++m) top = std::max(top, r[m]);
            top = std::max(top, 1e-300);
            shift[g] = lmx + std::log(top);
            for (int m = 0; m < M; ++m) L.at(g, m) = std::max(r[m] / top, 1e-35);
        }
    }
#else
    law_mt::run_workers_static(G, [&](int, int, auto&& _mt_next) {
        const law::ThreadNoSubnormals guard;
        const int P = (M + law::W - 1) / law::W;  // vectors of effect sizes
        std::vector<double> a(K), e(K), le((size_t)P * law::W * K), size((size_t)P * law::W, 0.0), r((size_t)P * law::W);
        std::copy(s2, s2 + M, size.begin());
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t g = _mt_lo; g < _mt_hi; ++g) {
                const double *Ag = A + g * K, *bg = bt + g * K, *vg = v + g * K;
                double mx = -std::numeric_limits<double>::infinity(), lmx, top = 0.0;
                for (int k = 0; k < K; ++k) mx = std::max(mx, Ag[k]);
                for (int k = 0; k < K; ++k) { a[k] = law::vexp(Ag[k] - mx) * rho[g * K + k]; e[k] = law::vexp(x[g * K + k]); }
                lmx = law::densities(K, P, q, bg, vg, a.data(), e.data(), size.data(), le.data(), r.data());
                for (int m = 0; m < M; ++m) top = std::max(top, r[m]);
                top = std::max(top, 1e-300);
                shift[g] = lmx + std::log(top);
                for (int m = 0; m < M; ++m) L.at(g, m) = std::max(r[m] / top, 1e-35);
            }
        });
    });
#endif
    const law::ThreadNoSubnormals guard;
    law::Shares f(L);
    f.solve(1.0 / M, tol, true, pi);
    *ll = f.add(pi, 0, G, nullptr, nullptr);
    for (int64_t g = 0; g < G; ++g) *ll += shift[g];
}

// Evidence at the observed effect of every gene and at J given effects x (G, J), with the null probability of a larger effect. Without threshold (delta = 0) x[0] is followed by `even`
// multiples of x[1] and then by effects each 2^(1/4) times the last.
extern "C" ISOCLINE_API void law_evidence_c(
    int64_t G, int K, int M, int q, int J, int even, int Z, const double* A, const double* bt, const double* b, const double* v, const double* x2, const double* s2,
    const double* pi, const double* rho, double c0, double delta, const double* effects, const int64_t* order,
    const double* tail, const double* ref_tail, int nz, double zmax, const double* zg, // tail: own null P(|T|>z); ref_tail: Gaussian P(|Z|>z) for rE copula
    int F, const double* odd, const double* grow,                                    // (G, F) or null: probability that a donor is off unseen, and the factor by which that adds to the variance
    double* e_obs, double* p_obs, float* E, float* lP, float* rE,                    // (G,), (G,), (G, J), log (G, J), root evidence at noise size zg (G, Z)
    double* summary                                                                  // (G, 7): effect, variance, log donor variance, shrunken effect, P(sign <), P(null component), donor share
) {
    const law::Tail tab(tail, nz, (nz - 1) / zmax);
    const law::Tail rtab(ref_tail ? ref_tail : tail, nz, (nz - 1) / zmax);
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        const int Jw = (J + law::W - 1) / law::W * law::W; const size_t most = (size_t)K * M + law::W;
        std::vector<double> wk(K), t2(K), isv(K), same(K), xg(Jw), re(J), ze(J), tot(J), s(J), pn(Jw), pl(most), pv(most), pt(most), pw(most), pb(most);
        std::vector<int> pk(most, 0), pm(most, 0);
        law::Pairs pairs((size_t)K * M, J);
        #pragma omp for schedule(dynamic, 64)
        for (int64_t g = 0; g < G; ++g) {
            const double *Ag = A + g * K, *vg = v + g * K, *rh = rho + g * K, *bg = bt + g * K, *bf = b + g * K;
            const int64_t to = order[g];
            double mx = -std::numeric_limits<double>::infinity(), tr = 0.0, mean = 0.0, off = 0.0;
            for (int k = 0; k < K; ++k) mx = std::max(mx, Ag[k]);
            for (int k = 0; k < K; ++k) { wk[k] = law::vexp(Ag[k] - mx) * rh[k]; tr += wk[k]; isv[k] = 1.0 / std::sqrt(vg[k]); t2[k] = law::vexp(x2[g * K + k]); }
            for (int k = 0; k < K; ++k) { wk[k] /= tr; mean += wk[k] * vg[k]; }
            for (int f = 0; f < F; ++f) off += odd[g * F + f];
            for (int j = 0; j < Jw; ++j) xg[j] = delta + std::sqrt(mean) * effects[std::min(j, J - 1)];
            int n = 0;
            for (int k = 0; k < K; ++k) {
                if (wk[k] < 1e-12) continue;
                for (int m = 0; m < M; ++m, ++n) { pk[n] = k; pm[n] = m; pv[n] = vg[k]; pt[n] = s2[m] * t2[k]; pw[n] = wk[k] * pi[m]; pb[n] = bf[k]; pairs.z2[n] = bg[k] * bg[k]; }
            }
            for (int i = n; i % law::W; ++i) { pv[i] = pv[0]; pt[i] = pt[0]; pw[i] = pb[i] = 0.0; pairs.z2[i] = pairs.z2[0]; }
            pairs.set(n, q, pv.data(), pt.data(), pw.data(), pl.data());
            const auto beyond = [&](const double* z) { double t = 0.0; for (int i = 0; i < n; ++i) { const int k = pk[i]; t += pairs.po[i] * law::excess2(pl[i] * z[k], pl[i] * vg[k], delta) / vg[k]; } return t; };  // evidence with a threshold
            const auto larger = [&](const double* z) {  // probability of a larger effect if all donors are like the others
                double p = 0.0;
                for (int k = 0; k < K; ++k) {
                    if (wk[k] < 1e-12) continue;
                    const double az = std::fabs(z[k]), lo = (az - delta) * isv[k], up = (az + delta) * isv[k];
                    p += wk[k] * (delta > 0.0 ? law::Tail::signed_half(lo, tab.at(std::fabs(lo))) + law::Tail::signed_half(up, tab.at(up)) : tab.at(up));
                }
                return p;
            };
            const auto null = [&](double p, double centre) {  // that, or one is far off unseen; centre: mean of the effect over the donor variances
                if (off <= 0.0) return p;
                const double far = std::max(std::fabs(centre) - delta, 0.0);
                double o = 0.0;
                for (int f = 0; f < F; ++f) o += odd[g * F + f] * tab.at(far / std::sqrt(mean * (1.0 + grow[g * F + f])));
                return off < 1.0 ? (1.0 - off) * p + o : o / off;
            };
            {   // at the observed effect, which depends a little on the donor variance
                double t, u, z = 0.0, sh = 0.0, neg = 0.0, nul = 0.0, eff = 0.0, va = 0.0, lt = 0.0, don = 0.0;
                pairs.at(&t, &u);
                if (delta > 0.0) u = beyond(bg);
                for (int k = 0; k < K; ++k) { const double a = wk[k]; z += a * bg[k]; eff += a * bf[k]; va += a * vg[k]; lt += a * x2[g * K + k]; don += a * std::min(t2[k] * c0 / vg[k], 1.0); }
                if (q == 1) pairs.sign(pb.data(), pv.data(), pl.data(), tab, &sh, &neg);
                for (int i = 0; i < n; ++i) if (s2[pm[i]] == 0.0) nul += pairs.po[i];
                const double po = null(larger(bg), z);
                double eo = u / t;
                if (ref_tail && ref_tail != tail) {
                                        const double zr = tab.inv_at(po), zq = rtab.inv_at(po);
                    if (zr > 1e-12) { const double sc = std::min(zq / zr, 1.0); eo *= sc * sc; }
                }
                e_obs[to] = eo; p_obs[to] = po;
                double* o = summary + to * 7;
                o[0] = eff; o[1] = va; o[2] = lt; o[3] = sh / t; o[4] = neg / t; o[5] = nul / t; o[6] = don;
            }
            if (delta <= 0.0) {
                pairs.along(J, even, xg.data(), tot.data(), s.data());
                std::fill(pn.begin(), pn.end(), 0.0);
                for (int k = 0; k < K; ++k) if (wk[k] >= 1e-12) law::tails(Jw, xg.data(), isv[k], wk[k], tab, pn.data());
            }
            int lo = 0, lor = 0;
            const bool cal_t = (ref_tail && ref_tail != tail);
            const double* rt = ref_tail ? ref_tail : tail;
            for (int j = 0; j < J; ++j) {
                if (delta > 0.0) {
                    double u;
                    std::fill(same.begin(), same.end(), xg[j]);
                    std::fill(pairs.z2.begin(), pairs.z2.end(), xg[j] * xg[j]);
                    pairs.at(&tot[j], &u);
                    s[j] = beyond(same.data());
                }
                const double p = null(delta > 0.0 ? larger(same.data()) : pn[j], xg[j]);
                if (p <= rtab.t_end && rtab.slope > 0.0) {
                    ze[j] = rtab.inv_at(p);
                } else {
                    int step = 4;
                    while (lo + step < nz - 1 && rt[lo + step] >= p) { lo += step; step *= 2; }
                    int hi = std::min(lo + step, nz - 1);
                    while (hi - lo > 1) { const int mi = (lo + hi) / 2; if (rt[mi] >= p) lo = mi; else hi = mi; }
                    const double den = rt[lo] - rt[hi];
                    ze[j] = (lo + (den > 0.0 ? std::min(std::max((rt[lo] - p) / den, 0.0), 1.0) : 0.0)) / tab.inv;
                }
                if (j && ze[j] < ze[j - 1]) ze[j] = ze[j - 1];
                double ev = std::max(s[j] / tot[j], 0.0);
                if (cal_t) {
                    double zr;
                    if (p <= tab.t_end && tab.slope > 0.0) {
                        zr = tab.inv_at(p);
                    } else {
                        int sr = 4;
                        while (lor + sr < nz - 1 && tail[lor + sr] >= p) { lor += sr; sr *= 2; }
                        int hr = std::min(lor + sr, nz - 1);
                        while (hr - lor > 1) { const int mi = (lor + hr) / 2; if (tail[mi] >= p) lor = mi; else hr = mi; }
                        const double dr = tail[lor] - tail[hr];
                        zr = (lor + (dr > 0.0 ? std::min(std::max((tail[lor] - p) / dr, 0.0), 1.0) : 0.0)) / tab.inv;
                    }
                    if (zr > 1e-12) { const double sc = std::min(ze[j] / zr, 1.0); ev *= sc * sc; }
                }
                re[j] = j ? std::max(ev, re[j - 1]) : ev;  // evidence rises with the effect
                E[to * J + j] = (float)re[j];
                lP[to * J + j] = (float)law::vlog(std::max(p, 1e-300));
            }
            const double re_base = re[0];
            for (double& r : re) r = std::sqrt(std::max(r - re_base, 0.0));
            int j = 0;
            for (int i = 0; i < Z; ++i) {
                while (j < J - 2 && ze[j + 1] < zg[i]) ++j;
                const double d = ze[j + 1] - ze[j], f = d > 1e-9 ? std::max((zg[i] - ze[j]) / d, 0.0) : 0.0;
                rE[to * Z + i] = (float)(re[j] + f * (re[j + 1] - re[j]));
            }
        }
    }
#else
    law_mt::run_workers((int64_t)(G), 16, [&](int, int, auto&& _mt_next) {

        const law::ThreadNoSubnormals guard;
        const int Jw = (J + law::W - 1) / law::W * law::W; const size_t most = (size_t)K * M + law::W;
        std::vector<double> wk(K), t2(K), isv(K), same(K), xg(Jw), re(J), ze(J), tot(J), s(J), pn(Jw), pl(most), pv(most), pt(most), pw(most), pb(most);
        std::vector<int> pk(most, 0), pm(most, 0);
        law::Pairs pairs((size_t)K * M, J);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t g = (int64_t)_mt_lo; g < (int64_t)_mt_hi; ++g) {

            const double *Ag = A + g * K, *vg = v + g * K, *rh = rho + g * K, *bg = bt + g * K, *bf = b + g * K;
            const int64_t to = order[g];
            double mx = -std::numeric_limits<double>::infinity(), tr = 0.0, mean = 0.0, off = 0.0;
            for (int k = 0; k < K; ++k) mx = std::max(mx, Ag[k]);
            for (int k = 0; k < K; ++k) { wk[k] = law::vexp(Ag[k] - mx) * rh[k]; tr += wk[k]; isv[k] = 1.0 / std::sqrt(vg[k]); t2[k] = law::vexp(x2[g * K + k]); }
            for (int k = 0; k < K; ++k) { wk[k] /= tr; mean += wk[k] * vg[k]; }
            for (int f = 0; f < F; ++f) off += odd[g * F + f];
            for (int j = 0; j < Jw; ++j) xg[j] = delta + std::sqrt(mean) * effects[std::min(j, J - 1)];
            int n = 0;
            for (int k = 0; k < K; ++k) {
                if (wk[k] < 1e-12) continue;
                for (int m = 0; m < M; ++m, ++n) { pk[n] = k; pm[n] = m; pv[n] = vg[k]; pt[n] = s2[m] * t2[k]; pw[n] = wk[k] * pi[m]; pb[n] = bf[k]; pairs.z2[n] = bg[k] * bg[k]; }
            }
            for (int i = n; i % law::W; ++i) { pv[i] = pv[0]; pt[i] = pt[0]; pw[i] = pb[i] = 0.0; pairs.z2[i] = pairs.z2[0]; }
            pairs.set(n, q, pv.data(), pt.data(), pw.data(), pl.data());
            const auto beyond = [&](const double* z) { double t = 0.0; for (int i = 0; i < n; ++i) { const int k = pk[i]; t += pairs.po[i] * law::excess2(pl[i] * z[k], pl[i] * vg[k], delta) / vg[k]; } return t; };  // evidence with a threshold
            const auto larger = [&](const double* z) {  // probability of a larger effect if all donors are like the others
                double p = 0.0;
                for (int k = 0; k < K; ++k) {
                    if (wk[k] < 1e-12) continue;
                    const double az = std::fabs(z[k]), lo = (az - delta) * isv[k], up = (az + delta) * isv[k];
                    p += wk[k] * (delta > 0.0 ? law::Tail::signed_half(lo, tab.at(std::fabs(lo))) + law::Tail::signed_half(up, tab.at(up)) : tab.at(up));
                }
                return p;
            };
            const auto null = [&](double p, double centre) {  // that, or one is far off unseen; centre: mean of the effect over the donor variances
                if (off <= 0.0) return p;
                const double far = std::max(std::fabs(centre) - delta, 0.0);
                double o = 0.0;
                for (int f = 0; f < F; ++f) o += odd[g * F + f] * tab.at(far / std::sqrt(mean * (1.0 + grow[g * F + f])));
                return off < 1.0 ? (1.0 - off) * p + o : o / off;
            };
            {   // at the observed effect, which depends a little on the donor variance
                double t, u, z = 0.0, sh = 0.0, neg = 0.0, nul = 0.0, eff = 0.0, va = 0.0, lt = 0.0, don = 0.0;
                pairs.at(&t, &u);
                if (delta > 0.0) u = beyond(bg);
                for (int k = 0; k < K; ++k) { const double a = wk[k]; z += a * bg[k]; eff += a * bf[k]; va += a * vg[k]; lt += a * x2[g * K + k]; don += a * std::min(t2[k] * c0 / vg[k], 1.0); }
                if (q == 1) pairs.sign(pb.data(), pv.data(), pl.data(), tab, &sh, &neg);
                for (int i = 0; i < n; ++i) if (s2[pm[i]] == 0.0) nul += pairs.po[i];
                const double po = null(larger(bg), z);
                double eo = u / t;
                if (ref_tail && ref_tail != tail) {
                    const double zr = tab.inv_at(po), zq = rtab.inv_at(po);
                    if (zr > 1e-12) { const double sc = std::min(zq / zr, 1.0); eo *= sc * sc; }
                }
                e_obs[to] = eo; p_obs[to] = po;
                double* o = summary + to * 7;
                o[0] = eff; o[1] = va; o[2] = lt; o[3] = sh / t; o[4] = neg / t; o[5] = nul / t; o[6] = don;
            }
            if (delta <= 0.0) {
                pairs.along(J, even, xg.data(), tot.data(), s.data());
                std::fill(pn.begin(), pn.end(), 0.0);
                for (int k = 0; k < K; ++k) if (wk[k] >= 1e-12) law::tails(Jw, xg.data(), isv[k], wk[k], tab, pn.data());
            }
            int lo = 0, lor = 0;
            const bool cal_t = (ref_tail && ref_tail != tail);
            const double* rt = ref_tail ? ref_tail : tail;
            for (int j = 0; j < J; ++j) {
                if (delta > 0.0) {
                    double u;
                    std::fill(same.begin(), same.end(), xg[j]);
                    std::fill(pairs.z2.begin(), pairs.z2.end(), xg[j] * xg[j]);
                    pairs.at(&tot[j], &u);
                    s[j] = beyond(same.data());
                }
                const double p = null(delta > 0.0 ? larger(same.data()) : pn[j], xg[j]);
                if (p <= rtab.t_end && rtab.slope > 0.0) {
                    ze[j] = rtab.inv_at(p);
                } else {
                    int step = 4;
                    while (lo + step < nz - 1 && rt[lo + step] >= p) { lo += step; step *= 2; }
                    int hi = std::min(lo + step, nz - 1);
                    while (hi - lo > 1) { const int mi = (lo + hi) / 2; if (rt[mi] >= p) lo = mi; else hi = mi; }
                    const double den = rt[lo] - rt[hi];
                    ze[j] = (lo + (den > 0.0 ? std::min(std::max((rt[lo] - p) / den, 0.0), 1.0) : 0.0)) / tab.inv;
                }
                if (j && ze[j] < ze[j - 1]) ze[j] = ze[j - 1];
                double ev = std::max(s[j] / tot[j], 0.0);
                if (cal_t) {
                    double zr;
                    if (p <= tab.t_end && tab.slope > 0.0) {
                        zr = tab.inv_at(p);
                    } else {
                        int sr = 4;
                        while (lor + sr < nz - 1 && tail[lor + sr] >= p) { lor += sr; sr *= 2; }
                        int hr = std::min(lor + sr, nz - 1);
                        while (hr - lor > 1) { const int mi = (lor + hr) / 2; if (tail[mi] >= p) lor = mi; else hr = mi; }
                        const double dr = tail[lor] - tail[hr];
                        zr = (lor + (dr > 0.0 ? std::min(std::max((tail[lor] - p) / dr, 0.0), 1.0) : 0.0)) / tab.inv;
                    }
                    if (zr > 1e-12) { const double sc = std::min(ze[j] / zr, 1.0); ev *= sc * sc; }
                }
                re[j] = j ? std::max(ev, re[j - 1]) : ev;  // evidence rises with the effect
                E[to * J + j] = (float)re[j];
                lP[to * J + j] = (float)law::vlog(std::max(p, 1e-300));
            }
            const double re_base = re[0];
            for (double& r : re) r = std::sqrt(std::max(r - re_base, 0.0));
            int j = 0;
            for (int i = 0; i < Z; ++i) {
                while (j < J - 2 && ze[j + 1] < zg[i]) ++j;
                const double d = ze[j + 1] - ze[j], f = d > 1e-9 ? std::max((zg[i] - ze[j]) / d, 0.0) : 0.0;
                rE[to * Z + i] = (float)(re[j] + f * (re[j + 1] - re[j]));
            }
        
            }
        });

        });
#endif
}

namespace law {
// Adds w P(evidence >= T) to s, at nt values T (a multiple of W), from log probabilities l at J values e. In between, the log of P is linear in the evidence, as it is in the far tail. r: room for nt
// values.
LAW_SIMD static void survival(int J, const double* e, const double* l, int64_t nt, const double* T, double w, double* r, double* s) {
    int64_t t = 0;
    for (; t < nt && T[t] <= e[0]; ++t) r[t] = 0.0;
    for (int j = 1; j < J && t < nt; ++j) {
        if (e[j] < T[t] && j < J - 1) continue;
        int64_t z = t;
        if (j == J - 1) z = nt; else while (z < nt && T[z] <= e[j]) ++z;
        const double de = e[j] - e[j - 1], slope = de > 1e-12 ? (l[j] - l[j - 1]) / de : -1e12, at = l[j - 1], from = e[j - 1];
#if defined(_OPENMP) && (_OPENMP >= 201307)
        #pragma omp simd
#endif
        for (int64_t i = t; i < z; ++i) r[i] = at + slope * (T[i] - from);
        t = z;
    }
    for (int64_t i = 0; i < nt; i += W) { const V x = get(r + i); put(s + i, get(s + i) + w * pick(less(all(-690.0), x), vexp(lesser(x, all(0.0))), all(0.0))); }
}

// Each observation asks for one inverse, not every point on the radial grid.
// SIMD lanes are directions. All lanes accumulate nodes in the original order,
// even when the radii under consideration are now different.
LAW_INLINE V radial(int n, const double* scale, const float* const* root, const double* pos, V last, V radius) {
    V s = all(0.0);
    for (int i = 0; i < n; ++i) {
        const V z = between(pos, get(scale + (size_t)i * W) * radius, last);
        const V v = between(root[i], z, last);
        s += v * v;
    }
    return s;
}

LAW_SIMD static void inverse(int n, const double* scale, const float* const* root, const double* pos, int np, int R,
                             const double* rad, const double* ls, double target, double* log_tail, double* reach) {
    const V last = all(np - 1.000001);
    double left[W], right[W], radius[W], mid[W];
    int lo[W] = {}, hi[W];
    put(left, radial(n, scale, root, pos, last, all(rad[0])));
    put(right, radial(n, scale, root, pos, last, all(rad[R - 1])));
    for (int i = 0; i < W; ++i) {
        hi[i] = R - 1;
        if (target <= left[i]) { log_tail[i] = 0.0; reach[i] = rad[0]; hi[i] = 0; }
        else if (target >= right[i]) { log_tail[i] = ls[R - 1]; reach[i] = rad[R - 1]; hi[i] = 0; }
    }
    for (;;) {
        bool more = false;
        for (int i = 0; i < W; ++i) {
            more = more || (hi[i] - lo[i] > 1);
            radius[i] = rad[(lo[i] + hi[i]) >> 1];
        }
        if (!more) break;
        put(mid, radial(n, scale, root, pos, last, get(radius)));
        for (int i = 0; i < W; ++i) if (hi[i] - lo[i] > 1) {
            const int j = (lo[i] + hi[i]) >> 1;
            if (mid[i] < target) { lo[i] = j; left[i] = mid[i]; }
            else { hi[i] = j; right[i] = mid[i]; }
        }
    }
    for (int i = 0; i < W; ++i) if (hi[i]) {
        const double ds = right[i] - left[i];
        const double frac = ds > 1e-300 ? (target - left[i]) / ds : 0.0;
        log_tail[i] = ls[lo[i]] + frac * (ls[hi[i]] - ls[lo[i]]);
        reach[i] = rad[lo[i]] + frac * (rad[hi[i]] - rad[lo[i]]);
    }
}

// Standard normal numbers of W streams (Box and Muller 1958), m of each: number c of the stream whose counter starts at `key` comes from its uniform numbers 2 c and 2 c + 1.
LAW_SIMD static void normals(const uint64_t* key, int m, double* out) {
    for (int c = 0; c < m; ++c) {
        double a[W], b[W];
        for (int l = 0; l < W; ++l) a[l] = unit64(key[l] + 2 * (uint64_t)c);
        for (int l = 0; l < W; ++l) b[l] = unit64(key[l] + 2 * (uint64_t)c + 1);
        // cos(2 pi b) = sin(2 pi (|b - 1/2| - 1/4)), whose series to the 21st power leaves nothing on a quarter of the circle
        const V x = (vabs(get(b) - all(0.5)) - all(0.25)) * all(6.28318530717958647693), q = x * x;
        V p = q * all(1.9572941063391261e-20) - all(8.2206352466243297e-18);
        p = p * q + all(2.8114572543455208e-15); p = p * q - all(7.6471637318198165e-13); p = p * q + all(1.6059043836821615e-10); p = p * q - all(2.5052108385441719e-8);
        p = p * q + all(2.7557319223985891e-6); p = p * q - all(1.9841269841269841e-4); p = p * q + all(8.3333333333333333e-3); p = p * q - all(1.6666666666666667e-1);
        put(out + (size_t)c * W, vsqrt(all(-2.0) * vlog(get(a))) * (x + x * q * p));
    }
}

// Of W directions u (n q x W): the size of every state's score at radius one, in places of the tables (a, n x W), and the density they have in the mixture that law_sum_indexed_c draws from.
// tilt: theta w of every state where the last axis has given way to tilted noise, or null.
LAW_SIMD static void facing(int n, int M, const int* rank, const double* Q, const double* alike, const double* far, const double* thin, double everywhere, double inv, const double* u,
                            const double* tilt, double* a, double* density) {
    V d = all(everywhere), less = all(1.0);
    for (int k = 0; k <= n; ++k) {
        V p2 = all(0.0);
        if (tilt && k == n) {
            d += all(thin[k]) * vexp(lesser(vlog(larger(less, all(1e-300))) * all(-0.5 * M), all(700.0)));
            break;
        }
        for (int e = 0; e < rank[k]; ++e) {
            const double* v = u + (size_t)(e * n) * W;
            V pr = all(0.0);
            if (k < n && !Q) pr = get(v + (size_t)k * W);
            else {
                const double* ax = k < n ? Q + (size_t)k * n : alike + (size_t)e * n;
                for (int i = 0; i < (k < n ? k + 1 : n); ++i) pr += get(v + (size_t)i * W) * all(ax[i]);
            }
            p2 += pr * pr;
        }
        if (k < n) put(a + (size_t)k * W, vsqrt(p2) * all(inv));
        if (tilt) less -= p2 * all(tilt[k]);
        if (thin[k] > 0.0) d += all(thin[k]) * vexp(lesser(vlog(all(1.0) - p2 * all(1.0 - 1.0 / (far[k] * far[k]))) * all(-0.5 * M), all(700.0)));
    }
    put(density, d);
}

// Normal noise under which the evidence of a gene's n states comes to `target` on average (see evidence._tilted, which explains it): for every tested coefficient e, which the first with[e] states
// have, the scores of the states are z = Q x (Q: n x n lower triangle, or null for the identity), and x gets precision I - theta Q' w Q, whose Cholesky factor is row by row in L.
struct Tilted {
    std::vector<double> L, S, Y, v, w, x, y;
    double theta = 0.0, mass = 0.0;

    void room(int n, int q, bool full) { const size_t m = full ? (size_t)n * n : (size_t)n; L.resize(m * q); S.resize(m * q); Y.resize(full ? m : 0); for (auto* a : {&v, &w, &x, &y}) a->resize(n); }

    // Factors for theta, variance v of every state's score, and the mean sum: infinite beyond the last theta.
    LAW_SIMD double at(double th, int n, int q, const double* Q, const int* with) {
        std::fill_n(v.data(), n, 0.0);
        for (int e = 0; e < q; ++e) {
            if (!Q) {
                for (int i = 0; i < n; ++i) {
                    const double p = 1.0 - th * S[(size_t)e * n + i];
                    if (!(p > 0.0)) return std::numeric_limits<double>::infinity();
                    L[(size_t)e * n + i] = std::sqrt(p);
                    if (i < with[e]) v[i] += 1.0 / p;
                }
                continue;
            }
            const double* s = &S[(size_t)e * n * n];
            double *l = &L[(size_t)e * n * n], *t = Y.data();  // the factor by rows; t: by columns while it is made, then L^-1 Q'
            for (int i = 0; i < n; ++i) {
                double* r = l + (size_t)i * n;
                for (int j = 0; j < i; ++j) r[j] = -th * s[(size_t)i * n + j];
                double p = 1.0 - th * s[(size_t)i * n + i];
                for (int j = 0; j < i; ++j) {
                    const double* down = t + (size_t)j * n;
                    const double f = r[j] / down[j];
                    r[j] = f;
                    for (int k = j + 1; k < i; ++k) r[k] -= f * down[k];
                    p -= f * f;
                }
                if (!(p > 0.0)) return std::numeric_limits<double>::infinity();
                r[i] = std::sqrt(p);
                for (int j = i + 1; j < n; ++j) r[j] = 0.0;
                for (int j = 0; j <= i; ++j) t[(size_t)j * n + i] = r[j];
            }
            for (int i = 0; i < n; ++i) {
                double* o = t + (size_t)i * n;
                const double* r = l + (size_t)i * n;
                for (int j = 0; j < n; ++j) o[j] = j >= i ? Q[(size_t)j * n + i] : 0.0;
                for (int k = 0; k < i; ++k) { const double f = r[k]; const double* p = t + (size_t)k * n; for (int j = 0; j < n; ++j) o[j] -= f * p[j]; }
                const double f = 1.0 / r[i];
                for (int j = 0; j < n; ++j) o[j] *= f;
                for (int j = 0; j < with[e]; ++j) v[j] += o[j] * o[j];
            }
        }
        double f = 0.0;
        for (int i = 0; i < n; ++i) f += w[i] * v[i];
        return 0.5 * f;
    }

    LAW_SIMD void find(int n, int q, const double* Q, const int* with, const float* const* root, const double* pos, int np, int Z, double inv, double target, int turns, int steps) {
        room(n, q, Q != nullptr);
        std::fill_n(w.data(), n, 1.0);
        for (int turn = 0; ; ++turn) {
            double f0 = 0.0;
            for (int e = 0; e < q; ++e) {
                if (!Q) { for (int i = 0; i < n; ++i) { S[(size_t)e * n + i] = i < with[e] ? w[i] : 0.0; f0 += S[(size_t)e * n + i]; } continue; }
                double* s = &S[(size_t)e * n * n];
                std::fill_n(s, (size_t)n * n, 0.0);
                for (int k = 0; k < with[e]; ++k) {
                    const double* r = Q + (size_t)k * n;
                    for (int i = 0; i <= k; ++i) { const double f = w[k] * r[i]; double* o = s + (size_t)i * n; for (int j = 0; j <= k; ++j) o[j] += f * r[j]; f0 += f * r[i]; }
                }
            }
            f0 *= 0.5;
            const auto times = [&]() {
                if (!Q) { for (int i = 0; i < n; ++i) y[i] = S[i] * x[i]; return; }
                std::fill_n(y.data(), n, 0.0);
                for (int i = 0; i < n; ++i) { const double f = x[i]; const double* s = &S[(size_t)i * n]; for (int j = 0; j < n; ++j) y[j] += f * s[j]; }
            };
            int widest = 0;
            for (int i = 1; i < n; ++i) if (S[Q ? (size_t)i * n + i : i] > S[Q ? (size_t)widest * n + widest : widest]) widest = i;
            for (int j = 0; j < n; ++j) x[j] = (Q ? S[(size_t)widest * n + j] : j == widest ? S[j] : 0.0) + S[Q ? (size_t)j * n + j : j];
            for (int i = 0; i < 32; ++i) {  // the largest eigenvalue (the first coefficient has all states), from below
                times();
                double s = 0.0;
                for (int j = 0; j < n; ++j) s += y[j] * y[j];
                s = 1.0 / std::max(std::sqrt(s), 1e-300);
                for (int j = 0; j < n; ++j) x[j] = y[j] * s;
            }
            times();
            double top = 0.0;
            for (int j = 0; j < n; ++j) top += x[j] * y[j];
            top = std::max(top, 1e-300);
            theta = 0.0;
            if (f0 < target) {
                double low = 0.0, high = 1.0 / top, last = 0.0, was = f0, near = target - f0, th = std::max(1.0 - 0.5 * top / std::max(target - f0 + 0.5 * top, 1e-300), 0.0) / top * (1.0 - 1e-9);
                for (int i = 0; i < steps; ++i) {  // one over the sum is close to a line in theta
                    const double f = at(th, n, q, Q, with);
                    double step;
                    if (std::fabs(f - target) < near) { theta = th; near = std::fabs(f - target); }
                    if (f <= target) {
                        low = th;
                        const double slope = th > last && f > was ? (1.0 / was - 1.0 / f) / (th - last) : 0.0;
                        last = th; was = f;
                        step = slope > 0.0 ? th + (1.0 / f - 1.0 / target) / slope : high;
                    } else {
                        high = th;
                        step = std::isfinite(f) ? low + (th - low) * (1.0 / was - 1.0 / target) / std::max(1.0 / was - 1.0 / f, 1e-300) : high;
                    }
                    th = low < step && step < high ? step : 0.5 * (low + high);
                }
            }
            at(theta, n, q, Q, with);
            if (turn == turns - 1) break;
            for (int i = 0; i < n; ++i) {
                const double z = std::min(std::sqrt(v[i]) * inv, np - 1.000001);
                const int k = (int)z;
                const double p = pos[k] + (z - k) * (pos[k + 1] - pos[k]);
                const int j = std::min((int)p, Z - 2);
                const double r = root[i][j] + (p - j) * ((double)root[i][j + 1] - root[i][j]);
                w[i] = 0.5 * w[i] + r * r / std::max(v[i], 1e-300);
            }
        }
        mass = -theta * target;
        for (int e = 0; e < q; ++e) for (int i = 0; i < n; ++i) mass -= std::log(Q ? L[(size_t)e * n * n + (size_t)i * n + i] : L[(size_t)e * n + i]);
        for (int i = 0; i < n; ++i) w[i] *= theta;
    }

    // Standard noise x of coefficient e (n) becomes tilted noise: the solution of L' y = x takes its place.
    LAW_SIMD void bend(int n, int e, bool full, double* z) const {
        if (!full) { for (int i = 0; i < n; ++i) z[i] /= L[(size_t)e * n + i]; return; }
        const double* l = &L[(size_t)e * n * n];
        for (int i = n - 1; i >= 0; --i) { const double* r = l + (size_t)i * n; const double f = z[i] / r[i]; z[i] = f; for (int k = 0; k < i; ++k) z[k] -= f * r[k]; }
    }
};
}  // namespace law

// Mean over genes of P(evidence >= T), T rising. E, lP: evidence and log null probability along each gene's grid of effects; E rises, lP falls.
extern "C" ISOCLINE_API void law_pool_c(int64_t G, int J, int64_t nt, const float* E, const float* lP, const double* T, double* out) {
    const int64_t n = (nt + law::W - 1) / law::W * law::W;
    std::vector<double> S((size_t)law::BLOCKS * n, 0.0), grid(T, T + nt);
    grid.resize((size_t)n, T[nt - 1]);
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<double> r((size_t)n), e(J), l(J);
        #pragma omp for schedule(static)
        for (int bl = 0; bl < law::BLOCKS; ++bl)
            for (int64_t g = G * bl / law::BLOCKS; g < G * (bl + 1) / law::BLOCKS; ++g) {
                std::copy_n(E + g * J, J, e.begin()); std::copy_n(lP + g * J, J, l.begin());
                law::survival(J, e.data(), l.data(), n, grid.data(), 1.0, r.data(), &S[(size_t)bl * n]);
            }
    }
#else
    law_mt::run_workers_static((int64_t)law::BLOCKS, [&](int, int, auto&& _mt_next) {
        const law::ThreadNoSubnormals guard;
        std::vector<double> r((size_t)n), e(J), l(J);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int bl = (int)_mt_lo; bl < (int)_mt_hi; ++bl)
                for (int64_t g = G * bl / law::BLOCKS; g < G * (bl + 1) / law::BLOCKS; ++g) {
                    std::copy_n(E + g * J, J, e.begin()); std::copy_n(lP + g * J, J, l.begin());
                    law::survival(J, e.data(), l.data(), n, grid.data(), 1.0, r.data(), &S[(size_t)bl * n]);
                }
        });
    });
#endif
    for (int64_t t = 0; t < nt; ++t) {
        double s = 0.0;
        for (int bl = 0; bl < law::BLOCKS; ++bl) s += S[(size_t)bl * n + t];
        out[t] = s / (double)G;
    }
}

// Number of threads a kernel uses.

extern "C" ISOCLINE_API int law_has_openmp_c() {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

extern "C" ISOCLINE_API int pql_workers_c() {
    iso_rt::sync_openmp_default();
    return iso_rt::active_workers();
}

extern "C" ISOCLINE_API void law_share_threads_c(int n) { iso_rt::t_thread_share = n > 0 ? std::min(n, 256) : 0; }

extern "C" ISOCLINE_API int law_set_threads_c(int n) {
    const int prev = iso_rt::g_thread_override.exchange(n > 0 ? std::min(n, 256) : 0, std::memory_order_relaxed);
#ifdef _OPENMP
    if (n > 0) {
        omp_set_num_threads(std::min(n, 256));
    } else {
        const int env_n = iso_rt::env_omp_threads();
        const int quota = iso_rt::detect_cpu_quota();
        omp_set_num_threads(env_n >= 1 ? std::min(env_n, quota) : quota);
    }
#endif
    return prev;
}

// Read-only typed views over private sparse row windows. The magnitude of
// stride is the value width and its sign selects the column-index width.
// Never reinterpret native integers as floats when widening an input.
namespace {
struct RowPage {
    const int64_t *p;
    const void *cols;
    const void *counts;
    int64_t stride;

    template <class I, class X, class F> inline void consume(int64_t i, const F &cb) const {
        const I *g = static_cast<const I *>(cols);
        const X *x = static_cast<const X *>(counts);
        for (auto z = p[i]; z < p[i + 1]; ++z)
            cb(int64_t(g[z]), x[z]);
    }
    template <class F> inline void visit(int64_t i, const F &cb) const {
        switch (stride) {
        case 1:
            consume<uint16_t, uint8_t>(i, cb);
            break;
        case 2:
            consume<uint16_t, uint16_t>(i, cb);
            break;
        case 4:
            consume<uint16_t, float>(i, cb);
            break;
        case 8:
            consume<uint16_t, double>(i, cb);
            break;
        case -1:
            consume<int32_t, uint8_t>(i, cb);
            break;
        case -2:
            consume<int32_t, uint16_t>(i, cb);
            break;
        case -4:
            consume<int32_t, float>(i, cb);
            break;
        case -8:
            consume<int32_t, double>(i, cb);
            break;
        }
    }
};
} // namespace

extern "C" ISOCLINE_API void iso_window_project(int64_t n, int64_t width, const RowPage *page,
                                                const int64_t *selected, const double *m,
                                                double *out) {
#pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t i = 0; i < n; ++i) {
        const int64_t r = selected ? selected[i] : i;
        double *z = out + i * width;
        std::fill(z, z + width, 0.0);
        page->visit(r, [&](int64_t g, double x) {
            const auto *v = m + g * width;
            for (int64_t b = 0; b < width; ++b)
                z[b] += x * v[b];
        });
    }
}

// Append ascending strips, preserving the exact order of each row. A strip
// consists of CSR rows from a contiguous interval of source columns.
extern "C" ISOCLINE_API void iso_window_append(int64_t rows, int64_t bytes, const int64_t *ptr,
                                               const int32_t *col, const char *val, int64_t *next,
                                               int32_t *dest_col, char *dest_val) {
    for (int64_t r = 0; r < rows; ++r) {
        const size_t size = static_cast<size_t>(ptr[r + 1] - ptr[r]);
        if (size == 0)
            continue;
        std::memcpy(dest_col + next[r], col + ptr[r], sizeof(int32_t) * size);
        std::memcpy(dest_val + next[r] * bytes, val + ptr[r] * bytes, bytes * size);
        next[r] += size;
    }
}

// Each output channel belongs to one donor and each donor belongs to exactly
// one thread. Flush at the same row boundaries as the sparse reference.
extern "C" ISOCLINE_API void iso_window_moments(int64_t n, int64_t g, int64_t rows, int64_t don,
                                                const RowPage *page, const int32_t *d,
                                                const double *inv, const double *w, const double *wt,
                                                double *mu, double *sq_w, double *sq_wt) {
    std::vector<int64_t> pos(don + 1, 0), a(n);
    for (int64_t r = 0; r < n; ++r)
        if (d[r] >= 0)
            pos[d[r] + 1]++;
    for (int64_t j = 1; j <= don; ++j)
        pos[j] += pos[j - 1];
    auto next = pos;
    for (int64_t r = 0; r < n; ++r)
        if (d[r] >= 0)
            a[next[d[r]]++] = r;
#pragma omp parallel num_threads(iso_rt::active_workers())
    {
        std::vector<double> scratch(3 * g);
#pragma omp for schedule(static)
        for (int64_t j = 0; j < don; ++j) {
            if (!rows) {
                for (int64_t i = pos[j]; i < pos[j + 1]; ++i) {
                    const int64_t r = a[i];
                    page->visit(r, [&](int64_t b, double v) {
                        const double x = v * inv[r], x2 = x * x;
                        mu[j * g + b] += w[r] * x;
                        sq_w[j * g + b] += w[r] * x2;
                        sq_wt[j * g + b] += wt[r] * x2;
                    });
                }
                continue;
            }
            double *m = scratch.data();
            double *s = m + g;
            double *t = s + g;
            int64_t i = pos[j];
            while (i < pos[j + 1]) {
                const int64_t end = (a[i] / rows + 1) * rows;
                std::fill(scratch.begin(), scratch.end(), 0.);
                do {
                    const int64_t r = a[i++];
                    page->visit(r, [&](int64_t b, double v) {
                        const double x = v * inv[r], x2 = x * x;
                        m[b] += w[r] * x;
                        s[b] += w[r] * x2;
                        t[b] += wt[r] * x2;
                    });
                } while (i < pos[j + 1] && a[i] < end);
#if defined(_OPENMP) && (_OPENMP >= 201307)
#pragma omp simd
#endif
                for (int64_t b = 0; b < g; ++b) {
                    mu[j * g + b] += m[b];
                    sq_w[j * g + b] += s[b];
                    sq_wt[j * g + b] += t[b];
                }
            }
        }
    }
}

// Counts below the integral double boundary can be reduced in any order.
// Pass 2 accumulates q and t in 64-bit unsigned integers (zero uint32 overflow on high-count
// housekeeping genes at 1M+ cells) and guards all optional output pointers against NULL.
extern "C" ISOCLINE_API void
iso_reduce_counts(int64_t G, int64_t K, int64_t D, int64_t pass, int64_t span, int64_t start,
                  int64_t low, const RowPage *pages, const int64_t *begin, const int64_t *rows,
                  const double *ell, const double *L, const uint8_t *valid, uint32_t *C, double *Q,
                  double *T, double *amp, int64_t *seen, int64_t *occ, double *rss) {
    auto page = [&](int64_t i) -> const RowPage & { return pages[(start + i) / span - low]; };
    if (!pass) {
// Donor and stratum labels have been stably bucketed on entry.
#pragma omp parallel num_threads(iso_rt::active_workers())
        {
            std::vector<uint64_t> s2(G), nnz(G);
#pragma omp for schedule(dynamic, 1)
            for (int64_t h = 0; h < K * D; h++) {
                uint32_t *c = C + h * G;
                for (int64_t z = begin[h]; z < begin[h + 1]; ++z) {
                    int64_t i = rows[z];
                    page(i).visit((start + i) % span, [&](int64_t g, uint64_t x) {
                        c[g] += static_cast<uint32_t>(x);
                        s2[g] += x * x;
                        nnz[g]++;
                    });
                }
            }
            if (amp || seen) {
#pragma omp critical(isocline_amp)
                {
                    if (amp) {
                        for (int64_t g = 0; g < G; ++g)
                            amp[g] += static_cast<double>(s2[g]);
                    }
                    if (seen) {
                        for (int64_t g = 0; g < G; ++g)
                            seen[g] += static_cast<int64_t>(nnz[g]);
                    }
                }
            }
        }
    } else {
        if (!valid)
            return;
#pragma omp parallel num_threads(iso_rt::active_workers())
        {
            std::vector<uint64_t> q(G), t(G);
#pragma omp for schedule(dynamic, 1)
            for (int64_t k = 0; k < K; ++k) {
                double *r = rss ? (rss + k * G) : nullptr;
                int64_t *n = occ ? (occ + k * G) : nullptr;
                for (int64_t b = k * D; b < (k + 1) * D; ++b) {
                    if (!valid[b] || begin[b] == begin[b + 1])
                        continue;
                    const double inv = 1.0 / L[b];
                    const uint32_t *c = C + b * G;
                    std::fill(q.begin(), q.end(), uint64_t(0));
                    std::fill(t.begin(), t.end(), uint64_t(0));
                    for (auto z = begin[b]; z < begin[b + 1]; ++z) {
                        int64_t i = rows[z];
                        const uint64_t l = static_cast<uint64_t>(ell[i]);
                        page(i).visit((start + i) % span, [&](int64_t g, uint64_t x) {
                            q[g] += x * x;
                            t[g] += l * x;
                            if (n)
                                n[g]++;
                        });
                    }
                    double *qout = Q ? (Q + b * G) : nullptr;
                    double *tout = T ? (T + b * G) : nullptr;
                    for (int64_t g = 0; g < G; ++g) {
                        const double qd = static_cast<double>(q[g]);
                        const double td = static_cast<double>(t[g]);
                        if (qout)
                            qout[g] += qd;
                        if (tout)
                            tout[g] += td;
                        if (r)
                            r[g] += qd - 2.0 * (static_cast<double>(c[g]) * inv) * td;
                    }
                }
            }
        }
    }
}

namespace {
// A frame stores at most one sparse row block of the reference algorithm.
// The entire dependency chain runs down a lane, never across the eight axes.
using Frame = void (*)(const RowPage &, int64_t, int64_t, int64_t, const double *, const double *,
                       double *);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void frame_scalar(const RowPage &a, int64_t first, int64_t n, int64_t width, const double *w,
                  const double *m, double *part) {
    for (int64_t i = 0; i < n; ++i) {
        double z[8] = {};
        a.visit(first + i, [&](int64_t g, double x) {
            for (int b = 0; b < width; ++b)
                z[b] += x * m[g * width + b];
        });
        const double f = w[i] * w[i];
        for (int b = 0; b < width; ++b)
            z[b] *= f;
        a.visit(first + i, [&](int64_t g, double x) {
            for (int b = 0; b < width; ++b)
                part[g * width + b] += x * z[b];
        });
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#if ISOCLINE_PAIRWISE_SIMD_DISPATCH
// Keep multiplies and additions separate, like scipy's compressed sparse product.
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#pragma GCC target("avx2")
template <class I, class X>
static void gram4(const RowPage &a, int64_t first, int64_t n, int64_t width, const double *w,
                  const double *m, double *part) {
    auto ix = static_cast<const I *>(a.cols);
    auto x = static_cast<const X *>(a.counts);
    for (int64_t i = 0; i < n; ++i) {
        auto p = a.p[first + i], q = a.p[first + i + 1];
        __m256d r = _mm256_setzero_pd(), s = r;
        for (auto u = p; u < q; ++u) {
            const auto b = ix[u] * width;
            auto v = _mm256_set1_pd(x[u]);
            r = _mm256_add_pd(r, _mm256_mul_pd(v, _mm256_loadu_pd(m + b)));
            if (width == 8)
                s = _mm256_add_pd(s, _mm256_mul_pd(v, _mm256_loadu_pd(m + b + 4)));
        }
        const auto f = _mm256_set1_pd(w[i] * w[i]);
        r = _mm256_mul_pd(r, f);
        s = _mm256_mul_pd(s, f);
        for (auto u = p; u < q; ++u) {
            auto b = ix[u] * width;
            auto v = _mm256_set1_pd(x[u]);
            auto z = _mm256_loadu_pd(part + b);
            _mm256_storeu_pd(part + b, _mm256_add_pd(z, _mm256_mul_pd(v, r)));
            if (width == 8) {
                z = _mm256_loadu_pd(part + b + 4);
                _mm256_storeu_pd(part + b + 4, _mm256_add_pd(z, _mm256_mul_pd(v, s)));
            }
        }
    }
}
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#pragma GCC target("avx512f")
template <class I, class X>
static void gram8(const RowPage &a, int64_t first, int64_t n, int64_t width, const double *w,
                  const double *m, double *part) {
    auto ix = static_cast<const I *>(a.cols);
    auto x = static_cast<const X *>(a.counts);
    for (int64_t i = 0; i < n; ++i) {
        auto p = a.p[first + i], q = a.p[first + i + 1];
        __m512d r = _mm512_setzero_pd();
        for (auto u = p; u < q; ++u) {
            const auto b = ix[u] * width;
            auto v = _mm512_set1_pd(x[u]);
            r = _mm512_add_pd(r, _mm512_mul_pd(v, _mm512_loadu_pd(m + b)));
        }
        r = _mm512_mul_pd(r, _mm512_set1_pd(w[i] * w[i]));
        for (auto u = p; u < q; ++u) {
            auto b = ix[u] * width;
            auto v = _mm512_set1_pd(x[u]);
            const auto z = _mm512_loadu_pd(part + b);
            _mm512_storeu_pd(part + b, _mm512_add_pd(z, _mm512_mul_pd(v, r)));
        }
    }
}
#pragma GCC pop_options
#endif
Frame pick_gram(int64_t width, int64_t stride) {
    (void)width;
    (void)stride;
#if ISOCLINE_PAIRWISE_SIMD_DISPATCH
    if (width == 4 || width == 8) {
        const bool wide = (width == 8 && __builtin_cpu_supports("avx512f"));
        if (!wide && !__builtin_cpu_supports("avx2"))
            return frame_scalar;
        if (stride == 1)
            return wide ? gram8<uint16_t, uint8_t> : gram4<uint16_t, uint8_t>;
        if (stride == 2)
            return wide ? gram8<uint16_t, uint16_t> : gram4<uint16_t, uint16_t>;
        if (stride == -1)
            return wide ? gram8<int32_t, uint8_t> : gram4<int32_t, uint8_t>;
        if (stride == -2)
            return wide ? gram8<int32_t, uint16_t> : gram4<int32_t, uint16_t>;
    }
#endif
    return frame_scalar;
}
} // namespace
extern "C" ISOCLINE_API void iso_line_gram(int64_t frames, int64_t g, int64_t width,
                                           int64_t init, int64_t reduce, const RowPage *pages,
                                           const int64_t *spans, const double *w, const double *m,
                                           double *part, double *result) {
    const int64_t stride = g * width;
#pragma omp parallel num_threads(iso_rt::active_workers())
    {
#pragma omp for schedule(static)
        for (int64_t f = 0; f < frames; ++f) {
            const int64_t w_off = spans[4 * f];
            const int64_t p_row = spans[4 * f + 1];
            const int64_t nrows = spans[4 * f + 2];
            const int64_t pidx = spans[4 * f + 3];
            auto *a = part + f * stride;
            if (init)
                std::fill(a, a + stride, 0.0);
            if (nrows <= 0)
                continue;
            const auto &page = pages[pidx];
            auto run = pick_gram(width, page.stride);
            run(page, p_row, nrows, width, w + w_off, m, a);
        }
        if (reduce) {
#pragma omp for schedule(static)
            for (int64_t j = 0; j < stride; ++j) {
                auto z = result[j];
                for (int64_t f = 0; f < frames; ++f)
                    z += part[f * stride + j];
                result[j] = z;
            }
        }
    }
}

// Values of every row of a CSR matrix (n rows), in single (bytes = 4) or double precision: their sums, and over all of them: whether all are finite, the smallest, the largest, how many are
// zero, how many are no whole numbers (more than 1e-4 from one).
extern "C" ISOCLINE_API void csr_scan_c(int64_t n, const int64_t* ptr, const void* values, int bytes, double* total, double* what) {
    const int64_t blocks = (n + 4095) / 4096;
    std::vector<double> part((size_t)blocks * 5);
    const auto scan = [&](auto* v) {
        typedef typename std::remove_const<typename std::remove_pointer<decltype(v)>::type>::type T;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
        for (int64_t b = 0; b < blocks; ++b) {
            T lo = std::numeric_limits<T>::infinity(), hi = -lo;
            int64_t bad = 0, zero = 0, odd = 0;
            for (int64_t r = b * 4096; r < std::min(n, (b + 1) * 4096); ++r) {
                double s = 0.0;
                int32_t x = 0, y = 0, z = 0;
// Clang cannot vectorize strict min/max with the mixed floating sum and
// nonfinite counters. Leave its loop in the stated order, not fast math.
#if defined(_OPENMP) && (_OPENMP >= 201307) && !defined(__clang__)
                #pragma omp simd reduction(+:s, x, y, z) reduction(min:lo) reduction(max:hi)
#endif
                for (int64_t i = ptr[r]; i < ptr[r + 1]; ++i) {
                    const T a = v[i], d = a - std::floor(a + (T)0.5);
                    s += a; x += !(a - a == 0); y += a == 0; z += d > (T)1e-4 || d < (T)-1e-4;
                    lo = a < lo ? a : lo; hi = a > hi ? a : hi;
                }
                total[r] = s; bad += x; zero += y; odd += z;
            }
            double* o = &part[(size_t)b * 5];
            o[0] = (double)bad; o[1] = (double)lo; o[2] = (double)hi; o[3] = (double)zero; o[4] = (double)odd;
        }
#else
        law_mt::run_workers_static(blocks, [&](int, int, auto&& _mt_next) {
            _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
                for (int64_t b = _mt_lo; b < _mt_hi; ++b) {
                    T lo = std::numeric_limits<T>::infinity(), hi = -lo;
                    int64_t bad = 0, zero = 0, odd = 0;
                    for (int64_t r = b * 4096; r < std::min(n, (b + 1) * 4096); ++r) {
                        double s = 0.0;
                        int32_t x = 0, y = 0, z = 0;
                        for (int64_t i = ptr[r]; i < ptr[r + 1]; ++i) {
                            const T a = v[i], d = a - std::floor(a + (T)0.5);
                            s += a; x += !(a - a == 0); y += a == 0; z += d > (T)1e-4 || d < (T)-1e-4;
                            lo = a < lo ? a : lo; hi = a > hi ? a : hi;
                        }
                        total[r] = s; bad += x; zero += y; odd += z;
                    }
                    double* o = &part[(size_t)b * 5];
                    o[0] = (double)bad; o[1] = (double)lo; o[2] = (double)hi; o[3] = (double)zero; o[4] = (double)odd;
                }
            });
        });
#endif
    };
    if (bytes == 4) scan(static_cast<const float*>(values)); else scan(static_cast<const double*>(values));
    what[0] = 0.0; what[1] = std::numeric_limits<double>::infinity(); what[2] = -what[1]; what[3] = what[4] = 0.0;
    for (int64_t b = 0; b < blocks; ++b) {
        const double* o = &part[(size_t)b * 5];
        what[0] += o[0]; what[1] = std::min(what[1], o[1]); what[2] = std::max(what[2], o[2]); what[3] += o[3]; what[4] += o[4];
    }
    what[0] = what[0] == 0.0 ? 1.0 : 0.0;
}

// (D X)' (D X M) for a CSR matrix X (rows x columns), row weights D and eight vectors M side by side; the rows in 16 parts, added up in their order.
namespace law {
template <typename T, typename I> LAW_INLINE void gram8_rows(int64_t r0, int64_t r1, const int64_t* ptr, const I* index, const T* value, const double* weight, const double* M, double* out) {
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t a = ptr[r], z = ptr[r + 1];
        const double w = weight[r] * weight[r];
        if (w == 0.0 || a == z) continue;
        V s0 = all(0.0), s1 = s0, s2 = s0, s3 = s0;
        int64_t i = a;
        for (; i + 4 <= z; i += 4) {
            s0 += (double)value[i] * get(M + (size_t)index[i] * W); s1 += (double)value[i + 1] * get(M + (size_t)index[i + 1] * W);
            s2 += (double)value[i + 2] * get(M + (size_t)index[i + 2] * W); s3 += (double)value[i + 3] * get(M + (size_t)index[i + 3] * W);
        }
        for (; i < z; ++i) s0 += (double)value[i] * get(M + (size_t)index[i] * W);
        const V s = w * ((s0 + s1) + (s2 + s3));
        for (i = a; i < z; ++i) { double* o = out + (size_t)index[i] * W; put(o, get(o) + (double)value[i] * s); }
    }
}
#define LAW_GRAM(name, T, I) LAW_SIMD static void name(int64_t r0, int64_t r1, const int64_t* ptr, const I* index, const T* value, const double* weight, const double* M, double* out) { gram8_rows(r0, r1, ptr, index, value, weight, M, out); }
LAW_GRAM(gram8, float, int32_t) LAW_GRAM(gram8, double, int32_t) LAW_GRAM(gram8, float, int64_t) LAW_GRAM(gram8, double, int64_t)
#undef LAW_GRAM

template <typename T, typename I> static void gram8_all(int64_t rows, int64_t columns, const int64_t* ptr, const I* index, const T* value, const double* weight, const double* M, double* out, double* work) {
    const int parts = (int)std::min<int64_t>(16, std::max<int64_t>(rows, 1));
    const size_t size = (size_t)columns * W;
    Raw<double> own;
    if (!work) { own.make(size * parts); work = own.p.get(); }
    each_part(parts, [&](int64_t b) { double* o = work + (size_t)b * size; std::fill_n(o, size, 0.0); gram8(rows * b / parts, rows * (b + 1) / parts, ptr, index, value, weight, M, o); });
    each_part((columns + 511) / 512, [&](int64_t t) {
        const int64_t a = t * 512 * W, z = std::min(columns, (t + 1) * 512) * W;
        std::fill(out + a, out + z, 0.0);
        for (int b = 0; b < parts; ++b) { const double* w = work + (size_t)b * size; for (int64_t i = a; i < z; ++i) out[i] += w[i]; }
    });
}
}  // namespace law

// f(k) for k < n, on all threads.
namespace law {
template <typename F> static void each_part(int64_t n, F&& f) {
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const ThreadNoSubnormals guard;
        #pragma omp for schedule(dynamic, 1)
        for (int64_t k = 0; k < n; ++k) f(k);
    }
#else
    law_mt::run_workers(n, 1, [&](int, int, auto&& next) { const ThreadNoSubnormals guard; next([&](int64_t lo, int64_t hi) { for (int64_t k = lo; k < hi; ++k) f(k); }); });
#endif
}
}  // namespace law

// Mean of the molecules of every cell along k directions: Z (rows x k) = X V / size - shift, for a CSR matrix X and V (columns x k). Three vectors of directions at a time, summed in registers.
namespace law {
template <typename T, typename I> LAW_INLINE void onto_rows(int64_t r0, int64_t r1, int k, const int64_t* ptr, const I* index, const T* value, const double* over, const double* V3, int64_t columns, const double* shift, double* Z) {
    constexpr int64_t tile = 64;
    for (int64_t a = r0; a < r1; a += tile) for (int j = 0; j < k; j += 3 * W) {
        const double* U = V3 + (size_t)columns * j;
        for (int64_t r = a; r < std::min(r1, a + tile); ++r) {
            V s[3] = {all(0.0), all(0.0), all(0.0)};
            for (int64_t i = ptr[r]; i < ptr[r + 1]; ++i) {
                const double x = (double)value[i], *u = U + (size_t)index[i] * 3 * W;
                s[0] += x * get(u); s[1] += x * get(u + W); s[2] += x * get(u + 2 * W);
            }
            double o[3 * W];
            for (int t = 0; t < 3; ++t) put(o + t * W, s[t]);
            for (int i = j; i < std::min(k, j + 3 * W); ++i) Z[(size_t)r * k + i] = o[i - j] * over[r] - shift[i];
        }
    }
}
#define LAW_ONTO(T, I) LAW_SIMD static void onto(int64_t r0, int64_t r1, int k, const int64_t* ptr, const I* index, const T* value, const double* over, const double* V3, int64_t columns, const double* shift, double* Z) { onto_rows(r0, r1, k, ptr, index, value, over, V3, columns, shift, Z); }
LAW_ONTO(float, int32_t) LAW_ONTO(double, int32_t) LAW_ONTO(float, int64_t) LAW_ONTO(double, int64_t)
#undef LAW_ONTO

template <typename T, typename I> static void onto_all(int64_t rows, int64_t columns, int k, const int64_t* ptr, const I* index, const T* value, const double* over, const double* A, const double* shift, double* Z) {
    const int wide = (k + 3 * W - 1) / (3 * W) * 3 * W;
    Raw<double> V3;
    V3.make((size_t)columns * wide);
    double* U = V3.p.get();
    each_part(wide / (3 * W), [&](int64_t t) {
        double* u = U + (size_t)columns * t * 3 * W;
        for (int64_t g = 0; g < columns; ++g) for (int i = 0; i < 3 * W; ++i) { const int64_t j = t * 3 * W + i; *u++ = j < k ? A[(size_t)g * k + j] : 0.0; }
    });
    each_part((rows + 1023) / 1024, [&](int64_t b) { onto(b * 1024, std::min(rows, (b + 1) * 1024), k, ptr, index, value, over, U, columns, shift, Z); });
}

// Rows of a CSR matrix with their columns in order. False if a row holds a column twice.
template <typename T, typename I> static bool in_order(int64_t rows, int64_t columns, const int64_t* ptr, const I* index, const T* value, I* index_out, T* value_out) {
    std::atomic<bool> twice{false};
    each_part((rows + 16383) / 16384, [&](int64_t b) {
        std::vector<uint64_t> seen((size_t)(columns + 63) / 64, 0);
        std::vector<T> at((size_t)columns);
        for (int64_t r = b * 16384; r < std::min(rows, (b + 1) * 16384); ++r) {
            const int64_t a = ptr[r], z = ptr[r + 1];
            bool rising = true;
            for (int64_t i = a + 1; i < z; ++i) rising = rising && index[i] > index[i - 1];
            if (rising) { std::copy(index + a, index + z, index_out + a); std::copy(value + a, value + z, value_out + a); continue; }
            for (int64_t i = a; i < z; ++i) {
                uint64_t& w = seen[(size_t)index[i] >> 6];
                const uint64_t one = (uint64_t)1 << (index[i] & 63);
                if (w & one) { twice = true; return; }
                w |= one;
                at[(size_t)index[i]] = value[i];
            }
            int64_t o = a;
            for (size_t j = 0; j < seen.size(); ++j) {
                uint64_t w = seen[j];
                seen[j] = 0;
                for (size_t g = j * 64; w; ++g, w >>= 1) {
                    while (!(w & 255)) { w >>= 8; g += 8; }
                    if (w & 1) { index_out[o] = (I)g; value_out[o++] = at[g]; }
                }
            }
        }
    });
    return !twice;
}

// Of eight vectors Q (n x 8) their part in the span of the orthonormal columns of B (n x m, column by column) is taken out and added to `part` (m x 8). Rows in 64 parts, added up in their order.
LAW_SIMD static void share_in(int64_t n, int64_t m, int64_t pitch, const double* B, const double* Q, double* S) {
    int64_t j = 0;
    for (; j + 4 <= m; j += 4) {
        const double *b0 = B + (size_t)j * pitch, *b1 = b0 + pitch, *b2 = b1 + pitch, *b3 = b2 + pitch;
        V s0 = all(0.0), s1 = s0, s2 = s0, s3 = s0;
        for (int64_t i = 0; i < n; ++i) { const V q = get(Q + (size_t)i * W); s0 += b0[i] * q; s1 += b1[i] * q; s2 += b2[i] * q; s3 += b3[i] * q; }
        put(S + (size_t)j * W, s0); put(S + (size_t)(j + 1) * W, s1); put(S + (size_t)(j + 2) * W, s2); put(S + (size_t)(j + 3) * W, s3);
    }
    for (; j < m; ++j) { V s = all(0.0); for (int64_t i = 0; i < n; ++i) s += B[(size_t)j * pitch + i] * get(Q + (size_t)i * W); put(S + (size_t)j * W, s); }
}
LAW_SIMD static void take_out(int64_t n, int64_t m, int64_t pitch, const double* B, const double* S, double* Q) {
    int64_t j = 0;
    for (; j + 4 <= m; j += 4) {
        const double *b0 = B + (size_t)j * pitch, *b1 = b0 + pitch, *b2 = b1 + pitch, *b3 = b2 + pitch;
        const V s0 = get(S + (size_t)j * W), s1 = get(S + (size_t)(j + 1) * W), s2 = get(S + (size_t)(j + 2) * W), s3 = get(S + (size_t)(j + 3) * W);
        for (int64_t i = 0; i < n; ++i) { double* q = Q + (size_t)i * W; put(q, get(q) - (b0[i] * s0 + b1[i] * s1 + b2[i] * s2 + b3[i] * s3)); }
    }
    for (; j < m; ++j) { const V s = get(S + (size_t)j * W); for (int64_t i = 0; i < n; ++i) { double* q = Q + (size_t)i * W; put(q, get(q) - B[(size_t)j * pitch + i] * s); } }
}
}  // namespace law

extern "C" ISOCLINE_API void law_apart_from_c(int64_t n, int64_t m, int64_t pitch, const double* B, double* Q, double* part) {
    using law::W;
    constexpr int parts = 64;
    law::Raw<double> S;
    S.make((size_t)parts * m * W);
    double* s = S.p.get();
    const size_t size = (size_t)m * W;
    law::each_part(parts, [&](int64_t k) { const int64_t a = n * k / parts, z = n * (k + 1) / parts; law::share_in(z - a, m, pitch, B + a, Q + (size_t)a * W, s + (size_t)k * size); });
    for (int k = 1; k < parts; ++k) for (size_t i = 0; i < size; ++i) s[i] += s[(size_t)k * size + i];
    law::each_part(parts, [&](int64_t k) { const int64_t a = n * k / parts, z = n * (k + 1) / parts; law::take_out(z - a, m, pitch, B + a, s, Q + (size_t)a * W); });
    for (int64_t i = 0; i < m * W; ++i) part[i] += s[i];
}

#define LAW_BY_TYPE(call) \
    if (index_bytes == 4) { const int32_t* i = static_cast<const int32_t*>(index); if (value_bytes == 4) { const float* v = static_cast<const float*>(value); call; } else { const double* v = static_cast<const double*>(value); call; } } \
    else { const int64_t* i = static_cast<const int64_t*>(index); if (value_bytes == 4) { const float* v = static_cast<const float*>(value); call; } else { const double* v = static_cast<const double*>(value); call; } }

extern "C" ISOCLINE_API void law_onto_c(int64_t rows, int64_t columns, int k, const int64_t* ptr, const void* index, int index_bytes, const void* value, int value_bytes, const double* over, const double* A, const double* shift, double* Z) {
    LAW_BY_TYPE(law::onto_all(rows, columns, k, ptr, i, v, over, A, shift, Z))
}

extern "C" ISOCLINE_API int law_in_order_c(int64_t rows, int64_t columns, const int64_t* ptr, const void* index, int index_bytes, const void* value, int value_bytes, void* index_out, void* value_out) {
    bool ok = false;
    LAW_BY_TYPE(ok = law::in_order(rows, columns, ptr, i, v, const_cast<typename std::remove_const<typename std::remove_pointer<decltype(i)>::type>::type*>(static_cast<decltype(i)>(index_out)), const_cast<typename std::remove_const<typename std::remove_pointer<decltype(v)>::type>::type*>(static_cast<decltype(v)>(value_out))))
    return ok;
}

extern "C" ISOCLINE_API void law_gram8_c(int64_t rows, int64_t columns, const int64_t* ptr, const void* index, int index_bytes, const void* value, int value_bytes, const double* weight, const double* M, double* out, double* work) {
    LAW_BY_TYPE(law::gram8_all(rows, columns, ptr, i, v, weight, M, out, work))
}
#undef LAW_BY_TYPE

// ---------------------------------------------------------------------------
// States of cells (see state_geometry.py). A direction is cut where cells of single donors leave a gap: three neighbouring intervals of one width hold l, M, r cells of a donor, and the middle
// one fewer than the thinner side, m = min(l, r). The evidence of (M, m) comes in a table for some shares of donors that hold both kinds.
// ---------------------------------------------------------------------------
namespace law {
constexpr int BINS = 512;  // along a direction
constexpr double UNIT = 4096.0;  // the table holds evidence in units of 1/4096 nat: sums are exact, whatever their order
constexpr int MOST = 512;  // cells of a donor in an interval that the table knows; more are scaled down

// The extra arguments to this monotone bin map can be bounds, not just
// actual positions. Clamp before converting to int, including when a bound
// is infinite or much wider than the observed range.
static inline int interval(double x, double lo, double width) {
    const double a = (x - lo) / width;
    return !(a > 0.) ? 0 : a >= BINS ? BINS - 1 : int(a);
}

// What all donors together could say for a gap at most, in nats: a donor whose thinner side exceeds the middle by e = m - M cells, no more than e log 2 or e^2 / (M + m). At most 3 cells in all: nothing.
LAW_SIMD static float at_most(int D, const int32_t* l, const int32_t* a, const int32_t* b, const int32_t* r) {
    float s = 0.0f, cells = 0.0f;
#if defined(_OPENMP) && (_OPENMP >= 201307)
    #pragma omp simd reduction(+:s, cells)
#endif
    for (int d = 0; d < D; ++d) {
        const float M = (float)(b[d] - a[d]), x = (float)(a[d] - l[d]), y = (float)(r[d] - b[d]), m = x < y ? x : y, e = m > M ? m - M : 0.0f, p = 0.69314718f * e, q = e * e / (M + m + 1e-9f);
        cells += e; s += p < q ? p : q;
    }
    return cells > 3.0f ? s : 0.0f;
}

struct Gap { double evidence, middle, half; };

// The deepest gap over places (an eighth of the middle interval apart) and the given widths (half the middle interval, in bins). Places are left out where all donors together could not say more than
// the best place says.
static Gap deepest(int D, const int32_t* H, int nw, const int64_t* widths, const int32_t* table) {
    Gap o{-1e300, (double)(BINS / 2), 1.0};
    int64_t best = std::numeric_limits<int64_t>::min();
    for (int k = 0; k < nw; ++k) {
        const int h = (int)widths[k];
        for (int c = 2 * h; c <= BINS - 2 * h; c += std::max(1, h / 4)) {
            const int32_t *a = H + (size_t)(c - h) * D, *b = H + (size_t)(c + h) * D, *l = H + (size_t)std::max(c - 3 * h, 0) * D, *r = H + (size_t)std::min(c + 3 * h, BINS) * D;
            if (at_most(D, l, a, b, r) * 1.00001 + 2e-4 * D <= std::max(o.evidence, 2e-4 * D)) continue;
            int64_t s[4] = {0, 0, 0, 0};
            for (int d = 0; d < D; ++d) {
                int M = b[d] - a[d], m = std::min(a[d] - l[d], r[d] - b[d]);
                if (M < MOST && m < MOST) {
                    const int32_t* t = table + ((size_t)M * MOST + m) * 4;
                    for (int j = 0; j < 4; ++j) s[j] += t[j];
                } else {
                    const double f = std::max(M, m) / (double)(MOST - 1);
                    const int32_t* t = table + ((size_t)std::min((int)(M / f + 0.999), MOST - 1) * MOST + (int)(m / f)) * 4;
                    for (int j = 0; j < 4; ++j) s[j] += (int64_t)std::floor(f * t[j] + 0.5);
                }
            }
            for (int j = 0; j < 4; ++j) if (s[j] > best) { best = s[j]; o = Gap{(double)best / UNIT, (double)c, (double)h}; }
        }
    }
    return o;
}

// A donor's log evidence in a gap depends on M (in the gap) and m
// (on the thinner side). Strip min(M,m) factors of 4p(1-p) <= 1
// from the integrand. Each excess after the first costs at most log 2.
// Round this last bound upwards *in table units*. No rounding of winners.
struct Tally {
    int64_t excess, up, down, equal;
    int64_t ceiling(const int32_t* table) const {
        const int64_t step = (int64_t)std::ceil(UNIT * std::log(2.0));
        int64_t peak = std::numeric_limits<int64_t>::min();
        for (int j = 0; j < 4; ++j) {
            const int64_t y = up * table[4 + j] + down * table[(size_t)4 * MOST + j]
                + equal * table[(size_t)4 * (MOST + 1) + j];
            peak = std::max(peak, y);
        }
        return peak + (excess - up) * step;
    }
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512bw,popcnt")))
static Tally tally(int pitch, const uint8_t* l, const uint8_t* a, const uint8_t* b, const uint8_t* r) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i sum = zero;
    int64_t pos = 0, neg = 0, tie = 0;
    for (int d = 0; d < pitch; d += 64) {
        const __m512i A = _mm512_loadu_si512(a + d), B = _mm512_loadu_si512(b + d);
        const __m512i M = _mm512_sub_epi8(B, A);
        const __m512i m = _mm512_min_epu8(_mm512_sub_epi8(A, _mm512_loadu_si512(l + d)), _mm512_sub_epi8(_mm512_loadu_si512(r + d), B));
        const auto up = _mm512_cmpgt_epu8_mask(m, M), down = _mm512_cmpgt_epu8_mask(M, m);
        sum = _mm512_add_epi64(sum, _mm512_sad_epu8(_mm512_subs_epu8(m, M), zero));
        pos += __builtin_popcountll(up); neg += __builtin_popcountll(down);
        tie += __builtin_popcountll(_mm512_test_epi8_mask(M, M) & ~(up | down));
    }
    return Tally{_mm512_reduce_add_epi64(sum), pos, neg, tie};
}
#else
static Tally tally(int pitch, const uint8_t* l, const uint8_t* a, const uint8_t* b, const uint8_t* r) {
    Tally t{};
    for (int d = 0; d < pitch; ++d) {
        int m = std::min(a[d] - l[d], r[d] - b[d]);
        int M = b[d] - a[d];
        t.excess += std::max(0, m - M); t.up += m > M; t.down += m < M; t.equal += M == m && M > 0;
    }
    return t;
}
#endif

// This layout is safe if the total count for each donor fits a byte:
// all marginal counts are then exact and the table never needs rescaling.
static int byte_pitch(int64_t n, const int32_t* d, int D) {
    if (D <= 0 || D > std::numeric_limits<int>::max() - 63 || n > (int64_t)D * UINT8_MAX) return 0;
    const int pitch = (D + 63) / 64 * 64;
    if (pitch > (int64_t)4 * D) return 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("popcnt")) return 0;
#endif
    static_assert(MOST > UINT8_MAX, "byte counts require an unscaled lookup");
    std::vector<uint8_t> count((size_t)D);
    for (int64_t i = 0; i < n; ++i) {
        auto& r = count[d[i]];
        if (r == UINT8_MAX) return 0;
        ++r;
    }
    return pitch;
}

struct Direction {
    const int D, pitch;
    std::vector<int32_t> standard;
    std::vector<uint8_t> compact;
    int64_t C[BINS + 1] = {};
    int64_t *totals = nullptr;
    Direction(int D_, int pitch_) : D(D_), pitch(pitch_), standard((size_t)(pitch ? 4 : BINS + 1) * D), compact((size_t)(BINS + 1) * pitch) {}
    // Count each (bin, donor) once and accumulate in place. Same table
    // whether we have the exact position or only its certified bin.
    template<class Bin> void count(int64_t n, const int32_t* d, Bin bin) {
        if (!pitch) {
            std::fill(standard.begin(), standard.end(), 0);
            for (int64_t i = 0; i < n; ++i) ++standard[size_t(bin(i) + 1) * D + d[i]];
            for (size_t j = D; j < standard.size(); ++j) standard[j] += standard[j - D];
            return;
        }
        std::fill(compact.begin(), compact.end(), 0);
        std::fill_n(C, BINS + 1, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int j = bin(i) + 1;
            ++compact[(size_t)j * pitch + d[i]]; ++C[j];
        }
        for (int q = 1; q <= BINS; ++q) {
            C[q] += C[q - 1];
            uint8_t* a = compact.data() + (size_t)q * pitch;
            const uint8_t* z = a - pitch;
            #if defined(_OPENMP) && _OPENMP >= 201307
            #pragma omp simd
            #endif
            for (int i = 0; i < pitch; ++i) a[i] += z[i];
        }
    }
    bool fill(int64_t n, const double* x, const int32_t* d, double* from, double* width) {
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (int64_t i = 0; i < n; ++i) { lo = std::min(lo, x[i]); hi = std::max(hi, x[i]); }
        if (!(hi > lo)) return false;
        const double w = (hi - lo) * (1.0 + 1e-9) / BINS;
        count(n, d, [&](int64_t i) { return interval(x[i], lo, w); });
        *from = lo; *width = w;
        return true;
    }
    template <bool positive> Gap peak(int nw, const int64_t* widths, const int32_t* table) {
        if (!pitch) return deepest(D, standard.data(), nw, widths, table);
        Gap o{-1e300, (double)(BINS / 2), 1.0};
        int64_t best = positive ? 0 : std::numeric_limits<int64_t>::min();
        const int64_t step = (int64_t)std::ceil(UNIT * std::log(2.0));
        int32_t *l = standard.data(), *a = l + D, *b = a + D, *r = b + D;
        for (int k = 0; k < nw; ++k) {
            const int h = (int)widths[k];
            for (int c = 2 * h; c <= BINS - 2 * h; c += std::max(1, h / 4)) {
                const int i = std::max(c - 3 * h, 0), j = std::min(c + 3 * h, BINS);
                if (totals) ++totals[0];
                const int64_t side = std::min(C[c - h] - C[i], C[j] - C[c + h]);
                if (side <= 3 || side * step <= best) continue;
                const uint8_t *A = compact.data() + (size_t)(c - h) * pitch, *B = compact.data() + (size_t)(c + h) * pitch;
                const uint8_t *L = compact.data() + (size_t)i * pitch, *R = compact.data() + (size_t)j * pitch;
                if (totals) ++totals[1];
                const Tally envelope = tally(pitch, L, A, B, R);
                if (envelope.excess <= 3 || envelope.ceiling(table) <= best) continue;
                if (totals) ++totals[2];
                if (o.evidence > 2e-4 * D) {
                    for (int d = 0; d < D; ++d) { l[d] = L[d]; a[d] = A[d]; b[d] = B[d]; r[d] = R[d]; }
                    if (at_most(D, l, a, b, r) * 1.00001 + 2e-4 * D <= o.evidence) continue;
                }
                if (totals) ++totals[3];
                int64_t s[4] = {};
                for (int d = 0; d < D; ++d) {
                    const int M = B[d] - A[d], m = std::min(A[d] - L[d], R[d] - B[d]);
                    const int32_t* word = table + ((size_t)M * MOST + m) * 4;
                    for (int q = 0; q < 4; ++q) s[q] += word[q];
                }
                for (int q = 0; q < 4; ++q) if (s[q] > best) {
                    best = s[q]; o = Gap{(double)best / UNIT, (double)c, (double)h};
                }
            }
        }
        return o;
    }
};


LAW_SIMD static void along(int64_t n, int p, const double* F, const double* v, double* x) {
    for (int64_t i = 0; i < n; ++i) {
        const double* f = F + i * p; double s = 0.0;
#if defined(_OPENMP) && (_OPENMP >= 201307)
        #pragma omp simd reduction(+:s)
#endif
        for (int j = 0; j < p; ++j) s += f[j] * v[j];
        x[i] = s;
    }
}

LAW_SIMD static void apart(int64_t n, int p, const double* F, const double* f, double* x) {  // squared distances from f
    for (int64_t i = 0; i < n; ++i) {
        const double* g = F + i * p; double s = 0.0;
#if defined(_OPENMP) && (_OPENMP >= 201307)
        #pragma omp simd reduction(+:s)
#endif
        for (int j = 0; j < p; ++j) s += (g[j] - f[j]) * (g[j] - f[j]);
        x[i] = s;
    }
}

// Products of long tables by tiles that fit the cache: sixteen columns at a time of the second factor lie together in a strip, and four rows of the product are added up in registers.
constexpr int STRIP = 2 * W;
LAW_SIMD static void tile(int64_t n, const double* const* left, int step, const double* strip, double* const* out) {
    const double *a = left[0], *b = left[1], *c = left[2], *d = left[3];
    V a0 = all(0.0), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
    for (int64_t r = 0; r < n; ++r) {
        const V x = get(strip + r * STRIP), y = get(strip + r * STRIP + W);
        const double fa = a[r * step], fb = b[r * step], fc = c[r * step], fd = d[r * step];
        a0 += fa * x; a1 += fa * y; b0 += fb * x; b1 += fb * y; c0 += fc * x; c1 += fc * y; d0 += fd * x; d1 += fd * y;
    }
    put(out[0], get(out[0]) + a0); put(out[0] + W, get(out[0] + W) + a1);
    put(out[1], get(out[1]) + b0); put(out[1] + W, get(out[1] + W) + b1);
    put(out[2], get(out[2]) + c0); put(out[2] + W, get(out[2] + W) + c1);
    put(out[3], get(out[3]) + d0); put(out[3] + W, get(out[3] + W) + d1);
}
}  // namespace law

// Mean (p) and covariance (p, p) of the given rows (n) of Z (.., p). Rows are added up in their order: threads do not matter.
extern "C" ISOCLINE_API void law_cloud_c(int64_t n, int p, const double* Z, const int64_t* row, double* mean, double* cov) {
    using law::STRIP;
    constexpr int64_t block = 4096, run = 128;
    const int strips = (p + STRIP - 1) / STRIP;
    const size_t wide = (size_t)strips * STRIP;
    const std::vector<double> c(Z + row[0] * p, Z + row[0] * p + p);
    law::Raw<double> held;  // a block of rows less c, strip by strip
    held.make((size_t)std::min(block, n) * wide);
    double* Y = held.p.get();
    std::vector<double> S(wide * wide, 0.0), sum(wide, 0.0);
    for (int64_t a = 0; a < n; a += block) {
        const int64_t m = std::min(block, n - a);
        law::each_part((m + 63) / 64, [&](int64_t k) {
            for (int64_t r = k * 64; r < std::min(m, k * 64 + 64); ++r) {
                const double* z = Z + row[a + r] * p;
                for (int h = 0; h < strips; ++h) for (int j = 0; j < STRIP; ++j) { const int l = h * STRIP + j; Y[(size_t)h * m * STRIP + r * STRIP + j] = l < p ? z[l] - c[l] : 0.0; }
            }
        });
        constexpr int together = 8;  // strips that share the rows at hand before the next ones come from far away
        law::each_part((strips + together - 1) / together, [&](int64_t t) {
            const int from = (int)t * together, to = std::min(strips, from + together);
            for (int h = from; h < to; ++h) { const double* own = Y + (size_t)h * m * STRIP; for (int64_t r = 0; r < m; ++r) for (int j = 0; j < STRIP; ++j) sum[(size_t)h * STRIP + j] += own[r * STRIP + j]; }
            for (int64_t r = 0; r < m; r += run) for (int i = 0; i < to * STRIP; i += 4) {
                const double* of = Y + (size_t)(i / STRIP) * m * STRIP + r * STRIP + i % STRIP;
                const double* left[4] = {of, of + 1, of + 2, of + 3};
                for (int h = std::max(from, i / STRIP); h < to; ++h) {
                    double* out[4];
                    for (int l = 0; l < 4; ++l) out[l] = &S[(size_t)(i + l) * wide + (size_t)h * STRIP];
                    law::tile(std::min(run, m - r), left, STRIP, Y + (size_t)h * m * STRIP + r * STRIP, out);
                }
            }
        });
    }
    for (int j = 0; j < p; ++j) sum[j] /= (double)n;
    for (int j = 0; j < p; ++j) for (int k = j; k < p; ++k) cov[(size_t)j * p + k] = cov[(size_t)k * p + j] = S[(size_t)j * wide + k] / (double)n - sum[j] * sum[k];
    for (int j = 0; j < p; ++j) mean[j] = c[j] + sum[j];
}

// The given rows (n) of Z (.., p), less c, times A (p, k): x (n, k).
extern "C" ISOCLINE_API void law_turn_c(int64_t n, int p, int k, const double* Z, const int64_t* row, const double* c, const double* A, double* x) {
    using law::STRIP;
    const int strips = (k + STRIP - 1) / STRIP;
    std::vector<double> held((size_t)strips * STRIP * p, 0.0);
    for (int l = 0; l < p; ++l) for (int j = 0; j < k; ++j) held[(size_t)(j / STRIP) * p * STRIP + (size_t)l * STRIP + j % STRIP] = A[(size_t)l * k + j];
    constexpr int64_t block = 64;
    law::each_part((n + block - 1) / block, [&](int64_t b) {
        const int64_t a = b * block, m = std::min(block, n - a);
        std::vector<double> y((size_t)(m + 3) / 4 * 4 * p, 0.0), o((size_t)4 * STRIP);
        for (int64_t r = 0; r < m; ++r) { const double* z = Z + row[a + r] * p; for (int l = 0; l < p; ++l) y[(size_t)r * p + l] = z[l] - c[l]; }
        for (int h = 0; h < strips; ++h) for (int64_t r = 0; r < m; r += 4) {
            const int rows = (int)std::min<int64_t>(4, m - r), columns = std::min(STRIP, k - h * STRIP);
            const double* left[4]; double* out[4];
            for (int l = 0; l < 4; ++l) { left[l] = &y[(size_t)(r + l) * p]; out[l] = &o[(size_t)l * STRIP]; }
            std::fill(o.begin(), o.end(), 0.0);
            law::tile(p, left, 1, &held[(size_t)h * p * STRIP], out);
            for (int l = 0; l < rows; ++l) std::copy_n(out[l], columns, x + (a + r + l) * k + (size_t)h * STRIP);
        }
    });
}

namespace law {
// Fit of counts n (G) with scatter f around a profile with logs lp (G), `on` molecules in all: sum of n log m - (n + 1/f) log(1 + f m), m = on exp(lp).
static double fits_profile(int64_t G, const double* n, const double* ip, double lp, double on, double f) {
    (void)lp;
    const double inv_f = 1.0 / f;
    double total = 0.0;
    for (int64_t g = 0; g < G; ++g) {
        const double m = on / ip[g];
        const double l1 = std::log1p(f * m);
        total += n[g] * (std::log(m) - l1) - l1 * inv_f;
    }
    return total;
}
}  // namespace law

// How well the molecules of donor d in state k fit state j's profile, for all of the donor's states: fit (D, K, K), -inf where the donor has no cells. C (K, D, width): molecules, doubles or (packed)
// 32-bit whole numbers, of which the given genes (G) are used. A profile is that of the other donors with one molecule per gene shared out like `common` (G, sums to 1). Counts scatter around it with
// variance f m^2, one number for all, learned first.
namespace law {
// One donor shift multiplies every candidate. Its log contribution is thus
// common to all choices. The normalizer is a scalar per donor and state.
struct ProfileTerms {
    static constexpr int box = (std::numeric_limits<double>::max_exponent-1)/6;
    static bool safe(double t) { return t>=std::ldexp(1.0,-box) && t<=std::ldexp(1.0,box); }
    struct Bin { double mass=0.0, moment=0.0, sum=0.0, squares=0.0, count=0.0; };
    bool ok=false;
    double lower=0.0, common=0.0, normalizer=0.0, total=0.0, weighted=0.0;
    std::vector<Bin> bins;

    // Jensen applied to both log(1+x) terms, once with counting
    // measure and once with the observed mass as the measure.
    double floor(double t, double f, double gamma) const {
        double y=lower+t*normalizer;
        for (const Bin& v : bins) {
            y-=v.count*(std::log1p(f*t*(v.sum/v.count))/f);
            if (v.mass>0.0) y-=v.mass*std::log1p(f*(v.moment/v.mass));
        }
        return y-gamma*(t+t*total);
    }
    // log(1+x)/x is an integral of 1/(1+xu) for u in [0,1].
    // Jensen over each nonempty interval of the profile p.
    double penalty(double t, double f) const {
        double value=0.0;
        for (const Bin& v : bins) {
            const double y=f*t*(v.squares/v.sum);
            value+=v.sum*(std::log1p(y)/y);
        }
        return t*value;
    }
};

// For every observation h(x)=x-log(1+f exp x) is increasing concave.
// At a common mass and unshifted upper profile its tangents are shared
// by all donors. They need two columns per state, no planes per donor.
struct CommonTangent {
    const size_t width;
    const int64_t n;
    std::vector<float> slopes;
    bool ok=false;
    double slack=0.0, center=0.0;
    static constexpr double limit=std::numeric_limits<double>::max_exponent;
    CommonTangent(int K, int64_t G,const double* w, const double* size,
                  const double* common, const std::vector<double>& sums, double f)
        : width(((size_t)K+W-1)/W*W), n(G), slopes(2*width*G) {
        const double z=(4.0*G+limit)*std::numeric_limits<double>::epsilon();
        double low=std::numeric_limits<double>::infinity(),high=0;
        for (double s : sums) if (s>0.0) { low=std::min(low,s); high=std::max(high,s); }
        if (!(z<1.0) || !ProfileTerms::safe(low) || !ProfileTerms::safe(high) || !ProfileTerms::safe(f)) return;
        // The count-weighted mean log mass minimizes the sum of
        // tangent residuals in each unshifted profile coordinate.
        double mass=0.0,moment=0.0;
        for (double s : sums) if (s>0.0) { mass+=s; moment+=s*std::log(s); }
        center=std::exp(moment/mass);
        if (!ProfileTerms::safe(center)) return;
        // On the normal range logs have absolute size below limit. Account
        // for both sides' reductions, normalizations, products and logs.
        slack=8.0*limit*z/(1.0-z);
        for (int64_t g=0;g<n;++g) {
            float* row=slopes.data()+2*width*g;
            for (int j=0;j<K;++j) {
                const double u=(w[(size_t)j*n+g]+G*common[g])/(size[j]+G);
                if (!ProfileTerms::safe(u)) return;
                const double a=f*center*u;
                row[j]=(float)std::log(u/(1.0+a));
                row[width+j]=(float)(a/(1.0+a));
            }
        }
        ok=true;
    }
    double upper(int j,const double* dots, double t,double f,const ProfileTerms& r) const {
        const double y=r.penalty(t,f);
        const double b=dots[j]+(t-dots[width+j])*r.normalizer-y;
        const double storage=4.0*limit*t*std::numeric_limits<float>::epsilon();
        return b+(storage+slack*(t+y));
    }
};
LAW_SIMD static void tangents(const CommonTangent& a,const double* n,const double* logshift,
                              double t,double* dots) {
    const size_t width=a.width;
    const double x=std::log(t/a.center);
    std::fill_n(dots,2*width,0.0);
    for (int64_t g=0;g<a.n;++g) if (n[g]>0.0) {
        const auto* row=a.slopes.data()+g*2*width;
        const V value=all(n[g]),b=all(n[g]*(x+logshift[g]));
        for (size_t i=0;i<width;i+=W) {
            const V slope=get(row+width+i);
            put(dots+i,get(dots+i)+(value*get(row+i)-b*slope));
            put(dots+width+i,get(dots+width+i)+value*slope);
        }
    }
}
} // namespace law
static void assign_profile(int K, int D, int64_t width, int64_t G, const int64_t* gene, const void* C, int packed, const uint8_t* here, const double* common, double* fit, int64_t* to, double* trace, double* work) {
    if (G <= 0 || K <= 1) {
        if (to) {
            for (int d=0;d<D;++d) for (int j=0;j<K;++j) to[(size_t)d*K+j]=j;
            if (work) { std::fill_n(work,5,0.0); for (int64_t i=0;i<(int64_t)K*D;++i) work[2]+=here[i]; }
        } else std::fill_n(fit, (size_t)D * K * K, -std::numeric_limits<double>::infinity());
        return;
    }
    const auto at = [&](int k, int d, int64_t g) -> double {
        const size_t o = ((size_t)k * D + d) * width + gene[g];
        return packed ? (double)static_cast<const uint32_t*>(C)[o] : static_cast<const double*>(C)[o];
    };
    std::vector<double> whole((size_t)K * G, 0.0), size((size_t)K, 0.0), over((size_t)D, 0.0), square((size_t)D, 0.0), sum((size_t)K * D, 0.0);
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int k = 0; k < K; ++k) {
        double* w = &whole[(size_t)k * G];
        for (int d = 0; d < D; ++d) {
            double t = 0.0;
            for (int64_t g = 0; g < G; ++g) { const double c = at(k, d, g); w[g] += c; t += c; }
            sum[(size_t)k * D + d] = t;
        }
        double t = 0.0;
        for (int64_t g = 0; g < G; ++g) t += w[g];
        size[k] = t;
    }
    // Helper: compute donor d's multiplicative shift s_d(g) = base_d(g) / (w_d @ P_other)(g),
    // cancelling any global donor-level factor exp(L[d, g]) identically across states (zero constants).
    auto donor_shift = [&](int d, std::vector<double>& shift) -> double {
        double tot_d = 0.0;
        for (int k = 0; k < K; ++k) tot_d += sum[(size_t)k * D + d];
        if (tot_d <= 0.0) {
            std::fill(shift.begin(), shift.end(), 1.0);
            return 0.0;
        }
        std::vector<double> w_d((size_t)K), inv_den((size_t)K);
        for (int k = 0; k < K; ++k) {
            w_d[k] = sum[(size_t)k * D + d] / tot_d;
            inv_den[k] = 1.0 / (size[k] - sum[(size_t)k * D + d] + (double)G);
        }
        const double inv_base = 1.0 / (tot_d + (double)G);
        // Sum states in the same order, scan genes consecutively.
        std::vector<double> counts((size_t)G,0.0);
        std::fill(shift.begin(),shift.end(),0.0);
        for (int k=0;k<K;++k) {
            const double* w=whole.data()+(size_t)k*G;
            for (int64_t g=0;g<G;++g) {
                const double c=at(k,d,g);
                counts[g]+=c;
                if (w_d[k]>0.0) shift[g]+=w_d[k]*(w[g]-c+(double)G*common[g])*inv_den[k];
            }
        }
        for (int64_t g=0;g<G;++g) {
            const double base=(counts[g]+(double)G*common[g])*inv_base;
            shift[g]=base/std::max(shift[g],1e-300);
        }
        return tot_d;
    };
    using Bound=law::ProfileTerms;
    std::vector<Bound> record(to ? (size_t)K*D : 0);
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<double> shift((size_t)G), padj((size_t)G);
        #pragma omp for schedule(dynamic, 1)
        for (int d = 0; d < D; ++d) {
            if (donor_shift(d, shift) <= 0.0) continue;
            const bool valid=!to || std::all_of(shift.begin(),shift.end(),Bound::safe);
            double a = 0.0, b = 0.0;
            for (int k = 0; k < K; ++k) {
                const double on = sum[(size_t)k * D + d];
                if (on <= 0.0) continue;
                const double inv_t = 1.0 / (size[k] - on + (double)G);
                const double* w = &whole[(size_t)k * G];
                double psum = 0.0;
                for (int64_t g = 0; g < G; ++g) {
                    const double c = at(k, d, g);
                    const double p = (w[g] - c + (double)G * common[g]) * inv_t * shift[g];
                    padj[g] = p; psum += p;
                }
                const double scale = on / std::max(psum, 1e-300);
                if (!to) {
                    for (int64_t g=0;g<G;++g) {
                        const double c=at(k,d,g), m=padj[g]*scale;
                        a+=(c-m)*(c-m)-m; b+=m*m;
                    }
                    continue;
                }
                auto& u=record[(size_t)d*K+k];
                const double mass=size[k]+G, normalizer=mass*inv_t/std::max(psum,1e-300);
                bool safe=valid && Bound::safe(mass) && Bound::safe(inv_t) && Bound::safe(psum)
                                && Bound::safe(normalizer) && Bound::safe(on);
                double low=on,high=0.0;
                Bound::Bin bins[2*Bound::box+1]{};
                for (int64_t g=0;g<G;++g) {
                    const double c=at(k,d,g), m=padj[g]*scale;
                    a+=(c-m)*(c-m)-m; b+=m*m;
                    low=std::min(low,m); high=std::max(high,m);
                    u.total+=m; u.weighted+=m*m;
                    if (safe) {
                        if (!Bound::safe(m)) { safe=false; continue; }
                        int64_t bits; std::memcpy(&bits,&m,sizeof(bits));
                        auto& bin=bins[(bits>>52)-(std::numeric_limits<double>::max_exponent-1)+Bound::box];
                        bin.sum+=m; bin.squares+=m*m; bin.count+=1.0;
                        if (!(c>0.0)) continue;
                        const double left=(w[g]-c+(double)G*common[g])/mass;
                        if (!Bound::safe(left) || !Bound::safe(m)) { safe=false; continue; }
                        u.lower+=c*std::log(left);
                        if (trace) u.common+=c*std::log(on*shift[g]);
                        bin.mass+=c; bin.moment+=c*m;
                    }
                }
                if (safe && Bound::safe(low) && Bound::safe(high)) {
                    u.weighted=(u.weighted/u.total)/on; u.total/=on; u.normalizer=std::log(normalizer);
                    u.ok=Bound::safe(u.weighted) && Bound::safe(u.total);
                    for (auto bin : bins) if (bin.sum>0.0) {
                        bin.sum/=on; bin.squares/=on*on; u.bins.push_back(bin);
                    }
                }
            }
            over[d] = a; square[d] = b;
        }
    }
    double a = 0.0, b = 0.0;
    for (int d = 0; d < D; ++d) { a += over[d]; b += square[d]; }
    const double f = std::max(a / std::max(b, 1e-300), 1e-9);
    if (to) {
        const law::CommonTangent global(K,G,whole.data(),size.data(),common,sum,f);
        int64_t possible=0, removed=0, rows=0, fallback=0;
        #pragma omp parallel reduction(+:possible,removed,rows,fallback) num_threads(iso_rt::active_workers())
        {
            const law::ThreadNoSubnormals guard;
            std::vector<double> dots(global.width*2),logshift(G);
            std::vector<double> n(G),ip(G),shift(G),best(K);
            std::vector<unsigned char> invalid(K);
            std::vector<std::vector<int>> challengers(K);
            #pragma omp for schedule(dynamic,1)
            for (int d=0;d<D;++d) {
                auto* dest=to+(size_t)d*K;
                auto active=[&](int k){ return here[(size_t)k*D+d]; };
                auto mass=[&](int k){ return sum[(size_t)k*D+d]; };
                auto counts=[&](int k){ for (int64_t g=0;g<G;++g) n[g]=at(k,d,g); };
                auto profile=[&](int j){
                    const double* w=&whole[(size_t)j*G];
                    const double inv_t=1.0/(size[j]-mass(j)+(double)G);
                    double psum=0.0;
                    for (int64_t g=0;g<G;++g) {
                        const double p=(w[g]-at(j,d,g)+(double)G*common[g])*inv_t*shift[g];
                        ip[g]=p; psum+=p;
                    }
                    const double inv_psum=1.0/std::max(psum,1e-300);
                    for (int64_t g=0;g<G;++g) ip[g]=1.0/std::max(ip[g]*inv_psum,1e-300);
                };
                auto score=[&](int k){ return law::fits_profile(G,n.data(),ip.data(),0.0,mass(k),f); };
                const auto* stats=record.data()+(size_t)d*K;
                bool ok=global.ok && Bound::safe(f);
                for (int k=0;k<K;++k) {
                    invalid[k]=0; dest[k]=k; challengers[k].clear();
                    if (active(k) && !stats[k].ok) ok=false;
                }
                fallback+=!ok;
                if (donor_shift(d,shift)<=0.0) continue;
                if (ok) for (int64_t g=0;g<G;++g) logshift[g]=std::log(shift[g]);
                for (int k=0;k<K;++k) if (active(k)) {
                    ++rows;
                    const auto& row=stats[k];
                    const double bottom=ok ? row.floor(mass(k),f,global.slack) : -std::numeric_limits<double>::infinity();
                    if (trace) trace[((size_t)d*K+k)*K+k]=bottom+row.common;
                    if (ok) {
                        counts(k);
                        law::tangents(global,n.data(),logshift.data(),mass(k),dots.data());
                    }
                    bool check=false;
                    for (int j=0;j<K;++j) if (j!=k && active(j)) {
                        ++possible;
                        const double upper=ok ? global.upper(j,dots.data(),mass(k),f,stats[j]) : std::numeric_limits<double>::infinity();
                        if (trace) trace[((size_t)d*K+k)*K+j]=upper+row.common;
                        if (std::isfinite(upper) && upper<bottom) ++removed;
                        else { challengers[j].push_back(k); check=true; }
                    }
                    if (check) {
                        if (!ok) counts(k);
                        profile(k); best[k]=score(k);
                    }
                }
                for (int j=0;j<K;++j) if (!challengers[j].empty()) {
                    profile(j);
                    for (int k : challengers[j]) {
                        counts(k); const double v=score(k);
                        if (std::isnan(v)) invalid[k]=1;
                        if (v>best[k]) { best[k]=v; dest[k]=j; }
                    }
                }
                for (int k=0;k<K;++k) if (invalid[k]) dest[k]=k;
            }
        }
        if (work) { work[0]=(double)possible; work[1]=(double)removed; work[2]=(double)rows; work[3]=f; work[4]=(double)fallback; }
        return;
    }
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<double> n((size_t)G), ip((size_t)G), shift((size_t)G);
        #pragma omp for schedule(dynamic, 1)
        for (int d = 0; d < D; ++d) {
            double* o = fit + (size_t)d * K * K;
            std::fill_n(o, (size_t)K * K, -std::numeric_limits<double>::infinity());
            if (donor_shift(d, shift) <= 0.0) continue;
            for (int j = 0; j < K; ++j) {
                if (!here[(size_t)j * D + d]) continue;
                const double* w = &whole[(size_t)j * G];
                const double inv_t = 1.0 / (size[j] - sum[(size_t)j * D + d] + (double)G);
                double psum = 0.0;
                for (int64_t g = 0; g < G; ++g) {
                    const double p = (w[g] - at(j, d, g) + (double)G * common[g]) * inv_t * shift[g];
                    ip[g] = p; psum += p;
                }
                const double inv_psum = 1.0 / std::max(psum, 1e-300);
                double lp = 0.0;
                for (int64_t g = 0; g < G; ++g) {
                    const double p = std::max(ip[g] * inv_psum, 1e-300);
                    ip[g] = 1.0 / p;
                    lp += std::log(p);
                }
                for (int k = 0; k < K; ++k) {
                    if (!here[(size_t)k * D + d]) continue;
                    for (int64_t g = 0; g < G; ++g) n[g] = at(k, d, g);
                    o[(size_t)k * K + j] = law::fits_profile(G, n.data(), ip.data(), lp, sum[(size_t)k * D + d], f);
                }
            }
        }
    }
}

extern "C" ISOCLINE_API void law_strays_c(int K, int D, int64_t width, int64_t G, const int64_t* gene, const void* C, int packed, const uint8_t* here, const double* common, double* fit) { assign_profile(K, D, width, G, gene, C, packed, here, common, fit, nullptr, nullptr, nullptr); }
extern "C" ISOCLINE_API void law_destinations_c(int K, int D, int64_t width, int64_t G, const int64_t* gene, const void* C, int packed, const uint8_t* here, const double* common, int64_t* to, double* trace, double* work) { assign_profile(K, D, width, G, gene, C, packed, here, common, nullptr, to, trace, work); }

// Climbs from every direction V (S, p), rows of F (n, p) being cells: the deepest gap along it, then the direction between the means of its two sides, until the gap gets no deeper.
// V: directions of the deepest gaps; out (S, 3): evidence (-1e300: none), middle, half width.

// Initial directions. Float tiles give bounds, never an answer: a distance
// that can enter the heap or a dot product that can change an endpoint or
// a bin is recomputed by the original double reduction. Subsequent climbs
// need the positions themselves and still form them directly.
namespace law::directions {
constexpr int B = 16, K = 4;  // cells and directions in a product tile
using Point = std::pair<double, int64_t>;

static inline double squared(double x) {
    return std::max(x * x, 2.0 * FLT_MIN / FLT_EPSILON);
}

struct Cloud {
    const int64_t n;
    const int p;
    const double* F;
    std::vector<float> tile;
    std::vector<double> energy;
    double gamma, largest = 0.;

    Cloud(int64_t rows, int dimensions, const double* data) : n(rows), p(dimensions), F(data),
        tile(size_t((n + B - 1) / B) * p * B), energy(size_t(n)) {
        const double e = (p + 10.) * FLT_EPSILON;
        gamma = e < 0.5 ? e / (1. - e) : INFINITY;
        const int64_t nb = (n + B - 1) / B;
        const auto fill_blk = [&](int64_t blk) {
            const int64_t o = blk * B;
            const int count = int(std::min<int64_t>(B, n - o));
            for (int i = 0; i < count; ++i) {
                double t = 0.;
                for (int j = 0; j < p; ++j) {
                    const double x = F[(o + i) * p + j];
                    tile[o * p + size_t(j) * B + i] = std::abs(x) < FLT_MAX ? float(x) : 0.f;
                    t += squared(x);
                }
                energy[o + i] = t <= FLT_MAX / 16. ? t : INFINITY;
            }
        };
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
        for (int64_t blk = 0; blk < nb; ++blk) fill_blk(blk);
#else
        law_mt::run_chunks(nb, 256, [&](int64_t lo, int64_t hi) { for (int64_t blk = lo; blk < hi; ++blk) fill_blk(blk); });
#endif
        for (double t : energy) largest = std::max(largest, t);
        if (!std::isfinite(largest)) gamma = INFINITY;
        if (!std::isfinite(gamma)) std::fill(tile.begin(), tile.end(), 0.f);
    }

    template<bool distance> void block(int64_t o, const float* v, float* x, int64_t pitch) const {
        alignas(64) float sums[K][B] = {};
        const float* f = tile.data() + o * p;
        for (int j = 0; j < p; ++j) {
            const float* h = f + size_t(j) * B;
#if defined(__GNUC__) && !defined(__clang__)
            #pragma GCC unroll 4
#endif
            for (int s = 0; s < K; ++s) {
                const float c = v[size_t(j) * K + s];
#if defined(_OPENMP) && _OPENMP >= 201307
                #pragma omp simd
#endif
                for (int i = 0; i < B; ++i) {
                    if constexpr (distance) { const float a = h[i] - c; sums[s][i] += a * a; }
                    else sums[s][i] += h[i] * c;
                }
            }
        }
        for (int s = 0; s < K; ++s) std::copy_n(sums[s], B, x + pitch * s);
    }
};

static void nearest(const Cloud& z, int S, const int64_t* cell, int64_t near, double* V) {
    const int p = z.p;
    const int64_t n = z.n;
    const int ngrp = (S + K - 1) / K;
    const auto do_grp = [&](std::vector<Point> (&win)[K], std::vector<float>& q, float* x, int grp) {
        const int a = grp * K;
        const int r = std::min(K, S - a);
        for (int s = 0; s < r; ++s) {
            win[s].clear();
            const int64_t k = cell[a + s];
            for (int j = 0; j < p; ++j) q[size_t(j) * K + s] = z.tile[(k / B) * B * p + size_t(j) * B + k % B];
        }
        for (int64_t o = 0; o < n; o += B) {
            z.block<true>(o, q.data(), x, B);
            const int count = int(std::min<int64_t>(B, n - o));
            for (int s = 0; s < r; ++s) {
                auto& h = win[s];
                const int64_t k = cell[a + s];
                for (int t = 0; t < count; ++t) {
                    const int64_t i = o + t;
                    const double radius = 2. * z.gamma * (z.energy[i] + z.energy[k]);
                    if (int64_t(h.size()) == near && double(x[s * B + t]) - radius > h.front().first) continue;
                    double exact;
                    apart(1, p, z.F + i * p, z.F + k * p, &exact);
                    const Point item{exact, i};
                    if (int64_t(h.size()) < near) {
                        h.push_back(item);
                        if (int64_t(h.size()) == near) std::make_heap(h.begin(), h.end());
                    } else if (item < h.front()) {
                        std::pop_heap(h.begin(), h.end()); h.back() = item; std::push_heap(h.begin(), h.end());
                    }
                }
            }
        }
        for (int s = 0; s < r; ++s) {
            auto& h = win[s];
            std::sort(h.begin(), h.end(), [](const Point& x1, const Point& y1) { return x1.second < y1.second; });
            double* v = V + size_t(a + s) * p;
            std::fill_n(v, p, 0.);
            for (const auto& point : h) for (int j = 0; j < p; ++j) v[j] += z.F[point.second * p + j];
            for (int j = 0; j < p; ++j) v[j] /= double(near);
        }
    };
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        std::vector<Point> win[K];
        for (auto& h : win) h.reserve(size_t(near));
        std::vector<float> q(size_t(K) * p);
        alignas(64) float x[K * B];
        #pragma omp for schedule(dynamic, 1)
        for (int grp = 0; grp < ngrp; ++grp) do_grp(win, q, x, grp);
    }
#else
    law_mt::run_workers(ngrp, 1, [&](int, int, auto&& _mt_next) {
        std::vector<Point> win[K];
        for (auto& h : win) h.reserve(size_t(near));
        std::vector<float> q(size_t(K) * p);
        alignas(64) float x[K * B];
        _mt_next([&](int64_t lo, int64_t hi) { for (int grp = (int)lo; grp < (int)hi; ++grp) do_grp(win, q, x, grp); });
    });
#endif
}

static bool bins(const Cloud& z, const float* x, const int32_t* d, const double* v, double scale, Direction& h, double& lo, double& w) {
    const double outer = scale * std::sqrt(z.largest);
    double hi = -INFINITY;
    lo = INFINITY;
    for (int64_t i = 0; i < z.n; ++i) {
        const double y = x[i];
        if (y - outer > lo && y + outer < hi) continue;
        double a;
        along(1, z.p, z.F + i * z.p, v, &a);
        lo = std::min(lo, a); hi = std::max(hi, a);
    }
    if (!(hi > lo)) return false;
    w = (hi - lo) * (1.0 + 1e-9) / BINS;
    h.count(z.n, d, [&](int64_t i) {
        const double y = x[i], radius = scale * std::sqrt(z.energy[i]);
        const int left = interval(y - radius, lo, w), right = interval(y + radius, lo, w);
        if (left == right) return left;
        double a;
        along(1, z.p, z.F + i * z.p, v, &a);
        return interval(a, lo, w);
    });
    return true;
}

static void places(const Cloud& z, const int32_t* d, int D, int S, double* V, int nw, const int64_t* widths, const int32_t* table, double* out) {
    const int p = z.p, pitch = byte_pitch(z.n, d, D);
    const int64_t rows = ((z.n + B - 1) / B) * B;
    const int ngrp = (S + K - 1) / K;
    const auto do_grp = [&](Direction& h, std::vector<double>& f, std::vector<float>& q, std::vector<float>& x, double (&norm)[K], int grp) {
        const int a = grp * K;
        const int r = std::min(K, S - a);
        int axis[K] = {};
        bool single = true;
        for (int s = 0; s < r; ++s) {
            const double* raw = V + size_t(a + s) * p;
            double* v = f.data() + size_t(s) * p;
            double l = 0.;
            for (int j = 0; j < p; ++j) l += raw[j] * raw[j];
            l = 1. / std::max(std::sqrt(l), 1e-300);
            double e = 0.;
            for (int j = 0; j < p; ++j) { v[j] = raw[j] * l; e += squared(v[j]); }
            const bool finite = e <= FLT_MAX / 16.;
            norm[s] = finite ? z.gamma * std::sqrt(e) : INFINITY;
            bool seen = false;
            for (int j = 0; j < p; ++j) {
                const float vj = q[size_t(j) * K + s] = finite ? float(v[j]) : 0.f;
                if (vj != 0.f) { if (seen) single = false; axis[s] = j; seen = true; }
            }
        }
        if (single) {
            for (int64_t o = 0; o < z.n; o += B) for (int s = 0; s < r; ++s) {
                const float* y = z.tile.data() + o * p + size_t(axis[s]) * B;
                const float m = q[size_t(axis[s]) * K + s];
                for (int i = 0; i < B; ++i) x[s * rows + o + i] = m * y[i];
            }
        } else {
            for (int64_t o = 0; o < z.n; o += B) z.block<false>(o, q.data(), x.data() + o, rows);
        }
        for (int s = 0; s < r; ++s) {
            const double* v = f.data() + size_t(s) * p;
            double* b = V + size_t(a + s) * p;
            double* o = out + size_t(a + s) * 3;
            o[0] = -1e300; o[1] = o[2] = 0.;
            double lo, w;
            if (!bins(z, x.data() + s * rows, d, v, norm[s], h, lo, w)) continue;
            const Gap g = h.peak<true>(nw, widths, table);
            if (g.evidence <= 0.) continue;
            o[0] = g.evidence; o[1] = lo + g.middle * w; o[2] = g.half * w;
            std::copy_n(v, p, b);
        }
    };
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const ThreadNoSubnormals guard;
        Direction h(D, pitch);
        std::vector<double> f(size_t(p) * K);
        std::vector<float> q(size_t(p) * K), x(size_t(rows) * K);
        double norm[K] = {};
        #pragma omp for schedule(dynamic, 1)
        for (int grp = 0; grp < ngrp; ++grp) do_grp(h, f, q, x, norm, grp);
    }
#else
    law_mt::run_workers(ngrp, 1, [&](int, int, auto&& _mt_next) {
        const ThreadNoSubnormals guard;
        Direction h(D, pitch);
        std::vector<double> f(size_t(p) * K);
        std::vector<float> q(size_t(p) * K), x(size_t(rows) * K);
        double norm[K] = {};
        _mt_next([&](int64_t lo, int64_t hi) { for (int grp = (int)lo; grp < (int)hi; ++grp) do_grp(h, f, q, x, norm, grp); });
    });
#endif
}
}  // namespace law::directions

extern "C" ISOCLINE_API void law_pursue_c(int64_t n, int p, const double* F, const int32_t* d, int D, int S, double* V, int rounds, int nw, const int64_t* widths, const int32_t* table, double* out) {
    if (!p) {
        for (int s = 0; s < S; ++s) {
            double* o = out + size_t(s) * 3;
            o[0] = -1e300; o[1] = o[2] = 0.;
        }
        return;
    }
    if (rounds == 1) {
        const law::directions::Cloud cloud(n, p, F);
        law::directions::places(cloud, d, D, S, V, nw, widths, table, out);
        return;
    }
    const int pitch = law::byte_pitch(n, d, D);
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        std::vector<double> x((size_t)n), v(p), A(p), B(p);
        law::Direction H(D, pitch);
        #pragma omp for schedule(dynamic, 1)
        for (int s = 0; s < S; ++s) {
            double* best = V + (size_t)s * p; double* o = out + (size_t)s * 3;
            std::copy_n(best, p, v.data());
            o[0] = -1e300; o[1] = o[2] = 0.0;
            for (int it = 0; it < rounds; ++it) {
                double l = 0.0, from, w;
                for (double a : v) l += a * a;
                l = 1.0 / std::max(std::sqrt(l), 1e-300);
                for (double& a : v) a *= l;
                law::along(n, p, F, v.data(), x.data());
                if (!H.fill(n, x.data(), d, &from, &w)) break;
                const law::Gap g = H.peak<true>(nw, widths, table);
                if (g.evidence <= (o[0] > 0.0 ? o[0] * (1.0 + 1e-6) : 0.0)) break;
                const double c = from + g.middle * w, h = g.half * w;
                o[0] = g.evidence; o[1] = c; o[2] = h;
                std::copy(v.begin(), v.end(), best);
                if (it + 1 == rounds) break;
                int64_t na = 0, nb = 0;
                std::fill(A.begin(), A.end(), 0.0); std::fill(B.begin(), B.end(), 0.0);
                for (int64_t i = 0; i < n; ++i) {
                    const double* f = F + i * p;
                    if (x[i] < c - h) { ++na; for (int j = 0; j < p; ++j) A[j] += f[j]; } else if (x[i] > c + h) { ++nb; for (int j = 0; j < p; ++j) B[j] += f[j]; }
                }
                if (na == 0 || nb == 0) break;
                for (int j = 0; j < p; ++j) v[j] = B[j] / (double)nb - A[j] / (double)na;
            }
        }
    }
#else
    law_mt::run_workers((int64_t)S, 1, [&](int, int, auto&& _mt_next) {
        const law::ThreadNoSubnormals guard;
        std::vector<double> x((size_t)n), v(p), A(p), B(p);
        law::Direction H(D, pitch);
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int s = (int)_mt_lo; s < (int)_mt_hi; ++s) {
                double* best = V + (size_t)s * p; double* o = out + (size_t)s * 3;
                std::copy_n(best, p, v.data());
                o[0] = -1e300; o[1] = o[2] = 0.0;
                for (int it = 0; it < rounds; ++it) {
                    double l = 0.0, from, w;
                    for (double a : v) l += a * a;
                    l = 1.0 / std::max(std::sqrt(l), 1e-300);
                    for (double& a : v) a *= l;
                    law::along(n, p, F, v.data(), x.data());
                    if (!H.fill(n, x.data(), d, &from, &w)) break;
                    const law::Gap g = H.peak<true>(nw, widths, table);
                    if (g.evidence <= (o[0] > 0.0 ? o[0] * (1.0 + 1e-6) : 0.0)) break;
                    const double c = from + g.middle * w, h = g.half * w;
                    o[0] = g.evidence; o[1] = c; o[2] = h;
                    std::copy(v.begin(), v.end(), best);
                    if (it + 1 == rounds) break;
                    int64_t na = 0, nb = 0;
                    std::fill(A.begin(), A.end(), 0.0); std::fill(B.begin(), B.end(), 0.0);
                    for (int64_t i = 0; i < n; ++i) {
                        const double* f = F + i * p;
                        if (x[i] < c - h) { ++na; for (int j = 0; j < p; ++j) A[j] += f[j]; } else if (x[i] > c + h) { ++nb; for (int j = 0; j < p; ++j) B[j] += f[j]; }
                    }
                    if (na == 0 || nb == 0) break;
                    for (int j = 0; j < p; ++j) v[j] = B[j] / (double)nb - A[j] / (double)na;
                }
            }
        });
    });
#endif
}

// From the centre of a cloud F (n, p), the origin, to the mean of the `near` cells nearest to each of the given cells (S): directions V (S, p).
extern "C" ISOCLINE_API void law_nearby_c(int64_t n, int p, const double* F, int S, const int64_t* cell, int64_t near, double* V) {
    if (!p) return;
    const law::directions::Cloud cloud(n, p, F);
    law::directions::nearest(cloud, S, cell, near, V);
}

// Cells of every donor below, inside and above the k gaps `at` (k, 3: evidence, middle, half width), each side three halves wide or two: out (k, 3, D). A cell counts evenly between its place x (n, k)
// and where it would be without its most telling molecule, towards the gap (reach (n, k, 2)).
extern "C" ISOCLINE_API void law_between_c(int64_t n, int k, const double* x, const double* reach, const int32_t* d, int D, const double* at, double* out) {
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int s = 0; s < k; ++s) {
        const double mid = at[s * 3 + 1], half = at[s * 3 + 2], edge[4] = {mid - 3.0 * half, mid - half, mid + half, mid + 3.0 * half};
        double* o = out + (size_t)s * 3 * D;
        std::fill_n(o, (size_t)3 * D, 0.0);
        for (int64_t i = 0; i < n; ++i) {
            const size_t c = (size_t)i * k + s;
            const double y = x[c], low = y > mid ? y - reach[2 * c] : y, high = y > mid ? y : y + reach[2 * c + 1], wide = high - low;
            for (int j = 0; j < 3; ++j) {
                const double a = edge[j], b = edge[j + 1];
                o[(size_t)j * D + d[i]] += wide > 1e-9 * half ? (std::min(std::max(high, a), b) - std::min(std::max(low, a), b)) / wide : (double)(y >= a && y < b);
            }
        }
    }
}

// The deepest gap along each of k sets of positions x (n, k): out (k, 3) as above.
extern "C" ISOCLINE_API void law_gaps_c(int64_t n, int k, const double* x, const int32_t* d, int D, int nw, const int64_t* widths, const int32_t* table, double* out) {
    const int pitch = law::byte_pitch(n, d, D);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int s = 0; s < k; ++s) {
        std::vector<double> y((size_t)n);
        law::Direction H(D, pitch);
        double from, w, *o = out + (size_t)s * 3;
        for (int64_t i = 0; i < n; ++i) y[i] = x[i * k + s];
        o[0] = -1e300; o[1] = o[2] = 0.0;
        if (!H.fill(n, y.data(), d, &from, &w)) continue;
        const law::Gap g = H.peak<false>(nw, widths, table);
        o[0] = g.evidence; o[1] = from + g.middle * w; o[2] = g.half * w;
    }
}

namespace law {
// Rows of a CSR matrix: column numbers of 2, 4 or 8 bytes; values of 1 or 2 bytes are whole numbers, of 4 or 8 floating ones.
struct Rows {
    const int64_t* ptr; const void *index, *value; int wide, kind;
    template <class F> void with(F f) const {
        if (wide == 2) values(static_cast<const uint16_t*>(index), f); else if (wide == 4) values(static_cast<const int32_t*>(index), f); else values(static_cast<const int64_t*>(index), f);
    }
    template <class I, class F> void values(const I* i, F f) const {
        if (kind == 1) f(i, static_cast<const uint8_t*>(value)); else if (kind == 2) f(i, static_cast<const uint16_t*>(value)); else if (kind == 4) f(i, static_cast<const float*>(value)); else f(i, static_cast<const double*>(value));
    }
};
}  // namespace law

namespace law {
// A cell's molecules: columns c and values y, zeros left out.
template <class I, class T> static inline int64_t read_row(const I* ix, const T* val, int64_t from, int64_t to, int32_t* c, double* y) {
    int64_t n = 0;
    for (int64_t e = from; e < to; ++e) { c[n] = (int32_t)ix[e]; y[n] = (double)val[e]; n += val[e] != 0; }
    return n;
}
// Columns of weights (or sums) side by side, as many as T holds numbers: M (G, 8) or (G, 4).
template <class T> LAW_INLINE T load(const double* p) { T v; std::memcpy(&v, p, sizeof(T)); return v; }
template <class T> LAW_INLINE void store(double* p, T v) { std::memcpy(p, &v, sizeof(T)); }
template <class T, class I, class X> LAW_INLINE void sum_row(int64_t n, const I* c, const X* y, const double* M, double* o) {
    constexpr size_t K = sizeof(T) / sizeof(double);
    const double none[K] = {};
    T a = load<T>(none), b = a, d = a, f = a;
    int64_t e = 0;
    for (; e + 4 <= n; e += 4) {
        a = a + double(y[e]) * load<T>(M + (size_t)c[e] * K); b = b + double(y[e + 1]) * load<T>(M + (size_t)c[e + 1] * K);
        d = d + double(y[e + 2]) * load<T>(M + (size_t)c[e + 2] * K); f = f + double(y[e + 3]) * load<T>(M + (size_t)c[e + 3] * K);
    }
    for (; e < n; ++e) a = a + double(y[e]) * load<T>(M + (size_t)c[e] * K);
    store(o, (a + b) + (d + f));
}
template <class T, class I, class X> LAW_INLINE void add_row(int64_t n, const I* c, const X* y, const double* u, double* M) {
    constexpr size_t K = sizeof(T) / sizeof(double);
    const T v = load<T>(u);
    for (int64_t e = 0; e < n; ++e) store(M + (size_t)c[e] * K, load<T>(M + (size_t)c[e] * K) + double(y[e]) * v);
}
template <class I, class X> LAW_SIMD static void row_sum(int K, int64_t n, const I* c, const X* y, const double* M, double* o) { if (K == 4) sum_row<H>(n, c, y, M, o); else sum_row<V>(n, c, y, M, o); }
template <class I, class X> LAW_SIMD static void row_add(int K, int64_t n, const I* c, const X* y, const double* u, double* M) { if (K == 4) add_row<H>(n, c, y, u, M); else add_row<V>(n, c, y, u, M); }
template <class I> LAW_SIMD static void row_ends(int64_t n, const I* c, const double* M, double* lo, double* hi) {
    V l = get(lo), h = get(hi);
    for (int64_t e = 0; e < n; ++e) { const V w = get(M + (size_t)c[e] * W); l = lesser(l, w); h = larger(h, w); }
    put(lo, l); put(hi, h);
}
}  // namespace law

// Adds up rows `row` (n) of a matrix over the cells on the upper side of each of k cuts. Cell i is number at[i] of those in up (cells, k), 0 or 1. S (G, k + 1): last column over all of them.
extern "C" ISOCLINE_API void law_sides_c(int64_t n, const int64_t* row, const int64_t* at, int64_t G, const int64_t* ptr, const void* index, const void* value, int wide, int kind, int k, const uint8_t* up, double* S) {
    const int parts = (int)std::min<int64_t>(16, std::max<int64_t>(1, n / 256)), K = k < 4 ? 4 : law::W, Q = (k + K) / K;  // Q groups of K columns, one of them the last
    const size_t size = (size_t)Q * G * K;
    law::Raw<double> sums;
    sums.make(parts * size);
    law::Rows{ptr, index, value, wide, kind}.with([&](const auto* ix, const auto* val) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(iso_rt::active_workers())
        {
            std::vector<double> u((size_t)Q * K), y((size_t)G); std::vector<int32_t> c((size_t)G);
            #pragma omp for schedule(dynamic, 1)
            for (int b = 0; b < parts; ++b) {
                std::fill_n(&sums[b * size], size, 0.0);
                for (int64_t i = n * b / parts; i < n * (b + 1) / parts; ++i) {
                    for (int j = 0; j < k; ++j) u[j] = up[at[i] * k + j];
                    u[k] = 1.0;
                    if constexpr (sizeof(*ix) == 2 && sizeof(*val) == 1) {
                        const int64_t l = ptr[row[i]], npos = ptr[row[i] + 1] - l;
                        for (int q = 0; q < Q; ++q) law::row_add(K, npos, ix + l, val + l, &u[(size_t)q * K], &sums[b * size + (size_t)q * G * K]);
                        continue;
                    }
                    const int64_t m = law::read_row(ix, val, ptr[row[i]], ptr[row[i] + 1], c.data(), y.data());
                    for (int q = 0; q < Q; ++q) law::row_add(K, m, c.data(), y.data(), &u[(size_t)q * K], &sums[b * size + (size_t)q * G * K]);
                }
            }
        }
#else
        law_mt::run_workers((int64_t)parts, 1, [&](int, int, auto&& _mt_next) {
            std::vector<double> u((size_t)Q * K), y((size_t)G); std::vector<int32_t> c((size_t)G);
            _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
                for (int b = (int)_mt_lo; b < (int)_mt_hi; ++b) {
                    std::fill_n(&sums[b * size], size, 0.0);
                    for (int64_t i = n * b / parts; i < n * (b + 1) / parts; ++i) {
                        for (int j = 0; j < k; ++j) u[j] = up[at[i] * k + j];
                        u[k] = 1.0;
                        if constexpr (sizeof(*ix) == 2 && sizeof(*val) == 1) {
                            const int64_t l = ptr[row[i]], npos = ptr[row[i] + 1] - l;
                            for (int q = 0; q < Q; ++q) law::row_add(K, npos, ix + l, val + l, &u[(size_t)q * K], &sums[b * size + (size_t)q * G * K]);
                            continue;
                        }
                        const int64_t m = law::read_row(ix, val, ptr[row[i]], ptr[row[i] + 1], c.data(), y.data());
                        for (int q = 0; q < Q; ++q) law::row_add(K, m, c.data(), y.data(), &u[(size_t)q * K], &sums[b * size + (size_t)q * G * K]);
                    }
                }
            });
        });
#endif
    });
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t g = 0; g < G; ++g) for (int b = 0; b < parts; ++b) for (int j = 0; j <= k; ++j) S[g * (k + 1) + j] += sums[b * size + ((size_t)(j / K) * G + g) * K + j % K];
#else
    law_mt::run_workers_static(G, [&](int, int, auto&& _mt_next) {
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t g = _mt_lo; g < _mt_hi; ++g) for (int b = 0; b < parts; ++b) for (int j = 0; j <= k; ++j) S[g * (k + 1) + j] += sums[b * size + ((size_t)(j / K) * G + g) * K + j % K];
        });
    });
#endif
}

// Weights w (G, k) of the genes for k cuts, from sums S (G, k + 1) over the cells above each and over all: the log ratio of a gene's shares on the two sides, each shrunk to the common share by the
// spread that these ratios really have, one number for all genes.
LAW_SIMD static void law_ratios_vec(int64_t a, int64_t G, int k, int j, double all, double on0, double on1, double one, const double* S, double* w) {
    using namespace law;
    const int64_t K = k + 1;
    double r[4][W];
    for (int l = 0; l < W; ++l) {
        const double* c = S + std::min(a * W + l, G - 1) * K; const double m = c[k] / all;
        r[0][l] = c[k] - c[j] + one; r[1][l] = on0 * m + one; r[2][l] = c[j] + one; r[3][l] = on1 * m + one;
    }
    double x[W];
    put(x, vlog(get(r[2]) * get(r[1]) / (get(r[3]) * get(r[0]))));
    for (int64_t g = a * W; g < std::min((a + 1) * W, G); ++g) w[g * k + j] = x[g - a * W];
}
static void law_ratios(int64_t G, int k, int j, const double* S, double* w) {
    using namespace law;
    double sum[2 * BLOCKS], on[2] = {0.0, 0.0}, all = 0.0, f[2] = {0.0, 0.0};
    const int64_t K = k + 1;
    for (int64_t g = 0; g < G; ++g) { on[1] += S[g * K + j]; all += S[g * K + k]; }
    on[0] = all - on[1];
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int b = 0; b < BLOCKS; ++b) {
        double s = 0.0, t = 0.0;
        for (int64_t g = G * b / BLOCKS; g < G * (b + 1) / BLOCKS; ++g) for (int i = 0; i < 2; ++i) {
            const double c = i ? S[g * K + j] : S[g * K + k] - S[g * K + j], m = on[i] * S[g * K + k] / all;
            s += (c - m) * (c - m) - m; t += m * m;
        }
        sum[2 * b] = s; sum[2 * b + 1] = t;
    }
    for (int b = 0; b < BLOCKS; ++b) { f[0] += sum[2 * b]; f[1] += sum[2 * b + 1]; }
    const double one = 1.0 / std::max(f[0] / f[1], 1e-9);
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t a = 0; a < (G + W - 1) / W; ++a) law_ratios_vec(a, G, k, j, all, on[0], on[1], one, S, w);
}
extern "C" ISOCLINE_API void law_ratios_c(int64_t G, int k, const double* S, double* w) { for (int j = 0; j < k; ++j) law_ratios(G, k, j, S, w); }

// Positions x of rows `row` (n) of a matrix: the mean of the weights M (G, k) over a cell's molecules. Cell i is number at[i] of those in L (cells: molecules of each), x (cells, k), reach (cells, k, 2)
// and lane (cells). reach, if given: how far the most telling molecule moves the cell down and up. With `lane`, x (cells): every cell by the column lane of M only.
extern "C" ISOCLINE_API void law_place_c(int64_t n, const int64_t* row, const int64_t* at, int64_t G, const int64_t* ptr, const void* index, const void* value, int wide, int kind, const double* L, int k, const double* M, const int32_t* lane, double* x, double* reach) {
    const int K = k <= 4 && !reach ? 4 : law::W, Q = lane ? 0 : (k + K - 1) / K;
    law::Raw<double> A;  // the weights in groups of K columns
    A.make((size_t)Q * G * K);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t g = 0; g < G; ++g) for (int j = 0; j < Q * K; ++j) A[((size_t)(j / K) * G + g) * K + j % K] = j < k ? M[g * k + j] : 0.0;
#else
    law_mt::run_workers_static(G, [&](int, int, auto&& _mt_next) {
        _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
            for (int64_t g = _mt_lo; g < _mt_hi; ++g) for (int j = 0; j < Q * K; ++j) A[((size_t)(j / K) * G + g) * K + j % K] = j < k ? M[g * k + j] : 0.0;
        });
    });
#endif
    const auto apply = [&](int64_t a, int64_t m, const auto* cols, const auto* vals) {
        double s[law::W], lo[law::W], hi[law::W];
        for (int q = 0; q < Q; ++q) {
            const double* w = &A[(size_t)q * G * K]; const int first = q * K, many = std::min(K, k - first);
            law::row_sum(K, m, cols, vals, w, s);
            for (int j = 0; j < K; ++j) lo[j] = hi[j] = s[j] = s[j] / L[a];
            for (int j = 0; j < many; ++j) x[a * k + first + j] = s[j];
            if (!reach) continue;
            law::row_ends(m, cols, w, lo, hi);
            for (int j = 0; j < many; ++j) { double* r = reach + (a * k + first + j) * 2; r[0] = (hi[j] - s[j]) / L[a]; r[1] = (s[j] - lo[j]) / L[a]; }
        }
    };
    law::Rows{ptr, index, value, wide, kind}.with([&](const auto* ix, const auto* val) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(iso_rt::active_workers())
        {
            std::vector<double> y((size_t)G); std::vector<int32_t> c((size_t)G);
            #pragma omp for schedule(static)
            for (int64_t b = 0; b < (n + 255) / 256; ++b) for (int64_t i = b * 256; i < std::min(n, (b + 1) * 256); ++i) {
                const int64_t from = ptr[row[i]], to = ptr[row[i] + 1], a = at[i];
                if (lane) {
                    const double* w = M + lane[a]; double t = 0.0;
                    for (int64_t e = from; e < to; ++e) t += (double)val[e] * w[(size_t)ix[e] * k];
                    x[a] = t / L[a];
                    continue;
                }
                if constexpr (sizeof(*ix) == 2 && sizeof(*val) == 1) {
                    if (!std::memchr(val + from, 0, (size_t)(to - from))) {
                        apply(a, to - from, ix + from, val + from);
                        continue;
                    }
                }
                const int64_t m = law::read_row(ix, val, from, to, c.data(), y.data());
                apply(a, m, c.data(), y.data());
            }
        }
#else
        law_mt::run_workers_static((n + 255) / 256, [&](int, int, auto&& _mt_next) {
            std::vector<double> y((size_t)G); std::vector<int32_t> c((size_t)G);
            _mt_next([&](int64_t _mt_lo, int64_t _mt_hi) {
                for (int64_t b = _mt_lo; b < _mt_hi; ++b) for (int64_t i = b * 256; i < std::min(n, (b + 1) * 256); ++i) {
                    const int64_t from = ptr[row[i]], to = ptr[row[i] + 1], a = at[i];
                    if (lane) {
                        const double* w = M + lane[a]; double t = 0.0;
                        for (int64_t e = from; e < to; ++e) t += (double)val[e] * w[(size_t)ix[e] * k];
                        x[a] = t / L[a];
                        continue;
                    }
                    if constexpr (sizeof(*ix) == 2 && sizeof(*val) == 1) {
                        if (!std::memchr(val + from, 0, (size_t)(to - from))) {
                            apply(a, to - from, ix + from, val + from);
                            continue;
                        }
                    }
                    const int64_t m = law::read_row(ix, val, from, to, c.data(), y.data());
                    apply(a, m, c.data(), y.data());
                }
            });
        });
#endif
    });
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif


// =========================================================================
// Pillar 1 (v1.1.0): Zero-RSS-spike parallel HDF5 page-slice inflate +
//                    single-pass streaming (C, Q, T) moment reduction!
// =========================================================================
namespace {
struct InflateFunctions {
    void *(*create)();
    void (*destroy)(void *);
    int (*fast)(void *, const void *, size_t, void *, size_t, size_t *);
    int (*ordinary)(unsigned char *, unsigned long *, const unsigned char *, unsigned long);
};
struct Triple32 {
    uint32_t count, square, cross;
};
struct BucketRows {
    std::vector<int64_t> begin, row;
    BucketRows(int64_t n, int64_t groups, const int64_t *key) : begin((size_t)groups + 1, 0) {
        int64_t active = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (key[i] >= 0 && key[i] < groups) { ++begin[(size_t)key[i] + 1]; ++active; }
        }
        for (int64_t b = 0; b < groups; ++b) begin[(size_t)b + 1] += begin[(size_t)b];
        row.resize((size_t)active);
        auto next = begin;
        for (int64_t i = 0; i < n; ++i) {
            if (key[i] >= 0 && key[i] < groups) row[(size_t)next[(size_t)key[i]]++] = i;
        }
    }
};
}  // namespace

#if !defined(_WIN32)
// Parallel OpenMP pread + libdeflate/zlib inflate for ONLY the HDF5 chunks intersecting [lo_idx, hi_idx).
// Streams one bounded page (~24-128 MiB) at a time so peak RSS stays <= 1.2 GiB at any cell count!
extern "C" ISOCLINE_API int iso_chunk_slice(
    const void *ops_ptr, int fd, int64_t total_n, int64_t lo_idx, int64_t hi_idx,
    int64_t run, int64_t limit, const int64_t *info, int genes, uint16_t *cols, uint8_t *counts
) {
    const auto *ops = static_cast<const InflateFunctions *>(ops_ptr);
    if (hi_idx <= lo_idx) return 0;
    const int64_t c0 = lo_idx / run, c1 = (hi_idx - 1) / run + 1;
    std::atomic<int> abort_flag(0);
    int bad = 0;
    #pragma omp parallel reduction(|:bad) num_threads(iso_rt::active_workers())
    {
        void *decoder = ops->create ? ops->create() : nullptr;
        auto src = static_cast<unsigned char *>(std::malloc(static_cast<size_t>(limit)));
        auto buf = static_cast<unsigned char *>(std::malloc(static_cast<size_t>(run) * 4));
        bad = !src || !buf || (ops->create && !decoder);
        if (bad) abort_flag.store(1, std::memory_order_relaxed);
        #pragma omp for schedule(dynamic, 4)
        for (int64_t chunk = c0; chunk < c1; ++chunk) {
            if (bad || abort_flag.load(std::memory_order_relaxed)) continue;
            const int64_t offset = info[2 * chunk], length = info[2 * chunk + 1];
            int64_t done = 0;
            while (done < length) {
                ssize_t got = pread(fd, src + done, (size_t)(length - done), (off_t)(offset + done));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) { bad = 1; abort_flag.store(1, std::memory_order_relaxed); break; }
                done += got;
            }
            if (bad) { abort_flag.store(1, std::memory_order_relaxed); continue; }
            size_t actual = 0;
            if (decoder) {
                bad = ops->fast(decoder, src, (size_t)length, buf, (size_t)run * 4, &actual) != 0;
            } else {
                unsigned long written = (unsigned long)(run * 4);
                bad = ops->ordinary(buf, &written, src, (unsigned long)length) != 0;
                actual = (size_t)written;
            }
            const int64_t cstart = chunk * run;
            const int64_t cused = std::min(total_n - cstart, run);
            if (bad || actual < (size_t)cused * 4 || actual % 4) { bad = 1; continue; }
            const int64_t j0 = std::max<int64_t>(0, lo_idx - cstart);
            const int64_t j1 = std::min<int64_t>(cused, hi_idx - cstart);
            const int64_t dst_off = cstart + j0 - lo_idx;
            if (cols) {
                const auto *ix = reinterpret_cast<const int32_t *>(buf);
                for (int64_t j = j0; j < j1; ++j) {
                    const int32_t c = ix[j];
                    bad |= (unsigned)c >= (unsigned)genes;
                    cols[dst_off + (j - j0)] = (uint16_t)c;
                }
            } else {
                const auto *x = reinterpret_cast<const float *>(buf);
                for (int64_t j = j0; j < j1; ++j) {
                    const float v = x[j];
                    if (!(v >= 1.f && v <= 255.f)) { bad = 1; abort_flag.store(1, std::memory_order_relaxed); break; }
                    const auto c = (uint8_t)v;
                    bad |= float(c) != v;
                    counts[dst_off + (j - j0)] = c;
                }
            }
        }
        std::free(buf); std::free(src);
        if (bad) abort_flag.store(1, std::memory_order_relaxed);
        if (decoder) ops->destroy(decoder);
    }
    return bad;
}

// A whole HDF5 vector of n entries of `width` bytes: every deflated chunk (run entries; info: where it is in the file, and its size there, at most `limit`) is inflated into its place.
extern "C" ISOCLINE_API int iso_chunk_whole(const void *ops_ptr, int fd, int64_t n, int64_t run, int width, int64_t limit, const int64_t *info, void *whole) {
    const auto *ops = static_cast<const InflateFunctions *>(ops_ptr);
    const int64_t chunks = (n + run - 1) / run;
    const size_t size = (size_t)run * width;
    auto *out = static_cast<unsigned char *>(whole);
    int bad = 0;
    #pragma omp parallel reduction(|:bad) num_threads(iso_rt::active_workers())
    {
        void *decoder = ops->create ? ops->create() : nullptr;
        std::vector<unsigned char> src((size_t)limit), last;
        bad = ops->create && !decoder;
        #pragma omp for schedule(dynamic, 4)
        for (int64_t k = 0; k < chunks; ++k) {
            if (bad) continue;
            const int64_t length = info[2 * k + 1];
            for (int64_t done = 0; done < length && !bad; ) {
                const ssize_t got = pread(fd, src.data() + done, (size_t)(length - done), (off_t)(info[2 * k] + done));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) bad = 1; else done += got;
            }
            if (bad) continue;
            const size_t used = (size_t)std::min(n - k * run, run) * width;
            unsigned char *to = out + (size_t)k * size;
            if (used < size) { last.resize(size); to = last.data(); }  // the last chunk is stored in full
            size_t actual = 0;
            if (decoder) bad = ops->fast(decoder, src.data(), (size_t)length, to, size, &actual) != 0;
            else { unsigned long written = (unsigned long)size; bad = ops->ordinary(to, &written, src.data(), (unsigned long)length) != 0; actual = (size_t)written; }
            bad |= actual < used;
            if (!bad && used < size) std::memcpy(out + (size_t)k * size, to, used);
        }
        if (decoder) ops->destroy(decoder);
    }
    return bad;
}
#endif

// Strict OpenMP 2.0 sorted-unique + depth + stats validation for one page of compact (uint16, uint8) rows.
extern "C" ISOCLINE_API int iso_checked_rows(
    int64_t n, const int64_t *ip, const uint16_t *col, const uint8_t *x, double *depth, int64_t *stats
) {
    int invalid = 0, high = 0;
    int64_t tested = 0, unit = 0;
    #pragma omp parallel reduction(+:tested,unit) reduction(|:invalid) num_threads(iso_rt::active_workers())
    {
        int local_high = 0;
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            int last = -1, smallest = 256, biggest = 0;
            int64_t l = 0;
            for (int64_t j = ip[i]; j < ip[i + 1]; ++j) {
                invalid |= (int)col[j] <= last;
                last = (int)col[j];
                l += x[j];
                if ((int)x[j] < smallest) smallest = (int)x[j];
                if ((int)x[j] > biggest) biggest = (int)x[j];
            }
            depth[i] = double(l);
            if (biggest > local_high) local_high = biggest;
            if (ip[i + 1] - ip[i] >= 3) { ++tested; unit += (smallest == 1); }
        }
        #pragma omp critical
        {
            if (local_high > high) high = local_high;
        }
    }
    stats[0] = tested; stats[1] = unit; stats[2] = high;
    return invalid;
}

// Single-pass streaming page accumulator for validated (uint16, uint8) pages: adds (+=) into C, Q, T!
extern "C" ISOCLINE_API int iso_group_triples_add(
    int64_t n_rows, int64_t n_groups, int64_t n_genes,
    const int64_t *key, const int64_t *ptr, const uint16_t *cols, const uint8_t *vals,
    const double *depth, double *C, double *Q, double *T
) {
    if (n_rows <= 0 || n_groups <= 0 || n_genes <= 0) return 0;
    std::vector<int64_t> counts((size_t)n_groups, 0);
    int64_t total_valid = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        const int64_t g_id = key[r];
        if (g_id >= 0 && g_id < n_groups) { ++counts[(size_t)g_id]; ++total_valid; }
    }
    if (total_valid == 0) return 0;
    std::vector<int64_t> off((size_t)n_groups + 1, 0);
    for (int64_t g = 0; g < n_groups; ++g) off[(size_t)g + 1] = off[(size_t)g] + counts[(size_t)g];
    std::vector<int64_t> pos(off.begin(), off.begin() + (size_t)n_groups);
    std::vector<int64_t> rows_by_grp((size_t)total_valid);
    for (int64_t r = 0; r < n_rows; ++r) {
        const int64_t g_id = key[r];
        if (g_id >= 0 && g_id < n_groups) rows_by_grp[(size_t)pos[(size_t)g_id]++] = r;
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int64_t g_id = 0; g_id < n_groups; ++g_id) {
        const int64_t r0 = off[(size_t)g_id], r1 = off[(size_t)g_id + 1];
        if (r0 == r1) continue;
        const size_t base = (size_t)g_id * (size_t)n_genes;
        double *cg = C + base, *qg = Q + base, *tg = T + base;
        for (int64_t idx = r0; idx < r1; ++idx) {
            const int64_t r = rows_by_grp[(size_t)idx];
            const double ell = depth[r];
            const int64_t a = ptr[r], b = ptr[r + 1];
            for (int64_t p = a; p < b; ++p) {
                const int64_t j = (int64_t)cols[p];
                const double x = (double)vals[p];
                cg[j] += x;
                qg[j] += x * x;
                tg[j] += x * ell;
            }
        }
    }
    return 0;
}


// =========================================================================
// Track A.1 (v1.1.0): State-indexed O(N_state) CSR dispersion accumulator!
// Eliminates 2K full-matrix scans in math_core._Squares (30x-80x faster, bit-exact).
// =========================================================================
template <typename ValT, typename IdxT>
static void csr_accum_disp_indexed_impl(
    int64_t M, int64_t G, int B_k, int D, int first_k,
    const int32_t* rows,
    const ValT* data, const IdxT* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* state_idx, const double* ell,
    const uint8_t* valid_kd, double* sum_y2_out, double* sum_ye_out
) {
    if (M <= 0 || B_k <= 0 || D <= 0) return;
    const int64_t n_grp = (int64_t)B_k * (int64_t)D;
    std::vector<int64_t> counts((size_t)n_grp + 1, 0);
    for (int64_t m = 0; m < M; ++m) {
        const int32_t r = rows[m];
        const int lk = state_idx[r] - first_k;
        const int d = donor_idx[r];
        if (lk >= 0 && lk < B_k && d >= 0 && d < D && valid_kd[(size_t)lk * D + d]) {
            ++counts[(size_t)lk * D + d + 1];
        }
    }
    for (int64_t g = 0; g < n_grp; ++g) counts[(size_t)g + 1] += counts[(size_t)g];
    const int64_t total_keep = counts[(size_t)n_grp];
    if (total_keep == 0) return;
    std::vector<int64_t> cur = counts;
    std::vector<int32_t> bucket_rows((size_t)total_keep);
    for (int64_t m = 0; m < M; ++m) {
        const int32_t r = rows[m];
        const int lk = state_idx[r] - first_k;
        const int d = donor_idx[r];
        if (lk >= 0 && lk < B_k && d >= 0 && d < D && valid_kd[(size_t)lk * D + d]) {
            bucket_rows[(size_t)cur[(size_t)lk * D + d]++] = r;
        }
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int64_t grp = 0; grp < n_grp; ++grp) {
        const int64_t lo = counts[(size_t)grp], hi = counts[(size_t)grp + 1];
        if (lo >= hi) continue;
        double* y2 = sum_y2_out + grp * G;
        double* ye = sum_ye_out + grp * G;
        for (int64_t t = lo; t < hi; ++t) {
            const int32_t r = bucket_rows[(size_t)t];
            const double el = ell[r];
            const int64_t p0 = indptr[r], p1 = indptr[r + 1];
            for (int64_t p = p0; p < p1; ++p) {
                const int64_t col = (int64_t)indices[p];
                const double v = (double)data[p];
                y2[col] += v * v;
                ye[col] += v * el;
            }
        }
    }
}

extern "C" ISOCLINE_API void iso_csr_accum_disp_indexed_c(
    int64_t M, int64_t G, int B_k, int D, int first_k,
    const int32_t* rows,
    const void* data, int data_is_f64,
    const void* indices, int idx_is_i64,
    const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* state_idx, const double* ell,
    const uint8_t* valid_kd, double* sum_y2_out, double* sum_ye_out
) {
    if (!data_is_f64 && !idx_is_i64)
        csr_accum_disp_indexed_impl<float, int32_t>(M, G, B_k, D, first_k, rows, static_cast<const float*>(data), static_cast<const int32_t*>(indices), indptr, donor_idx, state_idx, ell, valid_kd, sum_y2_out, sum_ye_out);
    else if (!data_is_f64 && idx_is_i64)
        csr_accum_disp_indexed_impl<float, int64_t>(M, G, B_k, D, first_k, rows, static_cast<const float*>(data), static_cast<const int64_t*>(indices), indptr, donor_idx, state_idx, ell, valid_kd, sum_y2_out, sum_ye_out);
    else if (data_is_f64 && !idx_is_i64)
        csr_accum_disp_indexed_impl<double, int32_t>(M, G, B_k, D, first_k, rows, static_cast<const double*>(data), static_cast<const int32_t*>(indices), indptr, donor_idx, state_idx, ell, valid_kd, sum_y2_out, sum_ye_out);
    else
        csr_accum_disp_indexed_impl<double, int64_t>(M, G, B_k, D, first_k, rows, static_cast<const double*>(data), static_cast<const int64_t*>(indices), indptr, donor_idx, state_idx, ell, valid_kd, sum_y2_out, sum_ye_out);
}


// =========================================================================
// ISO-P0-03 (v1.1.0): Per-gene exact correlated multi-state null p-values!
// Evaluates each gene g strictly against its OWN multi-state null curve rE[g]
// at its OWN observed summed evidence T_obs[g] — zero cross-gene pooling!
// =========================================================================
namespace law {
// Directions share the same radius list, but not the values queried on it.
// Search W directions in parallel; do not construct unused entries of a grid.
}  // namespace law

// Evidence of every gene at its states' scores z (G, M; signed, one per state and tested column), summed as they are and after the noise that states share is taken out. That noise makes the
// covariance C of the scores s_i s_j B_ij beside a diagonal of ones; C^(-1/2) z are the independent scores closest to z, found by Lanczos: the root is taken in the space of the first steps,
// which ends when another step moves the scores by rounding error only. root: evidence of every state on the grid `noise`; row: a gene's row there, or -1; at: first column of every state. out (2, G).
extern "C" ISOCLINE_API void law_free_scores_c(int N, int64_t G, const int64_t* at, int Z, const float* const* rE, const int64_t* row, const double* z, const double* s, const double* B,
                                               const double* noise, double zmax, double* out) {
    const int M = (int)at[N];
    auto run = [&](int64_t g0, int64_t g1) {
        std::vector<int> on;
        std::vector<double> V, C, x, w, a, b, d, e, U, f, was, y((size_t)M);
        const auto sum = [&](int64_t g, const double* v) {
            double t = 0.0;
            for (int i = 0; i < N; ++i) if (row[g * N + i] >= 0) {
                double h = 0.0;
                for (int64_t k = at[i]; k < at[i + 1]; ++k) h += v[k] * v[k];
                h = std::min(std::sqrt(h), zmax);
                const int k = std::min(std::max((int)(std::upper_bound(noise, noise + Z, h) - noise) - 1, 0), Z - 2);
                const float* r = rE[i] + (size_t)row[g * N + i] * Z;
                const double v0 = (double)r[k] + (h - noise[k]) / (noise[k + 1] - noise[k]) * (double)(r[k + 1] - r[k]);
                t += v0 * v0;
            }
            return t;
        };
        for (int64_t g = g0; g < g1; ++g) {
            const double *zg = z + g * M, *sg = s + g * M;
            out[g] = sum(g, zg);
            on.clear();
            for (int i = 0; i < N; ++i) if (row[g * N + i] >= 0) for (int64_t k = at[i]; k < at[i + 1]; ++k) on.push_back((int)k);
            const int n = (int)on.size();
            double size = 0.0;
            for (int i = 0; i < n; ++i) size += zg[on[i]] * zg[on[i]];
            size = std::sqrt(size);
            if (size == 0.0) { out[G + g] = out[g]; continue; }
            C.resize((size_t)n * n);
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) C[(size_t)i * n + j] = i == j ? 1.0 : sg[on[i]] * sg[on[j]] * B[(size_t)on[i] * M + on[j]];
            V.assign((size_t)n, 0.0); a.clear(); b.clear(); was.clear(); w.resize(n);
            for (int i = 0; i < n; ++i) V[i] = zg[on[i]] / size;
            for (int m = 1, look = 4; ; ++m) {
                const double* v = &V[(size_t)(m - 1) * n];
                std::fill(w.begin(), w.end(), 0.0);
                for (int j = 0; j < n; ++j) { const double q = v[j]; const double* c = &C[(size_t)j * n]; for (int i = 0; i < n; ++i) w[i] += q * c[i]; }
                double t = 0.0;
                for (int i = 0; i < n; ++i) t += v[i] * w[i];
                a.push_back(t);
                for (int again = 0; again < 2; ++again) for (int k = 0; k < m; ++k) {
                    const double* u = &V[(size_t)k * n];
                    double p = 0.0;
                    for (int i = 0; i < n; ++i) p += u[i] * w[i];
                    for (int i = 0; i < n; ++i) w[i] -= p * u[i];
                }
                t = 0.0;
                for (int i = 0; i < n; ++i) t += w[i] * w[i];
                t = std::sqrt(t);
                const bool last = m == n || t <= 1e-13;
                if (last || m == look) {  // eigenvalues d of the steps so far and the first row U of their vectors (implicit QL): f = U d^(-1/2) U[first]
                    d = a; e.assign(b.begin(), b.end()); e.push_back(0.0);
                    U.assign((size_t)m * m, 0.0);
                    for (int i = 0; i < m; ++i) U[(size_t)i * m + i] = 1.0;  // vector k in row k
                    for (int l = 0; l < m; ++l) for (int round = 0; round < 64; ++round) {
                        int k = l;
                        for (; k < m - 1; ++k) { const double dd = std::fabs(d[k]) + std::fabs(d[k + 1]); if (std::fabs(e[k]) <= 1e-17 * dd) break; }
                        if (k == l) break;
                        double h = (d[l + 1] - d[l]) / (2.0 * e[l]), r = std::hypot(h, 1.0);
                        h = d[k] - d[l] + e[l] / (h + (h >= 0.0 ? r : -r));
                        double sn = 1.0, cs = 1.0, p = 0.0;
                        int i = k - 1;
                        for (; i >= l; --i) {
                            double ff = sn * e[i];
                            const double bb = cs * e[i];
                            r = std::hypot(ff, h); e[i + 1] = r;
                            if (r == 0.0) { d[i + 1] -= p; e[k] = 0.0; break; }
                            sn = ff / r; cs = h / r;
                            h = d[i + 1] - p;
                            r = (d[i] - h) * sn + 2.0 * cs * bb;
                            p = sn * r; d[i + 1] = h + p; h = cs * r - bb;
                            double *hi = &U[(size_t)(i + 1) * m], *lo = &U[(size_t)i * m];
                            for (int q = 0; q < m; ++q) { const double x1 = hi[q], x0 = lo[q]; hi[q] = sn * x0 + cs * x1; lo[q] = cs * x0 - sn * x1; }
                        }
                        if (r == 0.0 && i >= l) continue;
                        d[l] -= p; e[l] = h; e[k] = 0.0;
                    }
                    f.assign((size_t)m, 0.0);
                    for (int k = 0; k < m; ++k) { const double q = size * U[(size_t)k * m] / std::sqrt(std::max(d[k], 1e-6)); for (int i = 0; i < m; ++i) f[i] += q * U[(size_t)k * m + i]; }
                    double far = 0.0, all = 0.0;
                    for (int i = 0; i < m; ++i) { const double q = f[i] - (i < (int)was.size() ? was[i] : 0.0); far += q * q; all += f[i] * f[i]; }
                    was = f;
                    look = m + std::max(4, m / 8);
                    const auto ends = std::minmax_element(d.begin(), d.end());
                    const double seen = std::max(1e-12, 2.220446049250313e-16 * *ends.second / std::max(*ends.first, 1e-6));  // what rounding leaves of a root of this condition
                    if (last || std::sqrt(far) <= seen * std::sqrt(all)) {
                        std::fill(y.begin(), y.end(), 0.0);
                        for (int k = 0; k < m; ++k) for (int i = 0; i < n; ++i) y[on[i]] += f[k] * V[(size_t)k * n + i];
                        break;
                    }
                }
                b.push_back(t);
                V.resize((size_t)(m + 1) * n);
                for (int i = 0; i < n; ++i) V[(size_t)m * n + i] = w[i] / t;
            }
            out[G + g] = sum(g, y.data());
        }
    };
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        #pragma omp for schedule(dynamic, 1)
        for (int64_t k = 0; k < (G + 31) / 32; ++k) run(k * 32, std::min<int64_t>(G, k * 32 + 32));
    }
#else
    law_mt::run_workers(G, 32, [&](int, int, auto&& next_chunk) {
        const law::ThreadNoSubnormals guard;
        next_chunk([&](int64_t g0, int64_t g1) { run(g0, g1); });
    });
#endif
}

// Of every gene the probability that the evidence of its states sums to T_obs or more under no change. Noise = radius * direction: along a direction the evidence of every state rises with the
// radius, so the sum passes T once and what lies beyond is a tail of the radius; only directions are drawn. Most of them lie near the axes along which the null comes to T soonest: one state
// alone, or all together. The distance r to T along an axis says how near they lie (the axis is stretched r-fold, so that they point where T is) and how often it is taken (in proportion
// to the null beyond r). A part `everywhere` of them is uniform: no direction weighs more than 1 / everywhere times its probability. Weights of the mixture keep the estimate unbiased (Hesterberg
// 1995). Rounds of `ndir` directions follow each other until the standard error is `enough` of the probability. `ident` tells a gene by its content, so the order of genes does not matter.
extern "C" ISOCLINE_API void law_sum_indexed_c(
    int N, int64_t G, const int64_t* dims, int Z, int R, int ndir,
    const float* const* rE, const int64_t* row, const double* share,
    const double* corr, const double* pos, int np, double zmax,  // corr: none (null) for independent states
    const double* rad, const double* lsurv,
    const int64_t* ident, int64_t seed, double everywhere, double enough, int64_t most, int turns, int steps, const double* T_obs, double* p_out
) {
    const int q = (int)dims[0], W = law::W;
    const double inv = (np - 1) / zmax;
    struct Room {
        std::vector<double> u, a, Q, T, alike, add, often, far, thin;
        std::vector<int> on, with, rank;
        std::vector<const float*> root;
        law::Tilted tilted;
        Room(int N, int q, bool corr) : u((size_t)N * q * law::W), a((size_t)N * law::W), Q(corr ? (size_t)N * N : 0), T(Q.size()), alike((size_t)N * q), add(N),
                                        often(N + 1 + law::W), far(often.size()), thin(often.size()), on(N), with(q), rank(N + 1), root(N) {}
    };
    auto run_gene = [&](int64_t g, Room& room) {
        double *u = room.u.data(), *a = room.a.data(), *Q = room.Q.data(), *T = room.T.data(), *alike = room.alike.data(), *add = room.add.data();
        double *often = room.often.data(), *far = room.far.data(), *thin = room.thin.data();
        int *on = room.on.data(), *with = room.with.data(), *rank = room.rank.data();
        const float** root = room.root.data();
        int n = 0, M = 0;
        std::fill_n(with, q, 0);
        for (int i = 0; i < N; ++i) if (row[g * N + i] >= 0) {
            root[n] = rE[i] + (size_t)row[g * N + i] * Z;
            rank[n] = (int)dims[i];
            on[n++] = i; M += (int)dims[i]; for (int e = 0; e < (int)dims[i]; ++e) ++with[e];
        }
        if (!n) { p_out[g] = 1.0; return; }
        const double* ls = lsurv + (size_t)(M - 1) * R;
        const double tg = T_obs[g];
        const int K = n + 1;
        rank[n] = rank[0];
        const auto noise = [&](int i, int j) { return i == j ? 1.0 : corr ? std::sqrt(share[g * N + on[i]] * share[g * N + on[j]]) * corr[(size_t)on[i] * N + on[j]] : 0.0; };
        // Row i of the factor is Q[i n], its column j is also kept in a row of its own (T): products are subtracted in the order of the textbook, many entries of a row at a time.
        if (corr) for (int i = 0; i < n; ++i) {
            double* at = &Q[(size_t)i * n];
            for (int j = 0; j < i; ++j) at[j] = noise(i, j);
            at[i] = 1.0;
            for (int j = 0; j < i; ++j) {
                const double* down = &T[(size_t)j * n];
                const double f = at[j] / down[j];
                at[j] = f;
                for (int k = j + 1; k < i; ++k) at[k] -= f * down[k];
                at[i] -= f * f;
            }
            at[i] = std::sqrt(std::max(at[i], 1e-6));
            for (int j = 0; j <= i; ++j) T[(size_t)j * n + i] = at[j];
        }
        // the axis on which all states change together, in every coefficient: first all alike, then each as much as it adds to the sum where that comes to T
        std::fill_n(add, n, 1.0);
        for (int step = 0; step < 2; ++step) {
            for (int e = 0; e < q; ++e) {
                double* s = alike + (size_t)e * n;
                std::fill_n(s, n, 0.0);
                for (int c = 0; c < with[e]; ++c) { if (corr) for (int i = 0; i <= c; ++i) s[i] += add[c] * Q[(size_t)c * n + i]; else s[c] = add[c]; }
                double nn = 0.0;
                for (int i = 0; i < n; ++i) nn += s[i] * s[i];
                nn = nn > 0.0 ? 1.0 / std::sqrt(nn) : 0.0;
                for (int i = 0; i < n; ++i) s[i] *= nn;
            }
            if (step) break;
            for (int c = 0; c < n; ++c) {
                double z = corr ? 0.0 : alike[c];
                if (corr) for (int i = 0; i <= c; ++i) z += Q[(size_t)c * n + i] * alike[i];
                add[c] = z;
                for (int l = 0; l < W; ++l) a[(size_t)c * W + l] = std::fabs(z) * inv;
            }
            law::inverse(n, a, root, pos, np, R, rad, ls, tg, often, far);
            for (int c = 0; c < n; ++c) {
                const double z = add[c] * far[0], x = std::min(std::fabs(z) * inv, np - 1.000001);
                const int i = (int)x;
                const double y = pos[i] + (x - i) * (pos[i + 1] - pos[i]);
                const int j = std::min((int)y, Z - 2);
                const double v = root[c][j] + (y - j) * ((double)root[c][j + 1] - root[c][j]);
                add[c] = v * v * z / std::max(z * z, 1e-12);
            }
        }
        // how far T is along every axis, and how much of the null lies beyond
        for (int k0 = 0; k0 < K; k0 += W) {
            for (int c = 0; c < n; ++c) for (int l = 0; l < W; ++l) {
                const int k = k0 + l;
                double z = 0.0;
                if (k < n) z = noise(std::max(c, k), std::min(c, k));
                else if (k == n) { if (corr) for (int i = 0; i <= c; ++i) z += Q[(size_t)c * n + i] * alike[i]; else z = alike[c]; }
                a[(size_t)c * W + l] = std::fabs(z) * inv;
            }
            law::inverse(n, a, root, pos, np, R, rad, ls, tg, often + k0, far + k0);
        }
        const double top = *std::max_element(often, often + K);
        double whole = 0.0;
        for (int k = 0; k < K; ++k) { often[k] = std::exp(often[k] - top); whole += often[k]; far[k] = std::max(far[k], 1.0); }
        for (int k = 0; k < K; ++k) { often[k] /= whole; thin[k] = (1.0 - everywhere) * often[k] / std::pow(far[k], rank[k]); }

        const uint64_t start = (uint64_t)seed + law::mix64((uint64_t)ident[g]), step = 2 * (uint64_t)N * q + 2;
        double sum = 0.0, squares = 0.0, p = 0.0, density[law::W], lp[law::W], reach[law::W];
        const double* tilt = nullptr;
        for (int64_t drawn = 0, before = 0; ; ) {
            for (int h0 = 0; h0 < ndir; h0 += W) {
                const int lanes = std::min(W, ndir - h0);
                uint64_t key[law::W];
                for (int l = 0; l < W; ++l) key[l] = start + (uint64_t)(before + drawn + h0 + std::min(l, lanes - 1)) * step;
                law::normals(key, n * q, u);
                for (int e = 0; e < q; ++e) std::fill(u + (size_t)(e * n + with[e]) * W, u + (size_t)((e + 1) * n) * W, 0.0);
                for (int l = 0; l < lanes; ++l) {
                    const double pick = ((double)(h0 + l) + law::unit64(key[l] + 2 * N * q)) / ndir;  // axes are taken in turn, each as often as it should be
                    if (pick < everywhere) continue;
                    double left = (pick - everywhere) / (1.0 - everywhere);
                    int k = 0;
                    for (; k < n && left >= often[k]; ++k) left -= often[k];
                    if (tilt && k == n) {
                        for (int e = 0; e < q; ++e) {
                            double* v = u + (size_t)(e * n) * W + l;
                            for (int i = 0; i < n; ++i) add[i] = v[(size_t)i * W];
                            room.tilted.bend(n, e, corr != nullptr, add);
                            for (int i = 0; i < n; ++i) v[(size_t)i * W] = add[i];
                        }
                        continue;
                    }
                    for (int e = 0; e < rank[k]; ++e) {
                        double* v = u + (size_t)(e * n) * W + l;
                        if (k < n && !corr) { v[(size_t)k * W] += (far[k] - 1.0) * v[(size_t)k * W]; continue; }
                        const double* ax = k < n ? Q + (size_t)k * n : alike + (size_t)e * n;
                        const int m = k < n ? k + 1 : n;
                        double pr = 0.0;
                        for (int i = 0; i < m; ++i) pr += v[(size_t)i * W] * ax[i];
                        for (int i = 0; i < m; ++i) v[(size_t)i * W] += (far[k] - 1.0) * pr * ax[i];
                    }
                }
                double nn[law::W] = {};
                for (int i = 0; i < n * q; ++i) for (int l = 0; l < W; ++l) nn[l] += u[(size_t)i * W + l] * u[(size_t)i * W + l];
                for (int l = 0; l < W; ++l) nn[l] = 1.0 / std::sqrt(nn[l]);
                for (int i = 0; i < n * q; ++i) for (int l = 0; l < W; ++l) u[(size_t)i * W + l] *= nn[l];
                law::facing(n, M, rank, corr ? Q : nullptr, alike, far, thin, everywhere, inv, u, tilt, a, density);
                law::inverse(n, a, root, pos, np, R, rad, ls, tg, lp, reach);
                for (int l = 0; l < lanes; ++l) { const double v = std::exp(lp[l]) / density[l]; sum += v; squares += v * v; }
            }
            drawn += ndir;
            p = sum / (double)drawn;
            if (!((squares / (double)drawn - p * p) / (double)drawn > enough * enough * p * p) || drawn >= most) break;
            if (tilt || drawn < 2 * n) continue;
            // As much work as to look where the sum comes from: some of the states, together, that no axis finds. Tilted noise takes the place of the last axis, and the count starts again.
            room.tilted.find(n, q, corr ? Q : nullptr, with, root, pos, np, Z, inv, tg, turns, steps);
            tilt = room.tilted.w.data();
            for (int k = 0; k < n; ++k) {
                const double* tail = lsurv + (size_t)(rank[k] - 1) * R;
                const int i = std::min(std::max((int)(std::upper_bound(rad, rad + R, far[k]) - rad) - 1, 0), R - 2);
                often[k] = tail[i] + std::min((far[k] - rad[i]) / (rad[i + 1] - rad[i]), 1.0) * (tail[i + 1] - tail[i]);
            }
            often[n] = room.tilted.mass;
            const double high = *std::max_element(often, often + K);
            double one = 0.0, norm = 0.0;
            for (int k = 0; k < K; ++k) { often[k] = std::exp(often[k] - high); if (k < n) one += often[k]; }
            const double every = one + often[n];
            one = std::max(one, 1e-300);
            for (int k = 0; k < n; ++k) { often[k] = 0.5 * often[k] / every + 0.25 * often[k] / one; thin[k] = (1.0 - everywhere) * often[k] / std::pow(far[k], rank[k]); }
            often[n] = 0.5 * often[n] / every + 0.25;
            for (int e = 0; e < q; ++e) for (int i = 0; i < n; ++i) norm += std::log(corr ? room.tilted.L[(size_t)e * n * n + (size_t)i * n + i] : room.tilted.L[(size_t)e * n + i]);
            thin[n] = (1.0 - everywhere) * often[n] * std::exp(norm);
            sum = squares = 0.0; before += drawn; drawn = 0;
        }
        p_out[g] = std::min(std::max(p, 1e-300), 1.0);
    };
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const law::ThreadNoSubnormals guard;
        Room room(N, q, corr != nullptr);
        #pragma omp for schedule(dynamic, 32)
        for (int64_t g = 0; g < G; ++g) run_gene(g, room);
    }
#else
    law_mt::run_workers(G, 32, [&](int, int, auto&& next_chunk) {
        const law::ThreadNoSubnormals guard;
        Room room(N, q, corr != nullptr);
        next_chunk([&](int64_t g0, int64_t g1) {
            for (int64_t g = g0; g < g1; ++g) run_gene(g, room);
        });
    });
#endif
}

// =========================================================================
// ISO-P0-04 (v1.1.0): Zero-sort exact O(nnz) leave-one-cell-out integrated PGF
//   quadratic per donor (d_g, b_g, a_g) for copies_per_molecule()!
//   Exact for arbitrary per-gene/per-donor (mu, psi) and arbitrary variable depth,
//   zero singleton division, zero cross-arm psi_g pooling, strict OpenMP 2.0!
// =========================================================================
// Contiguous float64 reductions in the same order as the Python reference:
// eight streams per 128-element leaf, bisect larger leaves at a multiple of
// eight, with no outer partitioning for a contiguous row. These are storage
// constants, not statistical thresholds.
static double pair_sum(const double* x, int64_t n) {
    if (n>128) {
        const int64_t half=(n/16)*8;
        return pair_sum(x,half)+pair_sum(x+half,n-half);
    }
    int64_t k=0;
    double s=-0.0;
    if (n>=8) {
        double r[8];
        for (int i=0;i<8;++i) r[i]=x[i];
        for (k=8;k+8<=n;k+=8) for (int i=0;i<8;++i) r[i]+=x[k+i];
        s=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]));
    }
    for (;k<n;++k) s+=x[k];
    return s;
}
template <typename ValT, typename IdxT>
static void csr_pgf_integral_indexed_impl(
    int64_t M, int64_t G, int D, int target_k,
    const int32_t* rows,
    const ValT* data, const IdxT* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* state_idx, const double* ell,
    const double* C_k, const double* y2_k,
    double* d_out, double* b_out, double* a_out, uint8_t* has_unit_out, double* summary
) {
    if (M <= 0 || D <= 0) return;
    std::vector<int64_t> counts((size_t)D + 1, 0);
    for (int64_t m = 0; m < M; ++m) {
        const int32_t r = rows[m];
        if (state_idx[r] == target_k) {
            const int d = donor_idx[r];
            if (d >= 0 && d < D && ell[r] > 0.0) ++counts[(size_t)d + 1];
        }
    }
    for (int d = 0; d < D; ++d) counts[(size_t)d + 1] += counts[(size_t)d];
    const int64_t total_keep = counts[(size_t)D];
    if (total_keep == 0) return;
    std::vector<int64_t> cur = counts;
    std::vector<int32_t> bucket_rows((size_t)total_keep);
    for (int64_t m = 0; m < M; ++m) {
        const int32_t r = rows[m];
        if (state_idx[r] == target_k) {
            const int d = donor_idx[r];
            if (d >= 0 && d < D && ell[r] > 0.0) bucket_rows[(size_t)cur[(size_t)d]++] = r;
        }
    }
    const auto run_donor = [&](int d) {
        const int64_t lo = counts[(size_t)d], hi = counts[(size_t)d + 1];
        const int64_t n = hi - lo;
        if (n < 3) return;
        double sum_ell = 0.0;
        for (int64_t i = lo; i < hi; ++i) sum_ell += ell[bucket_rows[(size_t)i]];
        if (sum_ell <= 0.0) return;
        const double inv_mean = (double)n / sum_ell;
        double t = 0.0, u = 0.0;
        for (int64_t i = lo; i < hi; ++i) {
            const double rv = ell[bucket_rows[(size_t)i]] * inv_mean;
            t += rv; u += rv * rv;
        }
        double M0 = 0.0;
        for (int64_t i = lo; i < hi; ++i) {
            const double rv = ell[bucket_rows[(size_t)i]] * inv_mean;
            M0 += rv * (t - rv) * (u - rv * rv);
        }
        const double* s_row = C_k + (size_t)d * G;
        const double* z_row = y2_k + (size_t)d * G;
        std::vector<double> sub_m0((size_t)G*(summary ? 4:1), 0.0);
        double* dg = summary ? sub_m0.data()+G : d_out + (size_t)d * G;
        double* bg = summary ? dg+G : b_out + (size_t)d * G;
        double* ag = summary ? bg+G : a_out + (size_t)d * G;
        uint8_t unit_flag = 0;
        for (int64_t i = lo; i < hi; ++i) {
            const int32_t row = bucket_rows[(size_t)i];
            const double rv = ell[row] * inv_mean;
            const double R = t - rv, U = u - rv * rv, P = R * R - U;
            const double rRU = rv * R * U;
            const int64_t p0 = indptr[row], p1 = indptr[row + 1];
            for (int64_t p = p0; p < p1; ++p) {
                const double y = (double)data[p];
                if (y <= 0.0) continue;
                if (y < 2.0) unit_flag = 1;
                const int64_t col = (int64_t)indices[p];
                sub_m0[(size_t)col] += rRU;
                const double S = s_row[col] - y;
                const double T = z_row[col] - y * y;
                const double SS_T = S * S - T;
                const double A = S * P * U;
                const double B = SS_T * R * U;
                const double Dv = ((T - S) * P - SS_T * U) * R;
                const double H = S * P * R;
                const double inv1 = 1.0 / (1.0 + y);
                const double d2 = 2.0 * inv1 / (2.0 + y);
                dg[col] += rv * inv1 * B - A - rv * inv1 * Dv;
                bg[col] += 2.0 * inv1 * (rv * H - A) - rv * d2 * Dv;
                ag[col] += d2 * (2.0 * rv * H - A);
            }
        }
        has_unit_out[d] = unit_flag;
        for (int64_t col = 0; col < G; ++col) {
            const double sc = s_row[col], zc = z_row[col];
            dg[col] += (sc * sc - zc) * (M0 - sub_m0[(size_t)col]);
        }
        if (summary) {
            for (int64_t g=0;g<G;++g) {
                const double s_e=law::even_count(s_row[g]), w=1.0/(s_e*s_e+(double)n);
                dg[g]*=w; bg[g]*=w; ag[g]*=w;
            }
            double* y=summary+4*(size_t)d;
            y[0]=pair_sum(dg,G); y[1]=pair_sum(bg,G); y[2]=pair_sum(ag,G);
            const double mean=y[0]/G;
            for (int64_t g=0;g<G;++g) dg[g]=(dg[g]-mean)*(dg[g]-mean);
            y[3]=pair_sum(dg,G);
        }
    };
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int d = 0; d < D; ++d) run_donor(d);
#else
    law_mt::run_chunks((int64_t)D, 1, [&](int64_t _mt_lo, int64_t _mt_hi) {
        for (int d = (int)_mt_lo; d < (int)_mt_hi; ++d) run_donor(d);
    });
#endif
}

static void pgf_accumulate(
    int64_t M, int64_t G, int D, int target_k,
    const int32_t* rows,
    const void* data, int data_is_f64,
    const void* indices, int idx_is_i64,
    const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* state_idx, const double* ell,
    const double* C_k, const double* y2_k,
    double* d_out, double* b_out, double* a_out, uint8_t* has_unit_out, double* summary
) {
    if (!data_is_f64 && !idx_is_i64)
        csr_pgf_integral_indexed_impl<float, int32_t>(M, G, D, target_k, rows, static_cast<const float*>(data), static_cast<const int32_t*>(indices), indptr, donor_idx, state_idx, ell, C_k, y2_k, d_out, b_out, a_out, has_unit_out, summary);
    else if (!data_is_f64 && idx_is_i64)
        csr_pgf_integral_indexed_impl<float, int64_t>(M, G, D, target_k, rows, static_cast<const float*>(data), static_cast<const int64_t*>(indices), indptr, donor_idx, state_idx, ell, C_k, y2_k, d_out, b_out, a_out, has_unit_out, summary);
    else if (data_is_f64 && !idx_is_i64)
        csr_pgf_integral_indexed_impl<double, int32_t>(M, G, D, target_k, rows, static_cast<const double*>(data), static_cast<const int32_t*>(indices), indptr, donor_idx, state_idx, ell, C_k, y2_k, d_out, b_out, a_out, has_unit_out, summary);
    else
        csr_pgf_integral_indexed_impl<double, int64_t>(M, G, D, target_k, rows, static_cast<const double*>(data), static_cast<const int64_t*>(indices), indptr, donor_idx, state_idx, ell, C_k, y2_k, d_out, b_out, a_out, has_unit_out, summary);
}

extern "C" ISOCLINE_API void iso_csr_pgf_integral_indexed_c(
    int64_t M, int64_t G, int D, int target_k,
    const int32_t* rows,
    const void* data, int data_is_f64,
    const void* indices, int idx_is_i64,
    const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* state_idx, const double* ell,
    const double* C_k, const double* y2_k,
    double* d_out, double* b_out, double* a_out, uint8_t* has_unit_out
) {
    pgf_accumulate(M, G, D, target_k, rows, data, data_is_f64, indices, idx_is_i64, indptr, donor_idx, state_idx, ell, C_k, y2_k, d_out, b_out, a_out, has_unit_out, nullptr);
}

extern "C" ISOCLINE_API void iso_csr_pgf_summary_indexed_c(
    int64_t M, int64_t G, int D, int target_k,
    const int32_t* rows,
    const void* data, int data_is_f64,
    const void* indices, int idx_is_i64,
    const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* state_idx, const double* ell,
    const double* C_k, const double* y2_k,
    double* summary, uint8_t* has_unit_out
) {
    pgf_accumulate(M, G, D, target_k, rows, data, data_is_f64, indices, idx_is_i64, indptr, donor_idx, state_idx, ell, C_k, y2_k, nullptr, nullptr, nullptr, has_unit_out, summary);
}

// =========================================================================
// ISO-P0-02 (v1.1.0): Fast OpenMP Bell-McCaffrey CR2 + Satterthwaite df
//   for C_n == D (unclustered donors). Uses exact log-normal-Poisson Laplace
//   score u_hat / phi (matching Lanes::newton), zero (D, G) heap allocations,
//   strict OpenMP 2.0!
// =========================================================================
static bool invert_sym_pd(int p, const double* A, double* F) {
    std::vector<double> L((size_t)p * p, 0.0), Li((size_t)p * p, 0.0);
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[(size_t)i * p + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * p + k] * L[(size_t)j * p + k];
            if (i == j) {
                if (s <= 1e-18 || !std::isfinite(s)) return false;
                L[(size_t)i * p + i] = std::sqrt(s);
            } else {
                L[(size_t)i * p + j] = s / L[(size_t)j * p + j];
            }
        }
    }
    for (int i = 0; i < p; ++i) {
        Li[(size_t)i * p + i] = 1.0 / L[(size_t)i * p + i];
        for (int j = i + 1; j < p; ++j) {
            double s = 0.0;
            for (int k = i; k < j; ++k) s -= L[(size_t)j * p + k] * Li[(size_t)k * p + i];
            Li[(size_t)j * p + i] = s / L[(size_t)j * p + j];
        }
    }
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int k = i; k < p; ++k) s += Li[(size_t)k * p + i] * Li[(size_t)k * p + j];
            F[(size_t)i * p + j] = F[(size_t)j * p + i] = s;
        }
    }
    return true;
}


// Exact dimensionless FWL directional replication factor (1 - 1/D) / (1 - sum_d s_d^2) >= 1.0
// Fused per-gene inside robust_variance (0 extra heap allocations, 1e-14 parity with Python _fwl_replication_scale).
static inline double compute_fwl_scale_gene(
    int D, int p, int q, const double* X, const double* w_fwl, const double* y1,
    std::vector<double>& H0, std::vector<double>& rhs, std::vector<double>& g0
) {
    const int p0 = p - q;
    if (D <= 1 || p0 <= 0) return 1.0;
    double tot = 0.0;
    double s2_sum = 0.0;
    if (p0 == 1) {
        double h00 = 1e-12, r0 = 0.0;
        for (int d = 0; d < D; ++d) {
            const double x0 = X[(size_t)d * p];
            const double wd = w_fwl[d];
            h00 += wd * x0 * x0;
            r0  += wd * x0 * y1[d];
        }
        const double coef0 = r0 / h00;
        for (int d = 0; d < D; ++d) {
            const double res = y1[d] - X[(size_t)d * p] * coef0;
            const double ub2 = std::max(w_fwl[d], 0.0) * res * res;
            tot += ub2;
            s2_sum += ub2 * ub2;
        }
    } else {
        std::fill(H0.begin(), H0.end(), 0.0);
        std::fill(rhs.begin(), rhs.end(), 0.0);
        for (int d = 0; d < D; ++d) {
            const double* xd = X + (size_t)d * p;
            const double wd = w_fwl[d];
            const double wy = wd * y1[d];
            for (int i = 0; i < p0; ++i) {
                const double wxi = wd * xd[i];
                rhs[i] += wy * xd[i];
                for (int j = 0; j <= i; ++j) H0[(size_t)i * p0 + j] += wxi * xd[j];
            }
        }
        for (int i = 0; i < p0; ++i) {
            H0[(size_t)i * p0 + i] += 1e-10;
            for (int j = i + 1; j < p0; ++j) H0[(size_t)i * p0 + j] = H0[(size_t)j * p0 + i];
        }
        // Cholesky solve H0 * g0 = rhs (H0 is SPD with +1e-10 ridge!)
        bool ok_chol = true;
        for (int i = 0; i < p0; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = H0[(size_t)i * p0 + j];
                for (int k = 0; k < j; ++k) s -= H0[(size_t)i * p0 + k] * H0[(size_t)j * p0 + k];
                if (i == j) {
                    if (s <= 1e-30) { ok_chol = false; break; }
                    H0[(size_t)i * p0 + i] = std::sqrt(s);
                } else {
                    H0[(size_t)i * p0 + j] = s / H0[(size_t)j * p0 + j];
                }
            }
            if (!ok_chol) break;
        }
        if (!ok_chol) {
            std::fill(g0.begin(), g0.end(), 0.0);
        } else {
            for (int i = 0; i < p0; ++i) {
                double s = rhs[i];
                for (int k = 0; k < i; ++k) s -= H0[(size_t)i * p0 + k] * g0[k];
                g0[i] = s / H0[(size_t)i * p0 + i];
            }
            for (int i = p0 - 1; i >= 0; --i) {
                double s = g0[i];
                for (int k = i + 1; k < p0; ++k) s -= H0[(size_t)k * p0 + i] * g0[k];
                g0[i] = s / H0[(size_t)i * p0 + i];
            }
        }
        for (int d = 0; d < D; ++d) {
            const double* xd = X + (size_t)d * p;
            double fit0 = 0.0;
            for (int i = 0; i < p0; ++i) fit0 += xd[i] * g0[i];
            const double res = y1[d] - fit0;
            const double ub2 = std::max(w_fwl[d], 0.0) * res * res;
            tot += ub2;
            s2_sum += ub2 * ub2;
        }
    }
    if (tot <= 1e-18) return 1.0;
    const double sum_s2 = s2_sum / (tot * tot);
    const double one_minus_h = std::max(1.0 - sum_s2, 1e-6);
    const double unif = 1.0 - 1.0 / (double)D;
    double sc = unif / one_minus_h;
    if (sc < 1.0) sc = 1.0;
    else if (sc > 1e6) sc = 1e6;
    return sc;
}

namespace law {
struct Robust {
    int D, p, q;
    int64_t G, span;
    const double *C, *LL, *X, *beta, *E, *off, *pc, *wt;
    const PairTable* table;
    const int64_t* at;
    Node* node;
    double *R, *nu;
    uint8_t* ok;
    double* fwl;
};

// The arithmetic of the finite Laplace iteration is unchanged. The
// warm starts of the mean/variance fit are not this iteration's starts.
static inline double score_weight(double c, double eta, double phi, double* score, double* m_out = nullptr) {
    const double m = law::vexp(std::min(eta, 40.0));
    if (m_out) *m_out = m;
    double mu = m;
    if (phi > 1e-12) {
        const double ip = 1.0 / phi;
        const double ipm = std::max(ip + m, 1e-30);
        const double u_init = (c == 0.0) ? (-m / std::max(ipm - 0.5 * m * m / ipm, 1e-30)) : ((c - m) / ipm);
        double u = std::clamp(u_init, -10.0, 10.0);
        for (int it = 0; it < 6; ++it) {
            const double em = m * law::vexp(std::clamp(u, -20.0, 20.0));
            const double step = std::clamp((u * ip + em - c) / std::max(ip + em, 1e-30), -2.0, 2.0);
            u -= step;
            if (std::fabs(step) < 1e-11) break;
        }
        mu = m * law::vexp(std::clamp(u, -20.0, 20.0));
        *score = u * ip;
    } else *score = c - m;
    return mu / (1.0 + phi * mu);
}

LAW_SIMD void score_weight_simd(const double* c_v, const double* eta_v, const double* phi_v, double* w_v, double* s_v, double* m_v) {
    const V c = get(c_v), phi = get(phi_v);
    const V m = vexp(lesser(get(eta_v), all(40.0)));
    if (m_v) put(m_v, m);
    const M has_phi = less(all(1e-12), phi);
    const V ip = pick(has_phi, 1.0 / larger(phi, all(1e-300)), all(0.0));
    const V ipm = larger(ip + m, all(1e-30));
    const V u0_z = -m / larger(ipm - 0.5 * m * m / ipm, all(1e-30));
    V u = within(pick(less(all(0.0), c), (c - m) / ipm, u0_z), -10.0, 10.0);
    for (int it = 0; it < 6; ++it) {
        const V em = m * vexp(within(u, -20.0, 20.0));
        const V step = within((u * ip + em - c) / larger(ip + em, all(1e-30)), -2.0, 2.0);
        u = pick(has_phi, u - step, u);
        if (sum(pick(has_phi, pick(less(all(1e-11), vabs(step)), all(1.0), all(0.0)), all(0.0))) == 0.0) break;
    }
    const V mu = pick(has_phi, m * vexp(within(u, -20.0, 20.0)), m);
    put(s_v, pick(has_phi, u * ip, c - m));
    put(w_v, mu / (1.0 + phi * mu));
}

struct RobustWork {
    std::vector<double> I, F, M, FM, w, s, h;
    std::vector<double> fwl_w, fwl_y1, fwl_H0, fwl_rhs, fwl_g0;
    explicit RobustWork(int D, int p, int q, bool need_fwl)
        : I((size_t)p * p), F(I.size()), M(I.size()), FM(I.size()), w(D), s(D), h(D),
          fwl_w(need_fwl ? D : 0), fwl_y1(need_fwl ? D : 0),
          fwl_H0(need_fwl ? (size_t)std::max(p - q, 1) * std::max(p - q, 1) : 0),
          fwl_rhs(need_fwl ? std::max(p - q, 1) : 0),
          fwl_g0(need_fwl ? std::max(p - q, 1) : 0) {}
    static inline void outer(double* A, int p, const double* x, double weight) {
        for (int i = 0; i < p; ++i) {
            const double y = weight * x[i];
            for (int j = 0; j <= i; ++j) A[(size_t)i * p + j] += y * x[j];
        }
    }
    bool inverse(int p) {
        for (int i = 0; i < p; ++i) {
            double& d = I[(size_t)i * p + i];
            d += std::max(1e-10, 1e-12 * d);
        }
        return invert_sym_pd(p, I.data(), F.data());  // reads the lower half
    }
    double leverage(int p, const double* x, double weight) const {
        double z = 0.;
        for (int i = 0; i < p; ++i) {
            const double* r = F.data() + (size_t)i * p;
            double off = 0.;
            for (int j = 0; j < i; ++j) off += r[j] * x[j];
            z += x[i] * (r[i] * x[i] + 2. * off);
        }
        return std::clamp(weight * z, 0., 1.);
    }
    double contrast(int p, int q, const double* x) const {
        double a = 0.;
        for (int i = p - q; i < p; ++i) {
            const double* r = F.data() + (size_t)i * p;
            double b = 0.;
            for (int j = 0; j < p; ++j) b += r[j] * x[j];
            a += b * b;
        }
        return a;
    }
    double trace_square(int p) {
        for (int i = 0; i < p; ++i) for (int j = 0; j < i; ++j) M[(size_t)j * p + i] = M[(size_t)i * p + j];
        for (int i = 0; i < p; ++i) for (int j = 0; j < p; ++j) {
            double y = 0.;
            for (int k = 0; k < p; ++k) y += F[(size_t)i * p + k] * M[(size_t)k * p + j];
            FM[(size_t)i * p + j] = y;
        }
        double t = 0.;
        for (int i = 0; i < p; ++i) for (int j = 0; j < p; ++j) t += FM[(size_t)i * p + j] * FM[(size_t)j * p + i];
        return t;
    }
};

template<bool paired, bool finished> struct RobustGene {
    const Robust& r;
    const int64_t g, column;
    const PairColumn* pairs;
    const int rows;
    double* saved;
    double* h;
    double* a;
    RobustGene(const Robust& rr, int64_t gene) : r(rr), g(gene), column(r.at ? r.at[g] : g),
        pairs(paired ? (finished ? r.node->pairs[g].data : &(*r.table)[column]) : nullptr),
        rows(paired ? (int)pairs->size() : r.D),
        saved(finished ? (paired ? r.node->pairs[g].u : &r.node->u[(size_t)g * r.D]) : nullptr),
        h(finished && !paired ? &r.node->c[r.node->at(g / W) + g % W] : nullptr),
        a(finished && !paired && !r.node->pc.empty() ? &r.node->pc[(size_t)g * r.D] : nullptr) {}
    int donor(int j) const { return paired ? (*pairs)[j].donor : j; }
    // Measured zeros have finite exposure and are not skipped. Raw powers,
    // offsets and cell variances have different rounding from Node's predictors.
    double measure(int j, int d, const double* x, double* s, RobustWork* b_fwl) const {
        const size_t at = (size_t)d * r.span + column;
        const double* b = r.beta + (size_t)g * r.p;
        double eta = r.LL[d];
        for (int t = 0; t < r.p; ++t) eta += x[t] * b[t];
        double y, extra;
        if constexpr (paired) {
            const auto& z = (*pairs)[j];
            eta += z.log_mean; extra = z.cell; y = even_count(z.count);
        } else {
            if (r.off) eta += r.off[at];
            extra = r.pc ? r.pc[at] : (a ? a[d] : 0.);
            // Until this whole gene has been read, h points to its packed
            // *counts*. No write below may cross into another lane.
            y = finished ? h[(size_t)d * W] : r.C[at];
        }
        const double phi = std::max(r.E[g] + extra, 0.);
        double mu0 = 0.0;
        double w = score_weight(y, eta, phi, s, &mu0);
        if (r.wt) { w *= r.wt[at]; *s *= r.wt[at]; }
        if constexpr (!paired) {
            if (b_fwl && r.fwl) {
                double fw = mu0 / (1.0 + phi * mu0);
                if (r.wt) fw *= r.wt[at];
                b_fwl->fwl_w[d] = fw;
                double y1 = 0.0;
                for (int c = r.p - r.q; c < r.p; ++c) y1 += x[c] * b[c];
                b_fwl->fwl_y1[d] = y1;
            }
        }
        return w;
    }
    template<bool second> bool prepare(RobustWork& b) const {
        std::fill(b.I.begin(), b.I.end(), 0.);
        if constexpr (finished && second) {
            for (int j = 0; j < rows; ++j) {
                const int d = donor(j);
                const double* x = r.X + (size_t)d * r.p;
                b.w[j] = saved[j];
                b.outer(b.I.data(), r.p, x, b.w[j]);
            }
        } else {
            const double* beta = r.beta + (size_t)g * r.p;
            const double Eg = r.E[g];
            int j = 0;
            alignas(64) double c_v[W], eta_v[W], phi_v[W], w_v[W], s_v[W], m_v[W], wt_v[W];
            for (; j + W <= rows; j += W) {
                for (int u = 0; u < W; ++u) {
                    const int jj = j + u, d = donor(jj);
                    const double* x = r.X + (size_t)d * r.p;
                    const size_t at = (size_t)d * r.span + column;
                    double eta = r.LL[d];
                    for (int t = 0; t < r.p; ++t) eta += x[t] * beta[t];
                    double extra;
                    if constexpr (paired) {
                        const auto& z = (*pairs)[jj];
                        eta += z.log_mean; extra = z.cell; c_v[u] = even_count(z.count);
                    } else {
                        if (r.off) eta += r.off[at];
                        extra = r.pc ? r.pc[at] : (a ? a[d] : 0.);
                        c_v[u] = finished ? h[(size_t)d * W] : r.C[at];
                    }
                    eta_v[u] = eta; phi_v[u] = std::max(Eg + extra, 0.); wt_v[u] = r.wt ? r.wt[at] : 1.0;
                }
                const bool need_m = (!paired) && (!second) && (r.fwl != nullptr);
                score_weight_simd(c_v, eta_v, phi_v, w_v, s_v, need_m ? m_v : nullptr);
                for (int u = 0; u < W; ++u) {
                    const int jj = j + u, d = donor(jj);
                    const double* x = r.X + (size_t)d * r.p;
                    const double w = w_v[u] * wt_v[u], sv = s_v[u] * wt_v[u];
                    b.w[jj] = w; b.s[jj] = sv;
                    if constexpr (finished) saved[jj] = w;
                    if constexpr (!paired && !second) {
                        if (r.fwl) {
                            const double mu0 = m_v[u];
                            b.fwl_w[d] = (mu0 / (1.0 + phi_v[u] * mu0)) * wt_v[u];
                            double y1 = 0.0;
                            for (int c = r.p - r.q; c < r.p; ++c) y1 += x[c] * beta[c];
                            b.fwl_y1[d] = y1;
                        }
                    }
                    b.outer(b.I.data(), r.p, x, w);
                }
            }
            for (; j < rows; ++j) {
                const int d = donor(j);
                const double* x = r.X + (size_t)d * r.p;
                b.w[j] = measure(j, d, x, &b.s[j], second ? nullptr : &b);
                if constexpr (finished) saved[j] = b.w[j];
                b.outer(b.I.data(), r.p, x, b.w[j]);
            }
        }
        if constexpr (!paired && !second) {
            if (r.fwl) {
                r.fwl[g] = compute_fwl_scale_gene(
                    r.D, r.p, r.q, r.X, b.fwl_w.data(), b.fwl_y1.data(),
                    b.fwl_H0, b.fwl_rhs, b.fwl_g0
                );
            }
        }
        return b.inverse(r.p);
    }
    void first(RobustWork& b, double* votes, int64_t* counts, double* f_save) const {
        r.R[g] = 1.; r.ok[g] = 0;
        if (!prepare<false>(b)) return;
        if (f_save) std::copy_n(b.F.data(), (size_t)r.p * (size_t)r.p, f_save);
        const int p = r.p, q = r.q;
        double model = 0., seen = 0., robust = 0.;
        for (int i = p - q; i < p; ++i) model += b.F[(size_t)i * p + i];
        if (model <= 1e-15) return;
        for (int j = 0; j < rows; ++j) {
            const int d = donor(j);
            const double* x = r.X + (size_t)d * p;
            const double w = b.w[j], s = b.s[j], hd = b.h[j] = b.leverage(p, x, w);
            const double left = 1. - hd, z = b.contrast(p, q, x);
            if constexpr (finished && !paired) {
                h[(size_t)d * W] = hd;
                if (a) a[d] = left > 1e-4 ? (z / left) * w : 0.;
            }
            if (left > 1e-4) { seen += z * w; robust += z * s * s / left; }
        }
        if (seen / model <= 0.85) return;
        r.R[g] = robust / model; r.ok[g] = 1;
        for (int j = 0; j < rows; ++j) {
            const double left = 1. - b.h[j];
            if (b.w[j] > 1e-12 && left > 1e-4) {
                const int d = donor(j);
                votes[d] += std::min((b.s[j] * b.s[j]) / std::max(b.w[j] * left, 1e-300), 100.);
                ++counts[d];
            }
        }
    }
    // After all donor scales are known, the trace square needs F again.
    // Copy it back where the first pass saved it (p * p <= D, so the copies stay below one G-by-D array); otherwise recreate it from w.
    void last(RobustWork& b, const double* scale, const double* f_save) const {
        const int p = r.p;
        const double maximum = (double)std::max(r.D - p, 1);
        r.nu[g] = maximum;
        if (!r.ok[g]) return;
        if constexpr (finished) {
            if (f_save) {
                std::copy_n(f_save, (size_t)p * (size_t)p, b.F.data());
                for (int j = 0; j < rows; ++j) b.w[j] = saved[j];
            } else if (!prepare<true>(b)) return;
        } else {
            if (!prepare<true>(b)) return;
        }
        std::fill(b.M.begin(), b.M.end(), 0.);
        double tr = 0., diag = 0.;
        for (int j = 0; j < rows; ++j) {
            const int d = donor(j);
            const double* x = r.X + (size_t)d * p;
            const double w = b.w[j], hd = h ? h[(size_t)d * W] : b.leverage(p, x, w), left = 1. - hd;
            const double z = a ? a[d] : (left > 1e-4 ? (b.contrast(p, r.q, x) / left) * w : 0.);
            const double t = z * scale[d];
            tr += t * left; diag += t * t * (1. - 2. * hd);
            b.outer(b.M.data(), p, x, t * w);
        }
        const double square = std::max(diag + b.trace_square(p), 1e-300);
        r.nu[g] = std::clamp((tr * tr) / square, 1., maximum);
    }
};

template<bool paired, bool finished> static void robust(const Robust& r) {
    const int D = r.D;
    const int64_t G = r.G, blocks = std::min<int64_t>(G, 64);
    const bool need_fwl = (!paired) && (r.fwl != nullptr);
    const size_t pp = (size_t)r.p * (size_t)r.p;
    const bool cache_f = finished && (pp <= (size_t)D);
    std::vector<double> f_cache(cache_f ? (size_t)G * pp : 0);
    std::vector<double> scale(D), votes((size_t)blocks * D, 0.);
    std::vector<int64_t> counts((size_t)blocks * D, 0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const ThreadNoSubnormals guard;
        RobustWork b(D, r.p, r.q, need_fwl);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < blocks; ++t) {
            for (int64_t g = t * G / blocks; g < (t + 1) * G / blocks; ++g)
                RobustGene<paired, finished>(r, g).first(b, votes.data() + t * D, counts.data() + t * D, cache_f ? &f_cache[(size_t)g * pp] : nullptr);
        }
    }
#else
    {
        std::atomic<int64_t> next_blk{0};
        law_mt::run_workers(blocks, 1, [&](int, int, auto&&) {
            const ThreadNoSubnormals guard;
            RobustWork b(D, r.p, r.q, need_fwl);
            while (true) {
                const int64_t t = next_blk.fetch_add(1, std::memory_order_relaxed);
                if (t >= blocks) break;
                for (int64_t g = t * G / blocks; g < (t + 1) * G / blocks; ++g)
                    RobustGene<paired, finished>(r, g).first(b, votes.data() + t * D, counts.data() + t * D, cache_f ? &f_cache[(size_t)g * pp] : nullptr);
            }
        });
    }
#endif
    for (int d = 0; d < D; ++d) {
        double sum = 0.; int64_t count = 0;
        for (int64_t t = 0; t < blocks; ++t) { sum += votes[t * D + d]; count += counts[t * D + d]; }
        const double z = count > 0 ? sum / (double)count : 1.;
        scale[d] = (std::isfinite(z) && z > 1e-4) ? z : 1.;
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(iso_rt::active_workers())
    {
        const ThreadNoSubnormals guard;
        RobustWork b(D, r.p, r.q, false);
        #pragma omp for schedule(static)
        for (int64_t g = 0; g < G; ++g) RobustGene<paired, finished>(r, g).last(b, scale.data(), cache_f ? &f_cache[(size_t)g * pp] : nullptr);
    }
#else
    law_mt::run_workers(G, 1, [&](int tid, int nt, auto&&) {
        const ThreadNoSubnormals guard;
        RobustWork b(D, r.p, r.q, false);
        const int64_t g0 = ((int64_t)tid * G) / nt, g1 = ((int64_t)(tid + 1) * G) / nt;
        for (int64_t g = g0; g < g1; ++g) RobustGene<paired, finished>(r, g).last(b, scale.data(), cache_f ? &f_cache[(size_t)g * pp] : nullptr);
    });
#endif
}
}  // namespace law

// Gives buffers that no fit is using back to the system. Changes no result. Where a sanitizer owns malloc, the arenas of glibc were never set up and must not be trimmed.
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ISOCLINE_ASAN 1
#endif
#endif
#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(ISOCLINE_ASAN)
#define ISOCLINE_TRIM 1
extern "C" int malloc_trim(size_t) noexcept;
#endif
extern "C" ISOCLINE_API void law_arena_trim_c() {
    law::arena_trim_internal();
#ifdef ISOCLINE_TRIM
    static std::mutex one_at_a_time;
    std::lock_guard<std::mutex> lk(one_at_a_time);
    (void)malloc_trim(0);
#endif
}

// A view into private scratch, only between the last fit and final calibration.
// The caller can expand unrounded log(1 + rho * psi) straight into it, G by D.
extern "C" ISOCLINE_API double* law_final_cells_c(void* ptr) {
    auto& n = *static_cast<law::Node*>(ptr);
    { std::vector<law::GWBlock>().swap(n.gw_blocks); n.gw_valid = false; }
    { std::vector<law::Look>().swap(n.look_cache); n.look_valid = false; }
    if (n.pc.empty() && !n.psi_g.empty()) {
        try { n.pc.make(std::max<size_t>((size_t)n.G * n.D, n.size())); } catch (const std::bad_alloc&) { return nullptr; }
    }
    return n.pc.empty() ? nullptr : &n.pc[0];
}

// Consumes the private fit state. Its only subsequent operation is close.
extern "C" ISOCLINE_API void law_final_cr2_c(void* ptr, int64_t span, const int64_t* at,
    const double* LL, const double* coef, const double* E, const double* off, const double* pc, const double* wt,
    double* R, double* nu, uint8_t* ok, double* fwl_out) {
    auto& n = *static_cast<law::Node*>(ptr);
    { std::vector<law::GWBlock>().swap(n.gw_blocks); n.gw_valid = false; }
    { std::vector<law::Look>().swap(n.look_cache); n.look_valid = false; }
    const law::Robust r{n.D, n.p, n.q, n.G, span, nullptr, LL, n.X.data(), coef, E, off, pc, wt, nullptr, at, &n, R, nu, ok, fwl_out};
    if (n.pairs.empty()) law::robust<false, true>(r);
    else law::robust<true, true>(r);
}

extern "C" ISOCLINE_API void law_cr2_c(
    int D, int64_t G, int p, int q,
    const double* C_mat, const double* LL, const double* X, const double* coef, const double* E_vec,
    const double* off, const double* pc, const double* wt,
    double* R_out, double* nu_out, uint8_t* ok_out, double* fwl_out
) {
    law::robust<false, false>({D, p, q, G, G, C_mat, LL, X, coef, E_vec, off, pc, wt, nullptr, nullptr, nullptr, R_out, nu_out, ok_out, fwl_out});
}

extern "C" ISOCLINE_API void law_pair_cr2_c(int D, int64_t G, int p, int q, const void* table, const int64_t* at,
    const double* LL, const double* X, const double* coef, const double* E_vec, double* R_out, double* nu_out, uint8_t* ok_out) {
    law::robust<true, false>({D, p, q, G, G, nullptr, LL, X, coef, E_vec, nullptr, nullptr, nullptr,
                            static_cast<const law::PairTable*>(table), at, nullptr, R_out, nu_out, ok_out, nullptr});
}

// =========================================================================
// ISO-P0-04 Backed RowWindows (v1.1.0): Streaming compact uint8/uint16 page
//   leave-one-cell-out integrated PGF accumulator (0 Python decompression,
//   0 extra RAM — restores 2.2x+ backed_1100k speedup at 2.9 GiB!).
// =========================================================================
extern "C" ISOCLINE_API void iso_pages_pgf_integral_c(
    int64_t nr, int64_t G, int D, int target_k,
    const int32_t* donor_sl, const int32_t* state_sl, const double* ell_sl,
    const int64_t* ptr, const uint16_t* ix, const uint8_t* vals,
    const double* inv_mean_d, const double* t_d, const double* u_d,
    const double* C_k, const double* y2_k,
    double* d_out, double* b_out, double* a_out, double* sub_m0_out, uint8_t* has_unit_out
) {
    if (nr <= 0 || D <= 0) return;
    std::vector<int64_t> counts((size_t)D + 1, 0);
    for (int64_t r = 0; r < nr; ++r) {
        if (state_sl[r] == target_k && ell_sl[r] > 0.0) {
            const int d = donor_sl[r];
            if (d >= 0 && d < D && inv_mean_d[d] > 0.0) ++counts[(size_t)d + 1];
        }
    }
    for (int d = 0; d < D; ++d) counts[(size_t)d + 1] += counts[(size_t)d];
    const int64_t total_keep = counts[(size_t)D];
    if (total_keep == 0) return;
    std::vector<int64_t> cur = counts;
    std::vector<int32_t> bucket_rows((size_t)total_keep);
    for (int64_t r = 0; r < nr; ++r) {
        if (state_sl[r] == target_k && ell_sl[r] > 0.0) {
            const int d = donor_sl[r];
            if (d >= 0 && d < D && inv_mean_d[d] > 0.0) bucket_rows[(size_t)cur[(size_t)d]++] = (int32_t)r;
        }
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int d = 0; d < D; ++d) {
        const int64_t lo = counts[(size_t)d], hi = counts[(size_t)d + 1];
        if (hi <= lo) continue;
        const double inv_m = inv_mean_d[d], td = t_d[d], ud = u_d[d];
        const double* s_row = C_k + (size_t)d * G;
        const double* z_row = y2_k + (size_t)d * G;
        double* dg = d_out + (size_t)d * G;
        double* bg = b_out + (size_t)d * G;
        double* ag = a_out + (size_t)d * G;
        double* sm = sub_m0_out + (size_t)d * G;
        uint8_t uflag = has_unit_out[d];
        for (int64_t i = lo; i < hi; ++i) {
            const int32_t row = bucket_rows[(size_t)i];
            const double rv = ell_sl[row] * inv_m;
            const double R = td - rv, U = ud - rv * rv, P = R * R - U;
            const double rRU = rv * R * U;
            const int64_t p0 = ptr[row], p1 = ptr[row + 1];
            for (int64_t p = p0; p < p1; ++p) {
                const double y = (double)vals[p];
                if (y <= 0.0) continue;
                if (y < 2.0) uflag = 1;
                const int64_t col = (int64_t)ix[p];
                sm[col] += rRU;
                const double S = s_row[col] - y;
                const double T = z_row[col] - y * y;
                const double SS_T = S * S - T;
                const double A = S * P * U;
                const double B = SS_T * R * U;
                const double Dv = ((T - S) * P - SS_T * U) * R;
                const double H = S * P * R;
                const double inv1 = 1.0 / (1.0 + y);
                const double d2 = 2.0 * inv1 / (2.0 + y);
                dg[col] += rv * inv1 * B - A - rv * inv1 * Dv;
                bg[col] += 2.0 * inv1 * (rv * H - A) - rv * d2 * Dv;
                ag[col] += d2 * (2.0 * rv * H - A);
            }
        }
        has_unit_out[d] = uflag;
    }
}

// Ordered count transport. A level sum is gathered once as an unsigned
// 32-bit integer when it is exact. Higher moments return one
// double-precision state; the cell order is unchanged within each donor.
namespace cell_index {
using I = int64_t;
using U = uint32_t;

template <class Value, class Col>
int lengths(I n, I G, const I* p, const Col* col, const Value* data, double* ell) {
    int supported = 1;
    #pragma omp parallel for schedule(static) reduction(&:supported) num_threads(iso_rt::active_workers())
    for (I r = 0; r < n; ++r) {
        double u = 0.0;
        for (I t = p[r]; t < p[r + 1]; ++t) {
            const double v = data[t];
            if (col[t] < 0 || (I)col[t] >= G || !(v >= 0.0 && v <= UINT32_MAX && v == std::floor(v))) supported = 0;
            u += v;
        }
        ell[r] = u;
        if (!(u <= UINT32_MAX)) supported = 0;
    }
    return supported;
}

template <class Value, class Col>
int gather(I n, I G, I K, I D, I chunk, const I* p, const Col* col, const Value* data,
        const I* index, const I* rows, double* ell, U* C, double* L, double* S2, double* S3, I* count) {
    if (!lengths(n, G, p, col, data, ell)) return 0;
    // The donor's entire mass bounds any count after moving all of that
    // donor's cells into one state. A running sum still fits exactly when the
    // first donor crosses UINT32_MAX: at most two such increments.
    for (I d = 0; d < D; ++d) {
        double total = 0.0;
        for (I b = d; b < K * D; b += D) {
            for (I t = index[b]; t < index[b+1]; ++t) {
                total += ell[rows[t]];
                if (total > UINT32_MAX) return 0;
            }
        }
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (I k = 0; k < K*D; ++k) {
        U* dest = C ? C + k*G : nullptr;
        if (dest) std::fill_n(dest, G, U(0));
        double l = 0.0, a = 0.0, b = 0.0, Lk = 0.0, Ak = 0.0, Bk = 0.0;
        I tile = -1;
        for (I t = index[k]; t < index[k+1]; ++t) {
            const I row = rows[t], block = row/chunk;
            if (block != tile) {
                Lk += l; Ak += a; Bk += b;
                l = a = b = 0.0; tile = block;
            }
            const double e = ell[row];
            l += e; a += e * e; b += e * e * e;
            if (dest) for (I s = p[row]; s < p[row+1]; ++s) dest[col[s]] += (U)data[s];
        }
        L[k] = Lk + l; S2[k] = Ak + a; S3[k] = Bk + b;
        count[k] = index[k+1] - index[k];
    }
    return 1;
}

template <class Value, class Col>
void moment(I D, I G, const I* p, const Col* col, const Value* data, const I* index, const I* rows,
        const double* ell, double* y2, double* yl) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (I d = 0; d < D; ++d) {
        double *a = y2 + d * G, *b = yl + d * G;
        std::fill_n(a, G, 0.0); std::fill_n(b, G, 0.0);
        for (I t = index[d]; t < index[d+1]; ++t) {
            const I row = rows[t];const double e = ell[row];
            for (I s = p[row]; s < p[row+1]; ++s) {
                const I j = col[s]; const double v = data[s];
                a[j] += v*v; b[j] += v*e;
            }
        }
    }
#else
    law_mt::run_chunks(D, 1, [&](int64_t _mt_lo, int64_t _mt_hi) {
        for (I d = _mt_lo; d < _mt_hi; ++d) {
            double *a = y2 + d * G, *b = yl + d * G;
            std::fill_n(a, G, 0.0); std::fill_n(b, G, 0.0);
            for (I t = index[d]; t < index[d+1]; ++t) {
                const I row = rows[t]; const double e = ell[row];
                for (I s = p[row]; s < p[row+1]; ++s) {
                    const I j = col[s]; const double v = data[s];
                    a[j] += v*v; b[j] += v*e;
                }
            }
        }
    });
#endif
}

template <class F>
int with_arrays(const void* data, int value_bytes, const void* col, int index_bytes, F f) {
    if (value_bytes == 4 && index_bytes == 4) return f((const float*)data, (const int32_t*)col);
    if (value_bytes == 4 && index_bytes == 8) return f((const float*)data, (const I*)col);
    if (value_bytes == 8 && index_bytes == 4) return f((const double*)data, (const int32_t*)col);
    if (value_bytes == 8 && index_bytes == 8) return f((const double*)data, (const I*)col);
    return -1;
}
} // namespace cell_index

extern "C" ISOCLINE_API int law_cells_index_c(int64_t n, int64_t K, int64_t D,
        const int64_t* d, const int64_t* s, int64_t* index, int64_t* rows) {
    using I=cell_index::I;
    std::fill_n(index, K*D+1, I(0));
    for (I i = 0; i < n; ++i) if (s[i] >= 0) {
        if (s[i] >= K || d[i] < 0 || d[i] >= D) return -1;
        ++index[s[i]*D+d[i]+1];
    }
    for (I k = 1; k <= K*D; ++k) index[k] += index[k-1];
    for (I i = 0; i < n; ++i) if (s[i] >= 0) rows[index[s[i]*D + d[i]]++] = i;
    for (I k = K*D; k > 0; --k) index[k] = index[k-1];
    index[0]=0;
    return 0;
}

extern "C" ISOCLINE_API int law_cells_gather_c(int64_t n, int64_t G, int64_t K, int64_t D, int64_t chunk,
        const int64_t* p, const void* col, int ic, const void* data, int vc,
        const int64_t* index, const int64_t* rows, double* ell, uint32_t* C, double* L, double* S2, double* S3, int64_t* count) {
    return cell_index::with_arrays(data, vc, col, ic, [&](auto y, auto j) {
        return cell_index::gather(n, G, K, D, chunk, p, j, y, index, rows, ell, C, L, S2, S3, count);
    });
}

extern "C" ISOCLINE_API int law_cells_moment_c(int64_t D, int64_t G, const int64_t* p, const void* col, int ic,
        const void* data, int vc, const int64_t* index, const int64_t* rows, const double* ell, double* y2, double* yl) {
    return cell_index::with_arrays(data, vc, col, ic, [&](auto y, auto j) {
        cell_index::moment(D, G, p, j, y, index, rows, ell, y2, yl);return 0;
    });
}



// Exact streaming state counts & mathematically certified donor-profile comparisons
// (zero approximations, strict OpenMP 2.0 + std::thread law_mt dual parity, MSVC-safe).
struct CellSlabs {
    const double* mass;
    std::function<void(int, uint32_t*)> load;
};

namespace held {
using I = int64_t;
static constexpr int kBox = (std::numeric_limits<double>::max_exponent - 1) / 6;
static inline bool inside_box(double x) {
    return x >= std::ldexp(1.0, -kBox) && x <= std::ldexp(1.0, kBox);
}

template <class Fn>
static void each(I n, bool dynamic_sched, Fn&& fn) {
    if (n <= 0) return;
#ifdef _OPENMP
    if (dynamic_sched) {
        #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
        for (I i = 0; i < n; ++i) fn(i);
    } else {
        #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
        for (I i = 0; i < n; ++i) fn(i);
    }
#else
    const I grain = dynamic_sched ? 1 : std::max<I>(1, n / std::max(law_mt::workers(), 1));
    law_mt::run_chunks(n, grain, [&](I b0, I b1) {
        for (I i = b0; i < b1; ++i) fn(i);
    });
#endif
}

struct Input {
    int K, D;
    I width, G;
    const I* gene;
    const double* whole;
    const double* size;
    const double* prior;
    const CellSlabs* cells;
    double on(int d, int k) const { return cells->mass[I(k)*D+d]; }
    const double* global(int k) const { return whole+I(k)*width; }
    double inverse(int d, int k) const { return 1.0/(size[k]-on(d,k)+double(G)); }
};
struct Counts {
    std::vector<uint32_t> rows;
    std::vector<double> shift, scratch;
    explicit Counts(const Input& t) : rows(size_t(t.K)*t.width), shift(t.G), scratch(t.G) {}
    const uint32_t* row(const Input& t,int k) const { return rows.data()+I(k)*t.width; }
    bool load(const Input& t, int d) {
        double sum=0.0;
        for (int k=0;k<t.K;++k) sum+=t.on(d,k);
        if (sum<=0.0) return false;
        t.cells->load(d, rows.data());
        const double scale=1.0/(sum+double(t.G));
        std::fill(shift.begin(),shift.end(),0.0);
        std::fill(scratch.begin(),scratch.end(),0.0);
        for (int k=0;k<t.K;++k) if (t.on(d,k)>0.) {
            const double w=t.on(d,k)/sum, v=t.inverse(d,k);
            const auto* c=row(t,k); const double* x=t.global(k);
            for (I g=0;g<t.G;++g) {
                const double n=double(c[t.gene[g]]);
                shift[g]+=n;
                scratch[g]+=w*(x[g]-n+t.prior[g])*v;
            }
        }
        for (I g=0;g<t.G;++g) shift[g]=(shift[g]+t.prior[g])*scale/std::max(scratch[g],1e-300);
        return true;
    }
    double weights(const Input& t, int d, int k) {
        const auto* c=row(t,k); const double* x=t.global(k);
        const double v=t.inverse(d,k);
        double sum=0.0;
        for (I g=0;g<t.G;++g) {
            const double y=(x[g]-double(c[t.gene[g]])+t.prior[g])*v*shift[g];
            scratch[g]=y; sum+=y;
        }
        return sum;
    }
};

struct Dictionary {
    I span;
    std::vector<double> table, top, other;
    std::vector<int> leader;
    explicit Dictionary(const Input& t) : span((I(t.K)+law::W-1)/law::W*law::W),
        table(size_t(t.G)*span), top(t.G), other(t.G), leader(t.G) {
        each(t.G, false, [&](I g) {
            double best=-std::numeric_limits<double>::infinity(), next=best;
            int j=0;
            for (int k=0;k<t.K;++k) {
                const double x=std::log((t.global(k)[g]+t.prior[g])/(t.size[k]+double(t.G)));
                table[g*span+k]=x;
                if (x>best) { next=best; best=x; j=k; }
                else if (x>next) next=x;
            }
            leader[g]=j; top[g]=best; other[g]=next;
        });
    }
};
LAW_SIMD static void products(const Input& t, const Dictionary& L, const uint32_t* row, double* out) {
    using namespace law;
    std::fill_n(out,L.span,0.0);
    for (I g=0;g<t.G;++g) if (row[t.gene[g]]) {
        const V n=all(double(row[t.gene[g]]));
        const double* w=L.table.data()+g*L.span;
        for (I j=0;j<L.span;j+=W) put(out+j,get(out+j)+n*get(w+j));
    }
}

struct Bin { double number=0., mass=0., second=0., read=0., overlap=0.; };
struct Partition {
    static constexpr int width=2*std::numeric_limits<double>::max_exponent;
    Bin pool[width]; int used[width], count=0;
    void add(double p, double c) {
        uint64_t bits; std::memcpy(&bits,&p,sizeof(bits));
        const int key=int((bits>>52)&(width-1));
        Bin& b=pool[key];
        if (b.number==0.) used[count++]=key;
        b.number+=1.; b.mass+=p; b.second+=p*p;
        b.read+=c; b.overlap+=p*c;
    }
    void move(std::vector<Bin>& bins) {
        bins.resize(count);
        for (int i=0;i<count;++i) { Bin& b=pool[used[i]]; bins[i]=b; b=Bin{}; }
        count=0;
    }
};
struct Summary {
    std::vector<Bin> bins;
    double sum=0., off=0., own=0., coarse=0., adjust=0.;
    double floor(double t, double f) const {
        const double x=f*t/sum;
        double score=t*std::log(t/sum)+own;
        for (auto b : bins) {
            score-=b.number*std::log1p(x*(b.mass/b.number))/f;
            if (b.read>0.) score-=b.read*std::log1p(x*(b.overlap/b.read));
        }
        return score;
    }
    double penalty(double t, double f) const {
        const double x=f*t/sum;
        double loss=0.;
        for (auto b : bins) {
            const double y=x*(b.second/b.mass);
            loss+=b.mass*(std::log1p(y)/y);
        }
        return loss/sum;
    }
};
static double ceiling(double t, double f, double dot, double off, double penalty) {
    const double x=std::log(t)+dot/t+off;
    return t*(x-std::log1p(f*std::exp(x))-penalty);
}
static double error(I G) {
    constexpr double L=std::numeric_limits<double>::max_exponent;
    const double v=(double(G)+64.)*std::numeric_limits<double>::epsilon();
    return v<1. ? 64.*L*v/(1.-v) : std::numeric_limits<double>::infinity();
}

static double records(const Input& t, const Dictionary& L, Summary* all, unsigned char* safe) {
    std::vector<double> over(t.D, 0.0), square(t.D, 0.0);
    std::atomic<bool> failed{false};
    each(t.D, true, [&](I d_i) {
      try {
        const int d = static_cast<int>(d_i);
        const law::ThreadNoSubnormals guard;
        Counts a(t); Partition H;
        std::vector<double> ls(t.G);
        if (!a.load(t,d)) return;
        bool valid=true;
        for (I g=0;g<t.G;++g) ls[g]=std::log(a.shift[g]);
        double y=0., z=0.;
        for (int k=0;k<t.K;++k) {
            const double on=t.on(d,k);
            if (on<=0.) continue;
            Summary& b=all[I(d)*t.K+k];
            const auto* v=a.row(t,k);
            b.sum=a.weights(t,d,k);
            b.off=std::log((t.size[k]+double(t.G))*t.inverse(d,k)/b.sum);
            const double scale=on/std::max(b.sum,1e-300);
            double low=std::numeric_limits<double>::infinity(),high=0.;
            for (I g=0;g<t.G;++g) {
                const double c=double(v[t.gene[g]]), w=a.scratch[g], m=w*scale;
                y+=(c-m)*(c-m)-m;
                z+=m*m;
                H.add(w,c);
                low=std::min(low,w); high=std::max(high,w);
                if (c>0.) {
                    b.own+=c*std::log(w);
                    b.adjust+=c*ls[g];
                    b.coarse+=c*(k==L.leader[g]? L.other[g]:L.top[g]);
                }
            }
            H.move(b.bins);
            valid=valid && inside_box(low) && inside_box(high)
                && inside_box(b.sum) && inside_box(low/b.sum)
                && std::isfinite(b.off+b.own+b.adjust+b.coarse);
        }
        over[d]=y; square[d]=z; safe[d]=valid;
      } catch (...) { failed.store(true); }
    });
    if (failed.load()) throw std::bad_alloc();
    double y=0., z=0.;
    for (int d=0;d<t.D;++d) { y+=over[d]; z+=square[d]; }
    return std::max(y/std::max(z,1e-300),1e-9);
}

static void decide(const Input& t, I* to, double* trace, double* work) {
    const Dictionary L(t);
    std::vector<Summary> records_(size_t(t.D)*t.K);
    std::vector<unsigned char> safe(t.D, 0);
    const double f=records(t,L,records_.data(),safe.data());
    const double eps=error(t.G);
    const double inf=std::numeric_limits<double>::infinity();
    std::atomic<bool> failed{false};
    I possible=0, removed=0, rows=0, refine=0;
    std::mutex merge;
    each(t.D, true, [&](I d_i) {
      try {
        const int d = static_cast<int>(d_i);
        const law::ThreadNoSubnormals guard;
        std::unique_ptr<Counts> c;
        std::vector<double> dots(L.span), n(t.G), best(t.K);
        std::vector<std::vector<int>> test(t.K);
        std::vector<int> active;
        I n_all=0, discarded=0, n_rows=0, n_refine=0;
        Summary* row=records_.data()+I(d)*t.K;
        I* dest=to+I(d)*t.K;
        const auto mass=[&](int k) { return t.on(d,k); };
        double maximum=0., off=-inf, loss=inf;
        for (int k=0;k<t.K;++k) {
            dest[k]=k;
            if (mass(k)<=0.) continue;
            active.push_back(k); test[k].clear();
            maximum=std::max(maximum,mass(k)); off=std::max(off,row[k].off);
        }
        n_rows+=I(active.size()); n_all+=I(active.size())*(I(active.size())-1);
        if (!active.empty()) {
            bool valid=safe[d] && inside_box(f) && std::isfinite(eps);
            if (valid) for (int k:active) {
                const double z=row[k].penalty(maximum,f);
                valid=valid && std::isfinite(z); loss=std::min(loss,z);
            }
            bool loaded=false;
            auto score=[&](int k, int j) {
                const auto* u=c->row(t,k);
                const double scale=1.0/std::max(c->weights(t,d,j),1e-300);
                for (I g=0;g<t.G;++g) {
                    c->scratch[g]=1.0/std::max(c->scratch[g]*scale,1e-300);
                    n[g]=double(u[t.gene[g]]);
                }
                return law::fits_profile(t.G,n.data(),c->scratch.data(),0.,mass(k),f);
            };
            for (int k:active) {
                const double m=mass(k), round=m*eps;
                const auto& r=row[k];
                const double lo=valid?r.floor(m,f)-round:-inf;
                const double hi=valid?ceiling(m,f,r.adjust+r.coarse,off,loss)+round:inf;
                const bool clear=valid && std::isfinite(hi) && std::isfinite(lo) && hi<lo;
                double* tr=trace ? trace+(I(d)*t.K+k)*t.K:nullptr;
                if (tr) tr[k]=lo;
                if (clear || active.size()==1) {
                    discarded+=I(active.size())-1;
                    if (tr) for (int j:active) if (j!=k) tr[j]=hi;
                    continue;
                }
                ++n_refine;
                if (!c) c=std::make_unique<Counts>(t);
                if (!loaded) { c->load(t,d); loaded=true; }
                if (valid) products(t,L,c->row(t,k),dots.data());
                bool exact=false;
                for (int j:active) if (j!=k) {
                    const double bound=valid?ceiling(m,f,r.adjust+dots[j],row[j].off,row[j].penalty(m,f))+round:inf;
                    if (tr) tr[j]=bound;
                    if (valid && std::isfinite(bound) && std::isfinite(lo) && bound<lo) { ++discarded; continue; }
                    if (!exact) { best[k]=score(k,k); exact=true; }
                    if (valid && std::isfinite(bound) && bound<best[k]) ++discarded;
                    else test[j].push_back(k);
                }
            }
            if (loaded) {
                for (int j:active) if (!test[j].empty()) {
                    const double scale=1.0/std::max(c->weights(t,d,j),1e-300);
                    for (I g=0;g<t.G;++g) c->scratch[g]=1.0/std::max(c->scratch[g]*scale,1e-300);
                    for (int k:test[j]) {
                        const auto* u=c->row(t,k);
                        for (I g=0;g<t.G;++g) n[g]=double(u[t.gene[g]]);
                        const double v=law::fits_profile(t.G,n.data(),c->scratch.data(),0.,mass(k),f);
                        if (std::isnan(v)) { dest[k]=k; best[k]=v; }
                        else if (v>best[k]) { best[k]=v; dest[k]=j; }
                    }
                }
            }
        }
        std::lock_guard<std::mutex> lock(merge);
        possible+=n_all; removed+=discarded; rows+=n_rows; refine+=n_refine;
      } catch (...) { failed.store(true); }
    });
    if (failed.load()) throw std::bad_alloc();
    if (work) { work[0]=double(possible); work[1]=double(removed); work[2]=double(rows); work[3]=f; work[4]=double(refine); }
}
} // namespace held

namespace cell_index {
template<class Value, class Col, class Dest>
void reduce(I first, I stop, const I* p, const Col* col, const Value* y, const I* rows, Dest* dest) {
    for (I t = first; t < stop; ++t) {
        const I i = rows[t];
        for (I e = p[i]; e < p[i+1]; ++e) dest[col[e]] += static_cast<U>(y[e]);
    }
}
} // namespace cell_index

extern "C" ISOCLINE_API int law_cells_plane_c(int64_t D, int64_t G, const int64_t* p, const void* col, int ic,
        const void* data, int vc, const int64_t* index, const int64_t* rows, uint32_t* dest) {
    return cell_index::with_arrays(data, vc, col, ic, [&](auto y, auto j) {
        held::each(D, true, [&](int64_t d) {
            auto* c = dest + d * G;
            std::fill_n(c, G, uint32_t(0));
            cell_index::reduce(index[d], index[d+1], p, j, y, rows, c);
        });
        return 0;
    });
}

extern "C" ISOCLINE_API int law_cells_destinations_c(int K, int D, int64_t width, const int64_t* p, const void* col, int ic,
        const void* data, int vc, const int64_t* index, const int64_t* rows, const double* mass,
        const uint8_t* here, int64_t* to, double* trace, double* work) {
    try {
        return cell_index::with_arrays(data, vc, col, ic, [&](auto y, auto j) {
            std::vector<double> whole(static_cast<size_t>(K) * width, 0.0);
            held::each(K, true, [&](int64_t k) {
                cell_index::reduce(index[k*D], index[(k+1)*D], p, j, y, rows, whole.data()+k*width);
            });
            std::vector<int64_t> gene;
            std::vector<double> common;
            double total = 0.0;
            for (int64_t g = 0; g < width; ++g) {
                double t = 0.0;
                for (int k = 0; k < K; ++k) t += whole[k*width+g];
                if (t > 0.0) { gene.push_back(g); common.push_back(t); total += t; }
            }
            const int64_t G=static_cast<int64_t>(gene.size());
            if (G<=0 || K<=1) {
                for (int d=0;d<D;++d) for (int k=0;k<K;++k) to[int64_t(d)*K+k]=k;
                if (work) {
                    std::fill_n(work,5,0.0);
                    for (int64_t i=0;i<int64_t(K)*D;++i) work[2]+=here[i];
                }
                return 0;
            }
            for (double& v : common) v=double(G)*(v/total);
            std::vector<double> size(K);
            held::each(K, false, [&](int64_t k) {
                double* row=whole.data()+k*width;
                double sum=0.0;
                for (int64_t g=0;g<G;++g) { row[g]=row[gene[g]]; sum+=row[g]; }
                size[k]=sum;
            });
            const CellSlabs slabs{mass, [&](int d, uint32_t* dest) {
                for (int64_t k = 0; k < K; ++k) {
                    const int64_t b = k*D+d;
                    auto* c = dest+k*width;
                    std::fill_n(c, width, uint32_t(0));
                    cell_index::reduce(index[b], index[b+1], p, j, y, rows, c);
                }
            }};
            held::decide({K,D,width,G,gene.data(),whole.data(),size.data(),common.data(),&slabs},to,trace,work);
            return 0;
        });
    } catch (const std::bad_alloc&) {
        return -2;
    } catch (...) {
        return -3;
    }
}

extern "C" ISOCLINE_API void law_contrast_order_c(int64_t G, int64_t window, int64_t levels, const double* sorted, const double* x, double* out) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(iso_rt::active_workers())
    for (int64_t j = 0; j < levels; ++j) {
#else
    law_mt::run_chunks(levels, 1, [&](int64_t _lo, int64_t _hi) {
    for (int64_t j = _lo; j < _hi; ++j) {
#endif
        const double a = x[j];
        auto term = [&](int64_t i) { return a * sorted[a < 0.0 ? G - 1 - i : i]; };
        int64_t best = 0;
        double width = std::numeric_limits<double>::infinity();
        for (int64_t i = 0; i <= G - window; ++i) {
            const double candidate = term(i + window - 1) - term(i);
            if (candidate < width) { best = i; width = candidate; }
        }
        const int64_t mid = best + window / 2;
        out[j] = 0.0 + (window % 2 ? term(mid) : (term(mid - 1) + term(mid)) / 2.0);
    }
#ifndef _OPENMP
    });
#endif
}

// =========================================================================
namespace {
template <typename IxT, typename ValT>
static inline void group_triples_typed_impl(
    int64_t n_rows, int64_t n_groups, int64_t n_genes,
    const int64_t *key, const int64_t *ptr, const IxT *cols, const ValT *vals,
    const double *depth, double *C, double *Q, double *T
) {
    if (n_rows <= 0 || n_groups <= 0 || n_genes <= 0) return;
    std::vector<int64_t> counts((size_t)n_groups, 0);
    int64_t total_valid = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        const int64_t g_id = key[r];
        if (g_id >= 0 && g_id < n_groups) { ++counts[(size_t)g_id]; ++total_valid; }
    }
    if (total_valid == 0) return;
    std::vector<int64_t> off((size_t)n_groups + 1, 0);
    for (int64_t g = 0; g < n_groups; ++g) off[(size_t)g + 1] = off[(size_t)g] + counts[(size_t)g];
    std::vector<int64_t> pos(off.begin(), off.begin() + (size_t)n_groups);
    std::vector<int64_t> rows_by_grp((size_t)total_valid);
    for (int64_t r = 0; r < n_rows; ++r) {
        const int64_t g_id = key[r];
        if (g_id >= 0 && g_id < n_groups) rows_by_grp[(size_t)pos[(size_t)g_id]++] = r;
    }
    auto do_grp = [&](int64_t g_id) {
        const int64_t r0 = off[(size_t)g_id], r1 = off[(size_t)g_id + 1];
        if (r0 == r1) return;
        const size_t base = (size_t)g_id * (size_t)n_genes;
        double *cg = C + base, *qg = Q + base, *tg = T + base;
        for (int64_t idx = r0; idx < r1; ++idx) {
            const int64_t r = rows_by_grp[(size_t)idx];
            const double ell = depth[r];
            const int64_t a = ptr[r], b = ptr[r + 1];
            for (int64_t p = a; p < b; ++p) {
                const int64_t j = (int64_t)cols[p];
                const double x = (double)vals[p];
                cg[j] += x;
                qg[j] += x * x;
                tg[j] += x * ell;
            }
        }
    };
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int64_t g_id = 0; g_id < n_groups; ++g_id) do_grp(g_id);
#else
    law_mt::run_chunks(n_groups, 1, [&](int64_t lo, int64_t hi) { for (int64_t g_id = lo; g_id < hi; ++g_id) do_grp(g_id); });
#endif
}

template <typename IxT, typename ValT>
static inline void pages_pgf_typed_impl(
    int64_t nr, int64_t G, int D, int target_k,
    const int32_t* donor_sl, const int32_t* state_sl, const double* ell_sl,
    const int64_t* ptr, const IxT* ix, const ValT* vals,
    const double* inv_mean_d, const double* t_d, const double* u_d,
    const double* C_k, const double* y2_k,
    double* d_out, double* b_out, double* a_out, double* sub_m0_out, uint8_t* has_unit_out
) {
    if (nr <= 0 || D <= 0) return;
    std::vector<int64_t> counts((size_t)D + 1, 0);
    for (int64_t r = 0; r < nr; ++r) {
        if (state_sl[r] == target_k && ell_sl[r] > 0.0) {
            const int d = donor_sl[r];
            if (d >= 0 && d < D && inv_mean_d[d] > 0.0) ++counts[(size_t)d + 1];
        }
    }
    for (int d = 0; d < D; ++d) counts[(size_t)d + 1] += counts[(size_t)d];
    const int64_t total_keep = counts[(size_t)D];
    if (total_keep == 0) return;
    std::vector<int64_t> cur = counts;
    std::vector<int32_t> bucket_rows((size_t)total_keep);
    for (int64_t r = 0; r < nr; ++r) {
        if (state_sl[r] == target_k && ell_sl[r] > 0.0) {
            const int d = donor_sl[r];
            if (d >= 0 && d < D && inv_mean_d[d] > 0.0) bucket_rows[(size_t)cur[(size_t)d]++] = (int32_t)r;
        }
    }
    auto do_donor = [&](int d) {
        const int64_t lo = counts[(size_t)d], hi = counts[(size_t)d + 1];
        if (hi <= lo) return;
        const double inv_m = inv_mean_d[d], td = t_d[d], ud = u_d[d];
        const double* s_row = C_k + (size_t)d * G;
        const double* z_row = y2_k + (size_t)d * G;
        double* dg = d_out + (size_t)d * G;
        double* bg = b_out + (size_t)d * G;
        double* ag = a_out + (size_t)d * G;
        double* sm = sub_m0_out + (size_t)d * G;
        uint8_t uflag = has_unit_out[d];
        for (int64_t i = lo; i < hi; ++i) {
            const int32_t row = bucket_rows[(size_t)i];
            const double rv = ell_sl[row] * inv_m;
            const double R = td - rv, U = ud - rv * rv, P = R * R - U;
            const double rRU = rv * R * U;
            const int64_t p0 = ptr[row], p1 = ptr[row + 1];
            for (int64_t p = p0; p < p1; ++p) {
                const double y = (double)vals[p];
                if (y <= 0.0) continue;
                if (y < 2.0) uflag = 1;
                const int64_t col = (int64_t)ix[p];
                sm[col] += rRU;
                const double S = s_row[col] - y;
                const double T = z_row[col] - y * y;
                const double SS_T = S * S - T;
                const double A = S * P * U;
                const double B = SS_T * R * U;
                const double Dv = ((T - S) * P - SS_T * U) * R;
                const double H = S * P * R;
                const double inv1 = 1.0 / (1.0 + y);
                const double d2 = 2.0 * inv1 / (2.0 + y);
                dg[col] += rv * inv1 * B - A - rv * inv1 * Dv;
                bg[col] += 2.0 * inv1 * (rv * H - A) - rv * d2 * Dv;
                ag[col] += d2 * (2.0 * rv * H - A);
            }
        }
        has_unit_out[d] = uflag;
    };
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(iso_rt::active_workers())
    for (int d = 0; d < D; ++d) do_donor(d);
#else
    law_mt::run_chunks(D, 1, [&](int64_t lo, int64_t hi) { for (int64_t d = lo; d < hi; ++d) do_donor((int)d); });
#endif
}
}  // namespace

extern "C" ISOCLINE_API int iso_group_triples_add_typed(
    int64_t n_rows, int64_t n_groups, int64_t n_genes,
    const int64_t *key, const int64_t *ptr,
    const void *cols, int idx_code, const void *vals, int val_code,
    const double *depth, double *C, double *Q, double *T
) {
#define DISPATCH_TRIPLE(IXT) \
    if (val_code == 1)       { group_triples_typed_impl(n_rows, n_groups, n_genes, key, ptr, static_cast<const IXT*>(cols), static_cast<const uint8_t*>(vals), depth, C, Q, T); return 0; } \
    else if (val_code == 2)  { group_triples_typed_impl(n_rows, n_groups, n_genes, key, ptr, static_cast<const IXT*>(cols), static_cast<const uint16_t*>(vals), depth, C, Q, T); return 0; } \
    else if (val_code == 4)  { group_triples_typed_impl(n_rows, n_groups, n_genes, key, ptr, static_cast<const IXT*>(cols), static_cast<const int32_t*>(vals), depth, C, Q, T); return 0; } \
    else if (val_code == -4) { group_triples_typed_impl(n_rows, n_groups, n_genes, key, ptr, static_cast<const IXT*>(cols), static_cast<const float*>(vals), depth, C, Q, T); return 0; } \
    else if (val_code == -8) { group_triples_typed_impl(n_rows, n_groups, n_genes, key, ptr, static_cast<const IXT*>(cols), static_cast<const double*>(vals), depth, C, Q, T); return 0; }
    if (idx_code == 2) { DISPATCH_TRIPLE(uint16_t); }
    else if (idx_code == 4) { DISPATCH_TRIPLE(int32_t); }
#undef DISPATCH_TRIPLE
    return -1;
}

extern "C" ISOCLINE_API int iso_pages_pgf_integral_typed_c(
    int64_t nr, int64_t G, int D, int target_k,
    const int32_t* donor_sl, const int32_t* state_sl, const double* ell_sl,
    const int64_t* ptr, const void* ix, int idx_code, const void* vals, int val_code,
    const double* inv_mean_d, const double* t_d, const double* u_d,
    const double* C_k, const double* y2_k,
    double* d_out, double* b_out, double* a_out, double* sub_m0_out, uint8_t* has_unit_out
) {
#define DISPATCH_PGF(IXT) \
    if (val_code == 1)       { pages_pgf_typed_impl(nr, G, D, target_k, donor_sl, state_sl, ell_sl, ptr, static_cast<const IXT*>(ix), static_cast<const uint8_t*>(vals), inv_mean_d, t_d, u_d, C_k, y2_k, d_out, b_out, a_out, sub_m0_out, has_unit_out); return 0; } \
    else if (val_code == 2)  { pages_pgf_typed_impl(nr, G, D, target_k, donor_sl, state_sl, ell_sl, ptr, static_cast<const IXT*>(ix), static_cast<const uint16_t*>(vals), inv_mean_d, t_d, u_d, C_k, y2_k, d_out, b_out, a_out, sub_m0_out, has_unit_out); return 0; } \
    else if (val_code == 4)  { pages_pgf_typed_impl(nr, G, D, target_k, donor_sl, state_sl, ell_sl, ptr, static_cast<const IXT*>(ix), static_cast<const int32_t*>(vals), inv_mean_d, t_d, u_d, C_k, y2_k, d_out, b_out, a_out, sub_m0_out, has_unit_out); return 0; } \
    else if (val_code == -4) { pages_pgf_typed_impl(nr, G, D, target_k, donor_sl, state_sl, ell_sl, ptr, static_cast<const IXT*>(ix), static_cast<const float*>(vals), inv_mean_d, t_d, u_d, C_k, y2_k, d_out, b_out, a_out, sub_m0_out, has_unit_out); return 0; } \
    else if (val_code == -8) { pages_pgf_typed_impl(nr, G, D, target_k, donor_sl, state_sl, ell_sl, ptr, static_cast<const IXT*>(ix), static_cast<const double*>(vals), inv_mean_d, t_d, u_d, C_k, y2_k, d_out, b_out, a_out, sub_m0_out, has_unit_out); return 0; }
    if (idx_code == 2) { DISPATCH_PGF(uint16_t); }
    else if (idx_code == 4) { DISPATCH_PGF(int32_t); }
#undef DISPATCH_PGF
    return -1;
}

