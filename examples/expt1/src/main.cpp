import std;
import rte;

using i32 = std::int32_t;
using i64 = std::int64_t;
using u64 = std::uint64_t;
using f64 = std::double_t;

struct Result { f64 time, res, err; };

auto measure_time(
    rte::MediaSystem const& system, rte::BoundaryFunction const& boundary,
    u64 const M, u64 const N, rte::Type const tp, f64 const z, f64 const nu,
    u64 const thread_count = std::thread::hardware_concurrency()
) -> Result {
    auto start = std::chrono::steady_clock::now();

    std::vector<std::jthread> workers; workers.reserve(thread_count);
    std::vector<f64> partial_sums(thread_count);
    thread_local rte::MonteCarloState state(system, boundary, tp, z, nu, N);
    for (u64 t = 0; t < thread_count; ++t) {
        workers.emplace_back([&, t] {
            u64 size = M / thread_count + (M % thread_count > t);
            for (u64 i = 0; i < size; ++i) {
                state.reset(system, boundary, tp, z, nu, N);
                while (state.makeStep());
                partial_sums[t] += state.calc();
            }
        });
    }

    workers.clear();

    f64 result = std::reduce(partial_sums.begin(), partial_sums.end()) / M;

    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<f64> elapsed = end - start;

    return { .time = elapsed.count(), .res = result };
}

auto measure_stats(
    rte::MediaSystem const& system, rte::BoundaryFunction const& boundary,
    u64 const M, u64 const N, rte::Type const tp, f64 const z, f64 const nu
) -> Result {
    u64 const thread_count = std::thread::hardware_concurrency();

    std::vector<std::jthread> workers; workers.reserve(thread_count);
    std::vector<std::vector<f64>> partial_sums(thread_count);
    thread_local rte::MonteCarloState state(system, boundary, tp, z, nu, N);
    for (u64 t = 0; t < thread_count; ++t) {
        workers.emplace_back([&, t] {
            u64 size = M / thread_count + (M % thread_count > t);
            partial_sums[t].reserve(size);
            for (u64 i = 0; i < size; ++i) {
                state.reset(system, boundary, tp, z, nu, N);
                while (state.makeStep());
                partial_sums[t].push_back(state.calc());
            }
        });
    }

    workers.clear();

    f64 result = std::reduce(partial_sums.begin(), partial_sums.end(), 0.0,
        [](f64 acc, std::vector<f64> const& res) {
            return acc + std::reduce(res.begin(), res.end());
        }) / M;

    f64 err = std::reduce(partial_sums.begin(), partial_sums.end(), 0.0,
        [result](f64 acc, std::vector<f64> const& res) {
            return acc + std::reduce(res.begin(), res.end(), 0.0,
                [result](f64 acc, f64 val) {
                    return acc + (val - result) * (val - result);
                });
        }) / M / (M - 1);
    err = std::sqrt(err);

    return { .res = result, .err = err };
}

auto main(i32 argc, char** argv) -> i32 {

    auto args = std::span(argv, argc)
        | std::views::drop(1)
        | std::ranges::to<std::vector<std::string_view>>();
    
    if (args.size() != 1) { std::println("Usage: expt1 [test | bench]"); return 1; }

    rte::MediaSystem S;
    f64 const p = 3;
    S.z()     = { 0.0, 2.0, 5.0, 6.0  };
    S.kappa() = { 1.0, 1.2, 0.9, 1.4, 1.0 };
    S.mu()    = { 0.0, 0.6, 0.5, 0.9, 0.0 };
    S.sigma() = { 0.0, 0.2, 0.4, 0.8, 0.0 };
    S.phase().resize(p+2);
    for (u64 i = 0; i < p+2; ++i) {
        using enum rte::Type;
        S.phase(i).p<e1, e1>() = rte::RaleighPhaseFunction::p<e1, e1>();
        S.phase(i).p<e1, e2>() = rte::RaleighPhaseFunction::p<e1, e2>();
        S.phase(i).p<e2, e1>() = rte::RaleighPhaseFunction::p<e2, e1>();
        S.phase(i).p<e2, e2>() = rte::RaleighPhaseFunction::p<e2, e2>();
        S.phase(i).ppf<e1>() = rte::RaleighPhaseFunction::ppf<e1>();
        S.phase(i).ppf<e2>() = rte::RaleighPhaseFunction::ppf<e2>();
    }
    S.emission().resize(p+2);
    for (u64 i = 0; i < p+2; ++i) {
        using enum rte::Type;
        S.emission(i).j<e1>() = [mu=S.mu(i), sigma=S.sigma(i)](f64 const z, f64 const nu) { return std::exp(z) * (nu + mu - sigma); };
        S.emission(i).j<e2>() = [mu=S.mu(i), sigma=S.sigma(i)](f64 const z, f64 const nu) { return std::exp(z) * (nu + mu - sigma); };
    }

    rte::BoundaryFunction B;
    B.h<rte::Type::e1>() = [front=S.z().front(), back=S.z().back()](f64 const nu) { return nu > 0 ? std::exp(front) : std::exp(back); };
    B.h<rte::Type::e2>() = [front=S.z().front(), back=S.z().back()](f64 const nu) { return nu > 0 ? std::exp(front) : std::exp(back); };

    auto solution = [&](f64 z, f64 nu) { return std::exp(z); };

    std::filesystem::create_directories("./examples/expt1/data");

    if (args[0] == "test") {
        extern std::FILE *stdin, *stdout;
        std::freopen("./examples/expt1/data/test.in", "r", stdin);
        std::freopen("./examples/expt1/data/test.out", "w", stdout);
        std::println("z, nu, res1, sol1, rel1, err1, time1, res2, sol2, rel2, err2, time2");
        u64 M, N, T; std::cin >> M >> N >> T;
        while (T--) {
            f64 z, nu; std::cin >> z >> nu;
            std::print("{:.12f}, {:.12f}", z, nu);
            {
                auto [time, _, _] = measure_time(S, B, M, N, rte::Type::e1, z, nu);
                auto [_, res, err] = measure_stats(S, B, M, N, rte::Type::e1, z, nu);
                f64 sol = solution(z, nu);
                f64 rel = std::abs(res-sol) / (std::abs(sol) + 1e-12);
                std::print(", {:.12f}, {:.12f}, {:.12f}, {:.12f}, {:.12f}", res, sol, rel, err, time);
            }
            {
                auto [time, _, _] = measure_time(S, B, M, N, rte::Type::e2, z, nu);
                auto [_, res, err] = measure_stats(S, B, M, N, rte::Type::e2, z, nu);
                f64 sol = solution(z, nu);
                f64 rel = std::abs(res-sol) / (std::abs(sol) + 1e-12);
                std::print(", {:.12f}, {:.12f}, {:.12f}, {:.12f}, {:.12f}", res, sol, rel, err, time);
            }
            std::println();
        }
    }

    if (args[0] == "bench") {
        extern std::FILE *stdin, *stdout;
        std::freopen("./examples/expt1/data/bench.in", "r", stdin);
        std::freopen("./examples/expt1/data/bench.out", "w", stdout);
        std::println("z, nu, count, time1, time2");
        u64 M, N, T; std::cin >> M >> N >> T;
        while (T--) {
            f64 z, nu; std::cin >> z >> nu;
            for (i64 i = 1; i <= 20; ++i) {
                std::print("{:.12f}, {:.12f}, {}", z, nu, i);
                {
                    auto [time, _, _] = measure_time(S, B, M, N, rte::Type::e1, z, nu, i);
                    std::print(", {:.12f}", time);
                }
                {
                    auto [time, _, _] = measure_time(S, B, M, N, rte::Type::e2, z, nu, i);
                    std::print(", {:.12f}", time);
                }
                std::println();
            }
        }
    }

    return 0;
}