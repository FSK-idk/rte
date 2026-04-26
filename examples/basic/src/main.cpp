import std;
import rte;

using i32 = std::int32_t;
using i64 = std::int64_t;
using u64 = std::uint64_t;
using f64 = std::double_t;

auto calc(
    rte::MediaSystem const& system, rte::BoundaryFunction const& boundary,
    u64 const M, u64 const N, rte::Type const tp, f64 const z, f64 const nu,
    u64 const thread_count = std::thread::hardware_concurrency()
) -> f64 {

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

    return result;
}

auto main(i32 argc, char** argv) -> i32 {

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

    u64 M = 1e6;
    u64 N = 50;
    f64 z = 1;
    f64 nu = 0.5;

    f64 sol = solution(z, nu);
    f64 res1 = calc(S, B, M, N, rte::Type::e1, z, nu);
    f64 res2 = calc(S, B, M, N, rte::Type::e1, z, nu);

    std::println("result = {} ; solution = {}", res1, sol);
    std::println("result = {} ; solution = {}", res2, sol);

    return 0;
}