import std;
import rte;
import expint;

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

struct PhaseFunction {
    template <rte::Type typeT, rte::Type typeU>
    [[nodiscard]]
    static auto p() {
        using enum rte::Type;
        if constexpr (typeT == e1 && typeU == e1)      { return [](f64 const curr_nu, f64 const prev_nu) { return (curr_nu * curr_nu * prev_nu * prev_nu + 1) / 6; }; }
        else if constexpr (typeT == e1 && typeU == e2) { return [](f64 const curr_nu, f64 const prev_nu) { return (curr_nu * prev_nu + 1 - curr_nu * curr_nu / 6) / 3; }; }
        else if constexpr (typeT == e2 && typeU == e1) { return [](f64 const curr_nu, f64 const prev_nu) { return (prev_nu * prev_nu + 1 - curr_nu / 3) / 3; }; }
        else if constexpr (typeT == e2 && typeU == e2) { return [](f64 const curr_nu, f64 const prev_nu) { return (curr_nu * prev_nu * prev_nu + 1. / 6) / 3; }; }
    }

    template <rte::Type typeT>
    [[nodiscard]]
    static auto ppf() {
        if constexpr (typeT == rte::Type::e1) {
            return [](f64 const curr_nu, f64 const x) {
                f64 coeff = - std::sqrt(4 * (6 - curr_nu * curr_nu) / (3 * curr_nu * curr_nu));
                f64 frac = 3 * (18 * curr_nu * x + 2 * curr_nu * curr_nu - 9 * curr_nu + 7) / (curr_nu * (6 - curr_nu * curr_nu));
                return coeff * std::sinh(std::asinh(frac / coeff) / 3) - 1 / curr_nu;
            };
        }
        else if constexpr (typeT == rte::Type::e2) {
            return [](f64 const curr_nu, f64 const x) {
                if (curr_nu == -1) { return 9 * (2 * x - 1) / (7 - 2 * curr_nu); }
                f64 coeff = - std::sqrt(2 * (7 - 2 * curr_nu) / (1 + curr_nu) / 3);
                f64 frac = 27 * (2 * x - 1) / (7 - 2 * curr_nu);
                return coeff * std::sinh(std::asinh(frac / coeff) / 3);
            };
        }
    }
};

auto main(i32 argc, char** argv) -> i32 {

    auto args = std::span(argv, argc)
        | std::views::drop(1)
        | std::ranges::to<std::vector<std::string_view>>();
    
    if (args.size() != 1) { std::println("Usage: expt2 [test | bench]"); return 1; }

    auto Int1 = [](f64 L1, f64 L2, f64 nu, f64 kappa) {
        f64 CC[6] = {
            kappa * kappa * nu, // x^5
              1. / 6  * (- kappa * kappa * nu * nu + 6 * kappa * kappa - nu * nu), // x^4
            - nu / 3  * (1 + 6 * kappa * kappa), // x^3
              1. / 18 * (6 * kappa * kappa * nu * nu - 36 * kappa * kappa + 4 * nu * nu - 9), // x^2
              nu / 3  * (1 + 3 * kappa * kappa), // x^1
              1. / 18 * (- 3 * kappa * kappa * nu * nu + 18 * kappa * kappa - nu * nu + 9), // x^0
        };

        f64 fact[7]{}; fact[0] = 1; for (u64 i = 1; i <= 6; ++i) { fact[i] = fact[i-1] * i; }

        f64 pow1p[7]{}; pow1p[0] = 1; for (u64 i = 1; i <= 6; ++i) { pow1p[i] = pow1p[i-1] * L1; }
        f64 pow1n[7]{}; pow1n[0] = 1; for (u64 i = 1; i <= 6; ++i) { pow1n[i] = - pow1n[i-1] * L1; }

        f64 EiL1 = boost::math::expint(-L1);
        f64 expL1 = std::exp(-L1);

        f64 valueEi1 = 0;
        f64 valueExp1 = 0;
        f64 sum1 = 0;
        for (u64 i = 1; i <= 6; ++i) {
            sum1 += fact[i-1] / pow1n[i];
            f64 coeff = CC[6-i] * pow1p[i] / fact[i];
            valueEi1 += coeff;
            valueExp1 += sum1 * coeff;
        }
        valueEi1 *= EiL1;
        valueExp1 *= expL1;

        f64 pow2p[7]{}; pow2p[0] = 1; for (u64 i = 1; i <= 6; ++i) { pow2p[i] = pow2p[i-1] * L2; }

        f64 EiL2 = boost::math::expint(L2);
        f64 expL2 = std::exp(L2);

        f64 valueEi2 = 0;
        f64 valueExp2 = 0;
        f64 sum2 = 0;
        for (u64 i = 1; i <= 6; ++i) {
            sum2 += fact[i-1] / pow2p[i];
            f64 coeff = CC[6-i] * pow2p[i] / fact[i];
            valueEi2 += coeff;
            valueExp2 += sum2 * coeff;
        }
        valueEi2 *= EiL2;
        valueExp2 *= expL2;

        return ((valueEi1 - valueExp1) - (valueEi2 - valueExp2)) * kappa * kappa;
    };

    auto Int2 = [](f64 L1, f64 L2, f64 nu, f64 kappa) {
        f64 CC[4] = {
            kappa * kappa * nu, // x^6
            1. / 6  * (- 12 * kappa * kappa * nu + kappa * kappa - 2 * nu - 2), // x^4
            1. / 18 * (18 * kappa * kappa * nu - 6 * kappa * kappa + 8 * nu - 1), // x^2
            1. / 18 * (3 * kappa * kappa - 2 * nu + 7), // x^0
        };

        f64 fact[8]{}; fact[0] = 1; for (u64 i = 1; i <= 7; ++i) { fact[i] = fact[i-1] * i; }

        f64 pow1p[8]{}; pow1p[0] = 1; for (u64 i = 1; i <= 7; ++i) { pow1p[i] = pow1p[i-1] * L1; }
        f64 pow1n[8]{}; pow1n[0] = 1; for (u64 i = 1; i <= 7; ++i) { pow1n[i] = - pow1n[i-1] * L1; }

        f64 EiL1 = boost::math::expint(-L1);
        f64 expL1 = std::exp(-L1);

        f64 valueEi1 = 0;
        f64 valueExp1 = 0;
        f64 sum1 = 0;
        for (u64 i = 1; i <= 7; ++i) {
            sum1 += fact[i-1] / pow1n[i];
            if (i % 2 == 1) {
                f64 coeff = CC[3-i/2] * pow1p[i] / fact[i];
                valueEi1 += coeff;
                valueExp1 += sum1 * coeff;
            }
        }
        valueEi1 *= EiL1;
        valueExp1 *= expL1;

        f64 pow2p[8]{}; pow2p[0] = 1; for (u64 i = 1; i <= 7; ++i) { pow2p[i] = pow2p[i-1] * L2; }

        f64 EiL2 = boost::math::expint(L2);
        f64 expL2 = std::exp(L2);

        f64 valueEi2 = 0;
        f64 valueExp2 = 0;
        f64 sum2 = 0;
        for (u64 i = 1; i <= 7; ++i) {
            sum2 += fact[i-1] / pow2p[i];
            if (i % 2 == 1) {
                f64 coeff = CC[3-i/2] * pow2p[i] / fact[i];
                valueEi2 += coeff;
                valueExp2 += sum2 * coeff;
            }
        }
        valueEi2 *= EiL2;
        valueExp2 *= expL2;

        return ((valueEi1 - valueExp1) - (valueEi2 - valueExp2)) * kappa * kappa;
    };

    rte::MediaSystem S;
    u64 p = 3;
    S.z()     = { 0.0, 2.0, 5.0, 6.0  };
    S.kappa() = { 1.5, 1.5, 1.5, 1.5, 1.5 };
    S.mu()    = { 0.0, 0.6, 0.5, 0.9, 0.0 };
    S.sigma() = { 0.0, 0.2, 0.4, 0.8, 0.0 };

    auto Lp = [&S](f64 z, u64 i) {
        f64 L = - S.mu(i) * (z - S.z(i-1));
        for (u64 k = 1; k <= i-1; ++k) { L -= S.mu(k) * (S.z(k) - S.z(k-1)); }
        return L;
    };
    auto Ln = [&S, p](f64 z, u64 i) {
        f64 L = - S.mu(i) * (z - S.z(i));
        for (u64 k = i+1; k <= p; ++k) { L -= S.mu(k) * (S.z(k-1) - S.z(k)); }
        return L;
    };

    auto solution1 = [&S, Lp, Ln](f64 z, f64 nu) {
        u64 i = S.index(z, nu);
        f64 inv = S.kappa(i) * S.kappa(i) * (1 - nu * nu);
        f64 L = (nu > 0 ? Lp(z, i) : Ln(z, i));
        return std::exp(L / nu) * inv;
    };
    auto solution2 = [&S, Lp, Ln](f64 z, f64 nu) {
        u64 i = S.index(z, nu);
        f64 inv = S.kappa(i) * S.kappa(i) * (1 - nu * nu);
        f64 L = (nu > 0 ? Lp(z, i) : Ln(z, i));
        return std::exp(L / nu) * (inv + 3 * inv * inv);
    };

    S.phase().resize(p+2);
    for (u64 i = 0; i < p+2; ++i) {
        using enum rte::Type;
        S.phase(i).p<e1, e1>() = PhaseFunction::p<e1, e1>();
        S.phase(i).p<e1, e2>() = PhaseFunction::p<e1, e2>();
        S.phase(i).p<e2, e1>() = PhaseFunction::p<e2, e1>();
        S.phase(i).p<e2, e2>() = PhaseFunction::p<e2, e2>();
        S.phase(i).ppf<e1>() = PhaseFunction::ppf<e1>();
        S.phase(i).ppf<e2>() = PhaseFunction::ppf<e2>();
    }

    S.emission().resize(p+2);
    for (u64 i = 0; i < p+2; ++i) {
        using enum rte::Type;
        S.emission(i).j<e1>() = [&S, Lp, Ln, Int1](f64 z, f64 nu) {
            u64 i = S.index(z, nu);
            return - S.sigma(i) * Int1(Ln(z, i), Lp(z, i), nu, S.kappa(i));
        };
        S.emission(i).j<e2>() = [&S, Lp, Ln, Int2](f64 z, f64 nu) {
            u64 i = S.index(z, nu);
            return - S.sigma(i) * Int2(Ln(z, i), Lp(z, i), nu, S.kappa(i));
        };
    }

    rte::BoundaryFunction B;
    B.h<rte::Type::e1>() = [&S](f64 nu) { f64 inv = S.kappa(0) * S.kappa(0) * (1 - nu * nu); return inv; };
    B.h<rte::Type::e2>() = [&S](f64 nu) { f64 inv = S.kappa(0) * S.kappa(0) * (1 - nu * nu); return (inv + 3 * inv * inv); };

    std::filesystem::create_directories("./examples/expt2/data");

    if (args[0] == "test") {
        extern std::FILE *stdin, *stdout;
        std::freopen("./examples/expt2/data/test.in", "r", stdin);
        std::freopen("./examples/expt2/data/test.out", "w", stdout);
        std::println("z, nu, res1, sol1, rel1, err1, time1, res2, sol2, rel2, err2, time2");
        u64 M, N, T; std::cin >> M >> N >> T;
        while (T--) {
            f64 z, nu; std::cin >> z >> nu;
            std::print("{:.12f}, {:.12f}", z, nu);
            {
                auto [time, _, _] = measure_time(S, B, M, N, rte::Type::e1, z, nu);
                auto [_, res, err] = measure_stats(S, B, M, N, rte::Type::e1, z, nu);
                f64 sol = solution1(z, nu);
                f64 rel = std::abs(res-sol) / (std::abs(sol) + 1e-12);
                std::print(", {:.12f}, {:.12f}, {:.12f}, {:.12f}, {:.12f}", res, sol, rel, err, time);
            }
            {
                auto [time, _, _] = measure_time(S, B, M, N, rte::Type::e2, z, nu);
                auto [_, res, err] = measure_stats(S, B, M, N, rte::Type::e2, z, nu);
                f64 sol = solution2(z, nu);
                f64 rel = std::abs(res-sol) / (std::abs(sol) + 1e-12);
                std::print(", {:.12f}, {:.12f}, {:.12f}, {:.12f}, {:.12f}", res, sol, rel, err, time);
            }
            std::println();
        }
    }

    if (args[0] == "bench") {
        extern std::FILE *stdin, *stdout;
        std::freopen("./examples/expt2/data/bench.in", "r", stdin);
        std::freopen("./examples/expt2/data/bench.out", "w", stdout);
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