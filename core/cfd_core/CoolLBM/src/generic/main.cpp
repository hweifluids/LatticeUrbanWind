#include "deck.hpp"
#include "runner.hpp"

#include "app/progress.hpp"
#include "app/run_report.hpp"
#include "coollbm_mpi.hpp"
#include "core/core.hpp"

#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

volatile std::sig_atomic_t g_pending_signal = 0;

void handle_signal(const int sig) {
    g_pending_signal = sig;
    std::signal(sig, SIG_DFL);
}

void print_banner() {
    if (!coollbm::mpi_is_root()) return;
    coollbm::app::print_banner();
}

std::string usage_text() {
    return
        "|----------------------------------------------------------------------------|\n"
        "|                   ____            _ _     ____  __  __                     |\n"
        "|                  / ___|___   ___ | | |   | __ )|  \\/  |                    |\n"
        "|                 | |   / _ \\ / _ \\| | |   |  _ \\| |\\/| |                    |\n"
        "|                 | |__| (_) | (_) | | |___| |_) | |  | |                    |\n"
        "|                  \\____\\___/ \\___/|_|_____|____/|_|  |_|                    |\n"
        "|                                                                            |\n"
        "|                     CoolLBM Version 4.0.0 - General LBM                    |\n"
        "|----------------------------------------------------------------------------|\n"
        "Usage: CoolLBM [options] <case.coollbm>\n"
        "  --validate, --parse-only  parse and validate the .coollbm deck without running the GPU\n"
        "  --dump-config <file>      write resolved configuration summary to <file> and exit\n"
        "  --progress=line|json|off  console progress mode (default: line; also COOLLBM_PROGRESS)\n"
        "  --progress-json           same as --progress=json\n"
        "  --version                 print CoolLBM version and exit\n"
        "  --help, -h                show this help text\n";
}

struct CliOptions {
    bool help = false;
    bool version = false;
    bool validate_only = false;
    std::string dump_config;
    coollbm::app::ProgressOutput progress = coollbm::app::ProgressOutput::automatic;
    std::string deck_path;
    std::string error;
};

CliOptions parse_cli(int argc, char* argv[]) {
    CliOptions opt;
    const std::string prog_prefix = "--progress=";
    const std::string dump_prefix = "--dump-config=";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            opt.help = true;
        } else if (arg == "--version") {
            opt.version = true;
        } else if (arg == "--validate" || arg == "--parse-only") {
            opt.validate_only = true;
        } else if (arg == "--progress-json") {
            opt.progress = coollbm::app::ProgressOutput::json;
        } else if (arg.compare(0u, prog_prefix.size(), prog_prefix) == 0) {
            const std::string val = arg.substr(prog_prefix.size());
            if (!coollbm::app::parse_progress_output(val, opt.progress)) {
                opt.error = "unknown --progress value '" + val + "'";
                return opt;
            }
        } else if (arg.compare(0u, dump_prefix.size(), dump_prefix) == 0) {
            opt.dump_config = arg.substr(dump_prefix.size());
            if (opt.dump_config.empty()) {
                opt.error = "--dump-config requires a file path";
                return opt;
            }
        } else if (arg == "--dump-config") {
            if (i + 1 >= argc) {
                opt.error = "--dump-config requires a file path";
                return opt;
            }
            opt.dump_config = argv[++i];
        } else if (!arg.empty() && arg[0] == '-') {
            opt.error = "unknown option '" + arg + "'";
            return opt;
        } else if (opt.deck_path.empty()) {
            opt.deck_path = arg;
        } else {
            opt.error = "unexpected positional argument '" + arg + "'";
            return opt;
        }
    }
    return opt;
}

} // namespace

int main(int argc, char* argv[]) {
    coollbm::mpi_initialize(&argc, &argv);

    const CliOptions opt = parse_cli(argc, argv);
    if (!opt.error.empty()) {
        if (coollbm::mpi_is_root()) {
            std::cerr << "CoolLBM: " << opt.error << "\n" << usage_text();
        }
        return 2;
    }
    if (opt.help) {
        if (coollbm::mpi_is_root()) std::cout << usage_text();
        return 0;
    }
    if (opt.version) {
        if (coollbm::mpi_is_root()) std::cout << "CoolLBM 4.0.0\n";
        return 0;
    }
    if (opt.deck_path.empty()) {
        if (coollbm::mpi_is_root()) {
            std::cerr << "CoolLBM: missing <case.coollbm> deck path\n" << usage_text();
        }
        return 2;
    }

    if (opt.progress != coollbm::app::ProgressOutput::automatic) {
        coollbm::app::run_progress().select_output(opt.progress);
    } else if (const char* env_prog = coollbm_getenv("COOLLBM_PROGRESS", "CULBM_PROGRESS")) {
        coollbm::app::ProgressOutput p = coollbm::app::ProgressOutput::automatic;
        if (coollbm::app::parse_progress_output(env_prog, p)) {
            coollbm::app::run_progress().select_output(p);
        }
    }

    print_banner();

    coollbm::generic::CoolLBMDeck deck;
    std::string parse_err;
    if (!coollbm::generic::parse_coollbm_deck(std::filesystem::path(opt.deck_path), deck, parse_err)) {
        if (coollbm::mpi_is_root()) {
            std::cerr << "CoolLBM ERROR: failed to parse deck '" << opt.deck_path << "': " << parse_err << "\n";
        }
        return 2;
    }

    if (coollbm::mpi_is_root()) {
        log_info("Case: " + deck.case_name +
                 " | Units: " + std::string(coollbm::generic::unit_mode_name(deck.unit_mode)) +
                 " | Grid: " + std::to_string(deck.resolved_grid[0]) + "x" +
                 std::to_string(deck.resolved_grid[1]) + "x" + std::to_string(deck.resolved_grid[2]) +
                 " | Steps: " + std::to_string(deck.resolved_steps) +
                 " | Nesting: " + (deck.nesting_enabled ? "on" : "off") +
                 " | Particles: " + (deck.particles.enabled ? "on" : "off"));
    }

    if (!opt.dump_config.empty()) {
        std::string dump_err;
        if (coollbm::mpi_is_root() && !coollbm::generic::write_coollbm_deck_dump(deck, opt.dump_config, dump_err)) {
            std::cerr << "CoolLBM ERROR: " << dump_err << "\n";
            return 1;
        }
        if (coollbm::mpi_is_root()) log_info("Wrote resolved config dump to " + opt.dump_config);
        return 0;
    }

    if (opt.validate_only) {
        if (coollbm::mpi_is_root()) {
            std::cout << coollbm::generic::format_coollbm_deck_dump(deck);
            log_info("Deck validation passed (--validate).");
        }
        return 0;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
#ifdef SIGBREAK
    std::signal(SIGBREAK, handle_signal);
#endif

    std::mutex mu;
    std::condition_variable cv;
    bool finished = false;
    coollbm::generic::RunSummary summary;
    bool ok = false;

    std::thread worker([&]() {
        ok = coollbm::generic::run_coollbm_case(deck, summary);
        if (coollbm::mpi_is_distributed()) coollbm::mpi_barrier();
        {
            std::lock_guard<std::mutex> lock(mu);
            finished = true;
        }
        cv.notify_one();
    });

    std::unique_lock<std::mutex> lock(mu);
    while (!finished) {
        lock.unlock();
        coollbm::app::run_progress().poll();
        if (g_pending_signal != 0) {
            coollbm::app::run_progress().abandon("interrupted by signal");
            if (coollbm::mpi_is_distributed()) coollbm::mpi_abort("interrupted by signal");
            std::_Exit(128 + static_cast<int>(g_pending_signal));
        }
        lock.lock();
        cv.wait_for(lock, std::chrono::milliseconds(50), [&]() { return finished; });
    }
    lock.unlock();
    worker.join();

    if (!ok) {
        if (coollbm::mpi_is_root()) {
            std::cerr << "CoolLBM ERROR: " << summary.error << "\n";
        }
        return 1;
    }

    if (coollbm::mpi_is_root()) {
        log_info("CoolLBM completed " + std::to_string(summary.steps_completed) +
                 " step(s) in " + to_string(summary.total_seconds, 3u) + " s (preprocess " +
                 to_string(summary.preprocess_seconds, 3u) + " s, solve " +
                 to_string(summary.solve_seconds, 3u) + " s).");
    }
    return 0;
}
