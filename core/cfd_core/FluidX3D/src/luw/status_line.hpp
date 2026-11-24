#pragma once

#include "../utilities.hpp"
#include "../info.hpp"

#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>

namespace luw {

class CaseAbortError : public std::runtime_error {
public:
	explicit CaseAbortError(const std::string& message, const int code = 1)
		: std::runtime_error(message), exit_code_(code) {}
	int exit_code() const noexcept { return exit_code_; }
private:
	int exit_code_ = 1;
};

[[noreturn]] inline void abort_case(const std::string& message = "", const int code = 1) {
	if(!message.empty()) println(message);
	if(fluidx3d_wait_on_error()) wait();
	throw CaseAbortError(message.empty() ? "Case aborted." : message, code);
}

inline std::mutex& console_io_mutex() {
	static std::mutex m;
	return m;
}

inline bool luw_progress_gui_mode() {
	static int cached = -1;
	if(cached < 0) {
		std::string mode;
#if defined(_WIN32)
		char* env = nullptr;
		size_t env_len = 0u;
		if(_dupenv_s(&env, &env_len, "LUW_PROGRESS_MODE") == 0 && env != nullptr) {
			mode = std::string(env);
			std::free(env);
		}
#else
		const char* env = std::getenv("LUW_PROGRESS_MODE");
		if(env != nullptr) mode = std::string(env);
#endif
		cached = (mode == "gui" || mode == "1" || mode == "true") ? 1 : 0;
	}
	return cached == 1;
}

inline std::string luw_progress_escape_json(const std::string& s) {
	std::string out;
	out.reserve(s.size() + 16u);
	for(const char c : s) {
		switch(c) {
		case '\\': out += "\\\\"; break;
		case '"': out += "\\\""; break;
		case '\n': out += "\\n"; break;
		case '\r': out += "\\r"; break;
		case '\t': out += "\\t"; break;
		default: out.push_back(c); break;
		}
	}
	return out;
}

inline void luw_emit_progress(const std::string& stage,
                              const std::string& label,
                              const std::string& detail = "",
                              const long long current = -1ll,
                              const long long total = -1ll,
                              const bool indeterminate = true) {
	if(!luw_progress_gui_mode()) return;
	const std::string payload =
		"[[LUW_PROGRESS]]{\"stage\":\"" + luw_progress_escape_json(stage) +
		"\",\"label\":\"" + luw_progress_escape_json(label) +
		"\",\"detail\":\"" + luw_progress_escape_json(detail) +
		"\",\"current\":" + std::to_string(current) +
		",\"total\":" + std::to_string(total) +
		",\"indeterminate\":" + std::string(indeterminate ? "true" : "false") + "}";
	std::lock_guard<std::mutex> lock(console_io_mutex());
	std::cout << payload << "\n";
	std::cout.flush();
}

class StatusLine {
public:
	std::mutex& gate() { return gate_; }
	bool shown_locked() const { return shown_; }
	void draw_locked(const std::string& row) {
		std::lock_guard<std::mutex> lock(console_io_mutex());
		const size_t pad = last_width_ > row.size() ? last_width_ - row.size() : 0u;
		std::cout << '\r' << row << std::string(pad, ' ') << std::flush;
		last_width_ = row.size();
		shown_ = true;
	}
	void close_locked() {
		if(!shown_) return;
		std::lock_guard<std::mutex> lock(console_io_mutex());
		std::cout << '\n' << std::flush;
		shown_ = false;
		last_width_ = 0u;
	}
private:
	std::mutex gate_;
	bool shown_ = false;
	size_t last_width_ = 0u;
};

inline StatusLine& status_line() {
	static StatusLine line;
	return line;
}

class StatusPause {
public:
	StatusPause() : lock_(status_line().gate()) {
		status_line().close_locked();
	}
	StatusPause(const StatusPause&) = delete;
	StatusPause& operator=(const StatusPause&) = delete;
private:
	std::unique_lock<std::mutex> lock_;
};

} // namespace luw
