#pragma once

#include "../utilities.hpp"

#include <cstddef>
#include <istream>
#include <string>
#include <unordered_map>

namespace luw::cases {

std::string deck_trim(std::string s);
std::string deck_unquote(std::string s);
size_t deck_comment_index(const std::string& line);
std::string deck_normalize_key(std::string key);
bool deck_try_parse_bool(const std::string& raw, bool& out);
bool deck_try_parse_finite_double(const std::string& raw, double& out);
bool deck_try_parse_uint(const std::string& raw, uint& out);

struct ParsedDeck {
	std::unordered_map<std::string, std::string> values;
};

ParsedDeck read_deck_entries(std::istream& in);

std::string to_lower_ascii(std::string s);
std::string to_upper_ascii(std::string s);
std::string strip_all_whitespace(std::string s);
std::string trim_trailing_decimal_zeros(std::string s);
std::string format_decimal_trimmed(double value, int precision = 6);
std::string sanitize_filename_component(std::string s);
std::string trim_copy(std::string s);

} // namespace luw::cases
