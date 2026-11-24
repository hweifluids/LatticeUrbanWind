#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace coollbm::generic {

struct TomlValue {
    enum class Type {
        None,
        Bool,
        Int,
        Float,
        String,
        Array,
        Table
    };

    Type type = Type::None;
    int line = 0;
    bool bool_val = false;
    std::int64_t int_val = 0;
    double float_val = 0.0;
    std::string string_val;
    std::vector<TomlValue> array_val;
    std::map<std::string, TomlValue> table_val;

    static TomlValue make_bool(bool v, int ln = 0);
    static TomlValue make_int(std::int64_t v, int ln = 0);
    static TomlValue make_float(double v, int ln = 0);
    static TomlValue make_string(std::string v, int ln = 0);
    static TomlValue make_array(std::vector<TomlValue> v = {}, int ln = 0);
    static TomlValue make_table(int ln = 0);

    bool is_table() const noexcept { return type == Type::Table; }
    bool is_array() const noexcept { return type == Type::Array; }
    bool is_number() const noexcept { return type == Type::Int || type == Type::Float; }
    double as_number() const noexcept { return type == Type::Int ? static_cast<double>(int_val) : float_val; }

    const TomlValue* find(const std::string& key) const noexcept;
    TomlValue* find(const std::string& key) noexcept;
};

// Parses a TOML-style configuration string into a root TomlValue::Table.
// Supports # comments, [section], [a.b], [[array_of_tables]], inline tables
// { k = v }, basic ("...") and literal ('...') strings, integers (with '_'),
// floats, booleans, and single/multi-line arrays [...].
bool parse_toml(const std::string& text, TomlValue& root, std::string& error);
bool parse_toml_file(const std::string& path, TomlValue& root, std::string& error);

// Checks that every key in `table` belongs to `allowed`, writing a descriptive
// error naming the unknown key and line number on failure.
bool validate_allowed_keys(const TomlValue& table,
                           const std::string& section_name,
                           const std::set<std::string>& allowed,
                           std::string& error);

} // namespace coollbm::generic
