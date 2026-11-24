#include "toml_parser.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <utility>

namespace coollbm::generic {

TomlValue TomlValue::make_bool(const bool v, const int ln) {
    TomlValue out;
    out.type = Type::Bool;
    out.line = ln;
    out.bool_val = v;
    return out;
}

TomlValue TomlValue::make_int(const std::int64_t v, const int ln) {
    TomlValue out;
    out.type = Type::Int;
    out.line = ln;
    out.int_val = v;
    return out;
}

TomlValue TomlValue::make_float(const double v, const int ln) {
    TomlValue out;
    out.type = Type::Float;
    out.line = ln;
    out.float_val = v;
    return out;
}

TomlValue TomlValue::make_string(std::string v, const int ln) {
    TomlValue out;
    out.type = Type::String;
    out.line = ln;
    out.string_val = std::move(v);
    return out;
}

TomlValue TomlValue::make_array(std::vector<TomlValue> v, const int ln) {
    TomlValue out;
    out.type = Type::Array;
    out.line = ln;
    out.array_val = std::move(v);
    return out;
}

TomlValue TomlValue::make_table(const int ln) {
    TomlValue out;
    out.type = Type::Table;
    out.line = ln;
    return out;
}

const TomlValue* TomlValue::find(const std::string& key) const noexcept {
    if (type != Type::Table) return nullptr;
    const auto it = table_val.find(key);
    return it == table_val.end() ? nullptr : &it->second;
}

TomlValue* TomlValue::find(const std::string& key) noexcept {
    if (type != Type::Table) return nullptr;
    const auto it = table_val.find(key);
    return it == table_val.end() ? nullptr : &it->second;
}

namespace {

class Parser {
public:
    explicit Parser(const std::string& text) : src_(text) {
        if (src_.size() >= 3u &&
            static_cast<unsigned char>(src_[0]) == 0xEFu &&
            static_cast<unsigned char>(src_[1]) == 0xBBu &&
            static_cast<unsigned char>(src_[2]) == 0xBFu) {
            pos_ = 3u;
        }
    }

    bool parse(TomlValue& root, std::string& error) {
        root = TomlValue::make_table(1);
        TomlValue* current = &root;
        while (!eof()) {
            skip_ws_and_comments(true);
            if (eof()) break;

            if (peek() == '[') {
                if (peek(1u) == '[') {
                    current = parse_array_table_header(root, error);
                } else {
                    current = parse_table_header(root, error);
                }
                if (!current) return false;
                if (!expect_line_end(error)) return false;
                continue;
            }

            if (!parse_key_value(*current, false, error)) return false;
            if (!expect_line_end(error)) return false;
        }
        return true;
    }

private:
    const std::string& src_;
    std::size_t pos_ = 0u;
    int line_ = 1;

    bool eof() const noexcept { return pos_ >= src_.size(); }

    char peek(const std::size_t offset = 0u) const noexcept {
        return (pos_ + offset < src_.size()) ? src_[pos_ + offset] : '\0';
    }

    char get() noexcept {
        if (eof()) return '\0';
        const char c = src_[pos_++];
        if (c == '\n') ++line_;
        return c;
    }

    bool fail(std::string& error, const std::string& msg, const int ln = -1) const {
        const int report_line = ln > 0 ? ln : line_;
        error = "line " + std::to_string(report_line) + ": " + msg;
        return false;
    }

    void skip_inline_ws() noexcept {
        while (!eof()) {
            const char c = peek();
            if (c == ' ' || c == '\t' || c == '\r') {
                get();
            } else {
                break;
            }
        }
    }

    void skip_comment_to_eol() noexcept {
        if (peek() == '#') {
            while (!eof() && peek() != '\n') get();
        }
    }

    void skip_ws_and_comments(const bool allow_newlines) noexcept {
        while (!eof()) {
            const char c = peek();
            if (c == ' ' || c == '\t' || c == '\r') {
                get();
            } else if (allow_newlines && c == '\n') {
                get();
            } else if (c == '#') {
                skip_comment_to_eol();
            } else {
                break;
            }
        }
    }

    bool expect_line_end(std::string& error) {
        skip_inline_ws();
        skip_comment_to_eol();
        if (eof()) return true;
        if (peek() == '\n') {
            get();
            return true;
        }
        return fail(error, std::string("unexpected trailing character '") + peek() + "'");
    }

    static bool is_bare_key_char(const char c) noexcept {
        const unsigned char u = static_cast<unsigned char>(c);
        return std::isalnum(u) != 0 || c == '_' || c == '-';
    }

    bool parse_string(std::string& out, std::string& error) {
        const int start_line = line_;
        const char quote = get();
        out.clear();
        if (quote == '\'') {
            // Literal string: no escaping (ideal for Windows paths).
            while (!eof()) {
                const char c = get();
                if (c == '\'') return true;
                if (c == '\n' || c == '\r') {
                    return fail(error, "unterminated literal string", start_line);
                }
                out.push_back(c);
            }
            return fail(error, "unterminated literal string", start_line);
        }
        if (quote == '"') {
            while (!eof()) {
                const char c = get();
                if (c == '"') return true;
                if (c == '\n' || c == '\r') {
                    return fail(error, "unterminated string", start_line);
                }
                if (c == '\\') {
                    if (eof()) return fail(error, "unterminated escape sequence", start_line);
                    const char esc = get();
                    switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    default:
                        return fail(error, std::string("unknown escape sequence '\\") + esc + "'", line_);
                    }
                } else {
                    out.push_back(c);
                }
            }
            return fail(error, "unterminated string", start_line);
        }
        return fail(error, "expected quoted string", start_line);
    }

    bool parse_single_key(std::string& key, std::string& error) {
        skip_inline_ws();
        if (eof()) return fail(error, "expected key");
        const char c = peek();
        if (c == '"' || c == '\'') {
            return parse_string(key, error);
        }
        key.clear();
        while (!eof() && is_bare_key_char(peek())) {
            key.push_back(get());
        }
        if (key.empty()) {
            return fail(error, std::string("expected key name, found '") + peek() + "'");
        }
        return true;
    }

    bool parse_dotted_key(std::vector<std::string>& parts, std::string& error) {
        parts.clear();
        while (true) {
            std::string part;
            if (!parse_single_key(part, error)) return false;
            parts.push_back(std::move(part));
            skip_inline_ws();
            if (peek() == '.') {
                get();
                continue;
            }
            break;
        }
        return true;
    }

    TomlValue* navigate_to_table(TomlValue& root,
                                 const std::vector<std::string>& path,
                                 const int header_line,
                                 std::string& error) {
        TomlValue* cur = &root;
        for (const std::string& part : path) {
            if (cur->type != TomlValue::Type::Table) {
                fail(error, "cannot define subtable under non-table key '" + part + "'", header_line);
                return nullptr;
            }
            auto it = cur->table_val.find(part);
            if (it == cur->table_val.end()) {
                it = cur->table_val.emplace(part, TomlValue::make_table(header_line)).first;
                cur = &it->second;
            } else if (it->second.type == TomlValue::Type::Table) {
                cur = &it->second;
            } else if (it->second.type == TomlValue::Type::Array &&
                       !it->second.array_val.empty() &&
                       it->second.array_val.back().type == TomlValue::Type::Table) {
                cur = &it->second.array_val.back();
            } else {
                fail(error, "key '" + part + "' is already defined as a non-table value", header_line);
                return nullptr;
            }
        }
        return cur;
    }

    TomlValue* parse_table_header(TomlValue& root, std::string& error) {
        const int header_line = line_;
        get(); // '['
        std::vector<std::string> path;
        if (!parse_dotted_key(path, error)) return nullptr;
        skip_inline_ws();
        if (peek() != ']') {
            fail(error, "expected ']' to close table header", header_line);
            return nullptr;
        }
        get(); // ']'
        return navigate_to_table(root, path, header_line, error);
    }

    TomlValue* parse_array_table_header(TomlValue& root, std::string& error) {
        const int header_line = line_;
        get(); // '['
        get(); // '['
        std::vector<std::string> path;
        if (!parse_dotted_key(path, error)) return nullptr;
        skip_inline_ws();
        if (peek() != ']' || peek(1u) != ']') {
            fail(error, "expected ']]' to close array-of-tables header", header_line);
            return nullptr;
        }
        get();
        get();
        if (path.empty()) {
            fail(error, "empty array-of-tables header", header_line);
            return nullptr;
        }
        std::vector<std::string> parent_path(path.begin(), path.end() - 1);
        TomlValue* parent = navigate_to_table(root, parent_path, header_line, error);
        if (!parent) return nullptr;
        const std::string& leaf = path.back();
        auto it = parent->table_val.find(leaf);
        if (it == parent->table_val.end()) {
            it = parent->table_val.emplace(leaf, TomlValue::make_array({}, header_line)).first;
        } else if (it->second.type != TomlValue::Type::Array) {
            fail(error, "cannot append array-of-tables to non-array key '" + leaf + "'", header_line);
            return nullptr;
        }
        it->second.array_val.push_back(TomlValue::make_table(header_line));
        return &it->second.array_val.back();
    }

    bool parse_key_value(TomlValue& table, const bool inline_context, std::string& error) {
        const int kv_line = line_;
        std::vector<std::string> path;
        if (!parse_dotted_key(path, error)) return false;
        skip_inline_ws();
        if (peek() != '=') {
            return fail(error, "expected '=' after key '" + path.back() + "'", kv_line);
        }
        get(); // '='
        skip_inline_ws();
        TomlValue value;
        if (!parse_value(value, inline_context, error)) return false;

        TomlValue* target = &table;
        for (std::size_t i = 0u; i + 1u < path.size(); ++i) {
            const std::string& seg = path[i];
            auto it = target->table_val.find(seg);
            if (it == target->table_val.end()) {
                it = target->table_val.emplace(seg, TomlValue::make_table(kv_line)).first;
            } else if (it->second.type != TomlValue::Type::Table) {
                return fail(error, "cannot index into non-table key '" + seg + "'", kv_line);
            }
            target = &it->second;
        }
        const std::string& leaf = path.back();
        if (target->table_val.find(leaf) != target->table_val.end()) {
            return fail(error, "duplicate key '" + leaf + "'", kv_line);
        }
        target->table_val.emplace(leaf, std::move(value));
        return true;
    }

    bool parse_value(TomlValue& out, const bool inline_context, std::string& error) {
        (void)inline_context;
        skip_inline_ws();
        if (eof()) return fail(error, "expected value");
        const int val_line = line_;
        const char c = peek();
        if (c == '"' || c == '\'') {
            std::string s;
            if (!parse_string(s, error)) return false;
            out = TomlValue::make_string(std::move(s), val_line);
            return true;
        }
        if (c == '[') {
            return parse_array(out, error);
        }
        if (c == '{') {
            return parse_inline_table(out, error);
        }
        // Bare token: bool, int, or float
        std::string token;
        while (!eof()) {
            const char ch = peek();
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' ||
                ch == '#' || ch == ',' || ch == ']' || ch == '}') {
                break;
            }
            token.push_back(get());
        }
        if (token.empty()) {
            return fail(error, "expected value", val_line);
        }
        if (token == "true") {
            out = TomlValue::make_bool(true, val_line);
            return true;
        }
        if (token == "false") {
            out = TomlValue::make_bool(false, val_line);
            return true;
        }
        // Strip TOML digit separators '_'
        std::string clean;
        clean.reserve(token.size());
        for (std::size_t i = 0u; i < token.size(); ++i) {
            if (token[i] == '_') {
                if (i == 0u || i + 1u == token.size() ||
                    !std::isdigit(static_cast<unsigned char>(token[i - 1u])) ||
                    !std::isdigit(static_cast<unsigned char>(token[i + 1u]))) {
                    return fail(error, "invalid numeric separator in '" + token + "'", val_line);
                }
                continue;
            }
            clean.push_back(token[i]);
        }

        const bool looks_float =
            clean.find('.') != std::string::npos ||
            clean.find('e') != std::string::npos ||
            clean.find('E') != std::string::npos;

        if (!looks_float) {
            char* endp = nullptr;
            errno = 0;
            const long long iv = std::strtoll(clean.c_str(), &endp, 10);
            if (endp == clean.c_str() + clean.size() && errno == 0) {
                out = TomlValue::make_int(static_cast<std::int64_t>(iv), val_line);
                return true;
            }
        }
        {
            char* endp = nullptr;
            errno = 0;
            const double fv = std::strtod(clean.c_str(), &endp);
            if (endp == clean.c_str() + clean.size() && errno == 0 && std::isfinite(fv)) {
                out = TomlValue::make_float(fv, val_line);
                return true;
            }
        }
        return fail(error, "invalid value '" + token + "'", val_line);
    }

    bool parse_array(TomlValue& out, std::string& error) {
        const int start_line = line_;
        get(); // '['
        std::vector<TomlValue> items;
        while (true) {
            skip_ws_and_comments(true);
            if (eof()) return fail(error, "unterminated array '['", start_line);
            if (peek() == ']') {
                get();
                out = TomlValue::make_array(std::move(items), start_line);
                return true;
            }
            TomlValue elem;
            if (!parse_value(elem, false, error)) return false;
            items.push_back(std::move(elem));
            skip_ws_and_comments(true);
            if (peek() == ',') {
                get();
                continue;
            }
            if (peek() == ']') {
                get();
                out = TomlValue::make_array(std::move(items), start_line);
                return true;
            }
            return fail(error, "expected ',' or ']' in array", line_);
        }
    }

    bool parse_inline_table(TomlValue& out, std::string& error) {
        const int start_line = line_;
        get(); // '{'
        out = TomlValue::make_table(start_line);
        skip_inline_ws();
        if (peek() == '}') {
            get();
            return true;
        }
        while (true) {
            skip_inline_ws();
            if (eof() || peek() == '\n') {
                return fail(error, "unterminated inline table '{'", start_line);
            }
            if (!parse_key_value(out, true, error)) return false;
            skip_inline_ws();
            if (peek() == ',') {
                get();
                skip_inline_ws();
                if (peek() == '}') {
                    get();
                    return true;
                }
                continue;
            }
            if (peek() == '}') {
                get();
                return true;
            }
            return fail(error, "expected ',' or '}' in inline table", line_);
        }
    }
};

} // namespace

bool parse_toml(const std::string& text, TomlValue& root, std::string& error) {
    error.clear();
    Parser parser(text);
    return parser.parse(root, error);
}

bool parse_toml_file(const std::string& path, TomlValue& root, std::string& error) {
    error.clear();
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        error = "could not open file '" + path + "'";
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse_toml(ss.str(), root, error);
}

bool validate_allowed_keys(const TomlValue& table,
                           const std::string& section_name,
                           const std::set<std::string>& allowed,
                           std::string& error) {
    if (!table.is_table()) {
        error = "section [" + section_name + "] must be a table";
        return false;
    }
    for (const auto& kv : table.table_val) {
        if (allowed.find(kv.first) == allowed.end()) {
            error = "line " + std::to_string(kv.second.line) +
                    ": unknown key '" + kv.first + "' in [" + section_name + "]";
            return false;
        }
    }
    return true;
}

} // namespace coollbm::generic
