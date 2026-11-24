#pragma once

#include "../utilities.hpp"
#include "../units.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

namespace luw::cases {

class Checksum {
public:
	Checksum& bytes(const void* data, std::size_t count);
	template<typename T> Checksum& value(const T& v) { return bytes(&v, sizeof(T)); }
	std::uint64_t result() const { return state_; }
	std::string hex() const;

private:
	std::uint64_t state_ = 14695981039346656037ull;
};

class ConfigDump {
public:
	static void select(const std::string& path);
	static bool enabled();
	static void reset_for_tests();
	static ConfigDump& get();

	void section(const std::string& name);
	void put(const std::string& key, const std::string& value);
	void put(const std::string& key, const char* value) { put(key, std::string(value)); }
	void put(const std::string& key, bool value) { put(key, std::string(value ? "true" : "false")); }
	void put(const std::string& key, float value);
	void put(const std::string& key, double value);
	template<typename T, typename = std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>>>
	void put(const std::string& key, const T value) {
		if constexpr(std::is_signed_v<T>) put(key, std::to_string((long long)value));
		else put(key, std::to_string((unsigned long long)value));
	}
	void put(const std::string& key, const float3& value);
	void put(const std::string& key, const uint3& value);
	void put(const std::string& key, const std::vector<float>& values);
	void put(const std::string& key, const std::vector<double>& values);
	void put(const std::string& key, const std::vector<uint>& values);
	void put_checksum(const std::string& key, std::size_t count, const Checksum& checksum);
	void put_mesh(const std::string& key, const Mesh* mesh);
	void put_units(const std::string& prefix, const Units& u);

	static std::string text(float value);
	static std::string text(double value);

private:
	void line(const std::string& text);
	std::ofstream file_;
};

} // namespace luw::cases
