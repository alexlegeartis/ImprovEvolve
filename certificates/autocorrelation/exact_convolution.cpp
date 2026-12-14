// Exact linear self-convolution modulo either of two NTT primes.
// Input and output are little-endian uint32 arrays. No floating-point arithmetic.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

template <uint32_t P>
uint32_t power(uint32_t a, uint32_t exponent) {
    uint64_t result = 1;
    for (; exponent; exponent >>= 1, a = uint64_t(a) * a % P)
        if (exponent & 1) result = result * a % P;
    return uint32_t(result);
}

template <uint32_t P, uint32_t ROOT>
void transform(std::vector<uint32_t>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t length = 2; length <= n; length <<= 1) {
        uint32_t step = power<P>(ROOT, (P - 1) / length);
        if (inverse) step = power<P>(step, P - 2);
        for (size_t start = 0; start < n; start += length) {
            uint64_t weight = 1;
            for (size_t j = 0; j < length / 2; ++j) {
                uint32_t u = a[start + j];
                uint32_t v = uint64_t(a[start + j + length / 2]) * weight % P;
                uint64_t sum = uint64_t(u) + v;
                a[start + j] = uint32_t(sum >= P ? sum - P : sum);
                a[start + j + length / 2] = u >= v ? u - v : uint64_t(u) + P - v;
                weight = weight * step % P;
            }
        }
    }
    if (inverse) {
        uint32_t scale = power<P>(uint32_t(n), P - 2);
        for (auto& x : a) x = uint64_t(x) * scale % P;
    }
}

template <uint32_t P, uint32_t ROOT>
void convolve(const char* input, const char* output) {
    std::ifstream source(input, std::ios::binary | std::ios::ate);
    if (!source) throw std::runtime_error("Cannot read input");
    auto bytes = source.tellg();
    if (bytes <= 0 || bytes % 4) throw std::runtime_error("Invalid uint32 input");
    size_t count = size_t(bytes) / 4, length = 1;
    while (length < 2 * count - 1) length <<= 1;
    if ((P - 1) % length) throw std::runtime_error("Unsupported transform length");
    std::vector<uint32_t> a(length, 0);
    source.seekg(0);
    source.read(reinterpret_cast<char*>(a.data()), bytes);
    if (!source) throw std::runtime_error("Truncated input");
    for (auto& x : a) x %= P;
    transform<P, ROOT>(a, false);
    for (auto& x : a) x = uint64_t(x) * x % P;
    transform<P, ROOT>(a, true);
    std::ofstream destination(output, std::ios::binary);
    destination.write(reinterpret_cast<const char*>(a.data()), (2 * count - 1) * 4);
    if (!destination) throw std::runtime_error("Cannot write output");
}

int main(int argc, char** argv) {
    try {
        const uint32_t endian = 1;
        if (*reinterpret_cast<const unsigned char*>(&endian) != 1)
            throw std::runtime_error("This binary format requires a little-endian host");
        if (argc != 4) throw std::runtime_error("Usage: exact_convolution PRIME_INDEX INPUT OUTPUT");
        if (std::string(argv[1]) == "0") convolve<2013265921, 31>(argv[2], argv[3]);
        else if (std::string(argv[1]) == "1") convolve<1811939329, 13>(argv[2], argv[3]);
        else throw std::runtime_error("Unknown prime index");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
