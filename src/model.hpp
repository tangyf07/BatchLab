#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lab {
using Pixels = std::array<float, 256>;
using Scores = std::array<float, 4>;
using Hidden = std::array<float, 32>;

template<class Row>
void read_row(std::istream& stream, Row& row) {
    for (auto& x : row)
        if (!(stream >> x) || !std::isfinite(x))
            throw std::runtime_error("invalid model data; run from BatchLab root");
}

// 一次处理一批输入。把相同的权重行用于批内所有样本。
class Classifier {
    std::array<Hidden, 256> w{};
    Hidden b{};
    std::array<Scores, 32> v{};
    Scores c{};
public:
    explicit Classifier(const std::string& path = "model/weights.txt") {
        std::ifstream in(path);
        for (auto& row : w) read_row(in, row);
        read_row(in, b);
        for (auto& row : v) read_row(in, row);
        read_row(in, c);
        std::string extra;
        if (in >> extra) throw std::runtime_error("extra weights");
    }
    std::vector<Scores> operator()(const std::vector<Pixels>& x) const {
        std::vector<Hidden> h(x.size(), b);
        std::vector<Scores> out(x.size(), c);
        for (size_t i = 0; i < w.size(); ++i) {
            for (size_t a = 0; a < x.size(); ++a) {
                const float pixel = x[a][i];
                for (size_t j = 0; j < b.size(); ++j)
                    h[a][j] += w[i][j] * pixel;
            }
        }
        for (size_t a = 0; a < x.size(); ++a)
            for (size_t j = 0; j < b.size(); ++j)
                for (size_t k = 0; k < c.size(); ++k)
                    out[a][k] += std::max(0.0f, h[a][j]) * v[j][k];
        return out;
    }
};
struct Samples {
    std::vector<Pixels> data;
    std::vector<Scores> expected;
    explicit Samples(const std::string& path = "model/samples.txt") : data(32), expected(32) {
        std::ifstream in(path);
        for (size_t i=0; i<data.size(); ++i) {
            read_row(in, data[i]);
            read_row(in, expected[i]);
        }
    }
};
inline bool matches(const Scores& a, const Scores& b) {
    for (size_t k = 0; k < a.size(); ++k)
        if (!std::isfinite(a[k]) || std::abs(a[k] - b[k]) > 0.0001f) return false;
    return true;
}
} // namespace lab
