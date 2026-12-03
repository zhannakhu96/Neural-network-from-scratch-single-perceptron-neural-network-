#ifndef TRAINII_H
#define TRAINII_H

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

inline constexpr double lr = 0.05;
inline constexpr int epochs = 200;

using Vec = std::vector<double>;
using Matrix = std::vector<Vec>;

inline double sigmoid(double z) {
    return 1.0 / (1.0 + std::exp(-z));
}

inline double random_uniform(double min_val, double max_val, std::mt19937& rng) {
    std::uniform_real_distribution<double> dist(min_val, max_val);
    return dist(rng);
}

template <typename T>
void print_vec(const std::vector<T>& v, const std::string& name) {
    std::cout << name << " { ";
    for (const auto& item : v) {
        std::cout << item << ' ';
    }
    std::cout << "}\n";
}

#endif
