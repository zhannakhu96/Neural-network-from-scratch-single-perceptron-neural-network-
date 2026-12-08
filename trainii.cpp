#include "trainii.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

namespace {
constexpr unsigned int kSeed = 42;
constexpr double kValidationFraction = 0.2;
constexpr double kProbabilityEpsilon = 1e-12;

struct Standardizer {
    Vec means;
    Vec scales;

    void fit(const Matrix& X, const std::vector<size_t>& indices) {
        if (indices.empty()) {
            throw std::runtime_error("Cannot normalize an empty training set");
        }
        const size_t feature_count = X.front().size();
        means.assign(feature_count, 0.0);
        scales.assign(feature_count, 0.0);

        for (size_t i : indices) {
            for (size_t j = 0; j < feature_count; ++j) {
                means[j] += X[i][j];
            }
        }
        for (double& mean : means) {
            mean /= static_cast<double>(indices.size());
        }
        for (size_t i : indices) {
            for (size_t j = 0; j < feature_count; ++j) {
                const double difference = X[i][j] - means[j];
                scales[j] += difference * difference;
            }
        }
        for (double& scale : scales) {
            scale = std::sqrt(scale / static_cast<double>(indices.size()));
            if (scale == 0.0) {
                scale = 1.0;  // A constant feature becomes zero after centering.
            }
        }
    }

    Vec transform(const Vec& row) const {
        Vec normalized(row.size());
        for (size_t j = 0; j < row.size(); ++j) {
            normalized[j] = (row[j] - means[j]) / scales[j];
        }
        return normalized;
    }
};

double stable_sigmoid(double z) {
    if (z >= 0.0) {
        const double exp_neg_z = std::exp(-z);
        return 1.0 / (1.0 + exp_neg_z);
    }
    const double exp_z = std::exp(z);
    return exp_z / (1.0 + exp_z);
}

double predict_probability(const Vec& row, const Vec& weights, double bias) {
    double z = bias;
    for (size_t j = 0; j < weights.size(); ++j) {
        z += row[j] * weights[j];
    }
    return stable_sigmoid(z);
}

double binary_cross_entropy(double target, double probability) {
    const double clipped = std::clamp(
        probability, kProbabilityEpsilon, 1.0 - kProbabilityEpsilon);
    return -(target * std::log(clipped) +
             (1.0 - target) * std::log1p(-clipped));
}
}  // namespace

int main() {
    constexpr unsigned int seed = kSeed;
    std::mt19937 rng(seed);

    std::ifstream file("./a.txt");
    if (!file) {
        std::cerr << "Error: could not open ./a.txt\n";
        return 1;
    }

    Matrix X;
    Vec y;
    std::string line;
    size_t line_num = 0;
    size_t expected_features = 0;

    while (std::getline(file, line)) {
        ++line_num;
        std::istringstream iss(line);
        Vec row;
        double value;
        while (iss >> value) {
            row.push_back(value);
        }
        if (!iss.eof()) {
            std::cerr << "Warning: skipping line " << line_num
                      << " (contains a non-numeric value)\n";
            continue;
        }
        if (row.empty()) {
            continue;
        }
        if (row.size() < 2) {
            std::cerr << "Warning: skipping line " << line_num
                      << " (needs at least one feature and one target)\n";
            continue;
        }
        if (!std::all_of(row.begin(), row.end(),
                         [](double v) { return std::isfinite(v); })) {
            std::cerr << "Warning: skipping line " << line_num
                      << " (values must be finite)\n";
            continue;
        }

        const double target = row.back();
        row.pop_back();
        if (target != 0.0 && target != 1.0) {
            std::cerr << "Warning: skipping line " << line_num
                      << " (target must be 0 or 1)\n";
            continue;
        }
        if (expected_features == 0) {
            expected_features = row.size();
        } else if (row.size() != expected_features) {
            std::cerr << "Warning: skipping line " << line_num
                      << " (expected " << expected_features << " features, got "
                      << row.size() << ")\n";
            continue;
        }

        X.push_back(std::move(row));
        y.push_back(target);
    }

    if (X.size() < 2) {
        std::cerr << "Error: at least two valid samples are required for a "
                     "training/validation split\n";
        return 1;
    }

    std::vector<size_t> indices(X.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), rng);

    size_t validation_count = static_cast<size_t>(
        std::ceil(kValidationFraction * static_cast<double>(X.size())));
    validation_count = std::max<size_t>(1, validation_count);
    validation_count = std::min(validation_count, X.size() - 1);
    std::vector<size_t> validation_indices(indices.begin(),
                                           indices.begin() + validation_count);
    std::vector<size_t> training_indices(indices.begin() + validation_count,
                                         indices.end());

    Standardizer standardizer;
    standardizer.fit(X, training_indices);
    Matrix normalized_X;
    normalized_X.reserve(X.size());
    for (const Vec& row : X) {
        normalized_X.push_back(standardizer.transform(row));
    }

    std::cout << "Loaded " << X.size() << " samples with " << expected_features
              << " feature(s). Training: " << training_indices.size()
              << ", validation: " << validation_indices.size()
              << ", seed: " << seed << ".\n";

    Vec weights(expected_features);
    for (double& weight : weights) {
        weight = random_uniform(-1.0, 1.0, rng);
    }
    double bias = random_uniform(-1.0, 1.0, rng);

    std::ofstream out("training_log.csv");
    if (!out) {
        std::cerr << "Error: could not create training_log.csv\n";
        return 1;
    }
    out << "epoch,training_bce,validation_bce,validation_accuracy,bias";
    for (size_t j = 0; j < expected_features; ++j) {
        out << ",w" << j;
    }
    out << '\n' << std::setprecision(12);

    for (int ep = 0; ep < epochs; ++ep) {
        std::shuffle(training_indices.begin(), training_indices.end(), rng);
        double training_loss = 0.0;

        for (size_t i : training_indices) {
            const double pred = predict_probability(normalized_X[i], weights, bias);
            const double error = pred - y[i];
            training_loss += binary_cross_entropy(y[i], pred);

            // For sigmoid + binary cross-entropy, dL/dz = pred - target.
            for (size_t j = 0; j < expected_features; ++j) {
                weights[j] -= lr * error * normalized_X[i][j];
            }
            bias -= lr * error;
        }
        training_loss /= static_cast<double>(training_indices.size());

        double validation_loss = 0.0;
        size_t correct = 0;
        for (size_t i : validation_indices) {
            const double pred = predict_probability(normalized_X[i], weights, bias);
            validation_loss += binary_cross_entropy(y[i], pred);
            if ((pred >= 0.5 ? 1.0 : 0.0) == y[i]) {
                ++correct;
            }
        }
        validation_loss /= static_cast<double>(validation_indices.size());
        const double validation_accuracy =
            static_cast<double>(correct) / static_cast<double>(validation_indices.size());

        out << ep + 1 << ',' << training_loss << ',' << validation_loss << ','
            << validation_accuracy << ',' << bias;
        for (double weight : weights) {
            out << ',' << weight;
        }
        out << '\n';
    }

    print_vec(weights, "Final Weights (normalized features)");
    std::cout << "Final Bias: " << bias << "\n";

    size_t correct = 0;
    std::cout << "\nValidation predictions (threshold >= 0.5):\n";
    for (size_t i = 0; i < validation_indices.size(); ++i) {
        const size_t sample = validation_indices[i];
        const double probability =
            predict_probability(normalized_X[sample], weights, bias);
        const int predicted_class = probability >= 0.5 ? 1 : 0;
        correct += predicted_class == static_cast<int>(y[sample]);
        std::cout << "Sample " << sample << " -> probability=" << probability
                  << ", prediction=" << predicted_class
                  << ", target=" << static_cast<int>(y[sample]) << '\n';
    }
    std::cout << "Validation accuracy: " << correct << '/'
              << validation_indices.size() << " ("
              << 100.0 * static_cast<double>(correct) /
                     static_cast<double>(validation_indices.size())
              << "%)\n";
    std::cout << "Training log written to training_log.csv\n";
    return 0;
}
