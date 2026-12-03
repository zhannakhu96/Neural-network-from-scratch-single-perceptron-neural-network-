#include "trainii.h"

#include <fstream>
#include <sstream>

int main() {
    std::random_device rd;
    std::mt19937 rng(rd());

    std::ifstream file("./a.txt");
    if (!file) {
        std::cerr << "Error: could not open ./a.txt\n";
        return 1;
    }

    Matrix X;
    std::vector<double> y;

    std::string line;
    size_t line_num = 0;
    size_t expected_features = 0;

    while (std::getline(file, line)) {
        ++line_num;
        std::istringstream iss(line);
        std::vector<double> row;
        double val;
        while (iss >> val) {
            row.push_back(val);
        }

        if (row.empty()) {
            continue;  // Skip blank lines
        }
        if (row.size() < 2) {
            std::cerr << "Warning: skipping line " << line_num
                      << " (needs at least 1 feature and 1 target)\n";
            continue;
        }

        double target = row.back();
        row.pop_back();  // Remaining values are the feature columns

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

    if (X.empty()) {
        std::cerr << "Error: no valid training rows found in ./a.txt\n";
        return 1;
    }

    std::cout << "Loaded " << X.size() << " samples with "
              << expected_features << " feature(s) each.\n";

    // Initialize weights and bias
    Vec weights(expected_features);
    for (size_t j = 0; j < expected_features; ++j) {
        weights[j] = random_uniform(-1.0, 1.0, rng);
    }
    double bias = random_uniform(-1.0, 1.0, rng);

    std::ofstream out("training_log.csv");
    out << "epoch,mse,bias";
    for (size_t j = 0; j < expected_features; ++j) {
        out << ",w" << j;
    }
    out << "\n";

    // Training loop over (X[i], y[i]) pairs
    for (int ep = 0; ep < epochs; ++ep) {
        double total_loss = 0.0;

        for (size_t i = 0; i < X.size(); ++i) {
            double z = bias;
            for (size_t j = 0; j < expected_features; ++j) {
                z += X[i][j] * weights[j];
            }

            double pred = sigmoid(z);
            double error = y[i] - pred;
            total_loss += error * error;

            // Derivative of 0.5 * (y - pred)^2 wrt z is -(y - pred) * pred * (1 - pred),
            // so ascending along +delta minimizes squared error:
            double delta = error * pred * (1.0 - pred);

            for (size_t j = 0; j < expected_features; ++j) {
                weights[j] += lr * delta * X[i][j];
            }
            bias += lr * delta;
        }

        double mse = total_loss / static_cast<double>(X.size());
        out << ep << "," << mse << "," << bias;
        for (double w : weights) {
            out << "," << w;
        }
        out << "\n";
    }

    print_vec(weights, "Final Weights");
    std::cout << "Final Bias: " << bias << "\n";

    // Evaluate predictions on loaded rows
    std::cout << "\nPredictions (threshold >= 0.5):\n";
    for (size_t i = 0; i < X.size(); ++i) {
        double z = bias;
        for (size_t j = 0; j < expected_features; ++j) {
            z += X[i][j] * weights[j];
        }
        double prob = sigmoid(z);
        int predicted_class = (prob >= 0.5) ? 1 : 0;
        std::cout << "Sample " << i << " -> prob=" << prob
                  << ", pred=" << predicted_class
                  << ", target=" << static_cast<int>(y[i]) << "\n";
    }

    return 0;
}
