# Sigmoid Binary Classifier (C++)

A from-scratch C++ binary classifier with a single sigmoid output neuron. It trains with binary cross-entropy and gradient descent, normalizes features using training-set statistics, and reports performance on a held-out validation split.

## Features

- Reads whitespace-separated datasets from `a.txt` (last column is the binary target).
- Validates numeric input and requires targets to be `0` or `1`.
- Uses a deterministic 80/20 shuffled train/validation split and fixed random seed.
- Standardizes features using training-set means and standard deviations.
- Trains with binary cross-entropy and the logistic-regression gradient.
- Writes per-epoch training and validation metrics to `training_log.csv`.
- Reports validation probabilities, predicted classes, and accuracy.

## Requirements

A C++17-compatible compiler, such as `g++`.

## Build and run

From the repository directory:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic trainii.cpp -o trainii
./trainii
```

The program reads `./a.txt` and writes `training_log.csv` in the current directory.

## Dataset format

Each non-empty line in `a.txt` contains one or more numeric features followed by a target (`0` or `1`), separated by whitespace. Every row must have the same number of features. For example:

```text
0.2 1.4 0
1.1 0.3 1
0.7 0.8 0
1.8 1.2 1
```

At least two valid samples are needed to create training and validation sets. For useful validation results, provide enough examples of both classes in the dataset.

## Output

`training_log.csv` includes the epoch, training binary cross-entropy, validation binary cross-entropy, validation accuracy, bias, and model weights. The program also prints predictions for the validation samples.

## Notes

The fixed seed makes the split, initialization, and sample order reproducible. The validation split is randomly shuffled, not stratified; for small or imbalanced datasets it may not contain examples of both classes. This is a simple educational classifier, not a deep neural network.

## License

See [LICENSE](LICENSE).
