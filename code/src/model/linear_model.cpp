#include "model/linear_model.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

LinearModel::LinearModel(
    int input_dim,
    int num_classes,
    int hidden_dim
) : input_dim_(input_dim),
    num_classes_(num_classes),
    hidden_dim_(hidden_dim) {
    if (input_dim_ <= 0) {
        throw std::runtime_error("input_dim must be positive");
    }

    if (num_classes_ <= 1) {
        throw std::runtime_error("num_classes must be greater than 1");
    }

    if (hidden_dim_ <= 0) {
        throw std::runtime_error("hidden_dim must be positive");
    }

    int total_dim =
        hidden_dim_ * input_dim_ +
        hidden_dim_ +
        num_classes_ * hidden_dim_ +
        num_classes_;

    w_.assign(total_dim, 0.0);

    std::mt19937 rng(42);
    std::normal_distribution<double> normal(0.0, 0.01);

    for (double& v : w_) {
        v = normal(rng);
    }

    for (int h = 0; h < hidden_dim_; ++h) {
        w_[b1_index(h)] = 0.0;
    }

    for (int c = 0; c < num_classes_; ++c) {
        w_[b2_index(c)] = 0.0;
    }
}

int LinearModel::input_dim() const {
    return input_dim_;
}

int LinearModel::num_classes() const {
    return num_classes_;
}

int LinearModel::hidden_dim() const {
    return hidden_dim_;
}

int LinearModel::dim() const {
    return static_cast<int>(w_.size());
}

int LinearModel::w1_index(int h, int feature) const {
    return h * input_dim_ + feature;
}

int LinearModel::b1_index(int h) const {
    return hidden_dim_ * input_dim_ + h;
}

int LinearModel::w2_index(int cls, int h) const {
    int offset = hidden_dim_ * input_dim_ + hidden_dim_;
    return offset + cls * hidden_dim_ + h;
}

int LinearModel::b2_index(int cls) const {
    int offset =
        hidden_dim_ * input_dim_ +
        hidden_dim_ +
        num_classes_ * hidden_dim_;

    return offset + cls;
}

double LinearModel::relu(double x) const {
    return x > 0.0 ? x : 0.0;
}

double LinearModel::relu_grad(double x) const {
    return x > 0.0 ? 1.0 : 0.0;
}

Vector LinearModel::parameters() const {
    return w_;
}

void LinearModel::set_parameters(const Vector& p) {
    if (p.size() != w_.size()) {
        throw std::runtime_error("model parameter dimension mismatch");
    }

    w_ = p;
}

void LinearModel::apply_update(const Vector& update) {
    if (update.size() != w_.size()) {
        throw std::runtime_error("update dimension mismatch");
    }

    for (std::size_t i = 0; i < w_.size(); ++i) {
        w_[i] += update[i];
    }
}

std::vector<double> LinearModel::forward_hidden(const Vector& x) const {
    if (static_cast<int>(x.size()) != input_dim_) {
        throw std::runtime_error("input dimension mismatch");
    }

    std::vector<double> h(hidden_dim_, 0.0);

    for (int j = 0; j < hidden_dim_; ++j) {
        double z = w_[b1_index(j)];

        for (int f = 0; f < input_dim_; ++f) {
            z += w_[w1_index(j, f)] * x[f];
        }

        h[j] = relu(z);
    }

    return h;
}

std::vector<double> LinearModel::logits(const Vector& x) const {
    std::vector<double> h = forward_hidden(x);

    std::vector<double> z(num_classes_, 0.0);

    for (int c = 0; c < num_classes_; ++c) {
        double value = w_[b2_index(c)];

        for (int j = 0; j < hidden_dim_; ++j) {
            value += w_[w2_index(c, j)] * h[j];
        }

        z[c] = value;
    }

    return z;
}

std::vector<double> LinearModel::softmax(const std::vector<double>& z) const {
    std::vector<double> p(z.size(), 0.0);

    double max_z = *std::max_element(z.begin(), z.end());

    double sum = 0.0;

    for (std::size_t i = 0; i < z.size(); ++i) {
        p[i] = std::exp(z[i] - max_z);
        sum += p[i];
    }

    if (sum <= 0.0) {
        throw std::runtime_error("invalid softmax denominator");
    }

    for (double& v : p) {
        v /= sum;
    }

    return p;
}

int LinearModel::predict(const Vector& x) const {
    auto p = softmax(logits(x));

    return static_cast<int>(
        std::max_element(p.begin(), p.end()) - p.begin()
    );
}

double LinearModel::loss(const std::vector<Sample>& data) const {
    if (data.empty()) {
        return 0.0;
    }

    double total = 0.0;
    const double eps = 1e-12;

    for (const auto& s : data) {
        if (s.y < 0 || s.y >= num_classes_) {
            throw std::runtime_error("label out of range in loss");
        }

        auto p = softmax(logits(s.x));

        total += -std::log(p[s.y] + eps);
    }

    return total / static_cast<double>(data.size());
}

double LinearModel::accuracy(const std::vector<Sample>& data) const {
    if (data.empty()) {
        return 0.0;
    }

    int correct = 0;

    for (const auto& s : data) {
        if (s.y < 0 || s.y >= num_classes_) {
            throw std::runtime_error("label out of range in accuracy");
        }

        if (predict(s.x) == s.y) {
            correct++;
        }
    }

    return static_cast<double>(correct) / static_cast<double>(data.size());
}

Vector LinearModel::train_and_get_update(
    const std::vector<Sample>& data,
    int epochs,
    double lr
) {
    Vector old = w_;

    if (data.empty()) {
        return sub_vec(w_, old);
    }

    for (int ep = 0; ep < epochs; ++ep) {
        for (const auto& s : data) {
            if (s.y < 0 || s.y >= num_classes_) {
                throw std::runtime_error("label out of range in training");
            }

            // ---------- forward ----------
            std::vector<double> z1(hidden_dim_, 0.0);
            std::vector<double> h(hidden_dim_, 0.0);

            for (int j = 0; j < hidden_dim_; ++j) {
                double value = w_[b1_index(j)];

                for (int f = 0; f < input_dim_; ++f) {
                    value += w_[w1_index(j, f)] * s.x[f];
                }

                z1[j] = value;
                h[j] = relu(value);
            }

            std::vector<double> z2(num_classes_, 0.0);

            for (int c = 0; c < num_classes_; ++c) {
                double value = w_[b2_index(c)];

                for (int j = 0; j < hidden_dim_; ++j) {
                    value += w_[w2_index(c, j)] * h[j];
                }

                z2[c] = value;
            }

            std::vector<double> p = softmax(z2);

            // ---------- backward ----------
            std::vector<double> dz2(num_classes_, 0.0);

            for (int c = 0; c < num_classes_; ++c) {
                dz2[c] = p[c] - ((c == s.y) ? 1.0 : 0.0);
            }

            std::vector<double> dh(hidden_dim_, 0.0);

            for (int j = 0; j < hidden_dim_; ++j) {
                double grad = 0.0;

                for (int c = 0; c < num_classes_; ++c) {
                    grad += dz2[c] * w_[w2_index(c, j)];
                }

                dh[j] = grad * relu_grad(z1[j]);
            }

            // ---------- update W2, b2 ----------
            for (int c = 0; c < num_classes_; ++c) {
                for (int j = 0; j < hidden_dim_; ++j) {
                    w_[w2_index(c, j)] -= lr * dz2[c] * h[j];
                }

                w_[b2_index(c)] -= lr * dz2[c];
            }

            // ---------- update W1, b1 ----------
            for (int j = 0; j < hidden_dim_; ++j) {
                for (int f = 0; f < input_dim_; ++f) {
                    w_[w1_index(j, f)] -= lr * dh[j] * s.x[f];
                }

                w_[b1_index(j)] -= lr * dh[j];
            }
        }
    }

    return sub_vec(w_, old);
}

std::vector<std::vector<Sample>> make_synthetic_federated_data(
    int num_clients,
    int samples_per_client,
    int input_dim,
    int num_classes
) {
    std::mt19937 rng(42);
    std::normal_distribution<double> normal(0.0, 1.0);

    std::vector<Vector> true_w(num_classes, Vector(input_dim, 0.0));
    std::vector<double> true_b(num_classes, 0.0);

    for (int c = 0; c < num_classes; ++c) {
        for (int j = 0; j < input_dim; ++j) {
            true_w[c][j] = normal(rng);
        }

        true_b[c] = normal(rng) * 0.1;
    }

    std::vector<std::vector<Sample>> all(num_clients);

    for (int client = 0; client < num_clients; ++client) {
        double client_shift = (client % 2 == 0) ? -0.5 : 0.5;

        for (int i = 0; i < samples_per_client; ++i) {
            Vector x(input_dim, 0.0);

            for (double& v : x) {
                v = normal(rng) + client_shift;
            }

            int best_label = 0;
            double best_score = -1e100;

            for (int c = 0; c < num_classes; ++c) {
                double score = dot(x, true_w[c]) + true_b[c];

                if (score > best_score) {
                    best_score = score;
                    best_label = c;
                }
            }

            all[client].push_back(Sample{x, best_label});
        }
    }

    return all;
}