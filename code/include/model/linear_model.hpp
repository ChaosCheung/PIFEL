#pragma once

#include <vector>

#include "types.hpp"

class LinearModel {
public:
    LinearModel(
        int input_dim,
        int num_classes = 2,
        int hidden_dim = 16
    );

    int input_dim() const;
    int num_classes() const;
    int hidden_dim() const;
    int dim() const;

    Vector parameters() const;
    void set_parameters(const Vector& p);
    void apply_update(const Vector& update);

    std::vector<double> forward_hidden(const Vector& x) const;
    std::vector<double> logits(const Vector& x) const;
    std::vector<double> softmax(const std::vector<double>& z) const;

    int predict(const Vector& x) const;
    double loss(const std::vector<Sample>& data) const;
    double accuracy(const std::vector<Sample>& data) const;

    Vector train_and_get_update(
        const std::vector<Sample>& data,
        int epochs,
        double lr
    );

private:
    int input_dim_;
    int num_classes_;
    int hidden_dim_;

    Vector w_;

    int w1_index(int h, int feature) const;
    int b1_index(int h) const;
    int w2_index(int cls, int h) const;
    int b2_index(int cls) const;

    double relu(double x) const;
    double relu_grad(double x) const;
};

std::vector<std::vector<Sample>> make_synthetic_federated_data(
    int num_clients,
    int samples_per_client,
    int input_dim,
    int num_classes
);