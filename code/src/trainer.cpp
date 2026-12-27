// C interface to the local SGD routine. The driver supplies the current
// global parameters and a row-major batch of examples from one client.
#include "model/linear_model.hpp"

#include <algorithm>
#include <vector>

#ifdef _WIN32
#define EXTERN extern "C" __declspec(dllexport)
#else
#define EXTERN extern "C" __attribute__((visibility("default")))
#endif

EXTERN int train(int nf, int n, double lr, const double* features, const int* labels,
                 const double* theta, double* out) {
    LinearModel model(nf, 10, 16);
    if (!n) {
        const auto weights = model.parameters();
        std::copy(weights.begin(), weights.end(), out);
        return model.dim();
    }
    model.set_parameters(Vector(theta, theta + model.dim()));
    std::vector<Sample> data;
    data.reserve(n);
    for (int i = 0; i < n; ++i) {
        const double* row = features + i * nf;
        data.push_back(Sample{Vector(row, row + nf), labels[i]});
    }
    const auto update = model.train_and_get_update(data, 1, lr);
    std::copy(update.begin(), update.end(), out);
    return model.dim();
}
