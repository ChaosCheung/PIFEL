#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

using Vector = std::vector<double>;
using Matrix = std::vector<std::vector<double>>;

struct Sample {
    Vector x;
    int y;
};

inline void check_same_size(const Vector& a, const Vector& b, const char* msg) {
    if (a.size() != b.size()) {
        throw std::runtime_error(msg);
    }
}

inline double dot(const Vector& a, const Vector& b) {
    check_same_size(a, b, "dot dimension mismatch");

    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline double norm2(const Vector& a) {
    return std::sqrt(dot(a, a));
}

inline Vector add_vec(const Vector& a, const Vector& b) {
    check_same_size(a, b, "add_vec dimension mismatch");

    Vector r(a.size(), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        r[i] = a[i] + b[i];
    }
    return r;
}

inline Vector sub_vec(const Vector& a, const Vector& b) {
    check_same_size(a, b, "sub_vec dimension mismatch");

    Vector r(a.size(), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        r[i] = a[i] - b[i];
    }
    return r;
}

inline Vector scale_vec(const Vector& a, double s) {
    Vector r(a.size(), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        r[i] = a[i] * s;
    }
    return r;
}

inline Vector div_vec(const Vector& a, double s) {
    if (std::fabs(s) < 1e-12) {
        throw std::runtime_error("division by zero");
    }

    Vector r(a.size(), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        r[i] = a[i] / s;
    }
    return r;
}

inline Vector zeros(std::size_t n) {
    return Vector(n, 0.0);
}

inline Vector mat_vec_mul(const Matrix& A, const Vector& x) {
    if (A.empty()) {
        return {};
    }

    if (A[0].size() != x.size()) {
        throw std::runtime_error("matrix-vector dimension mismatch");
    }

    Vector y(A.size(), 0.0);

    for (std::size_t i = 0; i < A.size(); ++i) {
        if (A[i].size() != x.size()) {
            throw std::runtime_error("inconsistent matrix row dimension");
        }

        for (std::size_t j = 0; j < x.size(); ++j) {
            y[i] += A[i][j] * x[j];
        }
    }

    return y;
}

inline bool almost_equal_vec(const Vector& a, const Vector& b, double eps = 1e-6) {
    if (a.size() != b.size()) {
        return false;
    }

    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i] - b[i]) > eps) {
            return false;
        }
    }

    return true;
}