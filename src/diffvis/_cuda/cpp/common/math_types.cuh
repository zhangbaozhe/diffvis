// =============================================================================
// Minimal host/device 3D vector math primitives for diffvis::_cuda.
// =============================================================================

#pragma once

#include <cmath>
#include <type_traits>

#ifdef __CUDACC__
#define DIFFVIS_HD __host__ __device__
#else
#define DIFFVIS_HD
#endif

namespace diffvis::cuda {

template <typename T>
struct Vec3 {
  static_assert(std::is_floating_point_v<T>, "Vec3 requires floating-point T");
  T x{T(0)};
  T y{T(0)};
  T z{T(0)};

  DIFFVIS_HD constexpr Vec3() = default;
  DIFFVIS_HD constexpr Vec3(T x_in, T y_in, T z_in)
      : x(x_in), y(y_in), z(z_in) {}

  DIFFVIS_HD constexpr Vec3 operator+(const Vec3& rhs) const {
    return {x + rhs.x, y + rhs.y, z + rhs.z};
  }
  DIFFVIS_HD constexpr Vec3 operator-(const Vec3& rhs) const {
    return {x - rhs.x, y - rhs.y, z - rhs.z};
  }
  DIFFVIS_HD constexpr Vec3 operator-() const { return {-x, -y, -z}; }
  DIFFVIS_HD constexpr Vec3 operator*(T s) const {
    return {x * s, y * s, z * s};
  }
  DIFFVIS_HD constexpr Vec3& operator+=(const Vec3& rhs) {
    x += rhs.x;
    y += rhs.y;
    z += rhs.z;
    return *this;
  }
  DIFFVIS_HD constexpr Vec3& operator-=(const Vec3& rhs) {
    x -= rhs.x;
    y -= rhs.y;
    z -= rhs.z;
    return *this;
  }
};

template <typename T>
DIFFVIS_HD constexpr Vec3<T> operator*(T s, const Vec3<T>& v) {
  return v * s;
}

template <typename T>
DIFFVIS_HD constexpr T Dot(const Vec3<T>& a, const Vec3<T>& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

}  // namespace diffvis::cuda
