#ifndef MPPI_CORE_HPP_
#define MPPI_CORE_HPP_

#include <vector>
#include <random>

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

namespace mppi {

struct alignas(16) State {
    float x;
    float y;
    float yaw;
    float v;
};

struct alignas(8) Control {
    float steer;
    float accel;
};

struct Params {
    float dt;
    float wheel_base;
    float max_steer;
    float min_accel;
    float max_accel;
    float min_speed;
    float target_speed;
    float max_speed;
    
    // Cost Weights
    float q_dist;
    float q_v;
    float q_lat;
    float q_u;
    float q_du;
    float q_collision;
    float collision_radius;
};

class MPPISolver {
public:
    MPPISolver(int K, int T, Params params);
    void update_params(Params p);
    void set_reference_path(const std::vector<float>& xs, const std::vector<float>& ys,
                            const std::vector<float>& yaws, const std::vector<float>& vs);
    void set_scan_data(const std::vector<float>& ranges, float angle_min, float angle_inc);
    Control solve(const State& current_state);
    const std::vector<State>& get_generated_trajectories() const;
    int get_K() const;
    int get_T() const;

private:
    void generate_noise();
    Control compute_optimal_control();

    int K_, T_;
    Params params_;
    std::mt19937 gen_;
    std::vector<State> states_;
    std::vector<Control> controls_;
    std::vector<Control> perturbations_;
    std::vector<float> costs_;
    std::vector<float> weights_;
    std::vector<Control> prev_controls_;
    std::vector<float> ref_xs_, ref_ys_, ref_yaws_, ref_vs_;
    std::vector<float> scan_ranges_;
    float scan_angle_min_;
    float scan_angle_inc_;
};
} // namespace mppi
#endif