#ifndef MPPI_CORE_HPP_
#define MPPI_CORE_HPP_

#include <vector>
#include <cmath>
#include <algorithm>
#include <random>
#include <iostream>
#include <omp.h>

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
    
    // Cost Weights
    float q_dist;       // 경로와의 거리 오차 (Main)
    float q_v;          // 속도 오차 (Main)
    float q_lat;        // 횡방향 가속도 (일단 0으로 설정 예정)
    float q_u;          // 입력 크기
    float q_du;         // 입력 변화율
    float q_collision;  // 충돌 비용 (일단 0으로 설정 예정)
    float collision_radius;
};

namespace kernels {

    HOST_DEVICE inline float angle_normalize(float angle) {
        while (angle > M_PI) angle -= 2.0f * M_PI;
        while (angle < -M_PI) angle += 2.0f * M_PI;
        return angle;
    }

    HOST_DEVICE inline State update_dynamics(const State& s, const Control& u, const Params& p) {
        State next_s;
        float v = s.v;
        float yaw = s.yaw;

        next_s.x = s.x + v * cosf(yaw) * p.dt;
        next_s.y = s.y + v * sinf(yaw) * p.dt;
        next_s.yaw = angle_normalize(yaw + (v / p.wheel_base) * tanf(u.steer) * p.dt);
        next_s.v = v + u.accel * p.dt;
        
        if (next_s.v < p.min_speed) next_s.v = p.min_speed;

        return next_s;
    }

    HOST_DEVICE inline float compute_cost(
        const State& s, 
        const float* ref_xs, const float* ref_ys, const float* ref_vs, int path_len,
        const float* scan_ranges, int scan_len, float scan_angle_min, float scan_angle_inc, const State& robot_pose,
        const Control& u, const Control& u_prev,
        const Params& p) 
    {
        float min_dist_sq = 1e9;
        int nearest_idx = 0;

        // 1. Path Tracking Cost (Distance Only)
        // 가장 가까운 경로점 찾기
        for(int i=0; i<path_len; ++i) {
            float dx = s.x - ref_xs[i];
            float dy = s.y - ref_ys[i];
            float dist_sq = dx*dx + dy*dy;
            if(dist_sq < min_dist_sq) {
                min_dist_sq = dist_sq;
                nearest_idx = i;
            }
        }

        float ref_v = ref_vs[nearest_idx];
        float dist_error = min_dist_sq;
        float v_error = (s.v - ref_v) * (s.v - ref_v);

        // 2. Control Costs
        // 횡방향 가속도 (q_lat이 0이면 효과 없음)
        float lat_accel = (s.v * s.v) * tanf(u.steer) / p.wheel_base;
        float lat_cost = p.q_lat * (lat_accel * lat_accel);

        float input_cost = p.q_u * (u.steer * u.steer + u.accel * u.accel);
        float d_steer = u.steer - u_prev.steer;
        float d_accel = u.accel - u_prev.accel;
        float input_delta_cost = p.q_du * (d_steer * d_steer + d_accel * d_accel);

        // 3. Collision Check (q_collision이 0보다 클 때만 수행하여 고착 방지)
        float collision_cost = 0.0f;
        if (p.q_collision > 1e-6 && scan_ranges != nullptr && scan_len > 0) {
            float dx = s.x - robot_pose.x;
            float dy = s.y - robot_pose.y;
            float local_x = dx * cosf(robot_pose.yaw) + dy * sinf(robot_pose.yaw);
            float local_y = -dx * sinf(robot_pose.yaw) + dy * cosf(robot_pose.yaw);

            float angle_to_point = atan2f(local_y, local_x);
            int idx = (int)((angle_to_point - scan_angle_min) / scan_angle_inc);

            if (idx >= 0 && idx < scan_len) {
                float obs_dist = scan_ranges[idx];
                if (!std::isinf(obs_dist) && !std::isnan(obs_dist)) {
                    // 예측 지점 좌표
                    // 장애물 좌표 (Local)
                    float obs_x = obs_dist * cosf(angle_to_point);
                    float obs_y = obs_dist * sinf(angle_to_point);

                    // 유클리드 거리 체크
                    float dx_obs = local_x - obs_x;
                    float dy_obs = local_y - obs_y;
                    float dist_sq_obs = dx_obs*dx_obs + dy_obs*dy_obs;

                    if (dist_sq_obs < (p.collision_radius * p.collision_radius)) {
                        collision_cost = 100000.0f * p.q_collision;
                    }
                }
            }
        }

        // 헤딩 에러 제거됨, 충돌 비용 조건부 적용
        return p.q_dist * dist_error + p.q_v * v_error + lat_cost + input_cost + input_delta_cost + collision_cost;
    }
} // namespace kernels

class MPPISolver {
public:
    MPPISolver(int K, int T, Params params) 
        : K_(K), T_(T), params_(params) {
        int total_size = K_ * T_;
        states_.resize(total_size);
        controls_.resize(total_size);
        perturbations_.resize(total_size);
        costs_.resize(K_);
        weights_.resize(K_);
        prev_controls_.resize(T_, {0.0f, 0.0f});
        std::random_device rd;
        gen_.seed(rd());
    }

    void update_params(Params p) { params_ = p; }

    void set_reference_path(const std::vector<float>& xs, const std::vector<float>& ys, 
                            const std::vector<float>& yaws, const std::vector<float>& vs) {
        ref_xs_ = xs; ref_ys_ = ys; ref_yaws_ = yaws; ref_vs_ = vs;
    }

    void set_scan_data(const std::vector<float>& ranges, float angle_min, float angle_inc) {
        scan_ranges_ = ranges;
        scan_angle_min_ = angle_min;
        scan_angle_inc_ = angle_inc;
    }

    Control solve(const State& current_state) {
        generate_noise();
        
        #pragma omp parallel for
        for (int k = 0; k < K_; ++k) {
            State x = current_state;
            float total_cost = 0.0f;
            Control last_u = prev_controls_[0];

            for (int t = 0; t < T_; ++t) {
                int idx = k * T_ + t;
                Control u = prev_controls_[t];
                u.steer += perturbations_[idx].steer;
                u.accel += perturbations_[idx].accel;
                
                u.steer = std::max(-params_.max_steer, std::min(params_.max_steer, u.steer));
                u.accel = std::max(params_.min_accel, std::min(params_.max_accel, u.accel));

                controls_[idx] = u;
                states_[idx] = x;
                x = kernels::update_dynamics(x, u, params_);

                if (!ref_xs_.empty()) {
                    total_cost += kernels::compute_cost(
                        x, ref_xs_.data(), ref_ys_.data(), ref_vs_.data(), (int)ref_xs_.size(),
                        scan_ranges_.data(), (int)scan_ranges_.size(), scan_angle_min_, scan_angle_inc_, current_state,
                        u, last_u, params_
                    );
                }
                last_u = u;
            }
            costs_[k] = total_cost;
        }
        return compute_optimal_control();
    }

    const std::vector<State>& get_generated_trajectories() const { return states_; }
    int get_K() const { return K_; }
    int get_T() const { return T_; }

private:
    void generate_noise() {
        std::normal_distribution<float> dist_steer(0.0f, 0.25f); // 노이즈 약간 줄임
        std::normal_distribution<float> dist_accel(0.0f, 0.4f);
        for(auto& p : perturbations_) {
            p.steer = dist_steer(gen_);
            p.accel = dist_accel(gen_);
        }
    }

    Control compute_optimal_control() {
        float min_cost = *std::min_element(costs_.begin(), costs_.end());
        float lambda = 1.0f; // 민감도 조절 (기본값)
        float sum_weights = 0.0f;

        for (int k = 0; k < K_; ++k) {
            weights_[k] = expf(-(costs_[k] - min_cost) / lambda);
            sum_weights += weights_[k];
        }

        Control optimal_perturbation = {0.0f, 0.0f};
        // Zero Division 방지
        if (sum_weights < 1e-6) sum_weights = 1e-6;

        for (int k = 0; k < K_; ++k) {
            float w = weights_[k] / sum_weights;
            optimal_perturbation.steer += w * perturbations_[k * T_].steer;
            optimal_perturbation.accel += w * perturbations_[k * T_].accel;
        }

        Control final_u = prev_controls_[0];
        final_u.steer += optimal_perturbation.steer;
        final_u.accel += optimal_perturbation.accel;

        for(int t = 0; t < T_ - 1; ++t) {
            prev_controls_[t] = prev_controls_[t+1];
        }
        prev_controls_[T_-1] = prev_controls_[T_-2];
        
        final_u.steer = std::max(-params_.max_steer, std::min(params_.max_steer, final_u.steer));
        final_u.accel = std::max(params_.min_accel, std::min(params_.max_accel, final_u.accel));

        return final_u;
    }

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
    float scan_angle_min_, scan_angle_inc_;
};
} // namespace mppi
#endif