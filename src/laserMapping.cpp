// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include <omp.h>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <csignal>
#include <unistd.h>
#include <Python.h>
#include <so3_math.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include "IMU_Processing.hpp"
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include "preprocess.h"
#include <ikd-Tree/ikd_Tree.h>
#include <glog/logging.h>
#define INIT_TIME           (0.1)
#define LASER_POINT_COV     (0.001)
#define MAXN                (720000)
#define PUBFRAME_PERIOD     (20)

/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   runtime_pos_log = false, pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_save_interval = -1, pcd_index = 0;
bool   point_selected_surf[100000] = {0};
bool   lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;

// Global cleaned cloud
PointCloudXYZI::Ptr laserCloudCleaned;
ros::Publisher pubCleanedCloud;
vector<double> fused_scores;

// Specular-aware parameters
bool   specular_enable = true, specular_quarantine_enable = true;
bool   specular_pose_opt_enable = true;
bool   specular_measurement_weight_enable = true;
double specular_residual_scale = 1.0;
double specular_nn_spread_scale = 1.0;
double specular_scan_score_weight = 0.3;
double specular_residual_weight = 0.4;
double specular_nn_spread_weight = 0.3;
double specular_symmetry_weight = 0.35;
double specular_min_measurement_weight = 0.2;
double specular_quarantine_threshold = 0.45;
double specular_symmetry_search_radius = 0.25;
double specular_symmetry_ray_prior = 0.15;
double specular_pose_opt_min_score = 0.45;
double specular_pose_opt_weight = 0.70;
int    specular_symmetry_min_support = 2;

// Specular clustering and plane parameters
double specular_cluster_tolerance = 0.5;
int    specular_min_cluster_size = 10;
int    specular_max_cluster_size = 10000;
int    specular_min_plane_points = 20;
double specular_plane_distance_threshold = 0.02;
double specular_plane_score_threshold = 0.35;
double min_plane_width = 0.5;
double min_plane_height = 0.5;
double min_plane_area = 1.0;
int plane_stable_threshold = 5;

// Specular plane structure
struct SpecularPlane {
    Eigen::Vector4f coefficients;   // ax + by + cz + d = 0
    Eigen::Vector4f centroid;
    Eigen::Vector4f bbox_min;
    Eigen::Vector4f bbox_max;
    float avg_score;
    int point_count;

    // 平面局部坐标系
    Eigen::Vector3f u_dir;
    Eigen::Vector3f v_dir;
    float u_min, u_max;
    float v_min, v_max;

    // 稳定计数
    int stable_count = 1;
};

// Specular history and clustering
PointCloudXYZI::Ptr specular_frame;  // Current frame specular points
deque<PointCloudXYZI::Ptr> specular_history;  // History queue
PointCloudXYZI::Ptr specular_history_cloud(new PointCloudXYZI());  // Fused history cloud
vector<SpecularPlane> specular_planes;  // Detected specular planes
vector<SpecularPlane> tracked_specular_planes;  // Temporally tracked candidates
vector<SpecularPlane> confirmed_specular_planes;  // Confirmed stable planes
int specular_confirm_min_stable = 3;
float specular_surface_eps = 0.05f;
int specular_rebuild_interval = 20;
int specular_rebuild_counter = 0;
int specular_min_map_keep_points = 100;
float specular_min_plane_width = 0.3f;
float specular_min_plane_height = 0.3f;
float specular_match_angle_deg = 10.0f;
float specular_match_dist = 0.3f;
int specular_history_length = 10;  // Max history frames

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<PointCloudXYZI::Ptr>        lidar_buffer;
deque<sensor_msgs::Imu::ConstPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr featsFromCleanedMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
vect3 pos_lid;

nav_msgs::Path path;
nav_msgs::Odometry odomAftMapped;
geometry_msgs::Quaternion geoQuat;
geometry_msgs::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

void SigHandle(int sig)
{
    flg_exit = true;
    ROS_WARN("catch sig %d", sig);
    sig_buffer.notify_all();
}

static inline void build_plane_basis(
    const Eigen::Vector3f &normal,
    Eigen::Vector3f &u_dir,
    Eigen::Vector3f &v_dir)
{
    Eigen::Vector3f ref = (fabs(normal.z()) < 0.9f) ? Eigen::Vector3f(0,0,1) : Eigen::Vector3f(1,0,0);
    u_dir = normal.cross(ref).normalized();
    v_dir = normal.cross(u_dir).normalized();
}

static inline bool finite_plane_ray_hit(
    const PointType &pt_world,
    const Eigen::Vector3d &lidar_origin,
    const SpecularPlane &plane,
    Eigen::Vector3f *hit_out = nullptr,
    float *ray_ratio_out = nullptr)
{
    Eigen::Vector3f o(lidar_origin.x(), lidar_origin.y(), lidar_origin.z());
    Eigen::Vector3f p(pt_world.x, pt_world.y, pt_world.z);
    Eigen::Vector3f ray = p - o;
    float ray_len = ray.norm();
    if (ray_len < 1e-6f) return false;

    Eigen::Vector3f n(plane.coefficients.x(), plane.coefficients.y(), plane.coefficients.z());
    float d = plane.coefficients.w();

    float denom = n.dot(ray);
    if (fabs(denom) < 1e-6f) return false;

    float t = -(n.dot(o) + d) / denom;
    if (t <= 0.0f || t >= 1.0f) return false;

    Eigen::Vector3f hit_pt = o + t * ray;

    Eigen::Vector3f c = plane.centroid.head<3>();
    Eigen::Vector3f rel = hit_pt - c;
    float u = rel.dot(plane.u_dir);
    float v = rel.dot(plane.v_dir);

    if (u < plane.u_min || u > plane.u_max ||
        v < plane.v_min || v > plane.v_max)
    {
        return false;
    }

    if (hit_out) *hit_out = hit_pt;
    if (ray_ratio_out) *ray_ratio_out = t;
    return true;
}

bool is_point_occluded_by_mirror(
    const PointType &pt_world,
    const Eigen::Vector3d &lidar_origin,
    const vector<SpecularPlane> &planes)
{
    for (const auto &plane : planes)
    {
        if (finite_plane_ray_hit(pt_world, lidar_origin, plane))
            return true;
    }
    return false;
}

bool is_point_on_mirror_surface(
    const PointType &pt_world,
    const vector<SpecularPlane> &planes)
{
    Eigen::Vector3f p(pt_world.x, pt_world.y, pt_world.z);

    for (const auto &plane : planes)
    {
        Eigen::Vector3f n(plane.coefficients.x(), plane.coefficients.y(), plane.coefficients.z());
        float d = plane.coefficients.w();
        float dist = fabs(n.dot(p) + d) / (n.norm() + 1e-6f);

        if (dist > specular_surface_eps) continue;

        Eigen::Vector3f c = plane.centroid.head<3>();
        Eigen::Vector3f rel = p - c;
        float u = rel.dot(plane.u_dir);
        float v = rel.dot(plane.v_dir);

        if (u >= plane.u_min && u <= plane.u_max &&
            v >= plane.v_min && v <= plane.v_max)
        {
            return true;
        }
    }
    return false;
}

struct MirrorProjection {
    bool valid = false;
    PointType point;
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    double score = 0.0;
};

MirrorProjection project_point_through_mirror(
    const PointType &pt_world,
    const Eigen::Vector3d &lidar_origin)
{
    MirrorProjection best;
    if (confirmed_specular_planes.empty()) return best;

    for (const auto &plane : confirmed_specular_planes)
    {
        float ray_ratio = 0.0f;
        if (!finite_plane_ray_hit(pt_world, lidar_origin, plane, nullptr, &ray_ratio))
            continue;

        Eigen::Vector3f n(plane.coefficients.x(), plane.coefficients.y(), plane.coefficients.z());
        float n_norm = n.norm();
        if (n_norm < 1e-6f) continue;
        n /= n_norm;
        float d = plane.coefficients.w() / n_norm;

        Eigen::Vector3f p(pt_world.x, pt_world.y, pt_world.z);
        float signed_dist = n.dot(p) + d;
        Eigen::Vector3f mirrored = p - 2.0f * signed_dist * n;

        PointType mirrored_pt;
        mirrored_pt.x = mirrored.x();
        mirrored_pt.y = mirrored.y();
        mirrored_pt.z = mirrored.z();

        PointVector support_points;
        vector<float> support_sqdist(NUM_MATCH_POINTS);
        ikdtree.Nearest_Search(mirrored_pt, NUM_MATCH_POINTS, support_points, support_sqdist);

        int support_count = 0;
        double radius_sq = specular_symmetry_search_radius * specular_symmetry_search_radius;
        size_t support_size = min(support_points.size(), support_sqdist.size());
        for (size_t i = 0; i < support_size; i++)
        {
            if (support_sqdist[i] <= radius_sq) support_count++;
        }

        double support_score = 0.0;
        if (support_count >= specular_symmetry_min_support && support_size > 0)
        {
            double nearest_dist = sqrt(max(0.0f, support_sqdist[0]));
            double distance_score = max(0.0, 1.0 - nearest_dist / max(1e-6, specular_symmetry_search_radius));
            double count_score = min(1.0, support_count / static_cast<double>(NUM_MATCH_POINTS));
            support_score = 0.65 * distance_score + 0.35 * count_score;
        }

        double ray_score = max(0.0, min(1.0, 1.0 - static_cast<double>(ray_ratio)));
        double symmetry_score = max(specular_symmetry_ray_prior * ray_score, support_score);
        symmetry_score = max(0.0, min(1.0, symmetry_score));

        if (symmetry_score > best.score)
        {
            best.valid = true;
            best.point = mirrored_pt;
            best.normal = Eigen::Vector3d(n.x(), n.y(), n.z());
            best.score = symmetry_score;
        }
    }

    return best;
}

double compute_mirror_symmetry_score(
    const PointType &pt_world,
    const Eigen::Vector3d &lidar_origin)
{
    return project_point_through_mirror(pt_world, lidar_origin).score;
}

inline void dump_lio_state_to_log(FILE *fp)  
{
    V3D rot_ang(Log(state_point.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2));                   // Angle
    fprintf(fp, "%lf %lf %lf ", state_point.pos(0), state_point.pos(1), state_point.pos(2)); // Pos  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // omega  
    fprintf(fp, "%lf %lf %lf ", state_point.vel(0), state_point.vel(1), state_point.vel(2)); // Vel  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // Acc  
    fprintf(fp, "%lf %lf %lf ", state_point.bg(0), state_point.bg(1), state_point.bg(2));    // Bias_g  
    fprintf(fp, "%lf %lf %lf ", state_point.ba(0), state_point.ba(1), state_point.ba(2));    // Bias_a  
    fprintf(fp, "%lf %lf %lf ", state_point.grav[0], state_point.grav[1], state_point.grav[2]); // Bias_a  
    fprintf(fp, "\r\n");  
    fflush(fp);
}

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
    po->normal_x = pi->normal_x;
    po->normal_y = pi->normal_y;
    po->normal_z = pi->normal_z;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
    po->normal_x = pi->normal_x;
    po->normal_y = pi->normal_y;
    po->normal_z = pi->normal_z;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
    po->normal_x = pi->normal_x;
    po->normal_y = pi->normal_y;
    po->normal_z = pi->normal_z;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
    // for (int i = 0; i < points_history.size(); i++) _featsArray->push_back(points_history[i]);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;    
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm.size() > 0) kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::PointCloud2::ConstPtr &msg) 
{
    mtx_buffer.lock();
    scan_count ++;
    double preprocess_start_time = omp_get_wtime();
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(msg->header.stamp.toSec());
    last_timestamp_lidar = msg->header.stamp.toSec();
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;

void imu_cbk(const sensor_msgs::Imu::ConstPtr &msg_in) 
{
    publish_count ++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = \
        ros::Time().fromSec(timediff_lidar_wrt_imu + msg_in->header.stamp.toSec());
    }

    msg->header.stamp = ros::Time().fromSec(msg_in->header.stamp.toSec() - time_diff_lidar_to_imu);

    double timestamp = msg->header.stamp.toSec();

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        ROS_WARN("imu loop back, clear buffer");
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double lidar_mean_scantime = 0.0;
int    scan_num = 0;
bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();
        if (meas.lidar->points.size() <= 1) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            ROS_WARN("Too few input point cloud!\n");
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num ++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    double imu_time = imu_buffer.front()->header.stamp.toSec();
    meas.imu.clear();
    while ((!imu_buffer.empty()) && (imu_time < lidar_end_time))
    {
        imu_time = imu_buffer.front()->header.stamp.toSec();
        if(imu_time > lidar_end_time) break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    lidar_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    return true;
}

int process_increments = 0;
void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);

    laserCloudCleaned->clear();

    for (int i = 0; i < feats_down_size; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));

        if (specular_enable && specular_quarantine_enable)
        {
            // Delete mirror surface points
            if (is_point_on_mirror_surface(feats_down_world->points[i], confirmed_specular_planes))
                continue;

            // Delete mirror occluded points
            Eigen::Vector3d lidar_origin(pos_lid(0), pos_lid(1), pos_lid(2));
            if (is_point_occluded_by_mirror(feats_down_world->points[i], lidar_origin, confirmed_specular_planes))
                continue;

            // Specular quarantine threshold check
            if (fused_scores[i] > specular_quarantine_threshold)
                continue;
        }

        // Add to cleaned cloud
        laserCloudCleaned->push_back(feats_down_world->points[i]);

        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false); 
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time = omp_get_wtime() - st_time;
}

void update_specular_history()
{
    // Push current frame to history (skip empty frames)
    if (specular_frame && !specular_frame->empty())
    {
        specular_history.push_back(specular_frame);
    }
    
    // Control history length
    while (specular_history.size() > specular_history_length)
    {
        specular_history.pop_front();
    }
    
    // Clear and rebuild history cloud with temporal decay
    specular_history_cloud->clear();
    int frame_count = specular_history.size();
    for (int i = 0; i < frame_count; i++)
    {
        auto &frame = specular_history[i];
        if (frame && !frame->empty())
        {
            // Temporal decay: newer frames have higher weight
            float decay_factor = static_cast<float>(i + 1) / frame_count;  // 1/frame_count to 1.0
            
            for (auto &pt : frame->points)
            {
                PointType decayed_pt = pt;
                decayed_pt.intensity *= decay_factor;
                specular_history_cloud->push_back(decayed_pt);
            }
        }
    }
}

vector<PointCloudXYZI::Ptr> extract_specular_clusters()
{
    vector<PointCloudXYZI::Ptr> clusters;
    
    if (specular_history_cloud->empty())
    {
        return clusters;
    }
    
    // PCL Euclidean clustering
    pcl::search::KdTree<PointType>::Ptr tree(new pcl::search::KdTree<PointType>);
    tree->setInputCloud(specular_history_cloud);
    
    vector<pcl::PointIndices> cluster_indices;
    pcl::EuclideanClusterExtraction<PointType> ec;
    ec.setClusterTolerance(specular_cluster_tolerance);  // Distance tolerance
    ec.setMinClusterSize(specular_min_cluster_size);     // Minimum cluster size
    ec.setMaxClusterSize(specular_max_cluster_size);  // Maximum cluster size
    ec.setSearchMethod(tree);
    ec.setInputCloud(specular_history_cloud);
    ec.extract(cluster_indices);
    
    // Extract clusters
    for (auto &indices : cluster_indices)
    {
        PointCloudXYZI::Ptr cluster(new PointCloudXYZI());
        for (auto &idx : indices.indices)
        {
            cluster->push_back(specular_history_cloud->points[idx]);
        }
        clusters.push_back(cluster);
    }
    
    return clusters;
}

void update_confirmed_specular_planes(const vector<SpecularPlane> &detected_planes)
{
    vector<SpecularPlane> updated;
    vector<bool> tracked_matched(tracked_specular_planes.size(), false);

    for (const auto &curr : detected_planes)
    {
        bool matched = false;
        Eigen::Vector3f n1(curr.coefficients.x(), curr.coefficients.y(), curr.coefficients.z());
        n1.normalize();

        for (size_t old_idx = 0; old_idx < tracked_specular_planes.size(); old_idx++)
        {
            if (tracked_matched[old_idx]) continue;

            const auto &old = tracked_specular_planes[old_idx];
            Eigen::Vector3f n2(old.coefficients.x(), old.coefficients.y(), old.coefficients.z());
            n2.normalize();

            float cosang = fabs(n1.dot(n2));
            cosang = std::min(1.0f, std::max(-1.0f, cosang));
            float angle_deg = acos(cosang) * 180.0f / M_PI;

            float dist = (curr.centroid.head<3>() - old.centroid.head<3>()).norm();

            if (angle_deg < specular_match_angle_deg && dist < specular_match_dist)
            {
                SpecularPlane merged = curr;
                merged.stable_count = old.stable_count + 1;
                updated.push_back(merged);
                tracked_matched[old_idx] = true;
                matched = true;
                break;
            }
        }

        if (!matched)
        {
            SpecularPlane fresh = curr;
            fresh.stable_count = 1;
            updated.push_back(fresh);
        }
    }

    for (size_t i = 0; i < tracked_specular_planes.size(); i++)
    {
        if (!tracked_matched[i] && tracked_specular_planes[i].stable_count > 1)
        {
            SpecularPlane decayed = tracked_specular_planes[i];
            decayed.stable_count -= 1;
            updated.push_back(decayed);
        }
    }

    tracked_specular_planes.swap(updated);
    confirmed_specular_planes.clear();
    for (const auto &p : tracked_specular_planes)
    {
        if (p.stable_count >= specular_confirm_min_stable)
            confirmed_specular_planes.push_back(p);
    }
}

void purge_mirror_occluded_points_from_map()
{
    PointVector().swap(ikdtree.PCL_Storage);
    ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);

    PointVector kept_points;
    kept_points.reserve(ikdtree.PCL_Storage.size());

    for (const auto &pt : ikdtree.PCL_Storage)
    {
        Eigen::Vector3d lidar_origin(pos_lid(0), pos_lid(1), pos_lid(2));

        if (is_point_on_mirror_surface(pt, confirmed_specular_planes))
            continue;

        if (is_point_occluded_by_mirror(pt, lidar_origin, confirmed_specular_planes))
            continue;

        kept_points.push_back(pt);
    }

    if (kept_points.size() < static_cast<size_t>(specular_min_map_keep_points))
    {
        ROS_WARN_THROTTLE(1.0, "Skip mirror map purge: only %zu points would remain.", kept_points.size());
        return;
    }

    ikdtree.Build(kept_points);
}

void extract_specular_planes(const vector<PointCloudXYZI::Ptr> &clusters)
{
    specular_planes.clear();

    for (auto &cluster : clusters)
    {
        if (cluster->size() < specular_min_plane_points) continue;

        pcl::SACSegmentation<PointType> seg;
        pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
        pcl::PointIndices::Ptr inliers(new pcl::PointIndices);

        seg.setOptimizeCoefficients(true);
        seg.setModelType(pcl::SACMODEL_PLANE);
        seg.setMethodType(pcl::SAC_RANSAC);
        seg.setDistanceThreshold(specular_plane_distance_threshold);
        seg.setInputCloud(cluster);
        seg.segment(*inliers, *coefficients);

        if (inliers->indices.size() < specular_min_plane_points) continue;

        float total_score = 0.0f;
        for (auto &idx : inliers->indices)
            total_score += cluster->points[idx].intensity;
        float avg_score = total_score / inliers->indices.size();

        if (avg_score < specular_plane_score_threshold) continue;

        Eigen::Vector4f centroid(0, 0, 0, 0);
        Eigen::Vector4f bbox_min(FLT_MAX, FLT_MAX, FLT_MAX, 0);
        Eigen::Vector4f bbox_max(-FLT_MAX, -FLT_MAX, -FLT_MAX, 0);

        for (auto &idx : inliers->indices)
        {
            const PointType &pt = cluster->points[idx];
            centroid += Eigen::Vector4f(pt.x, pt.y, pt.z, 0);
            bbox_min = bbox_min.cwiseMin(Eigen::Vector4f(pt.x, pt.y, pt.z, 0));
            bbox_max = bbox_max.cwiseMax(Eigen::Vector4f(pt.x, pt.y, pt.z, 0));
        }
        centroid /= inliers->indices.size();

        Eigen::Vector3f n(coefficients->values[0], coefficients->values[1], coefficients->values[2]);
        n.normalize();

        Eigen::Vector3f u_dir, v_dir;
        build_plane_basis(n, u_dir, v_dir);

        float u_min = FLT_MAX, u_max = -FLT_MAX;
        float v_min = FLT_MAX, v_max = -FLT_MAX;

        Eigen::Vector3f c = centroid.head<3>();
        for (auto &idx : inliers->indices)
        {
            Eigen::Vector3f p(cluster->points[idx].x, cluster->points[idx].y, cluster->points[idx].z);
            Eigen::Vector3f rel = p - c;
            float u = rel.dot(u_dir);
            float v = rel.dot(v_dir);
            u_min = std::min(u_min, u);
            u_max = std::max(u_max, u);
            v_min = std::min(v_min, v);
            v_max = std::max(v_max, v);
        }

        float width = u_max - u_min;
        float height = v_max - v_min;
        if (width < specular_min_plane_width || height < specular_min_plane_height)
            continue;

        SpecularPlane plane;
        plane.coefficients = Eigen::Vector4f(coefficients->values[0], coefficients->values[1],
                                             coefficients->values[2], coefficients->values[3]);
        plane.centroid = centroid;
        plane.bbox_min = bbox_min;
        plane.bbox_max = bbox_max;
        plane.avg_score = avg_score;
        plane.point_count = inliers->indices.size();
        plane.u_dir = u_dir;
        plane.v_dir = v_dir;
        plane.u_min = u_min;
        plane.u_max = u_max;
        plane.v_min = v_min;
        plane.v_max = v_max;
        plane.stable_count = 1;

        specular_planes.push_back(plane);
    }

    update_confirmed_specular_planes(specular_planes);
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI(500000, 1));
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
void publish_frame_world(const ros::Publisher & pubLaserCloudFull, const PointCloudXYZI::Ptr & laserCloudCleaned, const ros::Publisher & pubLaserCloudCleaned)
{
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }

        // Filter occluded points for full cloud
        PointCloudXYZI::Ptr laserCloudWorldFiltered(new PointCloudXYZI());
        Eigen::Vector3d lidar_origin(pos_lid(0), pos_lid(1), pos_lid(2));

        for (const auto &pt : laserCloudWorld->points)
        {
            if (is_point_on_mirror_surface(pt, confirmed_specular_planes))
                continue;

            if (is_point_occluded_by_mirror(pt, lidar_origin, confirmed_specular_planes))
                continue;

            laserCloudWorldFiltered->push_back(pt);
        }

        sensor_msgs::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorldFiltered, laserCloudmsg);
        laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull.publish(laserCloudmsg);

        // Filter cleaned cloud
        PointCloudXYZI::Ptr laserCloudCleanedFiltered(new PointCloudXYZI());
        for (const auto &pt : *laserCloudCleaned)
        {
            if (is_point_on_mirror_surface(pt, confirmed_specular_planes))
                continue;

            if (is_point_occluded_by_mirror(pt, lidar_origin, confirmed_specular_planes))
                continue;

            laserCloudCleanedFiltered->push_back(pt);
        }

        // Publish cleaned cloud (already in world frame)
        sensor_msgs::PointCloud2 laserCloudCleanedMsg;
        pcl::toROSMsg(*laserCloudCleanedFiltered, laserCloudCleanedMsg);
        laserCloudCleanedMsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudCleanedMsg.header.frame_id = "camera_init";
        pubLaserCloudCleaned.publish(laserCloudCleanedMsg);

        publish_count -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    if (pcd_save_en)
    {
        int size = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&feats_undistort->points[i], \
                                &laserCloudWorld->points[i]);
        }
        *pcl_wait_save += *laserCloudWorld;

        static int scan_wait_num = 0;
        scan_wait_num ++;
        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0  && scan_wait_num >= pcd_save_interval)
        {
            pcd_index ++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
}

void publish_frame_body(const ros::Publisher & pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body.publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_effect_world(const ros::Publisher & pubLaserCloudEffect)
{
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(effct_feat_num, 1));
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], \
                            &laserCloudWorld->points[i]);
    }
    sensor_msgs::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudFullRes3.header.frame_id = "camera_init";
    pubLaserCloudEffect.publish(laserCloudFullRes3);
}

void publish_map(const ros::Publisher & pubLaserCloudMap)
{
    sensor_msgs::PointCloud2 laserCloudMap;
    pcl::toROSMsg(*featsFromMap, laserCloudMap);
    laserCloudMap.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudMap.header.frame_id = "camera_init";
    pubLaserCloudMap.publish(laserCloudMap);
}

void publish_cleaned_map(const ros::Publisher & pubLaserCloudCleanedMap)
{
    sensor_msgs::PointCloud2 laserCloudMapCleaned;
    pcl::toROSMsg(*featsFromCleanedMap, laserCloudMapCleaned);
    laserCloudMapCleaned.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudMapCleaned.header.frame_id = "camera_init";
    pubLaserCloudCleanedMap.publish(laserCloudMapCleaned);
}

void publish_specular_frame(const ros::Publisher & pubSpecularFrame)
{
    if (!specular_frame || specular_frame->empty()) return;
    
    sensor_msgs::PointCloud2 cloud_msg;
    pcl::toROSMsg(*specular_frame, cloud_msg);
    cloud_msg.header.stamp = ros::Time().fromSec(lidar_end_time);
    cloud_msg.header.frame_id = "camera_init";
    pubSpecularFrame.publish(cloud_msg);
}

void publish_specular_history(const ros::Publisher & pubSpecularHistory)
{
    if (specular_history_cloud->empty()) return;
    
    sensor_msgs::PointCloud2 cloud_msg;
    pcl::toROSMsg(*specular_history_cloud, cloud_msg);
    cloud_msg.header.stamp = ros::Time().fromSec(lidar_end_time);
    cloud_msg.header.frame_id = "camera_init";
    pubSpecularHistory.publish(cloud_msg);
}

void publish_specular_planes(const ros::Publisher & pubSpecularPlanes)
{
    // Clear previous markers
    visualization_msgs::Marker delete_marker;
    delete_marker.header.frame_id = "camera_init";
    delete_marker.header.stamp = ros::Time().fromSec(lidar_end_time);
    delete_marker.ns = "specular_planes";
    delete_marker.id = 0;
    delete_marker.action = visualization_msgs::Marker::DELETEALL;
    pubSpecularPlanes.publish(delete_marker);
    
    static int marker_id = 0;
    
    for (auto &plane : specular_planes)
    {
        visualization_msgs::Marker marker;
        marker.header.frame_id = "camera_init";
        marker.header.stamp = ros::Time().fromSec(lidar_end_time);
        marker.ns = "specular_planes";
        marker.id = marker_id++;
        marker.type = visualization_msgs::Marker::CUBE;
        marker.action = visualization_msgs::Marker::ADD;
        
        // Set position and orientation from plane normal
        marker.pose.position.x = plane.centroid.x();
        marker.pose.position.y = plane.centroid.y();
        marker.pose.position.z = plane.centroid.z();
        
        // Create quaternion from plane normal
        Eigen::Vector3f normal(plane.coefficients.x(), plane.coefficients.y(), plane.coefficients.z());
        normal.normalize();
        Eigen::Vector3f up(0, 0, 1);
        Eigen::Vector3f axis = up.cross(normal);
        float angle = acos(up.dot(normal));
        if (axis.norm() > 1e-6) {
            axis.normalize();
            marker.pose.orientation.x = axis.x() * sin(angle/2);
            marker.pose.orientation.y = axis.y() * sin(angle/2);
            marker.pose.orientation.z = axis.z() * sin(angle/2);
            marker.pose.orientation.w = cos(angle/2);
        } else {
            marker.pose.orientation.w = 1.0;
        }
        
        // Set size based on bounding box
        marker.scale.x = plane.bbox_max.x() - plane.bbox_min.x();
        marker.scale.y = plane.bbox_max.y() - plane.bbox_min.y();
        marker.scale.z = 0.01;  // Thin plane
        
        // Color based on average score
        marker.color.r = plane.avg_score;
        marker.color.g = 0.0;
        marker.color.b = 1.0 - plane.avg_score;
        marker.color.a = 0.7;
        
        marker.lifetime = ros::Duration(1.0);
        
        pubSpecularPlanes.publish(marker);
    }
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
    
}

void publish_odometry(const ros::Publisher & pubOdomAftMapped)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = ros::Time().fromSec(lidar_end_time);// ros::Time().fromSec(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped.publish(odomAftMapped);
    auto P = kf.get_P();
    for (int i = 0; i < 6; i ++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i*6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i*6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i*6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i*6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i*6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i*6 + 5] = P(k, 2);
    }

    static tf::TransformBroadcaster br;
    tf::Transform                   transform;
    tf::Quaternion                  q;
    transform.setOrigin(tf::Vector3(odomAftMapped.pose.pose.position.x, \
                                    odomAftMapped.pose.pose.position.y, \
                                    odomAftMapped.pose.pose.position.z));
    q.setW(odomAftMapped.pose.pose.orientation.w);
    q.setX(odomAftMapped.pose.pose.orientation.x);
    q.setY(odomAftMapped.pose.pose.orientation.y);
    q.setZ(odomAftMapped.pose.pose.orientation.z);
    transform.setRotation( q );
    br.sendTransform( tf::StampedTransform( transform, odomAftMapped.header.stamp, "camera_init", "body" ) );
}

void publish_path(const ros::Publisher pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0) 
    {
        path.poses.push_back(msg_body_pose);
        pubPath.publish(path);
    }
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    double match_start = omp_get_wtime();
    laserCloudOri->clear(); 
    corr_normvect->clear(); 
    total_residual = 0.0;
    
    // Effective point indices and specular frame
    vector<int> effective_indices; 

    // Vectors to store dynamic scores
    vector<double> residual_scores(feats_down_size, 0.0);
    vector<double> nn_spread_scores(feats_down_size, 0.0); 
    vector<double> symmetry_scores(feats_down_size, 0.0);
    vector<double> reflection_scores(feats_down_size, 0.0);
    vector<bool> reflection_used(feats_down_size, false);
    vector<Eigen::Vector3d> reflection_normals(feats_down_size, Eigen::Vector3d::Zero());
    vector<bool> is_high_specular(feats_down_size, false); 

    fused_scores.resize(feats_down_size);
    fused_scores.assign(feats_down_size, 0.0); 

    int valid_map_points = ikdtree.validnum();
    if (ikdtree.Root_Node == nullptr ||
        (valid_map_points >= 0 && valid_map_points < NUM_MATCH_POINTS))
    {
        ekfom_data.valid = false;
        ROS_WARN_THROTTLE(1.0, "No valid map points for lidar update.");
        return;
    }

    V3D lidar_pos_curr = s.rot * s.offset_T_L_I + s.pos;
    Eigen::Vector3d current_lidar_origin(lidar_pos_curr(0), lidar_pos_curr(1), lidar_pos_curr(2));

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        PointType match_point_world = point_world;
        if (specular_pose_opt_enable && specular_enable && !confirmed_specular_planes.empty())
        {
            MirrorProjection projection = project_point_through_mirror(point_world, current_lidar_origin);
            if (projection.valid && projection.score >= specular_pose_opt_min_score)
            {
                match_point_world = projection.point;
                reflection_used[i] = true;
                reflection_normals[i] = projection.normal;
                reflection_scores[i] = projection.score;
            }
        }

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree.Nearest_Search(match_point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, 0.1f))
        {
            float pd2 = pabcd(0) * match_point_world.x + pabcd(1) * match_point_world.y + pabcd(2) * match_point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (s > 0.9)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
            }
        }
    }
    
    effct_feat_num = 0;
    effective_indices.reserve(feats_down_size);

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            effective_indices.push_back(i);  // Store original index
            total_residual += res_last[i];
            effct_feat_num ++;
        }
    }

    if (effct_feat_num < 1)
    {
        ekfom_data.valid = false;
        ROS_WARN("No Effective Points! \n");
        return;
    }

    res_mean_last = total_residual / effct_feat_num;
    match_time  += omp_get_wtime() - match_start;
    
    // Compute residual scores and nn spread scores for effective points
    for (int i = 0; i < effct_feat_num; i++)
    {
        int orig_idx = effective_indices[i];
        
        // Residual score: higher residual -> higher suspicion, normalized by specular_residual_scale
        double residual = res_last[orig_idx];
        residual_scores[orig_idx] = min(1.0, residual / specular_residual_scale);
        
        // NN spread score: compute geometric dispersion of nearest neighbors
        auto &points_near = Nearest_Points[orig_idx];
        if (points_near.size() >= 3)
        {
            Eigen::Vector3d centroid(0, 0, 0);
            for (auto &pt : points_near)
            {
                centroid += Eigen::Vector3d(pt.x, pt.y, pt.z);
            }
            centroid /= points_near.size();
            
            double dispersion = 0.0;
            for (auto &pt : points_near)
            {
                Eigen::Vector3d diff(pt.x - centroid.x(), pt.y - centroid.y(), pt.z - centroid.z());
                dispersion += diff.squaredNorm();
            }
            dispersion /= points_near.size();
            
            // Normalize dispersion using specular_nn_spread_scale
            nn_spread_scores[orig_idx] = min(1.0, dispersion / specular_nn_spread_scale);
        }
    }
    
    if (specular_enable && !confirmed_specular_planes.empty())
    {
        for (int orig_idx : effective_indices)
        {
            if (reflection_scores[orig_idx] > 0.0)
            {
                symmetry_scores[orig_idx] = reflection_scores[orig_idx];
            }
            else
            {
                symmetry_scores[orig_idx] = compute_mirror_symmetry_score(feats_down_world->points[orig_idx], current_lidar_origin);
            }
        }
    }

    double solve_start_  = omp_get_wtime();
    
    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12); //23
    ekfom_data.h.resize(effct_feat_num);

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        int orig_idx = effective_indices[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);
        if (reflection_used[orig_idx])
        {
            Eigen::Vector3d mirror_n = reflection_normals[orig_idx];
            if (mirror_n.norm() > 1e-6)
            {
                mirror_n.normalize();
                Eigen::Matrix3d reflect_jacobian = Eigen::Matrix3d::Identity() - 2.0 * mirror_n * mirror_n.transpose();
                Eigen::Vector3d map_norm(norm_p.x, norm_p.y, norm_p.z);
                Eigen::Vector3d corrected_norm = reflect_jacobian * map_norm;
                norm_vec = V3D(corrected_norm.x(), corrected_norm.y(), corrected_norm.z());
            }
        }

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C); //s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_vec.x(), norm_vec.y(), norm_vec.z(), VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_vec.x(), norm_vec.y(), norm_vec.z(), VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;
        
        // Specular-aware residual weighting
        if (specular_enable)
        {
            double scan_score = feats_down_body->points[orig_idx].normal_x;
            double residual_score = residual_scores[orig_idx];
            double nn_spread_score = nn_spread_scores[orig_idx];
            double symmetry_score = symmetry_scores[orig_idx];
            
            // Fuse scores using configured weights
            double total_weight = specular_scan_score_weight + specular_residual_weight +
                                  specular_nn_spread_weight + specular_symmetry_weight;
            if (total_weight > 0)
            {
                double fused_score = (specular_scan_score_weight * scan_score +
                                    specular_residual_weight * residual_score +
                                    specular_nn_spread_weight * nn_spread_score +
                                    specular_symmetry_weight * symmetry_score) / total_weight;
                fused_score = min(1.0, max(0.0, fused_score));

                fused_scores[orig_idx] = fused_score;
                
                if (specular_measurement_weight_enable)
                {
                    // Compute measurement weight: lower weight for suspicious points
                    double meas_weight = max(specular_min_measurement_weight, 1.0 - fused_score);
                    if (reflection_used[orig_idx])
                    {
                        double recovered_weight = specular_pose_opt_weight * reflection_scores[orig_idx];
                        meas_weight = max(meas_weight, recovered_weight);
                        meas_weight = min(1.0, meas_weight);
                    }
                    double sqrt_weight = sqrt(meas_weight);
                    
                    // Apply weight to Jacobian and residual
                    ekfom_data.h_x.row(i) *= sqrt_weight;
                    ekfom_data.h(i) *= sqrt_weight;
                }

                // Generate specular frame point if fused_score > threshold
                if (fused_score > 0.35)
                {
                    PointType spec_pt;
                    spec_pt.x = feats_down_world->points[orig_idx].x;
                    spec_pt.y = feats_down_world->points[orig_idx].y;
                    spec_pt.z = feats_down_world->points[orig_idx].z;
                    spec_pt.intensity = fused_score;
                    specular_frame->push_back(spec_pt);
                    is_high_specular[orig_idx] = true;
                }
            }
        }
    }
    solve_time += omp_get_wtime() - solve_start_;

    // Create cleaned cloud by removing high specular points
    laserCloudCleaned.reset(new PointCloudXYZI());
    for (int i = 0; i < feats_down_size; i++) {
        if (!is_high_specular[i]) {
            laserCloudCleaned->push_back(feats_down_body->points[i]);
        }
    }
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "laserMapping");
    ros::NodeHandle nh;

    laserCloudCleaned.reset(new PointCloudXYZI());

    nh.param<bool>("publish/path_en",path_en, true);
    nh.param<bool>("publish/scan_publish_en",scan_pub_en, true);
    nh.param<bool>("publish/dense_publish_en",dense_pub_en, true);
    nh.param<bool>("publish/scan_bodyframe_pub_en",scan_body_pub_en, true);
    nh.param<int>("max_iteration",NUM_MAX_ITERATIONS,4);
    nh.param<string>("map_file_path",map_file_path,"");
    nh.param<string>("common/lid_topic",lid_topic,"/livox/lidar");
    nh.param<string>("common/imu_topic", imu_topic,"/livox/imu");
    nh.param<bool>("common/time_sync_en", time_sync_en, false);
    nh.param<double>("common/time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
    nh.param<double>("filter_size_corner",filter_size_corner_min,0.5);
    nh.param<double>("filter_size_surf",filter_size_surf_min,0.5);
    nh.param<double>("filter_size_map",filter_size_map_min,0.5);
    nh.param<double>("cube_side_length",cube_len,200);
    nh.param<float>("mapping/det_range",DET_RANGE,300.f);
    nh.param<double>("mapping/fov_degree",fov_deg,180);
    nh.param<double>("mapping/gyr_cov",gyr_cov,0.1);
    nh.param<double>("mapping/acc_cov",acc_cov,0.1);
    nh.param<double>("mapping/b_gyr_cov",b_gyr_cov,0.0001);
    nh.param<double>("mapping/b_acc_cov",b_acc_cov,0.0001);
    nh.param<double>("preprocess/blind", p_pre->blind, 0.01);
    nh.param<int>("preprocess/lidar_type", p_pre->lidar_type, AVIA);
    nh.param<int>("preprocess/scan_line", p_pre->N_SCANS, 16);
    nh.param<int>("preprocess/timestamp_unit", p_pre->time_unit, US);
    nh.param<int>("preprocess/scan_rate", p_pre->SCAN_RATE, 10);
    nh.param<int>("point_filter_num", p_pre->point_filter_num, 2);
    nh.param<bool>("feature_extract_enable", p_pre->feature_enabled, false);
    nh.param<bool>("runtime_pos_log_enable", runtime_pos_log, 0);
    nh.param<bool>("mapping/extrinsic_est_en", extrinsic_est_en, true);
    nh.param<bool>("pcd_save/pcd_save_en", pcd_save_en, false);
    nh.param<int>("pcd_save/interval", pcd_save_interval, -1);
    nh.param<vector<double>>("mapping/extrinsic_T", extrinT, vector<double>());
    nh.param<vector<double>>("mapping/extrinsic_R", extrinR, vector<double>());
    
    // Specular-aware parameters
    nh.param<bool>("specular/enable", specular_enable, true);
    nh.param<bool>("specular/quarantine_enable", specular_quarantine_enable, true);
    nh.param<bool>("specular/pose_opt_enable", specular_pose_opt_enable, true);
    nh.param<bool>("specular/measurement_weight_enable", specular_measurement_weight_enable, true);
    nh.param<double>("specular/residual_scale", specular_residual_scale, 1.0);
    nh.param<double>("specular/nn_spread_scale", specular_nn_spread_scale, 1.0);
    nh.param<double>("specular/scan_score_weight", specular_scan_score_weight, 0.3);
    nh.param<double>("specular/residual_weight", specular_residual_weight, 0.4);
    nh.param<double>("specular/nn_spread_weight", specular_nn_spread_weight, 0.3);
    nh.param<double>("specular/symmetry_weight", specular_symmetry_weight, 0.35);
    nh.param<double>("specular/min_measurement_weight", specular_min_measurement_weight, 0.2);
    nh.param<double>("specular/quarantine_threshold", specular_quarantine_threshold, 0.7);
    nh.param<double>("specular/symmetry_search_radius", specular_symmetry_search_radius, 0.25);
    nh.param<int>("specular/symmetry_min_support", specular_symmetry_min_support, 2);
    nh.param<double>("specular/symmetry_ray_prior", specular_symmetry_ray_prior, 0.15);
    nh.param<double>("specular/pose_opt_min_score", specular_pose_opt_min_score, 0.45);
    nh.param<double>("specular/pose_opt_weight", specular_pose_opt_weight, 0.70);
    
    // Specular clustering parameters
    nh.param<double>("specular/cluster_tolerance", specular_cluster_tolerance, 0.5);
    nh.param<int>("specular/min_cluster_size", specular_min_cluster_size, 10);
    nh.param<int>("specular/max_cluster_size", specular_max_cluster_size, 10000);
    
    // Specular plane fitting parameters
    nh.param<int>("specular/min_plane_points", specular_min_plane_points, 20);
    nh.param<double>("specular/plane_distance_threshold", specular_plane_distance_threshold, 0.02);
    nh.param<double>("specular/plane_score_threshold", specular_plane_score_threshold, 0.35);
    
    // Specular plane confirmation and purge parameters
    nh.param<int>("specular/confirm_min_stable", specular_confirm_min_stable, 3);
    nh.param<float>("specular/surface_eps", specular_surface_eps, 0.05f);
    nh.param<int>("specular/rebuild_interval", specular_rebuild_interval, 20);
    nh.param<int>("specular/min_map_keep_points", specular_min_map_keep_points, 100);
    nh.param<float>("specular/min_plane_width", specular_min_plane_width, 0.3f);
    nh.param<float>("specular/min_plane_height", specular_min_plane_height, 0.3f);
    nh.param<float>("specular/match_angle_deg", specular_match_angle_deg, 10.0f);
    nh.param<float>("specular/match_dist", specular_match_dist, 0.3f);
    
    double preprocess_intensity_ratio_threshold = 2.0;
    double preprocess_intensity_ratio_weight = 0.3;
    double preprocess_range_jump_threshold = 0.5;
    double preprocess_range_jump_weight = 0.3;
    double preprocess_edge_structure_bonus = 0.2;
    double preprocess_nn_spread_threshold = 0.05;
    double preprocess_nn_spread_weight = 0.2;
    
    nh.param<double>("preprocess/specular_intensity_ratio_threshold", preprocess_intensity_ratio_threshold, 2.0);
    nh.param<double>("preprocess/specular_intensity_ratio_weight", preprocess_intensity_ratio_weight, 0.3);
    nh.param<double>("preprocess/specular_range_jump_threshold", preprocess_range_jump_threshold, 0.5);
    nh.param<double>("preprocess/specular_range_jump_weight", preprocess_range_jump_weight, 0.3);
    nh.param<double>("preprocess/specular_edge_structure_bonus", preprocess_edge_structure_bonus, 0.2);
    nh.param<double>("preprocess/specular_nn_spread_threshold", preprocess_nn_spread_threshold, 0.05);
    nh.param<double>("preprocess/specular_nn_spread_weight", preprocess_nn_spread_weight, 0.2);
    
    // Set specular parameters for preprocessor
    p_pre->set_specular_parameters(
        specular_enable,
        preprocess_intensity_ratio_threshold,
        preprocess_intensity_ratio_weight,
        preprocess_range_jump_threshold,
        preprocess_range_jump_weight,
        preprocess_edge_structure_bonus,
        preprocess_nn_spread_threshold,
        preprocess_nn_spread_weight
    );
    cout<<"p_pre->lidar_type "<<p_pre->lidar_type<<endl;
    
    path.header.stamp    = ros::Time::now();
    path.header.frame_id ="camera_init";

    /*** variables definition ***/
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    
    FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
    HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

    _featsArray.reset(new PointCloudXYZI());

    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
    downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);
    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));

    Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
    Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
    p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
    p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
    p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
    p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
    p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));

    double epsi[23] = {0.001};
    fill(epsi, epsi+23, 0.001);
    kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);

    /*** debug record ***/
    FILE *fp;
    string pos_log_dir = root_dir + "/Log/pos_log.txt";
    fp = fopen(pos_log_dir.c_str(),"w");

    ofstream fout_pre, fout_out, fout_dbg;
    fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"),ios::out);
    fout_out.open(DEBUG_FILE_DIR("mat_out.txt"),ios::out);
    fout_dbg.open(DEBUG_FILE_DIR("dbg.txt"),ios::out);
    if (fout_pre && fout_out)
        cout << "~~~~"<<ROOT_DIR<<" file opened" << endl;
    else
        cout << "~~~~"<<ROOT_DIR<<" doesn't exist" << endl;

    /*** ROS subscribe initialization ***/
    ros::Subscriber sub_pcl = nh.subscribe(lid_topic, 200000, standard_pcl_cbk);
    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 200000, imu_cbk);
    ros::Publisher pubLaserCloudFull = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered", 100000);
    ros::Publisher pubLaserCloudFull_body = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered_body", 100000);
    ros::Publisher pubLaserCloudEffect = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_effected", 100000);
    ros::Publisher pubLaserCloudMap = nh.advertise<sensor_msgs::PointCloud2>
            ("/Laser_map", 100000);
    ros::Publisher pubLaserCloudCleanedMap = nh.advertise<sensor_msgs::PointCloud2>
            ("/Laser_map_cleaned", 100000);
    ros::Publisher pubOdomAftMapped = nh.advertise<nav_msgs::Odometry> 
            ("/Odometry", 100000);
    ros::Publisher pubPath          = nh.advertise<nav_msgs::Path> 
            ("/path", 100000);
    ros::Publisher pubSpecularFrame = nh.advertise<sensor_msgs::PointCloud2>
            ("/specular_frame", 100000);
    ros::Publisher pubSpecularHistory = nh.advertise<sensor_msgs::PointCloud2>
            ("/specular_history", 100000);
    ros::Publisher pubSpecularPlanes = nh.advertise<visualization_msgs::Marker>
            ("/specular_planes", 100000);
    ros::Publisher pubLaserCloudCleaned = nh.advertise<sensor_msgs::PointCloud2>
            ("/laser_cloud_cleaned", 100000);
    pubCleanedCloud = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_cleaned", 100000);
//------------------------------------------------------------------------------------------------------
    signal(SIGINT, SigHandle);
    ros::Rate rate(5000);
    bool status = ros::ok();
    while (status)
    {
        if (flg_exit) break;
        ros::spinOnce();
        if(sync_packages(Measures)) 
        {
            // Initialize specular frame for this scan
            specular_frame.reset(new PointCloudXYZI());
            
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                continue;
            }

            double t0,t1,t2,t3,t4,t5,match_start, solve_start, svd_time;

            match_time = 0;
            kdtree_search_time = 0.0;
            solve_time = 0;
            solve_const_H_time = 0;
            svd_time   = 0;
            t0 = omp_get_wtime();

            p_imu->Process(Measures, kf, feats_undistort);
            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;

            if (feats_undistort->empty() || (feats_undistort == NULL))
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            /*** Segment the map in lidar FOV ***/
            lasermap_fov_segment();

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf.setInputCloud(feats_undistort);
            downSizeFilterSurf.filter(*feats_down_body);
            t1 = omp_get_wtime();
            feats_down_size = feats_down_body->points.size();
            /*** initialize the map kdtree ***/
            if(ikdtree.Root_Node == nullptr)
            {
                if(feats_down_size > 5)
                {
                    ikdtree.set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    ikdtree.Build(feats_down_world->points);
                }
                continue;
            }
            int featsFromMapNum = ikdtree.validnum();
            kdtree_size_st = ikdtree.size();
            
            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<" downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if (feats_down_size < 5)
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }
            
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
            fout_pre<<setw(20)<<Measures.lidar_beg_time - first_lidar_time<<" "<<euler_cur.transpose()<<" "<< state_point.pos.transpose()<<" "<<ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<< " " << state_point.vel.transpose() \
            <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<< endl;

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);
            int  rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();
            
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            kf.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time);
            state_point = kf.get_x();
            euler_cur = SO3ToEuler(state_point.rot);
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            double t_update_end = omp_get_wtime();

            /******* Publish odometry *******/
            publish_odometry(pubOdomAftMapped);

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            map_incremental();
            t5 = omp_get_wtime();

            /*** Update specular history ***/
            update_specular_history();

            /*** Extract specular clusters and planes ***/
            auto clusters = extract_specular_clusters();
            extract_specular_planes(clusters);

            /*** Periodically purge map ***/
            specular_rebuild_counter++;
            if (!confirmed_specular_planes.empty() &&
                specular_rebuild_counter >= specular_rebuild_interval)
            {
                purge_mirror_occluded_points_from_map();
                specular_rebuild_counter = 0;
            }

            PointVector().swap(ikdtree.PCL_Storage);
            ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);

            featsFromMap->clear();
            featsFromMap->points = ikdtree.PCL_Storage;

            featsFromCleanedMap->clear();
            for (const auto &pt : featsFromMap->points)
            {
                Eigen::Vector3d lidar_origin(pos_lid(0), pos_lid(1), pos_lid(2));

                if (is_point_on_mirror_surface(pt, confirmed_specular_planes))
                    continue;

                if (is_point_occluded_by_mirror(pt, lidar_origin, confirmed_specular_planes))
                    continue;

                featsFromCleanedMap->push_back(pt);
            }
            
            /******* Publish points *******/
            if (path_en)                         publish_path(pubPath);
            if (scan_pub_en || pcd_save_en)      publish_frame_world(pubLaserCloudFull, laserCloudCleaned, pubLaserCloudCleaned);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body);
            // publish_effect_world(pubLaserCloudEffect);

            // Publish cleaned cloud
            sensor_msgs::PointCloud2 msg;
            pcl::toROSMsg(*laserCloudCleaned, msg);
            msg.header.stamp = ros::Time().fromSec(lidar_end_time);
            msg.header.frame_id = "map";
            pubCleanedCloud.publish(msg);
            publish_map(pubLaserCloudMap);
            publish_cleaned_map(pubLaserCloudCleanedMap);
            
            /******* Publish specular data *******/
            publish_specular_frame(pubSpecularFrame);
            publish_specular_history(pubSpecularHistory);
            publish_specular_planes(pubSpecularPlanes);

            /*** Debug variables ***/
            if (runtime_pos_log)
            {
                frame_num ++;
                kdtree_size_end = ikdtree.size();
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1)/frame_num + (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1)/frame_num + (match_time)/frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1)/frame_num + (kdtree_incremental_time)/frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1)/frame_num + (solve_time + solve_H_time)/frame_num;
                aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1)/frame_num + solve_time / frame_num;
                T1[time_log_counter] = Measures.lidar_beg_time;
                s_plot[time_log_counter] = t5 - t0;
                s_plot2[time_log_counter] = feats_undistort->points.size();
                s_plot3[time_log_counter] = kdtree_incremental_time;
                s_plot4[time_log_counter] = kdtree_search_time;
                s_plot5[time_log_counter] = kdtree_delete_counter;
                s_plot6[time_log_counter] = kdtree_delete_time;
                s_plot7[time_log_counter] = kdtree_size_st;
                s_plot8[time_log_counter] = kdtree_size_end;
                s_plot9[time_log_counter] = aver_time_consu;
                s_plot10[time_log_counter] = add_point_size;
                time_log_counter ++;
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: %0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",t1-t0,aver_time_match,aver_time_solve,t3-t1,t5-t3,aver_time_consu,aver_time_icp, aver_time_const_H_time);
                ext_euler = SO3ToEuler(state_point.offset_R_L_I);
                fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose()<< " " << ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<<" "<< state_point.vel.transpose() \
                <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<<" "<<feats_undistort->points.size()<<endl;
                dump_lio_state_to_log(fp);
            }
        }

        status = ros::ok();
        rate.sleep();
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. pcd save will largely influence the real-time performences **/
    if (pcl_wait_save->size() > 0 && pcd_save_en)
    {
        string file_name = string("scans.pcd");
        string all_points_dir(string(string(ROOT_DIR) + "PCD/") + file_name);
        pcl::PCDWriter pcd_writer;
        cout << "current scan saved to /PCD/" << file_name<<endl;
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
    }

    fout_out.close();
    fout_pre.close();

    if (runtime_pos_log)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;    
        FILE *fp2;
        string log_dir = root_dir + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(),"w");
        fprintf(fp2,"time_stamp, total time, scan point size, incremental time, search time, delete size, delete time, tree size st, tree size end, add point size, preprocess time\n");
        for (int i = 0;i<time_log_counter; i++){
            fprintf(fp2,"%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",T1[i],s_plot[i],int(s_plot2[i]),s_plot3[i],s_plot4[i],int(s_plot5[i]),s_plot6[i],int(s_plot7[i]),int(s_plot8[i]), int(s_plot10[i]), s_plot11[i]);
            t.push_back(T1[i]);
            s_vec.push_back(s_plot9[i]);
            s_vec2.push_back(s_plot3[i] + s_plot6[i]);
            s_vec3.push_back(s_plot4[i]);
            s_vec5.push_back(s_plot[i]);
        }
        fclose(fp2);
    }

    return 0;
}
