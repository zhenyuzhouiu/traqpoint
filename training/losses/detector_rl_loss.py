# Copyright (C) 2026 Xiaomi Corporation.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Bernoulli


# ==============================================================================
#  3. Reward Calculation Module
# ==============================================================================
def unproject_points(coords_2d, depth, intrinsics):
    """Based on the camera intrinsic parameters, pixel coordinates, and depth map,
    the 3D points can be unprojected based on the current camera coordinate system.

    Args:
        coords_2d (_type_): _description_
        depth (_type_): _description_
        intrinsics (_type_): _description_

    Returns:
        _type_: _description_
    """
    B, N, _ = coords_2d.shape
    fx = intrinsics[:, 0, 0].view(B, 1, 1)
    fy = intrinsics[:, 1, 1].view(B, 1, 1)
    cx = intrinsics[:, 0, 2].view(B, 1, 1)
    cy = intrinsics[:, 1, 2].view(B, 1, 1)
    u = torch.clamp(coords_2d[:, :, 0], 0, depth.shape[2] - 1).long()
    v = torch.clamp(coords_2d[:, :, 1], 0, depth.shape[1] - 1).long()
    batch_indices = torch.arange(B, device=coords_2d.device).view(B, 1).expand(-1, N)

    # [Modified] Directly return sampled point depth values for subsequent validity checks
    sampled_depth = depth[batch_indices, v, u].unsqueeze(-1)

    x = (coords_2d[:, :, 0:1] - cx) * sampled_depth / fx
    y = (coords_2d[:, :, 1:2] - cy) * sampled_depth / fy
    return torch.cat([x, y, sampled_depth], dim=2), sampled_depth.squeeze(-1)


def project_points(points_3d, pose, intrinsics):
    """
    Project 3D spatial points back to 2D image coordinates
    Opposite to unprojection, first convert 3D points to target camera coordinate system via pose matrix,
    then project to 2D coordinates using intrinsic parameters, returning projected depth z.
    """
    B, N, _ = points_3d.shape
    points_3d_homo = F.pad(points_3d, (0, 1), "constant", 1.0)
    points_in_tgt_cam = torch.bmm(points_3d_homo, pose.transpose(1, 2))
    x, y, z = (
        points_in_tgt_cam[:, :, 0],
        points_in_tgt_cam[:, :, 1],
        points_in_tgt_cam[:, :, 2],
    )
    z = torch.clamp(z, min=1e-6)
    fx = intrinsics[:, 0, 0].view(B, 1)
    fy = intrinsics[:, 1, 1].view(B, 1)
    cx = intrinsics[:, 0, 2].view(B, 1)
    cy = intrinsics[:, 1, 2].view(B, 1)
    u = (fx * x / z) + cx
    v = (fy * y / z) + cy
    return torch.stack([u, v], dim=2), z


# ==============================================================================
#  7. Grid-based Sampling Function
# ==============================================================================
def grid_based_sampling(
    logits_map,
    log_policy_map,
    grid_cell_size=8,
    n_points_per_grid=1,  # sample number of keypoint per grid cell
    sampling_strategy="hybrid",
    num_global_samples=100,
):
    """The grid based sampling method only work on the reference frame to extract the reference keypoint, and the keypoint sampler based on the Categorical sampler

    Args:
        logits_map (_type_): [B, 1, H, W]
        log_policy_map (_type_): _description_
        grid_cell_size (int, optional): _description_. Defaults to 8.
        n_points_per_grid (int, optional): _description_. Defaults to 1.
        sampling_strategy (str, optional): _description_. Defaults to "hybrid".
        num_global_samples (int, optional): _description_. Defaults to 100.

    Returns:
        final_coords(_type_): 2D keypoint position with (final_coords_x, final_coords_y)
        log_probs(_type_): the log probability are extracted on the log_policy_map
    """
    B, _, H, W = logits_map.shape
    device = logits_map.device

    # save the keypoint indices (1D) along the flatten keypoint map instead of the 2D position
    all_indices = []

    # --- Part 1: Grid Sampling ---
    if sampling_strategy in ["grid", "hybrid"]:
        grid_h = H // grid_cell_size
        grid_w = W // grid_cell_size
        num_grids = grid_h * grid_w

        # TODO by Zhenyu at 2026.12.9: I should learn this kind of elegant code to unfold a feature map to a set of grid cell
        logits_grids = logits_map.unfold(2, grid_cell_size, grid_cell_size).unfold(
            3, grid_cell_size, grid_cell_size
        )
        logits_grids = (
            logits_grids.permute(0, 2, 3, 1, 4, 5).contiguous().view(B, num_grids, -1)
        )  # [B, num_grids, grid_cell_size * grid_cell_size] for flatting the keypoint map to a vector that can be processed by softmax sampling keypoint
        # Creates a categorical distribution parameterized by either probs or logits (but not both).
        chooser = Categorical(logits=logits_grids)  # logits
        local_indices = chooser.sample((n_points_per_grid,)).squeeze(
            0
        )  # local indices distributed among [0, grid_cell_size*grid_cell_size]

        grid_indices_y = torch.arange(grid_h, device=device).repeat_interleave(grid_w)
        grid_indices_x = torch.arange(grid_w, device=device).repeat(grid_h)
        local_coords_y = torch.div(
            local_indices, grid_cell_size, rounding_mode="floor"
        )  # the local coords along y or the i-th row
        local_coords_x = (
            local_indices % grid_cell_size
        )  # the local coords along x or the j-th column

        global_coords_y = grid_indices_y * grid_cell_size + local_coords_y
        global_coords_x = grid_indices_x * grid_cell_size + local_coords_x

        indices_grid = (
            global_coords_y * W + global_coords_x
        )  # the indices of the pixel when the logits map is flatten
        all_indices.append(indices_grid)

    # --- Part 2: Global Sampling ---
    if sampling_strategy in ["global", "hybrid"]:
        # [Core Fix] Directly use logits for sampling to ensure numerical stability
        logits_flat = logits_map.view(B, -1)  # [B, 1, H, W]
        dist_global = Categorical(logits=logits_flat)
        indices_global = dist_global.sample((num_global_samples,)).transpose(0, 1)
        all_indices.append(indices_global)

    # --- Part 3: Combination ---
    final_indices = torch.cat(all_indices, dim=1)

    # Convert indices back to coordinates (for reward function)
    final_coords_y = torch.div(final_indices, W, rounding_mode="floor")
    final_coords_x = final_indices % W
    final_coords = torch.stack(
        [final_coords_x, final_coords_y], dim=2
    )  # [B, N, 2 with (x,y)]

    # [Core] All points' log_probs are looked up from the global policy map
    log_policy_flat = log_policy_map.view(B, -1)
    log_probs = torch.gather(log_policy_flat, 1, final_indices)
    return final_coords.float(), log_probs


# TODO by Zhenyu at 2026.12.9: The mask_depth_consistency seems have some issues which will affect the reward calculation
def calculate_advanced_rewardv2(
    ref_sampled_coords,
    images,
    depths,
    intrinsics,
    rel_poses_to_ref,
    all_desc_maps,
    all_logits,
    grid_cell_size,
    depth_thresh,
    match_thresh,
    w_track,
    acceptance_mask,
    current_warm_weight,
    ratio_thresh,
    seq_len,
):
    """Based on the Rank Reward and Distinctiveness Reward, the total reward can be computed:
    1. $R_{rank,i}^t = max(0, \frac{rank\_prop - \tau_{rank}}{1.0 - \tau_{rank}})$;
    2. $R_{dist,i}^t = max(0, \frac{\tau_{dist} - ratio}{\tau_{dist}})$
    3. $R_i = \frac{1}{|\mathcal{V}_i|}\sum_{t\in \mathcal{V}_i R_i^t$
    , where $R_i^t$ is per-frame reward. We denote the set of frame indices $t$ where $\mathbf{x}_i$ is visible as $\mathcal{V}_i$

    Args:
        ref_sampled_coords (_type_): The global and grid sampled keypoints with [B, N, 2]
        images (_type_): _description_
        depths (_type_): with shape [B, N_frame, H, W]
        intrinsics (_type_): _description_
        rel_poses_to_ref (_type_): _description_
        all_desc_maps (_type_): _description_
        all_logits (_type_): _description_
        grid_cell_size (_type_): _description_
        depth_thresh (_type_): _description_
        match_thresh (_type_): _description_
        w_track (_type_): _description_
        acceptance_mask (_type_): _description_
        current_warm_weight (_type_): _description_
        ratio_thresh (_type_): _description_
        seq_len (_type_): _description_

    Returns:
        total_reward(_type_): _description_
        covisibility_count(_type_): with shape [B, N]
        mask_valid_ref_depth(_type_): mask_valid_ref_depth = ref_depths > 0

    Notes:
        For reinforcement learning, the reward can be indifferentiable respect to the input tensor
    """
    # The prefixed penalty for depth and descriptor inconsistency
    depth_penalty = 0.0
    desc_penalty = 0.0
    ratio_test_reward = 0.5
    rank_warmup_thresh = 0.5

    B, N_KEYPOINTS, _ = ref_sampled_coords.shape  # with (x, y)
    device = ref_sampled_coords.device
    _, _, H_img, W_img = depths.shape
    ref_desc_map = all_desc_maps[:, 0]
    norm_coords = ref_sampled_coords.clone()
    norm_coords[:, :, 0] = 2 * (norm_coords[:, :, 0] / (W_img - 1)) - 1  # [-1, 1]
    norm_coords[:, :, 1] = 2 * (norm_coords[:, :, 1] / (H_img - 1)) - 1  # [-1, 1]
    ref_descs = (
        F.grid_sample(
            ref_desc_map, norm_coords.unsqueeze(1), mode="bilinear", align_corners=True
        )
        .squeeze(2)
        .permute(0, 2, 1)
    )  # because the grid sample needs the [-1, 1] coordinate to sample the feature vector

    # [New] accumulated_rewards is used to accumulate reward/penalty scores for each frame on the visible keypoint
    accumulated_rewards = torch.zeros(B, N_KEYPOINTS, device=device)
    covisibility_count = torch.zeros(B, N_KEYPOINTS, device=device)

    # [Core Modification] First check reference frame depth validity
    points_3d_ref, ref_depths = unproject_points(
        ref_sampled_coords, depths[:, 0], intrinsics[:, 0]
    )
    mask_valid_ref_depth = (
        ref_depths > 0
    )  # the depth of keypoint on reference frame should bigger than 0

    # Compute the reward between each of the pairs between reference and target frame
    for j in range(seq_len - 1):

        # projected_coords with [B, N, 2] on the image coordinate system
        projected_coords, projected_depth = project_points(
            points_3d_ref,  # with [B, N, 3 with (x, y, z)]
            rel_poses_to_ref[:, j],
            intrinsics[:, j + 1],
        )  # intrinsics of camera 0; camera 0 -> world -> camera 1; intrinsics of camera 1
        mask_boundary = (
            (projected_coords[..., 0] >= 0)
            & (projected_coords[..., 0] < W_img)
            & (projected_coords[..., 1] >= 0)
            & (projected_coords[..., 1] < H_img)
        )  # with shape [B, N]

        # Only reference points within target image space after projected into the target image space
        covisibility_mask_this_frame = mask_boundary
        covisibility_count[covisibility_mask_this_frame] += 1  # within image space

        # [Core Modification] Only points with valid reference depth can be considered as having co-visibility opportunities
        actual_depth = torch.zeros_like(projected_depth)  # [B, N, 1] or [B, N]
        u_proj, v_proj = (
            projected_coords[..., 0].long(),
            projected_coords[..., 1].long(),
        )  # with [B, N]
        batch_indices = (
            torch.arange(B, device=device).view(B, 1).expand(-1, N_KEYPOINTS)
        )  # [B, N]
        actual_depth[mask_boundary] = depths[:, j + 1][
            batch_indices[mask_boundary], v_proj[mask_boundary], u_proj[mask_boundary]
        ]  # for the within pixel point, their depth value
        mask_valid_actual_depth = (
            actual_depth > 0
        )  # depth value should be bigger than 0

        # [Core Modification] Implement the more refined depth consistency check you designed
        # 1. By default, all points pass depth consistency check
        mask_depth_consistency = torch.ones_like(mask_valid_ref_depth).bool()  # [B, N]
        # 2. Find points where both reference and target frame depths are valid
        both_depths_valid_mask = (
            mask_valid_ref_depth & mask_valid_actual_depth & mask_boundary
        )  # with shape [B, N]
        # 3. Only calculate consistency error for these both_depths_valid points
        if both_depths_valid_mask.any():
            consistency_error = (
                torch.abs(
                    projected_depth[both_depths_valid_mask]
                    - actual_depth[both_depths_valid_mask]
                )
                / torch.clamp(actual_depth[both_depths_valid_mask], 1e-6)
            ) < depth_thresh  # the depth consistency why not use a threshold on the absolute difference just like training descriptor head
            # 4. Update the calculated error results to the final mask
            mask_depth_consistency[both_depths_valid_mask] = (
                consistency_error  # The default value of mask_depth_consistency is 1
            )

        # [Modified] Perform explicit L2 normalization before calculating similarity to ensure cosine similarity computation
        target_desc_map = all_desc_maps[:, j + 1]
        norm_proj_coords = projected_coords.clone()
        norm_proj_coords[:, :, 0] = 2 * (norm_proj_coords[:, :, 0] / (W_img - 1)) - 1
        norm_proj_coords[:, :, 1] = 2 * (norm_proj_coords[:, :, 1] / (H_img - 1)) - 1
        target_descs = (
            F.grid_sample(
                target_desc_map,
                norm_proj_coords.unsqueeze(1),
                mode="bilinear",
                align_corners=True,
            )
            .squeeze(2)
            .permute(0, 2, 1)
        )
        ref_descs_norm = F.normalize(ref_descs, p=2, dim=-1)
        target_descs_norm = F.normalize(target_descs, p=2, dim=-1)
        similarities = (ref_descs_norm * target_descs_norm).sum(dim=-1)
        # independent with the boundary, depth check, and depth error
        mask_desc_match = similarities > match_thresh

        # [Core Fix] Calculate ranking directly in Logits space for clearer and more efficient logic
        target_logits_map = all_logits[:, j + 1]
        # 1. Use bilinear interpolation to get precise logit values for projected points
        proj_logits = (
            F.grid_sample(
                target_logits_map,
                norm_proj_coords.unsqueeze(1),
                mode="bilinear",
                align_corners=True,
            )
            .squeeze(1)
            .squeeze(1)
        )  # using the projected image coordinate to sample the logits is called proj_logits

        # 2. Get all logit values from the grid where the projected point is located
        grid_h, grid_w = H_img // grid_cell_size, W_img // grid_cell_size
        # target_logits_map.shape = [B, 1, H, W] or [B, H, W]
        logits_grids = target_logits_map.unfold(
            2, grid_cell_size, grid_cell_size
        ).unfold(3, grid_cell_size, grid_cell_size)
        logits_grids = (
            logits_grids.permute(0, 2, 3, 1, 4, 5)
            .contiguous()
            .view(B, grid_h * grid_w, -1)
        )  # [B, num_grid, grid_cell_size*grid_cell_size]

        clamped_proj_x = torch.clamp(projected_coords[..., 0], 0, W_img - 1)  # [B, N]
        clamped_proj_y = torch.clamp(projected_coords[..., 1], 0, H_img - 1)  # [B, N]
        proj_grid_y = torch.div(
            clamped_proj_y, grid_cell_size, rounding_mode="floor"
        ).long()  # the i-th grid cell along the y
        proj_grid_x = torch.div(
            clamped_proj_x, grid_cell_size, rounding_mode="floor"
        ).long()  # the i-th grid cell along the x
        proj_grid_idx = proj_grid_y * grid_w + proj_grid_x  # the i-th grid cell

        gathered_logit_grids = torch.gather(
            logits_grids,  # [B, grid_h*grid_w, grid_cell_size*grid_cell_size]
            1,
            proj_grid_idx.unsqueeze(-1).expand(-1, -1, logits_grids.shape[-1]),
        )  # extract the logit map with grid_cell_size based on the projected position

        # 3. Directly compare logit values to calculate ranking
        rank = (gathered_logit_grids < proj_logits.unsqueeze(-1)).sum(
            dim=-1
        )  # the rank-i among the grid cell size

        # 4. Convert ranking to normalized reward
        num_points_in_grid = grid_cell_size * grid_cell_size
        # the rank_prop that are bigger than the rest ratio of number of points
        rank_reward = rank.float() / num_points_in_grid

        # --- Hierarchical Reward/Penalty Application (Vectorized) ---
        current_frame_reward = torch.zeros(B, N_KEYPOINTS, device=device)
        # Code for reference which can give a better explainablity
        # covisibility_mask_this_frame = mask_boundary represents within image boundary pixels
        # mask_depth_consistency = torch.ones_like(mask_valid_ref_depth).bool() # all is consistency
        # both_depths_valid_mask = (mask_valid_ref_depth & mask_valid_actual_depth & mask_boundary)
        # mask_depth_consistency[both_depths_valid_mask] = consistency_error < depth_thresh
        depth_fail_mask = covisibility_mask_this_frame & ~mask_depth_consistency
        current_frame_reward[depth_fail_mask] = depth_penalty  # default value is 0
        desc_fail_mask = (
            covisibility_mask_this_frame & mask_depth_consistency & ~mask_desc_match
        )
        current_frame_reward[desc_fail_mask] = desc_penalty  # default value is 0
        rank_check_mask = (
            covisibility_mask_this_frame & mask_depth_consistency & mask_desc_match
        )

        use_ratio_test = True  # Inspired by Lowe's ratio test
        # current_warm_weight (0.1-1)
        # TODO by Zhenyu at 2026.12.9: These thresholds are fixed at here, and they should be changed to a paramters
        rank_reward_thresh = 0.8  # default: 0.8
        rank_penalty_thresh = 0.5
        ratio_reward_thresh = 0.85  # default: 0.85
        ratio_penalty_thresh = 0.91

        # TODO by Zhenyu at 2026.12.9: The current version computed penalty but doesn't use it during calculate the final reward.
        if rank_check_mask.any():

            rank_pass_mask = rank_reward >= (
                1.0 - rank_reward_thresh
            )  # rank reward >= 0.2
            rank_fail_mask = rank_reward < rank_penalty_thresh

            # $\frac{rank\_prop - \tau_{rank}}{1 - \tau_{rank}}$, where $\tau_{rank} = rank_reward_thresh$
            scaled_reward = (
                rank_reward - (1.0 - rank_reward_thresh)
            ) / rank_reward_thresh
            # if the rank_reward is bigger than rank_penalty_thresh, then the penalty will be 0
            scaled_penalty = (rank_reward - rank_penalty_thresh) / rank_penalty_thresh
            scaled_reward = torch.clamp(scaled_reward, 0.0, 1.0)
            scaled_penalty = torch.clamp(scaled_penalty, -0.2, 0.0)

            rank_score = torch.zeros_like(rank_reward)
            rank_score[rank_pass_mask] = scaled_reward[rank_pass_mask]

            # 2. Calculate Ratio score ([-1, 1] range)
            ratio_score = torch.zeros_like(rank_reward)
            if use_ratio_test:
                # The number of target_descs_norm and ref_descs_norm are assume to be same because the target descriptor are sample by the projected keypoint
                # Euclidean distance
                dists = torch.cdist(ref_descs_norm, target_descs_norm, p=2)  # [B, N, N]
                # Assume the diagonal similarity is the biggest one amone one-to-N matching
                nn_dists = dists.diagonal(dim1=-2, dim2=-1).clone()
                dists.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
                # delete the diagonal elements and then choose the min
                snn_dists, _ = torch.min(dists, dim=-1)
                ratio = nn_dists / (snn_dists + 1e-8)

                # Because the distance is Euclidean distance instead of Cosine similarity
                pass_mask_ratio = ratio < ratio_reward_thresh
                fail_mask_ratio = ratio >= ratio_penalty_thresh

                scaled_reward_ratio = (
                    ratio_reward_thresh - ratio
                ) / ratio_reward_thresh
                scaled_reward_ratio = torch.clamp(scaled_reward_ratio, 0.0, 1.0)

                ratio_score[pass_mask_ratio] = scaled_reward_ratio[pass_mask_ratio]

            # 4. Accumulate final score
            current_frame_reward[rank_check_mask] += rank_score[rank_check_mask]
            if use_ratio_test:
                current_frame_reward[rank_check_mask] += ratio_score[rank_check_mask]

        accumulated_rewards += current_frame_reward

    # The average of rewards by divide the accumulated_rewards to covisibility_count
    per_point_success_rate = accumulated_rewards / torch.clamp(
        covisibility_count, min=1
    )
    # Create a mask to select only points that have at least one co-visibility opportunity
    covisible_mask = covisibility_count > 0

    # Set non-co-visible points' success rate to 0 so they don't participate in summation
    masked_success_rate = per_point_success_rate * covisible_mask.float()

    # Calculate the number of co-visible points for each sample
    num_covisible_points = covisible_mask.sum(dim=1)

    # After summation, divide by the number of co-visible points to get average success rate
    # clamp(min=1) is to avoid division by zero
    # $R_i = \frac{1}{\mathcal{V}_i}\sum_{t\in\mathcal{V}_i}R_i^t$
    R_track = masked_success_rate.sum(dim=1) / torch.clamp(num_covisible_points, min=1)

    total_reward = w_track * R_track

    return total_reward, covisibility_count, mask_valid_ref_depth


def spatial_entropy_regularization(policy_map, grid_size=16):

    B, _, H, W = policy_map.shape

    cell_h = H // grid_size
    cell_w = W // grid_size

    if H % grid_size != 0 or W % grid_size != 0:

        policy_grids = policy_map.unfold(2, cell_h, cell_h).unfold(3, cell_w, cell_w)
        policy_grids = policy_grids[:, :, :grid_size, :grid_size, :, :]
    else:
        policy_grids = policy_map.view(B, 1, grid_size, cell_h, grid_size, cell_w)

    policy_grids = (
        policy_grids.permute(0, 2, 4, 1, 3, 5)
        .contiguous()
        .view(B, grid_size * grid_size, -1)
    )

    policy_grid_norm = policy_grids / (policy_grids.sum(dim=2, keepdim=True) + 1e-8)

    entropy_per_grid = -(policy_grid_norm * torch.log(policy_grid_norm + 1e-8)).sum(
        dim=2
    )

    return entropy_per_grid.mean()


class ReinforceLoss(nn.Module):
    def __init__(self, lambda_entropy: float = 0.01, grid_size: int = 16):
        super().__init__()
        self.lambda_entropy = lambda_entropy
        self.grid_size = grid_size

    def forward(self, policy_map, log_probs, avg_reward, valid_mask, lambda_entropy):
        """_summary_

        Args:
            policy_map (_type_): _description_
            log_probs (_type_): _description_
            avg_reward (_type_): _description_
            valid_mask (_type_): _description_
            lambda_entropy (_type_): _description_

        Returns:
            _type_: _description_
        """
        log_probs_sum = log_probs.sum(dim=1)  # Total log probability for each sample
        loss_rl = -(
            avg_reward.detach() * log_probs_sum
        ).mean()  # Reward-guided update (detach to avoid reward participating in gradient calculation)
        # [Core Modification] Call the new spatial entropy function
        entropy = spatial_entropy_regularization(policy_map, grid_size=self.grid_size)

        total_loss = loss_rl - lambda_entropy * entropy

        loss_components = {
            "total_loss": total_loss,
            "rl_loss": loss_rl.item(),
            "entropy": entropy,
            "avg_reward": avg_reward.mean().item(),
        }
        return loss_components
