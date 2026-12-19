import torch


def build_tta_density_map(points, batch_size, point_cloud_range, grid_size=32):
    """Build a normalized coarse BEV point-density map for SG-DFA."""
    if torch.is_tensor(points):
        points_tensor = points
    else:
        points_tensor = torch.as_tensor(points, dtype=torch.float32)

    size = max(int(grid_size), 1)
    density = points_tensor.new_zeros((int(batch_size), size * size))
    if points_tensor.numel() == 0:
        return density.view(int(batch_size), 1, size, size)

    point_range = points_tensor.new_tensor(point_cloud_range).view(-1)
    x_min, y_min, _, x_max, y_max, _ = point_range[:6]
    x_norm = (points_tensor[:, 1] - x_min) / (x_max - x_min).clamp_min(1e-6)
    y_norm = (points_tensor[:, 2] - y_min) / (y_max - y_min).clamp_min(1e-6)
    x_index = (x_norm * size).long()
    y_index = (y_norm * size).long()
    batch_indices = points_tensor[:, 0].long()
    valid = (
        (batch_indices >= 0) & (batch_indices < int(batch_size))
        & (x_index >= 0) & (x_index < size)
        & (y_index >= 0) & (y_index < size)
    )
    if not bool(valid.any()):
        return density.view(int(batch_size), 1, size, size)

    flat_indices = batch_indices[valid] * size * size + y_index[valid] * size + x_index[valid]
    density.view(-1).scatter_add_(0, flat_indices, density.new_ones(flat_indices.shape[0]))
    density = torch.log1p(density).view(int(batch_size), 1, size, size)
    density = density / density.amax(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    return density
