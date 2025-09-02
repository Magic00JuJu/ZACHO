import numpy as np
import torch
from torch.utils.data import Dataset


class DataGeneration(Dataset):
    def __init__(self, num_samples, input_size, max_rate_f1=0.7, min_rate_f1=0.3, max_rate_f2=0.7, min_rate_f2=0.3,
                 seed=None):
        super(DataGeneration, self).__init__()

        if max_rate_f1 > 1 or max_rate_f2 > 1:
            raise ValueError(':param max_rate: must be <= 1')
        if min_rate_f1 < 0 or min_rate_f2 < 0:
            raise ValueError(':param min_rate: must be >= 0')

        if seed is None:
            seed = np.random.randint(1234567890)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.num_samples = num_samples
        self.max_rate_f1 = max_rate_f1
        self.min_rate_f1 = min_rate_f1
        self.max_rate_f2 = max_rate_f2
        self.min_rate_f2 = min_rate_f2

        # All items will have their own intrinsic feature1/feature2/value in [1, 10),
        perturbation_shape = (num_samples, 1, input_size + 1)
        feature_1 = torch.randint(1, 10, perturbation_shape)
        feature_1[:, 0, 0] = 0
        feature_2 = torch.randint(1, 10, perturbation_shape)
        feature_2[:, 0, 0] = 0
        value = torch.randint(1, 10, perturbation_shape)
        value[:, 0, 0] = 0
        sum_feature_1 = torch.sum(feature_1, dim=2, keepdim=True)
        sum_feature_2 = torch.sum(feature_2, dim=2, keepdim=True)
        self.sum_value = torch.sum(value, dim=2, keepdim=True)

        # self.lim are the limitation of knapsack in feature1/feature2
        self.lim_f1 = sum_feature_1 * torch.empty((num_samples, 1, 1)).uniform_(min_rate_f1, max_rate_f1)
        self.lim_f2 = sum_feature_2 * torch.empty((num_samples, 1, 1)).uniform_(min_rate_f1, max_rate_f1)

        norm_f1 = feature_1 / self.lim_f1
        norm_f2 = feature_2 / self.lim_f2
        norm_v = value / self.sum_value

        # hence initial limitation is scaled to 1., save self.lim and cal lim change in dynamic fn
        lim = torch.full(perturbation_shape, 1.)
        re = torch.full(perturbation_shape, 0.)

        self.initial_features = torch.tensor(np.concatenate((norm_f1, norm_f2, norm_v), axis=1))
        # perturbation factor include perturbation factor of 3 features and env resource budgets-area power and SER
        self.perturbation_factor = torch.tensor(np.concatenate((lim, lim, lim, lim, lim, re), axis=1))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return (self.initial_features[idx], self.perturbation_factor[idx], [],  self.lim_f1[idx], self.lim_f2[idx], self.sum_value[idx])

    def update_mask(self, mask, initial_features, perturbation, chosen_idx=None):
        """Updates the mask used to hide non-valid FFs.
        """
        mask.scatter_(1, chosen_idx.unsqueeze(1), 0)

        # Convert floating point to integers for calculations
        global_lim_1 = perturbation.data[:, 0, 1:]  # (batch_size, seq_len)
        global_lim_2 = perturbation.data[:, 1, 1:]  # (batch_size, seq_len)

        global_d_f1 = perturbation.data[:, 2, 1:]
        global_d_f2 = perturbation.data[:, 3, 1:]

        feature_1 = initial_features.data[:, 0, 1:]     # (batch_size, seq_len)
        feature_2 = initial_features.data[:, 1, 1:]     # (batch_size, seq_len)

        # Note that the first FF is the empty, which always has a [0, 0 ,0] feature to fit batch training
        new_mask = (feature_1 * global_d_f1).lt(global_lim_1) * (feature_2 * global_d_f2).lt(global_lim_2)
        mask[:, 1:] = new_mask * mask[:, 1:]
        is_done = mask[:, 1:].sum(dim=1).eq(0)
        mask[is_done, 0] = 1

        return mask.float()

    def update_dynamic(self, initial_features, perturbation, chosen_idx):
        """Updates the (load, demand) dataset values."""

        # Clone the dynamic variable so we don't mess up graph
        d_feature_1 = perturbation[:, 2].clone()
        d_feature_2 = perturbation[:, 3].clone()
        d_value = perturbation[:, 4].clone()

        all_lim_1 = perturbation[:, 0].clone()  # torch.Size([256, input_size])
        all_lim_2 = perturbation[:, 1].clone()
        total_v = perturbation[:, 5].clone()
        all_feature_1 = initial_features[:, 0].clone()
        all_feature_2 = initial_features[:, 1].clone()
        all_value = initial_features[:, 2].clone()

        lim_1 = torch.gather(all_lim_1, 1, chosen_idx.unsqueeze(1))
        lim_2 = torch.gather(all_lim_2, 1, chosen_idx.unsqueeze(1))
        t_v = torch.gather(total_v, 1, chosen_idx.unsqueeze(1))
        d_f1 = torch.gather(d_feature_1, 1, chosen_idx.unsqueeze(1))
        d_f2 = torch.gather(d_feature_2, 1, chosen_idx.unsqueeze(1))
        d_v = torch.gather(d_value, 1, chosen_idx.unsqueeze(1))
        f1 = torch.gather(all_feature_1, 1, chosen_idx.unsqueeze(1))
        f2 = torch.gather(all_feature_2, 1, chosen_idx.unsqueeze(1))
        v = torch.gather(all_value, 1, chosen_idx.unsqueeze(1))

        new_lim_1 = torch.clamp(lim_1 - f1 * d_f1, min=0)
        new_lim_2 = torch.clamp(lim_2 - f2 * d_f2, min=0)
        new_t_v = torch.clamp(t_v + v * d_v, min=0)

        all_lim_1 = new_lim_1.expand(-1, all_lim_1.shape[1])
        all_lim_2 = new_lim_2.expand(-1, all_lim_2.shape[1])
        total_v = new_t_v.expand(-1, total_v.shape[1])

        random_factors_1 = 1.00 + torch.rand_like(d_feature_1) * 0.03
        random_factors_2 = 1.00 + torch.rand_like(d_feature_2) * 0.03
        random_factors_3 = 0.98 + torch.rand_like(d_value) * 0.05

        new_f1 = d_feature_1 * random_factors_1
        new_f2 = d_feature_2 * random_factors_2
        new_d_v = d_value * random_factors_3

        tensor = torch.cat((all_lim_1.unsqueeze(1), all_lim_2.unsqueeze(1),
                            new_f1.unsqueeze(1), new_f2.unsqueeze(1), new_d_v.unsqueeze(1), total_v.unsqueeze(1)), 1)
        return torch.tensor(tensor.data, device=perturbation.device)


def reward(perturbation, lim, v):
    """
    Euclidean total value
    """
    # Convert the indices back into a tour
    value = perturbation[:, 5, 1].clone()
    lim_0 = perturbation[:, 0, 1].clone()
    lim_1 = perturbation[:, 1, 1].clone()

    total_values = ((value * v) / lim) - lim_0 - lim_1

    return total_values
