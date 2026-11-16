from types import SimpleNamespace
import numpy as np
import pytest
import torch
from fingraph.hetero_temporal import Snapshot
from fingraph.hetero_models import Result
from fingraph.hetero_training import TrainConfig, fit, weighted_sum


def tiny():
    snapshots = {}
    for step in (1, 2, 3):
        snapshots[step] = Snapshot(
            step=step, tx_global=torch.arange(3) + 3 * (step - 1),
            addr_global=torch.arange(2), x=torch.randn(3, 4),
            y=torch.tensor([0, 1, -1]), a=torch.ones(2, 4),
            history=torch.zeros(2, 6), tt=torch.tensor([[0], [1]]),
            inp=torch.tensor([[0, 1], [0, 1]]),
            out=torch.tensor([[0, 1], [1, 0]]))
    return SimpleNamespace(snapshots=snapshots, train_end=2,
                           tx_ids=np.array([str(i) for i in range(9)]),
                           addresses=np.array(['A', 'B']),
                           feature_names=['a', 'b', 'c', 'd'],
                           feature_mode='synthetic', audit={'tx': 9})


def test_loss_equivalence():
    z = torch.tensor([[.2, .7], [.6, -.1], [9., -9.]])
    y = torch.tensor([1, 0, -1])
    w = torch.tensor([1., 3.])
    r1 = Result(z[:, 1]-z[:, 0], z, class_logits=z)
    r2 = Result(z[:, 1]-z[:, 0], z)
    torch.testing.assert_close(weighted_sum(r1, y, w), weighted_sum(r2, y, w))


@pytest.mark.parametrize('name', ['GraphSAGE', 'HeteroGraphSAGE', 'RATH-Temporal'])
def test_fit(tmp_path, name):
    if name == 'GraphSAGE':
        pytest.importorskip('torch_geometric')
    torch.manual_seed(7)
    p = tiny()
    cfg = TrainConfig(hidden_dim=16, epochs=2, patience=2)
    stats = fit(name, p, tmp_path, cfg, 'cpu')
    assert stats['n'] == 2 and stats['positives'] == 1
    assert stats['epochs_completed'] == 2
    assert (tmp_path / 'best.pt').exists()
    assert (tmp_path / 'last.pt').exists()
    again = fit(name, p, tmp_path, cfg, 'cpu', resume=True)
    assert again == stats
