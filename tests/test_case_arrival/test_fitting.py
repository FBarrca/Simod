from types import SimpleNamespace

import numpy as np
import pytest
from pix_framework.discovery.case_arrival import discover_case_arrival_model
from pix_framework.io.event_log import DEFAULT_XES_IDS as IDS, read_csv_log

from simod.case_arrival.optimizer import CaseArrivalOptimizer
from simod.settings.case_arrival_settings import CaseArrivalSettings
from simod.simulation.parameters.BPS_model import BPSModel


@pytest.mark.parametrize("observed", [False, True])
def test_retained_sample_controls_fit(entry_point, tmp_path, observed):
    train = read_csv_log(entry_point / "LoanApp_simplified.csv.gz", IDS)
    log = SimpleNamespace(train_partition=train, log_ids=IDS)
    opt = CaseArrivalOptimizer(log, BPSModel(), CaseArrivalSettings(use_observed_arrival_distribution=observed), tmp_path)
    for threshold in (5, 50, 1e9):
        np.random.seed(42)
        expected = discover_case_arrival_model(train, IDS, outlier_threshold=threshold,
                                               use_observed_arrival_distribution=observed)
        np.random.seed(42)
        actual = opt._discover_case_arrival_model(SimpleNamespace(outlier_threshold=threshold))
        assert actual.to_dict() == expected.to_dict()
    assert len(opt._distributions) == 2
