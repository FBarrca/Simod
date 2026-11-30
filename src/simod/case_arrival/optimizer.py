import hashlib
import json
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from simod.search import STATUS_FAIL, STATUS_OK, search
from pix_framework.discovery.case_arrival import CaseArrivalModel, discover_case_arrival_calendar, _get_inter_arrival_times
from pix_framework.statistics.utils import remove_outliers
from pix_framework.statistics.distribution import get_best_fitting_distribution, get_observations_histogram
from pix_framework.filesystem.file_manager import create_folder, get_random_folder_id, remove_asset

from .settings import HyperoptIterationParams
from ..cli_formatter import print_message, print_step, print_subsection
from ..event_log.event_log import EventLog
from ..settings.case_arrival_settings import CaseArrivalSettings
from ..simulation.parameters.BPS_model import BPSModel
from ..simulation.prosimos import copy_simulation_outputs, simulate_and_evaluate, simulation_workers
from ..utilities import get_process_model_path, get_simulation_parameters_path, hyperopt_step


class CaseArrivalOptimizer:
    """
    Optimizes the case-arrival of a business process simulation (BPS) model using hyperparameter
    optimization.

    This class performs iterative optimization to refine the case arrival model of a BPS model..

    The search space is built based on the parameters ranges in [settings].

    Attributes
    ----------
    event_log : :class:`EventLog`
        Event log containing train and validation partitions.
    initial_bps_model : :class:`BPSModel`
        Business process simulation (BPS) model to use as a base, by replacing its control-flow model
        with the discovered one in each iteration.
    settings : :class:`~simod.settings.case_arrival_settings.CaseArrivalSettings`
        Configuration settings to build the search space for the optimization process.
    base_directory : :class:`pathlib.Path`
        Root directory where output files will be stored.
    best_bps_model : :class:`BPSModel`, optional
        Best discovered BPS model after the optimization process.
    evaluation_measurements : :class:`pandas.DataFrame`
        Quality measures recorded for each hyperopt iteration.

    Notes
    -----
    - Currently, this process only optimizes the threshold to discard outliers when learning the
    inter-arrival probability distribution.
    """

    # Event log with train/validation partitions
    event_log: EventLog
    # BPS model taken as starting point
    initial_bps_model: BPSModel
    # Configuration settings
    settings: CaseArrivalSettings
    # Root directory for the output files
    base_directory: Path
    # Path to the best process model
    best_bps_model: Optional[BPSModel]
    # Quality measure of each hyperopt iteration
    evaluation_measurements: pd.DataFrame

    def __init__(
        self,
        event_log: EventLog,
        bps_model: BPSModel,
        settings: CaseArrivalSettings,
        base_directory: Path,
    ):
        # Save event log, optimization settings, and output directory
        self.event_log = event_log
        self.initial_bps_model = bps_model.deep_copy()
        self.settings = settings
        self.base_directory = base_directory
        # Check if it is needed to discover the process model
        self.best_bps_model = None
        # Initialize table to store quality measures of each iteration
        self.evaluation_measurements = pd.DataFrame(
            columns=[
                "distance",
                "metric",
                "status",
                "outlier_threshold",
            ]
        )
        self._calendar = None
        self._distributions = {}
        self._evaluations = {}
        self.trials = []
        self.iteration_index = 0

    def _hyperopt_iteration(self, hyperopt_iteration_dict: dict):
        # Report new iteration
        print_subsection(f"Case Arrival Model optimization iteration {self.iteration_index}")
        # Initialize status
        status = STATUS_OK
        # Create folder for this iteration
        output_dir = self.base_directory / get_random_folder_id(prefix="iteration_")
        create_folder(output_dir)
        # Initialize BPS model for this iteration
        current_bps_model = self.initial_bps_model.deep_copy()
        # Parameters of this iteration
        hyperopt_iteration_params = HyperoptIterationParams.from_hyperopt_dict(
            hyperopt_dict=hyperopt_iteration_dict,
            optimization_metric=self.settings.optimization_metric,
            output_dir=output_dir,
            project_name=self.event_log.process_name,
        )
        print_message(f"Parameters: {hyperopt_iteration_params}")

        # Discover case arrival model
        status, current_bps_model.case_arrival_model = hyperopt_step(
            status,
            self._discover_case_arrival_model,
            hyperopt_iteration_params,
        )

        # Simulate candidate and evaluate its quality
        status, evaluation_measurements = hyperopt_step(
            status,
            self._simulate_bps_model,
            current_bps_model,
            hyperopt_iteration_params.output_dir
        )

        # Define the response of this iteration
        status, response = self._define_response(
            status, evaluation_measurements, hyperopt_iteration_params.output_dir, current_bps_model.process_model
        )
        print(f"Case Arrival Model optimization iteration response: {response}")

        # Save the quality of this evaluation and increase iteration index
        self._process_measurements(hyperopt_iteration_params, status, evaluation_measurements)
        self.iteration_index += 1

        return response

    def run(self) -> HyperoptIterationParams:
        """
        Run the case arrival optimization process.

        This method defines the hyperparameter search space and executes a
        differential-evolution search to discover the best case arrival model.
        It evaluates multiple iterations and selects the best-performing set of parameters
        for its discovery.

        Returns
        -------
        :class:`~simod.case_arrival.settings.HyperoptIterationParams`
            The parameters of the best iteration of the optimization process.
        """
        # Define search space
        self.iteration_index = 0
        self._calendar = None
        self._distributions.clear()
        self._evaluations.clear()
        search_space = self._define_search_space()

        with simulation_workers(self.settings.num_evaluations_per_iteration):
            self.trials, best_result = search(search_space, self._hyperopt_iteration, self.settings.num_iterations)


        # Re-build parameters of the best hyperopt iteration
        best_hyperopt_parameters = HyperoptIterationParams.from_hyperopt_dict(
            hyperopt_dict=best_result["params"],
            optimization_metric=self.settings.optimization_metric,
            output_dir=best_result["output_dir"],
            project_name=self.event_log.process_name,
        )

        # Instantiate best BPS model
        self.best_bps_model = self.initial_bps_model.deep_copy()
        # Update best process model (save it in base directory)
        self.best_bps_model.process_model = get_process_model_path(self.base_directory, self.event_log.process_name)
        shutil.copyfile(best_result["process_model_path"], self.best_bps_model.process_model)
        # Update simulation parameters (save them in base directory)
        best_parameters_path = get_simulation_parameters_path(self.base_directory, self.event_log.process_name)
        shutil.copyfile(
            get_simulation_parameters_path(best_result["output_dir"], self.event_log.process_name), best_parameters_path
        )
        # Update case arrival model
        self.best_bps_model.case_arrival_model = CaseArrivalModel.from_dict(json.load(open(best_parameters_path, "r")))

        # Save evaluation measurements
        self.evaluation_measurements.sort_values("distance", ascending=True, inplace=True)
        self.evaluation_measurements.to_csv(self.base_directory / "evaluation_measures.csv", index=False)

        # Return settings of the best iteration
        return best_hyperopt_parameters

    def _define_search_space(self) -> dict:
        return {"outlier_threshold": self.settings.outlier_threshold}

    def cleanup(self):
        remove_asset(self.base_directory)

    @staticmethod
    def _define_response(
        status: str,
        evaluation_measurements: list,
        output_dir: Path,
        process_model_path: Path
    ) -> Tuple[str, dict]:
        # Compute mean distance if status is OK
        if status == STATUS_OK:
            distance = np.mean([x["distance"] for x in evaluation_measurements])
            # Change status if distance value is negative
            if distance < 0.0:
                status = STATUS_FAIL
        else:
            distance = 1.0
        # Define response dict
        response = {
            "loss": distance,
            "status": status,  # Status of the optimization iteration
            "output_dir": output_dir,
            "process_model_path": process_model_path,
        }
        # Return updated status and processed response
        return status, response

    def _process_measurements(self, params: HyperoptIterationParams, status, evaluation_measurements):
        optimization_parameters = params.to_dict()
        optimization_parameters["status"] = status

        if status == STATUS_OK:
            for measurement in evaluation_measurements:
                values = {
                    "distance": measurement["distance"],
                    "metric": measurement["metric"],
                }
                values = values | optimization_parameters
                self.evaluation_measurements = pd.concat([self.evaluation_measurements, pd.DataFrame([values])])
        else:
            values = {
                "distance": 0,
                "metric": params.optimization_metric,
            }
            values = values | optimization_parameters
            self.evaluation_measurements = pd.concat([self.evaluation_measurements, pd.DataFrame([values])])

    def _discover_case_arrival_model(self, params: HyperoptIterationParams) -> CaseArrivalModel:
        print_step(f"Discovering Case Arrival Model with threshold {params.outlier_threshold}")
        if self._calendar is None:
            log, ids = self.event_log.train_partition, self.event_log.log_ids
            self._intervals = _get_inter_arrival_times(log, ids)
            self._calendar = discover_case_arrival_calendar(log, ids)
        retained = remove_outliers(self._intervals, params.outlier_threshold)
        key = hashlib.sha256(np.asarray(retained, dtype=np.float64).tobytes()).digest()
        if key not in self._distributions:
            if self.settings.use_observed_arrival_distribution:
                distribution = get_observations_histogram(retained)
            else:
                distribution = get_best_fitting_distribution(retained).to_prosimos_distribution()
            self._distributions[key] = distribution
        return CaseArrivalModel(self._calendar, self._distributions[key])

    def _simulate_bps_model(self, bps_model: BPSModel, output_dir: Path) -> List[dict]:
        bps_model.replace_activity_names_with_ids()

        json_parameters_path = bps_model.to_json(output_dir, self.event_log.process_name)

        # All other model components are fixed throughout this stage.
        key = json.dumps(bps_model.case_arrival_model.to_dict(), sort_keys=True)
        if key in self._evaluations:
            previous, measures = self._evaluations[key]
            copy_simulation_outputs(previous, output_dir)
            return measures
        evaluation_measures = simulate_and_evaluate(
            process_model_path=bps_model.process_model,
            parameters_path=json_parameters_path,
            output_dir=output_dir,
            simulation_cases=self.event_log.validation_partition[self.event_log.log_ids.case].nunique(),
            simulation_start_time=self.event_log.validation_partition[self.event_log.log_ids.start_time].min(),
            validation_log=self.event_log.validation_partition,
            validation_log_ids=self.event_log.log_ids,
            metrics=[self.settings.optimization_metric],
            num_simulations=self.settings.num_evaluations_per_iteration,
            seeds=range(4217, 4217 + self.settings.num_evaluations_per_iteration),
        )

        if evaluation_measures and all(np.isfinite(m["distance"]) and m["distance"] >= 0 for m in evaluation_measures):
            self._evaluations[key] = (output_dir, evaluation_measures)
        return evaluation_measures
