"""Unit tests for ML-Project-01 v2.2 additions."""

import unittest
import numpy as np
import pandas as pd
from data_quality_auditor import DataQualityAuditor
from distribution_drift import DistributionDriftEstimator
from data_slice_miner import DataSliceMiner
from residual_analyzer import ResidualDiagnosticAnalyzer
from cloud_cost_optimizer import CloudCostOptimizer


class TestExtendedSuiteV3(unittest.TestCase):
    """Tests for v2.2 modules."""

    def test_data_quality_auditor(self):
        df = pd.DataFrame({"num": [1.0, 2.0, np.nan, 4.0], "cat": ["A", "B", "A", "B"]})
        res = DataQualityAuditor.audit_quality(df)
        self.assertIn("completeness_score", res)
        self.assertEqual(res["total_rows"], 4)

    def test_distribution_drift(self):
        ref = pd.DataFrame({"val": np.random.normal(0, 1, 100)})
        curr = pd.DataFrame({"val": np.random.normal(0, 1, 100)})
        estimator = DistributionDriftEstimator(drift_threshold=0.5)
        res = estimator.calculate_feature_drift(ref, curr, ["val"])
        self.assertIn("drift_detected", res)

    def test_data_slice_miner(self):
        df = pd.DataFrame({"category": ["X", "X", "Y", "Y"] * 10, "num": range(40)})
        y_true = pd.Series(np.ones(40) * 10)
        y_pred = np.ones(40) * 12
        slices = DataSliceMiner.mine_worst_slices(df, y_true, y_pred, min_cohort_size=5)
        self.assertGreaterEqual(len(slices), 1)

    def test_residual_diagnostics(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 1.9, 3.2, 3.9, 5.1])
        diag = ResidualDiagnosticAnalyzer.audit_residuals(y_true, y_pred)
        self.assertIn("durbin_watson_stat", diag)
        self.assertIn("is_homoscedastic", diag)

    def test_cloud_cost_optimizer(self):
        recommendation = CloudCostOptimizer.recommend_instance(peak_qps_target=50.0)
        self.assertIn("recommended_instance", recommendation)
        self.assertGreater(recommendation["estimated_monthly_cost_usd"], 0)

    def test_psi_and_cost_projection(self):
        from cost_analyzer import BusinessCostAnalyzer
        ref = np.random.normal(0, 1, 100)
        curr = np.random.normal(0.1, 1, 100)
        psi = DistributionDriftEstimator.calculate_population_stability_index(ref, curr)
        self.assertIsInstance(psi, float)

        proj = BusinessCostAnalyzer.project_annual_cloud_cost(100.0, 0.10)
        self.assertEqual(proj["base_annual_cost_usd"], 1200.0)
        self.assertEqual(proj["projected_next_year_usd"], 1320.0)

    def test_data_cleaner_and_multiregion(self):
        from data_cleaner import DataCleaner
        clean_text = DataCleaner.strip_html_tags("<p>Hello <b>World</b></p>")
        self.assertEqual(clean_text, "Hello World")

        reg_costs = CloudCostOptimizer.estimate_multiregion_cost(100.0, ["us-east-1", "eu-west-1"])
        self.assertIn("total_multiregion_usd", reg_costs)

    def test_v2_6_helpers(self):
        from data_sampler import DataSampler
        from feature_hash_encoder import FeatureHashEncoder
        from model_calibrator import ModelCalibrator
        from threshold_optimizer import ThresholdOptimizer

        orig = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        samp = pd.DataFrame({"a": [1, 2]})
        stats = DataSampler.get_sampling_stats(orig, samp)
        self.assertEqual(stats["original_rows"], 5)
        self.assertEqual(stats["sampled_rows"], 2)

        hasher = FeatureHashEncoder(n_features=8)
        c_rate = hasher.estimate_collision_rate(["feat_a", "feat_b", "feat_c"])
        self.assertIsInstance(c_rate, float)

        brier = ModelCalibrator.brier_score(np.array([1, 0, 1]), np.array([0.9, 0.1, 0.8]))
        self.assertLess(brier, 0.1)

        curve = ThresholdOptimizer.generate_cost_curve(np.array([1, 0, 1]), np.array([0.9, 0.1, 0.8]), n_points=5)
        self.assertEqual(len(curve), 5)

    def test_v2_7_helpers(self):
        from dataset_fingerprint import DatasetFingerprinter
        from leakage_detector import DataLeakageDetector
        from sample_weigher import SampleWeigher
        from tabular_synthesizer import TabularCopulaSynthesizer

        df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "target": [10.0, 20.0, 30.0, 40.0, 50.0]})
        q_fp = DatasetFingerprinter.compute_quantile_fingerprint(df)
        self.assertIn("x", q_fp)

        dup_leak = DataLeakageDetector.detect_duplicate_target_leakage(df, "target")
        self.assertEqual(len(dup_leak), 0)

        w = np.array([0.01, 1.0, 100.0])
        w_clipped = SampleWeigher.clip_extreme_weights(w, 0.1, 10.0)
        self.assertAlmostEqual(np.mean(w_clipped), 1.0, places=3)

        sim = TabularCopulaSynthesizer.get_correlation_similarity_score(df, df)
        self.assertEqual(sim, 1.0)

    def test_v2_8_helpers(self):
        from data_contract import DataContract
        from feature_cache import FeatureStoreCache
        from pipeline_profiler import PipelineProfiler

        df = pd.DataFrame({"pos": [1.0, 2.0, 3.0], "neg": [1.0, -2.0, 3.0]})
        viol = DataContract.validate_non_negative_constraint(df, ["pos"])
        self.assertEqual(len(viol), 0)
        viol_neg = DataContract.validate_non_negative_constraint(df, ["neg"])
        self.assertEqual(len(viol_neg), 1)

        cache = FeatureStoreCache(default_ttl_seconds=1)
        cache.put("user_1", {"f1": 10}, ttl_seconds=-1)
        purged = cache.purge_expired_keys()
        self.assertEqual(purged, 1)

        profiler = PipelineProfiler()
        with profiler.track_stage("stage_a"):
            pass
        bd = profiler.get_stage_percentage_breakdown()
        self.assertIn("stage_a", bd)

    def test_v2_9_helpers(self):
        from data_sanitizer import DataSanitizer
        from data_quality_auditor import DataQualityAuditor
        from residual_analyzer import ResidualDiagnosticAnalyzer
        from conformal_predictor import ConformalPredictor
        from early_stopping import EarlyStopping
        from learning_rate_scheduler import LRScheduler
        from cost_analyzer import BusinessCostAnalyzer
        from cloud_cost_optimizer import CloudCostOptimizer
        from model_rule_exporter import ModelRuleExporter
        from uncertainty_estimator import EnsembleUncertaintyEstimator
        from distribution_drift import DistributionDriftEstimator
        from data_slice_miner import DataSliceMiner
        from drift_alerter import DriftAlerter
        from feature_clusterer import FeatureClusterer
        from loss_functions import log_hyperbolic_cosine_error
        from feature_engineer import FeatureEngineer

        sanitizer = DataSanitizer()
        patterns = sanitizer.get_registered_patterns()
        self.assertIn("email", patterns)

        df = pd.DataFrame({"const": [1, 1, 1], "var": [1, 2, 3]})
        const_cols = DataQualityAuditor.detect_constant_columns(df)
        self.assertEqual(const_cols, ["const"])

        cd = ResidualDiagnosticAnalyzer.compute_cooks_distance_approximation(
            np.array([1.0, 2.0]), np.array([0.1, 0.2])
        )
        self.assertEqual(len(cd), 2)

        cp = ConformalPredictor()
        cp.quantile_residual_ = 1.0
        widths = cp.get_adaptive_interval_widths(np.array([1.0]))
        self.assertAlmostEqual(widths[0], 2.0)

        es = EarlyStopping(patience=2)
        es.step(0.5)
        es.step(0.4)
        self.assertEqual(es.best_epoch, 2)

        lr = LRScheduler.linear_warmup_cosine_decay(0.01, epoch=2, total_epochs=20, warmup_epochs=5)
        self.assertGreater(lr, 0.0)

        roi = BusinessCostAnalyzer.compute_roi_savings(10000.0, 2000.0)
        self.assertEqual(roi["net_savings_usd"], 8000.0)

        spot = CloudCostOptimizer.recommend_spot_instance(50.0)
        self.assertIn("spot_monthly_cost_usd", spot)

        py_code = ModelRuleExporter.export_to_python_code({"intercept": 1.0, "coefficients": {"x": 2.0}})
        self.assertIn("def predict_linear", py_code)

        ent = EnsembleUncertaintyEstimator.compute_ensemble_entropy(np.array([[0.5, 0.5]]))
        self.assertGreater(ent[0], 0.0)

        js = DistributionDriftEstimator.compute_jensen_shannon_divergence(np.array([1, 1]), np.array([1, 1]))
        self.assertAlmostEqual(js, 0.0, places=2)

        tbl = DataSliceMiner.compute_slice_disparity_table([])
        self.assertIn("slice_mae", tbl.columns)

        alerter = DriftAlerter(platform="slack")
        alerter.send_alert("Test Alert", severity="INFO")
        filtered = alerter.filter_alerts_by_platform("slack")
        self.assertEqual(len(filtered), 1)

        fc = FeatureClusterer()
        fc.fit(df)
        counts = fc.get_cluster_feature_counts()
        self.assertGreater(len(counts), 0)

        lch = log_hyperbolic_cosine_error(np.array([1.0]), np.array([1.0]))
        self.assertAlmostEqual(lch[0], 0.0, places=2)

        fe = FeatureEngineer()
        fe.fit(df)
        dim = fe.get_transformed_feature_dimension()
        self.assertEqual(dim, 2)



    def test_v2_10_helpers(self):
        from streaming_learner import StreamingOnlineLearner
        from loss_functions import normalized_root_mean_squared_error
        from pipeline_checkpoint import PipelineCheckpointManager
        from drift_alerter import DriftAlerter
        from logger import get_current_log_filepath

        # 1. StreamingOnlineLearner get_model_intercept
        learner = StreamingOnlineLearner()
        self.assertIsNone(learner.get_model_intercept())
        df = pd.DataFrame({"feat1": [1.0, 2.0, 3.0], "feat2": [2.0, 4.0, 6.0]})
        y = pd.Series([2.0, 4.0, 6.0])
        learner.partial_fit_batch(df, y)
        self.assertIsNotNone(learner.get_model_intercept())

        # 2. normalized_root_mean_squared_error
        nrmse = normalized_root_mean_squared_error(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        self.assertAlmostEqual(nrmse, 0.0, places=3)

        # 3. PipelineCheckpointManager list_available_checkpoints
        mgr = PipelineCheckpointManager()
        dummy_file = mgr.checkpoint_dir / "checkpoint_temp_stage.parquet"
        dummy_file.write_bytes(b"")
        try:
            self.assertIn("temp_stage", mgr.list_available_checkpoints())
        finally:
            if dummy_file.exists():
                dummy_file.unlink()

        # 4. DriftAlerter get_latest_alert
        alerter = DriftAlerter(platform="slack")
        self.assertIsNone(alerter.get_latest_alert())
        alerter.send_alert("Test Alert", severity="INFO")
        self.assertIsNotNone(alerter.get_latest_alert())

        # 5. logger get_current_log_filepath
        log_path = get_current_log_filepath()
        self.assertTrue(str(log_path).endswith(".log"))

    def test_v2_11_helpers(self):
        from concept_drift_detector import ConceptDriftDetector
        from multiclass_evaluator import MulticlassEvaluator
        from sample_weigher import SampleWeigher

        # 1. ConceptDriftDetector get_recent_window_mae
        cdd = ConceptDriftDetector(window_size=5)
        self.assertEqual(cdd.get_recent_window_mae(), 0.0)
        cdd.update(1.0, 2.0)
        cdd.update(2.0, 4.0)
        self.assertAlmostEqual(cdd.get_recent_window_mae(), 1.5, places=3)
        self.assertAlmostEqual(cdd.get_recent_window_mae(window_size=1), 2.0, places=3)

        # 2. MulticlassEvaluator compute_per_class_accuracy
        y_true = np.array(["A", "A", "B", "B"])
        y_pred = np.array(["A", "B", "B", "B"])
        per_class = MulticlassEvaluator.compute_per_class_accuracy(y_true, y_pred)
        self.assertEqual(per_class["A"], 0.5)
        self.assertEqual(per_class["B"], 1.0)

        # 3. SampleWeigher combine_sample_weights
        w1 = np.array([1.0, 2.0])
        w2 = np.array([2.0, 1.0])
        combined = SampleWeigher.combine_sample_weights(w1, w2)
        self.assertEqual(len(combined), 2)
        self.assertAlmostEqual(float(np.mean(combined)), 1.0, places=3)

    def test_v2_12_helpers(self):
        from sklearn.linear_model import LinearRegression
        from anomaly_scorer import EnsembleAnomalyScorer
        from bootstrap_evaluator import BootstrapEvaluator
        from calibration_plotter import CalibrationPlotter
        from confidence_estimator import ConfidenceEstimator
        from cross_validator import CrossValidator
        from data_sampler import DataSampler
        from feature_binarizer import FeatureDiscretizer
        from threshold_optimizer import ThresholdOptimizer

        # 1. EnsembleAnomalyScorer get_anomaly_rate
        scores_df = pd.DataFrame({"is_anomaly": [0, 1, 0, 0]})
        self.assertAlmostEqual(EnsembleAnomalyScorer.get_anomaly_rate(scores_df), 0.25, places=4)

        # 2. BootstrapEvaluator evaluate_rmse_ci
        be = BootstrapEvaluator(n_bootstraps=20, random_state=42)
        rmse_ci = be.evaluate_rmse_ci(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.5, 3.0]))
        self.assertIn("point_estimate", rmse_ci)
        self.assertGreaterEqual(rmse_ci["point_estimate"], 0.0)

        # 3. CalibrationPlotter compute_calibration_error
        mace = CalibrationPlotter.compute_calibration_error(
            np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]), n_bins=2
        )
        self.assertAlmostEqual(mace, 0.0, places=3)

        # 4. ConfidenceEstimator compute_empirical_coverage
        ce = ConfidenceEstimator(confidence_level=0.90)
        ce.q_hat_ = 1.0
        cov = ce.compute_empirical_coverage(np.array([1.0, 2.0, 5.0]), np.array([1.5, 2.5, 2.0]))
        self.assertAlmostEqual(cov, 2 / 3, places=3)

        # 5. CrossValidator compare_estimators
        cv = CrossValidator(n_splits=2)
        X_cv = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
        y_cv = pd.Series([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
        comp = cv.compare_estimators({"linreg": LinearRegression()}, X_cv, y_cv)
        self.assertEqual(comp.iloc[0]["model"], "linreg")

        # 6. DataSampler train_test_time_split
        df_time = pd.DataFrame({"ts": [3, 1, 2, 4, 5], "val": [30, 10, 20, 40, 50]})
        tr_df, te_df = DataSampler.train_test_time_split(df_time, "ts", test_fraction=0.4)
        self.assertEqual(len(tr_df), 3)
        self.assertEqual(len(te_df), 2)
        self.assertEqual(tr_df["ts"].tolist(), [1, 2, 3])

        # 7. FeatureDiscretizer get_bin_counts
        fd = FeatureDiscretizer(n_bins=3)
        fd.fit(pd.DataFrame({"a": [1, 2, 3, 4, 5, 6], "b": [10, 20, 30, 40, 50, 60]}))
        counts = fd.get_bin_counts()
        self.assertEqual(counts["a"], 3)
        self.assertEqual(counts["b"], 3)

        # 8. ThresholdOptimizer optimize_precision_at_recall
        y_bin = np.array([0, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.4, 0.35, 0.8, 0.9])
        opt = ThresholdOptimizer.optimize_precision_at_recall(y_bin, y_prob, min_recall=0.6)
        self.assertGreaterEqual(opt["recall"], 0.6)

    def test_v2_13_helpers(self):
        from outlier_detector import OutlierDetector
        from missing_value_handler import MissingValueHandler
        from memory_optimizer import DataFrameMemoryOptimizer
        from metric_tracker import MetricTracker
        from time_series_splitter import TemporalSplitter
        from target_encoder import OutOfFoldTargetEncoder
        from target_transformer import TargetTransformer
        from validator import DataFrameValidator

        # 1. OutlierDetector get_outlier_indices
        od_df = pd.DataFrame({"x": [1.0, 1.1, 0.9, 1.0, 1.2, 1.0, 0.95, 1.05, 100.0]})
        od = OutlierDetector(contamination=0.15, random_state=42)
        indices = od.get_outlier_indices(od_df)
        self.assertIn(8, indices)

        # 2. MissingValueHandler compute_missing_percentages
        mv_df = pd.DataFrame({"a": [1.0, None, 3.0, None], "b": [1, 2, 3, 4]})
        missing_pct = MissingValueHandler.compute_missing_percentages(mv_df)
        self.assertEqual(missing_pct, {"a": 50.0})

        # 3. DataFrameMemoryOptimizer estimate_memory_mb
        mem_mb = DataFrameMemoryOptimizer.estimate_memory_mb(mv_df)
        self.assertGreater(mem_mb, 0.0)

        # 4. MetricTracker get_best_metric
        mt = MetricTracker()
        self.assertIsNone(mt.get_best_metric("loss"))
        mt.update("loss", 0.8)
        mt.update("loss", 0.3)
        mt.update("loss", 0.5)
        self.assertAlmostEqual(mt.get_best_metric("loss", mode="min"), 0.3)
        self.assertAlmostEqual(mt.get_best_metric("loss", mode="max"), 0.8)

        # 5. TemporalSplitter get_split_sizes
        ts_df = pd.DataFrame({"val": list(range(20))})
        splitter = TemporalSplitter(n_splits=3)
        sizes = splitter.get_split_sizes(ts_df)
        self.assertEqual(len(sizes), 3)
        self.assertTrue(all(tr > 0 and te > 0 for tr, te in sizes))

        # 6. OutOfFoldTargetEncoder get_encoded_feature_names
        enc = OutOfFoldTargetEncoder(cv_folds=2)
        X_enc = pd.DataFrame({"cat": ["a", "b", "a", "b"]})
        y_enc = pd.Series([1.0, 2.0, 1.5, 2.5])
        enc.fit_transform(X_enc, y_enc)
        self.assertEqual(enc.get_encoded_feature_names(), ["cat_target_enc"])

        # 7. TargetTransformer is_skew_reduced
        y_raw = pd.Series([1.0, 1.0, 1.0, 2.0, 2.0, 10.0, 100.0])
        tt = TargetTransformer(method="log1p")
        y_trans = tt.fit_transform(y_raw)
        self.assertTrue(TargetTransformer.is_skew_reduced(y_raw, y_trans))

        # 8. DataFrameValidator run_all_checks
        val_df = pd.DataFrame({"f1": [1.0, None, None], "f2": [1.0, 2.0, 3.0]})
        violations = DataFrameValidator.run_all_checks(val_df, ["f1", "missing_col"], max_null_ratio=0.5)
        self.assertEqual(len(violations), 2)

    def test_v2_14_helpers(self):
        import tempfile
        from pathlib import Path
        from alert_notifier import AlertNotifier
        from batch_processor import BatchProcessor
        from bayesian_optimizer import BayesianHyperparameterOptimizer
        from counterfactual_explainer import CounterfactualExplainer
        from data_cleaner import DataCleaner
        from data_drift_detector import DataDriftDetector
        from eda_analyzer import EDAAnalyzer
        from ensemble_model import EnsembleBuilder

        # 1. AlertNotifier build_payload
        payload = AlertNotifier.build_payload("Alert", "Drift detected", level="warning", details={"psi": 0.3})
        self.assertEqual(payload["level"], "warning")
        self.assertEqual(payload["details"]["psi"], 0.3)

        # 2. BatchProcessor estimate_total_chunks
        bp = BatchProcessor(chunk_size=2)
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
            tmp.write("a,b\n1,2\n3,4\n5,6\n7,8\n9,10\n")
            tmp_path = Path(tmp.name)
        try:
            self.assertEqual(bp.estimate_total_chunks(tmp_path), 3)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        # 3. BayesianHyperparameterOptimizer get_best_trial_summary
        opt = BayesianHyperparameterOptimizer(param_bounds={"x": (0.0, 1.0)})
        self.assertEqual(opt.get_best_trial_summary()["n_trials"], 0)
        opt.X_history = [[0.2], [0.8]]
        opt.y_history = [0.5, 0.9]
        best = opt.get_best_trial_summary()
        self.assertEqual(best["best_score"], 0.9)
        self.assertEqual(best["best_params"], {"x": 0.8})

        # 4. CounterfactualExplainer get_changed_feature_names
        changed = CounterfactualExplainer.get_changed_feature_names({"modified_features": {"age": {}, "income": {}}})
        self.assertEqual(changed, ["age", "income"])

        # 5. DataCleaner normalize_column_names
        norm = DataCleaner.normalize_column_names([" User ID ", "Total-Score (%)"])
        self.assertEqual(norm, ["user_id", "total_score"])

        # 6. DataDriftDetector get_drifted_feature_summary
        report = {"details": {"f1": {"psi": 0.35, "is_drifted": True}, "f2": {"psi": 0.05, "is_drifted": False}}}
        self.assertEqual(DataDriftDetector.get_drifted_feature_summary(report), {"f1": 0.35})

        # 7. EDAAnalyzer get_skewed_features
        eda_df = pd.DataFrame({"sym": [1, 2, 3, 4, 5], "skewed": [1, 1, 1, 1, 100]})
        self.assertEqual(EDAAnalyzer.get_skewed_features(eda_df, skew_threshold=1.0), ["skewed"])

        # 8. EnsembleBuilder get_base_estimator_names
        eb = EnsembleBuilder()
        self.assertEqual(eb.get_base_estimator_names(), ["ridge", "rf", "gb"])


if __name__ == "__main__":
    unittest.main()




