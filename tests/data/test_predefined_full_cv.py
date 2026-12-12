"""A saved K-fold partition needs no samples permanently reserved for training."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import KFold, PredefinedSplit

from composite_krr.config.schema import PredefinedSplitConfig, RandomSplit
from composite_krr.data.splits import prepare_splits, validate_predefined_splits


class SplitPreparationTests(unittest.TestCase):
    def test_subsampled_global_indices_and_local_folds(self):
        for stratify, train, test in (
            (False, [1, 0, 6, 7, 2, 3], [9, 12, 4, 11]),
            (True, [1, 3, 6, 4, 12, 11], [9, 2, 7, 0]),
        ):
            split = RandomSplit(n_train=6, n_folds=3, n_samples=10, stratify=stratify, n_strata=3)
            pool, held_out, cv = prepare_splits(
                split, np.arange(14) ** 2, seed=12, rng=np.random.default_rng(12),
            )
            np.testing.assert_array_equal(pool, train)
            np.testing.assert_array_equal(held_out, test)
            self.assertEqual([v.tolist() for _, v in cv.split(pool)], [[0, 4], [1, 2], [3, 5]])

    def test_predefined_pool_orders_folds_after_fixed_training_rows(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "train.npy", [5, 0])
            np.savez(root / "validation.npz", fold1=[6, 1], fold0=[2])
            np.save(root / "test.npy", [4, 3])
            split = PredefinedSplitConfig(
                mode="predefined", train_indices=str(root / "train.npy"),
                validation_folds=str(root / "validation.npz"), test_indices=str(root / "test.npy"),
            )
            pool, test, cv = prepare_splits(split, np.arange(7), seed=1, rng=None)
        np.testing.assert_array_equal(pool, [5, 0, 2, 6, 1])
        np.testing.assert_array_equal(test, [4, 3])
        self.assertEqual([v.tolist() for _, v in cv.split()], [[2], [3, 4]])


class PredefinedFullCVTests(unittest.TestCase):
    def test_all_training_samples_can_participate_in_validation(self):
        pool = np.array([9, 2, 7, 0, 5, 3])
        expected = list(KFold(3, shuffle=True, random_state=12).split(pool))
        validation = [pool[val] for _, val in expected]
        test = np.array([1, 4, 6, 8])
        validate_predefined_splits(np.empty(0, dtype=int), validation, test, 10)
        ordered = np.concatenate(validation)
        labels = np.concatenate([np.full(len(val), i) for i, val in enumerate(validation)])
        for i, (train, val) in enumerate(PredefinedSplit(labels).split()):
            np.testing.assert_array_equal(np.sort(ordered[train]), np.sort(pool[expected[i][0]]))
            np.testing.assert_array_equal(np.sort(ordered[val]), np.sort(pool[expected[i][1]]))

    def test_single_fold_cannot_leave_no_training_samples(self):
        with self.assertRaisesRegex(ValueError, "leave training"):
            validate_predefined_splits(np.empty(0, dtype=int), [np.array([0, 1])], np.array([2]), 3)


if __name__ == "__main__":
    unittest.main()
