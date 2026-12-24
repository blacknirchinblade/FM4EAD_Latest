#!/usr/bin/env python3
"""
Example: Create all data splits for model training
Run this script when you're ready to generate train/val/test splits
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import sys
from pathlib import Path
from data_splitter import DataSplitter
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / 'data' / 'derived' / 'dataset.csv'
SPLIT_ROOT = PROJECT_ROOT / 'data' / 'splits'


def create_all_splits():
    """
    Create all splitting strategies for comprehensive model evaluation
    """

    logger.info("="*80)
    logger.info("CREATING ALL DATA SPLITS")
    logger.info("="*80)
    logger.info("\nThis will create 3 main strategies + 2 K-fold variants:")
    logger.info("  1. Temporal split (train/val/test)")
    logger.info("  2. Temporal K-fold (5 folds)")
    logger.info("  3. Building split (train/val/test)")
    logger.info("  4. Hybrid split (train/val/test)")
    logger.info("  5. Hybrid K-fold (5 folds)")
    logger.info("")

    # Check if dataset exists
    if not DATASET_PATH.exists():
        logger.error("❌ dataset.csv not found!")
        logger.error("   Run './start.sh data build' first")
        sys.exit(1)

    # Initialize splitter
    logger.info("🔧 Initializing data splitter...")
    splitter = DataSplitter(DATASET_PATH)

    # Strategy 1: Temporal split
    logger.info("\n" + "="*80)
    logger.info("Creating Strategy 1: Temporal Split")
    logger.info("="*80)
    splitter.temporal_split(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        output_dir=SPLIT_ROOT / 'temporal'
    )

    # Strategy 1b: Temporal K-fold
    logger.info("\n" + "="*80)
    logger.info("Creating Strategy 1b: Temporal K-Fold (5 folds)")
    logger.info("="*80)
    splitter.temporal_kfold(
        n_splits=5,
        output_dir=SPLIT_ROOT / 'temporal_kfold'
    )

    # Strategy 2: Building split
    logger.info("\n" + "="*80)
    logger.info("Creating Strategy 2: Building Split")
    logger.info("="*80)
    splitter.building_split(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        stratify=True,
        output_dir=SPLIT_ROOT / 'building'
    )

    # Strategy 3: Hybrid split
    logger.info("\n" + "="*80)
    logger.info("Creating Strategy 3: Hybrid Split")
    logger.info("="*80)
    splitter.hybrid_split(
        building_train_ratio=0.7,
        time_train_ratio=0.7,
        time_val_ratio=0.15,
        time_test_ratio=0.15,
        output_dir=SPLIT_ROOT / 'hybrid'
    )

    # Strategy 3b: Hybrid K-fold
    logger.info("\n" + "="*80)
    logger.info("Creating Strategy 3b: Hybrid K-Fold (5 folds)")
    logger.info("="*80)
    splitter.hybrid_kfold(
        n_splits=5,
        building_ratio=0.8,
        output_dir=SPLIT_ROOT / 'hybrid_kfold'
    )

    # Summary
    logger.info("\n" + "="*80)
    logger.info("✅ ALL SPLITS CREATED SUCCESSFULLY!")
    logger.info("="*80)
    logger.info("\n📁 Directory structure:")
    logger.info("splits/")
    logger.info("├── temporal/          # Strategy 1: train.csv, val.csv, test.csv")
    logger.info("├── temporal_kfold/    # Strategy 1b: fold_1/, fold_2/, ..., fold_5/")
    logger.info("├── building/          # Strategy 2: train.csv, val.csv, test.csv")
    logger.info("├── hybrid/            # Strategy 3: train.csv, val.csv, test.csv")
    logger.info("└── hybrid_kfold/      # Strategy 3b: fold_1/, fold_2/, ..., fold_5/")
    logger.info("\n🎯 Next steps:")
    logger.info("   1. Choose splitting strategy based on your model type")
    logger.info("   2. Load appropriate train/val/test files")
    logger.info("   3. Train your models!")
    logger.info("\n📖 See README.md for detailed usage instructions")
    logger.info("="*80)


def create_single_strategy(strategy: str):
    """
    Create only a specific splitting strategy

    Args:
        strategy: One of 'temporal', 'temporal_kfold', 'building', 'hybrid', 'hybrid_kfold'
    """

    if not DATASET_PATH.exists():
        logger.error("❌ dataset.csv not found! Run './start.sh data build' first")
        sys.exit(1)

    splitter = DataSplitter(DATASET_PATH)

    strategies = {
        'temporal': lambda: splitter.temporal_split(output_dir=SPLIT_ROOT / 'temporal'),
        'temporal_kfold': lambda: splitter.temporal_kfold(n_splits=5, output_dir=SPLIT_ROOT / 'temporal_kfold'),
        'building': lambda: splitter.building_split(stratify=True, output_dir=SPLIT_ROOT / 'building'),
        'hybrid': lambda: splitter.hybrid_split(output_dir=SPLIT_ROOT / 'hybrid'),
        'hybrid_kfold': lambda: splitter.hybrid_kfold(n_splits=5, output_dir=SPLIT_ROOT / 'hybrid_kfold')
    }

    if strategy not in strategies:
        logger.error(f"❌ Unknown strategy: {strategy}")
        logger.error(f"   Available: {', '.join(strategies.keys())}")
        sys.exit(1)

    logger.info(f"Creating {strategy} split...")
    strategies[strategy]()
    logger.info(f"✅ {strategy} split created!")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Create data splits for model training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create all splits
  ./start.sh data split -- --all

  # Create only temporal split
  ./start.sh data split -- --strategy temporal

  # Create only building split
  ./start.sh data split -- --strategy building

Available strategies:
  - temporal: Chronological split (all buildings, different times)
  - temporal_kfold: K-fold with temporal ordering
  - building: Building split (different buildings, all times)
  - hybrid: Both building and temporal split
  - hybrid_kfold: K-fold with building and temporal split
        """
    )

    parser.add_argument(
        '--all',
        action='store_true',
        help='Create all splitting strategies'
    )
    parser.add_argument(
        '--strategy',
        type=str,
        choices=['temporal', 'temporal_kfold', 'building', 'hybrid', 'hybrid_kfold'],
        help='Create only specific strategy'
    )

    args = parser.parse_args()

    if args.all:
        create_all_splits()
    elif args.strategy:
        create_single_strategy(args.strategy)
    else:
        parser.print_help()
        print("\n❌ Error: Must specify --all or --strategy")
        sys.exit(1)
